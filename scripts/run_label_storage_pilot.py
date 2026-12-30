#!/usr/bin/env python3
"""ImageNet-1K pilot: how few bytes can the soft labels of a distilled dataset take?

Setting (LPLD, Xiao & He, NeurIPS 2024): 10 distilled images per class, a ResNet-18 teacher that labels every random
crop with CutMix, and a ResNet-18 student trained from scratch for 300 epochs (AdamW 1e-3, weight decay 0.01, batch
128, cosine per epoch, KL at T=20). Published: 34.6% with full labels.

Every arm writes its labels to real files and the student reads only those files. Crops are never stored: a counter-
based generator rebuilds them from one seed, and every stage checks their hash. Rules: artifacts/prereg_label_pilot_v4.json.

    images  --image-dir DIR          distilled JPEGs -> one uint8 file, checked against the locked hash
    val     --val-source DIR         official validation images (1,000 folders or parquet files) -> one uint8 file
    labels                           teacher logits of all crops (full labels, 6.0 GB on the local disk)
    tables                           files of all other arms, their exact bytes and their KL against the full labels
    bench                            speed, and the runs that fit the budget (written once)
    students                         all planned students in order, resumable, with the early stops, then the score
    train   --arm ARM --seed SEED    one student. The validation set is read once, after the last epoch
    score                            the locked rules
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = 1e-6  # points of accuracy, so that 32.004 - 31.004 counts as 1
CKPT_EVERY = 100  # epochs. Files replaced on Google Drive stay in its trash and use quota, so save rarely
LOCK = os.path.join(ROOT, "artifacts/prereg_label_pilot_v4.json")
K, SIDE, T = 1000, 224, 20.0
WORDS, SHIFTS = (1024, 256, 256, 64), (0, 10, 18, 26)
VAL_IMAGES = 50000
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SOURCE = {"full": "full", "top5_flat": "top5", "top5_renorm": "top5", "top5_flat_T1": "top5_T1", "top5_renorm_T1": "top5_T1",
          "class_mean": "class_mean", "image_mean": "image_mean", "class_mean_vq": "class_mean_vq", "image_mean_vq": "image_mean_vq"}


@dataclass(frozen=True)
class Setup:
    images: int = 10000
    per_class: int = 10
    epochs: int = 300
    batch: int = 128
    crop_seed: int = 42
    fit_rows: int = 262144  # rows that fit the codebooks

    @property
    def steps(self) -> int:
        return self.images // self.batch  # the incomplete last batch is dropped

    @property
    def rows(self) -> int:
        return self.epochs * self.steps * self.batch


class EarlyStop(SystemExit):
    """An early stop of the locked rules or of the budget. Every other failure must stay visible."""


def save_json(path: str, x: Any) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(x, f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)


def load_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------------------------------- crops
def _uniform(seed: int, epoch: int, stream: int, n: int) -> np.ndarray:
    """53-bit uniforms from the raw Philox stream, which NumPy keeps identical across versions and machines."""
    raw = np.random.Philox(key=np.array([seed, stream], dtype=np.uint64), counter=np.array([0, 0, 0, epoch], dtype=np.uint64)).random_raw(n)
    return (raw >> np.uint64(11)).astype(np.float64) * 2.0**-53


def crops(s: Setup, epoch: int) -> dict[str, np.ndarray]:
    """Everything random about one epoch: order, RandomResizedCrop(0.08, 1), flip, and one CutMix box per batch."""
    n, used = s.images, s.steps * s.batch
    order = np.argsort(_uniform(s.crop_seed, epoch, 0, n), kind="stable")[:used]
    u = _uniform(s.crop_seed, epoch, 1, used * 40).reshape(used, 10, 4)  # ten tries, as in torchvision
    area, ratio = SIDE * SIDE * (0.08 + 0.92 * u[..., 0]), np.exp(math.log(3 / 4) + u[..., 1] * (math.log(4 / 3) - math.log(3 / 4)))
    w, h = np.rint(np.sqrt(area * ratio)).astype(np.int64), np.rint(np.sqrt(area / ratio)).astype(np.int64)
    ok = (w > 0) & (w <= SIDE) & (h > 0) & (h <= SIDE)
    first, r = ok.argmax(1), np.arange(used)
    w, h, u = w[r, first], h[r, first], u[r, first]
    none = ~ok.any(1)
    w[none], h[none] = SIDE, SIDE
    top, left = (u[:, 2] * (SIDE - h + 1)).astype(np.int64), (u[:, 3] * (SIDE - w + 1)).astype(np.int64)
    flip = _uniform(s.crop_seed, epoch, 2, used) < 0.5
    partner = np.argsort(_uniform(s.crop_seed, epoch, 3, used).reshape(s.steps, s.batch), axis=1, kind="stable")
    v = _uniform(s.crop_seed, epoch, 4, 3 * s.steps).reshape(s.steps, 3)
    cut = (SIDE * np.sqrt(v[:, 0])).astype(np.int64)  # sqrt(1 - lambda) with lambda uniform
    cy, cx = (v[:, 1] * SIDE).astype(np.int64), (v[:, 2] * SIDE).astype(np.int64)
    box = np.clip(np.stack([cy - cut // 2, cy + cut // 2, cx - cut // 2, cx + cut // 2], 1), 0, SIDE)
    return {"image": order.astype(np.int64), "box": np.stack([top, left, h, w], 1), "flip": flip, "partner": partner.astype(np.int64), "cutmix": box.astype(np.int64)}


def crops_hash(s: Setup) -> str:
    m = hashlib.sha256()
    for e in range(s.epochs):
        for k, v in sorted(crops(s, e).items()):
            m.update(k.encode() + v.astype(np.int32).tobytes())
    return m.hexdigest()


def batch_of(c: dict[str, np.ndarray], s: Setup, step: int, device: torch.device) -> dict[str, torch.Tensor]:
    r = slice(step * s.batch, (step + 1) * s.batch)
    out = {k: torch.from_numpy(c[k][r]).to(device) for k in ("image", "box", "flip")}
    out["partner"] = torch.from_numpy(c["partner"][step]).to(device)
    b = c["cutmix"][step]
    out["cutmix"] = tuple(int(x) for x in b)
    out["share"] = 1.0 - float((b[1] - b[0]) * (b[3] - b[2])) / SIDE**2  # area kept from the first image
    return out


def resized_crop(img: torch.Tensor, box: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Bilinear crop and resize on the device. Crops are at most 224 wide, so this only enlarges and equals PIL's bilinear filter."""
    g = (torch.arange(SIDE, device=img.device, dtype=torch.float32) + 0.5) / SIDE
    top, left, h, w = (box[:, k, None].float() for k in range(4))
    gx = torch.where(flip[:, None], 1 - g, g)
    y = torch.minimum(torch.maximum(top + g * h - 0.5, top), top + h - 1)
    x = torch.minimum(torch.maximum(left + gx * w - 0.5, left), left + w - 1)
    grid = torch.stack([((2 * x + 1) / SIDE - 1)[:, None, :].expand(-1, SIDE, -1), ((2 * y + 1) / SIDE - 1)[:, :, None].expand(-1, -1, SIDE)], -1)
    return F.grid_sample(img.float() / 255, grid, mode="bilinear", padding_mode="border", align_corners=False)


def render(images: torch.Tensor, b: dict[str, Any]) -> torch.Tensor:
    x = resized_crop(images[b["image"]], b["box"], b["flip"])
    x = (x - torch.tensor(MEAN, device=x.device)[:, None, None]) / torch.tensor(STD, device=x.device)[:, None, None]
    t, d, l, r = b["cutmix"]
    if d > t and r > l:
        x[:, :, t:d, l:r] = x[b["partner"]][:, :, t:d, l:r]
    return x.contiguous(memory_format=torch.channels_last)


# --------------------------------------------------------------------------------------------------------------- files
def write(path: str, x: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x.tofile(path + ".tmp")
    os.replace(path + ".tmp", path)


def read(path: str, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
    x = np.fromfile(path, dtype=dtype)
    return x.reshape(shape)


def pack_top5(index: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Five 10-bit class indices in 7 bytes and five FP16 probabilities: 17 bytes.

    At T=1 the fifth probability can be below 3e-8, which FP16 would round to zero. It gets the smallest FP16 number, 2^-24."""
    v = np.zeros(len(index), dtype=np.uint64)
    for k in range(5):
        v |= index[:, k].astype(np.uint64) << np.uint64(10 * k)
    return v.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :7].copy(), np.maximum(prob, 2.0**-24).astype(np.float16)


def unpack_top5(packed: torch.Tensor) -> torch.Tensor:
    v = sum(packed[:, k].long() << (8 * k) for k in range(7))
    return torch.stack([(v >> (10 * k)) & 1023 for k in range(5)], 1)


def int8_table(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = m.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    return (m / scale).round().clamp(-127, 127).to(torch.int8), scale


def kmeans(x: torch.Tensor, k: int, gen: torch.Generator, iters: int = 15) -> torch.Tensor:
    """The k-means of the CPU check (scripts/verify_label_value.py), copied so that this file stands alone."""
    c = x[torch.randperm(len(x), generator=gen, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        n = torch.bincount(a, minlength=k)
        total = torch.zeros_like(c).index_add_(0, a, x)
        refill = x[torch.randint(len(x), (k,), generator=gen, device=x.device)]
        c = torch.where((n == 0)[:, None], refill, total / n.clamp(min=1)[:, None])
    return c


def file_hash(path: str) -> str:
    m = hashlib.sha256()
    for name in sorted(os.listdir(path)):
        m.update(name.encode())
        with open(os.path.join(path, name), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                m.update(chunk)
    return m.hexdigest()


def bytes_of(arm_dir: str, s: Setup) -> dict[str, int]:
    """Exact size of the files an arm needs. ``total`` has the crop seed. The other two add stored crops instead, for comparison."""
    files = {n: os.path.getsize(os.path.join(arm_dir, n)) for n in sorted(os.listdir(arm_dir))}
    batches = s.epochs * s.steps
    compact = math.ceil(s.rows * (math.ceil(math.log2(s.images)) + 4 * 8 + 1 + math.ceil(math.log2(s.batch))) / 8) + 4 * batches  # indices, box, flip, partner; one CutMix box
    lpld = s.rows * (8 + 16 + 1 + 8) + 5 * 8 * batches  # int64 index, four FP32, flip, int64 partner; share and box as 64-bit numbers
    return {"files": files, "labels": sum(files.values()) - files["crops.json"], "total": sum(files.values()),
            "total_with_compact_crop_records": sum(files.values()) + compact, "total_with_published_crop_format": sum(files.values()) + lpld}


class Labels:
    """Decodes the target probabilities of a batch from the files of one arm."""

    def __init__(self, arm: str, arm_dir: str, s: Setup, device: torch.device) -> None:
        self.arm, self.s, self.device, kind = arm, s, device, SOURCE[arm]
        self.temperature = 1.0 if arm.endswith("_T1") else T
        p = lambda n: os.path.join(arm_dir, n)  # noqa: E731
        if kind == "full":
            self.logits = np.memmap(p("logits.f16"), dtype=np.float16, mode="r", shape=(s.rows, K))
        elif kind.startswith("top5"):
            self.index, self.prob = read(p("index.u8"), np.uint8, (s.rows, 7)), read(p("prob.f16"), np.float16, (s.rows, 5))
        else:
            n = K if kind.startswith("class") else s.images
            self.div = s.per_class if kind.startswith("class") else 1
            self.table = torch.from_numpy(read(p("rows.i8"), np.int8, (n, K))).to(device) * torch.from_numpy(read(p("scale.f32"), np.float32, (n, 1))).to(device)
            if kind.endswith("_vq"):
                books = torch.from_numpy(read(p("codebooks.f16"), np.float16, (sum(WORDS), K))).to(device).float()
                self.books, self.codes = books.split(WORDS), read(p("codes.u32"), np.uint32, (s.rows,))

    def rows(self, a: int, b: int, first: torch.Tensor, second: torch.Tensor, share: float | torch.Tensor) -> torch.Tensor:
        """Target logits (or, for top-5, probabilities) of rows a to b."""
        kind = SOURCE[self.arm]
        if kind == "full":
            return torch.from_numpy(np.array(self.logits[a:b])).to(self.device).float()
        if kind.startswith("top5"):
            i = unpack_top5(torch.from_numpy(self.index[a:b]).to(self.device))
            v = torch.from_numpy(self.prob[a:b]).to(self.device).float()
            tail = (1 - v.sum(1, keepdim=True)).clamp_min(1e-6) / (K - 5)
            q = torch.zeros(b - a, K, device=self.device) if "renorm" in self.arm else tail.expand(-1, K).clone()
            q.scatter_(1, i, v)
            return q / q.sum(1, keepdim=True)
        z = share * self.table[first // self.div] + (1 - share) * self.table[second // self.div]
        if kind.endswith("_vq"):
            c = torch.from_numpy(self.codes[a:b].astype(np.int64)).to(self.device)
            for book, shift, size in zip(self.books, SHIFTS, WORDS):
                z = z + book[(c >> shift) & (size - 1)]
        return z

    def target(self, epoch: int, step: int, b: dict[str, Any]) -> torch.Tensor:
        a = (epoch * self.s.steps + step) * self.s.batch
        x = self.rows(a, a + self.s.batch, b["image"], b["image"][b["partner"]], b["share"])
        return x if SOURCE[self.arm].startswith("top5") else torch.softmax(x / self.temperature, 1)


# -------------------------------------------------------------------------------------------------------------- stages
class Run:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.s = Setup(images=640, epochs=2, batch=64, fit_rows=1280) if a.smoke else Setup(epochs=a.epochs) if a.epochs else Setup()
        self.locked = not (a.smoke or a.epochs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.work, self.local = a.work, a.local
        os.makedirs(self.work, exist_ok=True)
        os.makedirs(self.local, exist_ok=True)
        self.lock = json.load(open(LOCK)) if os.path.exists(LOCK) else {}
        if self.locked:
            if not self.lock:
                raise SystemExit("artifacts/prereg_label_pilot_v4.json is missing")
            with open(os.path.abspath(__file__), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != self.lock["code_sha256"]:
                    raise SystemExit("This script is not the locked version")
            if self.device.type != "cuda":
                raise SystemExit("The locked pilot needs a CUDA GPU. Use --smoke elsewhere.")
        self.clock, self.hours_file = time.time(), os.path.join(self.work, "hours.json")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def tick(self) -> float:
        """Adds the time since the last call to the total of all sessions. Returns the hours used so far."""
        now = time.time()
        total = load_json(self.hours_file, {"hours": 0.0})["hours"] + (now - self.clock) / 3600
        self.clock = now
        save_json(self.hours_file, {"hours": total})
        return total

    def check_crops(self) -> str:
        h = crops_hash(self.s)
        if self.locked and h != self.lock["crops_sha256"]:
            raise SystemExit("The crops differ from the locked ones")
        return h

    def arm_dir(self, arm: str) -> str:
        return os.path.join(self.local if SOURCE[arm] == "full" else self.work, "labels", SOURCE[arm])

    def seed_file(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "crops.json"), "w") as f:
            json.dump({"seed": self.s.crop_seed, "images": self.s.images, "epochs": self.s.epochs, "batch": self.s.batch}, f)

    def image_tensor(self) -> torch.Tensor:
        x = np.fromfile(os.path.join(self.local, "images.u8"), dtype=np.uint8).reshape(-1, 3, SIDE, SIDE)
        return torch.from_numpy(x[: self.s.images]).to(self.device)

    def teacher(self) -> torch.nn.Module:
        from torchvision.models import resnet18

        m = resnet18()
        path = self.a.teacher or os.path.join(self.local, "resnet18-f37072fd.pth")
        if not os.path.exists(path):
            torch.hub.download_url_to_file("https://download.pytorch.org/models/resnet18-f37072fd.pth", path, hash_prefix="f37072fd")
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return m.eval().to(self.device, memory_format=torch.channels_last)

    # ---- images and val
    def images(self) -> None:
        from PIL import Image

        folders = sorted(d for d in os.listdir(self.a.image_dir) if os.path.isdir(os.path.join(self.a.image_dir, d)))
        files = [os.path.join(self.a.image_dir, d, f) for d in folders for f in sorted(os.listdir(os.path.join(self.a.image_dir, d)))]
        if len(folders) != K or len(files) != K * self.s.per_class:
            raise SystemExit(f"Expected 1,000 folders with 10 images, found {len(folders)} and {len(files)} images")
        m = hashlib.sha256()
        x = np.zeros((len(files), 3, SIDE, SIDE), dtype=np.uint8)
        for n, f in enumerate(files):
            with open(f, "rb") as fh:
                m.update(fh.read())
            x[n] = np.asarray(Image.open(f).convert("RGB")).transpose(2, 0, 1)
        if self.locked and m.hexdigest() != self.lock["images_sha256"]:
            raise SystemExit("These are not the locked images")
        write(os.path.join(self.local, "images.u8"), x)
        print("images", x.shape, m.hexdigest())

    def val(self) -> None:
        src, out = self.a.val_source, os.path.join(self.local, "val.u8")
        names = sorted(os.listdir(src))
        parquet = [os.path.join(src, n) for n in names if n.endswith(".parquet") and "val" in n]
        if parquet:
            import pyarrow.parquet as pq

            jobs = [(r["image"]["bytes"], r["label"]) for p in parquet for r in pq.read_table(p).to_pylist()]
        else:
            folders = [d for d in names if os.path.isdir(os.path.join(src, d))]
            if len(folders) != K:
                raise SystemExit(f"Expected parquet files or 1,000 class folders, found {len(folders)} folders")
            jobs = [(os.path.join(src, d, f), k) for k, d in enumerate(folders) for f in sorted(os.listdir(os.path.join(src, d)))]
        if len(jobs) != VAL_IMAGES:
            raise SystemExit(f"Expected {VAL_IMAGES} validation images, found {len(jobs)}")
        from concurrent.futures import ProcessPoolExecutor

        for old in (out + ".npy", os.path.join(self.local, "val_labels.i64")):
            if os.path.exists(old):
                os.remove(old)
        x = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.uint8, shape=(len(jobs), 3, SIDE, SIDE))
        with ProcessPoolExecutor() as pool:
            for n, v in enumerate(pool.map(_val_image, [j[0] for j in jobs], chunksize=64)):
                x[n] = v
        x.flush()
        y = np.array([j[1] for j in jobs], dtype=np.int64)
        acc = self.accuracy(self.teacher(), x, y)
        print(f"teacher top-1 {acc:.3f} (torchvision reports 69.758)")
        if abs(acc - 69.758) > 0.15:
            raise SystemExit("The validation set or its labels are wrong")
        write(os.path.join(self.local, "val_labels.i64"), y)
        os.replace(out + ".tmp", out + ".npy")  # last, so that only a complete and checked file has this name

    @torch.no_grad()
    def accuracy(self, model: torch.nn.Module, x: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        model.eval()
        if x is not None:
            pass
        elif self.a.smoke:  # the distilled images stand in for the validation set
            x, y = self.image_tensor().cpu().numpy(), np.arange(self.s.images) // self.s.per_class
        else:
            x, y = np.load(os.path.join(self.local, "val.u8.npy"), mmap_mode="r"), np.fromfile(os.path.join(self.local, "val_labels.i64"), dtype=np.int64)
        m, d, hit = torch.tensor(MEAN, device=self.device)[:, None, None], torch.tensor(STD, device=self.device)[:, None, None], 0
        for a in range(0, len(x), 500):
            v = ((torch.from_numpy(np.array(x[a : a + 500])).to(self.device).float() / 255 - m) / d).contiguous(memory_format=torch.channels_last)
            hit += int((model(v).argmax(1).cpu().numpy() == y[a : a + 500]).sum())
        return 100.0 * hit / len(x)

    # ---- labels and tables
    @torch.no_grad()
    def labels(self) -> None:
        folder = self.arm_dir("full")
        self.seed_file(folder)
        print("crops", self.check_crops())
        path, s, images, teacher, t0 = os.path.join(folder, "logits.f16"), self.s, self.image_tensor(), self.teacher(), time.time()
        z = np.memmap(path + ".tmp", dtype=np.float16, mode="w+", shape=(s.rows, K))
        for e in range(s.epochs):
            c, out = crops(s, e), []
            for step in range(s.steps):
                out.append(teacher(render(images, batch_of(c, s, step, self.device))).half())
            z[e * s.steps * s.batch : (e + 1) * s.steps * s.batch] = torch.cat(out).cpu().numpy()
            if e % 25 == 0:
                self.tick()
                print(f"epoch {e} {(e + 1) * s.steps * s.batch / (time.time() - t0):.0f} images/s", flush=True)
        z.flush()
        sample = self.probe(z)
        probe = os.path.join(self.work, "full_probe.f16")
        if os.path.exists(os.path.join(self.work, "tables.json")):  # a rebuild after a restart must give the same targets
            self.compare_probe(sample, probe)
        else:
            write(probe, sample)
        os.replace(path + ".tmp", path)

    def probe(self, z: np.ndarray) -> np.ndarray:
        """Teacher logits of the first batch of every tenth epoch, 7.7 MB."""
        s = self.s
        return np.stack([np.array(z[e * s.steps * s.batch : e * s.steps * s.batch + s.batch]) for e in range(0, s.epochs, 10)])

    def compare_probe(self, sample: np.ndarray, probe: str) -> None:
        a, b = (torch.from_numpy(v.astype(np.float32)).reshape(-1, K) for v in (np.fromfile(probe, dtype=np.float16), sample))
        for t in (T, 1.0):
            pa, pb = torch.log_softmax(a / t, 1), torch.log_softmax(b / t, 1)
            kl = float((pa.exp() * (pa - pb)).sum(1).mean()) * t * t
            if not kl <= 1e-3:  # our 4-byte code has about 0.6 at T=20
                raise SystemExit(f"The rebuilt full labels differ from the first ones (KL {kl:.2g} at T={t:g})")

    def _chunks(self) -> Any:
        """Teacher logits with zero row mean, image, partner image and area share, one epoch at a time."""
        s, z = self.s, np.memmap(os.path.join(self.arm_dir("full"), "logits.f16"), dtype=np.float16, mode="r", shape=(self.s.rows, K))
        per = s.steps * s.batch
        for e in range(s.epochs):
            c = crops(s, e)
            i = c["image"]
            j = np.take_along_axis(i.reshape(s.steps, s.batch), c["partner"], 1).reshape(-1)
            b = c["cutmix"]
            w = np.repeat(1.0 - (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]) / SIDE**2, s.batch).astype(np.float32)
            x = torch.from_numpy(np.array(z[e * per : (e + 1) * per])).to(self.device).float()
            yield e * per, x - x.mean(1, keepdim=True), torch.from_numpy(i).to(self.device), torch.from_numpy(j).to(self.device), torch.from_numpy(w).to(self.device)[:, None]

    def _fit_rows(self, div: int, ridge: float, base: torch.Tensor | None) -> torch.Tensor:
        """Least squares for one row per group through the CutMix shares, as in the CPU check."""
        n = self.s.images // div if div > 1 else self.s.images
        g, rhs = torch.zeros(n * n, device=self.device), torch.zeros(n, K, device=self.device)
        for _, x, i, j, w in self._chunks():
            i, j, a = i // div, j // div, w[:, 0]
            if base is not None:
                x = x - w * base[i] - (1 - w) * base[j]
            for r, c, v in ((i, i, a * a), (j, j, (1 - a) ** 2), (i, j, a * (1 - a)), (j, i, a * (1 - a))):
                g.index_add_(0, r * n + c, v)
            rhs.index_add_(0, i, w * x).index_add_(0, j, (1 - w) * x)
        g = g.view(n, n)
        g.diagonal().add_(ridge)
        return torch.cholesky_solve(rhs, torch.linalg.cholesky(g))

    def _save_rows(self, name: str, m: torch.Tensor) -> torch.Tensor:
        q, scale = int8_table(m)
        for n in (name, name + "_vq"):
            self.seed_file(os.path.join(self.work, "labels", n))
            write(os.path.join(self.work, "labels", n, "rows.i8"), q.cpu().numpy())
            write(os.path.join(self.work, "labels", n, "scale.f32"), scale.cpu().numpy())
        return q * scale

    def _save_vq(self, name: str, table: torch.Tensor, div: int) -> None:
        s, gen = self.s, torch.Generator(device=self.device).manual_seed(0)
        every, keep = max(1, s.rows // s.fit_rows), []
        for start, x, i, j, w in self._chunks():
            pick = torch.arange((-start) % every, len(x), every, device=self.device)
            keep.append((x - w * table[i // div] - (1 - w) * table[j // div])[pick])
        r, books = torch.cat(keep), []
        for size in WORDS:
            c = kmeans(r, size, gen).half().float()  # the decoder reads FP16 words
            r = r - c[torch.cdist(r, c).argmin(1)]
            books.append(c)
        codes = np.zeros(s.rows, dtype=np.uint32)
        for start, x, i, j, w in self._chunks():
            r, code = x - w * table[i // div] - (1 - w) * table[j // div], 0
            for c, shift in zip(books, SHIFTS):
                k = torch.cdist(r, c).argmin(1)
                r, code = r - c[k], code + (k << shift)
            codes[start : start + len(x)] = code.cpu().numpy().astype(np.uint32)
        folder = os.path.join(self.work, "labels", name + "_vq")
        write(os.path.join(folder, "codebooks.f16"), torch.cat(books).half().cpu().numpy())
        write(os.path.join(folder, "codes.u32"), codes)

    @torch.no_grad()
    def tables(self) -> None:
        if self.locked and os.path.exists(os.path.join(self.work, "tables.json")):
            print("The tables are finished and stay as they are, because students and checkpoints depend on them")
            return
        s, crop_hash = self.s, self.check_crops()
        n_class = s.images // s.per_class
        cls = torch.zeros(K, K, device=self.device)
        cls[:n_class] = self._fit_rows(s.per_class, 1e-3, None)
        cls = self._save_rows("class_mean", cls)
        base = cls.repeat_interleave(s.per_class, 0)[: s.images]
        img = self._save_rows("image_mean", base + self._fit_rows(1, 2.0, base))
        self._save_vq("class_mean", cls, s.per_class)
        self._save_vq("image_mean", img, 1)
        for name, t in (("top5", T), ("top5_T1", 1.0)):  # each temperature gets its own exact table
            index, prob = np.zeros((s.rows, 7), dtype=np.uint8), np.zeros((s.rows, 5), dtype=np.float16)
            for start, x, *_ in self._chunks():
                v, i = torch.softmax(x / t, 1).topk(5, 1)
                index[start : start + len(x)], prob[start : start + len(x)] = pack_top5(i.cpu().numpy(), v.cpu().numpy())
            folder = os.path.join(self.work, "labels", name)
            self.seed_file(folder)
            write(os.path.join(folder, "index.u8"), index)
            write(os.path.join(folder, "prob.f16"), prob)
        report: dict[str, Any] = {"crops_sha256": crop_hash, "rows": s.rows, "arms": {}}
        for arm in SOURCE:
            d = self.arm_dir(arm)
            report["arms"][arm] = {"bytes": bytes_of(d, s), "sha256": file_hash(d), **self.fidelity(arm)}
            r = report["arms"][arm]
            print(f"{arm:16s} total {r['bytes']['total']:>13,} bytes  {r['bytes']['total'] / s.rows:8.2f} per crop  KL at T={r['temperature']:g}: {'infinite' if r['kl'] is None else format(r['kl'], '.4f')}  top-1 agreement {r['top1_agreement']:.3f}", flush=True)
        if self.locked:
            bad = outside({a: x["kl"] for a, x in report["arms"].items()}, self.lock["expected_kl"])
            if bad:
                raise SystemExit(f"KL outside the range of the CPU check, do not train: {bad}")
        save_json(os.path.join(self.work, "tables.json"), report)  # last: its presence means that every table is complete

    def fidelity(self, arm: str) -> dict[str, Any]:
        """T^2 KL(teacher || target) on every tenth epoch, read back from the files. None if infinite (renormalized top-5)."""
        lab, s, kl, hit, n = Labels(arm, self.arm_dir(arm), self.s, self.device), self.s, 0.0, 0, 0
        full = Labels("full", self.arm_dir("full"), s, self.device)
        for e in range(0, s.epochs, 10):
            c = crops(s, e)
            for step in range(0, s.steps, 4):
                b = batch_of(c, s, step, self.device)
                q, z = lab.target(e, step, b), full.target(e, step, b)
                p = z if lab.temperature == T else torch.softmax(full.rows((e * s.steps + step) * s.batch, (e * s.steps + step + 1) * s.batch, None, None, 0) / lab.temperature, 1)
                kl += float((p * (p.clamp_min(1e-30).log() - q.log())).sum()) * lab.temperature**2
                hit, n = hit + int((p.argmax(1) == q.argmax(1)).sum()), n + s.batch
        return {"temperature": lab.temperature, "kl": kl / n if math.isfinite(kl) else None, "kl_is_infinite": math.isinf(kl), "top1_agreement": hit / n}

    # ---- students
    def _student(self, seed: int) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
        from torchvision.models import resnet18

        torch.manual_seed(seed)
        m = resnet18(weights=None, num_classes=K).to(self.device, memory_format=torch.channels_last)
        decay = [p for n, p in m.named_parameters() if "weight" in n and p.ndim > 1]
        rest = [p for n, p in m.named_parameters() if not ("weight" in n and p.ndim > 1)]
        return m, torch.optim.AdamW([{"params": decay}, {"params": rest, "weight_decay": 0.0}], lr=1e-3, weight_decay=0.01, fused=self.device.type == "cuda")

    def _step(self, m: torch.nn.Module, opt: torch.optim.Optimizer, x: torch.Tensor, q: torch.Tensor, t: float) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = m(x)
        loss = F.kl_div(torch.log_softmax(out.float() / t, 1), q, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    def bench(self) -> None:
        s, images = self.s, self.image_tensor()
        lab = Labels("image_mean_vq", self.arm_dir("image_mean_vq"), s, self.device)
        m, opt = self._student(0)
        m.train()
        warm, n = 20 if s.steps > 30 else 1, s.steps * min(4, s.epochs)
        for k in range(n):
            if k == warm:
                t0 = self._now()
            e, step = divmod(k, s.steps)
            c = crops(s, e) if step == 0 else c
            b = batch_of(c, s, step, self.device)
            self._step(m, opt, render(images, b), lab.target(e, step, b), lab.temperature)
        rate = (n - warm) * s.batch / (self._now() - t0)
        t0 = self._now()
        self.accuracy(m)  # an untrained student, for the time only
        torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, os.path.join(self.work, "bench.ckpt"))
        extra = self._now() - t0
        os.remove(os.path.join(self.work, "bench.ckpt"))
        hours = 1.03 * s.rows / rate / 3600 + 2 * extra / 3600
        used = self.tick()
        plan = self.lock.get("plan", DEFAULT_PLAN)
        plan = plan_for(hours, used, plan, limit_for(torch.cuda.get_device_name(), plan) if self.locked else max(plan["max_hours"].values()))
        print(f"{rate:.0f} images/s, {60 * hours:.1f} minutes per student with checkpoints and evaluation, {used:.2f} hours used so far")
        path = os.path.join(self.work, "plan.json")
        if self.locked and os.path.exists(path):
            print("The plan was fixed earlier and stays as it is:")
            plan = load_json(path)
        else:
            save_json(path, {"images_per_second": rate, "hours_per_student": hours, **plan})
        print(json.dumps(plan, indent=1))

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.time()

    def train(self) -> None:
        s, arm, seed = self.s, self.a.arm, self.a.seed
        name = f"{arm}_s{seed}"
        folder = os.path.join(self.work, "students")
        out, slots = os.path.join(folder, name + ".json"), [os.path.join(folder, f"{name}.ckpt{k}") for k in range(2)]
        os.makedirs(folder, exist_ok=True)
        if os.path.exists(out):
            print(name, "is finished")
            return
        tables, plan = load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if self.locked:
            if not tables or not plan:
                raise SystemExit("Run the tables and bench stages first")
            if not plan["fits"]:
                raise EarlyStop("STOP: this GPU is too slow for the budget. Ask before going on")
            if [arm, seed] not in plan["runs"]:
                raise SystemExit(f"{name} is not in the plan")
            stop = stop_reason(self.results(), arm, seed, self.lock)
            if stop:
                raise EarlyStop(stop)
        crop_hash, images = self.check_crops(), self.image_tensor()
        if arm == "full":  # too large to keep between sessions, so it is rebuilt from the same crops and compared with a sample
            lab = Labels(arm, self.arm_dir(arm), s, self.device)
            self.compare_probe(self.probe(lab.logits), os.path.join(self.work, "full_probe.f16"))
            label_hash = f"teacher logits of crops {crop_hash}"
        else:
            label_hash = file_hash(self.arm_dir(arm))
            if tables and label_hash != tables["arms"][arm]["sha256"]:
                raise SystemExit(f"The label files of {arm} differ from the ones in tables.json")
            lab = Labels(arm, self.arm_dir(arm), s, self.device)
        m, opt = self._student(seed)
        start, spent, log = 0, 0.0, []
        for d in sorted((d for d in map(self._read_checkpoint, slots) if d), key=lambda d: -d["epoch"])[:1]:
            if d["labels"] != label_hash:
                raise SystemExit("The checkpoint was trained on other label files")
            m.load_state_dict(d["model"])
            opt.load_state_dict(d["opt"])
            start, spent, log = d["epoch"], d["seconds"], d["log"]
            print("resumed at epoch", start)
        if self.locked:
            used, need = self.tick(), plan["hours_per_student"] * (1 - start / s.epochs)
            if used + need > plan["max_hours"] + 0.02:  # fixed with the plan, also if a restart gets another kind of GPU
                raise EarlyStop(f"STOP: {used:.2f} hours used and {need:.2f} needed for {name}. This would pass the budget. Ask before going on")
        for e in range(start, s.epochs):
            t0 = time.time()
            for g in opt.param_groups:
                g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * e / s.epochs))
            m.train()
            c, total = crops(s, e), torch.zeros((), device=self.device)
            for step in range(s.steps):
                b = batch_of(c, s, step, self.device)
                total += self._step(m, opt, render(images, b), lab.target(e, step, b), lab.temperature)
            log.append(float(total) / s.steps)
            spent += time.time() - t0
            if not math.isfinite(log[-1]):
                raise SystemExit(f"The loss is not finite at epoch {e}")
            if ((e + 1) % CKPT_EVERY == 0 and e + 1 < s.epochs) or e + 1 == self.a.stop_after:  # the older slot is kept
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": e + 1, "seconds": spent, "log": log, "labels": label_hash}, slots[((e + 1) // CKPT_EVERY) % 2])
            if (e + 1) % 25 == 0 or e + 1 == s.epochs or e + 1 == self.a.stop_after:
                self.tick()
                print(f"[{name}] epoch {e + 1}/{s.epochs} loss {log[-1]:.5f} {spent / 60:.1f} min", flush=True)
            if e + 1 == self.a.stop_after:
                return
        r = {"arm": arm, "seed": seed, "top1": self.accuracy(m), "loss": log, "train_seconds": spent, "bytes": bytes_of(self.arm_dir(arm), s), "labels_sha256": label_hash,
             "crops_sha256": crop_hash, "code_sha256": self.lock.get("code_sha256"), "locked": self.locked, "torch": torch.__version__,
             "gpu": torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu", "commit": _commit()}
        save_json(out, r)
        for f in slots:
            if os.path.exists(f):
                os.remove(f)
        self.tick()
        print(f"[{name}] top-1 {r['top1']:.2f}  {r['bytes']['total']:,} bytes  {spent / 60:.1f} min")

    def _read_checkpoint(self, path: str) -> dict[str, Any] | None:
        if not os.path.exists(path):
            return None
        try:
            return torch.load(path, map_location=self.device, weights_only=True)
        except Exception as e:  # a disconnect can leave a partly written file. The other slot is older and complete
            print(f"ignoring the unreadable checkpoint {os.path.basename(path)} ({type(e).__name__})")
            return None

    def students(self) -> None:
        plan = load_json(os.path.join(self.work, "plan.json"))
        if not plan:
            raise SystemExit("Run the bench stage first")
        for self.a.arm, self.a.seed in plan["runs"]:
            try:
                self.train()
            except EarlyStop as e:  # anything else is a failure and ends the program with an error
                print(e)
                break
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self.score()

    def results(self) -> dict[tuple[str, int], dict[str, Any]]:
        folder = os.path.join(self.work, "students")
        out = {}
        for n in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if n.endswith(".json"):
                r = json.load(open(os.path.join(folder, n)))
                out[r["arm"], r["seed"]] = r
        return out

    def score(self) -> None:
        done, tables, plan = self.results(), load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if not tables or not plan:
            raise SystemExit("Run the tables and bench stages first")
        for (arm, seed), x in done.items():
            want = {"labels_sha256": x["labels_sha256"] if arm == "full" else tables["arms"][arm]["sha256"], "crops_sha256": tables["crops_sha256"], "locked": self.locked,
                    "code_sha256": self.lock["code_sha256"], "bytes": tables["arms"][arm]["bytes"]}
            wrong = [k for k, v in want.items() if x[k] != v]
            if wrong:
                raise SystemExit(f"{arm}, seed {seed}, does not belong to this pilot: {wrong}")
        r = score(done, self.lock["thresholds"], [tuple(x) for x in plan["runs"]])
        r = {**r, "hours": self.tick(), "runs": [{k: v for k, v in x.items() if k != "loss"} for x in done.values()], "tables": tables, "plan": plan}
        save_json(os.path.join(self.work, "summary_label_storage_pilot.json"), r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("runs", "tables", "plan")}, indent=1))


def _val_image(src: Any) -> np.ndarray:
    import io

    from PIL import Image
    from torchvision.transforms import functional as TF

    with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as im:
        im = TF.center_crop(TF.resize(im.convert("RGB"), 256), SIDE)
        return np.asarray(im).transpose(2, 0, 1).copy()


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --------------------------------------------------------------------------------------------------------------- rules
THRESHOLDS = {"published_full": 34.6, "full_within": 3.0, "over_image_mean": 1.0, "share_of_gap": 0.25, "over_top5": 1.0, "published_renorm": 12.6, "renorm_within": 3.0}
# In order. The first seed of all nine arms, then the second seed of the three arms that rules 1 to 3 need.
DEFAULT_PLAN = {"max_hours": {"A100": 4.0, "L4": 8.0}, "reserve_hours": 0.05, "order": [["full", 1], ["image_mean", 1], ["image_mean_vq", 1], ["top5_renorm", 1], ["top5_renorm_T1", 1], ["top5_flat", 1], ["top5_flat_T1", 1],
                ["class_mean", 1], ["class_mean_vq", 1], ["image_mean", 2], ["image_mean_vq", 2], ["full", 2]],
                "drop_first": [["full", 2], ["class_mean_vq", 1], ["class_mean", 1]]}


def outside(kl: dict[str, float | None], expected: dict[str, list[float]]) -> dict[str, float | None]:
    """The arms whose KL is outside the range of the CPU check. None means infinite and is always outside."""
    return {a: kl[a] for a, (lo, hi) in expected.items() if kl[a] is None or not lo <= kl[a] <= hi}


def limit_for(gpu: str, plan: dict[str, Any]) -> float:
    """Hours allowed on this GPU. A slower and cheaper one gets more."""
    for name, hours in plan["max_hours"].items():
        if name in gpu.replace("-", " ").split():
            return hours
    raise SystemExit(f"The lock has no time limit for this GPU: {gpu}")


def plan_for(hours: float, used: float, plan: dict[str, Any], limit: float) -> dict[str, Any]:
    """Which runs fit the budget. Depends on time only, never on accuracy. ``used`` is the measured time of the stages before."""
    order, dropped = [list(x) for x in plan["order"]], []
    cost = lambda: used + plan["reserve_hours"] + hours * len(order)  # noqa: E731
    for x in plan["drop_first"]:
        if cost() <= limit:
            break
        order.remove(list(x))
        dropped.append(list(x))
    return {"runs": order, "dropped": dropped, "gpu_hours": round(cost(), 2), "max_hours": limit, "fits": cost() <= limit}


def stop_reason(done: dict[tuple[str, int], dict[str, Any]], arm: str, seed: int, lock: dict[str, Any]) -> str | None:
    """Two early stops that save GPU time. Both end the pilot as failed."""
    t = lock.get("thresholds", THRESHOLDS)
    full, mean = done.get(("full", 1)), done.get(("image_mean", 1))
    if (arm, seed) != ("full", 1) and not full:
        return "Train full, seed 1, first"
    if full and full["top1"] < t["published_full"] - t["full_within"] - EPS:
        return "STOP: rule 1 fails. Full labels do not reproduce the published setting"
    if mean and full and full["top1"] - mean["top1"] < t["over_image_mean"] - EPS:
        return "STOP: image means are within 1 point of full labels, so rule 2 has no room"
    return None


def score(done: dict[tuple[str, int], dict[str, Any]], t: dict[str, float], planned: list[tuple[str, int]]) -> dict[str, Any]:
    """The verdict is PASS only if every planned run is there, all six rules hold and the renormalized rival is valid."""
    acc: dict[str, dict[int, float]] = {}
    for (arm, seed), r in done.items():
        acc.setdefault(arm, {})[seed] = r["top1"]
    out: dict[str, Any] = {"accuracy": acc, "total_bytes": {a: done[a, min(v)]["bytes"]["total"] for a, v in acc.items()}}
    missing = [f"{a}_s{s}" for a, s in planned if (a, s) not in done]
    if set(done) - set(planned):
        raise SystemExit(f"Runs outside the plan: {sorted(set(done) - set(planned))}")
    if missing:
        stop = stop_reason(done, "", 0, {"thresholds": t}) if ("full", 1) in done else None
        return {**out, "complete": False, "missing": missing, "verdict": f"FAIL, stopped early. {stop}" if stop else "NOT FINISHED"}
    mean = {a: float(np.mean(list(v.values()))) for a, v in acc.items()}
    ours = acc["image_mean_vq"][1]
    gain, gap = mean["image_mean_vq"] - mean["image_mean"], mean["full"] - mean["image_mean"]
    renorm, flat = max(acc["top5_renorm"][1], acc["top5_renorm_T1"][1]), max(acc["top5_flat"][1], acc["top5_flat_T1"][1])
    rules = {"1_full_labels_reproduce": mean["full"] >= t["published_full"] - t["full_within"] - EPS,
             "2_beats_image_means": gain >= t["over_image_mean"] - EPS,
             "3_closes_the_gap": gap > 0 and gain >= t["share_of_gap"] * gap - EPS,
             "4_beats_renormalized_top5": ours - renorm >= t["over_top5"] - EPS,
             "5_beats_flat_top5": ours - flat >= t["over_top5"] - EPS,
             "6_fewer_bytes_than_top5": out["total_bytes"]["image_mean_vq"] < out["total_bytes"]["top5_renorm"]}
    valid = renorm >= t["published_renorm"] - t["renorm_within"] - EPS
    verdict = "FAIL" if not all(rules.values()) else "PASS" if valid else "NOT VALID: the renormalized rival is too far below its published accuracy. Repair it first"
    return {**out, "complete": True, "verdict": verdict, "rules": rules, "renormalized_top5_is_valid": valid, "means": mean, "gain_over_image_means": gain,
            "gap_full_minus_image_means": gap, "share_of_gap_closed": gain / gap if gap > 0 else None, "margin_over_best_renormalized_top5": ours - renorm, "margin_over_best_flat_top5": ours - flat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("images", "val", "labels", "tables", "bench", "students", "train", "score"))
    ap.add_argument("--work", required=True, help="kept between sessions, for example a Google Drive folder")
    ap.add_argument("--local", required=True, help="fast local disk with 30 GB free")
    ap.add_argument("--image-dir")
    ap.add_argument("--val-source")
    ap.add_argument("--teacher", help="path of the torchvision ResNet-18 weights, downloaded if missing")
    ap.add_argument("--arm", choices=tuple(SOURCE))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="640 images, 2 epochs, any device")
    ap.add_argument("--epochs", type=int, help="shorter label set for checks. Not part of the locked pilot")
    ap.add_argument("--stop-after", type=int, help="save and leave after this epoch, to test resuming")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    run = Run(a)
    try:
        getattr(run, a.stage)()
    finally:
        run.tick()  # time that ends in an error counts too


if __name__ == "__main__":
    main()
