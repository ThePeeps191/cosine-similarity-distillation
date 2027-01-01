#!/usr/bin/env python3
"""Stage 1: does a label code built for the whole temperature schedule train better ImageNet students than ordinary product
quantization, and than VQ-Soft (arXiv 2603.03808), at equal bytes?

Setting, crops, images, teacher, student and recipe are those of run_lpqld_head_to_head.py (locked, not changed): 10 distilled
images per class, labels for a tenth of the crops, 300 epochs, label temperature from 20 down to 2. All files of an arm
count, and no arm may need more bytes than ordinary PQ.

    plain_pq31           ordinary PQ on principal directions, 31 one-byte codes per crop
    plain_schedule_pq31  ours: the same file format. Codes, codebooks and basis lower the distillation KL over the schedule
    plain_mse_pq31       control: the same optimizer, but for T=20 only, where the KL is close to a squared error of the logits
    plain_low_pq31       control: the same optimizer for T=2 only
    vqsoft100            VQ-Soft rebuilt from the paper, its 100x code (d_h 1000, d_c 50, k 128) on the same crops, trained at T=20
    vqsoft200            check of the rebuild: its published 200x sizes (d_h 1000, d_c 100, k 64) on the crops of all 300 epochs

The paper of VQ-Soft gives no temperature, loss weights or code. Chosen here: T=20 as in this line of work, commitment 0.25,
centered and scaled probabilities, principal directions as a start, and for vqsoft200 a fit on the first 30 epochs.

Weights of the schedule: the learning rate summed over the epochs of each temperature, over the KL of ordinary PQ there, with
T=20 counted four times. They were chosen on held-out published labels by a rule fixed before, without any student.
Rules: artifacts/prereg_schedule_code.json. Stages: images val labels tables bench students train score.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any

import numpy as np
import torch

from scripts import run_label_storage_pilot as base
from scripts import run_lpqld_head_to_head as h
from scripts.run_label_storage_pilot import EPS, K, Setup, load_json, read, save_json

LOCK = os.path.join(_ROOT, "artifacts/prereg_schedule_code.json")
PQ, OURS, MSE, LOW = "plain_pq31", "plain_schedule_pq31", "plain_mse_pq31", "plain_low_pq31"
VQ = {"vqsoft100": (1000, 50, 128), "vqsoft200": (1000, 100, 64)}  # d_h, d_c, k
ARMS = (PQ, OURS, MSE, LOW, *VQ)
TEMPS = tuple(sorted({h.temperature(e) for e in range(300)}, reverse=True))
WEIGHTS = {OURS: (0.5498, 0.1328, 0.1158, 0.0911, 0.0598, 0.0291, 0.0123, 0.0093), MSE: (1.0,) + (0.0,) * 7, LOW: (0.0,) * 7 + (1.0,)}
FILES = ("basis.i8", "basis_scale.f32", "words.f16", "codes.u8")
SEEDS = (1, 2, 3, 4, 5)
released_temperature, released_schedule = h.temperature, h.schedule


def order_hash(epochs: int) -> str:
    """Hash of the random batch order of all arms but vqsoft200, whatever order is active in the training loop."""
    return hashlib.sha256(b"".join(released_schedule(Setup(epochs=30), e, k).astype("<i4").tobytes() for k in SEEDS for e in range(epochs))).hexdigest()


# --------------------------------------------------------------------------------------------------- schedule-aware code
def decode(c: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    return c[torch.arange(len(c), device=c.device), codes.long()].sum(1)


def encode(c: torch.Tensor, z: torch.Tensor, mean: torch.Tensor, codes: torch.Tensor, w: torch.Tensor, sweeps: int) -> torch.Tensor:
    """Chooses one code after the other by the weighted KL, to second order: sum_T w_T (sum_k p_k d_k^2 - (sum_k p_k d_k)^2)."""
    out, t = [], torch.tensor(TEMPS, device=z.device)
    for a in range(0, len(z), 512):
        y, k = z[a : a + 512], codes[a : a + 512].long().clone()
        p = torch.softmax(y[:, None] / t[None, :, None], 2)
        fisher, root = (w[None, :, None] * p).sum(1), w.sqrt()[None, :, None] * p
        d = mean + decode(c, k) - y
        for _ in range(sweeps):
            for m in range(len(c)):
                e = d - c[m][k[:, m]]
                cost = 2 * (e * fisher) @ c[m].T + fisher @ (c[m] ** 2).T
                pe, pc = (root * e[:, None]).sum(2), torch.einsum("ntk,wk->ntw", root, c[m])
                k[:, m] = (cost - (2 * pe[:, :, None] * pc + pc**2).sum(1)).argmin(1)
                d = e + c[m][k[:, m]]
        out.append(k.to(torch.uint8))
    return torch.cat(out)


def optimize(z: torch.Tensor, mean: torch.Tensor, start: dict[str, np.ndarray], weights: tuple[float, ...], rounds: int = 8) -> dict[str, np.ndarray]:
    """Starts from ordinary PQ. Every round chooses the codes again and then fits codebooks and basis by Adam for one pass."""
    dev = z.device
    w, codes = torch.tensor(weights, device=dev), torch.from_numpy(start["codes.u8"]).to(dev)
    words = torch.from_numpy(start["words.f16"]).to(dev).float().requires_grad_()
    m = len(words)
    basis = (torch.from_numpy(start["basis.i8"]).to(dev).float() * torch.from_numpy(start["basis_scale.f32"]).to(dev)).reshape(m, h.SUB, K).clone().requires_grad_()
    opt, gen = torch.optim.Adam([{"params": [words], "lr": 2e-2}, {"params": [basis], "lr": 5e-4}]), torch.Generator().manual_seed(1)
    used = [(t, v) for t, v in zip(TEMPS, weights) if v > 0]
    for _ in range(rounds):
        with torch.no_grad():
            codes = encode(torch.bmm(words, basis), z, mean, codes, w, 1)
        for ix in torch.randperm(len(z), generator=gen)[: len(z) // 1024 * 1024].split(1024):
            ix = ix.to(dev)
            y, a = z[ix], mean + decode(torch.bmm(words, basis), codes[ix])
            loss = -sum(v * t * t * (torch.softmax(y / t, 1) * torch.log_softmax(a / t, 1)).sum(1).mean() for t, v in used)
            opt.zero_grad()
            loss.backward()
            opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.7
    with torch.no_grad():
        q, scale = base.int8_table(basis.reshape(-1, K))
        words = words.half()
        codes = encode(torch.bmm(words.float(), (q * scale).reshape(m, h.SUB, K)), z, mean, codes, w, 3)
    return {"basis.i8": q.cpu().numpy(), "basis_scale.f32": scale.cpu().numpy(), "words.f16": words.cpu().numpy(), "codes.u8": codes.cpu().numpy()}


# --------------------------------------------------------------------------------------------------------------- VQ-Soft
def pack_bits(x: np.ndarray, bits: int) -> np.ndarray:
    """Codes of ``bits`` bits without any gaps."""
    return np.packbits(((x.reshape(-1, 1) >> np.arange(bits, dtype=x.dtype)) & 1).astype(np.uint8).reshape(-1), bitorder="little")


def unpack_bits(x: np.ndarray, bits: int, shape: tuple[int, int]) -> np.ndarray:
    b = np.unpackbits(x, bitorder="little", count=shape[0] * shape[1] * bits).reshape(-1, bits)
    return (b << np.arange(bits, dtype=np.uint8)).sum(1, dtype=np.uint8).reshape(shape)


class VQSoft:
    """Linear encoder and decoder, one codebook shared by all segments, squared error of the T=20 probabilities plus the usual
    VQ losses with a straight-through gradient. Started at rotated principal directions, with unused words replaced."""

    def __init__(self, y: torch.Tensor, d_h: int, d_c: int, k: int, steps: int, lr: float = 6e-3) -> None:
        dev, gen = y.device, torch.Generator(device=y.device).manual_seed(0)
        self.d_c, self.k = d_c, k
        self.mean = y.mean(0)
        self.s = 1 / float((y - self.mean).pow(2).mean().sqrt())
        x = (y - self.mean) * self.s
        v = torch.linalg.eigh((x.T @ x / len(x)).cpu().double())[1].flip(1)[:, :d_h].float()
        q = torch.linalg.qr(torch.randn(d_h, d_h, generator=torch.Generator().manual_seed(0)))[0]
        self.enc, self.dec = (v @ q).to(dev).requires_grad_(), (q.T @ v.T).to(dev).requires_grad_()
        with torch.no_grad():
            seg = (x[torch.randint(len(x), (16384,), generator=gen, device=dev)] @ self.enc).reshape(-1, d_c)
            self.book = base.kmeans(seg[:: max(1, len(seg) // 65536)], k, gen).clone()
        self.book.requires_grad_()
        opt = torch.optim.Adam([self.enc, self.dec, self.book], lr)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        used = torch.zeros(k, device=dev)
        for n in range(steps):
            b = x[torch.randint(len(x), (1024,), generator=gen, device=dev)]
            z = b @ self.enc
            with torch.no_grad():
                c = h.nearest(z.reshape(-1, d_c), self.book)
                used += torch.bincount(c, minlength=k)
            e = self.book[c].reshape(z.shape)
            vq = ((z.detach() - e) ** 2).mean() + 0.25 * ((z - e.detach()) ** 2).mean()
            loss = (((z + (e - z).detach()) @ self.dec - b) ** 2).mean() + vq
            opt.zero_grad()
            loss.backward()
            opt.step()
            cos.step()
            if n % 250 == 249 and n < 0.8 * steps:
                with torch.no_grad():
                    dead = (used == 0).nonzero()[:, 0]
                    self.book[dead] = z.reshape(-1, d_c)[torch.randint(z.numel() // d_c, (len(dead),), generator=gen, device=dev)]
                used.zero_()
        self.loss = float(loss.detach())

    @torch.no_grad()
    def codes(self, y: torch.Tensor) -> np.ndarray:
        return torch.cat([h.nearest(((v - self.mean) * self.s @ self.enc).reshape(-1, self.d_c), self.book).reshape(len(v), -1).to(torch.uint8) for v in y.split(16384)]).cpu().numpy()

    def files(self, codes: np.ndarray) -> dict[str, np.ndarray]:
        """FP32 tables as in the paper. The fixed scale goes into the decoder."""
        return {"decoder.f32": (self.dec / self.s).detach().cpu().numpy(), "codebook.f32": self.book.detach().cpu().numpy(), "mean.f32": self.mean.cpu().numpy(), "codes.bin": pack_bits(codes, int(math.log2(self.k)))}


class VQLabels:
    """Targets of a VQ-Soft arm: probabilities at T=20, clipped and rescaled as in the paper."""

    def __init__(self, arm: str, folder: str, s: Setup, device: torch.device) -> None:
        d_h, d_c, k = VQ[arm]
        self.arm, self.s, self.k = arm, s, 0  # no top-k and no calibrated temperature
        get = lambda n, shape: torch.from_numpy(read(os.path.join(folder, n), np.float32, shape)).to(device)  # noqa: E731
        self.dec, self.book, self.mean = get("decoder.f32", (d_h, K)), get("codebook.f32", (k, d_c)), get("mean.f32", (K,))
        self.codes = torch.from_numpy(unpack_bits(read(os.path.join(folder, "codes.bin"), np.uint8, (-1,)), int(math.log2(k)), (s.rows, d_h // d_c))).to(device)

    def target(self, row: int, b: dict[str, Any], t: float) -> torch.Tensor:
        if t != 20.0:
            raise SystemExit("VQ-Soft stores probabilities at T=20")
        p = (self.book[self.codes[row : row + self.s.batch].long()].flatten(1) @ self.dec + self.mean).clamp_min(1e-6)
        return p / p.sum(1, keepdim=True)


def labels_of(arm: str, folder: str, s: Setup, device: torch.device) -> Any:
    return VQLabels(arm, folder, s, device) if arm in VQ else h.Labels(arm, folder, s, device)


# -------------------------------------------------------------------------------------------------------------- stages
class Run(h.Run):
    def __init__(self, a: argparse.Namespace) -> None:
        self.a, self.locked = a, not a.smoke
        self.s = Setup(images=640, epochs=2, batch=64) if a.smoke else Setup(epochs=30)
        self.epochs = 4 if a.smoke else 300
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.work, self.local = a.work, a.local
        os.makedirs(self.work, exist_ok=True)
        os.makedirs(self.local, exist_ok=True)
        self.lock, self.price = load_json(LOCK, {}), 0.0
        if self.locked:
            if not self.lock:
                raise SystemExit(f"{os.path.relpath(LOCK, _ROOT)} is missing")
            for key, path in (("code_sha256", __file__), ("recipe_sha256", h.__file__), ("base_sha256", base.__file__)):
                with open(os.path.abspath(path), "rb") as f:
                    if hashlib.sha256(f.read()).hexdigest() != self.lock[key]:
                        raise SystemExit(f"{os.path.basename(path)} is not the locked version")
            if self.device.type != "cuda":
                raise SystemExit("The locked test needs a CUDA GPU. Use --smoke elsewhere.")
            self.price = float(os.environ.get("GPU_RATE") or 0) or h.price_of(torch.cuda.get_device_name(), self.lock["plan"]["units_per_hour"])
        self.clock, self.hours_file = time.time(), os.path.join(self.work, "hours.json")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def every_crop(self) -> Setup:
        """The crops of all training epochs, for vqsoft200. The first ones are those of the other arms."""
        return Setup(self.s.images, self.s.per_class, self.epochs, self.s.batch, self.s.crop_seed)

    def check_crops(self) -> str:
        crops = base.crops_hash(self.s)
        if self.locked and crops != self.lock["crops_sha256" if self.s.epochs == 30 else "every_crop_sha256"]:
            raise SystemExit("The crops differ from the locked ones")
        if self.locked and order_hash(self.epochs) != self.lock["schedule_sha256"]:
            raise SystemExit("The order of the batches differs from the locked one")
        if self.s.epochs == self.epochs and not all(np.array_equal(h.schedule(self.s, e, 1), np.arange(e * self.s.steps, (e + 1) * self.s.steps)) for e in range(self.epochs)):
            raise SystemExit("vqsoft200 must use the batches of each epoch in order")
        return crops

    @torch.no_grad()
    def _encode_every_crop(self, vq: VQSoft) -> np.ndarray:
        """Teacher probabilities of 300 epochs are never stored, only their codes."""
        s, images, teacher, out = self.every_crop(), self.image_tensor(), self.teacher(), []
        for e in range(s.epochs):
            c, z = base.crops(s, e), []
            for step in range(s.steps):
                z.append(teacher(base.render(images, base.batch_of(c, s, step, self.device))).half().float())
            out.append(vq.codes(torch.softmax(torch.cat(z) / 20, 1)))
            if e % 50 == 0:
                self.tick()
                print(f"vqsoft200 labels, epoch {e}", flush=True)
        return np.concatenate(out)

    def tables(self) -> None:
        path = os.path.join(self.work, "tables.json")
        if self.locked and os.path.exists(path):
            print("The tables are finished and stay as they are, because students and checkpoints depend on them")
            return
        s, crop_hash, t0 = self.s, self.check_crops(), time.time()
        with torch.no_grad():
            z = self._rest(None)
            mean = z.mean(0).half()
            start = dict(zip(FILES, h.fit_code(z - mean.float(), 31, torch.Generator(device=self.device).manual_seed(0))))
        head = {"mean.f16": mean.cpu().numpy()}
        self._put(PQ, {**head, **start})
        for arm, w in WEIGHTS.items():
            self._put(arm, {**head, **optimize(z, mean.float(), start, w, 2 if self.a.smoke else 8)})
            print(f"{arm} after {time.time() - t0:.0f} s", flush=True)
        y = torch.softmax(z / 20, 1)
        del z
        fit = {}
        for arm, size in VQ.items():
            vq = VQSoft(y, *size, steps=200 if self.a.smoke else 20000)
            codes = vq.codes(y)
            fit[arm] = {"final_loss": vq.loss, "words_used": int(len(np.unique(codes)))}
            if arm == "vqsoft200":
                codes, self.s = self._encode_every_crop(vq), self.every_crop()
            self._put(arm, vq.files(codes))
            self.s = s
            print(f"{arm} after {time.time() - t0:.0f} s, {fit[arm]}", flush=True)
        report: dict[str, Any] = {"crops_sha256": crop_hash, "every_crop_sha256": base.crops_hash(self.every_crop()), "rows": s.rows, "vqsoft_fit": fit, "arms": {}}
        for arm in ARMS:
            d = self.arm_dir(arm)
            report["arms"][arm] = {"bytes": base.bytes_of(d, self.every_crop() if arm == "vqsoft200" else s), "sha256": base.file_hash(d), "kl": self.kl(arm)}
            r = report["arms"][arm]
            print(f"{arm:20s} total {r['bytes']['total']:>11,} bytes  KL " + "  ".join(f"T{t} {v:.4f}" for t, v in r["kl"].items()), flush=True)
        size = {a: x["bytes"]["total"] for a, x in report["arms"].items()}
        if self.locked and max(v for a, v in size.items() if a != "vqsoft200") > size[PQ]:
            raise SystemExit(f"An arm needs more bytes than ordinary PQ: {size}")
        worse = [t for t, v in report["arms"][OURS]["kl"].items() if v > report["arms"][PQ]["kl"][t] * 1.005]
        if self.locked:
            bad = {a: x["kl"] for a, x in report["arms"].items() if a in self.lock["expected_kl"] and not all(lo <= x["kl"][t] <= hi for t, (lo, hi) in self.lock["expected_kl"][a].items())}
            if bad or worse or size != self.lock["expected_bytes"]:
                raise SystemExit(f"The tables are not as expected, do not train. Outside {bad}, worse than PQ at T = {worse}, bytes {size}")
        save_json(path, report)  # last: its presence means that every table is complete

    @torch.no_grad()
    def kl(self, arm: str) -> dict[str, float]:
        """T^2 KL(teacher || target) read back from the files, on every tenth batch of the first 30 epochs."""
        s = self.s
        lab = labels_of(arm, self.arm_dir(arm), self.every_crop() if arm == "vqsoft200" else s, self.device)
        full, temps = h.Labels("full", self.arm_dir("full"), s, self.device), (20.0,) if arm in VQ else TEMPS
        out, n = dict.fromkeys(temps, 0.0), 0
        for e in range(s.epochs):
            c = base.crops(s, e)
            for step in range(e % 10, s.steps, 10):
                b, row = base.batch_of(c, s, step, self.device), (e * s.steps + step) * s.batch
                for t in temps:
                    p = full.target(row, b, t)
                    out[t] += t * t * float((p * (p.clamp_min(1e-38).log() - lab.target(row, b, t).log())).sum())
                n += s.batch
        return {f"{t:.2f}": v / n for t, v in out.items()}

    def bench(self) -> None:
        """Speed with the files of ordinary PQ, and the plan of this test."""
        labels, plan = h.Labels, h.PLAN
        try:
            h.Labels, h.PLAN = (lambda arm, folder, s, device: labels(PQ, self.arm_dir(PQ), s, device)), PLAN
            super().bench()
        finally:
            h.Labels, h.PLAN = labels, plan

    def _recipe(self, arm: str) -> None:
        """What differs between arms in the training loop of run_lpqld_head_to_head.py."""
        h.temperature = (lambda e: 20.0) if arm in VQ else released_temperature
        h.schedule = (lambda s, e, seed: np.arange(e * s.steps, (e + 1) * s.steps)) if arm == "vqsoft200" else released_schedule

    def train(self) -> None:
        small, labels, stop, arm = self.s, h.Labels, h.stop_reason, self.a.arm
        self._recipe(arm)
        try:
            h.Labels, h.stop_reason = (VQLabels if arm in VQ else labels), lambda *_: None  # no stop depends on an accuracy
            self.s = self.every_crop() if arm == "vqsoft200" else small
            super().train()
        finally:
            self.s, h.Labels, h.stop_reason, h.temperature, h.schedule = small, labels, stop, released_temperature, released_schedule

    def score(self) -> None:
        done, tables, plan = self.results(), load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if not tables or not plan:
            raise SystemExit("Run the tables and bench stages first")
        for (arm, seed), x in done.items():
            want = {"labels_sha256": tables["arms"][arm]["sha256"], "crops_sha256": tables["every_crop_sha256" if arm == "vqsoft200" else "crops_sha256"],
                    "locked": self.locked, "code_sha256": self.lock.get("code_sha256"), "bytes": tables["arms"][arm]["bytes"]}
            wrong = [k for k, v in want.items() if x[k] != v]
            if wrong:
                raise SystemExit(f"{arm}, seed {seed}, does not belong to this test: {wrong}")
        r = score(done, self.lock.get("thresholds", THRESHOLDS), [tuple(x) for x in plan["runs"]])
        self.tick()
        r = {**r, "used": load_json(self.hours_file), "runs": [{k: v for k, v in x.items() if k not in ("loss", "student_temperatures")} for x in done.values()], "tables": tables, "plan": plan}
        save_json(os.path.join(self.work, "summary_schedule_code.json"), r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("runs", "tables", "plan")}, indent=1))


# --------------------------------------------------------------------------------------------------------------- rules
THRESHOLDS = {"over_pq": 1.0, "over_vqsoft": 1.0, "over_controls": 0.0, "known_pq": 30.06, "pq_within": 1.5, "published_vqsoft200": 14.0, "vqsoft_within": 3.0, "t95_4": 2.131846786326652}
PLAN = {"max_units": 40.0, "reserve_units": 0.3, "units_per_hour": {"L4": 2.73, "A100": 9.59},
        "order": [[PQ, 1], [OURS, 1], ["vqsoft100", 1], ["vqsoft200", 1], [MSE, 1], [LOW, 1], [PQ, 2], [OURS, 2], ["vqsoft100", 2], [MSE, 2], [LOW, 2],
                  [PQ, 3], [OURS, 3], ["vqsoft100", 3], [MSE, 3], [LOW, 3], [PQ, 4], [OURS, 4], [PQ, 5], [OURS, 5]],
        "drop_first": [[LOW, 3], [MSE, 3]]}


def score(done: dict[tuple[str, int], dict[str, Any]], t: dict[str, float], planned: list[tuple[str, int]]) -> dict[str, Any]:
    """PASS only if every planned run is there, the checks are valid and all rules hold. Differences are paired by seed."""
    acc: dict[str, dict[int, float]] = {}
    for (arm, seed), r in done.items():
        acc.setdefault(arm, {})[seed] = r["top1"]
    if set(done) - set(planned):
        raise SystemExit(f"Runs outside the plan: {sorted(set(done) - set(planned))}")
    size = {a: done[a, min(v)]["bytes"]["total"] for a, v in acc.items()}
    out: dict[str, Any] = {"accuracy": acc, "total_bytes": size}
    needed = list(planned) + [x for x in [(a, s) for a in (PQ, OURS) for s in SEEDS] + [("vqsoft100", s) for s in (1, 2, 3)] + [(MSE, 1), (MSE, 2), (LOW, 1), (LOW, 2), ("vqsoft200", 1)] if x not in planned]
    missing = [f"{a}_s{s}" for a, s in needed if (a, s) not in done]
    if missing:
        return {**out, "complete": False, "missing": missing, "verdict": "NOT FINISHED"}
    mean = {a: float(np.mean(list(v.values()))) for a, v in acc.items()}
    gap = {a: [acc[OURS][s] - v[s] for s in sorted(v)] for a, v in acc.items() if a not in (OURS, "vqsoft200")}
    margin = {a: float(np.mean(v)) for a, v in gap.items()}
    lower = margin[PQ] - t["t95_4"] * float(np.std(gap[PQ], ddof=1)) / math.sqrt(len(gap[PQ]))
    valid = {"ordinary_pq_as_before": abs(mean[PQ] - t["known_pq"]) <= t["pq_within"] + EPS, "vqsoft_rebuild": mean["vqsoft200"] >= t["published_vqsoft200"] - t["vqsoft_within"] - EPS}
    rules = {"1_beats_ordinary_pq": margin[PQ] >= t["over_pq"] - EPS and lower > 0, "2_beats_vqsoft": margin["vqsoft100"] >= t["over_vqsoft"] - EPS,
             "3_schedule_matters": min(margin[MSE], margin[LOW]) >= t["over_controls"] - EPS, "4_no_more_bytes": size[OURS] <= size[PQ]}
    verdict = "NOT VALID: " + ", ".join(k for k, v in valid.items() if not v) + " failed" if not all(valid.values()) else "PASS" if all(rules.values()) else "FAIL"
    return {**out, "complete": True, "verdict": verdict, "rules": rules, "valid": valid, "means": mean, "margins": margin, "margins_by_seed": gap, "lower_bound_over_pq": lower}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("images", "val", "labels", "tables", "bench", "students", "train", "score"))
    ap.add_argument("--work", required=True, help="kept between sessions")
    ap.add_argument("--local", required=True, help="fast local disk with 20 GB free")
    ap.add_argument("--image-dir")
    ap.add_argument("--val-source")
    ap.add_argument("--teacher", help="path of the torchvision ResNet-18 weights, downloaded if missing")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="640 images, 2 label epochs, 4 training epochs, any device")
    ap.add_argument("--stop-after", type=int, help="save and leave after this epoch, to test resuming")
    run = Run(ap.parse_args())
    try:
        getattr(run, run.a.stage)()
    finally:
        run.tick()  # time that ends in an error counts too


if __name__ == "__main__":
    main()
