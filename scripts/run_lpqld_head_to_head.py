#!/usr/bin/env python3
"""ImageNet-1K, 10 distilled images per class: class means plus a short code against LPQLD (arXiv 2604.18135) at equal bytes.

Every arm labels the same tenth of the crops (30 of 300 epochs, 2,340 batches) and trains with the recipe of the LPQLD
code release (commit 107c7a5): each epoch draws 78 of the 2,340 batches at random, AdamW 1e-3, weight decay 0.01, cosine
per epoch, and the label temperature falls from 20 by a factor 0.7 every 30 epochs, but not below 2.

    full           all 1,000 logits (FP16). The ceiling
    class_pq28     ours: one averaged row per class (INT8) and 28 one-byte codes per crop for the rest
    class_pq64     the same with 64 bytes per crop
    plain_pq31     no averages: 31 one-byte codes per crop for the whole logits
    class_mean     the averaged rows alone
    lpqld_top10    the 10 largest logits (FP16) and their classes (10 bits). Softmax over the kept logits, zero elsewhere,
    lpqld_top50    student temperature from a grid search on the last batch of the epoch before (their "calibrated alignment")

class_pq28 and plain_pq31 use the largest whole number of bytes per crop that keeps all files within those of lpqld_top10.
Crops, images, validation data, teacher and student come from the locked pilot (run_label_storage_pilot.py, not changed).
Small differences from the release: it stores 2,310 batches where every arm here has 2,340, it ranks the logits before
rounding them to FP16, and it trains in FP32 where every arm here uses bfloat16 autocast.
Rules: artifacts/prereg_lpqld_head_to_head.json. Stages as in the pilot: images val labels tables bench students train score.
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
import torch.nn.functional as F

from scripts import run_label_storage_pilot as base
from scripts.run_label_storage_pilot import EPS, K, EarlyStop, Setup, load_json, read, save_json, write

LOCK = os.path.join(_ROOT, "artifacts/prereg_lpqld_head_to_head.json")
ARMS = ("full", "class_pq28", "class_pq64", "plain_pq31", "class_mean", "lpqld_top10", "lpqld_top50")
SUB, WORDS = 8, 256  # directions per code byte, words per codebook
CKPT_EVERY = 100
T_START, T_STEP, T_GAMMA, T_MIN = 20.0, 30, 0.7, 2.0
GRID = np.linspace(0.01, 1, 100)
REPORT_T = (20.0, 7.0, 2.0)


def topk_of(arm: str) -> int:
    return int(arm.removeprefix("lpqld_top")) if arm.startswith("lpqld") else 0


def code_bytes(arm: str) -> int:
    return int(arm.split("_pq")[1]) if "_pq" in arm else 0


def temperature(epoch: int) -> float:
    """Label temperature. ``epoch`` counts from 0, and the released code counts from 1."""
    return max(T_START * T_GAMMA ** ((epoch + 1) // T_STEP), T_MIN)


def schedule(s: Setup, epoch: int, seed: int) -> np.ndarray:
    """The stored batches of one training epoch: a random draw without replacement, the same for every arm of a seed."""
    return np.argsort(base._uniform(s.crop_seed, epoch, 1000 + seed, s.epochs * s.steps), kind="stable")[: s.steps]


def schedule_hash(s: Setup, epochs: int, seeds: tuple[int, ...] = (1, 2)) -> str:
    return hashlib.sha256(b"".join(schedule(s, e, k).astype("<i4").tobytes() for k in seeds for e in range(epochs))).hexdigest()


def pack10(index: np.ndarray) -> np.ndarray:
    """Class indices as 10-bit numbers, each row filled up to whole bytes."""
    bits = (index[..., None].astype(np.uint16) >> np.arange(10, dtype=np.uint16)) & 1
    return np.packbits(bits.reshape(len(index), -1).astype(np.uint8), axis=1, bitorder="little")


def unpack10(packed: np.ndarray, k: int) -> np.ndarray:
    bits = np.unpackbits(packed, axis=1, bitorder="little", count=10 * k).reshape(len(packed), k, 10)
    return (bits.astype(np.int64) << np.arange(10)).sum(-1)


def groups(lam: np.ndarray, m: int) -> list[list[int]]:
    """Splits the first 8 m directions into m groups of 8 with similar products of variances (Ge et al., 2013)."""
    g: list[list[int]] = [[] for _ in range(m)]
    total, floor = np.zeros(m), math.log(max(float(lam[SUB * m - 1]), 1e-12))
    for k in range(SUB * m):
        q = min((q for q in range(m) if len(g[q]) < SUB), key=lambda q: total[q])
        g[q].append(k)
        total[q] += math.log(max(float(lam[k]), 1e-12)) - floor
    return g


def nearest(x: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.cdist(v, words).argmin(1) for v in x.split(1 << 16)])


def fit_code(r: torch.Tensor, m: int, gen: torch.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Product quantization on principal directions. Returns basis (INT8), its scales, codebooks (FP16) and codes."""
    lam, v = torch.linalg.eigh((r.T @ r / len(r)).double())
    v = v.flip(1).float()
    order = groups(lam.flip(0).cpu().numpy(), m)
    v = v[:, [k for g in order for k in g]]
    q, scale = base.int8_table(v.T)
    x, words, codes = r @ v, [], []
    for a in range(0, SUB * m, SUB):
        part = x[:, a : a + SUB]
        c = base.kmeans(part, WORDS, gen).half().float()
        words.append(c)
        codes.append(nearest(part, c).to(torch.uint8))
    return q.cpu().numpy(), scale.cpu().numpy(), torch.stack(words).half().cpu().numpy(), torch.stack(codes, 1).cpu().numpy()


class Labels:
    """Rebuilds the targets of a batch from the files of one arm, and from nothing else."""

    def __init__(self, arm: str, folder: str, s: Setup, device: torch.device) -> None:
        self.arm, self.s, self.k, self.m = arm, s, topk_of(arm), code_bytes(arm)
        get = lambda n, dtype, shape: torch.from_numpy(read(os.path.join(folder, n), dtype, shape)).to(device)  # noqa: E731
        if arm == "full":
            self.z = get("logits.f16", np.float16, (s.rows, K))
        if self.k:
            packed = read(os.path.join(folder, "index.u8"), np.uint8, (s.rows, math.ceil(10 * self.k / 8)))
            self.index = torch.from_numpy(unpack10(packed, self.k)).to(device)
            self.value = get("value.f16", np.float16, (s.rows, self.k))
        if arm.startswith("class"):
            self.table = get("rows.i8", np.int8, (K, K)).float() * get("scale.f32", np.float32, (K, 1))
        if self.m:
            self.basis = get("basis.i8", np.int8, (SUB * self.m, K)).float() * get("basis_scale.f32", np.float32, (SUB * self.m, 1))
            self.words = get("words.f16", np.float16, (self.m, WORDS, SUB)).float()
            self.codes = get("codes.u8", np.uint8, (s.rows, self.m))
            self.mean = get("mean.f16", np.float16, (K,)).float() if arm.startswith("plain") else None

    def logits(self, row: int, b: dict[str, Any]) -> torch.Tensor:
        """Dense arms: logits of the stored batch that starts at ``row``."""
        r = slice(row, row + self.s.batch)
        if self.arm == "full":
            return self.z[r].float()
        z = torch.zeros((), device=b["image"].device)
        if self.arm.startswith("class"):
            i = b["image"] // self.s.per_class
            z = b["share"] * self.table[i] + (1 - b["share"]) * self.table[i[b["partner"]]]
        if self.m:
            c = self.codes[r].long()
            z = z + self.words[torch.arange(self.m, device=c.device), c].reshape(len(c), -1) @ self.basis
            if self.mean is not None:
                z = z + self.mean
        return z

    def target(self, row: int, b: dict[str, Any], t: float) -> torch.Tensor:
        if not self.k:
            return torch.softmax(self.logits(row, b) / t, 1)
        r = slice(row, row + self.s.batch)
        p = torch.softmax(self.value[r].float() / t, 1)  # over the kept logits only, as "MR" in the released code
        return torch.zeros(len(p), K, device=p.device).scatter_(1, self.index[r], p)


def calibrate(out: torch.Tensor, q: torch.Tensor) -> float:
    """Student temperature for the next epoch: the grid value with the smallest KL on this batch (their Algorithm 1)."""
    return float(GRID[int(np.argmin([float(F.kl_div(torch.log_softmax(out / t, 1), q, reduction="batchmean")) for t in GRID]))])


class Run(base.Run):
    def __init__(self, a: argparse.Namespace) -> None:
        self.a, self.locked = a, not a.smoke
        self.s = Setup(images=640, epochs=2, batch=64) if a.smoke else Setup(epochs=30)
        self.epochs = 4 if a.smoke else 300
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.work, self.local = a.work, a.local
        os.makedirs(self.work, exist_ok=True)
        os.makedirs(self.local, exist_ok=True)
        self.lock = load_json(LOCK, {})
        self.price = 0.0
        if self.locked:
            if not self.lock:
                raise SystemExit(f"{os.path.relpath(LOCK, _ROOT)} is missing")
            for key, path in (("code_sha256", os.path.abspath(__file__)), ("base_sha256", os.path.abspath(base.__file__))):
                with open(path, "rb") as f:
                    if hashlib.sha256(f.read()).hexdigest() != self.lock[key]:
                        raise SystemExit(f"{os.path.basename(path)} is not the locked version")
            if self.device.type != "cuda":
                raise SystemExit("The locked test needs a CUDA GPU. Use --smoke elsewhere.")
            self.price = price_of(torch.cuda.get_device_name(), self.lock["plan"]["units_per_hour"])
        self.clock, self.hours_file = time.time(), os.path.join(self.work, "hours.json")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def tick(self) -> float:
        """Adds the time since the last call to the total of all sessions. Returns the paid units used so far."""
        now, d = time.time(), load_json(self.hours_file, {"hours": 0.0, "units": 0.0})
        h, self.clock = (now - self.clock) / 3600, now
        d = {"hours": d["hours"] + h, "units": d["units"] + h * self.price}
        save_json(self.hours_file, d)
        return d["units"]

    def check_crops(self) -> str:
        h = super().check_crops()
        if self.locked and schedule_hash(self.s, self.epochs) != self.lock["schedule_sha256"]:
            raise SystemExit("The order of the batches differs from the locked one")
        return h

    def arm_dir(self, arm: str) -> str:
        return os.path.join(self.local if arm == "full" else self.work, "labels", arm)

    # ---- tables
    def _rest(self, table: torch.Tensor | None) -> torch.Tensor:
        """Teacher logits with zero row mean, less the averaged rows if given."""
        out = []
        for _, x, i, j, w in self._chunks():
            i, j = i // self.s.per_class, j // self.s.per_class
            out.append(x if table is None else x - w * table[i] - (1 - w) * table[j])
        return torch.cat(out)

    def _put(self, arm: str, files: dict[str, np.ndarray]) -> None:
        self.seed_file(self.arm_dir(arm))
        for n, x in files.items():
            write(os.path.join(self.arm_dir(arm), n), x)

    @torch.no_grad()
    def tables(self) -> None:
        if self.locked and os.path.exists(os.path.join(self.work, "tables.json")):
            print("The tables are finished and stay as they are, because students and checkpoints depend on them")
            return
        s, crop_hash = self.s, self.check_crops()
        n_class = s.images // s.per_class
        table = torch.zeros(K, K, device=self.device)
        table[:n_class] = self._fit_rows(s.per_class, 1e-3, None)
        q, scale = base.int8_table(table)
        table, rows = q * scale, {"rows.i8": q.cpu().numpy(), "scale.f32": scale.cpu().numpy()}
        self._put("class_mean", rows)
        rest = self._rest(table)
        names = ("basis.i8", "basis_scale.f32", "words.f16", "codes.u8")
        for arm in ("class_pq28", "class_pq64"):
            gen = torch.Generator(device=self.device).manual_seed(0)
            self._put(arm, {**rows, **dict(zip(names, fit_code(rest, code_bytes(arm), gen)))})
        rest = self._rest(None)
        mean = rest.mean(0).half()
        gen = torch.Generator(device=self.device).manual_seed(0)
        self._put("plain_pq31", {"mean.f16": mean.cpu().numpy(), **dict(zip(names, fit_code(rest - mean.float(), code_bytes("plain_pq31"), gen)))})
        del rest
        full = np.memmap(os.path.join(self.arm_dir("full"), "logits.f16"), dtype=np.float16, mode="r", shape=(s.rows, K))
        for arm in ("lpqld_top10", "lpqld_top50"):
            index, value, per = [], [], s.steps * s.batch
            for a in range(0, s.rows, per):
                v, i = torch.from_numpy(np.array(full[a : a + per])).to(self.device).float().topk(topk_of(arm), 1)
                index.append(pack10(i.cpu().numpy()))
                value.append(v.half().cpu().numpy())
            self._put(arm, {"index.u8": np.concatenate(index), "value.f16": np.concatenate(value)})
        report: dict[str, Any] = {"crops_sha256": crop_hash, "rows": s.rows, "arms": {}}
        for arm in ARMS:
            d = self.arm_dir(arm)
            report["arms"][arm] = {"bytes": base.bytes_of(d, s), "sha256": base.file_hash(d), **self.fidelity(arm)}
            r = report["arms"][arm]
            print(f"{arm:12s} total {r['bytes']['total']:>11,} bytes  " + "  ".join(f"T={t}: KL {'inf' if v['kl'] is None else format(v['kl'], '.4f')}, signal lost {v['signal_lost']:.3f}" for t, v in r["at"].items()), flush=True)
        size = {a: x["bytes"]["total"] for a, x in report["arms"].items()}
        if self.locked:
            bad = base.outside({a: x["at"]["20"]["kl"] for a, x in report["arms"].items()}, self.lock["expected_kl"])
            if bad or size != self.lock["expected_bytes"]:
                raise SystemExit(f"The tables are not as expected, do not train. KL {bad}, bytes {size}")
            if max(size["class_pq28"], size["plain_pq31"]) > size["lpqld_top10"]:
                raise SystemExit("Our files are larger than those of LPQLD top-10")
        save_json(os.path.join(self.work, "tables.json"), report)  # last: its presence means that every table is complete

    def fidelity(self, arm: str) -> dict[str, Any]:
        """Read back from the files, on every tenth batch: T^2 KL(teacher || target), None if infinite, and the squared
        error of the target probabilities over that of a uniform target."""
        s, lab, full = self.s, Labels(arm, self.arm_dir(arm), self.s, self.device), Labels("full", self.arm_dir("full"), self.s, self.device)
        kl, err, ref, n = dict.fromkeys(REPORT_T, 0.0), dict.fromkeys(REPORT_T, 0.0), dict.fromkeys(REPORT_T, 0.0), 0
        for e in range(s.epochs):
            c = base.crops(s, e)
            for step in range(e % 10, s.steps, 10):
                b, row = base.batch_of(c, s, step, self.device), (e * s.steps + step) * s.batch
                if lab.k:  # the kept logits must be the teacher's own largest ones, bit for bit
                    z = full.logits(row, b)
                    if not torch.equal(z.gather(1, lab.index[row : row + s.batch]), z.topk(lab.k, 1).values) or not torch.equal(lab.value[row : row + s.batch].float(), z.topk(lab.k, 1).values):
                        raise SystemExit(f"{arm}: the stored logits differ from the teacher's")
                for t in REPORT_T:
                    p, q = full.target(row, b, t), lab.target(row, b, t)
                    kl[t] += float((p * (p.clamp_min(1e-38).log() - q.log())).sum()) * t * t
                    err[t] += float(((p - q) ** 2).sum())
                    ref[t] += float(((p - 1 / K) ** 2).sum())
                n += s.batch
        return {"at": {f"{t:g}": {"kl": kl[t] / n if math.isfinite(kl[t]) else None, "signal_lost": err[t] / ref[t]} for t in REPORT_T}}

    # ---- students
    def _step2(self, m: torch.nn.Module, opt: torch.optim.Optimizer, x: torch.Tensor, q: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = m(x)
        out = out.float()
        loss = F.kl_div(torch.log_softmax(out / t, 1), q, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach(), out.detach()

    def bench(self) -> None:
        s, images, arm = self.s, self.image_tensor(), "class_pq28"
        lab, crops = Labels(arm, self.arm_dir(arm), s, self.device), [base.crops(s, e) for e in range(s.epochs)]
        m, opt = self._student(0)
        m.train()
        warm, n, t0 = 20 if s.steps > 30 else 1, s.steps * min(4, self.epochs), 0.0
        for k in range(n):
            if k == warm:
                t0 = self._now()
            e, step = divmod(k % (s.epochs * s.steps), s.steps)
            b = base.batch_of(crops[e], s, step, self.device)
            self._step2(m, opt, base.render(images, b), lab.target((e * s.steps + step) * s.batch, b, 20.0), 20.0)
        rate = (n - warm) * s.batch / (self._now() - t0)
        t0 = self._now()
        self.accuracy(m)  # an untrained student, for the time only
        hours = 1.03 * self.epochs * s.steps * s.batch / rate / 3600 + 3 * (self._now() - t0) / 3600
        used, p = self.tick(), self.lock.get("plan", PLAN)
        plan = plan_for(hours * self.price, used, p)
        print(f"{rate:.0f} images/s, {60 * hours:.1f} minutes and {hours * self.price:.2f} units per student, {used:.2f} units used so far")
        path = os.path.join(self.work, "plan.json")
        speed = {"images_per_second": rate, "hours_per_student": hours, "units_per_student": hours * self.price, "gpu": torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu"}
        if self.locked and os.path.exists(path):
            print("The list of runs was fixed earlier and stays as it is. Only the speed is that of this GPU")
            plan = load_json(path)
        save_json(path, {**plan, **speed})
        print(json.dumps(load_json(path), indent=1))

    def train(self) -> None:
        s, arm, seed = self.s, self.a.arm, self.a.seed
        name, folder = f"{arm}_s{seed}", os.path.join(self.work, "students")
        out_file, slots = os.path.join(folder, name + ".json"), [os.path.join(folder, f"{name}.ckpt{k}") for k in range(2)]
        os.makedirs(folder, exist_ok=True)
        if os.path.exists(out_file):
            print(name, "is finished")
            return
        tables, plan = load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if not tables or not plan:
            raise SystemExit("Run the tables and bench stages first")
        if self.locked:
            if not plan["fits"]:
                raise EarlyStop("STOP: this GPU does not fit the budget. Ask before going on")
            if [arm, seed] not in plan["runs"]:
                raise SystemExit(f"{name} is not in the plan")
            stop = stop_reason(self.results(), arm, seed, self.lock["thresholds"])
            if stop:
                raise EarlyStop(stop)
        crop_hash, images = self.check_crops(), self.image_tensor()
        if arm == "full":  # not kept between machines, so it is rebuilt from the same crops and compared with a sample
            z = np.memmap(os.path.join(self.arm_dir(arm), "logits.f16"), dtype=np.float16, mode="r", shape=(s.rows, K))
            self.compare_probe(self.probe(z), os.path.join(self.work, "full_probe.f16"))
            label_hash = f"teacher logits of crops {crop_hash}"
        else:
            label_hash = base.file_hash(self.arm_dir(arm))
            if label_hash != tables["arms"][arm]["sha256"]:
                raise SystemExit(f"The label files of {arm} differ from the ones in tables.json")
        lab, crops = Labels(arm, self.arm_dir(arm), s, self.device), [base.crops(s, e) for e in range(s.epochs)]
        m, opt = self._student(seed)
        start, spent, log, taus, tau = 0, 0.0, [], [], 1.0
        for d in sorted((d for d in map(self._read_checkpoint, slots) if d), key=lambda d: -d["epoch"])[:1]:
            if d["labels"] != label_hash:
                raise SystemExit("The checkpoint was trained on other label files")
            m.load_state_dict(d["model"])
            opt.load_state_dict(d["opt"])
            start, spent, log, taus, tau = d["epoch"], d["seconds"], d["log"], d["taus"], d["tau"]
            print("resumed at epoch", start)
        if self.locked:
            used, need = self.tick(), plan["units_per_student"] * (1 - start / self.epochs)
            if used + need > plan["max_units"] + 0.1:
                raise EarlyStop(f"STOP: {used:.2f} units used and {need:.2f} needed for {name}. This would pass the budget. Ask before going on")
        for e in range(start, self.epochs):
            t0, t = time.time(), temperature(e)
            t_student = tau if lab.k else t  # dense labels: one temperature on both sides, as their runs without top-k
            for g in opt.param_groups:
                g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * e / self.epochs))
            m.train()
            total = torch.zeros((), device=self.device)
            for k in schedule(s, e, seed):
                le, step = divmod(int(k), s.steps)
                b = base.batch_of(crops[le], s, step, self.device)
                q = lab.target(int(k) * s.batch, b, t)
                loss, out = self._step2(m, opt, base.render(images, b), q, t_student)
                total += loss
            taus.append(t_student)
            if lab.k:
                tau = calibrate(out, q)  # output of the last batch before its update, as in the released code
            log.append(float(total) / s.steps)
            spent += time.time() - t0
            if not math.isfinite(log[-1]):
                raise SystemExit(f"The loss is not finite at epoch {e}")
            if ((e + 1) % CKPT_EVERY == 0 and e + 1 < self.epochs) or e + 1 == self.a.stop_after:  # the older slot is kept
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": e + 1, "seconds": spent, "log": log, "taus": taus, "tau": tau, "labels": label_hash}, slots[((e + 1) // CKPT_EVERY) % 2])
            if (e + 1) % 25 == 0 or e + 1 == self.epochs or e + 1 == self.a.stop_after:
                self.tick()
                print(f"[{name}] epoch {e + 1}/{self.epochs} loss {log[-1]:.5f} T {t:.2f} student T {t_student:.2f} {spent / 60:.1f} min", flush=True)
            if e + 1 == self.a.stop_after:
                return
        r = {"arm": arm, "seed": seed, "top1": self.accuracy(m), "loss": log, "student_temperatures": taus, "train_seconds": spent, "bytes": base.bytes_of(self.arm_dir(arm), s),
             "labels_sha256": label_hash, "crops_sha256": crop_hash, "code_sha256": self.lock.get("code_sha256"), "locked": self.locked, "torch": torch.__version__,
             "gpu": torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu", "commit": base._commit()}
        save_json(out_file, r)
        for f in slots:
            if os.path.exists(f):
                os.remove(f)
        self.tick()
        print(f"[{name}] top-1 {r['top1']:.2f}  {r['bytes']['total']:,} bytes  {spent / 60:.1f} min", flush=True)

    def score(self) -> None:
        done, tables, plan = self.results(), load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if not tables or not plan:
            raise SystemExit("Run the tables and bench stages first")
        for (arm, seed), x in done.items():
            want = {"labels_sha256": f"teacher logits of crops {tables['crops_sha256']}" if arm == "full" else tables["arms"][arm]["sha256"], "crops_sha256": tables["crops_sha256"],
                    "locked": self.locked, "code_sha256": self.lock.get("code_sha256"), "bytes": tables["arms"][arm]["bytes"]}
            wrong = [k for k, v in want.items() if x[k] != v]
            if wrong:
                raise SystemExit(f"{arm}, seed {seed}, does not belong to this test: {wrong}")
        r = score(done, self.lock.get("thresholds", THRESHOLDS), [tuple(x) for x in plan["runs"]])
        self.tick()
        r = {**r, "used": load_json(self.hours_file), "runs": [{k: v for k, v in x.items() if k not in ("loss", "student_temperatures")} for x in done.values()], "tables": tables, "plan": plan}
        save_json(os.path.join(self.work, "summary_lpqld_head_to_head.json"), r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("runs", "tables", "plan")}, indent=1))


# --------------------------------------------------------------------------------------------------------------- rules
THRESHOLDS = {"published_full": 32.7, "published_top10": 20.0, "published_top50": 27.3, "within": 3.0, "stop_extra": 1.0, "over_top10": 3.0, "over_top50": 0.0, "over_plain": 1.0}
BOTH = ("full", "class_pq28", "plain_pq31", "lpqld_top10", "lpqld_top50")  # the rules and the validity use both seeds of these
PLAN = {"max_units": 44.0, "reserve_units": 0.3, "units_per_hour": {"L4": 2.73, "A100": 9.59},
        "order": [["full", 1], ["lpqld_top10", 1], ["lpqld_top50", 1], ["class_pq28", 1], ["plain_pq31", 1], ["class_pq64", 1], ["class_mean", 1],
                  ["class_pq28", 2], ["lpqld_top10", 2], ["lpqld_top50", 2], ["plain_pq31", 2], ["full", 2], ["class_pq64", 2], ["class_mean", 2]],
        "drop_first": [["class_mean", 2], ["class_pq64", 2], ["class_mean", 1], ["class_pq64", 1]]}


def price_of(gpu: str, prices: dict[str, float]) -> float:
    for name, price in prices.items():
        if name in gpu.replace("-", " ").split():
            return price
    raise SystemExit(f"The lock has no price for this GPU: {gpu}")


def plan_for(units: float, used: float, plan: dict[str, Any]) -> dict[str, Any]:
    """Which runs fit the budget. Depends on speed and price only, never on accuracy."""
    order, dropped = [list(x) for x in plan["order"]], []
    cost = lambda: used + plan["reserve_units"] + units * len(order)  # noqa: E731
    for x in plan["drop_first"]:
        if cost() <= plan["max_units"]:
            break
        order.remove(list(x))
        dropped.append(list(x))
    return {"runs": order, "dropped": dropped, "units": round(cost(), 2), "max_units": plan["max_units"], "fits": cost() <= plan["max_units"]}


def stop_reason(done: dict[tuple[str, int], dict[str, Any]], arm: str, seed: int, t: dict[str, float]) -> str | None:
    """Early stops, only for a setting or a rival that clearly does not reproduce. They end the test as not valid.

    One seed must miss the limit of the mean by ``stop_extra`` more. The mean over both seeds decides in score()."""
    if (arm, seed) != ("full", 1) and ("full", 1) not in done:
        return "Train full, seed 1, first"
    for a, key in (("full", "published_full"), ("lpqld_top10", "published_top10"), ("lpqld_top50", "published_top50")):
        limit = t["within"] + t["stop_extra"]
        if (a, 1) in done and done[a, 1]["top1"] < t[key] - limit - EPS:
            return f"STOP: {a} at {done[a, 1]['top1']:.2f} is more than {limit:g} points below the published {t[key]:g}. Repair it first"
    return None


def score(done: dict[tuple[str, int], dict[str, Any]], t: dict[str, float], planned: list[tuple[str, int]]) -> dict[str, Any]:
    """PASS only if every planned run is there, the reproductions are valid and all rules hold. Means over seeds."""
    acc: dict[str, dict[int, float]] = {}
    for (arm, seed), r in done.items():
        acc.setdefault(arm, {})[seed] = r["top1"]
    if set(done) - set(planned):
        raise SystemExit(f"Runs outside the plan: {sorted(set(done) - set(planned))}")
    size = {a: done[a, min(v)]["bytes"]["total"] for a, v in acc.items()}
    out: dict[str, Any] = {"accuracy": acc, "total_bytes": size}
    needed = list(planned) + [(a, s) for a in BOTH for s in (1, 2) if (a, s) not in planned]
    missing = [f"{a}_s{s}" for a, s in needed if (a, s) not in done]
    if missing:
        stop = stop_reason(done, "", 0, t) if ("full", 1) in done else None
        return {**out, "complete": False, "missing": missing, "verdict": f"NOT VALID, stopped early. {stop}" if stop else "NOT FINISHED"}
    mean = {a: float(np.mean(list(v.values()))) for a, v in acc.items()}
    ours = mean["class_pq28"]
    valid = {"full_labels_reproduce": mean["full"] >= t["published_full"] - t["within"] - EPS,
             "lpqld_top10_reproduces": mean["lpqld_top10"] >= t["published_top10"] - t["within"] - EPS,
             "lpqld_top50_reproduces": mean["lpqld_top50"] >= t["published_top50"] - t["within"] - EPS}
    rules = {"1_beats_lpqld_top10": ours - mean["lpqld_top10"] >= t["over_top10"] - EPS,
             "2_matches_lpqld_top50": ours - mean["lpqld_top50"] >= t["over_top50"] - EPS,
             "3_averages_help": ours - mean["plain_pq31"] >= t["over_plain"] - EPS,
             "4_no_more_bytes_than_lpqld_top10": max(size["class_pq28"], size["plain_pq31"]) <= size["lpqld_top10"]}
    verdict = "NOT VALID: " + ", ".join(k for k, v in valid.items() if not v) + " failed" if not all(valid.values()) else "PASS" if all(rules.values()) else "FAIL"
    return {**out, "complete": True, "verdict": verdict, "rules": rules, "valid": valid, "means": mean,
            "margins": {a: ours - mean[a] for a in mean if a != "class_pq28"}, "margin_over_published": {"top10": ours - t["published_top10"], "top50": ours - t["published_top50"]}}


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
    a = ap.parse_args()
    run = Run(a)
    try:
        getattr(run, a.stage)()
    finally:
        run.tick()  # time that ends in an error counts too


if __name__ == "__main__":
    main()
