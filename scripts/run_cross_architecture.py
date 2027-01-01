#!/usr/bin/env python3
"""Other student networks, and a small teacher instead of stored labels. ImageNet-1K, 10 distilled images per class.

Part A: do the label codes keep their lead over LPQLD (arXiv 2604.18135) when MobileNetV2 or ResNet-50 is trained?
Part B: does the code fitted at T=2 train better students than ordinary product quantization on these networks?
Part C: the ResNet-18 teacher itself takes 11.7 MB in INT8. What do accuracy and time look like if it is sent instead?

    plain_pq31      ordinary PQ, 31 one-byte codes per crop, 9.66 MB
    plain_low_pq31  the same format, fitted to the KL at T=2, 9.66 MB
    lpqld_top10     LPQLD at 9.88 MB
    lpqld_top50     LPQLD at 48.8 MB
    live_int8       no stored labels. The INT8 teacher labels new crops in every one of the 300 epochs

Images, crops, validation data and recipe are those of run_lpqld_head_to_head.py (locked, not changed), which follows the
LPQLD code release. Its script trains ResNet-18 only, and its training code takes other networks with the same settings.
Here those settings are used unchanged for every network. The label files are the very
files of the two earlier ImageNet tests, checked by their hash, so nothing is fitted again. ResNet-18 was trained on
them before. Its accuracies come from artifacts/summary_lpqld_head_to_head.json and summary_schedule_code.json.

The teacher is stored as INT8 weights with one scale per output channel and batch norm folded in, and it runs in FP16.
INT8 arithmetic could be faster, so the speed stage also reports the time with one constant target.
Rules: artifacts/prereg_cross_architecture.json. Stages: images val labels(smoke only) tables speed students train score.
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
import torchvision

from scripts import run_label_storage_pilot as base
from scripts import run_lpqld_head_to_head as h
from scripts import run_schedule_code as q
from scripts.run_label_storage_pilot import EPS, K, EarlyStop, Setup, load_json, read, save_json

LOCK = os.path.join(_ROOT, "artifacts/prereg_cross_architecture.json")
PQ, LOW, TOP10, TOP50, LIVE = "plain_pq31", "plain_low_pq31", "lpqld_top10", "lpqld_top50", "live_int8"
STORED = (PQ, LOW, TOP10, TOP50)
ARMS = (*STORED, LIVE)
MODELS = ("resnet18", "mobilenet_v2", "resnet50")
NEW = ("mobilenet_v2", "resnet50")
SEEDS = (1, 2, 3)
EARLIER = {"summary_lpqld_head_to_head.json": (TOP10, TOP50), "summary_schedule_code.json": (PQ, LOW)}


def run_name(model: str, arm: str, seed: int) -> str:
    return f"{model}__{arm}_s{seed}"


# -------------------------------------------------------------------------------------------------------- INT8 teacher
def layers(model: torch.nn.Module) -> list[tuple[torch.nn.Module, str, torch.nn.Module | None]]:
    """(parent, attribute, batch norm) of every convolution and of the last layer, in a fixed order."""
    out: list[tuple[torch.nn.Module, str, torch.nn.Module | None]] = [(model, "conv1", model.bn1)]
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        for b in stage:
            out += [(b, "conv1", b.bn1), (b, "conv2", b.bn2)]
            if b.downsample is not None:
                out.append((b.downsample, "0", b.downsample[1]))
    return [*out, (model, "fc", None)]


def teacher_files(model: torch.nn.Module, bits: int = 8) -> dict[str, np.ndarray]:
    """ResNet-18 as integer weights with one scale and one bias per output channel. Batch norm is folded in, in FP64."""
    weights, scales, biases, top = [], [], [], 2 ** (bits - 1) - 1
    for parent, name, bn in layers(model):
        m = getattr(parent, name)
        w = m.weight.detach().cpu().double()
        b = torch.zeros(len(w), dtype=torch.float64) if m.bias is None else m.bias.detach().cpu().double()
        if bn is not None:
            g = bn.weight.detach().cpu().double() / (bn.running_var.cpu().double() + bn.eps).sqrt()
            w, b = w * g.reshape(-1, 1, 1, 1), bn.bias.detach().cpu().double() - g * bn.running_mean.cpu().double()
        scale = (w.flatten(1).abs().amax(1).clamp_min(1e-12) / top).float()
        weights.append((w / scale.double().reshape(-1, *[1] * (w.ndim - 1))).round().clamp(-top, top).to(torch.int8).flatten().numpy())
        scales.append(scale.numpy())
        biases.append(b.float().numpy())
    return {"weights.i8": np.concatenate(weights), "scales.f32": np.concatenate(scales), "biases.f32": np.concatenate(biases)}


def teacher_from(files: dict[str, np.ndarray], device: torch.device) -> torch.nn.Module:
    """A ResNet-18 without batch norm that is built from the three files alone. FP16 on a GPU."""
    m, a, c = torchvision.models.resnet18(), 0, 0
    for parent, name, bn in layers(m):
        old = getattr(parent, name)
        n, ch = old.weight.numel(), len(old.weight)
        w = torch.from_numpy(files["weights.i8"][a : a + n].copy()).reshape(old.weight.shape).float()
        w = w * torch.from_numpy(files["scales.f32"][c : c + ch].copy()).reshape(-1, *[1] * (w.ndim - 1))
        new = old if bn is None else torch.nn.Conv2d(old.in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=True)
        new.weight.data, new.bias.data = w, torch.from_numpy(files["biases.f32"][c : c + ch].copy())
        setattr(parent, name, new)
        a, c = a + n, c + ch
        if name == "0":
            parent[1] = torch.nn.Identity()
        elif bn is not None:
            setattr(parent, name.replace("conv", "bn"), torch.nn.Identity())
    if (a, c, c) != tuple(len(files[f]) for f in ("weights.i8", "scales.f32", "biases.f32")):
        raise SystemExit("The teacher files do not have the size of a ResNet-18")
    m = m.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
    return m.half() if device.type == "cuda" else m


def read_teacher(folder: str) -> dict[str, np.ndarray]:
    return {"weights.i8": read(os.path.join(folder, "weights.i8"), np.int8, (-1,)), **{n: read(os.path.join(folder, n), np.float32, (-1,)) for n in ("scales.f32", "biases.f32")}}


# ---------------------------------------------------------------------------------------------------- sources of labels
class Stored:
    """Targets from the files of one arm, for batches drawn at random from the stored tenth of the crops."""

    def __init__(self, arm: str, folder: str, s: Setup, device: torch.device) -> None:
        self.s, self.device, self.lab = s, device, h.Labels(arm, folder, s, device)
        self.crops, self.top_k = [base.crops(s, e) for e in range(s.epochs)], bool(self.lab.k)

    def batches(self, epoch: int, seed: int) -> np.ndarray:
        return h.schedule(self.s, epoch, seed)

    def batch(self, k: int) -> dict[str, Any]:
        e, step = divmod(k, self.s.steps)
        return base.batch_of(self.crops[e], self.s, step, self.device)

    def target(self, k: int, b: dict[str, Any], x: torch.Tensor, t: float) -> torch.Tensor:
        return self.lab.target(k * self.s.batch, b, t)


class Live:
    """Targets from the INT8 teacher, for new crops in every epoch. The first 30 epochs have the crops of the stored arms."""

    top_k = False

    def __init__(self, folder: str, s: Setup, device: torch.device) -> None:
        self.s, self.device, self.now = s, device, (-1, {})
        self.teacher = teacher_from(read_teacher(folder), device)

    def batches(self, epoch: int, seed: int) -> np.ndarray:
        return np.arange(epoch * self.s.steps, (epoch + 1) * self.s.steps)

    def batch(self, k: int) -> dict[str, Any]:
        e, step = divmod(k, self.s.steps)
        if self.now[0] != e:
            self.now = (e, base.crops(self.s, e))
        return base.batch_of(self.now[1], self.s, step, self.device)

    @torch.no_grad()
    def target(self, k: int, b: dict[str, Any], x: torch.Tensor, t: float) -> torch.Tensor:
        return torch.softmax(self.teacher(x.half() if self.device.type == "cuda" else x).float() / t, 1)


class Free(Stored):
    """For the speed stage only: one constant target, so that labels cost almost no time."""

    def __init__(self, folder: str, s: Setup, device: torch.device) -> None:
        super().__init__(PQ, folder, s, device)
        self.constant = self.lab.target(0, self.batch(0), 20.0)

    def target(self, k: int, b: dict[str, Any], x: torch.Tensor, t: float) -> torch.Tensor:
        return self.constant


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
            for key, path in (("code_sha256", __file__), ("schedule_code_sha256", q.__file__), ("recipe_sha256", h.__file__), ("base_sha256", base.__file__)):
                with open(os.path.abspath(path), "rb") as f:
                    if hashlib.sha256(f.read()).hexdigest() != self.lock[key]:
                        raise SystemExit(f"{os.path.basename(path)} is not the locked version")
            if self.device.type != "cuda":
                raise SystemExit("The locked test needs a CUDA GPU. Use --smoke elsewhere.")
            self.price = float(os.environ.get("GPU_RATE") or 0) or h.price_of(torch.cuda.get_device_name(), self.lock["plan"]["units_per_hour"])
        self.clock, self.hours_file = time.time(), os.path.join(self.work, "hours.json")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def gpu(self) -> str:
        return torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu"

    def every_crop(self) -> Setup:
        return Setup(self.s.images, self.s.per_class, self.epochs, self.s.batch, self.s.crop_seed)

    def check_crops(self) -> dict[str, str]:
        """Hashes of the stored crops, of those of all 300 epochs, and of the random order of the stored batches."""
        got = {"crops_sha256": base.crops_hash(self.s), "every_crop_sha256": base.crops_hash(self.every_crop()), "schedule_sha256": h.schedule_hash(self.s, self.epochs, SEEDS)}
        wrong = [k for k, v in got.items() if self.locked and v != self.lock[k]]
        if wrong:
            raise SystemExit(f"Not the locked crops or order: {wrong}")
        return got

    def source(self, arm: str) -> Stored | Live:
        return Live(self.arm_dir(arm), self.every_crop(), self.device) if arm == LIVE else Stored(arm, self.arm_dir(arm), self.s, self.device)

    def network(self, model: str, seed: int) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
        """As in the pilot, which has ResNet-18 only."""
        torch.manual_seed(seed)
        m = getattr(torchvision.models, model)(weights=None, num_classes=K).to(self.device, memory_format=torch.channels_last)
        decay = [p for n, p in m.named_parameters() if "weight" in n and p.ndim > 1]
        rest = [p for n, p in m.named_parameters() if not ("weight" in n and p.ndim > 1)]
        return m, torch.optim.AdamW([{"params": decay}, {"params": rest, "weight_decay": 0.0}], lr=1e-3, weight_decay=0.01, fused=self.device.type == "cuda")

    def labels(self) -> None:
        if self.locked:
            raise SystemExit("The locked test reads the label files of the earlier tests")
        super().labels()

    def _smoke_files(self) -> None:
        """Small label files for the smoke test, made by the code that made the real ones."""
        z = self._rest(None)
        mean = z.mean(0).half()
        start = dict(zip(q.FILES, h.fit_code(z - mean.float(), 31, torch.Generator(device=self.device).manual_seed(0))))
        self._put(PQ, {"mean.f16": mean.cpu().numpy(), **start})
        self._put(LOW, {"mean.f16": mean.cpu().numpy(), **q.optimize(z, mean.float(), start, q.WEIGHTS[LOW], 1)})
        for arm in (TOP10, TOP50):
            v, i = z.topk(h.topk_of(arm), 1)
            self._put(arm, {"index.u8": h.pack10(i.cpu().numpy()), "value.f16": v.half().cpu().numpy()})

    def write_teacher(self, original: torch.nn.Module) -> None:
        stored = self.s
        try:
            self.s = self.every_crop()  # the crop record of this arm covers all 300 epochs
            self._put(LIVE, teacher_files(original))
        finally:
            self.s = stored

    def tables(self) -> None:
        """Checks the label files, writes the INT8 teacher and compares it with the original one."""
        path = os.path.join(self.work, "tables.json")
        if self.locked and os.path.exists(path):
            print("The tables are finished and stay as they are")
            return
        report: dict[str, Any] = {**self.check_crops(), "arms": {}, "teacher": {}}
        if not self.locked:
            self._smoke_files()
        original = self.teacher()
        self.write_teacher(original)
        for arm in ARMS:
            d = self.arm_dir(arm)
            report["arms"][arm] = {"sha256": base.file_hash(d), "bytes": base.bytes_of(d, self.every_crop() if arm == LIVE else self.s)}
            print(f"{arm:15s} {report['arms'][arm]['bytes']['total']:>11,} bytes  {report['arms'][arm]['sha256'][:12]}")
        wrong = [a for a in ARMS if self.locked and (report["arms"][a]["sha256"], report["arms"][a]["bytes"]["total"]) != (self.lock["files"][a]["sha256"], self.lock["files"][a]["bytes"])]
        if wrong:
            raise SystemExit(f"Not the locked files: {wrong}")
        for bits in (8, 6, 5, 4):  # only 8 is used for training. The others show how small the teacher could get
            f = read_teacher(self.arm_dir(LIVE)) if bits == 8 else teacher_files(original, bits)
            small = teacher_from(f, self.device)
            report["teacher"][f"{bits}_bits"] = {"bytes": math.ceil(len(f["weights.i8"]) * bits / 8) + f["scales.f32"].nbytes + f["biases.f32"].nbytes, "top1": self.accuracy(_Half(small)), "kl": self._teacher_kl(original, small)}
            print(f"teacher with {bits} bits: {report['teacher'][f'{bits}_bits']}", flush=True)
        report["teacher"]["original_top1"] = self.accuracy(original)
        t8 = report["teacher"]["8_bits"]
        if self.locked and (abs(t8["top1"] - report["teacher"]["original_top1"]) > 0.5 or t8["kl"]["20"] > 0.05):
            raise SystemExit(f"The INT8 teacher is not faithful: {report['teacher']}")
        save_json(path, report)

    @torch.no_grad()
    def _teacher_kl(self, original: torch.nn.Module, small: torch.nn.Module) -> dict[str, float]:
        """T^2 KL between the targets of both teachers, on the first batch of each of the first 30 epochs."""
        out, images = {"20": 0.0, "2": 0.0}, self.image_tensor()
        for e in range(self.s.epochs):
            x = base.render(images, base.batch_of(base.crops(self.s, e), self.s, 0, self.device))
            a, b = original(x).float(), small(x.half() if self.device.type == "cuda" else x).float()
            for t in out:
                p, r = torch.log_softmax(a / float(t), 1), torch.log_softmax(b / float(t), 1)
                out[t] += float((p.exp() * (p - r)).sum(1).mean()) * float(t) ** 2 / self.s.epochs
        return out

    # ---- training
    def epoch(self, m: torch.nn.Module, opt: torch.optim.Optimizer, src: Stored | Live, images: torch.Tensor, e: int, seed: int, tau: float) -> tuple[torch.Tensor, float, float]:
        """One epoch of the recipe. Returns the summed loss, the student temperature used, and the one for the next epoch."""
        t = h.temperature(e)
        t_student = tau if src.top_k else t
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * e / self.epochs))
        m.train()
        total = torch.zeros((), device=self.device)
        for k in src.batches(e, seed):
            b = src.batch(int(k))
            x = base.render(images, b)
            p = src.target(int(k), b, x, t)
            loss, out = self._step2(m, opt, x, p, t_student)
            total += loss
        return total, t_student, h.calibrate(out, p) if src.top_k else tau

    def speed(self) -> None:
        """Training speed of every network with every kind of label, the cost of the labels alone, and the plan."""
        images, name = self.image_tensor(), self.gpu().replace(" ", "_")
        path, reps = os.path.join(self.work, f"speed_{name}.json"), 1 if self.a.smoke else 3
        every = {"free": lambda: Free(self.arm_dir(PQ), self.s, self.device), **{a: (lambda a=a: self.source(a)) for a in (PQ, TOP10, LIVE)}}
        out: dict[str, Any] = {"gpu": self.gpu(), "torch": torch.__version__, "seconds_per_epoch": {}, "labels_alone": {}}
        sources = {n: f() for n, f in every.items()}
        for model in MODELS:
            m, opt = self.network(model, 0)
            seen: dict[str, list[float]] = {n: [] for n in sources}
            for r in range(reps + 1):  # the first round warms up
                for n, src in sources.items():  # interleaved, so that a slow minute does not hit one arm
                    src.batch(int(src.batches(r, 1)[0]))  # the crop numbers of the epoch are ready, for every source
                    t0 = self._now()
                    self.epoch(m, opt, src, images, r, 1, 1.0)
                    if r or self.a.smoke:
                        seen[n].append(self._now() - t0)
            out["seconds_per_epoch"][model] = {n: {"median": float(np.median(v)), "all": v} for n, v in seen.items()}
            t0 = self._now()
            self.accuracy(m)  # a student trained on a few batches only, for the time only
            out["seconds_per_epoch"][model]["validation"] = self._now() - t0
            del m, opt
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            print(model, {n: round(v["median"], 2) for n, v in out["seconds_per_epoch"][model].items() if n != "validation"}, flush=True)
        out["labels_alone"] = self._labels_alone(images, sources)
        save_json(path, out)
        self._plan(out)

    @torch.no_grad()
    def _labels_alone(self, images: torch.Tensor, sources: dict[str, Any]) -> dict[str, float]:
        s, out = self.s, {}
        pq, live = sources[PQ], sources[LIVE]
        b = pq.batch(0)
        x = base.render(images, b)
        for n, src in ((PQ, pq), (TOP10, sources[TOP10]), (LIVE, live)):
            for k in range(60):
                if k == 10:
                    t0 = self._now()
                src.target(37 * k % (s.epochs * s.steps), b, x, 20.0)  # another stored batch each time
            out[f"ms_per_batch_{n}"] = (self._now() - t0) / 50 * 1000
        t0 = self._now()  # the receiver could also label the stored tenth of the crops once, and keep the logits
        for e in range(s.epochs):
            keep = [live.teacher((lambda v: v.half() if self.device.type == "cuda" else v)(base.render(images, base.batch_of(pq.crops[e], s, step, self.device)))).half() for step in range(s.steps)]
        out["seconds_to_label_the_stored_crops_once"] = self._now() - t0
        del keep
        return out

    def _plan(self, speed: dict[str, Any]) -> None:
        sec = speed["seconds_per_epoch"]
        hours = {m: {kind: (1.03 * self.epochs * sec[m][n]["median"] + 3 * sec[m]["validation"]) / 3600 for kind, n in (("stored", TOP10), ("live", LIVE))} for m in MODELS}
        used, path = self.tick(), os.path.join(self.work, "plan.json")
        if self.locked and self.results() and not os.path.exists(path):
            raise SystemExit("Students are finished but their plan is missing. Restore plan.json first")
        plan = plan_for(hours, self.price, used, self.lock.get("plan", PLAN))
        if self.locked and os.path.exists(path):
            print("The list of runs was fixed earlier and stays as it is. Only the speed is that of this GPU")
            plan = load_json(path)
        save_json(path, {**plan, "hours": hours, "gpu": speed["gpu"]})
        print(json.dumps(load_json(path), indent=1), f"\n{used:.2f} units used so far")

    def train(self) -> None:
        model, arm, seed = self.a.model, self.a.arm, self.a.seed
        name, folder = run_name(model, arm, seed), os.path.join(self.work, "students")
        out_file, slots = os.path.join(folder, name + ".json"), [os.path.join(folder, f"{name}.ckpt{k}") for k in range(2)]
        os.makedirs(folder, exist_ok=True)
        if os.path.exists(out_file):
            print(name, "is finished")
            return
        tables, plan = load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if not tables or not plan:
            raise SystemExit("Run the tables and speed stages first")
        if self.locked:
            if not plan["fits"]:
                raise EarlyStop("STOP: this GPU does not fit the budget. Ask before going on")
            if [model, arm, seed] not in plan["runs"]:
                raise SystemExit(f"{name} is not in the plan")
        label_hash = base.file_hash(self.arm_dir(arm))
        if label_hash != tables["arms"][arm]["sha256"]:
            raise SystemExit(f"The files of {arm} differ from the ones in tables.json")
        m, opt = self.network(model, seed)
        start, spent, log, taus, tau = 0, 0.0, [], [], 1.0
        for d in sorted((d for d in map(self._read_checkpoint, slots) if d), key=lambda d: -d["epoch"])[:1]:
            if d["labels"] != label_hash:
                raise SystemExit("The checkpoint was trained on other label files")
            m.load_state_dict(d["model"])
            opt.load_state_dict(d["opt"])
            torch.set_rng_state(d["rng"].cpu())  # MobileNetV2 has dropout
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(d["cuda_rng"].cpu())
            start, spent, log, taus, tau = d["epoch"], d["seconds"], d["log"], d["taus"], d["tau"]
            print("resumed at epoch", start)
        if self.locked:
            left = plan["hours"][model]["live" if arm == LIVE else "stored"] * (1 - start / self.epochs)
            used = self.tick()
            if used + left * self.price > self.lock["plan"]["stop_units"]:
                raise EarlyStop(f"STOP: {used:.2f} units used and {left * self.price:.2f} needed for {name}. This would pass the budget. Ask before going on")
            if time.time() + left * 3600 > float(os.environ.get("RUN_UNTIL") or math.inf):
                raise EarlyStop(f"HANDOVER: {name} would not finish before this machine ends")
        crops, images, src = self.check_crops(), self.image_tensor(), self.source(arm)
        for e in range(start, self.epochs):
            t0 = time.time()
            total, t_student, tau = self.epoch(m, opt, src, images, e, seed, tau)
            taus.append(t_student)
            log.append(float(total) / self.s.steps)
            spent += time.time() - t0
            if not math.isfinite(log[-1]):
                raise SystemExit(f"The loss is not finite at epoch {e}")
            if ((e + 1) % h.CKPT_EVERY == 0 and e + 1 < self.epochs) or e + 1 == self.a.stop_after:  # the older slot is kept
                rng = {"rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if self.device.type == "cuda" else None}
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": e + 1, "seconds": spent, "log": log, "taus": taus, "tau": tau, "labels": label_hash, **rng}, slots[((e + 1) // h.CKPT_EVERY) % 2])
            if (e + 1) % 25 == 0 or e + 1 == self.epochs or e + 1 == self.a.stop_after:
                self.tick()
                print(f"[{name}] epoch {e + 1}/{self.epochs} loss {log[-1]:.5f} T {h.temperature(e):.2f} student T {t_student:.2f} {spent / 60:.1f} min", flush=True)
            if e + 1 == self.a.stop_after:
                return
        r = {"model": model, "arm": arm, "seed": seed, "top1": self.accuracy(m), "loss": log, "student_temperatures": taus, "train_seconds": spent, "bytes": tables["arms"][arm]["bytes"],
             "labels_sha256": label_hash, "crops_sha256": crops["every_crop_sha256" if arm == LIVE else "crops_sha256"], "code_sha256": self.lock.get("code_sha256"), "locked": self.locked,
             "torch": torch.__version__, "gpu": self.gpu(), "commit": base._commit()}
        save_json(out_file, r)
        for f in slots:
            if os.path.exists(f):
                os.remove(f)
        self.tick()
        print(f"[{name}] top-1 {r['top1']:.2f}  {r['bytes']['total']:,} bytes  {spent / 60:.1f} min", flush=True)

    def students(self) -> None:
        plan, stop = load_json(os.path.join(self.work, "plan.json")), None
        if not plan:
            raise SystemExit("Run the speed stage first")
        for self.a.model, self.a.arm, self.a.seed in plan["runs"]:
            try:
                self.train()
            except EarlyStop as e:  # anything else is a failure and ends the program with an error
                stop = str(e)
                print(stop)
                break
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        save_json(os.path.join(self.work, "stop.json"), {"stop": stop})
        self.score()

    def results(self) -> dict[tuple[str, str, int], dict[str, Any]]:  # type: ignore[override]
        folder = os.path.join(self.work, "students")
        found = [load_json(os.path.join(folder, n)) for n in sorted(os.listdir(folder)) if n.endswith(".json")] if os.path.isdir(folder) else []
        return {(r["model"], r["arm"], r["seed"]): r for r in found}

    def score(self) -> None:
        done, tables, plan = self.results(), load_json(os.path.join(self.work, "tables.json")), load_json(os.path.join(self.work, "plan.json"))
        if not tables or not plan:
            raise SystemExit("Run the tables and speed stages first")
        for key, x in done.items():
            want = {"labels_sha256": tables["arms"][key[1]]["sha256"], "crops_sha256": tables["every_crop_sha256" if key[1] == LIVE else "crops_sha256"], "locked": self.locked,
                    "code_sha256": self.lock.get("code_sha256"), "bytes": tables["arms"][key[1]]["bytes"]}
            wrong = [k for k, v in want.items() if x[k] != v]
            if wrong:
                raise SystemExit(f"{run_name(*key)} does not belong to this test: {wrong}")
        speed = [load_json(os.path.join(self.work, n)) for n in sorted(os.listdir(self.work)) if n.startswith("speed_") and n.endswith(".json")]
        r = score(done, self.lock.get("thresholds", THRESHOLDS), [tuple(x) for x in plan["runs"]], earlier_resnet18(), speed)
        self.tick()
        r = {**r, "used": load_json(self.hours_file), "runs": [{k: v for k, v in x.items() if k not in ("loss", "student_temperatures")} for x in done.values()], "tables": tables, "plan": plan, "speed": speed}
        save_json(os.path.join(self.work, "summary_cross_architecture.json"), r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("runs", "tables", "plan", "speed")}, indent=1))


class _Half(torch.nn.Module):
    """Lets the accuracy function of the pilot feed a model in FP16."""

    def __init__(self, m: torch.nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x.half() if x.device.type == "cuda" else x)


# --------------------------------------------------------------------------------------------------------------- rules
THRESHOLDS = {"over_top10": 3.0, "over_top50": 0.0, "teacher_lead": 1.0, "teacher_slowdown": 1.5, "published_full_resnet18": 34.6}
T95 = {1: 6.313751514675043, 2: 2.919985580353725, 3: 2.3533634348018264, 4: 2.13184678632665, 5: 2.015048372669157}  # one-sided, by degrees of freedom
_MB, _R50, _R18 = "mobilenet_v2", "resnet50", "resnet18"
PLAN: dict[str, Any] = {
    "max_units": 78.0, "stop_units": 82.0, "reserve_units": 1.5, "units_per_hour": {"L4": 2.73, "A100": 9.59},
    "order": [*([_MB, a, 1] for a in (PQ, TOP10, LOW, LIVE, TOP50)), [_R18, LIVE, 1], *([_R50, a, 1] for a in (PQ, TOP10, LOW, LIVE, TOP50)),
              *([_MB, a, 2] for a in (PQ, TOP10, LOW)), *([_R50, a, 2] for a in (PQ, TOP10, LOW)),
              # from here on only as far as the budget goes
              [_R18, LIVE, 2], [_MB, PQ, 3], [_MB, LOW, 3], [_MB, TOP10, 3], [_MB, LIVE, 2], [_MB, TOP50, 2], [_R50, LIVE, 2],
              [_R50, PQ, 3], [_R50, LOW, 3], [_R50, TOP10, 3], [_R18, LIVE, 3], [_R50, TOP50, 2]]}
OPTIONAL = 12
PLAN["drop_first"] = PLAN["order"][:-OPTIONAL - 1 : -1]
MUST = [tuple(r) for r in PLAN["order"] if r not in PLAN["drop_first"]]  # no verdict without these


def earlier_resnet18() -> dict[str, dict[int, float]]:
    """ResNet-18 students of the two earlier tests, trained with the same files and recipe."""
    out: dict[str, dict[int, float]] = {}
    for name, arms in EARLIER.items():
        acc = load_json(os.path.join(_ROOT, "artifacts", name))["accuracy"]
        out.update({a: {int(s): v for s, v in acc[a].items()} for a in arms})
    return out


def plan_for(hours: dict[str, dict[str, float]], price: float, used: float, plan: dict[str, Any]) -> dict[str, Any]:
    """Which runs fit the budget. Depends on speed and price only, never on accuracy."""
    order, dropped = [list(x) for x in plan["order"]], []
    cost = lambda: used + plan["reserve_units"] + price * sum(hours[m]["live" if a == LIVE else "stored"] for m, a, _ in order)  # noqa: E731
    for x in plan["drop_first"]:
        if cost() <= plan["max_units"]:
            break
        order.remove(list(x))
        dropped.append(list(x))
    return {"runs": order, "dropped": dropped, "units": round(cost(), 2), "max_units": plan["max_units"], "fits": cost() <= plan["max_units"]}


def lower_bound(x: list[float]) -> float:
    return float(np.mean(x)) - T95[len(x) - 1] * float(np.std(x, ddof=1)) / math.sqrt(len(x))


def score(done: dict[tuple[str, str, int], dict[str, Any]], t: dict[str, float], planned: list[tuple[str, str, int]], before: dict[str, dict[int, float]], speed: list[dict[str, Any]]) -> dict[str, Any]:
    """Three separate verdicts. Differences are paired by seed, which sets the first weights and the order of the batches."""
    acc: dict[str, dict[str, dict[int, float]]] = {}
    for (model, arm, seed), r in done.items():
        acc.setdefault(model, {}).setdefault(arm, {})[seed] = r["top1"]
    if set(done) - set(planned):
        raise SystemExit(f"Runs outside the plan: {sorted(set(done) - set(planned))}")
    out: dict[str, Any] = {"accuracy": acc, "resnet18_before": before}
    missing = [run_name(*x) for x in [*planned, *(x for x in MUST if x not in planned)] if x not in done]
    if missing:
        return {**out, "complete": False, "missing": missing, "verdict": "NOT FINISHED"}
    everything = {m: {**(before if m == "resnet18" else {}), **acc[m]} for m in MODELS}
    mean = {m: {a: float(np.mean(list(v.values()))) for a, v in x.items()} for m, x in everything.items()}
    gap = lambda m, a, b: [everything[m][a][s] - everything[m][b][s] for s in sorted(set(everything[m][a]) & set(everything[m][b]))]  # noqa: E731
    gaps = {m: {f"{a} - {b}": gap(m, a, b) for a, b in ((PQ, TOP10), (PQ, TOP50), (LOW, TOP10), (LOW, TOP50), (LOW, PQ), (LIVE, PQ), (LIVE, LOW))} for m in MODELS}
    rules_a = {f"{m}: {n}": ok for m in NEW for n, ok in (
        ("over LPQLD top-10", float(np.mean(gaps[m][f"{PQ} - {TOP10}"])) >= t["over_top10"] - EPS and min(gaps[m][f"{PQ} - {TOP10}"]) > 0),
        ("no worse than LPQLD top-50", float(np.mean(gaps[m][f"{PQ} - {TOP50}"])) >= t["over_top50"] - EPS))}
    low = [x for m in NEW for x in gaps[m][f"{LOW} - {PQ}"]]
    slow = {m: max(v["seconds_per_epoch"][m][LIVE]["median"] / v["seconds_per_epoch"][m][PQ]["median"] for v in speed) for m in MODELS}  # the slowest GPU used
    lead = {m: min(float(np.mean(gaps[m][f"{LIVE} - {a}"])) for a in (PQ, LOW)) for m in MODELS}  # over the better code on the seeds of the live teacher
    better, cheap = all(v >= t["teacher_lead"] - EPS for v in lead.values()), all(v <= t["teacher_slowdown"] for v in slow.values())
    return {**out, "complete": True, "means": mean, "gaps": gaps,
            "A_codes_beat_lpqld_on_new_networks": {"verdict": "PASS" if all(rules_a.values()) else "FAIL", "rules": rules_a},
            "B_low_temperature_code_beats_pq": {"verdict": "PASS" if lower_bound(low) > 0 else "FAIL", "mean": float(np.mean(low)), "lower_bound": lower_bound(low), "pairs": len(low)},
            "C_live_int8_teacher": {"verdict": "TEACHER WINS" if better and cheap else "CODES WIN" if all(v <= 0 for v in lead.values()) else "TRADE-OFF",
                                    "lead_over_best_code": lead, "time_relative_to_pq": slow,
                                    "live_resnet18_over_published_full_labels": mean["resnet18"][LIVE] - t["published_full_resnet18"]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("images", "val", "labels", "tables", "speed", "students", "train", "score"))
    ap.add_argument("--work", required=True, help="kept between sessions. The locked test needs the label files in its folder labels")
    ap.add_argument("--local", required=True, help="fast local disk with 20 GB free")
    ap.add_argument("--image-dir")
    ap.add_argument("--val-source")
    ap.add_argument("--teacher", help="path of the torchvision ResNet-18 weights, downloaded if missing")
    ap.add_argument("--model", choices=MODELS)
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
