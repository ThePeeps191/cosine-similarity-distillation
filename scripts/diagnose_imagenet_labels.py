#!/usr/bin/env python3
"""1,000 classes on the CPU: do repaired top-5 labels keep more than plain averages do? No training.

Data: the published ImageNet soft labels of LPLD (Xiao & He, NeurIPS 2024), 10 distilled images per class, 40x pruned:
raw ResNet-18 logits (FP16) of 75,008 random crops with CutMix, 10,000 source images, about 15 appearances each.
A row mixes image i (area share w) with image j. Tables are fitted on epochs 0-5 (59,904 rows) and measured on
epochs 6-7 (15,104 rows, new crops and new pairs of the same images).

Averages (one stored row of 1,000 logits per group, mixed by area in logits or in probabilities, whichever is better):
  class_mean   per class, least squares through the CutMix weights;
  image_mean   per source image, shrunk towards its class mean. ``learned`` also fits the mixing weights.
  A real label set has 300 crops per image and this file about 7, so held-out errors are too high for image means and
  fitted errors too low. ``limit`` is the fitted error times N / (N - 10,000), the value for many crops.
Top-5 at temperature T: exact probabilities with a flat tail (flat), rescaled to sum 1 (renorm), or a tail shaped
by one INT8 row per stored top class (tail_top1, the proposed repair). Exploratory: tail shaped by the averages.
Added after the first result at T=20: residual VQ of what the class mean or the image mean leaves (exploratory).
Residual VQ: 4 bytes per row, codebooks 1024/256/256/64 (wide) or 4 x 256 (equal), logits, one table for every T.

Measures: T^2 KL(teacher || target); T^2 KL(target || teacher), finite for renorm; and ``signal_lost``, the squared
error of the target probabilities over that of a uniform target. The gradient of the distillation loss in the student's
logits is (student - target) / T, so this is the squared error of the gradient, for every kind of target.

Rule, written before any of these numbers was computed. The gap is clean if at T=20 on held-out rows tail_top1
  (a) loses less signal than flat and renorm, and
  (b) has at least 25% less KL than the best average, with image means counted at their ``limit`` value, and
  (c) the sign of (b) is the same at T = 9.8, 4.8 and 2 (the published schedule goes from 20 to 2).
The same (b) and (c) are reported for the wide VQ. If the best average wins, the pilot is not built as planned.

    python scripts/diagnose_imagenet_labels.py --convert DIR   # extracted label folder -> results/lpld_ipc10.pt
    python scripts/diagnose_imagenet_labels.py --tables        # fitted tables and codes -> results/lpld_tables.pt
    python scripts/diagnose_imagenet_labels.py --temp 20       # -> results/lpld_T20.json
    python scripts/diagnose_imagenet_labels.py --merge

``--set ipc20`` repeats everything on the second published label set (20 other images per class). It tests residual VQ
on top of the averages under the rule in artifacts/prereg_imagenet_residual_code.json, scored by ``verdict``.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import glob
import json
import re
from typing import Any

import torch

from scripts.shared_error import int8_rows
from scripts.verify_label_value import kmeans

DATA, TABLES, PRE, OUT = "results/lpld_ipc10.pt", "results/lpld_tables.pt", "results/lpld_", "artifacts/diag_3c_imagenet_labels.json"
K, IMAGES, PER_CLASS, FIT_EPOCHS = 1000, 10000, 10, 6
RIDGES = (1e-3, 1.0, 2.0, 4.0, 8.0)
BINS = 10


def convert(src: str) -> None:
    import _codecs

    import numpy as np
    from numpy._core.multiarray import scalar

    torch.serialization.add_safe_globals([scalar, np.dtype, _codecs.encode, type(np.dtype("float64")), type(np.dtype("int64"))])
    with open(f"{src}/sampler_indices_epoch.json") as f:
        order = json.load(f)
    rows: dict[str, list[torch.Tensor]] = {k: [] for k in ("z", "i", "j", "w", "epoch")}
    for e in range(len(order)):
        pos = 0
        for path in sorted(glob.glob(f"{src}/epoch_{e}/batch_*.tar"), key=lambda p: int(re.search(r"batch_(\d+)", p)[1])):
            _, _, partner, _, box, z = torch.load(path, map_location="cpu", weights_only=True)
            i = torch.tensor(order[str(e)][pos : pos + len(z)])
            pos += len(z)
            area = float((box[2] - box[0]) * (box[3] - box[1])) / 224**2
            for k, v in zip(rows, (z, i, i[partner], torch.full((len(z),), 1 - area), torch.full((len(z),), e))):
                rows[k].append(v)
    torch.save({k: torch.cat(v) for k, v in rows.items()}, DATA)


def least_squares(i: torch.Tensor, j: torch.Tensor, a: torch.Tensor, b: torch.Tensor, z: torch.Tensor, n: int, ridge: float) -> torch.Tensor:
    """M minimizing sum |z - a M_i - b M_j|^2 + ridge |M|^2."""
    g = torch.zeros(n * n)
    for r, c, v in ((i, i, a * a), (j, j, b * b), (i, j, a * b), (j, i, a * b)):
        g.index_add_(0, r * n + c, v)
    g = g.view(n, n)
    g.diagonal().add_(ridge)
    rhs = torch.zeros(n, z.shape[1]).index_add_(0, i, a[:, None] * z).index_add_(0, j, b[:, None] * z)
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(g))


def mix_weights(m: torch.Tensor, i: torch.Tensor, j: torch.Tensor, w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Two learned weights for each of BINS bands of the area share."""
    band, out = (w * BINS).long().clamp(0, BINS - 1), torch.zeros(BINS, 2)
    for k in range(BINS):
        s = band == k
        x, y, t = m[i[s]], m[j[s]], z[s]
        g = torch.tensor([[float((x * x).sum()), float((x * y).sum())], [float((x * y).sum()), float((y * y).sum())]])
        prior, lam = torch.tensor([(k + 0.5) / BINS, 1 - (k + 0.5) / BINS]), 1e-3 * float(m.pow(2).sum(1).mean()) * 128  # area mixing if a band is empty
        out[k] = torch.linalg.solve(g + lam * torch.eye(2), torch.tensor([float((x * t).sum()), float((y * t).sum())]) + lam * prior)
    return out


def fit_vq(x: torch.Tensor, sizes: tuple[int, ...], xs: torch.Tensor) -> torch.Tensor:
    gen, r, rest, total = torch.Generator().manual_seed(0), x.clone(), xs.clone(), torch.zeros_like(xs)
    for k in sizes:
        c = kmeans(r, k, gen, iters=10)
        r = r - c[torch.cdist(r, c).argmin(1)]
        q = c[torch.cdist(rest, c).argmin(1)]
        rest, total = rest - q, total + q
    return total


def load() -> tuple[torch.Tensor, ...]:
    d = torch.load(DATA, weights_only=True)
    z = d["z"].float()
    return z - z.mean(1, keepdim=True), d["i"], d["j"], d["w"], d["epoch"] < FIT_EPOCHS


def tables() -> None:
    z, i, j, w, fit = load()
    f, out = fit.nonzero()[:, 0], {}
    ci, cj = i // PER_CLASS, j // PER_CLASS
    zi, zj, wf = i[f], j[f], w[f]
    cls = least_squares(ci[f], cj[f], wf, 1 - wf, z[f], K, 1e-3)
    out["class"] = cls
    res = z[f] - wf[:, None] * cls[ci[f]] - (1 - wf)[:, None] * cls[cj[f]]
    base = cls.repeat_interleave(PER_CLASS, 0)
    ev = (~fit).nonzero()[:, 0]
    best = None
    for ridge in RIDGES:
        m = base + least_squares(zi, zj, wf, 1 - wf, res, IMAGES, ridge)
        err = float((z[ev] - w[ev, None] * m[i[ev]] - (1 - w[ev])[:, None] * m[j[ev]]).pow(2).sum(1).mean())
        print("ridge", ridge, "held-out squared error", round(err, 1), flush=True)
        if ridge == 1e-3:
            out["image_fitted"] = m
        if best is None or err < best:
            best, out["image"], out["ridge"] = err, m, ridge
    for name in ("class", "image"):
        out[f"{name}_weights"] = mix_weights(out[name], *((ci[f], cj[f]) if name == "class" else (zi, zj)), wf, z[f])
    torch.save(out, TABLES)


def codes(which: str) -> None:
    z, i, j, w, fit = load()
    if which.endswith("_residual"):
        m = torch.load(TABLES, weights_only=True)[which.removesuffix("_residual")]
        if len(m) == K:
            i, j = i // PER_CLASS, j // PER_CLASS
        part = w[:, None] * m[i] + (1 - w)[:, None] * m[j]
        v = part + fit_vq((z - part)[fit], (1024, 256, 256, 64), z - part)
    else:
        v = fit_vq(z[fit], {"wide": (1024, 256, 256, 64), "equal": (256,) * 4}[which], z)
    torch.save(v.half(), f"{PRE}vq_{which}.pt")


def tail_rows(p: torch.Tensor, tail: torch.Tensor, g: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """One INT8 row of log weights per group. The fit minimizes the KL of the tail, whose mass stays exact."""
    def sums(v: torch.Tensor) -> torch.Tensor:
        return torch.zeros(K, K).index_add_(0, g, v)

    num, mass, weight = sums(p * tail), (p * tail).sum(1, keepdim=True), torch.ones(K, K)
    for _ in range(iters):
        s = (weight[g] * tail).sum(1, keepdim=True)
        weight = (num + 1e-7) / (sums(mass / s * tail) + 1e-7)
    return int8_rows(torch.where(num.sum(1, keepdim=True) > 0, weight, torch.ones_like(weight)).log())


def measure(p: torch.Tensor, q: torch.Tensor, t: float) -> dict[str, float]:
    lp, lq = p.clamp_min(1e-30).log(), q.clamp_min(1e-30).log()
    zero = bool((q <= 0).any())
    return {"kl": float("inf") if zero else t * t * float((p * (lp - lq)).sum(1).mean()), "kl_reverse": t * t * float((q * (lq - lp)).sum(1).mean()),
            "signal_lost": float((q - p).pow(2).sum() / (p - 1 / K).pow(2).sum()), "top1_agreement": float((q.argmax(1) == p.argmax(1)).float().mean())}


def explained(e: torch.Tensor, g: torch.Tensor) -> float:
    """Share of the squared error that is the same for all rows with the same top class (weighted group means)."""
    n = torch.bincount(g, minlength=K).float()
    m = torch.zeros(K, K).index_add_(0, g, e) / n.clamp_min(1)[:, None]
    return float((n[:, None] * m.pow(2)).sum() / e.pow(2).sum())


def at_temperature(t: float) -> dict[str, Any]:
    z, i, j, w, fit = load()
    tab = torch.load(TABLES, weights_only=True)
    f, ev = fit.nonzero()[:, 0], (~fit).nonzero()[:, 0]
    ev_fit = f[:: max(1, len(f) // 15000)]
    p = torch.softmax(z / t, 1)
    v5, i5 = p.topk(5, 1)
    tail = torch.ones_like(p).scatter_(1, i5, 0.0)
    mass = (1 - v5.sum(1, keepdim=True)).clamp_min(0)
    top = i5[:, 0]
    rows = tail_rows(p[f], tail[f], top[f])
    ci, cj = i // PER_CLASS, j // PER_CLASS

    def average(m: torch.Tensor, weights: torch.Tensor | None, a: torch.Tensor, b: torch.Tensor, r: torch.Tensor, how: str) -> torch.Tensor:
        x, y, s = m[a[r]], m[b[r]], w[r, None]
        if how == "prob":
            return s * torch.softmax(x / t, 1) + (1 - s) * torch.softmax(y / t, 1)
        if how == "learned":
            c = weights[(s[:, 0] * BINS).long().clamp(0, BINS - 1)]
            return torch.softmax((c[:, :1] * x + c[:, 1:] * y) / t, 1)
        return torch.softmax((s * x + (1 - s) * y) / t, 1)

    def with_top5(shape: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        s = shape * tail[r]
        return (s / s.sum(1, keepdim=True) * mass[r]).scatter(1, i5[r], v5[r])

    def renorm(r: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(r), K).scatter_(1, i5[r], v5[r] / v5[r].sum(1, keepdim=True))

    vq = {n: torch.load(f"{PRE}vq_{n}.pt", weights_only=True) for n in ("wide", "equal", "class_residual", "image_residual")}
    batch, kls = torch.arange(len(ev)) // 128, {}
    out: dict[str, Any] = {"T": t, "teacher_top5_mass": float(v5.sum(1).mean())}
    for split, r in (("held_out", ev), ("fitted", ev_fit)):
        targets = {"uniform": lambda r=r: torch.full((len(r), K), 1 / K), "top5_flat": lambda r=r: with_top5(torch.ones(len(r), K), r), "top5_renorm": lambda r=r: renorm(r),
                   "top5_tail_top1": lambda r=r: with_top5(rows[top[r]].exp(), r),
                   **{f"class_mean_{h}": (lambda h=h, r=r: average(tab["class"], tab["class_weights"], ci, cj, r, h)) for h in ("logit", "prob", "learned")},
                   **{f"image_mean_{h}": (lambda h=h, r=r: average(tab["image"], tab["image_weights"], i, j, r, h)) for h in ("logit", "prob", "learned")},
                   "image_mean_unshrunk": lambda r=r: average(tab["image_fitted"], None, i, j, r, "logit"),
                   "top5_tail_class_mean": lambda r=r: with_top5(average(tab["class"], tab["class_weights"], ci, cj, r, "learned"), r),
                   "top5_tail_image_mean": lambda r=r: with_top5(average(tab["image"], tab["image_weights"], i, j, r, "learned"), r),
                   **{f"vq4B_{n}": (lambda n=n, r=r: torch.softmax(vq[n][r].float() / t, 1)) for n in vq}}
        out[split] = {}
        for name, make in targets.items():
            q = make()
            out[split][name] = measure(p[r], q, t)
            if split == "held_out":
                out[split][name]["error_shared_by_top_class"] = explained(q - p[r], top[r])
                rowwise = t * t * (p[r] * (p[r].clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum(1)
                kls[name] = torch.zeros(int(batch.max()) + 1).index_add_(0, batch, rowwise) / torch.bincount(batch)
    out["held_out_kl_differences"] = {}  # mean and standard error over batches, which share one CutMix box size
    for a, b in (("top5_tail_top1", "class_mean_logit"), ("top5_tail_top1", "image_mean_logit"), ("vq4B_wide", "image_mean_logit"), ("vq4B_image_residual", "image_mean_logit"), ("vq4B_wide", "top5_tail_top1")):
        d = kls[a] - kls[b]
        out["held_out_kl_differences"][f"{a} - {b}"] = [float(d.mean()), float(d.std() / len(d) ** 0.5)]
    n = len(f)
    out["image_mean_limit_kl"] = out["fitted"]["image_mean_unshrunk"]["kl"] * n / (n - IMAGES)
    out["image_mean_limit_signal_lost"] = out["fitted"]["image_mean_unshrunk"]["signal_lost"] * n / (n - IMAGES)
    return out


def verdict(res: dict[str, Any], need: float = 0.25) -> dict[str, Any]:
    """KL of each code on new crops, relative to the lowest KL of any plain average (measured on new crops, or the many-crop estimate)."""
    out: dict[str, Any] = {}
    for code in ("vq4B_image_residual", "vq4B_class_residual"):
        saved = {}
        for t, r in res.items():
            h = r["held_out"]
            best = min(r["image_mean_limit_kl"], *(v["kl"] for k, v in h.items() if k.startswith(("class_mean", "image_mean"))))
            saved[t] = 1 - h[code]["kl"] / best
        out[code] = {"kl_below_best_average": saved, "passes": saved["T20"] >= need and all(v > 0 for v in saved.values())}
    out["gate_open"] = out["vq4B_image_residual"]["passes"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--codes", choices=("wide", "equal", "class_residual", "image_residual"))
    ap.add_argument("--temp", type=float)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--set", choices=("ipc10", "ipc20"), default="ipc10")
    a = ap.parse_args()
    if a.set == "ipc20":
        global DATA, TABLES, PRE, OUT, IMAGES, PER_CLASS, RIDGES
        DATA, TABLES, PRE, OUT = "results/lpld_ipc20.pt", "results/lpld20_tables.pt", "results/lpld20_", "artifacts/diag_3d_imagenet_residual_code.json"
        IMAGES, PER_CLASS, RIDGES = 20000, 20, (1e-3, 2.0)  # the shrinkage chosen on the first set
    if a.convert:
        convert(a.convert)
    elif a.tables:
        tables()
    elif a.codes:
        codes(a.codes)
    elif a.temp:
        with open(f"{PRE}T{a.temp:g}.json", "w") as f:
            json.dump(at_temperature(a.temp), f)
    elif a.merge:
        merged = {p.removeprefix(PRE)[:-5]: json.load(open(p)) for p in sorted(glob.glob(f"{PRE}T*.json"))}
        if a.set == "ipc20":
            merged = {"verdict": verdict(merged), **merged}
            print(json.dumps(merged["verdict"], indent=1))
        with open(OUT, "w") as f:
            json.dump(merged, f, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(3)
    main()
