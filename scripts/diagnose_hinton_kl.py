#!/usr/bin/env python3
"""Does the class-correction repair also work under the standard distillation loss, without Z-scoring?

Exploratory, run after all CIFAR-100 students. Loss: T^2 KL(softmax(z / T) || softmax(d / T)) for T in 1, 2, 4, and 20 (used for ImageNet dataset distillation).
Top-k tables are native to T: exact softened probabilities at that T with a flat tail, so the stored table is
as good as the format allows. Scalar and vector codes decode logits, one table for every T.

Repairs, all one INT8 row per group, group = label or the top class of the decoded table (needs no label):
  mean   the paper's repair: mean logit error of the group;
  klopt  the additive row with the smallest KL. At the optimum the group means of p and q are equal;
  tail   top-k only: the k stored probabilities stay exact and the row only shapes the remaining mass.

    python scripts/diagnose_hinton_kl.py --cache r32x4_45k
    python scripts/diagnose_hinton_kl.py --external resnet20,vgg11_bn     # reads results/extlogits/NAME.pt
    python scripts/diagnose_hinton_kl.py --merge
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
from typing import Any

import torch

from ctq_kd.core import logit_standardize
from scripts.shared_error import int8_rows, load_pair
from scripts.verify_label_value import alloc_decode, allocated_scalar_logits, kmeans, pca, residual_vq, residual_vq_logits
from scripts.verify_shared_floor import center

OUT = "artifacts/diag_3a_hinton_kl.json"
TEMPS = (1.0, 2.0, 4.0, 20.0)
TOPK = (1, 2, 3, 5, 6)
K = 100
EPS = 1e-9


def sums(v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return torch.zeros(K, v.shape[1]).index_add_(0, g, v)


def kl(p: torch.Tensor, d: torch.Tensor, t: float) -> torch.Tensor:
    """T^2 KL per row. ``d`` are logits."""
    return t * t * (p * (p.clamp_min(1e-30).log() - torch.log_softmax(d / t, 1))).sum(1)


def topk_native(p: torch.Tensor, k: int, t: float) -> tuple[torch.Tensor, torch.Tensor]:
    v, i = p.topk(k, 1)
    q = ((1 - v.sum(1, keepdim=True)).clamp_min(0) / (K - k)).expand(-1, K).clone().scatter_(1, i, v)
    tail = torch.ones_like(p, dtype=torch.bool).scatter_(1, i, False)
    return t * q.clamp_min(EPS).log(), tail


def row_mean(z: torch.Tensor, d: torch.Tensor, g: torch.Tensor, fit: torch.Tensor) -> torch.Tensor:
    e = z - d
    e = e - e.mean(1, keepdim=True)
    return sums(e[fit], g[fit]) / torch.bincount(g[fit], minlength=K).clamp_min(1)[:, None]


def row_klopt(p: torch.Tensor, d: torch.Tensor, g: torch.Tensor, fit: torch.Tensor, t: float, iters: int = 25) -> torch.Tensor:
    pf, df, gf = p[fit], d[fit], g[fit]
    target, b = sums(pf, gf), torch.zeros(K, K)
    for _ in range(iters):
        b = b + t * ((target + 1e-7) / (sums(torch.softmax((df + b[gf]) / t, 1), gf) + 1e-7)).log()
    return b - b.mean(1, keepdim=True)


def tail_shape(p: torch.Tensor, d: torch.Tensor, tail: torch.Tensor, g: torch.Tensor, fit: torch.Tensor, t: float, iters: int = 12) -> torch.Tensor:
    """Decoded logits with the exact top k and a tail shaped by one INT8 row per group (minorize-maximize fit)."""
    pf, tf, gf = p[fit], tail[fit].float(), g[fit]
    num, mass, w = sums(pf * tf, gf), (pf * tf).sum(1, keepdim=True), torch.ones(K, K)
    for _ in range(iters):
        s = (w[gf] * tf).sum(1, keepdim=True).clamp_min(1e-30)
        w = (num + 1e-7) / (sums(mass / s * tf, gf) + 1e-7)
    row = int8_rows(torch.where(num.sum(1, keepdim=True) > 0, w, torch.ones_like(w)).log())
    q = row[g].exp() * tail
    q = q / q.sum(1, keepdim=True) * (p * tail).sum(1, keepdim=True)
    return torch.where(tail, t * q.clamp_min(1e-12).log(), d)


def shared_share(p: torch.Tensor, d: torch.Tensor, y: torch.Tensor, t: float) -> float:
    """Class-shared part of the squared probability error. The KD gradient is linear in the target probabilities."""
    e = torch.softmax(d / t, 1) - p
    n = torch.bincount(y, minlength=K).float()
    m = sums(e, y) / n.clamp_min(1)[:, None]
    return float((n / n.sum()) @ m.pow(2).sum(1) / e.pow(2).sum(1).mean().clamp_min(1e-20))


def rvq_sizes(x: torch.Tensor, sizes: tuple[int, ...]) -> torch.Tensor:
    gen, basis = torch.Generator().manual_seed(0), pca(x, 99)
    r = x @ basis
    total = torch.zeros_like(r)
    for k in sizes:
        c = kmeans(r, k, gen)
        q = c[torch.cdist(r, c).argmin(1)]
        r, total = r - q, total + q
    return total @ basis.T


def diagnose(z: torch.Tensor, y: torch.Tensor, codes: dict[str, torch.Tensor], fit: torch.Tensor, evals: dict[str, torch.Tensor]) -> dict[str, Any]:
    z = z - z.mean(1, keepdim=True)
    res: dict[str, Any] = {n: {} for n in evals}
    for t in TEMPS:
        p = torch.softmax(z / t, 1)
        n = torch.bincount(y[fit], minlength=K).clamp_min(1)[:, None]
        a = p[fit].gather(1, y[fit][:, None]).mean()
        smooth = torch.full((K, K), float((1 - a) / (K - 1))).fill_diagonal_(float(a))
        refs = {"label_smoothing": t * smooth.log()[y], "class_mean": t * (sums(p[fit], y[fit]) / n).clamp_min(EPS).log()[y]}
        for ev, idx in evals.items():
            res[ev][f"T{t:g}"] = {"entropy": float(-(p[idx] * p[idx].clamp_min(1e-30).log()).sum(1).mean()), "top1_prob": float(p[idx].amax(1).mean()),
                                  "references": {k: float(kl(p[idx], d[idx], t).mean()) for k, d in refs.items()}, "tables": {}}
        native = {f"top{k}": topk_native(p, k, t) for k in TOPK}
        for name, d, tail in [*((k, d, m) for k, (d, m) in native.items()), *((k, d - d.mean(1, keepdim=True), None) for k, d in codes.items())]:
            top = d.argmax(1)
            arms = {"stored": d}
            for gname, g in (("label", y), ("stored_top1", top)):
                arms[f"mean_{gname}"] = d + int8_rows(row_mean(z, d, g, fit))[g]
                arms[f"klopt_{gname}"] = d + int8_rows(row_klopt(p, d, g, fit, t))[g]
                if tail is not None:
                    arms[f"tail_{gname}"] = tail_shape(p, d, tail, g, fit, t)
            for ev, idx in evals.items():
                res[ev][f"T{t:g}"]["tables"][name] = {
                    a: {"kl": float(kl(p[idx], v[idx], t).mean()), "top1_agreement": float((v[idx].argmax(1) == z[idx].argmax(1)).float().mean()),
                        "shared_share": shared_share(p[idx], v[idx], y[idx], t)} for a, v in arms.items()}
    return res


def zkl(z: torch.Tensor, d: torch.Tensor) -> float:
    return float(kl(torch.softmax(logit_standardize(z) / 2, 1), logit_standardize(d), 2.0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--external")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        with open(OUT, "w") as f:
            json.dump({_os.path.basename(p)[7:-5]: json.load(open(p), parse_float=lambda s: float(f"{float(s):.5g}")) for p in sorted(glob.glob("results/hinton_*.json"))}, f, separators=(",", ":"))
        return
    if a.cache:
        td, y, tr = load_pair(a.cache)
        lg = td["logits"].float()
        held = torch.ones(len(y), dtype=torch.bool)
        held[tr] = False
        x = center(lg)
        jobs = [(a.cache, lg, y, {"scalar_4B": allocated_scalar_logits(td, tr, 32)[0], "vq_1B": residual_vq_logits(td, tr, False, stages=1)[0] if "stages" in residual_vq_logits.__code__.co_varnames else residual_vq(x[tr], [x], 1, torch.Generator().manual_seed(0), dim=99)[0][0],
                                  "rvq_4B": residual_vq_logits(td, tr, False)[0]}, tr, {"train": tr, "held_out": held.nonzero()[:, 0]}, None)]
    else:
        jobs = []
        for name in a.external.split(","):
            r = torch.load(f"results/extlogits/{name}.pt", weights_only=True)
            lg, y = r["logits"].float(), r["labels"].long()
            jobs.append((name, lg, y, {}, torch.arange(len(y)), {"train": torch.arange(len(y))}, r["train_acc"]))
    for name, lg, y, codes, fit, evals, acc in jobs:
        x = center(lg)
        if not codes:
            v = residual_vq(x, [x], 4, torch.Generator().manual_seed(0), dim=99)[0]
            codes = {"scalar_4B": alloc_decode(x, 32)[0], "vq_1B": v[0], "rvq_4B": v[3]}
        codes["rvq_26x4"] = rvq_sizes(x, (26, 26, 26, 26))
        codes["rvq_wide102"] = rvq_sizes(x, (102, 26, 26, 6))
        out = {"teacher_top1": {n: float((lg[i].argmax(1) == y[i]).float().mean()) for n, i in evals.items()}, "reported_train_acc": acc, "hinton": diagnose(lg, y, codes, fit, evals)}
        with open(f"results/hinton_{name}.json", "w") as f:
            json.dump(out, f)
        print(name, "done", flush=True)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(2)
    main()
