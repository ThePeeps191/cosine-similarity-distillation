#!/usr/bin/env python3
"""Can shared and random-sign error be compared without a confound? Measured on the cached targets, no training.

Exploratory. b_c is the class-mean error of the class-blind scalar code in Z-scored logits. Every design adds
s * b_{y_i} to image i and differs in how the sign s is drawn:
  same      +1 for every image (the arm already trained, which also fixes the direction of the error);
  class     one random sign per CLASS, half of the classes +1. All images of a class share the error;
  image     one random sign per IMAGE, balanced inside each class. The class mean of the error is zero.
Swapping the signs (s -> -s) gives a second copy of ``class`` and ``image``. Over the two copies every image
receives +b once and -b once in BOTH arms, so every per-image statistic (KL of any kind, top-1 agreement,
entropy, distance) has exactly the same average. Only the sharing inside a class differs.

``keep_top1`` builds the perturbation so that, for every image, the teacher's top class, its logit, and the mean
and spread of the row do not change: the error acts on the other K - 1 entries, which are then rescaled to their
old mean and standard deviation. If another class would overtake the top one the size is reduced for both signs.
``matched`` also picks a size per image and sign so that Z-KL is the same for +b and -b.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
from typing import Any

import torch

from ctq_kd.core import logit_standardize
from scripts.shared_error import class_means, global_scalar_logits, load_pair, random_signs, topk_logits
from scripts.verify_label_value import allocated_scalar_logits

OUT = "artifacts/diag_3b_sign_design.json"
K = 100


def kl_rows(z: torch.Tensor, d: torch.Tensor, t: float) -> torch.Tensor:
    lp = torch.log_softmax(z / t, 1)
    return t * t * (lp.exp() * (lp - torch.log_softmax(d / t, 1))).sum(1)


def tail_perturb(z: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """z + step on the entries other than the top one, rescaled to keep their mean and standard deviation."""
    top = z.argmax(1, keepdim=True)
    m = torch.ones_like(z).scatter_(1, top, 0.0)
    n = K - 1
    mu = (z * m).sum(1, keepdim=True) / n
    sd = (((z - mu) * m).pow(2).sum(1, keepdim=True) / n).sqrt()
    v = z + step
    mv = (v * m).sum(1, keepdim=True) / n
    sv = (((v - mv) * m).pow(2).sum(1, keepdim=True) / n).sqrt()
    return torch.where(m.bool(), mu + (v - mv) * sd / sv, z)


def largest_safe(z: torch.Tensor, b: torch.Tensor, g: float, margin: float = 1e-3) -> torch.Tensor:
    """Per-image size <= g for which neither sign lets another class overtake the top one."""
    a = torch.full((len(z), 1), g)
    top = z.argmax(1)
    for _ in range(12):
        bad = torch.zeros(len(z), dtype=torch.bool)
        for s in (1.0, -1.0):
            v = tail_perturb(z, s * a * b).topk(2, 1)
            bad |= (v.indices[:, 0] != top) | (v.values[:, 0] - v.values[:, 1] < margin)
        a = torch.where(bad[:, None], a * 0.8, a)
    a[bad] = 0.0
    return a


def match_size(z: torch.Tensor, b: torch.Tensor, a: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sizes for +b and -b with equal KL per image: the smaller of the two KLs at size a, reached by shrinking the other sign."""
    klp, klm = kl_rows(z, tail_perturb(z, a * b), t), kl_rows(z, tail_perturb(z, -a * b), t)
    goal = torch.minimum(klp, klm)
    out = []
    for s in (1.0, -1.0):
        lo, hi = torch.zeros_like(a), a.clone()
        for _ in range(16):
            mid = (lo + hi) / 2
            low = kl_rows(z, tail_perturb(z, s * mid * b), t) < goal
            lo, hi = torch.where(low[:, None], mid, lo), torch.where(low[:, None], hi, mid)
        out.append((lo + hi) / 2)
    return out[0], out[1]


def describe(z: torch.Tensor, d: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """d is a target in Z-scored logits. The student loss standardizes it again."""
    dz = logit_standardize(d)
    q = torch.softmax(dz / 2, 1)
    e, n = dz - z, torch.bincount(y).float() / len(y)
    p = torch.softmax(z / 2, 1)
    ep, top = q - p, z.argmax(1)
    return {"zkl": float(kl_rows(z, dz, 2.0).mean()), "kl_T1": float(kl_rows(z, dz, 1.0).mean()), "kl_T4": float(kl_rows(z, dz, 4.0).mean()),
            "top1_agreement": float((dz.argmax(1) == top).float().mean()), "top1_prob": float(q.gather(1, top[:, None]).mean()),
            "label_prob": float(q.gather(1, y[:, None]).mean()), "entropy": float(-(q * q.clamp_min(1e-12).log()).sum(1).mean()),
            "second_agreement": float((dz.scatter(1, top[:, None], -1e9).argmax(1) == z.scatter(1, top[:, None], -1e9).argmax(1)).float().mean()),
            "error_norm2": float(e.pow(2).sum(1).mean()), "shared_share_logit": float(n @ class_means(e, y).pow(2).sum(1) / e.pow(2).sum(1).mean()),
            "shared_share_prob": float(n @ class_means(ep, y).pow(2).sum(1) / ep.pow(2).sum(1).mean())}


def main() -> None:
    res: dict[str, Any] = {}
    for cache in ("r32x4_45k", "r56_45k"):
        td, y, tr = load_pair(cache)
        lg, yt = td["logits"].float(), y[tr]
        z = logit_standardize(lg[tr])
        sources = {"scalar_16dir": global_scalar_logits(td, tr)[tr], "scalar_4B": allocated_scalar_logits(td, tr, 32)[0][tr], "top3": topk_logits(lg, 3)[tr]}
        g = torch.Generator().manual_seed(0)
        cls = torch.ones(K)
        cls[torch.randperm(K, generator=g)[: K // 2]] = -1.0
        img = random_signs(yt, 0, 2)
        res[cache] = {}
        for src, dec in sources.items():
            b = (class_means(logit_standardize(dec), yt) - class_means(z, yt))[yt]
            signs = {"same": torch.ones(len(yt)), "all_minus": -torch.ones(len(yt)), "class": cls[yt], "class_swapped": -cls[yt], "image": img, "image_swapped": -img}
            rec: dict[str, Any] = {"raw": {k: describe(z, z + s[:, None] * b, yt) for k, s in signs.items()}}
            for size in (1.0, 2.0, 4.0):
                a = largest_safe(z, b, size)
                rec[f"keep_top1_x{size:g}"] = {"mean_size": float(a.mean()), "share_full_size": float((a >= size - 1e-6).float().mean()),
                                              **{k: describe(z, tail_perturb(z, s[:, None] * a * b), yt) for k, s in signs.items()}}
                if size == 1.0 or size == 2.0:
                    ap, am = match_size(z, b, a, 2.0)
                    rec[f"matched_x{size:g}"] = {"size_plus": float(ap.mean()), "size_minus": float(am.mean()),
                                                **{k: describe(z, tail_perturb(z, torch.where(s[:, None] > 0, ap, -am) * b), yt) for k, s in signs.items()}}
            res[cache][src] = rec
            print("=====", cache, src)
            for design, v in rec.items():
                print(" ", design, {k: round(x, 3) for k, x in v.items() if not isinstance(x, dict)})
                for k, d in v.items():
                    if isinstance(d, dict):
                        print(f"    {k:14s}", " ".join(f"{m} {x:.4f}" for m, x in d.items()))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(3)
    main()
