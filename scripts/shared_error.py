#!/usr/bin/env python3
"""Split the error of a stored target table into a class-shared and an image-specific part.

Targets are compared after Z-scoring, as in Z-score KD. The shared part is what remains after averaging
the softened targets of a class. ``repair`` removes most of it with one K x K table of INT8 corrections.
``shared_error_logits`` builds the intervention targets: teacher logits plus the class-level error of the
class-blind scalar code, with the same sign for every image of a class ("same") or with the sign reversed on a
random quarter ("half") or half ("flip") of them. The last two are scaled to the Z-KL of the first.
All class statistics use the fitting rows only.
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

from scripts.verify_label_value import CACHES, allocated_scalar_logits, residual_vq_logits
from simhash_csd.core import logit_standardize

OUT = "artifacts/summary_icml_shared_error.json"
T = 2.0


def class_means(v: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    k = int(y.max()) + 1
    return torch.zeros(k, v.shape[1], device=v.device).index_add_(0, y, v.float()) / torch.bincount(y, minlength=k)[:, None]


def _soft(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logit_standardize(logits) / T, 1)


def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(1)


def error_split(teacher: torch.Tensor, decoded: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Total Z-KL, and Z-KL between the class averages of the softened targets (never larger, by convexity)."""
    p, q = _soft(teacher), _soft(decoded)
    weight = torch.bincount(y).float() / len(y)
    return {
        "zkl": T**2 * float(_kl(p, q).mean()),
        "zkl_shared": T**2 * float((weight * _kl(class_means(p, y), class_means(q, y))).sum()),
        "top1_agreement": float((teacher.argmax(1) == decoded.argmax(1)).float().mean()),
        "entropy": float(-(q * q.clamp_min(1e-12).log()).sum(1).mean()),
        "true_class_prob": float(q.gather(1, y[:, None]).mean()),
    }


def int8_rows(m: torch.Tensor) -> torch.Tensor:
    scale = m.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    return (m / scale).round().clamp(-127, 127) * scale


def repair(teacher: torch.Tensor, decoded: torch.Tensor, y: torch.Tensor, fit_idx: torch.Tensor) -> torch.Tensor:
    """Add each class's mean Z-scored error back, stored as one INT8 row per class."""
    zt, zd = logit_standardize(teacher.float()), logit_standardize(decoded.float())
    b = class_means(zt[fit_idx], y[fit_idx]) - class_means(zd[fit_idx], y[fit_idx])
    return zd + int8_rows(b)[y]


def repair_logits(teacher: torch.Tensor, decoded: torch.Tensor, y: torch.Tensor, fit_idx: torch.Tensor) -> torch.Tensor:
    """The same correction in raw logits, where it is exact before INT8 rounding. The student runs used ``repair``."""
    b = class_means(teacher.float()[fit_idx], y[fit_idx]) - class_means(decoded.float()[fit_idx], y[fit_idx])
    return decoded.float() + int8_rows(b)[y]


def random_signs(y: torch.Tensor, seed: int = 0, every: int = 2) -> torch.Tensor:
    """-1 on one in ``every`` random rows of each class (to within one row) and +1 on the others."""
    g = torch.Generator().manual_seed(seed)
    s = torch.ones(len(y))
    for c in range(int(y.max()) + 1):
        i = (y == c).nonzero()[:, 0]
        s[i[torch.randperm(len(i), generator=g)][every - 1 :: every]] = -1.0
    return s


def shared_error_logits(
    teacher: torch.Tensor, decoded: torch.Tensor, y: torch.Tensor, fit_idx: torch.Tensor, seed: int = 0,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Return the three targets by name and the scale of each sign-changed error."""
    zt, zd = logit_standardize(teacher.float()), logit_standardize(decoded.float())
    b = (class_means(zd[fit_idx], y[fit_idx]) - class_means(zt[fit_idx], y[fit_idx]))[y]
    p = _soft(teacher.float()[fit_idx])

    def zkl(z: torch.Tensor) -> float:
        return T**2 * float(_kl(p, _soft(z[fit_idx])).mean())

    out, gain, goal = {"same": zt + b}, {}, zkl(zt + b)
    for name, every in (("half", 4), ("flip", 2)):
        s = torch.ones(len(y))
        s[fit_idx] = random_signs(y[fit_idx], seed, every)
        lo, hi = 0.5, 3.0
        for _ in range(24):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if zkl(zt + mid * s[:, None] * b) < goal else (lo, mid)
        gain[name] = (lo + hi) / 2
        out[name] = zt + gain[name] * s[:, None] * b
    return out, gain


def topk_logits(teacher: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k softened probabilities at T=2 with a flat tail, returned as logits. Exact values, so this favors the format."""
    p = torch.softmax(teacher.float() / T, 1)
    v, i = p.topk(k, 1)
    q = ((1 - v.sum(1, keepdim=True)) / (p.shape[1] - k)).expand(-1, p.shape[1]).clone()
    return T * q.scatter_(1, i, v).clamp_min(1e-9).log()


def load_pair(cache: str) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    from scripts.verify_icml_theory import stratified_split_indices

    td = torch.load(CACHES[cache], map_location="cpu", weights_only=False)
    y = td["labels"].long()
    return td, y, stratified_split_indices(y, 100, 0.1, 0)[0]


def global_scalar_logits(td: dict[str, Any], tr: torch.Tensor) -> torch.Tensor:
    from scripts.predict_student_ranking import _readout

    return _readout(td, tr, 16, "none")[0]


def main() -> None:
    from scripts.predict_student_ranking import _readout

    res: dict[str, Any] = {}
    for cache in ("r32x4_45k", "r56_45k"):
        td, y, tr = load_pair(cache)
        lg, yt = td["logits"].float(), y[tr]
        dec = {
            "class_mean": class_means(lg[tr], yt)[y], "glob_r16_ro": global_scalar_logits(td, tr), "alloc32_global": allocated_scalar_logits(td, tr, 32)[0],
            "mid_pca_r16_ro": _readout(td, tr, 16, "class_residual", "mid_pca")[0], "pre_pca_r16_ro": _readout(td, tr, 16, "class_residual", "pre_pca")[0],
            "rvq4_global": residual_vq_logits(td, tr, False)[0], "rvq4_class": residual_vq_logits(td, tr, True)[0],
            "top3": topk_logits(lg, 3), "top6": topk_logits(lg, 6),
        }
        arms = {}
        for k, d in dec.items():
            arms[k] = {"stored": error_split(lg[tr], d[tr], yt), "repaired": error_split(lg[tr], repair(lg, d, y, tr)[tr], yt),
                       "repaired_logits": error_split(lg[tr], repair_logits(lg, d, y, tr)[tr], yt)}
        pair, gain = shared_error_logits(lg, dec["glob_r16_ro"], y, tr)
        res[cache] = {"tables": arms, "intervention": {"scale": {k: round(v, 4) for k, v in gain.items()}, **{k: error_split(lg[tr], v[tr], yt) for k, v in pair.items()}}}
        for k, v in arms.items():
            print(cache, f"{k:16s}", *(f"{n}: {a['zkl']:.4f} shared {a['zkl_shared']:.4f} top1 {a['top1_agreement']:.3f} |" for n, a in v.items()))
        print(cache, res[cache]["intervention"])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(4)
    main()
