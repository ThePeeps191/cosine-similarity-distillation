#!/usr/bin/env python3
"""Does the repair need correct labels? Corrections grouped by the label, by partly wrong labels, or by the top class
that the decoder reads from the table itself. One correction for all images is the control.

For any grouping g that the decoder knows, storing E[e | g] lowers the squared error by exactly E||E[e | g]||^2, so
no grouping can raise it before INT8 rounding. If a fraction pi of the labels is replaced by a uniformly drawn other
class and classes have equal size, the reduction is (1 - pi K / (K - 1))^2 times that of correct labels, plus a term
in the mean error over all images, which is close to zero for centered codes. For top-k tables the squared logit error
is mostly an additive constant per image that the softmax ignores, so only their Z-KL is meaningful. No student is trained.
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

from scripts.shared_error import error_split, global_scalar_logits, int8_rows, load_pair, topk_logits
from scripts.verify_label_value import allocated_scalar_logits

OUT = "artifacts/summary_icml_repair_groups.json"
WRONG = (0.1, 0.3, 0.5)


def group_means(v: torch.Tensor, g: torch.Tensor, k: int) -> torch.Tensor:
    """Row means by group. An empty group gets a zero row."""
    return torch.zeros(k, v.shape[1], device=v.device).index_add_(0, g, v.float()) / torch.bincount(g, minlength=k).clamp_min(1)[:, None]


def repair_by(teacher: torch.Tensor, decoded: torch.Tensor, g: torch.Tensor, k: int, int8: bool = True) -> torch.Tensor:
    b = group_means(teacher.float() - decoded.float(), g, k)
    return decoded.float() + (int8_rows(b) if int8 else b)[g]


def repair_topk(teacher: torch.Tensor, k: int, fit_idx: torch.Tensor) -> torch.Tensor:
    """Top-k table plus the mean error of the images with the same stored top class. Uses no label. Means over ``fit_idx`` only."""
    dec = topk_logits(teacher, k)
    g = dec.argmax(1)
    b = group_means(teacher.float()[fit_idx] - dec[fit_idx], g[fit_idx], teacher.shape[1])
    return dec + int8_rows(b)[g]


def wrong_labels(y: torch.Tensor, k: int, frac: float, seed: int = 0) -> torch.Tensor:
    """Replace a random fraction of the labels by a uniformly drawn other class."""
    gen = torch.Generator().manual_seed(seed)
    i = torch.randperm(len(y), generator=gen)[: round(frac * len(y))]
    out = y.clone()
    out[i] = (y[i] + torch.randint(1, k, (len(i),), generator=gen)) % k
    return out


def measure(teacher: torch.Tensor, decoded: torch.Tensor, y: torch.Tensor, k: int) -> dict[str, Any]:
    def err(d: torch.Tensor) -> float:
        return float(((teacher - d) ** 2).sum(1).mean())

    base = err(decoded)
    top = decoded.argmax(1)
    groups = {"label": y, **{f"label_wrong_{round(100 * w)}": wrong_labels(y, k, w) for w in WRONG}, "stored_top1": top, "one_vector": torch.zeros_like(y)}
    out: dict[str, Any] = {"stored": error_split(teacher, decoded, y), "stored_top1_is_label": float((top == y).float().mean())}
    full = base - err(repair_by(teacher, decoded, y, k, int8=False))
    for name, g in groups.items():
        out[name] = {**error_split(teacher, repair_by(teacher, decoded, g, k), y), "removed_vs_label": (base - err(repair_by(teacher, decoded, g, k, int8=False))) / full}
    return out


def main() -> None:
    res: dict[str, Any] = {"predicted_removed_vs_label": {f"label_wrong_{round(100 * w)}": (1 - w * 100 / 99) ** 2 for w in WRONG}}
    for cache in ("r32x4_45k", "r56_45k"):
        td, y, tr = load_pair(cache)
        lg = td["logits"].float()
        va = torch.ones(len(y), dtype=torch.bool)
        va[tr] = False
        dec = {"glob_r16_ro": global_scalar_logits(td, tr), "alloc32_global": allocated_scalar_logits(td, tr, 32)[0], "top3": topk_logits(lg, 3), "top6": topk_logits(lg, 6)}
        res[cache] = {}
        for rows, idx in (("train", tr), ("held_out", va.nonzero()[:, 0])):
            res[cache][rows] = {"teacher_top1": float((lg[idx].argmax(1) == y[idx]).float().mean()), "tables": {k: measure(lg[idx], d[idx], y[idx], 100) for k, d in dec.items()}}
            print(cache, rows, "teacher top-1", round(res[cache][rows]["teacher_top1"], 4))
            for k, m in res[cache][rows]["tables"].items():
                print(f"  {k:15s} stored {m['stored']['zkl']:.3f} |", " ".join(f"{n} {v['zkl']:.3f} ({v['removed_vs_label']:.3f})" for n, v in m.items() if isinstance(v, dict) and n != "stored"), f"| top1=label {m['stored_top1_is_label']:.3f}")
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(4)
    main()
