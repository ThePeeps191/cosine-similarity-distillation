#!/usr/bin/env python3
"""How much of a table's error reaches the student? (exploratory, finished students, held-out images)

The code error of image i is e_i = z(decoded_i) - z(teacher_i). Split it into its class mean b_c, taken on
the training rows, and the remainder. A student trained from the table is compared with the student of the
same seed trained from the Mid-PCA table, whose class-level error is close to zero. Slopes are through the
origin: 1 means that the error arrives in full, 0 that it is absent. Uses the 5k held-out images only.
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

from scripts.evaluate_final_matrix import MEAN, PAIRS, STD, _base, get_model
from scripts.shared_error import class_means, global_scalar_logits, load_pair
from scripts.verify_label_value import allocated_scalar_logits, residual_vq_logits
from simhash_csd.core import logit_standardize

OUT = "artifacts/summary_icml_error_transfer.json"
SEEDS = (456, 789, 1000)
REF = "mid_pca_r16_ro"


@torch.no_grad()
def outputs(path: str, student: str, images: torch.Tensor) -> torch.Tensor:
    net = get_model(student, num_classes=100)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return logit_standardize(torch.cat([net((images[i : i + 500].float() - MEAN) / STD) for i in range(0, len(images), 500)]))


def slope(target: torch.Tensor, error: torch.Tensor) -> dict[str, float]:
    """Least-squares slope of the student's change on the code error, and their cosine."""
    dot = float((target * error).sum())
    return {"slope": round(dot / float(error.pow(2).sum()), 3), "cos": round(dot / float(error.norm() * target.norm()), 3)}


def main() -> None:
    from simhash_csd.data import _load_raw_cifar100

    raw = torch.as_tensor(_load_raw_cifar100(train=True)[0])
    images = (raw if raw.shape[1] == 3 else raw.permute(0, 3, 1, 2)).float()
    images = images / 255 if images.max() > 1.5 else images
    res: dict[str, Any] = {}
    for pair, cache in (("r32x4_r8x4", "r32x4_45k"), ("r56_r20", "r56_45k")):
        td, y, tr = load_pair(cache)
        va = torch.ones(len(y), dtype=torch.bool).index_fill_(0, tr, False).nonzero()[:, 0]
        zt = logit_standardize(td["logits"].float())
        codes = {"glob_r16_ro": global_scalar_logits(td, tr), "alloc32_global": allocated_scalar_logits(td, tr, 32)[0], "rvq4_global": residual_vq_logits(td, tr, False)[0]}
        ref = {s: outputs(_base(pair, REF, s) + "_last.pth", PAIRS[pair][1], images[va]) for s in SEEDS}
        res[pair] = {"held_out_top1_check": {s: round(100 * float((r.argmax(1) == y[va]).float().mean()), 2) for s, r in ref.items()}}
        for arm, dec in codes.items():
            e = logit_standardize(dec.float()) - zt
            b = class_means(e[tr], y[tr])
            own = e[va] - b[y[va]]
            own = own - class_means(own, y[va])[y[va]]
            rows = []
            for s in SEEDS:
                d = outputs(_base(pair, arm, s) + "_last.pth", PAIRS[pair][1], images[va]) - ref[s]
                m = class_means(d, y[va])
                rows.append({"shared": slope(m, b), "image": slope(d - m[y[va]], own)})
            res[pair][arm] = {"per_seed": rows, **{f"{k}_slope_mean": round(sum(r[k]["slope"] for r in rows) / len(rows), 3) for k in ("shared", "image")},
                              "error_energy_shared": round(float(b[y[tr]].pow(2).mean() / e[tr].pow(2).mean()), 3)}
            print(pair, arm, res[pair][arm])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(4)
    main()
