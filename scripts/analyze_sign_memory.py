#!/usr/bin/env python3
"""Do students memorize random-sign target error? (exploratory, written after SE1 failed on one pair)

The random-sign target of image i is z_i + g s_i b_{y_i}. The sign is independent of the image, so a student can
only reproduce it by memorizing that image. The slope of the student's output on g s_i b_{y_i} is 0 without
memory and 1 with full memory. Measured on a third of the training images without augmentation. ``averaged``
is the target that a student without memory would fit: the mean of the softened targets over both signs.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json

import torch

from scripts.analyze_error_transfer import outputs
from scripts.evaluate_final_matrix import PAIRS, _base
from scripts.shared_error import _kl, _soft, global_scalar_logits, load_pair, shared_error_logits
from simhash_csd.core import logit_standardize
from simhash_csd.data import _load_raw_cifar100

OUT = "artifacts/summary_icml_sign_memory.json"


def main() -> None:
    images = _load_raw_cifar100(train=True)[0]
    res = {}
    for pair, cache, seeds in (("r32x4_r8x4", "r32x4_45k", (456, 789, 1000)), ("r56_r20", "r56_45k", (456, 789, 1000, 1, 2, 3))):
        td, y, tr = load_pair(cache)
        zt, dec = logit_standardize(td["logits"].float()), global_scalar_logits(td, tr)
        rows = []
        for s in seeds:
            sub = tr[:: 3]  # 15k rows, every class
            e = (shared_error_logits(td["logits"], dec, y, tr, s)[0]["flip"] - zt)[sub]
            z = outputs(_base(pair, "err_flip", s) + "_last.pth", PAIRS[pair][1], images[sub])
            rows.append({"seed": s, "slope": round(float((z * e).sum() / e.pow(2).sum()), 4), "train_top1": round(100 * float((z.argmax(1) == y[sub]).float().mean()), 2)})
        same, gain = shared_error_logits(td["logits"], dec, y, tr, seeds[0])
        p, b = _soft(td["logits"].float()[tr]), gain["flip"] * (same["same"] - zt)[tr]
        stored, mean = _soft(same["flip"][tr]), (_soft(zt[tr] + b) + _soft(zt[tr] - b)) / 2
        target = {k: {"zkl": round(4 * float(_kl(p, q).mean()), 4), "names_label": round(float((q.argmax(1) == y[tr]).float().mean()), 3)} for k, q in (("stored", stored), ("averaged", mean))}
        res[pair] = {"target": target, "per_seed": rows, "slope_mean": round(sum(r["slope"] for r in rows) / len(rows), 4)}
        print(pair, res[pair], flush=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(4)
    main()
