#!/usr/bin/env python3
"""Balanced test: does error shared by a class cost a student more than the same error with random signs?

One block is one training seed and four students. b is the class-mean error of the class-blind scalar code.
  bal_class_p, bal_class_m   sign drawn once per class (half of the classes +1), and the same signs swapped;
  bal_image_p, bal_image_m   sign drawn once per image, balanced inside each class, and the same signs swapped.
Over the two copies every image receives +b once and -b once in both arms, so all per-image statistics have the
same averages. The top class, the top logit, and the mean and spread of every row equal the teacher's, and +b
and -b have the same Z-KL. ``balanced_targets`` checks these properties and raises if one fails.
Design and rules: artifacts/prereg_balanced_signs.json.

    python scripts/balanced_signs.py r56_r20      # score, only when all 32 runs exist
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import math
from typing import Any

import numpy as np
import torch
from scipy.stats import t as student_t

from ctq_kd.core import logit_standardize
from scripts.diagnose_sign_design import describe, largest_safe, match_size, tail_perturb
from scripts.shared_error import class_means, random_signs

BLOCKS = (11, 12, 13, 14, 15, 16, 17, 18)
ARMS = ("bal_class_p", "bal_class_m", "bal_image_p", "bal_image_m")
SIZE = 2.0
FILES = {"r56_r20": ("artifacts/summary_icml_balanced_signs_r20.json", "bt_r20_"), "r32x4_r8x4": ("artifacts/summary_icml_balanced_signs_r8x4.json", "bt_r8x4_")}


def class_signs(k: int, seed: int) -> torch.Tensor:
    s = torch.ones(k)
    s[torch.randperm(k, generator=torch.Generator().manual_seed(seed))[: k // 2]] = -1.0
    return s


def balanced_targets(teacher: torch.Tensor, decoded: torch.Tensor, y: torch.Tensor, fit: torch.Tensor, block: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The four targets of a block for all rows (rows outside ``fit`` keep the teacher's logits) and their statistics."""
    z, yt = logit_standardize(teacher.float()), y[fit]
    zf = z[fit]
    b = (class_means(logit_standardize(decoded.float()[fit]), yt) - class_means(zf, yt))[yt]
    up, down = match_size(zf, b, largest_safe(zf, b, SIZE), 2.0)
    signs = {"class": class_signs(int(y.max()) + 1, 1000 + block)[yt], "image": random_signs(yt, 2000 + block, 2)}
    out, stats = {}, {}
    for arm, s in signs.items():
        for suffix, v in (("p", s), ("m", -s)):
            t = z.clone()
            t[fit] = tail_perturb(zf, torch.where(v[:, None] > 0, up, -down) * b)
            out[f"bal_{arm}_{suffix}"], stats[f"bal_{arm}_{suffix}"] = t, describe(zf, t[fit], yt)
    check_balance(out, stats, fit)
    return out, stats


def check_balance(out: dict[str, torch.Tensor], stats: dict[str, dict[str, float]], fit: torch.Tensor) -> None:
    pair = {a: torch.stack([out[f"bal_{a}_p"][fit], out[f"bal_{a}_m"][fit]]).sort(0).values for a in ("class", "image")}
    if float((pair["class"] - pair["image"]).abs().max()) > 1e-5:
        raise ValueError("The two arms do not contain the same two targets for every image")
    if any(s["top1_agreement"] < 1.0 for s in stats.values()):
        raise ValueError("A target changes the teacher's top class")
    kl = [s["zkl"] for s in stats.values()]
    if max(kl) - min(kl) > 0.002 * min(kl):
        raise ValueError(f"The sizes of the error differ between the four targets: {kl}")
    if min(stats[f"bal_class_{s}"]["shared_share_prob"] for s in "pm") < 2 * max(stats[f"bal_image_{s}"]["shared_share_prob"] for s in "pm"):
        raise ValueError("The arms do not differ in how much error a class shares")


def score(acc: dict[str, dict[int, float]], need: float = 0.5) -> dict[str, Any]:
    """D = mean of the two image students minus mean of the two class students, one value per block."""
    missing = [f"{a}/{s}" for a in ARMS for s in BLOCKS if s not in acc.get(a, {})]
    if missing:
        return {"complete": False, "missing_runs": len(missing)}
    m = {a: np.array([acc[a][s] for s in BLOCKS]) for a in ARMS}
    d = (m["bal_image_p"] + m["bal_image_m"] - m["bal_class_p"] - m["bal_class_m"]) / 2
    se = float(d.std(ddof=1)) / math.sqrt(len(d))
    low = float(d.mean()) - float(student_t.ppf(0.95, len(d) - 1)) * se
    half = float(student_t.ppf(0.975, len(d) - 1)) * se
    return {"complete": True, "means": {a: float(v.mean()) for a, v in m.items()}, "D_per_block": [round(float(x), 3) for x in d], "D_mean": float(d.mean()),
            "one_sided_95_lower": low, "t95": [float(d.mean()) - half, float(d.mean()) + half], "passes": bool(d.mean() >= need and low > 0)}


def slope(plus: torch.Tensor, minus: torch.Tensor, y: torch.Tensor, imposed: torch.Tensor) -> float:
    """BS2: how much of the imposed class error (K x K) two students trained on swapped signs copy. 1 is all of it."""
    d = class_means((logit_standardize(plus) - logit_standardize(minus)) / 2, y)
    return float((d * imposed).sum() / imposed.pow(2).sum())


def copied_error(pair: str) -> dict[str, Any]:
    """The slope of both arms in every block, on the held-out training rows (never the test set)."""
    from ctq_kd.config import Config
    from ctq_kd.data import _load_raw_cifar100
    from scripts.eval_student_linear_probe import _extract_clean_features_and_logits
    from scripts.shared_error import global_scalar_logits, load_pair

    td, y, tr = load_pair({"r56_r20": "r56_45k", "r32x4_r8x4": "r32x4_45k"}[pair])
    arch, prefix = {"r56_r20": "resnet20", "r32x4_r8x4": "resnet8x4"}[pair], FILES[pair][1]
    held = torch.ones(len(y), dtype=torch.bool)
    held[tr] = False
    images, labels = _load_raw_cifar100(train=True)
    if not torch.equal(labels.long().cpu(), y):
        raise ValueError("The image order differs from the order of the teacher cache")
    dec, cfg = global_scalar_logits(td, tr), Config()
    out: dict[str, Any] = {"class": [], "image": []}
    for block in BLOCKS:
        t = balanced_targets(td["logits"], dec, y, tr, block)[0]
        imposed = class_means((t["bal_class_p"][tr] - t["bal_class_m"][tr]) / 2, y[tr])
        for arm in out:
            p, m = (_extract_clean_features_and_logits(arch, f"results/{prefix}bal_{arm}_{s}_{arch}_s{block}_e240_last.pth", images[held], cfg)[1] for s in "pm")
            out[arm].append(slope(p, m, y[held], imposed))
    out["holds"] = all(c > i for c, i in zip(out["class"], out["image"])) and float(np.mean(out["class"])) >= 0.3
    return out


def main() -> None:
    pair = _sys.argv[1]
    path, prefix = FILES[pair]
    with open(path) as f:
        cands = json.load(f)["candidates"]
    r = score({k.removeprefix(prefix): {int(s): float(v) for s, v in c["seed_map"].items()} for k, c in cands.items()})
    if r["complete"]:
        r = {"BS1": r, "BS2": copied_error(pair)}
        with open(path.replace("summary_icml_balanced_signs", "summary_icml_balanced_score"), "w") as f:
            json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    _os.chdir(_ROOT)
    main()
