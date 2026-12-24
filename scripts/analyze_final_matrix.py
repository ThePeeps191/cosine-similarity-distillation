"""Paired statistics of the final matrix from its saved test predictions (no model is run).

    .venv/bin/python scripts/analyze_final_matrix.py

For each contrast: per-seed differences, a t interval over the three seeds, and an image bootstrap that keeps
the seeds of an image together. The two intervals cover different sources of variation.
``class_damage`` is exploratory and was written after the test evaluation: it relates the error of a decoded
class mean, measured on training rows, to the change in test accuracy on that class.
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from scripts.evaluate_final_matrix import BLIND, KEEPS_CLASS, LOCK, PREDICTIONS  # noqa: E402

OUT = "artifacts/summary_icml_final_matrix_stats.json"
CACHE_OF = {"r32x4_r8x4": "r32x4_45k", "r56_r20": "r56_45k"}
N_BOOT = 10000


def contrast(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """``a`` and ``b`` are boolean (seeds, images) arrays of correct predictions."""
    d = 100 * (a.astype(float) - b.astype(float))
    seed = d.mean(1)
    half = float(student_t.ppf(0.975, len(seed) - 1) * seed.std(ddof=1) / math.sqrt(len(seed)))
    # The seed-averaged difference of one image takes few values, so resampling images is a multinomial draw over them.
    v, n = np.unique(np.round(d.mean(0), 6), return_counts=True)
    boot = rng.multinomial(n.sum(), n / n.sum(), size=N_BOOT) @ v / n.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(float(d.mean()), 2), "per_seed": [round(float(s), 2) for s in seed], "seed_t95": [round(float(seed.mean()) - half, 2), round(float(seed.mean()) + half, 2)],
            "image_boot95": [round(float(lo), 2), round(float(hi), 2)]}


def class_damage(pair: str, ok: dict[str, np.ndarray], labels: np.ndarray) -> dict[str, Any]:
    from scripts.predict_student_ranking import _readout
    from scripts.verify_icml_theory import stratified_split_indices
    from scripts.verify_label_value import CACHES, allocated_scalar_logits, class_means
    from simhash_csd.core import logit_standardize

    td = torch.load(CACHES[CACHE_OF[pair]], map_location="cpu", weights_only=False)
    y = td["labels"].long()
    tr, _ = stratified_split_indices(y, 100, 0.1, 0)
    true = class_means(logit_standardize(td["logits"].float()[tr]), y[tr])
    out: dict[str, Any] = {}
    for arm, dec in (("glob_r16_ro", _readout(td, tr, 16, "none")[0]), ("alloc32_global", allocated_scalar_logits(td, tr, 32)[0]),
                     ("mid_pca_r16_ro", _readout(td, tr, 16, "class_residual", "mid_pca")[0])):
        m = class_means(logit_standardize(dec[tr]), y[tr])
        err = ((m - true).pow(2).sum(1) / true.pow(2).sum(1)).numpy()
        out[arm] = {"classes_misnamed": int((m.argmax(1) != torch.arange(100)).sum()), "median_relative_error": round(float(np.median(err)), 4)}
        if arm in BLIND:
            out[arm]["relative_error_by_class"] = [round(float(e), 4) for e in err]
            for ref in ("ce", "mid_pca_r16_ro"):
                hits = {a: np.array([int(ok[a][:, labels == c].sum()) for c in range(100)]) for a in (arm, ref, "ce")}
                count = hits[arm] - hits[ref]  # integers, so that ties are exact when ranking
                change = 100 * count / (len(ok[arm]) * np.bincount(labels, minlength=100))
                r = spearmanr(err, count)
                worst = np.argsort(err)[-25:]
                best = np.argsort(err)[:25]
                rk = [rankdata(v) for v in (err, count, hits["ce"])]
                a, b, c = (np.corrcoef(rk[i], rk[j])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2)))
                out[arm][f"minus_{ref}"] = {"partial_spearman_given_no_teacher_accuracy": round(float((a - b * c) / math.sqrt((1 - b * b) * (1 - c * c))), 3), "spearman": round(float(r.statistic), 3), "p": float(f"{r.pvalue:.2g}"),
                                            "worst_quarter_pp": round(float(change[worst].mean()), 2), "best_quarter_pp": round(float(change[best].mean()), 2),
                                            "change_by_class": [round(float(v), 2) for v in change]}
    return out


def main() -> None:
    with open(LOCK) as f:
        design = json.load(f)["design"]
    z = np.load(PREDICTIONS)
    labels, rng = z["labels"], np.random.default_rng(0)
    res: dict[str, Any] = {"n_images": len(labels), "seeds": design["seeds"], "pairs": {}}
    for pair in design["pairs"]:
        ok = {a: np.stack([z[f"{pair}/{a}/{s}"] == labels for s in design["seeds"]]) for a in design["arms"]}
        c = {f"{a} - {b}": contrast(ok[a], ok[b], rng) for a in design["arms"] for b in design["arms"] if design["arms"].index(a) > design["arms"].index(b)}
        gaps = [d for k in KEEPS_CLASS for g in BLIND for d in (100 * (ok[k].mean(1) - ok[g].mean(1)))]
        res["pairs"][pair] = {"std": {a: round(float(100 * v.mean(1).std(ddof=1)), 2) for a, v in ok.items()}, "contrasts": c,
                              "keeps_vs_blind": {"wins": int(sum(g > 0 for g in gaps)), "n": len(gaps), "min": round(float(min(gaps)), 2), "max": round(float(max(gaps)), 2)},
                              "class_damage_exploratory": class_damage(pair, ok, labels)}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    for p, r in res["pairs"].items():
        print(p, r["std"], r["keeps_vs_blind"])
        for k, v in r["contrasts"].items():
            print(f"  {k:36s} {v}")
        for arm, v in r["class_damage_exploratory"].items():
            print(" ", arm, {k: {a: b for a, b in w.items() if a != "change_by_class"} if isinstance(w, dict) else w for k, w in v.items() if k != "relative_error_by_class"})


if __name__ == "__main__":
    os.chdir(ROOT)
    torch.set_num_threads(3)
    main()
