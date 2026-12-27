#!/usr/bin/env python3
"""Score the locked predictions on held-out accuracy: loss weight (LW), shared error (SE) and one-byte tables (OB).

A block is scored only when every run it needs has finished, so that no partial comparison is printed. Written
before any of the shared-error and one-byte runs. Differences are paired by training seed, with 95% t intervals.
Verdicts use the unrounded values in ``exact`` (mean and lower end of the interval).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "artifacts/summary_icml_locked_runs.json"
FILES = {"r32x4_r8x4": ("artifacts/summary_icml_r32x4_lowrate_45k.json", "bt_r8x4_"), "r56_r20": ("artifacts/summary_icml_r56_breakthroughs_45k.json", "bt_r20_")}
MAIN = (456, 789, 1000)
SIX = (*MAIN, 1, 2, 3)
A, B = "r32x4_r8x4", "r56_r20"
NEEDS = {
    "loss_weight": [(B, a, MAIN) for a in ("ce", "alloc32_global", "alloc32_global_w1", "alloc32_global_w3", "pre_pca_r16_ro", "pre_pca_r16_ro_w1", "pre_pca_r16_ro_w3")]
    + [(A, a, MAIN) for a in ("ce", "alloc32_global", "alloc32_global_w3", "pre_pca_r16_ro")],
    # SE1 to SE3 need only these runs, so they can be scored before the repair and reference runs finish.
    "shared_error_primary": [(B, a, SIX) for a in ("err_same", "err_flip")] + [(A, a, MAIN) for a in ("err_same", "err_flip")] + [(p, "ce", MAIN) for p in (A, B)],
    "repair": [(p, a, MAIN) for p in (A, B) for a in ("alloc32_repaired", "alloc32_global", "class_mean", "ce", "pre_pca_r16_ro")],
    "shared_error": [(B, a, SIX) for a in ("err_same", "err_flip")] + [(A, a, MAIN) for a in ("err_same", "err_flip")]
    + [(p, a, MAIN) for p in (A, B) for a in ("alloc32_repaired", "alloc32_global", "class_mean", "ce", "fp16_logits", "pre_pca_r16_ro")],
    "topk_repair": [(p, a, MAIN) for p in (A, B) for a in ("top3", "top3_repaired", "ce", "class_mean")],
    "one_byte": [(p, a, MAIN) for p in (A, B) for a in ("rvq1_global", "alloc32_global", "ce", "class_mean")] + [(A, "alloc64_global", MAIN)],
}


def load() -> dict[tuple[str, str], dict[int, float]]:
    out = {}
    for pair, (path, prefix) in FILES.items():
        with open(path) as fh:
            for tag, c in json.load(fh)["candidates"].items():
                out[pair, tag.removeprefix(prefix)] = {int(s): float(v) for s, v in c["seed_map"].items()}
    return out


def paired(a: dict[int, float], b: dict[int, float], seeds: tuple[int, ...]) -> dict[str, Any]:
    d = np.array([a[s] - b[s] for s in seeds])
    half = float(student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
    return {"mean": round(float(d.mean()), 2), "exact": [float(d.mean()), float(d.mean()) - half], "t95": [round(float(d.mean()) - half, 2), round(float(d.mean()) + half, 2)], "per_seed": [round(float(x), 2) for x in d]}


def score(acc: dict[tuple[str, str], dict[int, float]]) -> dict[str, Any]:
    def mean(p: str, a: str, seeds: tuple[int, ...] = MAIN) -> float:
        return float(np.mean([acc[p, a][s] for s in seeds]))

    def diff(p: str, a: str, b: str, seeds: tuple[int, ...] = MAIN) -> dict[str, Any]:
        return paired(acc[p, a], acc[p, b], seeds)

    res: dict[str, Any] = {}
    for block, needs in NEEDS.items():
        missing = [f"{p}/{a}/{s}" for p, a, seeds in needs for s in seeds if s not in acc.get((p, a), {})]
        if missing:
            res[block] = {"complete": False, "missing_runs": len(missing)}
            continue
        r: dict[str, Any] = {"complete": True, "means": {f"{p}/{a}": round(mean(p, a, seeds), 2) for p, a, seeds in needs},
                             "std": {f"{p}/{a}": round(float(np.std([acc[p, a][s] for s in seeds], ddof=1)), 2) for p, a, seeds in needs}}
        if block == "loss_weight":
            best = {B: max(("alloc32_global", "alloc32_global_w1", "alloc32_global_w3"), key=lambda a: mean(B, a)), A: max(("alloc32_global", "alloc32_global_w3"), key=lambda a: mean(A, a))}
            r["best_class_blind_arm"] = best
            r["contrasts"] = {p: {"best_blind - ce": diff(p, best[p], "ce"), "pre_pca_w9 - best_blind": diff(p, "pre_pca_r16_ro", best[p])} for p in (A, B)}
            r["verdicts"] = {"LW1": all(mean(p, best[p]) - mean(p, "ce") <= 0.5 for p in (A, B)), "LW2": all(mean(p, best[p]) < mean(p, "pre_pca_r16_ro") for p in (A, B))}
        elif block == "shared_error_primary":
            seeds = {A: MAIN, B: SIX}
            c = r["contrasts"] = {p: {"flip - same": diff(p, "err_flip", "err_same", seeds[p]), "err_same - ce": diff(p, "err_same", "ce"), "err_flip - ce": diff(p, "err_flip", "ce")} for p in (A, B)}
            need = {A: 1.0, B: 0.5}
            se1 = {p: c[p]["flip - same"]["exact"][0] >= need[p] and c[p]["flip - same"]["exact"][1] > 0 for p in (A, B)}
            r["SE1_by_pair"] = se1
            r["verdicts"] = {"SE1": all(se1.values()), "SE2": all(mean(p, "err_same") - mean(p, "ce") <= 0.5 for p in (A, B)), "SE3": all(mean(p, "err_flip") > mean(p, "ce") for p in (A, B))}
        elif block == "repair":
            c = r["contrasts"] = {p: {f"alloc32_repaired - {b}": diff(p, "alloc32_repaired", b) for b in ("alloc32_global", "class_mean", "ce", "pre_pca_r16_ro")} for p in (A, B)}
            r["verdicts"] = {"SE4": c[A]["alloc32_repaired - alloc32_global"]["exact"][0] >= 1.5 and c[B]["alloc32_repaired - alloc32_global"]["exact"][0] >= 0.5,
                             "SE4b": mean(B, "alloc32_repaired") > mean(B, "class_mean")}
        elif block == "shared_error":
            seeds = {A: MAIN, B: SIX}
            c = r["contrasts"] = {p: {"flip - same": diff(p, "err_flip", "err_same", seeds[p]), **{f"{x} - {y}": diff(p, x, y) for x, y in (
                ("err_same", "ce"), ("err_flip", "ce"), ("alloc32_repaired", "alloc32_global"),
                ("alloc32_repaired", "class_mean"), ("alloc32_repaired", "pre_pca_r16_ro"), ("fp16_logits", "err_same"), ("fp16_logits", "err_flip"),
                ("fp16_logits", "ce"), ("fp16_logits", "alloc32_repaired"))}} for p in (A, B)}
            r["share_of_loss_recovered_by_flip"] = {p: round((mean(p, "err_flip") - mean(p, "err_same")) / (mean(p, "fp16_logits") - mean(p, "err_same")), 3) for p in (A, B)}
            need = {A: 1.0, B: 0.5}
            se1 = {p: c[p]["flip - same"]["exact"][0] >= need[p] and c[p]["flip - same"]["exact"][1] > 0 for p in (A, B)}
            r["SE1_by_pair"] = se1
            r["verdicts"] = {
                "SE1": all(se1.values()), "SE2": all(mean(p, "err_same") - mean(p, "ce") <= 0.5 for p in (A, B)), "SE3": all(mean(p, "err_flip") > mean(p, "ce") for p in (A, B)),
                "SE4": c[A]["alloc32_repaired - alloc32_global"]["exact"][0] >= 1.5 and c[B]["alloc32_repaired - alloc32_global"]["exact"][0] >= 0.5,
                "SE4b": mean(B, "alloc32_repaired") > mean(B, "class_mean"),
            }
            r["not_tested"] = {"SE5": "err_half was dropped before any of its runs started, see artifacts/prereg_deviations.json"}
        elif block == "topk_repair":
            c = r["contrasts"] = {p: {"top3_repaired - top3": diff(p, "top3_repaired", "top3"), **{f"{x} - {y}": diff(p, x, y) for x, y in (("top3", "ce"), ("top3_repaired", "ce"), ("top3_repaired", "class_mean"))}} for p in (A, B)}
            r["verdicts"] = {"TK1": c[A]["top3_repaired - top3"]["exact"][0] >= 1.0 and c[B]["top3_repaired - top3"]["exact"][0] >= 0.5,
                             "TK2": mean(A, "top3_repaired") - mean(A, "ce") >= 1.5 and mean(B, "top3_repaired") > mean(B, "ce"),
                             "TK3": all(mean(p, "top3") - mean(p, "ce") <= 0.5 for p in (A, B))}
        else:
            r["contrasts"] = {A: {f"rvq1_global - {b}": diff(A, "rvq1_global", b) for b in ("alloc64_global", "alloc32_global", "ce", "class_mean")},
                              B: {f"rvq1_global - {b}": diff(B, "rvq1_global", b) for b in ("alloc32_global", "ce", "class_mean")}}
            r["verdicts"] = {"OB1": r["contrasts"][A]["rvq1_global - alloc64_global"]["exact"][0] >= 1.0, "OB2": all(mean(p, "rvq1_global") > mean(p, "alloc32_global") for p in (A, B)),
                             "OB3": mean(A, "rvq1_global") - mean(A, "ce") >= 1.5}
        res[block] = r
    return res


def main() -> None:
    res = score(load())
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    for block, r in res.items():
        print(block, "complete" if r["complete"] else f"waiting for {r['missing_runs']} runs")
        for k in ("means", "std", "best_class_blind_arm", "share_of_loss_recovered_by_flip", "verdicts", "not_tested"):
            if k in r:
                print("  ", k, r[k])
        for p, cs in r.get("contrasts", {}).items():
            for name, v in cs.items():
                print(f"   {p} {name:34s} {v}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
