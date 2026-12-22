"""Paired statistics and verdicts for the locked low-rate student predictions.

Written before any R32x4 low-rate arm finished. Every comparison listed in PAIRS is reported.

    .venv/bin/python scripts/analyze_student_runs.py

Per seed: discordant counts and the exact two-sided McNemar p-value on the 5k held-out images.
Over seeds: mean difference with a 95% interval from a bootstrap that resamples images and keeps
the seeds of an image together. The interval covers image sampling, not seed-to-seed variation,
so per-seed differences are listed beside it.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

OUT = "artifacts/summary_icml_student_statistics.json"
R32, R20 = "bt_r8x4_", "bt_r20_"
PAIRS: dict[str, dict[str, Any]] = {
    "r32x4_r8x4": {
        "summary": "artifacts/summary_icml_r32x4_lowrate_45k.json", "student": "resnet8x4",
        "pairs": [
            ("class_mean", "ce"), ("glob_r16_ro", "class_mean"), ("post_pca_r16_ro", "glob_r16_ro"),
            ("pre_pca_r16_ro", "glob_r16_ro"), ("pre_pca_r16_ro", "class_mean"), ("pre_pca_r16_ro", "post_pca_r16_ro"),
            ("mid_pca_r16_ro", "class_mean"), ("mid_pca_r16_ro", "pre_pca_r16_ro"), ("pre_pca_r16_idx7", "pre_pca_r16_ro"), ("mixed_r16", "pre_pca_r16_ro"),
            # Vector-quantized and cluster-conditioned targets (hypotheses RV1-RV3, CI1, CI2)
            ("rvq4_global", "glob_r16_ro"), ("rvq4_global", "pre_pca_r16_ro"), ("rvq4_class", "pre_pca_r16_ro"), ("rvq4_class", "rvq4_global"),
            ("rvq2_global", "glob_r16_ro"), ("kmeans256_r12", "pre_pca_r16_ro"), ("rvq4_global", "class_mean"),
            ("pre_pca_r16_noise20", "pre_pca_r16_ro"), ("pre_pca_r16_noise20", "glob_r16_ro"),
            ("pre_pca_r16_noise20_fb", "pre_pca_r16_noise20"), ("pre_pca_r16_noise20_exc", "pre_pca_r16_noise20_fb"),
            ("pre_pca_r16_noise20_exc", "pre_pca_r16_ro"),
        ],
        "prefix": R32,
    },
    "r56_r20": {
        "summary": "artifacts/summary_icml_r56_breakthroughs_45k.json", "student": "resnet20",
        "pairs": [
            ("post_pca_r16_ro", "glob_r16_ro"), ("pre_pca_r16_ro", "glob_r16_ro"), ("pre_pca_r16_ro", "post_pca_r16_ro"),
            ("resid_sparse_k6", "glob_r16_ro"), ("u_from_m", "uni_cent_feat"),
            ("rvq4_global", "glob_r16_ro"), ("rvq4_global", "pre_pca_r16_ro"), ("rvq4_class", "pre_pca_r16_ro"), ("rvq4_class", "rvq4_global"),
            ("rvq2_global", "glob_r16_ro"), ("kmeans256_r12", "pre_pca_r16_ro"),
        ],
        "prefix": R20,
    },
}
# Runs behind Table 2 of the paper (R56 -> R20, seed 42). These finished before this script was written.
TABLE2 = [
    ("p0_r20_ctrl_centroid_zkd", "lf_r20_ce"), ("p0_r20_classmean_zkd", "lf_r20_ce"), ("p0_r20_ctrl_shuf_zkd", "lf_r20_ce"),
    ("p0_r20_sparse6_zkd", "lf_r20_ce"), ("p0_r20_sparse6_zkd", "p0_r20_classmean_zkd"), ("p0_r20_readout_glob_r60_zkd", "p0_r20_sparse6_zkd"),
    ("p0_r20_readout_glob_r60_zkd", "lf_r20_ce"), ("lf_r20_readout_zkd", "p0_r20_readout_glob_r60_zkd"),
    ("p0_r20_mixed_logit_zkd", "lf_r20_readout_zkd"), ("p0_r20_fp16_logits_zkd", "lf_r20_readout_zkd"),
    ("p0_r20_glob_r60_uni", "p0_r20_readout_glob_r60_zkd"), ("lf_r20_uni_dual_zkd", "lf_r20_readout_zkd"),
    ("lf_r20_uni_dual_zkd", "p0_r20_fp16_logits_zkd"), ("p0_r20_uni_shuf_feat", "lf_r20_uni_dual_zkd"), ("p0_r20_uni_shuf_pred", "lf_r20_uni_dual_zkd"),
    ("p0_r20_online_zkd_warm", "lf_r20_online_zkd"),
]


def _correct(tag: str, student: str, seed: str, y_val: np.ndarray) -> np.ndarray | None:
    path = f"results/{tag}_{student}_s{seed}_e240_history.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        h = json.load(f)
    if "last_eval_preds" not in h:
        return None
    c = np.asarray(h["last_eval_preds"]) == y_val
    if abs(100 * c.mean() - h["last_val_acc"]) > 0.011:
        raise RuntimeError(f"{path}: stored predictions do not reproduce the logged accuracy")
    return c


def compare(a: str, b: str, student: str, seeds: list[str], y_val: np.ndarray, n_boot: int = 10000) -> dict[str, Any] | None:
    ca, cb = [], []
    used = []
    for s in seeds:
        x, z = _correct(a, student, s, y_val), _correct(b, student, s, y_val)
        if x is not None and z is not None:
            ca.append(x); cb.append(z); used.append(s)
    if not used:
        return None
    d = np.stack(ca).astype(float) - np.stack(cb).astype(float)
    per_seed = {}
    for s, row in zip(used, d):
        win, loss = int((row > 0).sum()), int((row < 0).sum())
        per_seed[s] = {"diff_pp": round(100 * float(row.mean()), 2), "a_only": win, "b_only": loss,
                       "mcnemar_p": float(f"{binomtest(win, win + loss).pvalue:.3g}") if win + loss else 1.0}
    img = d.mean(0)
    rng = np.random.default_rng(0)
    boot = np.array([img[rng.integers(0, len(img), len(img))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(100 * boot, [2.5, 97.5])
    return {"n_seeds": len(used), "mean_diff_pp": round(100 * float(d.mean()), 2),
            "image_bootstrap_ci95_pp": [round(float(lo), 2), round(float(hi), 2)], "per_seed": per_seed}


def verdicts(cands: dict[str, Any], rank: dict[str, Any] | None) -> dict[str, Any]:
    """Locked hypotheses at the locked seed (42) and on the mean over the seeds shared by the arms involved."""
    def acc(names: list[str], mode: str) -> dict[str, float] | None:
        maps = [cands.get(R32 + n, {}).get("seed_map", {}) for n in names]
        shared = {"42"} if mode == "seed42" else set.intersection(*(set(m) for m in maps))
        if not shared or any(not shared <= set(m) for m in maps):
            return None
        return {n: float(np.mean([m[s] for s in shared])) for n, m in zip(names, maps)} | {"_n": len(shared)}

    rules = {
        "PR1": (["glob_r16_ro", "class_mean"], lambda v: v["glob_r16_ro"] > v["class_mean"]),
        "PR4": (["pre_pca_r16_ro", "glob_r16_ro"], lambda v: v["pre_pca_r16_ro"] - v["glob_r16_ro"] >= 1.0),
        "PR5": (["post_pca_r16_ro", "pre_pca_r16_ro", "glob_r16_ro"],
                lambda v: abs(v["post_pca_r16_ro"] - v["pre_pca_r16_ro"]) < abs(v["post_pca_r16_ro"] - v["glob_r16_ro"])),
        "NR1": (["pre_pca_r16_ro", "pre_pca_r16_noise20", "pre_pca_r16_noise20_exc"],
                lambda v: v["pre_pca_r16_noise20_exc"] - v["pre_pca_r16_noise20"] >= 0.75 * (v["pre_pca_r16_ro"] - v["pre_pca_r16_noise20"])),
        "NR2": (["pre_pca_r16_noise20_exc", "pre_pca_r16_noise20_fb"], lambda v: v["pre_pca_r16_noise20_exc"] > v["pre_pca_r16_noise20_fb"]),
        "NR3": (["pre_pca_r16_noise20", "glob_r16_ro"], lambda v: abs(v["pre_pca_r16_noise20"] - v["glob_r16_ro"]) <= 0.5),
    }
    out: dict[str, Any] = {}
    for name, (arms, rule) in rules.items():
        for mode in ("seed42", "seed_mean"):
            v = acc(arms, mode)
            if v is not None:
                n = v.pop("_n")
                out.setdefault(name, {})[mode] = {"holds": bool(rule(v)), "n_seeds": n, "acc": {k: round(x, 2) for k, x in v.items()}}
    if rank and "r32x4_r8x4" in rank.get("pairs", {}):
        m = rank["pairs"]["r32x4_r8x4"]["metrics"]
        out["PR2"] = {"seed42": {"holds": m["wc_cos"]["spearman"] > m["neg_zkl_t2"]["spearman"], "n_arms": len(rank["pairs"]["r32x4_r8x4"]["acc"])}}
        out["PR3"] = {"seed42": {"holds": m["wc_cos"]["transfer_mae_pp"] < m["neg_zkl_t2"]["transfer_mae_pp"], "n_arms": len(rank["pairs"]["r32x4_r8x4"]["acc"])}}
    return out


def main() -> None:
    import torch
    import torchvision

    from scripts.verify_icml_theory import stratified_split_indices

    y = torch.tensor(torchvision.datasets.CIFAR100("data", train=True, download=False).targets)
    _, va = stratified_split_indices(y, 100, 0.1, 0)
    y_val = y[va].numpy()
    out: dict[str, Any] = {"n_images": len(y_val), "comparisons": {}}
    out["comparisons"]["r56_r20_table2"] = {
        f"{a} - {b}": r for a, b in TABLE2 if (r := compare(f"{a}_crd240", f"{b}_crd240", "resnet20", ["42"], y_val))}
    # Rank-16 ResNet-20 arms against runs from the earlier sweep (different file naming, same split and seed)
    out["comparisons"]["r56_r20_rank16_vs_earlier"] = {
        f"{x} - {z}": r for x in ("glob_r16_ro", "post_pca_r16_ro", "pre_pca_r16_ro", "resid_sparse_k6", "class_mean_w3", "rvq4_global", "rvq2_global", "kmeans256_r12")
        for z in ("lf_r20_ce", "p0_r20_classmean_zkd", "lf_r20_readout_zkd")
        if (r := compare(R20 + x, f"{z}_crd240", "resnet20", ["42"], y_val))}
    for key, spec in PAIRS.items():
        if not os.path.exists(spec["summary"]):
            continue
        with open(spec["summary"]) as f:
            cands = json.load(f)["candidates"]
        res = {}
        for a, b in spec["pairs"]:
            ta, tb = spec["prefix"] + a, spec["prefix"] + b
            seeds = sorted(set(cands.get(ta, {}).get("seed_map", {})) & set(cands.get(tb, {}).get("seed_map", {})), key=int)
            r = compare(ta, tb, spec["student"], seeds, y_val) if seeds else None
            if r:
                res[f"{a} - {b}"] = r
        out["comparisons"][key] = res
        if key == "r32x4_r8x4":
            sp = "artifacts/summary_icml_prospective_ranking.json"
            rank = json.load(open(sp)) if os.path.exists(sp) else None
            out["locked_hypotheses"] = verdicts(cands, rank)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
