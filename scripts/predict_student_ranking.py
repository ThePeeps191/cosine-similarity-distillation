"""Prospective test of within-class fidelity as a predictor of student accuracy.

Within-Class Standardized Logit Cosine (WC-Cos) was selected post hoc on eight R56->R20 readouts,
so its in-sample rank agreement is not evidence of prediction. This script fixes the test before
the outcomes exist:

  ``--lock``   builds the decoded target table of every pending low-rate / consumer arm with the
               exact ``train_student`` codec calls, scores each table with several fidelity metrics
               on the 45k training rows, and writes predictions to
               ``artifacts/prereg_student_ranking.json``. Refuses to overwrite a locked file.
  ``--score``  joins the locked predictions with finished student runs and writes
               ``artifacts/summary_icml_prospective_ranking.json``.

Calibration: accuracy gain over the class-mean arm, as a fraction of a high-fidelity reference
arm's gain, is fit linearly against each metric on the eight R56 calibration arms only. It is then
transferred unchanged to R32x4->R8x4 and to the new R56 arms.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import datetime as dt
import json
import subprocess
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from scripts.verify_icml_theory import stratified_split_indices
from scripts.verify_icml_unified_metrics import _wc_metrics
from simhash_csd.core import (
    build_csd_artifacts,
    pack_mixed_bit_residual,
    pack_resid_sparse_topk,
    reconstruct_l3_sketches,
    unpack_mixed_bit_residual,
    unpack_resid_sparse_topk,
)

LOCK_PATH = "artifacts/prereg_student_ranking.json"
NOISE_LOCK_PATH = "artifacts/prereg_noise_repair.json"
SCORE_PATH = "artifacts/summary_icml_prospective_ranking.json"
METRICS = ("neg_zkl_t2", "wc_cos", "nt_wc_cos", "wc_r2")
K = 100


def _load(path: str) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _readout(td: dict[str, Any], tr: torch.Tensor, r: int, mode: str, pca: str = "post_pca",
             labels: torch.Tensor | None = None, control: str = "none") -> tuple[torch.Tensor, int]:
    """Decode the readout logits exactly as ``train_student(method='csd_rel')`` does (sketch_seed=0)."""
    t = td if labels is None else {**td, "labels": labels}
    art = build_csd_artifacts(
        t, r=r, num_classes=K, quant="2bit_lloyd", orthogonal=True, center=True, seed=0,
        use_pca_rand_orth=True, train_indices=tr, feat_norm_mode="center_std", residual_mode=mode,
        residual_pca_mode=pca, save_classifier_readout=True,
    )
    _, lg = reconstruct_l3_sketches(
        art["sample_jl_artifacts"], labels=t["labels"], residual_control=control, shuffle_seed=0, train_indices=tr,
    )
    assert lg is not None
    sb = art["storage_bytes"]
    return lg, int(sb.get("csd_rel_l3_readout_only", sb["csd_rel_l3"]))


def _score(td: dict[str, Any], tr: torch.Tensor, lg: torch.Tensor) -> dict[str, float]:
    m = _wc_metrics(td["logits"].float()[tr], lg[tr], td["labels"].long()[tr], K)
    return {"neg_zkl_t2": -m["zkl_t2"], "wc_cos": m["wc_cos"], "nt_wc_cos": m["nt_wc_cos"], "wc_r2": m["wc_r2"]}


def _mixed(td: dict[str, Any], tr: torch.Tensor, budget: int) -> torch.Tensor:
    y = td["labels"].long()
    return unpack_mixed_bit_residual(
        pack_mixed_bit_residual(td["logits"], y, target_total_bytes=budget, num_classes=K, fit_indices=tr), labels=y,
    )


def _calibration() -> dict[str, dict[str, float]]:
    """Gain fraction g = (acc - acc_class_mean) / (acc_ref - acc_class_mean) on the 8 R56 arms.

    The reference is the high-rate class-residual readout (available on both architectures).
    """
    aud = json.load(open("artifacts/summary_icml_unified_metrics.json"))["r56_student_predictor_audit"]["codecs"]
    lo, hi = aud["class_mean"]["val_last_s42"], aud["res_r60"]["val_last_s42"]
    g = np.array([(c["val_last_s42"] - lo) / (hi - lo) for c in aud.values()])
    fits = {}
    for m in METRICS:
        x = np.array([-c["zkl_t2"] if m == "neg_zkl_t2" else c[m] for c in aud.values()])
        slope, icpt = np.polyfit(x, g, 1)
        fits[m] = {"slope": round(float(slope), 5), "intercept": round(float(icpt), 5)}
    return fits


def lock() -> None:
    if _os.path.exists(LOCK_PATH):
        raise SystemExit(f"{LOCK_PATH} is already locked.")
    calib = _calibration()
    done: list[str] = []
    out: dict[str, Any] = {
        "locked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_head_at_lock": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "calibration": calib, "pairs": {},
    }
    for pair, path, summ, ref_r in [
        ("r32x4_r8x4", "results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt", "artifacts/summary_icml_r32x4_lowrate_45k.json", 124),
        ("r56_r20", "results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt", "artifacts/summary_icml_r56_breakthroughs_45k.json", 60),
    ]:
        if _os.path.exists(summ):
            done += [f"{pair}:{t}" for t in json.load(open(summ))["candidates"]]
        td = _load(path)
        y = td["labels"].long()
        tr, _ = stratified_split_indices(y, K, 0.1, 0)
        ref, _ = _readout(td, tr, ref_r, "class_residual")
        arms: dict[str, torch.Tensor] = {}
        pre = "bt_r8x4" if pair.startswith("r32x4") else "bt_r20"
        if pre == "bt_r8x4":
            arms[f"{pre}_class_mean"] = _readout(td, tr, 16, "class_residual", "pre_pca", control="centroid_only")[0]
        arms[f"{pre}_glob_r16_ro"] = _readout(td, tr, 16, "none")[0]
        arms[f"{pre}_post_pca_r16_ro"] = _readout(td, tr, 16, "class_residual", "post_pca")[0]
        arms[f"{pre}_pre_pca_r16_ro"] = _readout(td, tr, 16, "class_residual", "pre_pca")[0]
        if pre == "bt_r8x4":
            arms[f"{pre}_mid_pca_r16_ro"] = _readout(td, tr, 16, "class_residual", "mid_pca")[0]
            f = td["l3"].float()
            x = f - f[tr].mean(0, keepdim=True)
            cent = torch.stack([x[tr[y[tr] == c]].mean(0) for c in range(K)])
            idx7 = torch.cdist(x, cent).argmin(1).long()
            arms[f"{pre}_pre_pca_r16_idx7"] = _readout(td, tr, 16, "class_residual", "pre_pca", labels=idx7)[0]
            arms[f"{pre}_mixed_r16"] = _mixed(td, tr, 212000)
        else:
            arms[f"{pre}_resid_sparse_k6"] = unpack_resid_sparse_topk(
                pack_resid_sparse_topk(td["logits"], y, top_m=6, num_classes=K, fit_indices=tr), labels=y)
        out["pairs"][pair] = {
            "reference_metrics": _score(td, tr, ref),
            "arms": {t: _score(td, tr, lg) for t, lg in arms.items()},
        }
    out["arms_finished_before_lock"] = done
    r32 = out["pairs"]["r32x4_r8x4"]["arms"]
    for pair in out["pairs"].values():
        for a in pair["arms"].values():
            a["predicted_gain_fraction"] = {
                m: round(calib[m]["slope"] * a[m] + calib[m]["intercept"], 4) for m in METRICS}
    out["hypotheses"] = {
        "PR1_discordant_pair": (
            "On R32x4->R8x4 the two metrics disagree about Global r16 vs class-mean targets "
            f"(-Z-KL {r32['bt_r8x4_glob_r16_ro']['neg_zkl_t2']:.3f} vs {r32['bt_r8x4_class_mean']['neg_zkl_t2']:.3f}; "
            f"WC-Cos {r32['bt_r8x4_glob_r16_ro']['wc_cos']:.3f} vs {r32['bt_r8x4_class_mean']['wc_cos']:.3f}). "
            "WC-Cos predicts Global r16 > class-mean in Final Top-1. Z-KL predicts the reverse."),
        "PR2_rank": "Spearman(acc, WC-Cos) > Spearman(acc, -Z-KL) over the 7 R32x4 readout arms.",
        "PR3_transfer": "Mean absolute error of the R56-calibrated gain fraction on R32x4 is lower for WC-Cos than for -Z-KL.",
        "PR4_prepca": "Pre-PCA r16 exceeds Global r16 by >= 1.0 pp Final Top-1 (R32x4->R8x4).",
        "PR5_post_pca": (
            "Post-PCA r16 separates the metrics a second time (Z-KL near Global, WC-Cos near Pre-PCA). WC-Cos predicts "
            "|acc(Post) - acc(Pre)| < |acc(Post) - acc(Global)|. Z-KL predicts the reverse."),
        "failure_rule": "Each hypothesis is reported as failed if its inequality does not hold; no arm is dropped.",
    }
    with open(LOCK_PATH, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


def lock_noise() -> None:
    """Lock predictions for the 20% conditioning-noise repair arms (R32x4->R8x4, r=16)."""
    if _os.path.exists(NOISE_LOCK_PATH):
        raise SystemExit(f"{NOISE_LOCK_PATH} is already locked.")
    from scripts.run_breakthrough_probes import noisy_and_exception_states

    td = _load("results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt")
    y = td["labels"].long()
    tr, _ = stratified_split_indices(y, K, 0.1, 0)
    y_n, state, exc_bytes = noisy_and_exception_states(td["l3"], y, tr)
    arms = {}
    for tag, lab, fb in [("noise20", y_n, "none"), ("noise20_fb", y_n, "min_kl"), ("noise20_exc", state, "none")]:
        art = build_csd_artifacts(
            {**td, "labels": lab}, r=16, num_classes=K, quant="2bit_lloyd", orthogonal=True, center=True, seed=0,
            use_pca_rand_orth=True, train_indices=tr, feat_norm_mode="center_std", residual_mode="class_residual",
            residual_pca_mode="pre_pca", residual_fallback=fb, save_classifier_readout=True,
        )
        _, lg = reconstruct_l3_sketches(art["sample_jl_artifacts"], labels=lab, train_indices=tr)
        assert lg is not None
        arms[f"bt_r8x4_pre_pca_r16_{tag}"] = _score(td, tr, lg)
    out = {
        "locked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "label_noise": 0.20, "exception_payload_bytes": exc_bytes, "n_rows": len(y),
        "exception_rate": round(float((state[tr] != y_n[tr]).float().mean()), 5),
        "state_equals_clean_label": round(float((state[tr] == y[tr]).float().mean()), 5),
        "arms": arms,
        "hypotheses": {
            "NR1": "Exception index recovers at least 75% of the Final Top-1 lost by plain conditioning at 20% noise (loss measured against clean Pre-PCA r16).",
            "NR2": "Exception index exceeds the 1-bit min_kl fallback in Final Top-1.",
            "NR3": "Plain noisy Pre-PCA lands within 0.5 pp of clean Global r16 (equal WC-Cos), although its Z-KL is less than half of Global's.",
        },
    }
    with open(NOISE_LOCK_PATH, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


def score() -> None:
    lk = json.load(open(LOCK_PATH))
    out: dict[str, Any] = {"lock": LOCK_PATH, "pairs": {}}
    refs = {
        "r32x4_r8x4": ("artifacts/summary_icml_r32x4_lowrate_45k.json", "bt_r8x4_class_mean", 75.30),
        "r56_r20": ("artifacts/summary_icml_r56_breakthroughs_45k.json", None, 69.50),
    }
    for pair, (path, lo_tag, hi) in refs.items():
        if not _os.path.exists(path):
            continue
        cands = json.load(open(path))["candidates"]
        arms = {t: a for t, a in lk["pairs"][pair]["arms"].items() if t in cands}
        if len(arms) < 3 or (lo_tag and lo_tag not in cands):
            continue
        acc = {t: float(cands[t]["seed_map"]["42"]) for t in arms}
        lo = acc[lo_tag] if lo_tag else 67.20
        tags = list(arms)
        a_vec = np.array([acc[t] for t in tags])
        g_obs = (a_vec - lo) / (hi - lo)
        res: dict[str, Any] = {"seed": 42, "acc": acc, "class_mean_acc": lo, "reference_acc": hi, "metrics": {}}
        for m in METRICS:
            v = np.array([arms[t][m] for t in tags])
            g_hat = np.array([arms[t]["predicted_gain_fraction"][m] for t in tags])
            res["metrics"][m] = {
                "spearman": round(float(spearmanr(a_vec, v).statistic), 4),
                "pearson": round(float(pearsonr(a_vec, v).statistic), 4),
                "transfer_mae_pp": round(float(np.abs(g_hat - g_obs).mean() * (hi - lo)), 3),
            }
        out["pairs"][pair] = res
    with open(SCORE_PATH, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--lock", action="store_true")
    g.add_argument("--lock-noise", action="store_true")
    g.add_argument("--score", action="store_true")
    a = p.parse_args()
    lock() if a.lock else lock_noise() if a.lock_noise else score()


if __name__ == "__main__":
    main()
