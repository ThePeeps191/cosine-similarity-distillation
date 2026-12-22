"""Reviewer-Proofing Vision Suite (Local Apple M6 MPS).

Addresses every experimental gap identified in peer review:
  Stage 1 (algo_screen)      : 100-ep s=42 screening of 3 theory-driven SimHash-CSD upgrades:
                               (a) Lemma-1 SNR-weighted MSE,
                               (b) Pearson-correlation Gram alignment,
                               (c) Label-free SimHash-LSH micro-cluster batching (K=4).
  Stage 2 (table1_baselines) : Adds Online RKD (Park et al., 2019), Online DKD (Zhao et al., 2022),
                               and Online DIST (Huang et al., 2022) directly to Table 1
                               (ResNet-56 -> ResNet-20, 200 ep x 3 seeds).
  Stage 3 (table1_5seed)     : Expands Table 1 headline comparison (Baseline, Online KD, Online SP,
                               SimHash-CSD r=64) from 3 seeds to 5 seeds (42,123,456,789,1024)
                               for tight 95% CIs and formal TOST equivalence tests.
  Stage 4 (kd_fairness)      : Audits tuned Online KD (alpha=0.5, T=4 / T=8) on ResNet-32x4 -> ResNet-20
                               to ensure Online KD is not under-tuned on the capacity-gap benchmark.

Usage:
    python tier_c_local_bench.py --stage all
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import os
from typing import Any

import numpy as np
from scipy import stats

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache
from scripts.run_cifar_benchmarks import _run_if_missing, run_multi_seed_stage, run_screening


def tost_equivalence(a: list[float], b: list[float], delta: float = 0.5) -> dict[str, float]:
    """Two One-Sided Tests (TOST) equivalence test + 95% Welch CI on mean(a) - mean(b)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    na, nb = len(arr_a), len(arr_b)
    diff = float(arr_a.mean() - arr_b.mean())
    va = float(arr_a.var(ddof=1))
    vb = float(arr_b.var(ddof=1))
    se = float(np.sqrt(va / na + vb / nb))
    # Welch-Satterthwaite degrees of freedom
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t_crit = float(stats.t.ppf(0.975, df))
    ci_lo, ci_hi = diff - t_crit * se, diff + t_crit * se
    # TOST for |diff| < delta
    t1 = (diff + delta) / max(se, 1e-12)   # H01: diff <= -delta
    t2 = (delta - diff) / max(se, 1e-12)   # H02: diff >= +delta
    p1 = float(1.0 - stats.t.cdf(t1, df))
    p2 = float(1.0 - stats.t.cdf(t2, df))
    return {
        "diff": diff,
        "se": se,
        "df": float(df),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "tost_delta": float(delta),
        "tost_p": float(max(p1, p2)),
        "welch_p": float(stats.ttest_ind(arr_a, arr_b, equal_var=False).pvalue),
    }


def run_stage1_algo_screen(config: Config) -> list[dict[str, Any]]:
    """Test 3 zero-extra-storage algorithmic upgrades at 100 ep, seed 42."""
    specs = [
        {
            "tag": "simhash_r64_snr", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15,
            "rel_kl_weight": 1.0, "rel_mse_weight": 1.0, "rel_snr_weight": True,
            "warmup_epochs": 10,
            "label": "SimHash-CSD r=64 + Lemma-1 SNR-MSE", "category": "csd_new",
        },
        {
            "tag": "simhash_r64_corr", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15,
            "rel_kl_weight": 1.0, "rel_mse_weight": 0.0, "rel_corr_weight": 1.0,
            "warmup_epochs": 10,
            "label": "SimHash-CSD r=64 + Pearson-Corr Gram", "category": "csd_new",
        },
        {
            "tag": "simhash_r64_lsh", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15,
            "lsh_batch_bits": 8, "warmup_epochs": 10,
            "label": "SimHash-CSD r=64 + LSH Micro-Cluster Batching", "category": "csd_new",
        },
    ]
    run_screening(config, epochs=100, seed=42, specs=specs, title="STAGE 1: ALGORITHMIC UPGRADE SCREENING")
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet56")
    out = []
    for sp in specs:
        h = _run_if_missing(config, teacher_data, sp, student="resnet20", seed=42, epochs=100, save_ckpt=False)
        out.append({"tag": sp["tag"], "label": sp["label"], "best_test_acc": h["best_test_acc"], "tta_test_acc": h["tta_test_acc"]})
    with open(os.path.join(config.results_dir, "summary_algo_screen_e100.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def run_stage2_table1_baselines(config: Config, seeds: list[int] = [42, 123, 456]) -> list[dict[str, Any]]:
    """Add Online RKD, Online DKD, and Online DIST to Table 1 (ResNet-56 -> ResNet-20, 200 ep, 3 seeds)."""
    specs = [
        {
            "tag": "rkd_online", "method": "rkd_online",
            "label": "Online RKD (Park et al., 2019)", "category": "online",
        },
        {
            "tag": "dkd_online", "method": "dkd_online",
            "kd_temp": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0, "warmup_epochs": 20,
            "label": "Online DKD (Zhao et al., 2022)", "category": "online",
        },
        {
            "tag": "dist_online", "method": "dist_online",
            "kd_temp": 4.0,
            "label": "Online DIST (Huang et al., 2022)", "category": "online",
        },
    ]
    rows = run_multi_seed_stage(
        config, specs, student="resnet20", seeds=seeds, epochs=200,
        title="STAGE 2: TABLE 1 MODERN ONLINE BASELINES (ResNet-56 -> ResNet-20, 200 ep)",
        teacher="resnet56", save_ckpt=False,
    )
    with open(os.path.join(config.results_dir, "summary_table1_extra_baselines_e200.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def run_stage3_table1_5seed(config: Config) -> dict[str, Any]:
    """Expand Table 1 primary comparison to 5 seeds (42, 123, 456, 789, 1024) + TOST equivalence."""
    seeds5 = [42, 123, 456, 789, 1024]
    specs = [
        {"tag": "baseline", "method": "baseline", "label": "Student-only (CE)", "category": "baseline"},
        {"tag": "kd_online", "method": "kd_online", "kd_alpha": 0.9, "kd_temp": 4.0, "label": "Online KD (Hinton)", "category": "online"},
        {
            "tag": "sp_online", "method": "sp_online",
            "center": True, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 20,
            "label": "Online SP (Full-Precision Oracle)", "category": "online",
        },
        {
            "tag": "simhash_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 20,
            "label": "SimHash-CSD (r=64, 1-bit)", "category": "csd_new",
        },
    ]
    rows = run_multi_seed_stage(
        config, specs, student="resnet20", seeds=seeds5, epochs=200,
        title="STAGE 3: 5-SEED TABLE 1 HEADLINE EQUIVALENCE TEST (ResNet-56 -> ResNet-20)",
        teacher="resnet56", save_ckpt=False,
    )
    by_tag = {r["tag"]: r for r in rows}
    sim = by_tag["simhash_r64"]["per_seed_std"]
    sp = by_tag["sp_online"]["per_seed_std"]
    kd = by_tag["kd_online"]["per_seed_std"]
    base = by_tag["baseline"]["per_seed_std"]

    summary = {
        "seeds": seeds5,
        "rows": rows,
        "equivalence_vs_sp_05pp": tost_equivalence(sim, sp, delta=0.5),
        "equivalence_vs_kd_05pp": tost_equivalence(sim, kd, delta=0.5),
        "gain_vs_baseline": tost_equivalence(sim, base, delta=0.5),
    }
    with open(os.path.join(config.results_dir, "summary_table1_5seed_tost_e200.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k in ("equivalence_vs_sp_05pp", "equivalence_vs_kd_05pp", "gain_vs_baseline"):
        t = summary[k]
        print(f"  [5-Seed {k}] diff={t['diff']:+.2f}pp, 95% CI=[{t['ci95_lo']:+.2f}, {t['ci95_hi']:+.2f}], TOST p={t['tost_p']:.4f}, Welch p={t['welch_p']:.4f}", flush=True)
    return summary


def run_stage4_kd_fairness_audit(config: Config, seeds: list[int] = [42, 123, 456]) -> list[dict[str, Any]]:
    """Audit tuned Online KD (alpha=0.5, T=4 and T=8) on ResNet-32x4 -> ResNet-20 so KD is fairly tuned."""
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet32x4")
    # Screen alpha=0.5 T=4 vs T=8 on seed 42 first, then run 3 seeds on the stronger setting
    cand_a = {
        "tag": "lt_kd_a05_t4", "method": "kd_online",
        "kd_alpha": 0.5, "kd_temp": 4.0,
        "label": "Online KD (tuned alpha=0.5, T=4)", "category": "online",
    }
    cand_b = {
        "tag": "lt_kd_a05_t8", "method": "kd_online",
        "kd_alpha": 0.5, "kd_temp": 8.0,
        "label": "Online KD (tuned alpha=0.5, T=8)", "category": "online",
    }
    ha = _run_if_missing(config, teacher_data, cand_a, student="resnet20", seed=42, epochs=100, teacher="resnet32x4", save_ckpt=False)
    hb = _run_if_missing(config, teacher_data, cand_b, student="resnet20", seed=42, epochs=100, teacher="resnet32x4", save_ckpt=False)
    winner = cand_a if ha["best_test_acc"] >= hb["best_test_acc"] else cand_b
    print(f"[Stage 4 KD Audit] s42: alpha=0.5 T=4 -> {ha['best_test_acc']:.2f}%, T=8 -> {hb['best_test_acc']:.2f}%. Running 3 seeds on {winner['tag']}.", flush=True)
    rows = run_multi_seed_stage(
        config, [winner], student="resnet20", seeds=seeds, epochs=100,
        title="STAGE 4: FAIR TUNED ONLINE KD AUDIT (ResNet-32x4 -> ResNet-20)",
        teacher="resnet32x4", save_ckpt=False,
    )
    with open(os.path.join(config.results_dir, "summary_stage4_kd_audit_e100.json"), "w") as f:
        json.dump({"screen_a05_t4_s42": ha["best_test_acc"], "screen_a05_t8_s42": hb["best_test_acc"], "winner_3seed": rows}, f, indent=2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-C Local Vision Reviewer-Proofing Benchmarks")
    parser.add_argument(
        "--stage", type=str, default="all",
        choices=["all", "algo_screen", "table1_baselines", "table1_5seed", "kd_fairness"],
    )
    args = parser.parse_args()
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)

    if args.stage in ("all", "algo_screen"):
        run_stage1_algo_screen(cfg)
    if args.stage in ("all", "table1_baselines"):
        run_stage2_table1_baselines(cfg)
    if args.stage in ("all", "table1_5seed"):
        run_stage3_table1_5seed(cfg)
    if args.stage in ("all", "kd_fairness"):
        run_stage4_kd_fairness_audit(cfg)


if __name__ == "__main__":
    main()
