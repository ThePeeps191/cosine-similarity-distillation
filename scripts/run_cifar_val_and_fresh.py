"""Leak-Free CIFAR-100 Validation Selection, Fresh 5-Seed Test Confirmation, FP32-Dual Oracles, & CRD-240 Protocol.

Stages:
  1. ``val_select``   : Strict 45k/5k stratified validation sweep (2 seeds [42, 123], 100 ep,
                        val_split_seed=0, ZERO test-set peeking!). Selects Dual hyperparameters
                        strictly on 5k val accuracy and tests Stiefel equilibrium (alpha=1 vs sqrt(2/pi)).
  2. ``fresh_5seed``  : Evaluates the val-selected Dual config on 5 completely fresh unseen seeds
                        [2025, 2026, 2027, 2028, 2029] (200 ep, full 50k train -> 10k test),
                        alongside Offline & Live Online FP32-Dual Oracles (3 seeds) and fresh-seed
                        Rel-Only SimHash-CSD for a clean zero-leakage comparison.
  3. ``crd_dual``     : Standard 240-epoch CRD protocol (BS=64, lr=0.05, MultiStep [150,180,210])
                        comparing Dual SimHash-CSD + Bussgang, Rel-Only SimHash-CSD, Online SP,
                        Online KD, Online DKD, and Online DIST across 3 seeds [42, 123, 456].
  4. ``capgap_unified``: Evaluates the val-selected Dual config on ResNet-32x4 -> ResNet-20 (3 seeds)
                        so every benchmark reports both Rel-Only and Dual with a single unified recipe.

Usage:
    python scripts/run_cifar_val_and_fresh.py --stage val_select
    python scripts/run_cifar_val_and_fresh.py --stage fresh_5seed
    python scripts/run_cifar_val_and_fresh.py --stage crd_dual
    python scripts/run_cifar_val_and_fresh.py --stage capgap_unified
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import math
import os
from typing import Any

import numpy as np
from scipy import stats

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache, train_student


def _run_if_missing(
    config: Config,
    teacher_data: dict[str, Any],
    tag: str,
    seed: int,
    epochs: int,
    student_arch: str = "resnet20",
    teacher_arch: str = "resnet56",
    **kwargs: Any,
) -> dict[str, Any]:
    hist_path = os.path.join(config.results_dir, f"{tag}_{student_arch}_s{seed}_e{epochs}_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            h = json.load(f)
        if h.get("val_only") or h.get("best_test_acc") is None:
            print(
                f"[SKIP] {tag} s{seed} e{epochs} (VAL-ONLY) -> Val Best {h.get('best_val_acc', 0.0):.2f}% | "
                f"Val Last {h.get('last_val_acc', h['val_acc'][-1]):.2f}%",
                flush=True,
            )
        else:
            print(
                f"[SKIP] {tag} s{seed} e{epochs} -> Val {h.get('best_val_acc', 0.0):.2f}% | "
                f"Std {h['best_test_acc']:.2f}% | Last {h['last_test_acc']:.2f}% | TTA {h['tta_test_acc']:.2f}%",
                flush=True,
            )
        return h
    return train_student(
        config=config,
        student_arch=student_arch,
        teacher_arch=teacher_arch,
        teacher_data=teacher_data,
        epochs=epochs,
        seed=seed,
        tag=tag,
        save_ckpt=False,
        **kwargs,
    )


def _stats_list(vals: list[float]) -> tuple[float, float]:
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


def stage_val_select(config: Config) -> dict[str, Any]:
    """Strict 45k/5k validation selection (2 seeds [42, 123], 100 ep, val_split_seed=0)."""
    print("\n" + "=" * 96)
    print("STAGE 1: STRICT 45K/5K STRATIFIED VALIDATION SELECTION (2 seeds [42, 123], 100 ep)")
    print("=" * 96, flush=True)
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet56")
    val_seeds = [42, 123]

    base_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, tau_rel=0.15, warmup_epochs=10,
        val_fraction=0.1, val_split_seed=0,
    )
    candidates = [
        ("val_rel_only", dict(lam_rel=5.0, bussgang_mode="none", lam_bussgang=0.0)),
        ("val_bg_only", dict(lam_rel=0.0, bussgang_mode="orth_mse", lam_bussgang=5.0, bussgang_orth_weight=1.0)),
        ("val_dual_l2", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=2.0, bussgang_orth_weight=1.0)),
        ("val_dual_l3", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=3.0, bussgang_orth_weight=1.0)),
        ("val_dual_l5", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=5.0, bussgang_orth_weight=1.0)),
        ("val_dual_l8", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=8.0, bussgang_orth_weight=1.0)),
        ("val_dual_l5_ow0", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=5.0, bussgang_orth_weight=0.0)),
        ("val_dual_l5_a1", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=5.0, bussgang_orth_weight=1.0, bussgang_alpha_override=1.0)),
        ("val_dual_l5_cos", dict(lam_rel=5.0, bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0)),
        ("val_dual_l5_exact", dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=5.0, bussgang_orth_weight=0.0, bussgang_exact_orth=True)),
    ]

    summary_rows = {}
    for tag, spec_kw in candidates:
        kw = {**base_kw, **spec_kw}
        runs = [_run_if_missing(config, teacher_data, tag=tag, seed=s, epochs=100, **kw) for s in val_seeds]
        val_accs = [r["best_val_acc"] for r in runs]
        vm, vs = _stats_list(val_accs)
        summary_rows[tag] = {
            "val_mean": vm,
            "val_std": vs,
            "per_seed_val": val_accs,
            "spec": spec_kw,
            "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
        }

    # Select winner strictly on 2-seed 5k validation accuracy!
    dual_keys = [k for k in summary_rows if k.startswith("val_dual_")]
    winner_tag = max(dual_keys, key=lambda k: summary_rows[k]["val_mean"])
    out = {
        "protocol": "45k train / 5k stratified val (split_seed=0), 2 seeds [42, 123], 100 ep, zero test peeking",
        "winner_tag": winner_tag,
        "winner_spec": summary_rows[winner_tag]["spec"],
        "candidates": summary_rows,
    }
    out_path = os.path.join(config.results_dir, "summary_cifar_val_selection.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== STRICT 5K VALIDATION SELECTION TABLE (NEVER TOUCHED TEST SET) ===")
    for tag, st in summary_rows.items():
        mark = " <-- VAL WINNER" if tag == winner_tag else ""
        print(f"  {tag:<20s} | Val {st['val_mean']:5.2f} ± {st['val_std']:.2f}% ({st['per_seed_val']}){mark}")
    return out


def _load_val_winner_spec(config: Config) -> dict[str, Any]:
    val_path = os.path.join(config.results_dir, "summary_cifar_val_selection.json")
    if os.path.exists(val_path):
        with open(val_path) as f:
            d = json.load(f)
        return d["winner_spec"]
    return dict(lam_rel=5.0, bussgang_mode="orth_mse", lam_bussgang=5.0, bussgang_orth_weight=1.0)


def stage_fresh_5seed(config: Config) -> dict[str, Any]:
    """Fresh 5-seed held-out test confirmation [2025..2029] + Offline & Live Online FP32-Dual Oracles."""
    print("\n" + "=" * 96)
    print("STAGE 2: FRESH 5-SEED TEST CONFIRMATION [2025..2029] + FAIR FP32-DUAL ORACLES (200 ep)")
    print("=" * 96, flush=True)
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet56")
    winner_spec = _load_val_winner_spec(config)
    print(f"Using val-selected Dual spec: {winner_spec}", flush=True)

    fresh_seeds = [2025, 2026, 2027, 2028, 2029]
    oracle_seeds = [42, 123, 456]

    # 1. Fresh 5 seeds of val-selected Dual SimHash-CSD (r=64, 390.6 KB)
    dual_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, tau_rel=0.15, warmup_epochs=20, **winner_spec,
    )
    dual_fresh_runs = [
        _run_if_missing(config, teacher_data, tag="valsel_dual_r64", seed=s, epochs=200, **dual_kw)
        for s in fresh_seeds
    ]

    # 2. Fresh 5 seeds of Rel-Only SimHash-CSD (r=64, 390.6 KB) for exact paired fresh comparison
    rel_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
    )
    rel_fresh_runs = [
        _run_if_missing(config, teacher_data, tag="simhash_r64", seed=s, epochs=200, **rel_kw)
        for s in fresh_seeds
    ]

    # 3. Fair Offline FP32-Dual Oracle (quant="fp32", r=64, identical loss/mode/weight, 12.2 MB)
    lam_bg_use = float(winner_spec.get("lam_bussgang", 5.0))
    ow_use = float(winner_spec.get("bussgang_orth_weight", 1.0))
    mode_use = str(winner_spec.get("bussgang_mode", "orth_mse"))
    fp32_off_kw = dict(
        method="csd_rel", r=64, quant="fp32", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        bussgang_mode=mode_use, lam_bussgang=lam_bg_use, bussgang_orth_weight=ow_use,
        bussgang_alpha_override=1.0,
    )
    fp32_off_runs = [
        _run_if_missing(config, teacher_data, tag="fp32_dual_offline_r64", seed=s, epochs=200, **fp32_off_kw)
        for s in oracle_seeds
    ]

    # 4. Fair Live Online FP32-Dual Oracle (sp_dual_online, live ResNet-56, 3.29 MB)
    fp32_on_kw = dict(
        method="sp_dual_online", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        bussgang_mode=mode_use, lam_bussgang=lam_bg_use, bussgang_orth_weight=ow_use,
    )
    fp32_on_runs = [
        _run_if_missing(config, teacher_data, tag="sp_dual_online", seed=s, epochs=200, **fp32_on_kw)
        for s in oracle_seeds
    ]

    def _pack(runs: list[dict[str, Any]]) -> dict[str, Any]:
        std_v = [r["best_test_acc"] for r in runs]
        last_v = [r["last_test_acc"] for r in runs]
        tta_v = [r["tta_test_acc"] for r in runs]
        sm, ss = _stats_list(std_v)
        lm, ls = _stats_list(last_v)
        tm, ts = _stats_list(tta_v)
        return {
            "n_seeds": len(runs),
            "std_mean": sm, "std_std": ss, "per_seed_std": std_v,
            "last_mean": lm, "last_std": ls,
            "tta_mean": tm, "tta_std": ts,
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
        }

    dual_st = _pack(dual_fresh_runs)
    rel_st = _pack(rel_fresh_runs)
    t_rel, p_rel_welch = stats.ttest_ind(dual_st["per_seed_std"], rel_st["per_seed_std"], equal_var=False)
    t_pair, p_rel_paired = stats.ttest_rel(dual_st["per_seed_std"], rel_st["per_seed_std"])

    out = {
        "winner_spec": winner_spec,
        "fresh_seeds": fresh_seeds,
        "valsel_dual_fresh5": dual_st,
        "rel_only_fresh5": rel_st,
        "fresh5_dual_vs_rel": {
            "delta_pp": dual_st["std_mean"] - rel_st["std_mean"],
            "welch_p": float(p_rel_welch),
            "paired_p": float(p_rel_paired),
        },
        "fp32_dual_offline_3seed": _pack(fp32_off_runs),
        "fp32_dual_online_3seed": _pack(fp32_on_runs),
    }
    out_path = os.path.join(config.results_dir, "summary_cifar_fresh5_and_oracles.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== FRESH 5-SEED HELD-OUT CONFIRMATION & FP32-DUAL ORACLES (200 ep) ===")
    for name, st in [
        ("Val-Selected Dual (fresh 5 seeds)", out["valsel_dual_fresh5"]),
        ("Rel-Only SimHash (fresh 5 seeds)", out["rel_only_fresh5"]),
        ("Offline FP32-Dual Oracle (3 seeds)", out["fp32_dual_offline_3seed"]),
        ("Live Online FP32-Dual Oracle (3 seeds)", out["fp32_dual_online_3seed"]),
    ]:
        print(
            f"  {name:<40s} | Std {st['std_mean']:5.2f}±{st['std_std']:.2f}% | "
            f"Last {st['last_mean']:5.2f}% | TTA {st['tta_mean']:5.2f}% | "
            f"{st['storage_str']:>9s} | {st['sec_per_epoch']:.2f}s/ep"
        )
    print(
        f"  Fresh-5 Dual vs Rel-Only: {out['fresh5_dual_vs_rel']['delta_pp']:+.2f} pp "
        f"(Welch p={out['fresh5_dual_vs_rel']['welch_p']:.4f}, Paired p={out['fresh5_dual_vs_rel']['paired_p']:.4f})"
    )
    return out


def stage_crd_dual(config: Config) -> dict[str, Any]:
    """Standard 240-epoch CRD protocol (BS=64, lr=0.05, MultiStep [150, 180, 210]).

    Runs 3 seeds [42, 123, 456] on our val-selected Dual SimHash-CSD (r=64) and
    Rel-Only SimHash-CSD (r=64), plus seed 42 on Baseline, Online KD, and Online SP
    (combining with existing seed-42 Online CRD, DKD, and DIST runs for a complete
    CRD-protocol comparison table).
    """
    print("\n" + "=" * 96)
    print("STAGE 3: STANDARD 240-EPOCH CRD PROTOCOL (BS=64, lr=0.05, MultiStep [150,180,210])")
    print("=" * 96, flush=True)
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet56")
    winner_spec = _load_val_winner_spec(config)
    seeds3 = [42, 123, 456]

    crd_common = dict(
        epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep",
    )
    specs = [
        ("crd_simhash_dual_r64", seeds3, dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, tau_rel=0.15, warmup_epochs=20, **winner_spec,
        )),
        ("crd_simhash_r64", seeds3, dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        )),
        ("crd_baseline", [42], dict(method="baseline")),
        ("crd_kd_online", [42], dict(method="kd_online", kd_alpha=0.9, kd_temp=4.0)),
        ("crd_sp_online", [42], dict(method="sp_online", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20)),
        ("crd_crd_online", [42], dict(method="crd_online", crd_beta=0.8)),
        ("crd_dkd_online", [42], dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0, warmup_epochs=20)),
        ("crd_dist_online", [42], dict(method="dist_online", kd_temp=4.0, dist_scale_t2=True)),
    ]

    out = {"protocol": "240 ep, BS=64, lr=0.05, MultiStep [150,180,210]", "winner_spec": winner_spec, "methods": {}}
    for tag, run_seeds, kw in specs:
        runs = [_run_if_missing(config, teacher_data, tag=tag, seed=s, **{**crd_common, **kw}) for s in run_seeds]
        std_v = [r["best_test_acc"] for r in runs]
        last_v = [r["last_test_acc"] for r in runs]
        tta_v = [r["tta_test_acc"] for r in runs]
        sm, ss = _stats_list(std_v)
        lm, ls = _stats_list(last_v)
        tm, ts = _stats_list(tta_v)
        out["methods"][tag] = {
            "n_seeds": len(runs),
            "std_mean": sm, "std_std": ss, "per_seed_std": std_v,
            "last_mean": lm, "last_std": ls,
            "tta_mean": tm, "tta_std": ts,
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
        }

    out_path = os.path.join(config.results_dir, "summary_crd_240_3seed.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== STANDARD 240-EPOCH CRD PROTOCOL SUMMARY ===")
    for tag, st in out["methods"].items():
        print(
            f"  {tag:<24s} (n={st['n_seeds']}) | Std {st['std_mean']:5.2f}±{st['std_std']:.2f}% | "
            f"Last {st['last_mean']:5.2f}% | TTA {st['tta_mean']:5.2f}% | "
            f"{st['storage_str']:>9s} | {st['sec_per_epoch']:.2f}s/ep"
        )
    return out


def stage_capgap_unified(config: Config) -> dict[str, Any]:
    """Evaluate the val-selected Dual config on ResNet-32x4 -> ResNet-20 (PCA+RandOrth r=64, 3 seeds)."""
    print("\n" + "=" * 96)
    print("STAGE 4: UNIFIED VAL-SELECTED DUAL ON CAPACITY GAP (ResNet-32x4 -> ResNet-20, 3 seeds)")
    print("=" * 96, flush=True)
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet32x4")
    winner_spec = _load_val_winner_spec(config)
    seeds3 = [42, 123, 456]

    kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_pca_rand_orth=True, use_multi_layer=False, tau_rel=0.15, warmup_epochs=10,
        **winner_spec,
    )
    runs = [
        _run_if_missing(
            config, teacher_data, tag="lt_valsel_pca_dual_r64", seed=s, epochs=100,
            student_arch="resnet20", teacher_arch="resnet32x4", **kw,
        )
        for s in seeds3
    ]
    std_v = [r["best_test_acc"] for r in runs]
    tta_v = [r["tta_test_acc"] for r in runs]
    sm, ss = _stats_list(std_v)
    tm, ts = _stats_list(tta_v)
    out = {
        "winner_spec": winner_spec,
        "std_mean": sm, "std_std": ss, "per_seed_std": std_v,
        "tta_mean": tm, "tta_std": ts,
        "storage_str": runs[0]["storage_str"],
        "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
    }
    out_path = os.path.join(config.results_dir, "summary_capgap_valsel_dual.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  CapGap Val-Selected PCA+RandOrth Dual r=64: Std {sm:.2f}±{ss:.2f}% | TTA {tm:.2f}±{ts:.2f}%")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", default="val_select",
        choices=["val_select", "fresh_5seed", "crd_dual", "capgap_unified", "all"],
    )
    args = parser.parse_args()
    config = Config()

    if args.stage in ("val_select", "all"):
        stage_val_select(config)
    if args.stage in ("fresh_5seed", "all"):
        stage_fresh_5seed(config)
    if args.stage in ("crd_dual", "all"):
        stage_crd_dual(config)
    if args.stage in ("capgap_unified", "all"):
        stage_capgap_unified(config)


if __name__ == "__main__":
    main()
