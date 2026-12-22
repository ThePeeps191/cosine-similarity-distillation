"""Full Multi-Seed Publication Validation of Bussgang-Procrustes SimHash-CSD (Apple M6 MPS).

Validates the exact same zero-extra-byte, label-free Bussgang-Procrustes SimHash-CSD
(r=64, 390.6 KB, lam_rel=5.0, lam_bussgang=5.0, bussgang_mode="orth_mse", orth_weight=1.0,
0 extra offline storage bytes, 0 teacher logits, 0 extra student inference parameters)
across all four vision benchmarks in the paper:

  1. table1    : ResNet-56 -> ResNet-20 (200 ep x 5 seeds: 42, 123, 456, 789, 1024)
                 + Pure Bussgang-only ablation (200 ep x 3 seeds: 42, 123, 456)
  2. capgap    : ResNet-32x4 -> ResNet-20 (100 ep x 3 seeds, 74x compression)
  3. vgg8      : ResNet-56 (C=64) -> VGG-8-BN (C=512) (100 ep x 3 seeds, cross-arch)
  4. mobilenet : ResNet-32x4 (C=256) -> MobileNetV2-CIFAR (C=160) (100 ep x 3 seeds, cross-arch)

Usage:
    python scripts/run_bussgang_multiseed.py --stage all
    python scripts/run_bussgang_multiseed.py --stage table1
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

from scripts.run_cifar_benchmarks import _run_if_missing
from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache


def _agg_runs(tag: str, label: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    std = [r["best_test_acc"] for r in runs]
    last = [r["last_test_acc"] for r in runs]
    tta = [r["tta_test_acc"] for r in runs]
    sec = [r.get("sec_per_epoch", 0.0) for r in runs]
    return {
        "tag": tag,
        "label": label,
        "n_seeds": len(runs),
        "std_mean": float(np.mean(std)),
        "std_std": float(np.std(std, ddof=1)) if len(std) > 1 else 0.0,
        "last_mean": float(np.mean(last)),
        "tta_mean": float(np.mean(tta)),
        "tta_std": float(np.std(tta, ddof=1)) if len(tta) > 1 else 0.0,
        "sec_per_epoch": float(np.mean(sec)),
        "storage_bytes": runs[0]["storage_bytes"],
        "storage_str": runs[0]["storage_str"],
        "per_seed_std": std,
        "per_seed_tta": tta,
    }


def _welch_p(a: list[float], b: list[float]) -> float:
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def run_stage_table1(cfg: Config) -> dict[str, Any]:
    """Table 1: ResNet-56 -> ResNet-20 (200 ep x 5 seeds)."""
    td = prepare_teacher_cache(cfg, teacher_arch="resnet56")
    seeds5 = [42, 123, 456, 789, 1024]
    seeds3 = [42, 123, 456]

    spec_dual = {
        "tag": "simhash_bg_r64", "method": "csd_rel",
        "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
        "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
        "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        "label": "SimHash-CSD + Bussgang-Procrustes (r=64, 390.6 KB)",
    }
    spec_only = {
        "tag": "simhash_bg_only_r64", "method": "csd_rel",
        "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
        "use_multi_layer": False, "lam_rel": 0.0, "tau_rel": 0.15, "warmup_epochs": 10,
        "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        "label": "Bussgang-Procrustes Only (r=64, no rel, 390.6 KB)",
    }

    runs_dual = [_run_if_missing(cfg, td, spec_dual, student="resnet20", seed=s, epochs=200, teacher="resnet56", save_ckpt=False) for s in seeds5]
    runs_only = [_run_if_missing(cfg, td, spec_only, student="resnet20", seed=s, epochs=200, teacher="resnet56", save_ckpt=False) for s in seeds3]

    agg_dual = _agg_runs(spec_dual["tag"], spec_dual["label"], runs_dual)
    agg_only = _agg_runs(spec_only["tag"], spec_only["label"], runs_only)

    # Compare against existing 200-ep references
    refs: dict[str, list[float]] = {}
    for ref_tag, s_list in [
        ("simhash_r64", seeds5),
        ("sp_online", seeds5),
        ("kd_online", seeds5),
        ("fitnet_online", seeds3),
        ("dkd_online_b2", seeds3),
        ("dist_online_t2", seeds3),
        ("crd_online", seeds3),
    ]:
        vals = []
        for s in s_list:
            p = os.path.join(cfg.results_dir, f"{ref_tag}_resnet20_s{s}_e200_history.json")
            if os.path.exists(p):
                vals.append(json.load(open(p))["best_test_acc"])
        if len(vals) >= 2:
            refs[ref_tag] = vals

    comparisons = {}
    for ref_tag, rvals in refs.items():
        comparisons[ref_tag] = {
            "ref_mean": float(np.mean(rvals)),
            "ref_std": float(np.std(rvals, ddof=1)),
            "delta_pp": float(agg_dual["std_mean"] - np.mean(rvals)),
            "welch_p": _welch_p(agg_dual["per_seed_std"], rvals),
        }

    out = {"dual_r64_5seed": agg_dual, "bussgang_only_3seed": agg_only, "comparisons_vs_refs": comparisons}
    with open(os.path.join(cfg.results_dir, "summary_bussgang_table1_e200.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 96)
    print("TABLE 1 VALIDATION: ResNet-56 -> ResNet-20 (200 ep, 390.6 KB)")
    print("=" * 96)
    print(f"  Dual SimHash+Bussgang (5 seeds): {agg_dual['std_mean']:.2f} +- {agg_dual['std_std']:.2f}% (TTA {agg_dual['tta_mean']:.2f}%) | {agg_dual['sec_per_epoch']:.2f}s/ep")
    print(f"  Bussgang-Only (3 seeds):         {agg_only['std_mean']:.2f} +- {agg_only['std_std']:.2f}% (TTA {agg_only['tta_mean']:.2f}%) | {agg_only['sec_per_epoch']:.2f}s/ep")
    for k, c in comparisons.items():
        print(f"    vs {k:<16s} ({c['ref_mean']:.2f} +- {c['ref_std']:.2f}%): delta = {c['delta_pp']:+.2f} pp (Welch p = {c['welch_p']:.4f})")
    return out


def run_stage_capgap(cfg: Config) -> dict[str, Any]:
    """Capacity Gap: ResNet-32x4 (28.4 MB, C=256) -> ResNet-20 (1.06 MB, C=64), 100 ep x 3 seeds."""
    td = prepare_teacher_cache(cfg, teacher_arch="resnet32x4")
    seeds = [42, 123, 456]
    spec_r64 = {
        "tag": "lt_simhash_bg_r64", "method": "csd_rel",
        "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
        "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 15,
        "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        "label": "SimHash-CSD + Bussgang (r=64, 390.6 KB, 74x)",
    }
    spec_r128 = {
        "tag": "lt_simhash_bg_r128", "method": "csd_rel",
        "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
        "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 15,
        "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        "label": "SimHash-CSD + Bussgang (r=128, 781.3 KB, 37x)",
    }
    runs64 = [_run_if_missing(cfg, td, spec_r64, student="resnet20", seed=s, epochs=100, teacher="resnet32x4", save_ckpt=False) for s in seeds]
    runs128 = [_run_if_missing(cfg, td, spec_r128, student="resnet20", seed=s, epochs=100, teacher="resnet32x4", save_ckpt=False) for s in seeds]
    out = {
        "lt_simhash_bg_r64": _agg_runs(spec_r64["tag"], spec_r64["label"], runs64),
        "lt_simhash_bg_r128": _agg_runs(spec_r128["tag"], spec_r128["label"], runs128),
    }
    with open(os.path.join(cfg.results_dir, "summary_bussgang_capgap_e100.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== CAPACITY GAP: ResNet-32x4 -> ResNet-20 (100 ep, 3 seeds | Online DIST=69.34%, Old SimHash=69.05%) ===")
    for v in out.values():
        print(f"  {v['label']:<48s} | Std {v['std_mean']:.2f} +- {v['std_std']:.2f}% | TTA {v['tta_mean']:.2f}% | {v['sec_per_epoch']:.2f}s/ep")
    return out


def run_stage_vgg8(cfg: Config) -> dict[str, Any]:
    """Cross-Architecture 1: ResNet-56 (C=64) -> VGG-8-BN (C=512), 100 ep x 3 seeds."""
    td = prepare_teacher_cache(cfg, teacher_arch="resnet56")
    seeds = [42, 123, 456]
    spec = {
        "tag": "simhash_bg_r64", "method": "csd_rel",
        "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
        "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
        "lr_override": 0.05,
        "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        "label": "SimHash-CSD + Bussgang (r=64, 390.6 KB)",
    }
    runs = [_run_if_missing(cfg, td, spec, student="vgg8", seed=s, epochs=100, teacher="resnet56", save_ckpt=False) for s in seeds]
    out = {"vgg8_simhash_bg_r64": _agg_runs(spec["tag"], spec["label"], runs)}
    with open(os.path.join(cfg.results_dir, "summary_bussgang_vgg8_e100.json"), "w") as f:
        json.dump(out, f, indent=2)
    v = out["vgg8_simhash_bg_r64"]
    print(f"\n=== CROSS-ARCH VGG-8-BN (100 ep, 3 seeds): Std {v['std_mean']:.2f} +- {v['std_std']:.2f}% | TTA {v['tta_mean']:.2f}% ===")
    return out


def run_stage_mobilenet(cfg: Config) -> dict[str, Any]:
    """Cross-Architecture 2: ResNet-32x4 (C=256) -> MobileNetV2-CIFAR (C=160), 100 ep x 3 seeds."""
    td = prepare_teacher_cache(cfg, teacher_arch="resnet32x4")
    seeds = [42, 123, 456]
    spec = {
        "tag": "mob_simhash_bg_r64", "method": "csd_rel",
        "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
        "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
        "lr_override": 0.05,
        "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        "label": "SimHash-CSD + Bussgang (r=64, 390.6 KB)",
    }
    runs = [_run_if_missing(cfg, td, spec, student="mobilenetv2", seed=s, epochs=100, teacher="resnet32x4", save_ckpt=False) for s in seeds]
    out = {"mob_simhash_bg_r64": _agg_runs(spec["tag"], spec["label"], runs)}
    with open(os.path.join(cfg.results_dir, "summary_bussgang_mobilenet_e100.json"), "w") as f:
        json.dump(out, f, indent=2)
    v = out["mob_simhash_bg_r64"]
    print(f"\n=== CROSS-ARCH MobileNetV2 (100 ep, 3 seeds): Std {v['std_mean']:.2f} +- {v['std_std']:.2f}% | TTA {v['tta_mean']:.2f}% ===")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["table1", "capgap", "vgg8", "mobilenet", "all"])
    args = parser.parse_args()
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)
    if args.stage in ("table1", "all"):
        run_stage_table1(cfg)
    if args.stage in ("capgap", "all"):
        run_stage_capgap(cfg)
    if args.stage in ("vgg8", "all"):
        run_stage_vgg8(cfg)
    if args.stage in ("mobilenet", "all"):
        run_stage_mobilenet(cfg)


if __name__ == "__main__":
    main()
