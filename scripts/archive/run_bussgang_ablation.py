"""Precision ablation of Bussgang-Procrustes SimHash-CSD (ResNet-56 -> ResNet-20, 100 ep, s=42).

Round 3 Breakthrough Reference (100 ep, s=42):
- Standard SimHash-CSD r=64 (390.6 KB):              69.62% (TTA 69.90%)
- Online DIST T^2 (3.29 MB, live teacher):           69.73% (TTA 69.54%)
- SimHash r=64 + Bussgang Orth-MSE lam=5 (390.6 KB): 71.07% (TTA 70.12%)

Tests:
1. bg_orth_mse_only  : Pure Bussgang Orth-MSE (lam_rel=0, lam_bg=5, r=64, 390.6 KB)
2. bg_orth_mse_lam10 : Stronger Bussgang weight (lam_rel=5, lam_bg=10, r=64, 390.6 KB)
3. bg_orth_mse_r128  : Higher bit budget (lam_rel=5, lam_bg=5, r=128, 781.3 KB)

Usage:
    python scripts/run_bussgang_ablation.py
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os

from scripts.run_cifar_benchmarks import _run_if_missing
from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache


def main() -> None:
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)
    teacher_data = prepare_teacher_cache(cfg, teacher_arch="resnet56")

    specs = [
        {
            "tag": "bg_orth_mse_only", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 0.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "label": "Pure Bussgang Orth-MSE ONLY (r=64, no rel, lam=5)",
        },
        {
            "tag": "bg_orth_mse_lam10", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 10.0, "bussgang_orth_weight": 1.0,
            "label": "Dual SimHash r=64 + Bussgang Orth-MSE (lam=10)",
        },
        {
            "tag": "bg_orth_mse_r128", "method": "csd_rel",
            "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "label": "Dual SimHash r=128 + Bussgang Orth-MSE (lam=5, 781KB)",
        },
    ]

    out_path = os.path.join(cfg.results_dir, "summary_bussgang_ablation_e100.json")
    summary = []
    for s in specs:
        h = _run_if_missing(
            cfg, teacher_data, s, student="resnet20", seed=42, epochs=100, save_ckpt=False,
        )
        summary.append({
            "tag": s["tag"],
            "label": s["label"],
            "best_test_acc": h["best_test_acc"],
            "last_test_acc": h["last_test_acc"],
            "tta_test_acc": h["tta_test_acc"],
            "storage_str": h["storage_str"],
            "sec_per_epoch": h.get("sec_per_epoch", 0.0),
        })
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "=" * 106)
    print("BUSSGANG-PROCRUSTES ABLATION (ResNet-56 -> ResNet-20, 100 ep, s=42 | Dual lam=5 Ref: 71.07%)")
    print("=" * 106)
    for r in summary:
        delta = r["best_test_acc"] - 69.62
        print(
            f"  {r['label']:<56s} | Std {r['best_test_acc']:5.2f}% ({delta:+.2f}pp vs base) | "
            f"TTA {r['tta_test_acc']:5.2f}% | {r['storage_str']} | {r['sec_per_epoch']:.2f}s/ep"
        )


if __name__ == "__main__":
    main()
