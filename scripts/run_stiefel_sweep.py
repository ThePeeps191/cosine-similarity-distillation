"""Final Stiefel Orthogonality & Weight Sensitivity Sweep (ResNet-56 -> ResNet-20, 100 ep, s=42).

References (100 ep, s=42, 390.6 KB):
- Dual Bussgang w/o Stiefel penalty (orth_w=0.0): 70.26% (TTA 69.59%)
- Dual Bussgang (lam=5.0, orth_w=1.0):            71.07% (TTA 70.12%)
- Dual Bussgang (lam=10.0, orth_w=1.0):           70.56% (TTA 70.32%)

Tests:
1. bg_orth_w5       : Stronger soft Stiefel penalty (orth_weight=5.0, lam_bg=5.0)
2. bg_exact_ns      : Exact differentiable Newton-Schulz Stiefel projection (lam_bg=5.0)
3. bg_orth_mse_lam3 : Moderate Bussgang weight (lam_bg=3.0, orth_weight=1.0)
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
    td = prepare_teacher_cache(cfg, teacher_arch="resnet56")

    specs = [
        {
            "tag": "bg_orth_w5", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 5.0,
            "label": "Dual Bussgang (lam=5, strong Stiefel orth_w=5.0)",
        },
        {
            "tag": "bg_exact_ns", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_exact_orth": True,
            "label": "Dual Bussgang (lam=5, Exact Newton-Schulz Stiefel)",
        },
        {
            "tag": "bg_orth_mse_lam3", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 3.0, "bussgang_orth_weight": 1.0,
            "label": "Dual Bussgang (lam=3.0, orth_w=1.0)",
        },
    ]

    summary = []
    for sp in specs:
        h = _run_if_missing(cfg, td, sp, student="resnet20", seed=42, epochs=100, teacher="resnet56", save_ckpt=False)
        summary.append({
            "tag": sp["tag"], "label": sp["label"],
            "best_test_acc": h["best_test_acc"], "last_test_acc": h["last_test_acc"],
            "tta_test_acc": h["tta_test_acc"], "storage_str": h["storage_str"],
            "sec_per_epoch": h.get("sec_per_epoch", 0.0),
        })
    out_path = os.path.join(cfg.results_dir, "summary_stiefel_sweep_e100.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 98)
    print("STIEFEL & WEIGHT SWEEP (ResNet-56 -> ResNet-20, 100 ep, s=42 | Ref lam=5, orth_w=1: 71.07%)")
    print("=" * 98)
    for r in summary:
        print(f"  {r['label']:<52s} | Std {r['best_test_acc']:.2f}% ({r['best_test_acc']-71.07:+.2f}pp) | TTA {r['tta_test_acc']:.2f}% | {r['sec_per_epoch']:.2f}s/ep")


if __name__ == "__main__":
    main()
