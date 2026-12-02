"""Round 3 Breakthrough Screen: Zero-Byte Bussgang-Procrustes 1-Bit Hyperplane Recovery
+ Triple Synergy with Zero-Byte Proto-DIST (ResNet-56 -> ResNet-20, 100 ep, s=42).

Round 2 Reference Benchmarks (100 ep, s=42):
- Student-only (CE):                          68.69%
- Standard SimHash-CSD r=64 (390.6 KB):       69.62%
- Online DIST T^2 (3.29 MB, live teacher):    69.73% (14.98 s/ep)
- Standard SimHash-CSD r=128 (781.3 KB):      69.99%
- Clean SimHash r=128 + Proto-DIST (781 KB):  70.40% (+0.67pp over Online DIST, 1.80x faster!)

Usage:
    python scripts/run_bussgang_screen.py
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
        # 1. Pure Label-Free: SimHash r=64 + Bussgang-Procrustes Orth-Cos (390.6 KB, 0 extra test params)
        {
            "tag": "bg_orth_cos_dual", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "label": "Label-Free: SimHash r=64 + Bussgang Orth-Cos (391KB)",
        },
        # 2. Pure Label-Free: SimHash r=64 + Bussgang-Procrustes Orth-MSE (390.6 KB)
        {
            "tag": "bg_orth_mse_dual", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "label": "Label-Free: SimHash r=64 + Bussgang Orth-MSE (391KB)",
        },
        # 3. Pure Label-Free: SimHash r=64 + Unnorm FitNet-Style 1-Bit MSE (390.6 KB)
        {
            "tag": "bg_unnorm_fitnet", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "linear_mse", "lam_bussgang": 10.0, "bussgang_unnorm": True,
            "label": "Label-Free: SimHash r=64 + Unnorm FitNet MSE (391KB)",
        },
        # 4. Triple Zero-Byte Synergy at r=64 (390.6 KB): Rel + Bussgang Orth-Cos + Proto-DIST
        {
            "tag": "bg_r64_proto_dist", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 32.0, "proto_gram_weight": 0.0,
            "label": "Triple: SimHash r=64 + Bussgang + Proto-DIST (391KB)",
        },
        # 5. Triple Zero-Byte Synergy at r=128 (781.3 KB): Pushing past 70.40%!
        {
            "tag": "bg_r128_proto_dist", "method": "csd_rel",
            "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 32.0, "proto_gram_weight": 0.0,
            "label": "Triple: SimHash r=128 + Bussgang + Proto-DIST (781KB)",
        },
        # 6. Exact Offline Static-Cache FP32 Logits DIST Oracle (19.07 MB)
        {
            "tag": "offline_dist_oracle", "method": "offline_dist_oracle",
            "kd_temp": 4.0, "dist_scale_t2": True,
            "label": "Offline FP32 Logits DIST Oracle (19.1 MB, static)",
        },
    ]

    out_path = os.path.join(cfg.results_dir, "summary_simhash_bussgang_e100.json")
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

    print("\n" + "=" * 108)
    print("ROUND 3: BUSSGANG-PROCRUSTES + TRIPLE SYNERGY SCREEN (ResNet-56 -> ResNet-20, 100 ep, s=42 | Ref: 69.62%)")
    print("=" * 108)
    for r in summary:
        delta = r["best_test_acc"] - 69.62
        print(
            f"  {r['label']:<56s} | Std {r['best_test_acc']:5.2f}% ({delta:+.2f}pp) | "
            f"TTA {r['tta_test_acc']:5.2f}% | {r['storage_str']} | {r['sec_per_epoch']:.2f}s/ep"
        )


if __name__ == "__main__":
    main()
