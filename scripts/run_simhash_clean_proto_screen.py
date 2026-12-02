"""Clean Unbiased Rand-Orth Zero-Byte Proto-DIST Screen (ResNet-56 -> ResNet-20, 100 ep, s=42).

Following the forensic diagnosis that ITQ+kNN64 inflated same-class cosine from 0.660 to
0.833 (-0.84pp drag) while zero-byte Proto-DIST still added +0.70pp on top of it, this
screen tests calibrated Zero-Byte Proto-DIST directly on UNBIASED Rand-Orth SimHash
(same_mean=0.664 vs true FP32 0.660, Inter-r=0.955, Intra-r=0.931 at r=64 / 390.6 KB;
Inter-r=0.972, Intra-r=0.947 at r=128 / 781.3 KB) alongside an exact 100-ep Online DIST
reference on the same seed.

Usage:
    python scripts/run_simhash_clean_proto_screen.py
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
        # 1. Clean Unbiased Rand-Orth r=64 (390.6 KB) + Dual (Batch-Rel + Calibrated Proto-DIST w=32)
        {
            "tag": "clean_proto_dist_w32", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": False, "denoise_knn": 0,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 32.0, "proto_gram_weight": 0.0,
            "label": "Clean SimHash r=64 + Proto-DIST (w=32, tau=0.17)",
        },
        # 2. Clean Unbiased Rand-Orth r=64 (390.6 KB) + Dual (Batch-Rel + Calibrated Proto-DIST w=24)
        {
            "tag": "clean_proto_dist_w24", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": False, "denoise_knn": 0,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 24.0, "proto_gram_weight": 0.0,
            "label": "Clean SimHash r=64 + Proto-DIST (w=24, tau=0.17)",
        },
        # 3. PURE Zero-Byte Proto-DIST (lam_rel=0.0, w=32, tau=0.17) on r=64 (390.6 KB)
        {
            "tag": "clean_proto_only_w32", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": False, "denoise_knn": 0,
            "lam_rel": 0.0, "tau_rel": 0.15, "warmup_epochs": 0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 32.0, "proto_gram_weight": 0.0,
            "label": "Pure Zero-Byte Proto-DIST ONLY (r=64, w=32, no rel)",
        },
        # 4. Clean Unbiased Rand-Orth r=64 + Dual + Proto-KL(0.5) + Proto-DIST(16)
        {
            "tag": "clean_proto_dist_kl", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": False, "denoise_knn": 0,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.18, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.5, "proto_dist_weight": 16.0, "proto_gram_weight": 0.0,
            "label": "Clean SimHash r=64 + Proto-DIST(16) + Proto-KL(0.5)",
        },
        # 5. Clean Unbiased Rand-Orth r=128 (781.3 KB) + Dual + Proto-DIST (w=32, tau=0.17)
        {
            "tag": "clean_proto_dist_r128", "method": "csd_rel",
            "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": False, "denoise_knn": 0,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 32.0, "proto_gram_weight": 0.0,
            "label": "Clean SimHash r=128 (781KB) + Proto-DIST (w=32)",
        },
        # 6. Exact 100-epoch s=42 Online DIST (T^2) reference ceiling on the exact same schedule
        {
            "tag": "dist_online_t2_ref", "method": "dist_online",
            "kd_temp": 4.0, "dist_scale_t2": True,
            "label": "Online DIST (T^2, 3.3 MB, 100ep Ref Ceiling)",
        },
    ]

    out_path = os.path.join(cfg.results_dir, "summary_simhash_clean_proto_e100.json")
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
    print("CLEAN UNBIASED RAND-ORTH ZERO-BYTE PROTO-DIST SCREEN (ResNet-56 -> ResNet-20, 100 ep, s=42 | Ref: 69.62%)")
    print("=" * 106)
    for r in summary:
        delta = r["best_test_acc"] - 69.62
        print(
            f"  {r['label']:<54s} | Std {r['best_test_acc']:5.2f}% ({delta:+.2f}pp) | "
            f"TTA {r['tta_test_acc']:5.2f}% | {r['storage_str']} | {r['sec_per_epoch']:.2f}s/ep"
        )


if __name__ == "__main__":
    main()
