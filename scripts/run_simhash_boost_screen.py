"""Calibrated 100-epoch Breakthrough Screen for zero-byte SimHash-CSD upgrades (ResNet-56 -> ResNet-20).

Every variant uses the EXACT SAME 390.6 KB 1-bit sketch budget (0 extra offline
storage bytes, 0 stored teacher logits, 0 online teacher forwards, 0 extra
student inference parameters).

100-epoch s=42 reference baselines (ResNet-56 -> ResNet-20):
- Student-only (CE):          68.38%
- Standard SimHash-CSD r=64:  69.62% (200-ep 5-seed mean: 70.55%)
- Online KD (Hinton):         69.74% (200-ep 5-seed mean: 70.56%)

Usage:
    python scripts/run_simhash_boost_screen.py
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
        # 1. Calibrated Zero-Byte Proto-DIST + PCA+ITQ + Hamming kNN Denoising (390.6 KB)
        {
            "tag": "bt_proto_dist_cal", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": True, "denoise_knn": 64, "denoise_tau": 0.10,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 24.0, "proto_gram_weight": 0.0,
            "label": "ITQ+kNN + Calibrated Proto-DIST (w=24, tau=0.20)",
        },
        # 2. Exact Online-DIST Scale (w=32) + ResidualRelHead + ITQ+kNN (390.6 KB)
        {
            "tag": "bt_proto_dist_strong", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": True, "denoise_knn": 64, "denoise_tau": 0.10,
            "use_rel_head": True, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 32.0, "proto_gram_weight": 0.0,
            "label": "ITQ+kNN + RelHead + Proto-DIST (w=32, tau=0.20)",
        },
        # 3. Calibrated Proto-DIST + Decoupled Non-Target Proto-DKD (beta=2.0) + ITQ+kNN (390.6 KB)
        {
            "tag": "bt_proto_dkd_dist", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": True, "denoise_knn": 64, "denoise_tau": 0.10,
            "use_rel_head": True, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 16.0, "proto_gram_weight": 0.0,
            "proto_dkd_alpha": 0.0, "proto_dkd_beta": 2.0,
            "label": "ITQ+kNN + RelHead + Proto-DIST(16) + NCKD(2)",
        },
        # 4. Iso-Storage Multi-Layer L2(r=32) + L3(r=32) (= 390.6 KB!) + ITQ+kNN + Proto-DIST
        {
            "tag": "bt_multilayer_iso", "method": "csd_rel",
            "r": 32, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": True, "l2_weight": 0.5, "use_itq": True, "denoise_knn": 64, "denoise_tau": 0.10,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 24.0, "proto_gram_weight": 0.0,
            "label": "MultiLayer L2+L3 (r=32x2, 391KB) + ITQ+kNN + Proto-DIST",
        },
        # 5. Pure Unsupervised / Label-Free Upgrade: PCA+ITQ + Hamming kNN Denoising ONLY (390.6 KB)
        {
            "tag": "bt_itq_knn", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": True, "denoise_knn": 64, "denoise_tau": 0.10,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "label": "Pure Label-Free: PCA+ITQ + Hamming kNN-64 ONLY",
        },
        # 6. Pure Unsupervised / Label-Free + Memory Queue (Q=2048) + ResidualRelHead (390.6 KB)
        {
            "tag": "bt_itq_knn_queue", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_itq": True, "denoise_knn": 64, "denoise_tau": 0.10,
            "use_rel_head": True, "queue_size": 2048, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "label": "Pure Label-Free: ITQ+kNN + Queue(2048) + RelHead",
        },
    ]

    out_path = os.path.join(cfg.results_dir, "summary_simhash_breakthrough_screen_e100.json")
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

    print("\n" + "=" * 104)
    print("SIMHASH-CSD ZERO-BYTE BREAKTHROUGH SCREEN (ResNet-56 -> ResNet-20, 100 ep, s=42 | Ref: 69.62%)")
    print("=" * 104)
    for r in summary:
        delta = r["best_test_acc"] - 69.62
        print(
            f"  {r['label']:<56s} | Std {r['best_test_acc']:5.2f}% ({delta:+.2f}pp) | "
            f"TTA {r['tta_test_acc']:5.2f}% | {r['storage_str']} | {r['sec_per_epoch']:.2f}s/ep"
        )


if __name__ == "__main__":
    main()
