"""Table 1 Baseline Calibration & Online CRD Upgrade (ResNet-56 -> ResNet-20, 200 ep, BS=128).

Runs properly tuned Online DKD (beta=2.0 for ResNet-20), official T^2-scaled Online DIST,
and Online CRD (Tian et al., ICLR 2020, K=16,384) under the exact unified Table 1 schedule
(200 epochs, BS=128, cosine LR), plus 5-seed SimHash-CSD + Pearson-Corr Gram evaluation.

Usage:
    python scripts/run_table1_upgrades.py
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os
from typing import Any

import numpy as np

from scripts.run_cifar_benchmarks import run_multi_seed_stage
from simhash_csd.config import Config
from simhash_csd.utils import format_bytes


def main() -> None:
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)

    # Stage A: Properly tuned Table 1 modern online baselines (3 seeds, 200 ep, BS=128)
    baseline_specs = [
        {
            "tag": "dkd_online_b2", "method": "dkd_online",
            "kd_temp": 4.0, "dkd_alpha": 1.0, "dkd_beta": 2.0, "warmup_epochs": 20,
            "label": "Online DKD (beta=2, Zhao et al., 2022)", "category": "online",
        },
        {
            "tag": "dist_online_t2", "method": "dist_online",
            "kd_temp": 4.0, "dist_scale_t2": True,
            "label": "Online DIST (T^2, Huang et al., 2022)", "category": "online",
        },
        {
            "tag": "crd_online", "method": "crd_online",
            "crd_beta": 0.8,
            "label": "Online CRD (K=16384, Tian et al., 2020)", "category": "online",
        },
    ]
    base_rows = run_multi_seed_stage(
        cfg, baseline_specs, student="resnet20", seeds=[42, 123, 456], epochs=200,
        title="TABLE 1 CALIBRATED MODERN ONLINE BASELINES (ResNet-56 -> ResNet-20, 200 ep, BS=128)",
        teacher="resnet56", save_ckpt=False,
    )

    # Stage B: 5-seed SimHash-CSD r=64 + Pearson-Corr Gram (same 390.6 KB storage)
    corr_specs = [
        {
            "tag": "simhash_r64_corr", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 20,
            "rel_kl_weight": 1.0, "rel_mse_weight": 0.0, "rel_corr_weight": 1.0,
            "label": "SimHash-CSD (r=64, 1-bit + Corr)", "category": "csd_new",
        },
    ]
    corr_rows = run_multi_seed_stage(
        cfg, corr_specs, student="resnet20", seeds=[42, 123, 456, 789, 1024], epochs=200,
        title="5-SEED SIMHASH-CSD + PEARSON-CORR GRAM (ResNet-56 -> ResNet-20, 200 ep, BS=128)",
        teacher="resnet56", save_ckpt=False,
    )

    out_path = os.path.join(cfg.results_dir, "summary_table1_calibrated_e200.json")
    with open(out_path, "w") as f:
        json.dump({"online_baselines_3seed": base_rows, "simhash_corr_5seed": corr_rows}, f, indent=2)
    print(f"\nSaved calibrated Table 1 upgrade summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
