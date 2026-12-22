"""Zero-cost Final-Epoch aggregation for Table 3 and Table 6A directly from results/*_history.json.

Upgrades Table 3 (VGG-8, MobileNetV2, ResNet-32x4 -> ResNet-20) and Table 6A
(design/bit-budget ablations) to report Final-Epoch Top-1 alongside Best-Epoch
using already-completed training histories on disk (zero extra training).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from scipy import stats


def _agg(paths: list[str]) -> dict[str, Any]:
    lasts, bests, ttas, secs = [], [], [], []
    storage_str = "0 B"
    for p in paths:
        h = json.load(open(p))
        lasts.append(float(h["last_test_acc"]))
        bests.append(float(h["best_test_acc"]))
        ttas.append(float(h.get("tta_test_acc", 0.0)))
        secs.append(float(h.get("sec_per_epoch", 0.0)))
        storage_str = h.get("storage_str", storage_str)
    n = len(paths)
    return {
        "n": n,
        "final_mean": round(float(np.mean(lasts)), 2),
        "final_std": round(float(np.std(lasts, ddof=1)), 2) if n > 1 else 0.0,
        "best_mean": round(float(np.mean(bests)), 2),
        "best_std": round(float(np.std(bests, ddof=1)), 2) if n > 1 else 0.0,
        "tta_mean": round(float(np.mean(ttas)), 2),
        "sec_per_epoch": round(float(np.mean(secs)), 2),
        "storage_str": storage_str,
        "per_seed_final": [round(x, 2) for x in lasts],
        "per_seed_best": [round(x, 2) for x in bests],
    }


def _welch_p(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    _, p = stats.ttest_ind(a, b, equal_var=False)
    return round(float(p), 5)


def main() -> None:
    s3 = [42, 123, 456]

    # Locate exact files for Cap-Gap from summary JSONs first
    t3_specs = {
        "panel_a_vgg8": {
            "ce":        [f"results/baseline_vgg8_s{s}_e100_history.json" for s in s3],
            "kd":        [f"results/kd_online_vgg8_s{s}_e100_history.json" for s in s3],
            "sparse12":  [f"results/offline_sparse_kd_vgg8_s{s}_e100_history.json" for s in s3],
            "rel_r64":   [f"results/simhash_r64_vgg8_s{s}_e100_history.json" for s in s3],
            "rel_r128":  [f"results/simhash_r128_vgg8_s{s}_e100_history.json" for s in s3],
            "dual_mse":  [f"results/simhash_bg_r64_vgg8_s{s}_e100_history.json" for s in s3],
            "dual_cos":  [f"results/valsel_dual_cos_r64_vgg8_s{s}_e100_history.json" for s in s3],
        },
        "panel_b_mobilenetv2": {
            "ce":        [f"results/mob_baseline_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "kd":        [f"results/mob_kd_online_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "dist":      [f"results/mob_dist_online_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "sparse12":  [f"results/mob_offline_sparse_kd_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "rel_r64":   [f"results/mob_simhash_r64_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "rel_r128":  [f"results/mob_simhash_r128_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "dual_mse":  [f"results/mob_simhash_bg_r64_mobilenetv2_s{s}_e100_history.json" for s in s3],
            "dual_cos":  [f"results/valsel_mob_dual_cos_r64_mobilenetv2_s{s}_e100_history.json" for s in s3],
        },
        "panel_c_capgap": {
            "ce":        [f"results/lt_baseline_resnet20_s{s}_e100_history.json" for s in s3],
            "kd_def":    [f"results/lt_kd_online_resnet20_s{s}_e100_history.json" for s in s3],
            "kd_tuned":  [f"results/lt_kd_a05_t4_resnet20_s{s}_e100_history.json" for s in s3],
            "dkd":       [f"results/lt_dkd_online_resnet20_s{s}_e100_history.json" for s in s3],
            "dist":      [f"results/lt_dist_online_resnet20_s{s}_e100_history.json" for s in s3],
            "sparse12":  [f"results/lt_offline_sparse_kd_resnet20_s{s}_e100_history.json" for s in s3],
            "rel_r64":   [f"results/lt_simhash_r64_resnet20_s{s}_e100_history.json" for s in s3],
            "rel_r128":  [f"results/lt_simhash_r128_resnet20_s{s}_e100_history.json" for s in s3],
            "rel_pca64": [f"results/lt_pca_rel_r64_resnet20_s{s}_e100_history.json" for s in s3],
            "dual_mse":  [f"results/lt_simhash_bg_r64_resnet20_s{s}_e100_history.json" for s in s3],
            "dual_cos":  [f"results/lt_valsel_pca_dual_r64_resnet20_s{s}_e100_history.json" for s in s3],
        },
    }

    t6a_specs = {
        "ref_1bit_r64_clean": ["results/csd_rel_1bit_resnet20_s42_e100_history.json", "results/simhash_r64_strong_resnet20_s123_e100_history.json", "results/simhash_r64_strong_resnet20_s456_e100_history.json"],
        "uncentered_3seed":   [f"results/simhash_r64_uncentered_resnet20_s{s}_e100_history.json" for s in s3],
        "int8_r8_3seed":      [f"results/csd_rel_int8_r8_resnet20_s{s}_e100_history.json" for s in s3],
        "int8_r32_s42":       ["results/csd_rel_int8_resnet20_s42_e100_history.json"],
        "gaussian_r_s42":     ["results/simhash_r64_gaussian_resnet20_s42_e100_history.json"],
        "kl_only_s42":        ["results/simhash_r64_kl_only_resnet20_s42_e100_history.json"],
        "mse_only_s42":       ["results/simhash_r64_mse_only_resnet20_s42_e100_history.json"],
        "itq_knn_s42":        ["results/bt_itq_knn_resnet20_s42_e100_history.json"],
        "r16_s42":            ["results/simhash_r16_resnet20_s42_e100_history.json"],
        "r32_s42":            ["results/simhash_r32_resnet20_s42_e100_history.json"],
        "r128_s42":           ["results/simhash_r128_resnet20_s42_e100_history.json"],
        "r256_s42":           ["results/simhash_r256_resnet20_s42_e100_history.json"],
    }

    out: dict[str, Any] = {"table3": {}, "table6a": {}}
    for panel, methods in t3_specs.items():
        out["table3"][panel] = {}
        print(f"\n=== {panel} ===")
        for name, paths in methods.items():
            if all(os.path.exists(p) for p in paths):
                st = _agg(paths)
                out["table3"][panel][name] = st
                print(f"  {name:<12s} | Final {st['final_mean']:5.2f} +/- {st['final_std']:4.2f} | Best {st['best_mean']:5.2f} +/- {st['best_std']:4.2f} | TTA {st['tta_mean']:5.2f}")
            else:
                missing = [p for p in paths if not os.path.exists(p)]
                print(f"  {name:<12s} | MISSING {missing}")

    print("\n=== table6a ===")
    for name, paths in t6a_specs.items():
        if all(os.path.exists(p) for p in paths):
            st = _agg(paths)
            out["table6a"][name] = st
            print(f"  {name:<20s} (n={st['n']}) | Final {st['final_mean']:5.2f} +/- {st['final_std']:4.2f} | Best {st['best_mean']:5.2f} +/- {st['best_std']:4.2f}")
        else:
            missing = [p for p in paths if not os.path.exists(p)]
            print(f"  {name:<20s} | MISSING {missing}")

    if "ref_1bit_r64_clean" in out["table6a"] and "int8_r8_3seed" in out["table6a"]:
        p_int8 = _welch_p(out["table6a"]["ref_1bit_r64_clean"]["per_seed_final"], out["table6a"]["int8_r8_3seed"]["per_seed_final"])
        p_unc = _welch_p(out["table6a"]["ref_1bit_r64_clean"]["per_seed_final"], out["table6a"]["uncentered_3seed"]["per_seed_final"])
        out["table6a_pvalues_final"] = {"1bit_vs_int8_r8_welch_p": p_int8, "1bit_vs_uncentered_welch_p": p_unc}
        print(f"  [Table 6A Final Welch p] 1bit vs INT8 r=8: p={p_int8} | 1bit vs uncentered: p={p_unc}")

    with open("results/summary_tables3_6a_final_epoch.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/summary_tables3_6a_final_epoch.json")


if __name__ == "__main__":
    main()
