"""Standard CRD-Protocol CIFAR-100 Benchmark (ResNet-56 -> ResNet-20).

Matches the exact universal benchmark protocol used in CRD (Tian et al., ICLR 2020),
DKD (Zhao et al., CVPR 2022), and DIST (Huang et al., NeurIPS 2022):
  - 240 epochs, batch_size = 64, SGD (lr = 0.05, momentum = 0.9, weight_decay = 5e-4)
  - MultiStepLR decay x0.1 at epochs [150, 180, 210]

Stages:
  - ``pilot`` : Fast 1-seed (s=42) sanity verification on Online DKD, Online DIST,
                Online CRD, and SimHash-CSD (r=64) to verify textbook baseline convergence.
  - ``full``  : Complete multi-seed Table 1 under CRD protocol (3 seeds on all methods,
                5 seeds [42, 123, 456, 789, 1024] + formal TOST equivalence on
                Student-only, Online KD, Online SP Oracle, and SimHash-CSD r=64).

Usage:
    python crd_protocol_bench.py --stage pilot
    python crd_protocol_bench.py --stage full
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

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache, train_student
from scripts.run_tier_c import tost_equivalence
from simhash_csd.utils import format_bytes


CRD_COMMON = {
    "epochs": 240,
    "batch_size_override": 64,
    "lr_override": 0.05,
    "lr_schedule": "crd_multistep",
}


def _run_crd_spec(
    config: Config,
    teacher_data: dict[str, Any],
    spec: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    tag = spec["tag"]
    hist_path = os.path.join(config.results_dir, f"{tag}_resnet20_s{seed}_e240_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            h = json.load(f)
        print(
            f"[SKIP] {tag} (s={seed}, e=240) -> Std {h['best_test_acc']:.2f}%, "
            f"TTA {h['tta_test_acc']:.2f}%, {h['storage_str']} ({h.get('sec_per_epoch', 0.0):.2f}s/ep)",
            flush=True,
        )
        return h

    kwargs = {k: v for k, v in spec.items() if k not in ("tag", "label", "category", "seeds")}
    kwargs.update(CRD_COMMON)
    return train_student(
        config=config,
        student_arch="resnet20",
        teacher_arch="resnet56",
        teacher_data=teacher_data,
        seed=seed,
        tag=tag,
        save_ckpt=False,
        **kwargs,
    )


def _get_specs() -> list[dict[str, Any]]:
    seeds3 = [42, 123, 456]
    seeds5 = [42, 123, 456, 789, 1024]
    return [
        {
            "tag": "crd_baseline", "method": "baseline",
            "label": "Student-only (CE)", "category": "baseline", "seeds": seeds5,
        },
        {
            "tag": "crd_kd_online", "method": "kd_online",
            "kd_alpha": 0.9, "kd_temp": 4.0,
            "label": "Online KD (Hinton)", "category": "online", "seeds": seeds5,
        },
        {
            "tag": "crd_rkd_online", "method": "rkd_online",
            "label": "Online RKD (Park et al., 2019)", "category": "online", "seeds": seeds3,
        },
        {
            "tag": "crd_crd_online", "method": "crd_online",
            "crd_beta": 0.8,
            "label": "Online CRD (Tian et al., 2020)", "category": "online", "seeds": seeds3,
        },
        {
            "tag": "crd_dist_online", "method": "dist_online",
            "kd_temp": 4.0, "dist_scale_t2": True,
            "label": "Online DIST (Huang et al., 2022)", "category": "online", "seeds": seeds3,
        },
        {
            "tag": "crd_dkd_online", "method": "dkd_online",
            "kd_temp": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0, "warmup_epochs": 20,
            "label": "Online DKD (Zhao et al., 2022)", "category": "online", "seeds": seeds3,
        },
        {
            "tag": "crd_sp_online", "method": "sp_online",
            "center": True, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 20,
            "label": "Online SP (Full-Precision Oracle)", "category": "online", "seeds": seeds5,
        },
        {
            "tag": "crd_offline_sparse_kd", "method": "offline_sparse_kd",
            "top_m": 12, "kd_alpha": 0.9, "kd_temp": 4.0,
            "label": "Offline Sparse-12 Logit KD", "category": "offline_baseline", "seeds": seeds3,
        },
        {
            "tag": "crd_simhash_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 20,
            "label": "SimHash-CSD (r=64, 1-bit)", "category": "csd_new", "seeds": seeds5,
        },
    ]


def run_pilot(config: Config) -> None:
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet56")
    by_tag = {s["tag"]: s for s in _get_specs()}
    pilot_tags = ["crd_dkd_online", "crd_dist_online", "crd_crd_online", "crd_simhash_r64"]
    rows = []
    for t in pilot_tags:
        h = _run_crd_spec(config, teacher_data, by_tag[t], seed=42)
        rows.append({
            "tag": t, "label": by_tag[t]["label"],
            "best_test_acc": h["best_test_acc"], "last_test_acc": h["last_test_acc"],
            "tta_test_acc": h["tta_test_acc"], "storage_str": h["storage_str"],
            "sec_per_epoch": h.get("sec_per_epoch", 0.0),
        })
    out_path = os.path.join(config.results_dir, "summary_crd_protocol_pilot_s42.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print("\n" + "=" * 96)
    print("CRD-PROTOCOL PILOT (ResNet-56 -> ResNet-20, 240 ep, BS=64, lr=0.05 step [150,180,210], s=42)")
    print("=" * 96)
    for r in rows:
        print(f"  {r['label']:<38s} | Std {r['best_test_acc']:5.2f}% | TTA {r['tta_test_acc']:5.2f}% | {r['storage_str']:>9s} | {r['sec_per_epoch']:5.2f}s/ep")


def run_full(config: Config) -> None:
    teacher_data = prepare_teacher_cache(config, teacher_arch="resnet56")
    specs = _get_specs()
    rows = []
    for spec in specs:
        run_seeds = spec["seeds"]
        stds, lasts, ttas, secs = [], [], [], []
        storage_bytes = 0
        for seed in run_seeds:
            h = _run_crd_spec(config, teacher_data, spec, seed=seed)
            stds.append(h["best_test_acc"])
            lasts.append(h["last_test_acc"])
            ttas.append(h["tta_test_acc"])
            secs.append(h.get("sec_per_epoch", 0.0))
            storage_bytes = h["storage_bytes"]
        rows.append({
            "tag": spec["tag"], "label": spec["label"], "category": spec["category"],
            "seeds": run_seeds,
            "mean_std": float(np.mean(stds)), "std_std": float(np.std(stds, ddof=1)) if len(stds) > 1 else 0.0,
            "mean_last": float(np.mean(lasts)), "std_last": float(np.std(lasts, ddof=1)) if len(lasts) > 1 else 0.0,
            "mean_tta": float(np.mean(ttas)), "std_tta": float(np.std(ttas, ddof=1)) if len(ttas) > 1 else 0.0,
            "mean_sec_ep": float(np.mean(secs)),
            "storage_bytes": storage_bytes, "storage_str": format_bytes(storage_bytes),
            "per_seed_std": stds,
        })

    by_tag = {r["tag"]: r for r in rows}
    sim = by_tag["crd_simhash_r64"]["per_seed_std"]
    sp = by_tag["crd_sp_online"]["per_seed_std"]
    kd = by_tag["crd_kd_online"]["per_seed_std"]
    base = by_tag["crd_baseline"]["per_seed_std"]

    summary = {
        "protocol": "CRD standard (240 ep, BS=64, lr=0.05, MultiStepLR [150,180,210] x0.1)",
        "rows": rows,
        "equivalence_vs_sp_05pp": tost_equivalence(sim, sp, delta=0.5),
        "equivalence_vs_kd_05pp": tost_equivalence(sim, kd, delta=0.5),
        "gain_vs_baseline": tost_equivalence(sim, base, delta=0.5),
    }
    out_path = os.path.join(config.results_dir, "summary_crd_protocol_table1_e240.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 108)
    print("STANDARD CRD-PROTOCOL TABLE 1 (ResNet-56 -> ResNet-20, 240 ep, BS=64, lr=0.05 step [150,180,210])")
    print("=" * 108)
    for r in rows:
        print(
            f"  {r['label']:<36s} (n={len(r['seeds'])}) | Std {r['mean_std']:5.2f} +/- {r['std_std']:4.2f}% | "
            f"TTA {r['mean_tta']:5.2f}% | {r['storage_str']:>9s} | {r['mean_sec_ep']:5.2f}s/ep"
        )
    for k in ("equivalence_vs_sp_05pp", "equivalence_vs_kd_05pp", "gain_vs_baseline"):
        t = summary[k]
        print(f"  [CRD 5-Seed {k}] diff={t['diff']:+.2f}pp, 95% CI=[{t['ci95_lo']:+.2f}, {t['ci95_hi']:+.2f}], TOST p={t['tost_p']:.4f}, Welch p={t['welch_p']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standard CRD-Protocol CIFAR-100 Benchmark")
    parser.add_argument("--stage", type=str, default="pilot", choices=["pilot", "full"])
    args = parser.parse_args()
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)
    if args.stage == "pilot":
        run_pilot(cfg)
    else:
        run_full(cfg)


if __name__ == "__main__":
    main()
