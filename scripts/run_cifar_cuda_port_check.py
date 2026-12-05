"""Cloud-GPU Pre-Flight: CIFAR-100 Table 2 CUDA FP32 vs BF16 Port Verification.

Before spending cloud GPU hours on ImageNet-1K, run this fast (~15-30 min on 1x A100)
verification script on CIFAR-100 under our exact Table 2 240-epoch CRD protocol
(ResNet-56 -> ResNet-20, BS=64, lr=0.05, MultiStepLR [150, 180, 210], wd=5e-4):

  1. Catches any Apple MPS vs NVIDIA CUDA numerical or implementation differences
     before they cost ImageNet GPU hours.
  2. Directly tests the paper's bfloat16 hypothesis for why our Apple MPS bfloat16
     online logit-KD / DIST / DKD / CRD baselines sit ~0.4-1.1 pp below published
     FP32 CUDA numbers (e.g., KD ~70.66, DKD ~71.97, DIST ~71.75, CRD ~71.16).
  3. Measures exact NVIDIA CUDA GPU speed (s/ep) and peak VRAM (MB) on CIFAR-100
     for offline Dual SimHash-CSD vs online teachers.

Usage:
    # Fast port check (~15 min on A100): FP32 on Dual, Baseline, KD, DKD (seed 42)
    python scripts/run_cifar_cuda_port_check.py --work-dir /tmp/cuda_port_check --preset fast

    # Direct FP32 vs BF16 head-to-head test on CUDA (tests the bfloat16 hypothesis):
    python scripts/run_cifar_cuda_port_check.py --work-dir /tmp/cuda_port_check --preset fast --compare-bf16

    # Full Table 2 replication in FP32 on CUDA:
    python scripts/run_cifar_cuda_port_check.py --work-dir /tmp/cuda_port_check --preset full
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import os
from typing import Any

import torch

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache, train_student, train_teacher_model


# Exact Apple M6 MPS reference values from Table 2 (results/summary_crd_240_full3seed.json)
MAC_MPS_TABLE2_REF: dict[str, dict[str, float]] = {
    "crd_baseline":         {"final_mean": 68.84, "best_mean": 69.31, "sec_per_epoch": 8.53},
    "crd_simhash_r64":      {"final_mean": 69.60, "best_mean": 70.20, "sec_per_epoch": 9.25},
    "crd_simhash_dual_r64": {"final_mean": 70.61, "best_mean": 70.98, "sec_per_epoch": 9.38},
    "crd_kd_online":        {"final_mean": 69.82, "best_mean": 70.24, "sec_per_epoch": 16.50},
    "crd_sp_online":        {"final_mean": 70.02, "best_mean": 70.41, "sec_per_epoch": 18.08},
    "crd_dist_online":      {"final_mean": 70.88, "best_mean": 71.15, "sec_per_epoch": 18.11},
    "crd_dkd_b2_online":    {"final_mean": 70.87, "best_mean": 71.25, "sec_per_epoch": 16.71},
    "crd_crd_online":       {"final_mean": 69.86, "best_mean": 70.08, "sec_per_epoch": 33.03},
}


def get_table2_specs() -> dict[str, dict[str, Any]]:
    """Exact Table 2 240-epoch CRD-protocol method specifications."""
    return {
        "crd_baseline": dict(method="baseline"),
        "crd_simhash_dual_r64": dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
            bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0,
        ),
        "crd_simhash_r64": dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        ),
        "crd_kd_online": dict(method="kd_online", kd_alpha=0.9, kd_temp=4.0),
        "crd_sp_online": dict(method="sp_online", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20),
        "crd_dist_online": dict(method="dist_online", kd_temp=4.0, dist_scale_t2=True),
        "crd_dkd_b2_online": dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=2.0, warmup_epochs=20),
        "crd_crd_online": dict(method="crd_online", crd_beta=0.8),
    }


PRESETS: dict[str, list[str]] = {
    "smoke": ["crd_baseline", "crd_simhash_dual_r64"],
    "fast": ["crd_baseline", "crd_simhash_dual_r64", "crd_kd_online", "crd_dkd_b2_online"],
    "full": [
        "crd_baseline",
        "crd_simhash_dual_r64",
        "crd_simhash_r64",
        "crd_kd_online",
        "crd_sp_online",
        "crd_dist_online",
        "crd_dkd_b2_online",
        "crd_crd_online",
    ],
}


def _configure_precision(cfg: Config, precision: str, strict_fp32: bool, use_compile: bool) -> None:
    cfg.use_compile = use_compile and cfg.device.type in ("cuda", "mps")
    if precision == "fp32":
        cfg.use_amp = False
        if torch.cuda.is_available() and strict_fp32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    elif precision == "bf16":
        cfg.use_amp = cfg.device.type in ("cuda", "mps")
        cfg.amp_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision: {precision}")


def run_port_check(
    work_dir: str,
    methods: list[str],
    precisions: list[str],
    seed: int = 42,
    epochs: int = 240,
    teacher_ckpt: str | None = None,
    strict_fp32: bool = True,
    use_compile: bool = False,
) -> dict[str, Any]:
    os.makedirs(work_dir, exist_ok=True)
    specs = get_table2_specs()
    for m in methods:
        if m not in specs:
            raise ValueError(f"Unknown method '{m}'. Valid choices: {sorted(specs.keys())}")

    base_cfg = Config()
    base_cfg.results_dir = work_dir
    _configure_precision(base_cfg, "fp32", strict_fp32=strict_fp32, use_compile=use_compile)

    # Ensure ResNet-56 teacher checkpoint exists (use provided checkpoint or train once in FP32)
    resolved_ckpt = teacher_ckpt or os.path.join(work_dir, "teacher_resnet56_s42.pth")
    if not os.path.exists(resolved_ckpt):
        print(f"[Teacher] Checkpoint not found at {resolved_ckpt}. Training ResNet-56 teacher (200 ep, FP32)...", flush=True)
        train_teacher_model(base_cfg, arch="resnet56", epochs=200, seed=42, save_path=resolved_ckpt)
    else:
        print(f"[Teacher] Using existing ResNet-56 checkpoint: {resolved_ckpt}", flush=True)

    teacher_data = prepare_teacher_cache(base_cfg, teacher_arch="resnet56", teacher_ckpt=resolved_ckpt)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(base_cfg.device)
    crd_common = dict(
        epochs=epochs,
        batch_size_override=64,
        lr_override=0.05,
        lr_schedule="crd_multistep",
    )

    results: list[dict[str, Any]] = []
    out_path = os.path.join(work_dir, "summary_cifar_cuda_port_check.json")

    for prec in precisions:
        cfg = Config()
        cfg.results_dir = work_dir
        _configure_precision(cfg, prec, strict_fp32=strict_fp32, use_compile=use_compile)

        for tag in methods:
            run_tag = f"port_{prec}_{tag}"
            hist_path = os.path.join(work_dir, f"{run_tag}_resnet20_s{seed}_e{epochs}_history.json")
            peak_mem_mb = 0.0

            if os.path.exists(hist_path):
                with open(hist_path) as f:
                    h = json.load(f)
                peak_mem_mb = float(h.get("peak_cuda_mem_mb", 0.0))
                print(
                    f"[SKIP] {run_tag} s{seed}: Final {h['last_test_acc']:.2f}% | "
                    f"Best {h['best_test_acc']:.2f}% | {h['sec_per_epoch']:.2f}s/ep",
                    flush=True,
                )
            else:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                h = train_student(
                    config=cfg,
                    student_arch="resnet20",
                    teacher_arch="resnet56",
                    teacher_ckpt=resolved_ckpt,
                    teacher_data=teacher_data,
                    seed=seed,
                    tag=run_tag,
                    save_ckpt=False,
                    **crd_common,
                    **specs[tag],
                )
                if torch.cuda.is_available():
                    peak_mem_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    h["peak_cuda_mem_mb"] = peak_mem_mb
                    with open(hist_path, "w") as f:
                        json.dump(h, f, indent=2)

            ref = MAC_MPS_TABLE2_REF.get(tag, {})
            row = {
                "tag": tag,
                "precision": prec,
                "seed": seed,
                "epochs": epochs,
                "final_top1": round(float(h["last_test_acc"]), 2),
                "best_top1": round(float(h["best_test_acc"]), 2),
                "tta_top1": round(float(h["tta_test_acc"]), 2),
                "sec_per_epoch": round(float(h["sec_per_epoch"]), 3),
                "peak_cuda_mem_mb": round(peak_mem_mb, 1),
                "storage_str": h.get("storage_str", "0 B"),
                "mac_mps_ref_final": ref.get("final_mean"),
                "delta_vs_mac_final_pp": (
                    round(float(h["last_test_acc"]) - float(ref["final_mean"]), 2)
                    if "final_mean" in ref else None
                ),
            }
            results.append(row)

            summary = {
                "device": gpu_name,
                "torch_version": torch.__version__,
                "strict_fp32": strict_fp32,
                "use_compile": use_compile,
                "teacher_ckpt": resolved_ckpt,
                "rows": results,
            }
            with open(out_path, "w") as f:
                json.dump(summary, f, indent=2)

    print("\n" + "=" * 114)
    print(f"CIFAR-100 TABLE 2 PORT CHECK ({gpu_name}, seed={seed}, epochs={epochs})")
    print("=" * 114)
    print(f"{'Method':<22s} {'Prec':<5s} | {'Final%':>7s} {'Best%':>7s} {'MacRef':>7s} {'Delta':>7s} | {'s/ep':>6s} {'VRAM MB':>8s}")
    print("-" * 114)
    for r in results:
        ref_s = f"{r['mac_mps_ref_final']:6.2f}%" if r["mac_mps_ref_final"] is not None else "    n/a"
        del_s = f"{r['delta_vs_mac_final_pp']:+6.2f}" if r["delta_vs_mac_final_pp"] is not None else "    n/a"
        print(
            f"{r['tag']:<22s} {r['precision']:<5s} | "
            f"{r['final_top1']:6.2f}% {r['best_top1']:6.2f}% {ref_s} {del_s} | "
            f"{r['sec_per_epoch']:6.2f} {r['peak_cuda_mem_mb']:8.1f}"
        )
    print(f"\nSaved port-check summary to {out_path}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="CIFAR-100 Table 2 CUDA FP32/BF16 Port Verification")
    p.add_argument("--work-dir", default="results/cuda_port_check")
    p.add_argument("--preset", default="fast", choices=list(PRESETS.keys()))
    p.add_argument("--methods", nargs="+", default=None, help="Override preset with explicit method tags")
    p.add_argument("--compare-bf16", action="store_true", help="Run BOTH strict FP32 and BF16 to test the bfloat16 baseline offset hypothesis")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=240)
    p.add_argument("--teacher-ckpt", default=None, help="Optional path to pre-trained teacher_resnet56_s42.pth")
    p.add_argument("--allow-tf32", action="store_true", help="Allow TF32 during FP32 mode (default: disabled for strict IEEE FP32)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (disabled by default for clean port verification)")
    args = p.parse_args()

    methods = args.methods if args.methods else PRESETS[args.preset]
    precisions = ["fp32", "bf16"] if args.compare_bf16 else ["fp32"]
    run_port_check(
        work_dir=args.work_dir,
        methods=methods,
        precisions=precisions,
        seed=args.seed,
        epochs=args.epochs,
        teacher_ckpt=args.teacher_ckpt,
        strict_fp32=not args.allow_tf32,
        use_compile=args.compile,
    )


if __name__ == "__main__":
    main()
