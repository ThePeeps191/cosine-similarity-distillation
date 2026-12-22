"""Cloud-GPU Pre-Flight: CIFAR-100 Table 2 CUDA FP32 vs BF16 Port Verification.

Before spending cloud GPU hours on ImageNet-1K, run this verification script on
CIFAR-100 under our exact Table 2 240-epoch CRD protocol
(ResNet-56 -> ResNet-20, BS=64, lr=0.05, MultiStepLR [150, 180, 210], wd=5e-4):

  1. Catches any Apple MPS vs NVIDIA CUDA numerical or implementation differences
     before they cost ImageNet GPU hours.
  2. Directly tests the paper's bfloat16 hypothesis for why our Apple MPS bfloat16
     online logit-KD / DIST / DKD baselines sit ~0.4-1.1 pp below published FP32
     CUDA numbers (note: CRD uses shared batch negatives rather than per-anchor
     RepDistiller negatives, so its gap is algorithmic rather than precision-only).
  3. Compares single-seed runs against the exact Mac seed-42 numbers (not 3-seed
     means!) and multi-seed runs against the 3-seed Mac means.
  4. Requires an explicit --teacher-ckpt (your uploaded Mac teacher_resnet56_s42.pth)
     unless --train-teacher is explicitly passed, preventing silent teacher-identity
     confounding on fresh cloud clones.

Usage:
    # Recommended minimal 2-method FP32 vs BF16 head-to-head on 3 seeds (uses Mac teacher):
    python scripts/run_cifar_cuda_port_check.py \
        --work-dir /tmp/cuda_port_check \
        --teacher-ckpt /path/to/teacher_resnet56_s42.pth \
        --methods crd_simhash_dual_r64 crd_dkd_b2_online \
        --seeds 42 123 456 --compare-bf16 --compile

    # Full Table 2 replication in strict IEEE FP32 on CUDA:
    python scripts/run_cifar_cuda_port_check.py \
        --work-dir /tmp/cuda_port_check \
        --teacher-ckpt /path/to/teacher_resnet56_s42.pth \
        --preset full --seeds 42 123 456
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import hashlib
import json
import os
from typing import Any

import numpy as np
import torch

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache, train_student, train_teacher_model
from simhash_csd.utils import set_seed


# Exact Apple M6 MPS reference values (legacy Table 2 BF16 + ICML FP32 methods)
MAC_MPS_TABLE2_REF: dict[str, dict[str, float]] = {
    "crd_baseline":         {"final_mean": 68.84, "best_mean": 69.31, "s42_final": 69.42, "s42_best": 69.61, "sec_per_epoch": 8.53},
    "crd_simhash_r64":      {"final_mean": 69.60, "best_mean": 70.20, "s42_final": 69.71, "s42_best": 70.06, "sec_per_epoch": 9.25},
    "crd_simhash_dual_r64": {"final_mean": 70.61, "best_mean": 70.98, "s42_final": 70.32, "s42_best": 70.60, "sec_per_epoch": 9.38},
    "crd_kd_online":        {"final_mean": 69.82, "best_mean": 70.24, "s42_final": 69.92, "s42_best": 70.27, "sec_per_epoch": 16.50},
    "crd_sp_online":        {"final_mean": 70.02, "best_mean": 70.41, "s42_final": 70.32, "s42_best": 70.72, "sec_per_epoch": 18.08},
    "crd_dist_online":      {"final_mean": 70.88, "best_mean": 71.15, "s42_final": 70.77, "s42_best": 70.93, "sec_per_epoch": 18.11},
    "crd_dkd_b2_online":    {"final_mean": 70.87, "best_mean": 71.25, "s42_final": 71.21, "s42_best": 71.54, "sec_per_epoch": 16.71},
    "crd_crd_online":       {"final_mean": 69.86, "best_mean": 70.08, "s42_final": 70.14, "s42_best": 70.14, "sec_per_epoch": 33.03},
    # ICML FP32 2-bit global/class-residual/unified/mixed-bit specs (updated with 50k FINAL confirmatory means upon completion)
    "icml_glob_2bit_dual":  {"final_mean": 70.16, "best_mean": 70.51, "s42_final": 70.12, "s42_best": 70.48, "sec_per_epoch": 11.72},
    "icml_res_readout_zkd": {"final_mean": 69.50, "best_mean": 69.94, "s42_final": 69.50, "s42_best": 69.94, "sec_per_epoch": 6.92},
    "icml_res_unified_zkd": {"final_mean": 70.55, "best_mean": 70.92, "s42_final": 70.78, "s42_best": 71.08, "sec_per_epoch": 11.88},
    "icml_mixed_bit_zkd":   {"final_mean": 69.90, "best_mean": 70.30, "s42_final": 69.90, "s42_best": 70.30, "sec_per_epoch": 6.92},
    "icml_mixed_rel_zkd":   {"final_mean": 70.28, "best_mean": 70.58, "s42_final": 70.28, "s42_best": 70.58, "sec_per_epoch": 9.67},
    "icml_online_zkd":      {"final_mean": 70.20, "best_mean": 70.52, "s42_final": 70.20, "s42_best": 70.52, "sec_per_epoch": 10.72},
}


def get_table2_specs() -> dict[str, dict[str, Any]]:
    """Exact 240-epoch CRD-protocol method specifications (legacy + ICML 2-bit codecs)."""
    orth = dict(bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0)
    base_2b = dict(
        method="csd_rel", orthogonal=True, center=True, use_multi_layer=False,
        use_pca_rand_orth=True, tau_rel=0.15, warmup_epochs=20, quant="2bit_lloyd", **orth,
    )
    res_base = {
        **base_2b, "r": 60, "feat_norm_mode": "center_std", "student_bg_norm": "center_raw",
        "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos",
    }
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
        "icml_glob_2bit_dual": {**base_2b, "r": 64, "feat_norm_mode": "center_l2", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0},
        "icml_res_readout_zkd": {**res_base, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0},
        "icml_res_unified_zkd": {**res_base, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0},
        "icml_mixed_bit_zkd": dict(method="offline_mixed_logit", r=60, quant="2bit_lloyd", residual_mode="class_residual", lam_rel=0.0, offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0, warmup_epochs=20),
        "icml_mixed_rel_zkd": dict(method="offline_mixed_logit", r=60, quant="2bit_lloyd", residual_mode="class_residual", lam_rel=2.5, tau_rel=0.15, offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0, warmup_epochs=20),
        "icml_online_zkd": dict(method="zkd_online", kd_temp=2.0, kd_alpha=9.0, warmup_epochs=20),
    }


PRESETS: dict[str, list[str]] = {
    "smoke": ["icml_res_unified_zkd", "icml_online_zkd"],
    "icml": ["crd_baseline", "icml_glob_2bit_dual", "icml_res_readout_zkd", "icml_res_unified_zkd", "icml_mixed_bit_zkd", "icml_mixed_rel_zkd", "icml_online_zkd"],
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
        "icml_glob_2bit_dual",
        "icml_res_readout_zkd",
        "icml_res_unified_zkd",
        "icml_mixed_bit_zkd",
        "icml_mixed_rel_zkd",
        "icml_online_zkd",
    ],
}


def _configure_precision(
    cfg: Config,
    precision: str,
    allow_tf32: bool,
    use_compile: bool,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Explicitly configure AMP, TF32, and cuDNN flags without leaking state across arms."""
    cfg.use_compile = use_compile and cfg.device.type in ("cuda", "mps")
    if precision == "fp32":
        cfg.use_amp = False
    elif precision == "bf16":
        cfg.use_amp = cfg.device.type in ("cuda", "mps")
        cfg.amp_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    tf32_effective = bool(allow_tf32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = tf32_effective
        torch.backends.cudnn.allow_tf32 = tf32_effective
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    return {
        "precision": precision,
        "use_amp": cfg.use_amp,
        "tf32_enabled": tf32_effective,
        "cudnn_deterministic": deterministic,
        "use_compile": cfg.use_compile,
    }


def run_port_check(
    work_dir: str,
    methods: list[str],
    precisions: list[str],
    seeds: list[int] = [42],
    epochs: int = 240,
    teacher_ckpt: str | None = None,
    train_teacher: bool = False,
    allow_tf32: bool = False,
    use_compile: bool = False,
    deterministic: bool = False,
) -> dict[str, Any]:
    os.makedirs(work_dir, exist_ok=True)
    specs = get_table2_specs()
    for m in methods:
        if m not in specs:
            raise ValueError(f"Unknown method '{m}'. Valid choices: {sorted(specs.keys())}")

    resolved_ckpt = teacher_ckpt or os.path.join(work_dir, "teacher_resnet56_s42.pth")
    if not os.path.exists(resolved_ckpt):
        if not train_teacher:
            raise FileNotFoundError(
                f"Teacher checkpoint not found at {resolved_ckpt}. "
                "Upload your Mac results/teacher_resnet56_s42.pth and pass --teacher-ckpt "
                "to avoid confounding platform parity with teacher identity, OR pass "
                "--train-teacher explicitly to train a new FP32 ResNet-56 teacher."
            )
        t_cfg = Config()
        t_cfg.results_dir = work_dir
        _configure_precision(t_cfg, "fp32", allow_tf32=allow_tf32, use_compile=use_compile, deterministic=deterministic)
        print(f"[Teacher] Training new FP32 ResNet-56 teacher (200 ep) -> {resolved_ckpt}", flush=True)
        train_teacher_model(
            t_cfg, arch="resnet56", epochs=200, seed=42, save_path=resolved_ckpt,
            save_final_only=True, eval_test_during_train=False,
        )
    else:
        print(f"[Teacher] Using existing ResNet-56 checkpoint: {resolved_ckpt}", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(Config().device)
    crd_common = dict(
        epochs=epochs,
        batch_size_override=64,
        lr_override=0.05,
        lr_schedule="crd_multistep",
    )

    per_run_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []
    out_path = os.path.join(work_dir, "summary_cifar_cuda_port_check.json")

    for prec in precisions:
        cfg = Config()
        cfg.results_dir = work_dir
        prec_meta = _configure_precision(
            cfg, prec, allow_tf32=allow_tf32, use_compile=use_compile, deterministic=deterministic,
        )
        # Seed extraction deterministically & key cache by checkpoint hash + precision!
        set_seed(42)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = deterministic
            torch.backends.cudnn.benchmark = not deterministic
        teacher_data = prepare_teacher_cache(
            cfg, teacher_arch="resnet56", teacher_ckpt=resolved_ckpt, cache_key_by_ckpt=True,
        )

        # Compute teacher file digest for strict resume validation
        t_h = hashlib.sha1()
        with open(resolved_ckpt, "rb") as tf:
            for chunk in iter(lambda: tf.read(1 << 20), b""):
                t_h.update(chunk)
        teacher_sha = t_h.hexdigest()[:10]

        for tag in methods:
            finals, bests, ttas, secs, mems = [], [], [], [], []
            eff_sketch_seed = 0 if tag.startswith("icml_") else None
            for seed in seeds:
                run_tag = f"port_{prec}_{tag}"
                hist_path = os.path.join(work_dir, f"{run_tag}_resnet20_s{seed}_e{epochs}_history.json")
                port_sig = hashlib.sha256(
                    json.dumps(
                        {
                            "teacher_sha": teacher_sha, "prec": prec_meta, "tag": tag,
                            "spec": specs[tag], "crd": crd_common, "sketch_seed": eff_sketch_seed,
                            "final_only": True,
                        },
                        sort_keys=True, default=str,
                    ).encode("utf-8")
                ).hexdigest()[:12]
                peak_mem_mb = 0.0

                reused = False
                if os.path.exists(hist_path):
                    with open(hist_path) as f:
                        h = json.load(f)
                    if h.get("port_cfg_hash") == port_sig:
                        peak_mem_mb = float(h.get("peak_cuda_mem_mb", 0.0))
                        print(
                            f"[SKIP] {run_tag} s{seed}: Final {h['last_test_acc']:.2f}% | "
                            f"Best {h['best_test_acc']:.2f}% | {h['sec_per_epoch']:.2f}s/ep",
                            flush=True,
                        )
                        reused = True
                if not reused:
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
                        sketch_seed=eff_sketch_seed,
                        tag=run_tag,
                        eval_test_during_train=False,
                        save_ckpt=False,
                        **crd_common,
                        **specs[tag],
                    )
                    if torch.cuda.is_available():
                        # Note: includes ~0.7 GB GPU-resident CIFAR-100 tensor loader
                        peak_mem_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    h["peak_cuda_mem_mb"] = peak_mem_mb
                    h["precision_meta"] = prec_meta
                    h["port_cfg_hash"] = port_sig
                    with open(hist_path, "w") as f:
                        json.dump(h, f, indent=2)

                finals.append(float(h["last_test_acc"]))
                bests.append(float(h["best_test_acc"]))
                ttas.append(float(h["tta_test_acc"]))
                secs.append(float(h["sec_per_epoch"]))
                mems.append(peak_mem_mb)

                per_run_rows.append({
                    "tag": tag,
                    "precision": prec,
                    "tf32_enabled": prec_meta["tf32_enabled"],
                    "seed": seed,
                    "epochs": epochs,
                    "final_top1": round(float(h["last_test_acc"]), 2),
                    "best_top1": round(float(h["best_test_acc"]), 2),
                    "tta_top1": round(float(h["tta_test_acc"]), 2),
                    "sec_per_epoch": round(float(h["sec_per_epoch"]), 3),
                    "peak_cuda_mem_mb": round(peak_mem_mb, 1),
                    "storage_str": h.get("storage_str", "0 B"),
                })

            ref = MAC_MPS_TABLE2_REF.get(tag, {})
            # Match seed-42 to exact Mac seed-42 when seeds == [42]; otherwise compare to 3-seed mean!
            if seeds == [42] and "s42_final" in ref:
                ref_final = ref["s42_final"]
                ref_best = ref["s42_best"]
                ref_label = "mac_s42"
            else:
                ref_final = ref.get("final_mean")
                ref_best = ref.get("best_mean")
                ref_label = "mac_3seed_mean"

            agg_rows.append({
                "tag": tag,
                "precision": prec,
                "tf32_enabled": prec_meta["tf32_enabled"],
                "seeds": list(seeds),
                "final_mean": round(float(np.mean(finals)), 2),
                "final_std": round(float(np.std(finals, ddof=1)), 2) if len(finals) > 1 else 0.0,
                "best_mean": round(float(np.mean(bests)), 2),
                "best_std": round(float(np.std(bests, ddof=1)), 2) if len(bests) > 1 else 0.0,
                "per_seed_final": [round(x, 2) for x in finals],
                "per_seed_best": [round(x, 2) for x in bests],
                "sec_per_epoch": round(float(np.mean(secs)), 3),
                "peak_cuda_mem_mb": round(float(np.mean(mems)), 1),
                "ref_type": ref_label,
                "mac_ref_final": ref_final,
                "mac_ref_best": ref_best,
                "delta_vs_mac_final_pp": round(float(np.mean(finals)) - float(ref_final), 2) if ref_final is not None else None,
                "delta_vs_mac_best_pp": round(float(np.mean(bests)) - float(ref_best), 2) if ref_best is not None else None,
            })

            summary = {
                "device": gpu_name,
                "torch_version": torch.__version__,
                "allow_tf32": allow_tf32,
                "use_compile": use_compile,
                "cudnn_deterministic": deterministic,
                "teacher_ckpt": resolved_ckpt,
                "seeds": list(seeds),
                "aggregated": agg_rows,
                "per_run": per_run_rows,
            }
            with open(out_path, "w") as f:
                json.dump(summary, f, indent=2)

    print("\n" + "=" * 124)
    print(f"CIFAR-100 TABLE 2 PORT CHECK ({gpu_name}, seeds={seeds}, epochs={epochs}, tf32={allow_tf32})")
    print("=" * 124)
    print(f"{'Method':<22s} {'Prec':<5s} | {'Final%':>11s} {'Best%':>11s} {'MacRef(F)':>10s} {'Delta(F)':>8s} | {'s/ep':>6s} {'VRAM MB':>8s}")
    print("-" * 124)
    for r in agg_rows:
        f_s = f"{r['final_mean']:5.2f}±{r['final_std']:4.2f}" if len(seeds) > 1 else f"{r['final_mean']:6.2f}%"
        b_s = f"{r['best_mean']:5.2f}±{r['best_std']:4.2f}" if len(seeds) > 1 else f"{r['best_mean']:6.2f}%"
        ref_s = f"{r['mac_ref_final']:6.2f}%" if r["mac_ref_final"] is not None else "    n/a"
        del_s = f"{r['delta_vs_mac_final_pp']:+6.2f}" if r["delta_vs_mac_final_pp"] is not None else "    n/a"
        print(
            f"{r['tag']:<22s} {r['precision']:<5s} | "
            f"{f_s:>11s} {b_s:>11s} {ref_s:>10s} {del_s:>8s} | "
            f"{r['sec_per_epoch']:6.2f} {r['peak_cuda_mem_mb']:8.1f}"
        )
    print(f"\nSaved port-check summary to {out_path}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="CIFAR-100 Table 2 CUDA FP32/BF16 Port Verification")
    p.add_argument("--work-dir", default="results/cuda_port_check")
    p.add_argument("--preset", default="smoke", choices=list(PRESETS.keys()))
    p.add_argument("--methods", nargs="+", default=None, help="Override preset with explicit method tags")
    p.add_argument("--compare-bf16", action="store_true", help="Run BOTH strict FP32 and BF16 to test the bfloat16 baseline offset hypothesis")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="Seeds to run (default: 42 123 456 for matched 3-seed comparison)")
    p.add_argument("--epochs", type=int, default=240)
    p.add_argument("--teacher-ckpt", default=None, help="Path to uploaded Mac teacher_resnet56_s42.pth (recommended)")
    p.add_argument("--train-teacher", action="store_true", help="Explicitly allow training a fresh FP32 teacher if --teacher-ckpt is absent")
    p.add_argument("--allow-tf32", action="store_true", help="Allow TF32 during FP32 mode (default: disabled for strict IEEE FP32)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    p.add_argument("--deterministic", action="store_true", help="Force cuDNN deterministic mode (slower)")
    args = p.parse_args()

    methods = args.methods if args.methods else PRESETS[args.preset]
    precisions = ["fp32", "bf16"] if args.compare_bf16 else ["fp32"]
    run_port_check(
        work_dir=args.work_dir,
        methods=methods,
        precisions=precisions,
        seeds=args.seeds,
        epochs=args.epochs,
        teacher_ckpt=args.teacher_ckpt,
        train_teacher=args.train_teacher,
        allow_tf32=args.allow_tf32,
        use_compile=args.compile,
        deterministic=args.deterministic,
    )


if __name__ == "__main__":
    main()
