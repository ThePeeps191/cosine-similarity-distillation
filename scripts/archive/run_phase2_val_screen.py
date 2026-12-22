"""Phase 2 Strict 45k/5k Validation Screening (ZERO test peeking).

Screens principled method upgrades and symmetrically tuned baselines on the exact same
45k train / 5k stratified validation split of CIFAR-100 (val_split_seed=0, 100 ep,
BS=128, lr=0.1, Cosine). Enforces strict zero-test-peeking (test_loader is never
evaluated or printed when val_fraction > 0).

Stages:
  - ``core``      : Method upgrades (VkD orth + wd=0, 2-bit global Lloyd-Max at 8B & 16B,
                    unnormalized centered L2, 1-byte per-sample norm, LayerNorm Smooth-L1,
                    multi-stage l2+l3, soft spectral whitening)
  - ``baselines`` : Fair non-strawman baselines (Wang et al. TPAMI LSH-BCE, 2-bit PCA
                    pointwise-only, FP16 PCA r=32/64, true Tung & Mori SP, class-mean
                    control, and symmetric 5k val check of KD / DKD / DIST)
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

import numpy as np
import torch

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache, train_student
from simhash_csd.utils import set_seed


def _run_val_if_missing(
    cfg: Config,
    teacher_data: dict[str, Any],
    tag: str,
    seed: int,
    epochs: int = 100,
    **kwargs: Any,
) -> dict[str, Any]:
    hist_path = os.path.join(cfg.results_dir, f"{tag}_resnet20_s{seed}_e{epochs}_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            h = json.load(f)
        if h.get("val_only") and h.get("best_test_acc") is None:
            print(
                f"[SKIP VAL] {tag} s{seed} | Val Last={h['last_val_acc']:.2f}% (Best {h['best_val_acc']:.2f}%) | {h['storage_str']}",
                flush=True,
            )
            return h
    return train_student(
        config=cfg,
        student_arch="resnet20",
        teacher_arch="resnet56",
        teacher_ckpt="results/teacher_resnet56_s42.pth",
        teacher_data=teacher_data,
        epochs=epochs,
        seed=seed,
        val_fraction=0.1,
        val_split_seed=0,
        tag=tag,
        save_ckpt=False,
        **kwargs,
    )


def _summarize(runs: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    lasts = [float(r["last_val_acc"]) for r in runs]
    bests = [float(r["best_val_acc"]) for r in runs]
    return {
        "n_seeds": len(runs),
        "val_last_mean": round(float(np.mean(lasts)), 2),
        "val_last_std": round(float(np.std(lasts, ddof=1)), 2) if len(lasts) > 1 else 0.0,
        "val_best_mean": round(float(np.mean(bests)), 2),
        "val_best_std": round(float(np.std(bests, ddof=1)), 2) if len(bests) > 1 else 0.0,
        "per_seed_val_last": [round(x, 2) for x in lasts],
        "per_seed_val_best": [round(x, 2) for x in bests],
        "storage_bytes": int(runs[0]["storage_bytes"]),
        "storage_str": runs[0]["storage_str"],
        "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        "spec": spec,
    }


def get_core_specs() -> list[tuple[str, dict[str, Any]]]:
    base_rel = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, tau_rel=0.15, warmup_epochs=10)
    return [
        # References
        ("p2v_ce", dict(method="baseline")),
        ("p2v_1bit_r64_rel", {**base_rel, "r": 64, "quant": "1bit", "lam_rel": 5.0}),
        ("p2v_1bit_r64_dual_old", {
            **base_rel, "r": 64, "quant": "1bit", "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
        }),
        # Axis 1: VkD-style exact orthogonal (matrix_exp) + wd=0 on 1-bit r=64 (8 B/img)
        ("p2v_1bit_r64_vkd_cos", {
            **base_rel, "r": 64, "quant": "1bit", "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 1a-l10: Matched lam_bp=10 on 1-bit r=64 (8 B/img) for 100% fair iso-byte vs 2-bit r=32 l10
        ("p2v_1bit_r64_vkd_l10", {
            **base_rel, "r": 64, "quant": "1bit", "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 10.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 1b: Iso-byte 16 B/img 1-bit challenger (r=128, VkD matrix_exp + wd=0.0, exact iso-byte w/ 2-bit r=64!)
        ("p2v_1bit_r128_vkd_cos", {
            **base_rel, "r": 128, "quant": "1bit", "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2a: Iso-byte 8 B/img 2-bit Global Lloyd-Max (r=32, PCA+RandOrth, 0 per-row scale bytes!)
        ("p2v_2bit_r32_cos", {
            **base_rel, "r": 32, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2b: 16 B/img 2-bit Global Lloyd-Max (r=64, 100% R56 variance, iso-byte w/ 1-bit r=128!)
        ("p2v_2bit_r64_cos", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2b-fast: Soft Stiefel + wd=0.0 on 2-bit r=64 (tests exact matrix_exp vs soft Stiefel at 0 speed penalty)
        ("p2v_2bit_r64_soft_wd0", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "bussgang_orth_param": "soft", "proj_weight_decay": 0.0,
        }),
        # Axis 2b-strong: Stronger pointwise weight (lam_bp=10.0) on clean 2-bit r=64 targets
        ("p2v_2bit_r64_l10", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 10.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2b-stronger: Check if lam_bp=15.0 improves further or saturates
        ("p2v_2bit_r64_l15", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Round 3: Push ceiling higher on 5k val (stronger weights + Zero-Byte Prototype Dark Knowledge!)
        ("p2v_2bit_r64_l20", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 20.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        ("p2v_2bit_r64_r10_l15", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 10.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        ("p2v_2bit_r64_proto_dist", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 16.0, "proto_gram_weight": 0.0,
        }),
        ("p2v_2bit_r64_proto_dkd", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 0.0, "proto_gram_weight": 0.0,
            "proto_dkd_alpha": 1.0, "proto_dkd_beta": 2.0,
        }),
        ("p2v_2bit_r64_proto_kl", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 1.0, "proto_dist_weight": 0.0, "proto_gram_weight": 0.0,
        }),
        # Round 3b (Astra Checkpoint 1 recommendations):
        # 1) Pure non-target prototype dark knowledge (alpha=0, beta=2, since CE handles target class)
        ("p2v_2bit_r64_proto_nckd", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.20, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 0.0, "proto_gram_weight": 0.0,
            "proto_dkd_alpha": 0.0, "proto_dkd_beta": 2.0,
        }),
        # 2) Matched unconstrained linear cosine projector at lam_bp=15 (isolates Stiefel matrix_exp!)
        ("p2v_2bit_r64_unconstrained_l15", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "linear_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "soft", "proj_weight_decay": 0.0,
        }),
        # 3) Iso-byte 16 B/img 1-bit r=128 at lam_bp=10 & 15 (fair equal-budget 1-bit vs 2-bit r=64!)
        ("p2v_1bit_r128_vkd_l10", {
            **base_rel, "r": 128, "quant": "1bit", "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 10.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        ("p2v_1bit_r128_vkd_l15", {
            **base_rel, "r": 128, "quant": "1bit", "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # 4) Iso-byte 8 B/img 2-bit r=32 at lam_bp=15
        ("p2v_2bit_r32_l15", {
            **base_rel, "r": 32, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2b-pt-l10: Matched Pointwise-Only ablation at lam_bp=10.0
        ("p2v_2bit_r64_pt_l10", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 0.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 10.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2b-pt-l15: Matched Pointwise-Only ablation at lam_bp=15.0
        ("p2v_2bit_r64_pt_l15", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 0.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2a-l10: Iso-byte 8 B/img 2-bit r=32 with lam_bp=10.0
        ("p2v_2bit_r32_l10", {
            **base_rel, "r": 32, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 10.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Matched FP16 PCA r=64 Dual ceilings at lam_bp=10.0 and lam_bp=15.0
        ("p2v_fp16_pca_r64_l10", {
            **base_rel, "r": 64, "quant": "fp16", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 10.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        ("p2v_fp16_pca_r64_l15", {
            **base_rel, "r": 64, "quant": "fp16", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 15.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2b-rel: Relational-only ablation on 2-bit r=64 (isolates relational vs pointwise branch)
        ("p2v_2bit_r64_rel_only", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "none", "lam_bussgang": 0.0,
        }),
        # Axis 2c: 2-bit r=64 + VkD unnormalized centered student + L2 matching on continuous 2-bit targets
        ("p2v_2bit_r64_l2_unnorm", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_l2_raw", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
            "student_bg_norm": "center_unnorm",
        }),
        # Axis 2d: 2-bit r=64 + 1-byte per-sample teacher L2 norm (17 B/img) restoring sample confidence!
        ("p2v_2bit_r64_norm1b", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_l2_raw", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
            "student_bg_norm": "center_unnorm", "save_norm_uint8": True,
        }),
        # Axis 2e: VkD LayerNorm + Smooth-L1 on 2-bit r=64 (16 B/img)
        ("p2v_2bit_r64_ln_sl1", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "feat_norm_mode": "layer_norm", "student_bg_norm": "layer_norm",
            "bussgang_mode": "orth_smooth_l1", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 2f: Soft spectral whitening (beta=0.25) + 2-bit r=64
        ("p2v_2bit_r64_whiten25", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "whiten_beta": 0.25,
            "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Axis 3: Multi-stage l2+l3 2-bit Lloyd-Max (l3 r=64 + l2 r=32 = 24 B/img = 1.17 MB)
        ("p2v_2bit_l2l3_dual", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True,
            "use_multi_layer": True, "bussgang_multi_layer": True, "l2_weight": 0.5,
            "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
    ]


def get_baseline_specs() -> list[tuple[str, dict[str, Any]]]:
    base_rel = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, tau_rel=0.15, warmup_epochs=10)
    return [
        # Offline Wang, Ge & Wu (TPAMI) LSH-BCE on identical 1-bit r=64 sketches
        ("p2v_lsh_bce_t10", {
            **base_rel, "r": 64, "quant": "1bit", "lam_rel": 0.0,
            "bussgang_mode": "orth_bce", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0, "bussgang_bce_temp": 1.0,
        }),
        ("p2v_lsh_bce_t05", {
            **base_rel, "r": 64, "quant": "1bit", "lam_rel": 0.0,
            "bussgang_mode": "orth_bce", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0, "bussgang_bce_temp": 0.5,
        }),
        # Pointwise-only 2-bit PCA r=32 (8 B/img) & r=64 (16 B/img)
        ("p2v_2bit_r32_pt_only", {
            **base_rel, "r": 32, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 0.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        ("p2v_2bit_r64_pt_only", {
            **base_rel, "r": 64, "quant": "2bit_lloyd", "use_pca_rand_orth": True, "lam_rel": 0.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # Offline FP16 PCA r=32 (3.05 MB) and r=64 (6.10 MB) Dual ceilings
        ("p2v_fp16_pca_r32_dual", {
            **base_rel, "r": 32, "quant": "fp16", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        ("p2v_fp16_pca_r64_dual", {
            **base_rel, "r": 64, "quant": "fp16", "use_pca_rand_orth": True, "lam_rel": 5.0,
            "bussgang_mode": "orth_cos", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "bussgang_orth_param": "matrix_exp", "proj_weight_decay": 0.0,
        }),
        # True Tung & Mori (ICCV 2019) SP
        ("p2v_tung_sp", dict(method="tung_sp_online", tung_sp_gamma=3000.0)),
        # Symmetric 5k val hyperparameter check for KD, DKD, DIST
        ("p2v_kd_a05", dict(method="kd_online", kd_alpha=0.5, kd_temp=4.0)),
        ("p2v_kd_a09", dict(method="kd_online", kd_alpha=0.9, kd_temp=4.0)),
        ("p2v_dkd_b2", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=2.0, warmup_epochs=10)),
        ("p2v_dkd_b8", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0, warmup_epochs=10)),
        ("p2v_dist_b1", dict(method="dist_online", kd_temp=4.0, dist_beta=1.0, dist_gamma=1.0, dist_scale_t2=True)),
        ("p2v_dist_b2", dict(method="dist_online", kd_temp=4.0, dist_beta=2.0, dist_gamma=2.0, dist_scale_t2=True)),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 Strict 45k/5k Validation Screening (Zero Test Peeking)")
    p.add_argument("--stage", default="core", choices=["core", "baselines", "all"])
    p.add_argument("--precision", default="bf16", choices=["fp32", "bf16"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--only", nargs="+", default=None, help="Optional subset of tags to run")
    args = p.parse_args()

    cfg = Config()
    cfg.use_compile = False  # Eager is 18-38% faster on Apple M6 MPS
    cfg.use_amp = (args.precision == "bf16") and cfg.device.type in ("cuda", "mps")
    cfg.amp_dtype = torch.bfloat16
    cfg.results_dir = "results"

    set_seed(42)
    td56 = prepare_teacher_cache(
        cfg, teacher_arch="resnet56", teacher_ckpt="results/teacher_resnet56_s42.pth", cache_key_by_ckpt=True,
    )

    specs: list[tuple[str, dict[str, Any]]] = []
    if args.stage in ("core", "all"):
        specs.extend(get_core_specs())
    if args.stage in ("baselines", "all"):
        specs.extend(get_baseline_specs())
    if args.only:
        allowed = set(args.only)
        specs = [(t, kw) for t, kw in specs if t in allowed]

    out_path = os.path.join(cfg.results_dir, f"summary_phase2_val_{args.precision}.json")
    summary: dict[str, Any] = {
        "protocol": f"45k/5k stratified val (split_seed=0), {args.epochs} ep, {args.precision}, eager MPS, ZERO test peeking",
        "precision": args.precision,
        "seeds": args.seeds,
        "candidates": {},
    }
    if os.path.exists(out_path):
        prev = json.load(open(out_path))
        summary["candidates"].update(prev.get("candidates", {}))

    for tag, kw in specs:
        full_tag = f"{tag}_{args.precision}"
        runs = [_run_val_if_missing(cfg, td56, tag=full_tag, seed=s, epochs=args.epochs, **kw) for s in args.seeds]
        summary["candidates"][tag] = _summarize(runs, kw)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "=" * 102)
    print(f"PHASE 2 STRICT 5K VALIDATION SUMMARY ({args.precision}, {args.epochs} ep, seeds={args.seeds})")
    print("=" * 102)
    ranked = sorted(summary["candidates"].items(), key=lambda kv: kv[1]["val_last_mean"], reverse=True)
    for tag, st in ranked:
        print(
            f"  {tag:<26s} | Val Last {st['val_last_mean']:5.2f}±{st['val_last_std']:.2f}% | "
            f"Best {st['val_best_mean']:5.2f}% | {st['storage_str']:>9s} | {st['sec_per_epoch']:5.2f}s/ep"
        )


if __name__ == "__main__":
    main()
