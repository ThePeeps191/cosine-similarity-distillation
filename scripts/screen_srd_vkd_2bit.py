"""100% Leak-Free 45k-Teacher Breakthrough Screening Suite (Zero Test Peeking, Zero Val-Teacher Leakage).

Implements a rigorous multi-stage screening protocol (with config-hash validation, fixed sketch_seed=0
during paired screening, and per-example validation predictions for paired McNemar/bootstrap testing):

  Stage 1 (`exp1_norm_obj`)    : Isolates norm-preserving `center_std` vs `center_l2`, BN-MSE vs
                                 orth_cos vs BN-MSE-GlobalT vs BN-LogPower4 (AAAI 2024 Eq. 11),
                                 and relational branch redundancy (lam_rel=5 vs 0).
  Stage 2 (`exp2_decay_proj`)  : Tests late-epoch cosine distillation relaxation (via exact
                                 mid-training trajectory branching) + projector flexibility
                                 (matrix_exp vs unconstrained linear vs training-only MLP).
  Stage 3 (`exp3_residual_sem`): Tests Class-Conditional Residual 2-Bit Quantization (r=60,
                                 15.12 B/img, bypassing Neural Collapse) + residual boost (gamma=1.5)
                                 + optional INT8 classifier readout NCKD (15.25 B/img, < 16 B/img)
                                 + mandatory controls (Centroid-Only & Within-Class Residual-Shuffle).
  Stage 4 (`exp4_multistage`)  : Tests complementary L2 (r_l2=32, 8 B/img) + L3 (16 B/img) = 24 B/img
                                 (both pure label-free and supervised class-residual tiers).
  Stage 5 (`crd240_confirm`)   : Confirms top finalists + online DKD/KD/DIST baselines directly on the
                                 exact 240-ep CRD schedule (BS=64, lr=0.05) with the leak-free 45k teacher
                                 AND runs exact Epoch-150 trajectory branching for late-epoch relaxation.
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
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from simhash_csd.config import Config
from simhash_csd.data import get_fast_cifar100_loaders
from simhash_csd.models import get_model
from simhash_csd.trainer import evaluate_model, prepare_teacher_cache, train_student
from simhash_csd.utils import empty_cache, set_seed, sync_device


def _cfg_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def ensure_leakfree_45k_teacher(
    cfg: Config, save_path: str, teacher_arch: str = "resnet56", epochs: int = 200, seed: int = 42,
) -> str:
    """Train a 45k-only teacher saved strictly at the FINAL epoch (zero val/test peeking)."""
    if os.path.exists(save_path):
        print(f"[SKIP Teacher45k] Using existing leak-free 45k teacher: {save_path}", flush=True)
        return save_path

    if torch.cuda.is_available() and not cfg.use_amp:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    set_seed(seed)
    device = cfg.device
    train_loader, val_loader, _ = get_fast_cifar100_loaders(
        cfg, return_index=False, val_fraction=0.1, split_seed=0, batch_size=128,
    )
    model = get_model(teacher_arch, num_classes=cfg.num_classes).to(device)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0)

    t0 = time.time()
    val_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        if ep == 1 or ep % 50 == 0 or ep == epochs:
            _, val_acc = evaluate_model(model, val_loader, device, tta=False)
            print(f"[Teacher45k {teacher_arch}] Ep {ep:3d}/{epochs} | 5k Val {val_acc:.2f}% | {(time.time()-t0)/60:.1f}m", flush=True)

    sync_device(device)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(state, save_path)
    meta_path = save_path.replace(".pth", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "teacher_arch": teacher_arch, "epochs": epochs, "seed": seed,
                "final_5k_val_acc": round(val_acc, 2), "val_split_seed": 0, "train_n": train_loader.n,
            },
            f, indent=2,
        )
    print(f"[Teacher45k DONE] Saved FINAL-epoch 45k teacher (5k Val={val_acc:.2f}%) -> {save_path}", flush=True)
    del model
    empty_cache(device)
    return save_path


def get_stage_candidates(stage: str, schedule: str) -> list[tuple[str, dict[str, Any]]]:
    base = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, use_pca_rand_orth=True, tau_rel=0.15)
    orth = dict(bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0)
    bn_std = {**base, **orth, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw"}

    if schedule == "crd240":
        d_start, d_end = 150, 210
    else:
        d_start, d_end = 62, 88

    if stage == "exp1_norm_obj":
        return [
            ("lf_ce", dict(method="baseline")),
            ("lf_2bit_l2_cos_l10", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}),
            ("lf_2bit_l2_cos_l15", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 15.0}),
            # Crucial Astra Arm D: isolates BN-MSE objective from center_std magnitude preservation!
            ("lf_2bit_l2_bn_l4", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
            # Astra Arm E: center_std + raw + BN-MSE (preserves magnitude!)
            ("lf_2bit_std_bn_l4", {**bn_std, "r": 64, "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
            ("lf_2bit_std_bn_l2", {**bn_std, "r": 64, "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 2.0}),
            # Astra Arm F: relational redundancy test (lam_rel=0)
            ("lf_2bit_std_bn_pt4", {**bn_std, "r": 64, "lam_rel": 0.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
            # Global target stats (eliminates minibatch target BN noise)
            ("lf_2bit_std_bnglob_l4", {**bn_std, "r": 64, "lam_rel": 5.0, "bussgang_mode": "bn_mse_global_t", "lam_bussgang": 4.0}),
            # Astra Arm G: AAAI 2024 Eq. 11 fourth-power log loss
            ("lf_2bit_std_logp4_l1", {**bn_std, "r": 64, "lam_rel": 5.0, "bussgang_mode": "bn_logpower4", "lam_bussgang": 1.0}),
            # FP16 ceiling under exact BN-MSE objective
            ("lf_fp16_std_bn_l4", {**base, **orth, "r": 64, "quant": "fp16", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
        ]

    if stage == "exp2_decay_proj":
        cos_l2 = {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}
        cos_std_norm = {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "lam_rel": 5.0, "bussgang_mode": "orth_cos_norm", "lam_bussgang": 10.0}
        return [
            # Decoupled directional orth_cos + scale-invariant per-sample norm correlation (0 extra bytes!)
            ("lf_2bit_std_cosnorm_l10", cos_std_norm),
            # FP16 orth_cos ceiling anchor on leak-free 45k teacher
            ("lf_fp16_l2_cos_l10", {**cos_l2, "quant": "fp16"}),
            # Online DKD beta=2 anchor on leak-free 45k teacher
            ("lf_dkd_b2", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=2.0)),
            # Late-epoch relaxation on winning orth_cos (decay both vs decay pt only)
            ("lf_2bit_cos_l10_decboth", {**cos_l2, "distill_decay_start": d_start, "distill_decay_end": d_end, "distill_pt_min": 0.15, "distill_rel_min": 0.2}),
            ("lf_2bit_cos_l10_decpt", {**cos_l2, "distill_decay_start": d_start, "distill_decay_end": d_end, "distill_pt_min": 0.15, "distill_rel_min": 1.0}),
            # Training-only MLP projector under winning orth_cos
            ("lf_2bit_cos_l10_mlp", {**cos_l2, "bussgang_proj_type": "mlp"}),
        ]

    if stage == "exp3_residual_sem":
        cos_std = {**base, **orth, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}
        return [
            # Rank-matched global 2-bit r=60 baseline (15.00 B/img) under winning orth_cos
            ("lf_res_r60_glob", {**cos_std, "r": 60}),
            # Class-conditional residual 2-bit r=60, gamma=1.0 (15.12 B/img)
            ("lf_res_r60_g10", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": 1.0}),
            # Class-conditional residual 2-bit r=60, gamma=1.5 (boosts within-class dark knowledge, 15.12 B/img)
            ("lf_res_r60_g15", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": 1.5}),
            # Class-conditional residual + decoupled norm correlation (15.12 B/img)
            ("lf_res_r60_g10_norm", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos_norm"}),
            # Class-conditional residual + INT8 readout semantic NCKD (15.25 B/img, STILL < 16 B/img!)
            ("lf_res_r60_sem05", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": 1.0, "lam_sem_nckd": 0.5, "sem_nckd_temp": 4.0}),
            ("lf_res_r60_sem10", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": 1.0, "lam_sem_nckd": 1.0, "sem_nckd_temp": 4.0}),
            ("lf_res_r60_sem20", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": 1.0, "lam_sem_nckd": 2.0, "sem_nckd_temp": 4.0}),
            # Variance-calibrated (closed-form 4-byte gamma*) Class-Residual (15.12-15.25 B/img)
            ("lf_res_r60_auto", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": "auto"}),
            ("lf_res_r60_auto_sem10", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_boost": "auto", "lam_sem_nckd": 1.0, "sem_nckd_temp": 4.0}),
            # Unified 15.25 B/img: Logit-Standardized Z-KD (Sun et al., CVPR 2024: T=2, w=9) — immune to teacher overconfidence & quantization shrinkage!
            ("lf_uni_zkd_only", {**cos_std, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_uni_dual_zkd", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_uni_dual_zdkd", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "zdkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 2.0}),
            # Mandatory scientific controls!
            ("lf_res_r60_ctrl_centroid", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_control": "centroid_only"}),
            ("lf_res_r60_ctrl_shuf", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_control": "shuffle_residual"}),
            ("lf_res_r60_sem10_ctrl_shuf", {**cos_std, "r": 60, "residual_mode": "class_residual", "residual_control": "shuffle_residual", "residual_boost": "auto", "lam_sem_nckd": 1.0, "sem_nckd_temp": 4.0}),
        ]

    if stage == "exp4_multistage":
        cos_l2 = {**base, **orth, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}
        cos_std = {**base, **orth, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}
        return [
            # Pure label-free multi-stage: L3 r=64 (16 B) + L2 r_l2=32 (8 B) = 24 B/img (L2 pointwise only!)
            ("lf_ms_l3r64_l2r32", {**cos_l2, "r": 64, "r_l2": 32, "use_multi_layer": True, "bussgang_multi_layer": True, "l2_weight": 0.35, "l2_rel_weight": 0.0}),
            # Pure label-free multi-stage with L2 relational + pointwise
            ("lf_ms_l3r64_l2r32_both", {**cos_l2, "r": 64, "r_l2": 32, "use_multi_layer": True, "bussgang_multi_layer": True, "l2_weight": 0.35, "l2_rel_weight": 0.35}),
            # Combined breakthrough: Class-Residual L3 r=60 + Readout NCKD + L2 r_l2=32 (23.25 B/img)
            ("lf_ms_res60_sem10_l2r32", {**cos_std, "r": 60, "r_l2": 32, "use_multi_layer": True, "bussgang_multi_layer": True, "l2_weight": 0.35, "l2_rel_weight": 0.0, "residual_mode": "class_residual", "lam_sem_nckd": 1.0, "sem_nckd_temp": 4.0}),
            # Combined + late relaxation
            ("lf_ms_res60_sem10_l2r32_dec", {**cos_std, "r": 60, "r_l2": 32, "use_multi_layer": True, "bussgang_multi_layer": True, "l2_weight": 0.35, "l2_rel_weight": 0.0, "residual_mode": "class_residual", "lam_sem_nckd": 1.0, "sem_nckd_temp": 4.0, "distill_decay_start": d_start, "distill_decay_end": d_end, "distill_pt_min": 0.15, "distill_rel_min": 0.2, "distill_sem_min": 0.25}),
        ]

    if stage == "exp5_unified_readout":
        cos_std = {**base, **orth, "r": 60, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "bussgang_mode": "orth_cos"}
        return [
            # Unified 15.25 B/img (<16 B/img): Readout-DKD(1,2) ONLY (zero feature loss -> isolates readout vs live DKD!)
            ("lf_uni_dkd_only", {**cos_std, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 2.0, "sem_nckd_temp": 4.0}),
            # Unified 15.25 B/img: Balanced Feature Dual (rel=2.5, pt=5.0) + Readout-DKD(1,2)
            ("lf_uni_dual_dkd_bal", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 2.0, "sem_nckd_temp": 4.0}),
            # Unified 15.25 B/img: Full Feature Dual (rel=5.0, pt=10.0) + Readout-DKD(1,2)
            ("lf_uni_dual_dkd_full", {**cos_std, "lam_rel": 5.0, "lam_bussgang": 10.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 2.0, "sem_nckd_temp": 4.0}),
            # Unified 15.25 B/img: Balanced Feature Dual + Readout-KD (Hinton KL, T=4)
            ("lf_uni_dual_kd", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "kd", "sem_nckd_temp": 4.0}),
            # Unified 15.25 B/img: Balanced Feature Dual + Readout-DIST (1,1, T=4)
            ("lf_uni_dual_dist", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dist", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 1.0, "sem_nckd_temp": 4.0}),
            # Unified + late-epoch relaxation (Ep 62->88 fast100; Ep 150->210 crd240)
            ("lf_uni_dual_dkd_bal_dec", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 2.0, "sem_nckd_temp": 4.0, "distill_decay_start": d_start, "distill_decay_end": d_end, "distill_pt_min": 0.2, "distill_rel_min": 0.2, "distill_sem_min": 0.5}),
            # Unified 15.25 B/img: Logit-Standardized Z-KD (Sun et al., CVPR 2024: T=2, w=9) — immune to teacher overconfidence & quantization shrinkage!
            ("lf_uni_zkd_only", {**cos_std, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_uni_dual_zkd", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_uni_dual_zdkd", {**cos_std, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "zdkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 2.0}),
            # Mandatory scientific controls!
            ("lf_uni_ctrl_centroid_dkd", {**cos_std, "residual_control": "centroid_only", "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 2.0, "sem_nckd_temp": 4.0}),
            ("lf_uni_ctrl_shuf_dkd", {**cos_std, "residual_control": "shuffle_residual", "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 2.0, "sem_nckd_temp": 4.0}),
        ]

    if stage == "exp6_r32x4_decisive":
        # Decisive R32x4 -> R8x4 experiment (85.5% between-class energy -> 6.9x distortion leverage!)
        # Matched feature weights (lam_rel=2.5, lam_pt=5.0) across A/B/C for exact causal comparison;
        # official R32x4 DKD uses alpha=1.0, beta=8.0, T=4.0.
        # Uses gamma=1.0 primary (outperformed gamma*=1.09 on both R56 seeds) + auto ablation.
        glob_l2 = {**base, **orth, "r": 128, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "bussgang_mode": "orth_cos"}
        res_g10 = {**base, **orth, "r": 124, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        return [
            ("lf_r8x4_ce", dict(method="baseline")),
            # Arm A: Global 2-bit r=128 Dual (32 B/img, incumbent — matched weights and standard weights)
            ("lf_r8x4_glob_r128_m", {**glob_l2, "lam_rel": 2.5, "lam_bussgang": 5.0}),
            ("lf_r8x4_glob_r128_std", {**glob_l2, "lam_rel": 5.0, "lam_bussgang": 10.0}),
            # Arm B: Class-Residual r=124 Dual feature-only (31.25 B/img, codec improvement)
            ("lf_r8x4_res_r124_g10", {**res_g10, "lam_rel": 2.5, "lam_bussgang": 5.0}),
            # Arm C: Class-Residual r=124 Dual + Readout DKD(1,8) (31.51 B/img, UNIFIED!)
            ("lf_r8x4_uni_r124_dkd8", {**res_g10, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            # Arm C-auto: Variance-calibrated gamma* ablation on R32x4
            ("lf_r8x4_uni_r124_dkd8_auto", {**res_g10, "residual_boost": "auto", "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            # Arm D: Readout DKD(1,8) ONLY (31.51 B/img, CE training speed — tests necessity of feature losses!)
            ("lf_r8x4_readout_dkd8_only", {**res_g10, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            # Arm E: Matched Live Online DKD beta=8 reference (28.4 MB teacher)
            ("lf_r8x4_online_dkd8", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0)),
            # Arm C-zkd: Calibrated/g10 Class-Residual r=124 Dual + Logit-Standardized Z-KD (Sun et al., CVPR 2024: T=2, w=9)
            ("lf_r8x4_uni_r124_zkd", {**res_g10, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_r8x4_readout_zkd_only", {**res_g10, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_r8x4_online_zkd", dict(method="zkd_online", kd_alpha=9.0, kd_temp=2.0)),
            # Arm D-glob / D-ctrl: Readout-only ablation ladder isolating class-residual vs global vs centroid vs shuffled!
            ("lf_r8x4_readout_glob_dkd8", {**base, **orth, "r": 128, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            ("lf_r8x4_ctrl_centroid_dkd8_ro", {**res_g10, "residual_control": "centroid_only", "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            ("lf_r8x4_ctrl_shuf_dkd8_ro", {**res_g10, "residual_control": "shuffle_residual", "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            # Arm F: Mandatory controls for Arm C (Centroid-only & Shuffled-residual!)
            ("lf_r8x4_ctrl_centroid_dkd8", {**res_g10, "residual_control": "centroid_only", "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
            ("lf_r8x4_ctrl_shuf_dkd8", {**res_g10, "residual_control": "shuffle_residual", "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}),
        ]

    if stage == "exp7_r56_crd240_breakthrough":
        # Leak-free 45k R56 -> R20 exact CRD240 breakthrough test: Z-score Logit Standardization (Sun et al., CVPR 2024)
        # on 15.25 B/img Class-Residual Readout (eliminates R56 z_std=3.79 overconfidence & quantization shrinkage!)
        glob_l2 = {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "bussgang_mode": "orth_cos"}
        res_g10 = {**base, **orth, "r": 60, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        return [
            ("lf_r20_ce", dict(method="baseline")),
            ("lf_r20_glob_2bit_l10", {**glob_l2, "lam_rel": 5.0, "lam_bussgang": 10.0}),
            # 15.25 B/img Readout-Only Z-KD (T=2, w=9) & Z-DKD (T=2, a=1, b=8) — CE training speed!
            ("lf_r20_readout_zkd", {**res_g10, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_r20_readout_zdkd8", {**res_g10, "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "zdkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 2.0}),
            # 15.25 B/img Unified Feature Dual + Readout Z-KD & Z-DKD!
            ("lf_r20_uni_dual_zkd", {**res_g10, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_r20_uni_dual_zdkd8", {**res_g10, "lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "zdkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 2.0}),
            # Live Online Z-KD (T=2, w=9) & Online DKD(1,2) references
            ("lf_r20_online_zkd", dict(method="zkd_online", kd_alpha=9.0, kd_temp=2.0)),
            ("lf_r20_online_dkd2", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=2.0)),
            # Mandatory controls: Global 2-bit Readout Z-KD, Centroid-Only, Within-Class Shuffled!
            ("lf_r20_readout_glob_zkd", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_r20_ctrl_centroid_zkd", {**res_g10, "residual_control": "centroid_only", "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
            ("lf_r20_ctrl_shuf_zkd", {**res_g10, "residual_control": "shuffle_residual", "lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}),
        ]

    if stage == "p0_killtests_r56":
        # Mandatory P0 ICML mechanism kill-tests on leak-free 45k R56 -> R20 (Z-KD T=2, w=9, budget 15.28 B/img)
        res_g10 = {**base, **orth, "r": 60, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        zkd_ro = {"lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}
        return [
            # 1. Centroid-only readout (0.28 B/img) & exact FP16 class-mean logits (0.40 B/img)
            ("p0_r20_ctrl_centroid_zkd", {**res_g10, **zkd_ro, "residual_control": "centroid_only"}),
            ("p0_r20_classmean_zkd", dict(method="offline_class_kd", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)),
            # 2. Within-class shuffled residual readout (15.28 B/img)
            ("p0_r20_ctrl_shuf_zkd", {**res_g10, **zkd_ro, "residual_control": "shuffle_residual"}),
            # 3. Matched-rank r=60 Global 2-bit readout (15.16 B/img)
            ("p0_r20_readout_glob_r60_zkd", {**base, **orth, "r": 60, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **zkd_ro}),
            # 4. Iso-byte Sparse Top-6 INT8 logits (16.0 B/img, slightly generous to sparse)
            ("p0_r20_sparse6_zkd", dict(method="offline_sparse_kd", top_m=6, offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)),
            # 5. Exact-budget Mixed-Bit Class-Residual Logit PCA (<= 15.28 B/img)
            ("p0_r20_mixed_logit_zkd", dict(method="offline_mixed_logit", r=60, quant="2bit_lloyd", residual_mode="class_residual", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)),
            # 6. Offline FP16 cached logits oracle (200 B/img)
            ("p0_r20_fp16_logits_zkd", dict(method="offline_zkd_oracle", quant="fp16", kd_temp=2.0, kd_alpha=9.0)),
            # 7. Live Online Z-KD with exact warmup parity
            ("p0_r20_online_zkd_warm", dict(method="zkd_online", kd_temp=2.0, kd_alpha=9.0)),
        ]

    if stage == "p0_r56_unified_dissect":
        # Immediate follow-up dissection triggered by U (70.78%) > M (69.90%) on R56 -> R20 (Astra #4 Sec. 1.5!)
        res_g10 = {**base, **orth, "r": 60, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        uni_zkd = {"lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}
        return [
            # 1. Mixed-Bit Logits + relational Gram loss on reconstructed logits (M+Rel)
            ("p0_r20_mixed_rel_zkd", dict(method="offline_mixed_logit", r=60, quant="2bit_lloyd", residual_mode="class_residual", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0, lam_rel=2.5, tau_rel=0.15)),
            # 2. U with ONLY feature targets shuffled within class (predictive logits intact!)
            ("p0_r20_uni_shuf_feat", {**res_g10, **uni_zkd, "residual_control": "shuffle_feat_only"}),
            # 3. U with ONLY predictive readout residuals shuffled within class (feature targets intact!)
            ("p0_r20_uni_shuf_pred", {**res_g10, **uni_zkd, "residual_control": "shuffle_pred_only"}),
            # 4. Matched-rank r=60 Global Unified (exact same rank, norm, weights as U, no class conditioning!)
            ("p0_r20_glob_r60_uni", {**base, **orth, "r": 60, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "none", "bussgang_mode": "orth_cos", **uni_zkd}),
        ]

    if stage == "p0_killtests_r32x4":
        # Mandatory P0 ICML mechanism kill-tests on leak-free 45k R32x4 -> R8x4 (DKD T=4, a=1, b=8, budget 31.56 B/img)
        res_g10 = {**base, **orth, "r": 124, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        dkd_ro = {"lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}
        return [
            # 1. Centroid-only readout (0.56 B/img) & exact FP16 class-mean logits (0.40 B/img)
            ("p0_r8x4_ctrl_centroid_dkd8", {**res_g10, **dkd_ro, "residual_control": "centroid_only"}),
            ("p0_r8x4_classmean_dkd8", dict(method="offline_class_kd", offline_logit_loss="dkd", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0)),
            # 2. Within-class shuffled residual readout (31.56 B/img)
            ("p0_r8x4_ctrl_shuf_dkd8", {**res_g10, **dkd_ro, "residual_control": "shuffle_residual"}),
            # 3. Matched-rank r=124 Global 2-bit readout (31.32 B/img)
            ("p0_r8x4_readout_glob_r124_dkd8", {**base, **orth, "r": 124, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **dkd_ro}),
            # 4. Iso-byte Sparse Top-14 INT8 logits (32.0 B/img, slightly generous to sparse)
            ("p0_r8x4_sparse14_dkd8", dict(method="offline_sparse_kd", top_m=14, offline_logit_loss="dkd", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0)),
            # 5. Exact-budget Mixed-Bit Class-Residual Logit PCA (<= 31.56 B/img)
            ("p0_r8x4_mixed_logit_dkd8", dict(method="offline_mixed_logit", r=124, quant="2bit_lloyd", residual_mode="class_residual", offline_logit_loss="dkd", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0)),
            # 6. Offline FP16 cached logits oracle (200 B/img)
            ("p0_r8x4_fp16_logits_dkd8", dict(method="offline_dkd_oracle", quant="fp16", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0)),
        ]

    if stage == "crd240_baselines":
        # Leak-free 45k-teacher CRD240 validation calibration for online baselines (KD, DKD, DIST)
        return [
            ("lf_crd_ce", dict(method="baseline")),
            ("lf_crd_dkd_b1", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=1.0)),
            ("lf_crd_dkd_b2", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=2.0)),
            ("lf_crd_dkd_b4", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=4.0)),
            ("lf_crd_kd_a05", dict(method="kd_online", kd_alpha=0.5, kd_temp=4.0)),
            ("lf_crd_kd_a09", dict(method="kd_online", kd_alpha=0.9, kd_temp=4.0)),
            ("lf_crd_dist_b1", dict(method="dist_online", kd_temp=4.0, dist_beta=1.0, dist_gamma=1.0, dist_scale_t2=True)),
            ("lf_crd_dist_b2", dict(method="dist_online", kd_temp=4.0, dist_beta=2.0, dist_gamma=2.0, dist_scale_t2=True)),
        ]

    raise ValueError(f"Unknown stage: {stage}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="exp1_norm_obj", choices=["exp1_norm_obj", "exp2_decay_proj", "exp3_residual_sem", "exp4_multistage", "exp5_unified_readout", "exp6_r32x4_decisive", "exp7_r56_crd240_breakthrough", "p0_killtests_r56", "p0_r56_unified_dissect", "p0_killtests_r32x4", "crd240_baselines"])
    p.add_argument("--schedule", default="fast100", choices=["fast100", "crd240"])
    p.add_argument("--teacher_arch", default="resnet56", choices=["resnet56", "resnet32x4"])
    p.add_argument("--student_arch", default="resnet20", choices=["resnet20", "resnet8x4"])
    p.add_argument("--teacher_epochs", type=int, default=0, help="0 = auto (200 for resnet56, 120 for resnet32x4)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--sketch_seed", type=int, default=0)
    p.add_argument("--only", nargs="+", default=None)
    args = p.parse_args()

    cfg = Config()
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.results_dir = "results"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    t_ep = args.teacher_epochs if args.teacher_epochs > 0 else (120 if args.teacher_arch == "resnet32x4" else 200)
    t_ckpt = os.path.join(cfg.results_dir, f"teacher45k_{args.teacher_arch}_final_s42.pth")
    ensure_leakfree_45k_teacher(cfg, t_ckpt, teacher_arch=args.teacher_arch, epochs=t_ep, seed=42)
    set_seed(42)
    td = prepare_teacher_cache(cfg, teacher_arch=args.teacher_arch, teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)

    if args.schedule == "crd240":
        sched_kw = dict(epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep", warmup_epochs=20)
    else:
        sched_kw = dict(epochs=100, batch_size_override=128, lr_override=0.1, lr_schedule="cosine", warmup_epochs=10)

    cands = get_stage_candidates(args.stage, args.schedule)
    if args.only:
        allowed = set(args.only)
        cands = [(t, kw) for t, kw in cands if t in allowed]

    out_path = os.path.join(cfg.results_dir, f"summary_leakfree45k_{args.teacher_arch}_{args.schedule}.json")
    summary: dict[str, Any] = {
        "schedule": args.schedule, "teacher_arch": args.teacher_arch, "student_arch": args.student_arch,
        "teacher_ckpt": t_ckpt, "sketch_seed": args.sketch_seed, "candidates": {},
    }
    if os.path.exists(out_path):
        summary["candidates"].update(json.load(open(out_path)).get("candidates", {}))

    for tag, kw in cands:
        full_tag = f"{tag}_{args.schedule}"
        chash = _cfg_hash({"teacher_ckpt": t_ckpt, "sketch_seed": args.sketch_seed, "sched": sched_kw, "kw": kw})
        runs = []
        for s in args.seeds:
            hp = os.path.join(cfg.results_dir, f"{full_tag}_{args.student_arch}_s{s}_e{sched_kw['epochs']}_history.json")
            if os.path.exists(hp):
                h = json.load(open(hp))
                if h.get("val_only") and h.get("best_test_acc") is None and h.get("screen_cfg_hash") == chash:
                    print(f"[SKIP] {full_tag} s{s} | Val Last={h['last_val_acc']:.2f}% (Best {h['best_val_acc']:.2f}%)", flush=True)
                    runs.append(h)
                    continue
            h = train_student(
                config=cfg, student_arch=args.student_arch, teacher_arch=args.teacher_arch, teacher_ckpt=t_ckpt,
                teacher_data=td, seed=s, sketch_seed=args.sketch_seed, val_fraction=0.1, val_split_seed=0,
                tag=full_tag, save_ckpt=False, save_eval_preds=True, **sched_kw, **kw,
            )
            h["screen_cfg_hash"] = chash
            with open(hp, "w") as f:
                json.dump(h, f, indent=2)
            runs.append(h)

        lasts = [float(r["last_val_acc"]) for r in runs]
        bests = [float(r["best_val_acc"]) for r in runs]
        tr_lasts = [float(r["train_acc"][-1]) for r in runs]
        fp_lasts = [float(r["fp_alignment"][-1]) for r in runs]
        nc_lasts = [float(r["norm_corr"][-1]) for r in runs] if "norm_corr" in runs[0] else [0.0]
        summary["candidates"][tag] = {
            "stage": args.stage,
            "cfg_hash": chash,
            "n_seeds": len(runs),
            "val_last_mean": round(float(np.mean(lasts)), 2),
            "val_last_std": round(float(np.std(lasts, ddof=1)), 2) if len(lasts) > 1 else 0.0,
            "val_best_mean": round(float(np.mean(bests)), 2),
            "train_last_mean": round(float(np.mean(tr_lasts)), 2),
            "fp_align_last": round(float(np.mean(fp_lasts)), 3),
            "norm_corr_last": round(float(np.mean(nc_lasts)), 3),
            "per_seed_val_last": [round(x, 2) for x in lasts],
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "=" * 112)
    print(f"100% LEAK-FREE 45K-TEACHER VAL SUMMARY ({args.teacher_arch}->{args.student_arch}, {args.schedule})")
    print("=" * 112)
    for tag, st in sorted(summary["candidates"].items(), key=lambda kv: kv[1]["val_last_mean"], reverse=True):
        print(
            f"  {tag:<30s} | Val Last {st['val_last_mean']:5.2f}±{st['val_last_std']:.2f}% | "
            f"Best {st['val_best_mean']:5.2f}% | Tr {st['train_last_mean']:5.2f}% | "
            f"FP {st['fp_align_last']:.3f} | NC {st['norm_corr_last']:.3f} | {st['storage_str']:>9s}"
        )


if __name__ == "__main__":
    main()
