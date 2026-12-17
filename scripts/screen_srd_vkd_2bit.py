"""100% Leak-Free 45k-Teacher Validation Screen for Norm-Preserving 2-Bit BN-Orthogonal Objectives.

Addresses two critical scientific questions simultaneously (zero test peeking, zero val-teacher leakage):
  1. Trains a clean 45k-only ResNet-56 teacher (200 ep, strict FP32, saved strictly at FINAL epoch)
     that NEVER sees the 5,000 stratified validation images (val_split_seed=0) or 10,000 test images.
  2. Screens norm-preserving 2-bit Global Lloyd-Max (feat_norm_mode='center_std', norm_r=0.860 at
     0 extra bytes) paired with differentiable affine-free BatchNorm (SRD AAAI 2024 / VkD CVPR 2024:
     bn_mse, bn_logsum, bn_smooth_l1) and exact matrix_exp orthogonal projection against our spherical
     center_l2 orth_cos recipe and FP16 ceiling.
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


def ensure_leakfree_45k_teacher(cfg: Config, save_path: str, epochs: int = 200, seed: int = 42) -> str:
    """Train a 45k-only ResNet-56 teacher saved strictly at the FINAL epoch (zero val/test peeking)."""
    if os.path.exists(save_path):
        print(f"[SKIP Teacher45k] Using existing leak-free 45k teacher: {save_path}", flush=True)
        return save_path

    set_seed(seed)
    device = cfg.device
    train_loader, val_loader, _ = get_fast_cifar100_loaders(
        cfg, return_index=False, val_fraction=0.1, split_seed=0, batch_size=128,
    )
    model = get_model("resnet56", num_classes=cfg.num_classes).to(device)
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
            print(f"[Teacher45k R56] Ep {ep:3d}/{epochs} | 5k Val {val_acc:.2f}% | {(time.time()-t0)/60:.1f}m", flush=True)

    sync_device(device)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(state, save_path)
    meta_path = save_path.replace(".pth", "_meta.json")
    with open(meta_path, "w") as f:
        json.dump({"epochs": epochs, "seed": seed, "final_5k_val_acc": round(val_acc, 2), "val_split_seed": 0, "train_n": train_loader.n}, f, indent=2)
    print(f"[Teacher45k DONE] Saved FINAL-epoch 45k teacher (5k Val={val_acc:.2f}%) -> {save_path}", flush=True)
    del model
    empty_cache(device)
    return save_path


def get_candidates() -> list[tuple[str, dict[str, Any]]]:
    base = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, use_pca_rand_orth=True, tau_rel=0.15)
    orth = dict(bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0)
    return [
        # Anchors on leak-free 45k teacher
        ("lf_ce", dict(method="baseline")),
        ("lf_2bit_r64_cos_l10", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}),
        ("lf_2bit_r64_cos_l15", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 15.0}),
        ("lf_fp16_r64_cos_l10", {**base, **orth, "r": 64, "quant": "fp16", "lam_rel": 5.0, "bussgang_mode": "orth_cos", "lam_bussgang": 10.0}),
        # Norm-preserving 2-bit center_std + differentiable affine-free BatchNorm (SRD / VkD)
        ("lf_2bit_r64_bn_mse_l2", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 2.0}),
        ("lf_2bit_r64_bn_mse_l4", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
        ("lf_2bit_r64_bn_mse_pt4", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 0.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
        ("lf_2bit_r64_bn_logsum_l1", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_logsum", "lam_bussgang": 1.0}),
        ("lf_2bit_r64_bn_logsum_l2", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_logsum", "lam_bussgang": 2.0}),
        ("lf_2bit_r64_bn_logsum_pt2", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 0.0, "bussgang_mode": "bn_logsum", "lam_bussgang": 2.0}),
        ("lf_2bit_r64_bn_sl1_l4", {**base, **orth, "r": 64, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_smooth_l1", "lam_bussgang": 4.0}),
        # FP16 ceiling for BN-MSE & BN-LogSum
        ("lf_fp16_r64_bn_mse_l4", {**base, **orth, "r": 64, "quant": "fp16", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_mse", "lam_bussgang": 4.0}),
        ("lf_fp16_r64_bn_logsum_l2", {**base, **orth, "r": 64, "quant": "fp16", "feat_norm_mode": "center_std", "student_bg_norm": "raw", "lam_rel": 5.0, "bussgang_mode": "bn_logsum", "lam_bussgang": 2.0}),
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--schedule", default="fast100", choices=["fast100", "crd240"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--only", nargs="+", default=None)
    args = p.parse_args()

    cfg = Config()
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.results_dir = "results"

    t_ckpt = os.path.join(cfg.results_dir, "teacher45k_resnet56_final_s42.pth")
    ensure_leakfree_45k_teacher(cfg, t_ckpt, epochs=200, seed=42)
    set_seed(42)
    td = prepare_teacher_cache(cfg, teacher_arch="resnet56", teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)

    if args.schedule == "crd240":
        sched_kw = dict(epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep", warmup_epochs=20)
    else:
        sched_kw = dict(epochs=100, batch_size_override=128, lr_override=0.1, lr_schedule="cosine", warmup_epochs=10)

    cands = get_candidates()
    if args.only:
        allowed = set(args.only)
        cands = [(t, kw) for t, kw in cands if t in allowed]

    out_path = os.path.join(cfg.results_dir, f"summary_leakfree45k_{args.schedule}.json")
    summary: dict[str, Any] = {"schedule": args.schedule, "teacher_ckpt": t_ckpt, "seeds": args.seeds, "candidates": {}}
    if os.path.exists(out_path):
        summary["candidates"].update(json.load(open(out_path)).get("candidates", {}))

    for tag, kw in cands:
        full_tag = f"{tag}_{args.schedule}"
        runs = []
        for s in args.seeds:
            hp = os.path.join(cfg.results_dir, f"{full_tag}_resnet20_s{s}_e{sched_kw['epochs']}_history.json")
            if os.path.exists(hp):
                h = json.load(open(hp))
                if h.get("val_only") and h.get("best_test_acc") is None:
                    print(f"[SKIP] {full_tag} s{s} | Val Last={h['last_val_acc']:.2f}% (Best {h['best_val_acc']:.2f}%)", flush=True)
                    runs.append(h)
                    continue
            h = train_student(
                config=cfg, student_arch="resnet20", teacher_arch="resnet56", teacher_ckpt=t_ckpt,
                teacher_data=td, seed=s, val_fraction=0.1, val_split_seed=0, tag=full_tag,
                save_ckpt=False, **sched_kw, **kw,
            )
            runs.append(h)
        lasts = [float(r["last_val_acc"]) for r in runs]
        bests = [float(r["best_val_acc"]) for r in runs]
        summary["candidates"][tag] = {
            "n_seeds": len(runs),
            "val_last_mean": round(float(np.mean(lasts)), 2),
            "val_last_std": round(float(np.std(lasts, ddof=1)), 2) if len(lasts) > 1 else 0.0,
            "val_best_mean": round(float(np.mean(bests)), 2),
            "per_seed_val_last": [round(x, 2) for x in lasts],
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "=" * 96)
    print(f"100% LEAK-FREE 45K-TEACHER VAL SUMMARY ({args.schedule}, seeds={args.seeds})")
    print("=" * 96)
    for tag, st in sorted(summary["candidates"].items(), key=lambda kv: kv[1]["val_last_mean"], reverse=True):
        print(f"  {tag:<28s} | Val Last {st['val_last_mean']:5.2f}±{st['val_last_std']:.2f}% | Best {st['val_best_mean']:5.2f}% | {st['storage_str']:>9s}")


if __name__ == "__main__":
    main()
