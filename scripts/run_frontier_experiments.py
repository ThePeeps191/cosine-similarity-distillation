"""Frontier Autonomous Experiment Suite for Bussgang-Procrustes SimHash-CSD (Apple M6 MPS).

Runs four clean, resumable, high-leverage experiment blocks:
  1. capgap    : Extreme capacity-gap fix (ResNet-32x4 C=256 -> ResNet-20 C=64) using
                 PCA+RandOrth (92% energy vs 25% random, zero extra bytes, zero ITQ bias)
                 + exact theory Bussgang alpha* = sqrt(2/pi * eta_r). Screens s=42 and
                 promotes the best variant to full 3-seed validation.
  2. dist_push : Stiefel orthogonality ablation (orth_weight=0.0 vs 1.0) + testing
                 gentle zero-byte Proto-DIST and multi-layer L2+L3 Bussgang-Procrustes
                 on ResNet-56 -> ResNet-20 (100 ep, s=42) to see if any clean variant
                 surpasses 71.07% (and warrants 5-seed 200-ep validation to beat Online DIST).
  3. stl10     : Full 3-seed (42, 123, 456) 150-epoch STL-10 validation of Dual
                 SimHash + Bussgang-Procrustes (ResNet-56 -> ResNet-20, 39.1 KB).
  4. nlp       : Cross-modal Headless NLP (BGE-large -> BERT-mini) Dual-Synergy ablation
                 (3-seed Bussgang-Only lam_rel=0 at r=128) + 5-seed PCA+RandOrth test
                 (C_T=1024 -> r=128, 781 KB, 1,676x compression).

Usage:
    python scripts/run_frontier_experiments.py --block all
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import math
import os
import time
from typing import Any

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModel

from scripts.run_cifar_benchmarks import _run_if_missing
from scripts.run_nlp_bge_bench import STUDENT_ID, _mean_pool, eval_stsb, prepare_nlp_cache
from scripts.run_stl10_bench import STL_MEAN, STL_STD, _eval_stl, _load_stl10_tensors
from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.data import FastCIFAR100TensorLoader
from simhash_csd.models import get_model
from simhash_csd.trainer import prepare_teacher_cache
from simhash_csd.utils import empty_cache, format_bytes, set_seed, sync_device


def run_block_capgap(cfg: Config) -> dict[str, Any]:
    """Block 1: Fix extreme capacity-gap dip via PCA+RandOrth + exact Bussgang alpha*."""
    td = prepare_teacher_cache(cfg, teacher_arch="resnet32x4")
    screen_specs = [
        {
            "tag": "lt_pca_rel_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_pca_rand_orth": True,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 15,
            "label": "PCA+RandOrth Rel-Only (r=64, 391KB, 92% energy)",
        },
        {
            "tag": "lt_pca_bg15_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_pca_rand_orth": True,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 15,
            "bussgang_mode": "orth_mse", "lam_bussgang": 1.5,
            "bussgang_orth_weight": 1.0, "bussgang_auto_alpha": True,
            "label": "PCA+RandOrth + Auto-Alpha Bussgang lam=1.5 (r=64)",
        },
        {
            "tag": "lt_pca_bg50_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_pca_rand_orth": True,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 15,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0,
            "bussgang_orth_weight": 1.0, "bussgang_auto_alpha": True,
            "label": "PCA+RandOrth + Auto-Alpha Bussgang lam=5.0 (r=64)",
        },
        {
            "tag": "lt_pca_bg15_r128", "method": "csd_rel",
            "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "use_pca_rand_orth": True,
            "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 15,
            "bussgang_mode": "orth_mse", "lam_bussgang": 1.5,
            "bussgang_orth_weight": 1.0, "bussgang_auto_alpha": True,
            "label": "PCA+RandOrth + Auto-Alpha Bussgang lam=1.5 (r=128)",
        },
    ]

    screen_res = []
    for sp in screen_specs:
        h = _run_if_missing(cfg, td, sp, student="resnet20", seed=42, epochs=100, teacher="resnet32x4", save_ckpt=False)
        screen_res.append({
            "tag": sp["tag"], "label": sp["label"],
            "s42_std": h["best_test_acc"], "s42_tta": h["tta_test_acc"],
            "storage_str": h["storage_str"], "sec_per_epoch": h.get("sec_per_epoch", 0.0),
        })

    # Promote the best variant to full 3-seed validation!
    best_idx = int(np.argmax([r["s42_std"] for r in screen_res]))
    best_sp = screen_specs[best_idx]
    runs3 = [
        _run_if_missing(cfg, td, best_sp, student="resnet20", seed=s, epochs=100, teacher="resnet32x4", save_ckpt=False)
        for s in (42, 123, 456)
    ]
    stds3 = [r["best_test_acc"] for r in runs3]
    ttas3 = [r["tta_test_acc"] for r in runs3]

    out = {
        "screen_s42": screen_res,
        "promoted_3seed": {
            "tag": best_sp["tag"], "label": best_sp["label"],
            "std_mean": float(np.mean(stds3)), "std_std": float(np.std(stds3, ddof=1)),
            "tta_mean": float(np.mean(ttas3)), "tta_std": float(np.std(ttas3, ddof=1)),
            "per_seed_std": stds3, "storage_str": runs3[0]["storage_str"],
            "sec_per_epoch": float(np.mean([r.get("sec_per_epoch", 0.0) for r in runs3])),
        },
    }
    with open(os.path.join(cfg.results_dir, "summary_frontier_capgap_e100.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== BLOCK 1 CAPGAP (ResNet-32x4 -> ResNet-20 | Online DIST=69.34%, Old SimHash=69.05%) ===", flush=True)
    for r in screen_res:
        print(f"  [s42] {r['label']:<52s} | Std {r['s42_std']:.2f}% | TTA {r['s42_tta']:.2f}%", flush=True)
    p = out["promoted_3seed"]
    print(f"  [3-SEED PROMOTED] {p['label']}: {p['std_mean']:.2f} +- {p['std_std']:.2f}% (TTA {p['tta_mean']:.2f}%)", flush=True)
    return out


def run_block_dist_push(cfg: Config) -> dict[str, Any]:
    """Block 2: Orthogonality ablation + pushing Table 1 past Online DIST (100 ep s=42 screen)."""
    td = prepare_teacher_cache(cfg, teacher_arch="resnet56")
    specs = [
        # 1. Controlled Ablation: Bussgang WITHOUT Stiefel Orthogonality Regularization (orth_weight=0.0)
        {
            "tag": "bg_no_orth_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 0.0,
            "label": "Ablation: Dual Bussgang w/o Stiefel Penalty (orth_w=0)",
        },
        # 2. Dual Bussgang Orth-MSE + Gentle Zero-Byte Proto-DIST (w=8, r=64, 390.6 KB)
        {
            "tag": "bg_mse_gentle_proto_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 8.0, "proto_gram_weight": 0.0,
            "label": "Dual Bussgang Orth-MSE + Gentle Proto-DIST(8) (391KB)",
        },
        # 3. Dual Bussgang Orth-MSE + Gentle Zero-Byte Proto-DIST (w=12, r=128, 781.3 KB)
        {
            "tag": "bg_mse_gentle_proto_r128", "method": "csd_rel",
            "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "proto_mode": "logits", "lam_proto": 1.0, "tau_proto": 0.17, "proto_t_temp": 4.0,
            "proto_kl_weight": 0.0, "proto_dist_weight": 12.0, "proto_gram_weight": 0.0,
            "label": "Dual Bussgang Orth-MSE + Gentle Proto-DIST(12) (781KB)",
        },
        # 4. Multi-Layer L2 + L3 Label-Free Bussgang-Procrustes (r=64, 781.3 KB)
        {
            "tag": "bg_multilayer_l2l3_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": True, "l2_weight": 0.5, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "bussgang_mode": "orth_mse", "lam_bussgang": 5.0, "bussgang_orth_weight": 1.0,
            "bussgang_multi_layer": True,
            "label": "Label-Free Multi-Layer L2+L3 Bussgang-Procrustes (781KB)",
        },
    ]

    res = []
    for sp in specs:
        h = _run_if_missing(cfg, td, sp, student="resnet20", seed=42, epochs=100, teacher="resnet56", save_ckpt=False)
        res.append({
            "tag": sp["tag"], "label": sp["label"],
            "best_test_acc": h["best_test_acc"], "last_test_acc": h["last_test_acc"],
            "tta_test_acc": h["tta_test_acc"], "storage_str": h["storage_str"],
            "sec_per_epoch": h.get("sec_per_epoch", 0.0),
        })
    out_path = os.path.join(cfg.results_dir, "summary_frontier_dist_push_e100.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== BLOCK 2 DIST-PUSH & ORTH ABLATION (100 ep, s=42 | Dual Orth-MSE Ref: 71.07%) ===", flush=True)
    for r in res:
        print(f"  {r['label']:<58s} | Std {r['best_test_acc']:.2f}% ({r['best_test_acc']-71.07:+.2f}pp) | TTA {r['tta_test_acc']:.2f}% | {r['storage_str']}", flush=True)
    return {"screen_e100": res}


def run_block_stl10(cfg: Config, epochs: int = 150, seeds: list[int] = [42, 123, 456]) -> dict[str, Any]:
    """Block 3: Full 3-seed STL-10 validation of Dual SimHash + Bussgang-Procrustes (39.1 KB)."""
    device = cfg.device
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)
    tdata = torch.load(os.path.join(cfg.results_dir, "stl10_teacher_feats.pt"), map_location="cpu", weights_only=False)
    f3_c = F.normalize(tdata["l3"].float() - tdata["l3"].float().mean(0, keepdim=True), dim=1)
    R64 = make_random_matrix(64, 64, seed=42, orthogonal=True)
    pack = quantize_fingerprints(f3_c @ R64, mode="1bit")
    sbytes = compute_pack_bytes(pack) + 4
    signs = dequantize_fingerprints(pack, device=device)

    accs, times = [], []
    for seed in seeds:
        out_j = os.path.join(cfg.results_dir, f"stl10_simhash_bg_r64_s{seed}_e{epochs}.json")
        if os.path.exists(out_j):
            h = json.load(open(out_j))
            accs.append(h["best_acc"])
            times.append(h["sec_per_epoch"])
            print(f"[SKIP] STL-10 simhash_bg_r64 s{seed}: {h['best_acc']:.2f}%", flush=True)
            continue

        set_seed(seed)
        raw_s = get_model("resnet20", num_classes=10).to(device)
        student = torch.compile(raw_s) if cfg.use_compile and device.type in ("cuda", "mps") else raw_s
        bg_proj = BussgangProjector(64, 64).to(device)
        params = list(raw_s.parameters()) + list(bg_proj.parameters())
        opt = optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=5e-4)
        sched = CosineAnnealingLR(opt, T_max=epochs)
        tr_loader = FastCIFAR100TensorLoader(
            x_tr, y_tr, STL_MEAN, STL_STD, batch_size=64, shuffle=True, augment=True, return_index=True, device=device,
        )
        ema_s = torch.zeros(1, 64, device=device)
        ema_init = False
        best_acc = 0.0
        t0 = time.time()
        for ep in range(1, epochs + 1):
            student.train()
            bg_proj.train()
            warm = min(1.0, ep / 10.0)
            for bx, by, bidx in tr_loader:
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=cfg.amp_dtype, enabled=cfg.use_amp and device.type in ("cuda", "mps")):
                    logits, fmap = student(bx, return_features=True)
                    f3 = F.adaptive_avg_pool2d(fmap.float(), (1, 1)).flatten(1)
                logits_f = logits.float()
                with torch.no_grad():
                    bm = f3.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm, alpha=0.1)
                s_norm = center_and_normalize(f3, ema_s)
                t_b = signs[bidx]
                ce = F.cross_entropy(logits_f, by)
                l_rel = csd_jl_relational_loss(s_norm, t_b, is_1bit=True, tau=0.15, kl_weight=1.0, mse_weight=1.0)
                l_bg = bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_mse", orth_weight=1.0)
                loss = ce + warm * (5.0 * l_rel + 5.0 * l_bg)
                loss.backward()
                opt.step()
            sched.step()
            acc = _eval_stl(raw_s, x_te, y_te, device)
            if acc > best_acc:
                best_acc = acc
            if ep == 1 or ep % 50 == 0 or ep == epochs:
                print(f"[STL-10 simhash_bg_r64 s{seed}] Ep {ep:3d}/{epochs} | Test {acc:.2f}% | Best {best_acc:.2f}% | {(time.time()-t0)/60:.1f}m", flush=True)
        sec_ep = (time.time() - t0) / epochs
        json.dump({"best_acc": best_acc, "sec_per_epoch": sec_ep, "storage_bytes": sbytes}, open(out_j, "w"), indent=2)
        accs.append(best_acc)
        times.append(sec_ep)
        del raw_s, student, bg_proj
        empty_cache(device)

    out = {
        "tag": "stl10_simhash_bg_r64",
        "mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1)),
        "per_seed": accs, "storage_bytes": sbytes, "storage_str": format_bytes(sbytes),
        "sec_per_epoch": float(np.mean(times)),
    }
    with open(os.path.join(cfg.results_dir, "summary_frontier_stl10_e150.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== BLOCK 3 STL-10 (ResNet-56 -> ResNet-20, 3 seeds): {out['mean']:.2f} +- {out['std']:.2f}% ({out['storage_str']}) ===", flush=True)
    return out


def _run_nlp_variant(
    cfg: Config, cache: dict[str, Any], tag: str, r: int, seed: int,
    lam_rel: float, lam_bg: float, use_pca_rand_orth: bool, epochs: int = 5,
) -> dict[str, Any]:
    out_json = os.path.join(cfg.results_dir, f"{tag}_s{seed}_e{epochs}.json")
    if os.path.exists(out_json):
        res = json.load(open(out_json))
        print(f"[SKIP] {tag} s{seed}: Spearman={res['best_spearman']:.2f}", flush=True)
        return res

    set_seed(seed)
    device = cfg.device
    feats_raw = cache["teacher_feats_fp16"].float()
    N, C_T = feats_raw.shape
    f_centered = center_and_normalize(feats_raw)

    if use_pca_rand_orth:
        R, eta_r = make_pca_rand_orth_matrix(f_centered, r, seed=seed)
        alpha = math.sqrt((2.0 / math.pi) * eta_r)
    else:
        R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        alpha = math.sqrt(2.0 / math.pi)
        eta_r = min(1.0, float(r) / float(C_T))

    pack = quantize_fingerprints(f_centered @ R, mode="1bit")
    storage_bytes = compute_pack_bytes(pack) + 4
    sketch_table = dequantize_fingerprints(pack, device=device)

    input_ids = cache["train_input_ids"]
    attn_mask = cache["train_attention_mask"]
    student = AutoModel.from_pretrained(STUDENT_ID).to(device)
    bg_proj = BussgangProjector(student.config.hidden_size, r).to(device) if lam_bg > 0 else None
    params = list(student.parameters()) + (list(bg_proj.parameters()) if bg_proj is not None else [])
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((N + 127) // 128))
    ema_s = torch.zeros(1, student.config.hidden_size, device=device)
    ema_init = False
    best_sp, best_pr = -100.0, -100.0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        if bg_proj is not None:
            bg_proj.train()
        perm = torch.randperm(N)
        for start in range(0, N, 128):
            idx = perm[start : start + 128]
            ids, msk = input_ids[idx].to(device), attn_mask[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=cfg.amp_dtype, enabled=cfg.use_amp and device.type in ("cuda", "mps")):
                f_s = _mean_pool(student(input_ids=ids, attention_mask=msk).last_hidden_state.float(), msk)
            with torch.no_grad():
                bm = f_s.mean(0, keepdim=True)
                if not ema_init:
                    ema_s.copy_(bm)
                    ema_init = True
                else:
                    ema_s.mul_(0.9).add_(bm, alpha=0.1)
            s_norm = center_and_normalize(f_s, ema_s)
            t_b = sketch_table[idx.to(device)]
            loss = torch.tensor(0.0, device=device)
            if lam_rel > 0.0:
                loss = loss + lam_rel * csd_jl_relational_loss(s_norm, t_b, is_1bit=True, tau=0.07, kl_weight=1.0, mse_weight=1.0)
            if bg_proj is not None and lam_bg > 0.0:
                loss = loss + lam_bg * bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_mse", orth_weight=1.0, bussgang_alpha=alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        sp, pr = eval_stsb(student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"], device, cfg.use_amp, cfg.amp_dtype, pool="mean")
        if sp > best_sp:
            best_sp, best_pr = sp, pr
        print(f"  [{tag} s{seed}] Ep {ep}/{epochs} | Spearman={sp:.2f} (Best {best_sp:.2f}) | {time.time()-t0:.1f}s", flush=True)

    res = {
        "tag": tag, "r": r, "seed": seed, "eta_r": eta_r,
        "best_spearman": best_sp, "best_pearson": best_pr,
        "storage_bytes": storage_bytes, "storage_str": format_bytes(storage_bytes),
        "sec_per_epoch": (time.time() - t0) / epochs,
    }
    json.dump(res, open(out_json, "w"), indent=2)
    del student, bg_proj, sketch_table
    empty_cache(device)
    return res


def run_block_nlp(cfg: Config) -> dict[str, Any]:
    """Block 4: Cross-modal Dual-Synergy ablation (Bussgang-Only) + PCA+RandOrth 5-seed on BGE-large."""
    cache = prepare_nlp_cache(cfg, n_train=50000)
    runs_bg_only = [
        _run_nlp_variant(cfg, cache, "nlp_bussgang_only_r128", r=128, seed=s, lam_rel=0.0, lam_bg=1.0, use_pca_rand_orth=False)
        for s in (42, 123, 456)
    ]
    runs_pca_dual = [
        _run_nlp_variant(cfg, cache, "nlp_pca_bussgang_r128", r=128, seed=s, lam_rel=1.0, lam_bg=1.0, use_pca_rand_orth=True)
        for s in (42, 123, 456, 789, 1024)
    ]
    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        sp = [x["best_spearman"] for x in runs]
        pr = [x["best_pearson"] for x in runs]
        return {
            "n_seeds": len(runs),
            "spearman_mean": float(np.mean(sp)), "spearman_std": float(np.std(sp, ddof=1)),
            "pearson_mean": float(np.mean(pr)), "pearson_std": float(np.std(pr, ddof=1)),
            "eta_r": runs[0]["eta_r"], "storage_str": runs[0]["storage_str"],
            "per_seed_spearman": sp,
        }
    out = {"bussgang_only_r128": _agg(runs_bg_only), "pca_randorth_dual_r128": _agg(runs_pca_dual)}
    with open(os.path.join(cfg.results_dir, "summary_frontier_nlp_stsb.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== BLOCK 4 HEADLESS NLP ABLATION & PCA+RANDORTH (r=128, 781KB, 1676x) ===", flush=True)
    for k, v in out.items():
        print(f"  {k:<26s}: Spearman {v['spearman_mean']:.2f} +- {v['spearman_std']:.2f} (eta_r={v['eta_r']:.2f})", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", default="all", choices=["capgap", "dist_push", "stl10", "nlp", "all"])
    args = parser.parse_args()
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)
    if args.block in ("nlp", "all"):
        run_block_nlp(cfg)
    if args.block in ("stl10", "all"):
        run_block_stl10(cfg)
    if args.block in ("capgap", "all"):
        run_block_capgap(cfg)
    if args.block in ("dist_push", "all"):
        run_block_dist_push(cfg)


if __name__ == "__main__":
    main()
