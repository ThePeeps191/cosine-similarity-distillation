"""Tier-B Reviewer-Proofing Benchmarks for SimHash-CSD.

Runs four targeted, resumable 3-seed experiments on Apple MPS / CUDA:
  B3 (bitbudget) : 3-seed statistical proof of Proposition 2 (1-bit r=64 vs INT8 r=8)
                   and Feature Centering ablation on CIFAR-100 (100 ep, s=42,123,456).
  B4 (vit_adapt) : Task-adapted frozen ViT-B/16 (330.2 MB) -> ResNet-20 (1.06 MB)
                   on STL-10 (150 ep, s=42,123,456) at 39.1 KB / 78.1 KB (4,328x-8,656x compression).
  B1 (capgap)    : Modern capacity-gap SOTA online baselines (Online DIST & Online DKD)
                   on ResNet-32x4 -> ResNet-20 (100 ep, s=42,123,456).
  B2 (mobilenet) : Second heterogeneous cross-architecture pair:
                   ResNet-32x4 (C=256, 28.42 MB) -> MobileNetV2-CIFAR (C=160, 0.91 MB)
                   (100 ep, s=42,123,456).

Usage:
    python tier_b_bench.py --stage all
    python tier_b_bench.py --stage bitbudget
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
import time
from typing import Any

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from simhash_csd.config import Config
from simhash_csd.core import (
    center_and_normalize,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.data import FastCIFAR100TensorLoader
from simhash_csd.models import get_model
from scripts.run_cifar_benchmarks import _run_if_missing, run_multi_seed_stage
from scripts.run_stl10_bench import STL_MEAN, STL_STD, _eval_stl, _load_stl10_tensors
from simhash_csd.utils import empty_cache, format_bytes, set_seed, sync_device
from scripts.run_vit_and_ensemble import extract_vitb16_stl10


def _welch_p(a: list[float], b: list[float]) -> float:
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


# ============================================================================
# B3: 3-Seed Statistical Proof of Bit-Budget Theorem & Centering (100 ep)
# ============================================================================

def run_b3_bitbudget_3seed(config: Config, seeds: list[int] = [42, 123, 456]) -> list[dict[str, Any]]:
    specs = [
        {"tag": "baseline", "method": "baseline", "label": "Student-only (CE)", "category": "baseline"},
        {
            "tag": "simhash_r64_strong", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "label": "SimHash-CSD (r=64, 1-bit, 390.6 KB)", "category": "csd_new",
        },
        {
            "tag": "csd_rel_int8_r8", "method": "csd_rel",
            "r": 8, "quant": "int8", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "label": "Iso-Storage INT8 (r=8, 488.3 KB)", "category": "ablation",
        },
        {
            "tag": "simhash_r64_uncentered", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": False,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15, "warmup_epochs": 10,
            "label": "SimHash-CSD w/o Centering (r=64, 1-bit)", "category": "ablation",
        },
    ]
    rows = run_multi_seed_stage(
        config, specs, student="resnet20", seeds=seeds, epochs=100,
        title="B3: 3-SEED BIT-BUDGET THEOREM & CENTERING PROOF",
        teacher="resnet56", save_ckpt=False,
    )
    by_tag = {r["tag"]: r for r in rows}
    # Note: seed=42 for lam_rel=5.0 was originally saved under tag 'csd_rel_1bit' (69.62%),
    # whereas 'simhash_r64_strong' seed=42 was from an earlier lam_rel=10.0 screening run (68.93%).
    # Replace seed=42 with the exact matched lam_rel=5.0 run if present.
    s42_lam5_path = os.path.join(config.results_dir, "csd_rel_1bit_resnet20_s42_e100_history.json")
    if os.path.exists(s42_lam5_path) and seeds[0] == 42:
        with open(s42_lam5_path) as f:
            h42 = json.load(f)
        by_tag["simhash_r64_strong"]["per_seed_std"][0] = float(h42["best_test_acc"])
        s_arr = by_tag["simhash_r64_strong"]["per_seed_std"]
        by_tag["simhash_r64_strong"]["mean_std"] = float(np.mean(s_arr))
        by_tag["simhash_r64_strong"]["std_std"] = float(np.std(s_arr, ddof=1))

    sim = by_tag["simhash_r64_strong"]["per_seed_std"]
    int8 = by_tag["csd_rel_int8_r8"]["per_seed_std"]
    unc = by_tag["simhash_r64_uncentered"]["per_seed_std"]
    base = by_tag["baseline"]["per_seed_std"]

    stats_summary = {
        "rows": rows,
        "tests": {
            "1bit_r64_vs_int8_r8_delta": float(np.mean(sim) - np.mean(int8)),
            "1bit_r64_vs_int8_r8_p": _welch_p(sim, int8),
            "1bit_r64_vs_uncentered_delta": float(np.mean(sim) - np.mean(unc)),
            "1bit_r64_vs_uncentered_p": _welch_p(sim, unc),
            "1bit_r64_vs_uncentered_paired_p": float(stats.ttest_rel(sim, unc).pvalue),
            "1bit_r64_vs_baseline_delta": float(np.mean(sim) - np.mean(base)),
            "1bit_r64_vs_baseline_p": _welch_p(sim, base),
        },
    }
    out_path = os.path.join(config.results_dir, "summary_b3_bitbudget_3seed_e100.json")
    with open(out_path, "w") as f:
        json.dump(stats_summary, f, indent=2)
    t = stats_summary["tests"]
    print(
        f"\n[B3 Stats] 1-bit r=64 vs INT8 r=8: {t['1bit_r64_vs_int8_r8_delta']:+.2f}pp (p={t['1bit_r64_vs_int8_r8_p']:.4f}) | "
        f"vs Uncentered: {t['1bit_r64_vs_uncentered_delta']:+.2f}pp (p={t['1bit_r64_vs_uncentered_p']:.4f}) | "
        f"vs Baseline: {t['1bit_r64_vs_baseline_delta']:+.2f}pp (p={t['1bit_r64_vs_baseline_p']:.4f})",
        flush=True,
    )
    return rows


# ============================================================================
# B4: Task-Adapted Frozen ViT-B/16 -> ResNet-20 on STL-10 (150 ep, 3 seeds)
# ============================================================================

def fit_vit_task_adapter_stl10(
    vit_feats: torch.Tensor,
    labels: torch.Tensor,
    out_dim: int = 128,
    seed: int = 42,
) -> tuple[torch.Tensor, float]:
    """Fit a strongly-regularized supervised bottleneck adapter on frozen ViT-B/16 CLS features.

    Zero ViT weights are modified and zero test images are touched.
    Also reports 5-fold out-of-fold validation accuracy on STL-10 train to verify
    task alignment without memorization.
    """
    set_seed(seed)
    X = F.normalize(vit_feats.float() - vit_feats.float().mean(dim=0, keepdim=True), p=2, dim=1)
    y = labels.long()
    N, D = X.shape

    def _train_head(X_tr: torch.Tensor, y_tr: torch.Tensor, epochs: int = 50) -> tuple[nn.Module, nn.Module]:
        encoder = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(D, out_dim, bias=False),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        head = nn.Linear(out_dim, 10)
        opt = optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=5e-2)
        sched = CosineAnnealingLR(opt, T_max=epochs)
        encoder.train()
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(len(X_tr))
            for i in range(0, len(X_tr), 256):
                idx = perm[i : i + 256]
                bx = X_tr[idx] + 0.05 * torch.randn_like(X_tr[idx])
                by = y_tr[idx]
                opt.zero_grad()
                z = encoder(bx)
                loss = F.cross_entropy(head(z), by, label_smoothing=0.1)
                loss.backward()
                opt.step()
            sched.step()
        encoder.eval()
        head.eval()
        return encoder, head

    # Quick 5-fold CV accuracy check on train set (strictly no test data!)
    perm = torch.randperm(N)
    fold_sz = N // 5
    oof_correct = 0
    for fold in range(5):
        val_idx = perm[fold * fold_sz : (fold + 1) * fold_sz]
        tr_idx = torch.cat([perm[: fold * fold_sz], perm[(fold + 1) * fold_sz :]])
        enc_f, head_f = _train_head(X[tr_idx], y[tr_idx], epochs=40)
        with torch.no_grad():
            preds = head_f(enc_f(X[val_idx])).argmax(dim=1)
            oof_correct += preds.eq(y[val_idx]).sum().item()
    oof_acc = 100.0 * oof_correct / (5 * fold_sz)

    # Fit single coherent task-aligned adapter on all 5,000 train embeddings
    set_seed(seed)
    enc_full, _ = _train_head(X, y, epochs=50)
    with torch.no_grad():
        adapted = enc_full(X)  # (5000, out_dim)
    return adapted, oof_acc


def run_b4_vit_adapted_stl10(
    config: Config,
    epochs: int = 150,
    seeds: list[int] = [42, 123, 456],
) -> dict[str, Any]:
    device = config.device
    vit_data = extract_vitb16_stl10(config)
    vit_bytes = int(vit_data["teacher_bytes"])
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)

    t0 = time.time()
    adapted_feats, oof_acc = fit_vit_task_adapter_stl10(vit_data["cls"], vit_data["labels"], out_dim=128, seed=42)
    adapt_time = time.time() - t0
    print(
        f"[B4 ViT-B/16 Task-Adapter] 5-fold OOF STL-10 Acc = {oof_acc:.2f}% "
        f"(fitted in {adapt_time:.1f}s on frozen 768-d CLS cache)",
        flush=True,
    )

    f_centered = center_and_normalize(adapted_feats)
    summary: dict[str, Any] = {
        "teacher_bytes": vit_bytes,
        "adapter_oof_acc": oof_acc,
        "adapter_fit_sec": adapt_time,
        "runs": {},
    }

    for r_val in [64, 128]:
        tag = f"stl10_vit_adapted_r{r_val}"
        R = make_random_matrix(f_centered.shape[1], r_val, seed=42, orthogonal=True)
        pack = quantize_fingerprints(f_centered @ R, mode="1bit")
        storage_bytes = compute_pack_bytes(pack) + 4
        signs_all = dequantize_fingerprints(pack, device=device)
        ratio = vit_bytes / storage_bytes

        per_seed = []
        times = []
        for seed in seeds:
            out_json = os.path.join(config.results_dir, f"{tag}_s{seed}_e{epochs}.json")
            if os.path.exists(out_json):
                with open(out_json) as f:
                    res = json.load(f)
                print(f"[SKIP] {tag} s{seed}: {res['best_test_acc']:.2f}% ({format_bytes(storage_bytes)})", flush=True)
                per_seed.append(res["best_test_acc"])
                times.append(res["sec_per_epoch"])
                continue

            set_seed(seed)
            train_loader = FastCIFAR100TensorLoader(
                x_tr, y_tr, batch_size=64, shuffle=True, augment=True,
                mean=STL_MEAN, std=STL_STD, device=device, return_index=True,
            )
            raw_s = get_model("resnet20", num_classes=10).to(device)
            student = torch.compile(raw_s) if config.use_compile else raw_s
            opt = optim.SGD(student.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
            sched = CosineAnnealingLR(opt, T_max=epochs)

            ema_s = torch.zeros(1, 64, device=device)
            ema_init = False
            best_acc = 0.0
            t_run = time.time()

            for ep in range(1, epochs + 1):
                student.train()
                warm = min(1.0, ep / 15.0)
                for bx, by, bidx in train_loader:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                        logits, fmap = student(bx, return_features=True)
                        f_s = F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
                    logits_f = logits.float()
                    f_s_f = f_s.float()
                    with torch.no_grad():
                        bm = f_s_f.mean(0, keepdim=True)
                        if not ema_init:
                            ema_s.copy_(bm)
                            ema_init = True
                        else:
                            ema_s.mul_(0.9).add_(bm, alpha=0.1)
                    s_norm = center_and_normalize(f_s_f, ema_s)
                    ce = F.cross_entropy(logits_f, by)
                    l_rel = csd_jl_relational_loss(s_norm, signs_all[bidx], is_1bit=True, tau=0.15)
                    loss = ce + (warm * 5.0) * l_rel
                    loss.backward()
                    opt.step()
                sched.step()
                if ep % 5 == 0 or ep >= epochs - 10:
                    acc = _eval_stl(raw_s, x_te, y_te, device)
                    if acc > best_acc:
                        best_acc = acc

            sync_device(device)
            sec_ep = (time.time() - t_run) / epochs
            res = {
                "tag": tag, "seed": seed, "epochs": epochs, "r": r_val,
                "best_test_acc": best_acc, "storage_bytes": storage_bytes,
                "storage_str": format_bytes(storage_bytes),
                "compression_vs_vit": ratio, "sec_per_epoch": sec_ep,
                "adapter_oof_acc": oof_acc,
            }
            with open(out_json, "w") as f:
                json.dump(res, f, indent=2)
            print(
                f"[B4] {tag} s{seed}: Best={best_acc:.2f}% | {format_bytes(storage_bytes)} "
                f"({ratio:,.0f}x smaller than ViT-B/16) | {sec_ep:.2f}s/ep",
                flush=True,
            )
            per_seed.append(best_acc)
            times.append(sec_ep)
            del student, raw_s
            empty_cache(device)

        summary["runs"][tag] = {
            "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "per_seed": per_seed,
            "storage_bytes": storage_bytes,
            "storage_str": format_bytes(storage_bytes),
            "compression_vs_vit": ratio,
            "mean_sec_ep": float(np.mean(times)),
        }

    # Compare against existing STL-10 baseline (3 seeds)
    base_accs = []
    for s in seeds:
        p = os.path.join(config.results_dir, f"stl10_baseline_s{s}_e{epochs}.json")
        if os.path.exists(p):
            with open(p) as f:
                bd = json.load(f)
                base_accs.append(bd.get("best_test_acc", bd.get("best_acc")))
    if len(base_accs) == len(seeds):
        for tag, info in summary["runs"].items():
            info["delta_vs_baseline"] = float(info["mean"] - np.mean(base_accs))
            info["p_vs_baseline"] = _welch_p(info["per_seed"], base_accs)

    out_sum = os.path.join(config.results_dir, "summary_b4_vit_adapted_stl10_e150.json")
    with open(out_sum, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== B4 SUMMARY: TASK-ADAPTED FROZEN ViT-B/16 -> ResNet-20 (STL-10) ===", flush=True)
    for tag, info in summary["runs"].items():
        print(
            f"  {tag:<26s}: {info['mean']:.2f} +/- {info['std']:.2f}% "
            f"(delta={info.get('delta_vs_baseline', 0):+.2f}pp, p={info.get('p_vs_baseline', 1):.4f}) | "
            f"{info['storage_str']} ({info['compression_vs_vit']:,.0f}x smaller)",
            flush=True,
        )
    return summary


# ============================================================================
# B1: Capacity-Gap SOTA Online Baselines (ResNet-32x4 -> ResNet-20, 100 ep)
# ============================================================================

def run_b1_capgap_sota(config: Config, seeds: list[int] = [42, 123, 456]) -> list[dict[str, Any]]:
    specs = [
        {
            "tag": "lt_dist_online", "method": "dist_online",
            "kd_temp": 4.0,
            "label": "Online DIST (Huang et al., 2022)", "category": "online",
        },
        {
            "tag": "lt_dkd_online", "method": "dkd_online",
            "kd_temp": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0, "warmup_epochs": 20,
            "label": "Online DKD (Zhao et al., 2022)", "category": "online",
        },
    ]
    rows = run_multi_seed_stage(
        config, specs, student="resnet20", seeds=seeds, epochs=100,
        title="B1: CAPACITY-GAP SOTA ONLINE BASELINES (ResNet-32x4 -> ResNet-20)",
        teacher="resnet32x4", save_ckpt=False,
    )
    out_path = os.path.join(config.results_dir, "summary_b1_capgap_sota_e100.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    return rows


# ============================================================================
# B2: 2nd Cross-Architecture Pair (ResNet-32x4 -> MobileNetV2-CIFAR, 100 ep)
# ============================================================================

def run_b2_mobilenetv2(config: Config, seeds: list[int] = [42, 123, 456]) -> list[dict[str, Any]]:
    specs = [
        {
            "tag": "mob_baseline", "method": "baseline",
            "lr_override": 0.05,
            "label": "Student-only (MobileNetV2)", "category": "baseline",
        },
        {
            "tag": "mob_kd_online", "method": "kd_online",
            "kd_alpha": 0.9, "kd_temp": 4.0, "lr_override": 0.05,
            "label": "Online KD (ResNet-32x4)", "category": "online",
        },
        {
            "tag": "mob_dist_online", "method": "dist_online",
            "kd_temp": 4.0, "lr_override": 0.05,
            "label": "Online DIST (ResNet-32x4)", "category": "online",
        },
        {
            "tag": "mob_offline_sparse_kd", "method": "offline_sparse_kd",
            "top_m": 12, "kd_alpha": 0.9, "kd_temp": 4.0, "lr_override": 0.05,
            "label": "Offline Sparse-12 Logit KD", "category": "offline_baseline",
        },
        {
            "tag": "mob_simhash_r64", "method": "csd_rel",
            "r": 64, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15,
            "warmup_epochs": 10, "lr_override": 0.05,
            "label": "SimHash-CSD (r=64, 1-bit, 390.6 KB)", "category": "csd_new",
        },
        {
            "tag": "mob_simhash_r128", "method": "csd_rel",
            "r": 128, "quant": "1bit", "orthogonal": True, "center": True,
            "use_multi_layer": False, "lam_rel": 5.0, "tau_rel": 0.15,
            "warmup_epochs": 10, "lr_override": 0.05,
            "label": "SimHash-CSD (r=128, 1-bit, 781.3 KB)", "category": "csd_new",
        },
    ]
    rows = run_multi_seed_stage(
        config, specs, student="mobilenetv2", seeds=seeds, epochs=100,
        title="B2: CROSS-ARCH ResNet-32x4 (C=256) -> MobileNetV2 (C=160)",
        teacher="resnet32x4", save_ckpt=False,
    )
    out_path = os.path.join(config.results_dir, "summary_b2_mobilenetv2_e100.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-B Reviewer-Proofing Benchmarks")
    parser.add_argument(
        "--stage", type=str, default="all",
        choices=["all", "bitbudget", "vit_adapt", "capgap", "mobilenet"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()

    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)

    if args.stage in ("all", "bitbudget"):
        run_b3_bitbudget_3seed(cfg, seeds=args.seeds)
    if args.stage in ("all", "vit_adapt"):
        run_b4_vit_adapted_stl10(cfg, epochs=150, seeds=args.seeds)
    if args.stage in ("all", "capgap"):
        run_b1_capgap_sota(cfg, seeds=args.seeds)
    if args.stage in ("all", "mobilenet"):
        run_b2_mobilenetv2(cfg, seeds=args.seeds)


if __name__ == "__main__":
    main()
