"""Post-Push Autonomous Refinement Suite (Stages 1, 2, and 3).

Stages:
  1. ``unified_orth_cos`` : Run 3 seeds [42, 123, 456] of the exact strict 5k-val-selected
                            ``orth_cos`` Dual recipe (lam_rel=5, lam_bg=5, orth_w=1) on
                            VGG-8-BN, MobileNetV2-CIFAR, and STL-10 so 100% of vision
                            benchmarks use one single unified recipe.
  2. ``val_r128_opt``     : Strict 45k/5k stratified validation screen (2 seeds [42, 123],
                            100 ep, split_seed=0, zero test peeking) testing ``orth_cos``
                            at r=128 (781 KB) and lam_bg=8.0 vs current val winner (71.87%).
                            If a new candidate exceeds 71.87% on 5k val, automatically runs
                            5 fresh unseen test seeds [2025..2029] at 200 ep!
  3. ``crd_240_3seed``    : Completes full 3-seed [42, 123, 456] multi-seed statistics for
                            ALL methods under the standard 240-epoch CRD protocol
                            (BS=64, lr=0.05, MultiStep [150, 180, 210]):
                            Baseline, Online KD, Online SP, Online DIST, Online DKD (beta=2),
                            Online CRD, Rel-Only SimHash, and Val-Selected Dual SimHash.

Usage:
    python scripts/run_post_push_autonomous.py --stage unified_and_val
    python scripts/run_post_push_autonomous.py --stage crd_240_3seed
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
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.data import FastCIFAR100TensorLoader
from simhash_csd.models import get_model
from simhash_csd.trainer import prepare_teacher_cache, train_student
from simhash_csd.utils import empty_cache, format_bytes, set_seed
from scripts.run_stl10_bench import STL_MEAN, STL_STD, _eval_stl, _load_stl10_tensors


def _run_if_missing(
    config: Config,
    teacher_data: dict[str, Any],
    tag: str,
    seed: int,
    epochs: int,
    student_arch: str = "resnet20",
    teacher_arch: str = "resnet56",
    **kwargs: Any,
) -> dict[str, Any]:
    hist_path = os.path.join(config.results_dir, f"{tag}_{student_arch}_s{seed}_e{epochs}_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            h = json.load(f)
        print(
            f"[SKIP] {tag} ({student_arch}) s{seed} e{epochs} -> Val {h.get('best_val_acc', 0.0):.2f}% | "
            f"Std {h['best_test_acc']:.2f}% | TTA {h['tta_test_acc']:.2f}%",
            flush=True,
        )
        return h
    return train_student(
        config=config,
        student_arch=student_arch,
        teacher_arch=teacher_arch,
        teacher_data=teacher_data,
        epochs=epochs,
        seed=seed,
        tag=tag,
        save_ckpt=False,
        **kwargs,
    )


def _pack_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    std_v = [r["best_test_acc"] for r in runs]
    last_v = [r["last_test_acc"] for r in runs]
    tta_v = [r["tta_test_acc"] for r in runs]
    return {
        "n_seeds": len(runs),
        "std_mean": float(np.mean(std_v)),
        "std_std": float(np.std(std_v, ddof=1)) if len(runs) > 1 else 0.0,
        "last_mean": float(np.mean(last_v)),
        "last_std": float(np.std(last_v, ddof=1)) if len(runs) > 1 else 0.0,
        "tta_mean": float(np.mean(tta_v)),
        "tta_std": float(np.std(tta_v, ddof=1)) if len(runs) > 1 else 0.0,
        "per_seed_std": std_v,
        "per_seed_tta": tta_v,
        "storage_str": runs[0]["storage_str"],
        "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
    }


def stage_unified_orth_cos(config: Config) -> dict[str, Any]:
    """Run 3 seeds of strict val-selected orth_cos Dual on VGG-8-BN, MobileNetV2, and STL-10."""
    print("\n" + "=" * 96)
    print("STAGE 1: UNIFIED VAL-SELECTED orth_cos DUAL ON VGG-8, MOBILENETV2, AND STL-10 (3 seeds)")
    print("=" * 96, flush=True)
    seeds3 = [42, 123, 456]

    # 1. ResNet-56 -> VGG-8-BN (100 ep, lr=0.05, r=64, 390.6 KB)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    vgg_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=10,
        bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0,
        lr_override=0.05,
    )
    vgg_runs = [
        _run_if_missing(config, td56, tag="valsel_dual_cos_r64", seed=s, epochs=100,
                        student_arch="vgg8", teacher_arch="resnet56", **vgg_kw)
        for s in seeds3
    ]

    # 2. ResNet-32x4 -> MobileNetV2-CIFAR (100 ep, lr=0.05, r=64, 390.6 KB)
    td32 = prepare_teacher_cache(config, teacher_arch="resnet32x4")
    mob_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=10,
        bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0,
        lr_override=0.05,
    )
    mob_runs = [
        _run_if_missing(config, td32, tag="valsel_mob_dual_cos_r64", seed=s, epochs=100,
                        student_arch="mobilenetv2", teacher_arch="resnet32x4", **mob_kw)
        for s in seeds3
    ]

    # 3. STL-10 64x64 ResNet-56 -> ResNet-20 (150 ep, r=64, 39.1 KB, orth_cos)
    device = config.device
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)
    tdata_stl = torch.load(os.path.join(config.results_dir, "stl10_teacher_feats.pt"), map_location="cpu", weights_only=False)
    f3_c = F.normalize(tdata_stl["l3"].float() - tdata_stl["l3"].float().mean(0, keepdim=True), dim=1)
    R64 = make_random_matrix(64, 64, seed=42, orthogonal=True)
    pack = quantize_fingerprints(f3_c @ R64, mode="1bit")
    sbytes = compute_pack_bytes(pack) + 4
    signs = dequantize_fingerprints(pack, device=device)

    stl_accs, stl_times = [], []
    for seed in seeds3:
        out_j = os.path.join(config.results_dir, f"stl10_valsel_dual_cos_r64_s{seed}_e150.json")
        if os.path.exists(out_j):
            h = json.load(open(out_j))
            stl_accs.append(h["best_acc"])
            stl_times.append(h["sec_per_epoch"])
            print(f"[SKIP] STL-10 valsel_dual_cos_r64 s{seed}: {h['best_acc']:.2f}%", flush=True)
            continue

        set_seed(seed)
        raw_s = get_model("resnet20", num_classes=10).to(device)
        student = torch.compile(raw_s) if config.use_compile and device.type in ("cuda", "mps") else raw_s
        bg_proj = BussgangProjector(64, 64).to(device)
        params = list(raw_s.parameters()) + list(bg_proj.parameters())
        opt = optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=5e-4)
        sched = CosineAnnealingLR(opt, T_max=150)
        tr_loader = FastCIFAR100TensorLoader(
            x_tr, y_tr, STL_MEAN, STL_STD, batch_size=64, shuffle=True, augment=True, return_index=True, device=device,
        )
        ema_s = torch.zeros(1, 64, device=device)
        ema_init = False
        best_acc = 0.0
        t0 = time.time()
        for ep in range(1, 151):
            student.train()
            bg_proj.train()
            warm = min(1.0, ep / 10.0)
            for bx, by, bidx in tr_loader:
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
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
                l_bg = bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_cos", orth_weight=1.0)
                loss = ce + warm * (5.0 * l_rel + 5.0 * l_bg)
                loss.backward()
                opt.step()
            sched.step()
            acc = _eval_stl(raw_s, x_te, y_te, device)
            if acc > best_acc:
                best_acc = acc
            if ep == 1 or ep % 50 == 0 or ep == 150:
                print(f"[STL-10 valsel_dual_cos_r64 s{seed}] Ep {ep:3d}/150 | Test {acc:.2f}% | Best {best_acc:.2f}% | {(time.time()-t0)/60:.1f}m", flush=True)
        sec_ep = (time.time() - t0) / 150.0
        with open(out_j, "w") as f:
            json.dump({"best_acc": best_acc, "sec_per_epoch": sec_ep, "storage_bytes": sbytes}, f, indent=2)
        stl_accs.append(best_acc)
        stl_times.append(sec_ep)
        del raw_s, student, bg_proj
        empty_cache(device)

    out = {
        "vgg8_orth_cos": _pack_runs(vgg_runs),
        "mobilenetv2_orth_cos": _pack_runs(mob_runs),
        "stl10_orth_cos": {
            "n_seeds": len(stl_accs),
            "mean": float(np.mean(stl_accs)),
            "std": float(np.std(stl_accs, ddof=1)),
            "per_seed": stl_accs,
            "storage_str": format_bytes(sbytes),
            "sec_per_epoch": float(np.mean(stl_times)),
        },
    }
    out_path = os.path.join(config.results_dir, "summary_unified_orth_cos.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== STAGE 1 SUMMARY: UNIFIED VAL-SELECTED orth_cos ACROSS ALL VISION BENCHMARKS ===")
    print(f"  VGG-8-BN      : Std {out['vgg8_orth_cos']['std_mean']:.2f}±{out['vgg8_orth_cos']['std_std']:.2f}% | TTA {out['vgg8_orth_cos']['tta_mean']:.2f}%")
    print(f"  MobileNetV2   : Std {out['mobilenetv2_orth_cos']['std_mean']:.2f}±{out['mobilenetv2_orth_cos']['std_std']:.2f}% | TTA {out['mobilenetv2_orth_cos']['tta_mean']:.2f}%")
    print(f"  STL-10 (64x64): Top-1 {out['stl10_orth_cos']['mean']:.2f}±{out['stl10_orth_cos']['std']:.2f}% ({out['stl10_orth_cos']['storage_str']})")
    return out


def stage_val_r128_opt(config: Config) -> dict[str, Any]:
    """Strict 45k/5k validation screen of orth_cos at r=128 and lam_bg=8.0 (zero test peeking)."""
    print("\n" + "=" * 96)
    print("STAGE 2: STRICT 5K-VAL OPTIMIZATION (orth_cos r=128 & lam_bg=8.0, 2 seeds [42, 123])")
    print("=" * 96, flush=True)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    val_seeds = [42, 123]
    base_kw = dict(
        method="csd_rel", quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=10,
        bussgang_mode="orth_cos", bussgang_orth_weight=1.0,
        val_fraction=0.1, val_split_seed=0,
    )
    candidates = [
        ("val_dual_cos_r128_l5", dict(r=128, lam_bussgang=5.0)),
        ("val_dual_cos_r64_l8", dict(r=64, lam_bussgang=8.0)),
        ("val_dual_cos_r128_l8", dict(r=128, lam_bussgang=8.0)),
    ]
    rows = {}
    for tag, spec in candidates:
        runs = [_run_if_missing(config, td56, tag=tag, seed=s, epochs=100, **{**base_kw, **spec}) for s in val_seeds]
        va = [r["best_val_acc"] for r in runs]
        rows[tag] = {
            "val_mean": float(np.mean(va)),
            "val_std": float(np.std(va, ddof=1)),
            "per_seed_val": va,
            "spec": spec,
        }

    best_tag = max(rows.keys(), key=lambda k: rows[k]["val_mean"])
    best_val = rows[best_tag]["val_mean"]
    prev_val = 71.87  # val_dual_l5_cos
    out: dict[str, Any] = {
        "prev_val_winner": {"tag": "val_dual_l5_cos", "val_mean": prev_val},
        "candidates": rows,
        "best_new_tag": best_tag,
        "best_new_val": best_val,
    }

    # If a new candidate strictly beats 71.87% on 5k val, confirm on 5 fresh unseen test seeds [2025..2029]!
    if best_val > prev_val:
        print(f"\n>>> NEW 5K-VAL WINNER: {best_tag} ({best_val:.2f}% > {prev_val:.2f}%)! Confirming on 5 fresh unseen seeds [2025..2029]! <<<", flush=True)
        fresh_seeds = [2025, 2026, 2027, 2028, 2029]
        spec = rows[best_tag]["spec"]
        full_kw = dict(
            method="csd_rel", quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
            bussgang_mode="orth_cos", bussgang_orth_weight=1.0, **spec,
        )
        fresh_runs = [_run_if_missing(config, td56, tag=f"fresh5_{best_tag}", seed=s, epochs=200, **full_kw) for s in fresh_seeds]
        out["fresh5_confirmed"] = _pack_runs(fresh_runs)

    out_path = os.path.join(config.results_dir, "summary_val_r128_opt.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== STAGE 2 SUMMARY: 5K-VAL r=128 / lam_bg=8.0 SCREEN ===")
    print(f"  [Prev Winner] val_dual_l5_cos (r=64, lam=5): Val {prev_val:.2f}%")
    for tag, st in rows.items():
        print(f"  {tag:<24s}: Val {st['val_mean']:.2f}±{st['val_std']:.2f}% ({st['per_seed_val']})")
    if "fresh5_confirmed" in out:
        fc = out["fresh5_confirmed"]
        print(f"  [FRESH-5 CONFIRMED] {best_tag}: Std {fc['std_mean']:.2f}±{fc['std_std']:.2f}% | Last {fc['last_mean']:.2f}% | TTA {fc['tta_mean']:.2f}%")
    return out


def stage_crd_240_3seed(config: Config) -> dict[str, Any]:
    """Complete full 3-seed [42, 123, 456] standard 240-epoch CRD-protocol table."""
    print("\n" + "=" * 96)
    print("STAGE 3: FULL 3-SEED STANDARD 240-EPOCH CRD-PROTOCOL TABLE (BS=64, lr=0.05, MultiStep [150,180,210])")
    print("=" * 96, flush=True)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    seeds3 = [42, 123, 456]
    crd_common = dict(epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep")

    specs = [
        ("crd_simhash_dual_r64", dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
            bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0,
        )),
        ("crd_simhash_r64", dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        )),
        ("crd_baseline", dict(method="baseline")),
        ("crd_kd_online", dict(method="kd_online", kd_alpha=0.9, kd_temp=4.0)),
        ("crd_sp_online", dict(method="sp_online", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20)),
        ("crd_dist_online", dict(method="dist_online", kd_temp=4.0, dist_scale_t2=True)),
        ("crd_dkd_b2_online", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=2.0, warmup_epochs=20)),
        ("crd_crd_online", dict(method="crd_online", crd_beta=0.8)),
    ]

    out: dict[str, Any] = {"protocol": "240 ep, BS=64, lr=0.05, MultiStep [150,180,210], 3 seeds [42,123,456]", "methods": {}}
    out_path = os.path.join(config.results_dir, "summary_crd_240_full3seed.json")
    for tag, kw in specs:
        runs = [_run_if_missing(config, td56, tag=tag, seed=s, **{**crd_common, **kw}) for s in seeds3]
        out["methods"][tag] = _pack_runs(runs)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    print("\n=== FULL 3-SEED STANDARD 240-EPOCH CRD PROTOCOL SUMMARY ===")
    for tag, st in out["methods"].items():
        print(
            f"  {tag:<24s} (n={st['n_seeds']}) | Std {st['std_mean']:5.2f}±{st['std_std']:.2f}% | "
            f"Last {st['last_mean']:5.2f}% | TTA {st['tta_mean']:5.2f}% | "
            f"{st['storage_str']:>9s} | {st['sec_per_epoch']:.2f}s/ep"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", default="unified_and_val",
        choices=["unified_orth_cos", "val_r128_opt", "unified_and_val", "crd_240_3seed", "all"],
    )
    args = parser.parse_args()
    config = Config()

    if args.stage in ("unified_orth_cos", "unified_and_val", "all"):
        stage_unified_orth_cos(config)
    if args.stage in ("val_r128_opt", "unified_and_val", "all"):
        stage_val_r128_opt(config)
    if args.stage in ("crd_240_3seed", "all"):
        stage_crd_240_3seed(config)


if __name__ == "__main__":
    main()
