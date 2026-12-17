"""Phase 2 Final Multi-Seed Benchmark Suite (Strict IEEE FP32, Matched Seeds, Final-Epoch Top-1).

All hyperparameters are locked strictly from the 45k/5k CIFAR-100 validation screen
(`results/summary_phase2_val_fp32.json`, zero test peeking) BEFORE running this script.

Stages:
  - ``r56_r20_core``   : Primary 240-ep CRD ResNet-56 -> ResNet-20 (CE, locked 2-bit r=64 & r=32,
                         upgraded 1-bit r=64, Rel-Only, Pointwise-Only, Wang TPAMI LSH-BCE,
                         FP16 PCA Dual Oracle, Class-Mean Control, Within-Class-Shuffled Control)
  - ``r56_r20_online`` : Fair strict-FP32 online baselines on exact same 240-ep CRD protocol
                         (Online KD, DKD, DIST, Online FP32 Relational [Same Loss], True Tung & Mori SP)
  - ``r32x4_r8x4``     : Standard peer-recognized RepDistiller pair ResNet-32x4 -> ResNet-8x4 (240-ep CRD)
  - ``mobilenet``      : Cross-architecture ResNet-32x4 -> MobileNetV2-CIFAR (100 ep, Cosine)
  - ``pareto``         : Genuine multi-point storage Pareto frontier (1-bit r=16..128, 2-bit r=16..64,
                         INT8 r=8, FP16 r=64, 100 ep, 3 matched seeds)
  - ``stl10``          : STL-10 64x64 ResNet-56 -> ResNet-20 (150 ep, strict FP32, 3 matched seeds)
  - ``probe``          : Held-out student-to-teacher Ridge + Procrustes + Gram linear probe
                         (replaces Proposition 3's flawed teacher-to-teacher check)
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
    make_pca_rand_orth_matrix,
    quantize_fingerprints,
)
from simhash_csd.data import FastCIFAR100TensorLoader
from simhash_csd.models import get_model
from simhash_csd.trainer import evaluate_model, prepare_teacher_cache, train_student
from simhash_csd.utils import empty_cache, format_bytes, set_seed, sync_device
from scripts.eval_student_linear_probe import run_probe_suite
from scripts.run_pre_colab_local_suite import _load_stl10_tensors, _within_class_shuffle_teacher_data


STL_MEAN = (0.4467, 0.4398, 0.4066)
STL_STD = (0.2603, 0.2566, 0.2713)


def _paired_welch(a: list[float], b: list[float]) -> dict[str, float]:
    aa, bb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    delta = float(aa.mean() - bb.mean())
    wp = float(stats.ttest_ind(aa, bb, equal_var=False).pvalue) if len(aa) > 1 and len(bb) > 1 else 1.0
    pp = float(stats.ttest_rel(aa, bb).pvalue) if len(aa) == len(bb) and len(aa) > 1 else 1.0
    return {"delta_pp": round(delta, 2), "welch_p": round(wp, 5), "paired_p": round(pp, 5)}


def _pack(runs: list[dict[str, Any]]) -> dict[str, Any]:
    finals = [float(r["last_test_acc"]) for r in runs]
    bests = [float(r["best_test_acc"]) for r in runs]
    ttas = [float(r["tta_test_acc"]) for r in runs if r.get("tta_test_acc") is not None]
    return {
        "n_seeds": len(runs),
        "final_mean": round(float(np.mean(finals)), 2),
        "final_std": round(float(np.std(finals, ddof=1)), 2) if len(finals) > 1 else 0.0,
        "best_mean": round(float(np.mean(bests)), 2),
        "best_std": round(float(np.std(bests, ddof=1)), 2) if len(bests) > 1 else 0.0,
        "tta_mean": round(float(np.mean(ttas)), 2) if ttas else None,
        "per_seed_final": [round(x, 2) for x in finals],
        "per_seed_best": [round(x, 2) for x in bests],
        "storage_bytes": int(runs[0]["storage_bytes"]),
        "storage_str": runs[0]["storage_str"],
        "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
    }


def _config_hash(
    cfg: Config,
    student_arch: str,
    teacher_arch: str,
    teacher_ckpt: str,
    seed: int,
    epochs: int,
    kwargs: dict[str, Any],
) -> str:
    sig = {
        "student_arch": student_arch,
        "teacher_arch": teacher_arch,
        "teacher_ckpt": os.path.basename(teacher_ckpt),
        "seed": seed,
        "epochs": epochs,
        "use_amp": bool(cfg.use_amp),
        "kwargs": kwargs,
    }
    return hashlib.sha1(json.dumps(sig, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


def _run_if_missing(
    cfg: Config,
    teacher_data: dict[str, Any] | None,
    student_arch: str,
    teacher_arch: str,
    teacher_ckpt: str,
    tag: str,
    seed: int,
    epochs: int,
    save_last_ckpt: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    chash = _config_hash(cfg, student_arch, teacher_arch, teacher_ckpt, seed, epochs, kwargs)
    hist_path = os.path.join(cfg.results_dir, f"{tag}_{student_arch}_s{seed}_e{epochs}_history.json")
    last_ckpt_path = os.path.join(cfg.results_dir, f"{tag}_{student_arch}_s{seed}_e{epochs}_last.pth")
    if os.path.exists(hist_path) and (not save_last_ckpt or os.path.exists(last_ckpt_path)):
        with open(hist_path) as f:
            h = json.load(f)
        if h.get("last_test_acc") is not None and h.get("config_hash") == chash:
            print(
                f"[SKIP] {tag} ({student_arch}) s{seed}: Final {h['last_test_acc']:.2f}% | "
                f"Best {h['best_test_acc']:.2f}% | {h['storage_str']} | {h['sec_per_epoch']:.2f}s/ep",
                flush=True,
            )
            return h
        elif h.get("last_test_acc") is not None and h.get("config_hash") != chash:
            print(f"[RE-RUN] Config hash changed for {tag} s{seed} (saved={h.get('config_hash')}, now={chash})", flush=True)
    h = train_student(
        config=cfg,
        student_arch=student_arch,
        teacher_arch=teacher_arch,
        teacher_ckpt=teacher_ckpt,
        teacher_data=teacher_data,
        epochs=epochs,
        seed=seed,
        tag=tag,
        save_ckpt=False,
        save_last_ckpt=save_last_ckpt,
        **kwargs,
    )
    h["config_hash"] = chash
    with open(hist_path, "w") as f:
        json.dump(h, f, indent=2)
    return h


def _dual_base(lam_rel: float, lam_bp: float, warmup: int) -> dict[str, Any]:
    return dict(
        method="csd_rel",
        orthogonal=True,
        center=True,
        use_multi_layer=False,
        use_pca_rand_orth=True,
        tau_rel=0.15,
        warmup_epochs=warmup,
        lam_rel=lam_rel,
        bussgang_mode="orth_cos",
        lam_bussgang=lam_bp,
        bussgang_orth_weight=0.0,
        bussgang_orth_param="matrix_exp",
        proj_weight_decay=0.0,
    )


def run_r56_r20_stage(
    cfg: Config,
    stage: str,
    seeds: list[int],
    lam_bp: float,
    lam_bp_r32: float,
    lam_bp_1bit: float,
    lam_bp_fp16: float,
    kd_alpha: float,
    dkd_beta: float,
    dist_beta: float,
    dist_gamma: float,
    only: set[str] | None = None,
) -> dict[str, Any]:
    set_seed(42)
    t_ckpt = "results/teacher_resnet56_s42.pth"
    td56 = prepare_teacher_cache(cfg, teacher_arch="resnet56", teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)
    td56_shuf = _within_class_shuffle_teacher_data(td56, seed=2026)

    crd_kw = dict(batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep")
    probe_tags = {
        "p2_crd_ce",
        "p2_crd_1bit_r64_rel",
        "p2_crd_1bit_r64_dual",
        "p2_crd_2bit_r32_dual",
        "p2_crd_2bit_r64_dual",
        "p2_crd_2bit_r64_pt",
        "p2_crd_fp16_pca_r64_dual",
    }

    core_specs: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("p2_crd_ce", dict(method="baseline"), td56),
        ("p2_crd_2bit_r64_dual", {**_dual_base(5.0, lam_bp, 20), "r": 64, "quant": "2bit_lloyd"}, td56),
        ("p2_crd_2bit_r32_dual", {**_dual_base(5.0, lam_bp_r32, 20), "r": 32, "quant": "2bit_lloyd"}, td56),
        ("p2_crd_1bit_r64_dual", {**_dual_base(5.0, lam_bp_1bit, 20), "r": 64, "quant": "1bit", "use_pca_rand_orth": False}, td56),
        ("p2_crd_1bit_r128_dual", {**_dual_base(5.0, lam_bp_1bit, 20), "r": 128, "quant": "1bit", "use_pca_rand_orth": False}, td56),
        ("p2_crd_1bit_r64_rel", dict(method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True, use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20), td56),
        ("p2_crd_2bit_r64_pt", {**_dual_base(0.0, lam_bp, 20), "r": 64, "quant": "2bit_lloyd"}, td56),
        ("p2_crd_2bit_r64_rel", dict(method="csd_rel", r=64, quant="2bit_lloyd", orthogonal=True, center=True, use_multi_layer=False, use_pca_rand_orth=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20), td56),
        ("p2_crd_2bit_r64_unconstrained", {**_dual_base(5.0, lam_bp, 20), "r": 64, "quant": "2bit_lloyd", "bussgang_mode": "linear_cos", "bussgang_orth_param": "soft"}, td56),
        ("p2_crd_lsh_bce_r64", dict(method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True, use_multi_layer=False, lam_rel=0.0, tau_rel=0.15, warmup_epochs=20, bussgang_mode="orth_bce", lam_bussgang=5.0, bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0, bussgang_bce_temp=0.5), td56),
        ("p2_crd_fp16_pca_r64_dual", {**_dual_base(5.0, lam_bp_fp16, 20), "r": 64, "quant": "fp16"}, td56),
        ("p2_crd_offline_8view_dkd", dict(method="offline_dkd_oracle", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=dkd_beta, warmup_epochs=20), td56),
        ("p2_crd_ctrl_class_mean", {**_dual_base(5.0, lam_bp, 20), "r": 64, "quant": "2bit_lloyd", "class_mean_control": True}, td56),
        ("p2_crd_ctrl_within_shuf", {**_dual_base(5.0, lam_bp, 20), "r": 64, "quant": "2bit_lloyd"}, td56_shuf),
    ]
    online_specs: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("p2_crd_kd_online", dict(method="kd_online", kd_alpha=kd_alpha, kd_temp=4.0), td56),
        ("p2_crd_dkd_online", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=dkd_beta, warmup_epochs=20), td56),
        ("p2_crd_dist_online", dict(method="dist_online", kd_temp=4.0, dist_beta=dist_beta, dist_gamma=dist_gamma, dist_scale_t2=True), td56),
        ("p2_crd_online_fp32_rel", dict(method="online_fp32_rel", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20), td56),
        ("p2_crd_online_fp32_dual", dict(method="online_fp32_dual", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20, bussgang_mode="orth_cos", lam_bussgang=lam_bp_fp16, bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0), td56),
        ("p2_crd_tung_sp_online", dict(method="tung_sp_online", tung_sp_gamma=3000.0), td56),
    ]

    specs = core_specs if stage == "r56_r20_core" else online_specs
    if only:
        specs = [s for s in specs if s[0] in only]

    out_path = os.path.join(cfg.results_dir, "summary_phase2_crd_r56_r20_fp32.json")
    summary: dict[str, Any] = {
        "protocol": "CIFAR-100 ResNet-56 (72.50%) -> ResNet-20, 240 ep CRD (BS=64, lr=0.05, MultiStep [150,180,210]), strict IEEE FP32",
        "seeds": seeds,
        "locked_hps": {
            "lam_rel": 5.0,
            "lam_bp": lam_bp,
            "lam_bp_r32": lam_bp_r32,
            "lam_bp_1bit": lam_bp_1bit,
            "lam_bp_fp16": lam_bp_fp16,
            "kd_alpha": kd_alpha,
            "dkd_beta": dkd_beta,
            "dist_beta": dist_beta,
            "dist_gamma": dist_gamma,
        },
        "methods": {},
    }
    if os.path.exists(out_path):
        prev = json.load(open(out_path))
        summary["methods"].update(prev.get("methods", {}))

    for tag, kw, tdata in specs:
        runs = [
            _run_if_missing(
                cfg, tdata, "resnet20", "resnet56", t_ckpt, tag=tag, seed=s, epochs=240,
                save_last_ckpt=(tag in probe_tags and s == 42),
                **crd_kw, **kw,
            )
            for s in seeds
        ]
        summary["methods"][tag] = _pack(runs)
        if "p2_crd_2bit_r64_dual" in summary["methods"]:
            ref = summary["methods"]["p2_crd_2bit_r64_dual"]["per_seed_final"]
            summary["vs_2bit_r64_final"] = {
                k: _paired_welch(ref, v["per_seed_final"])
                for k, v in summary["methods"].items()
                if k != "p2_crd_2bit_r64_dual" and len(v["per_seed_final"]) == len(ref)
            }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    return summary


def run_r32x4_r8x4_stage(
    cfg: Config,
    seeds: list[int],
    lam_bp: float,
    kd_alpha: float,
    dkd_beta: float,
    dist_beta: float,
    dist_gamma: float,
    only: set[str] | None = None,
) -> dict[str, Any]:
    set_seed(42)
    t_ckpt = "results/teacher_resnet32x4_s42.pth"
    td32 = prepare_teacher_cache(cfg, teacher_arch="resnet32x4", teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)
    crd_kw = dict(batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep")

    specs: list[tuple[str, dict[str, Any]]] = [
        ("p2_r8x4_ce", dict(method="baseline")),
        ("p2_r8x4_2bit_r64_dual", {**_dual_base(5.0, lam_bp, 20), "r": 64, "quant": "2bit_lloyd"}),
        ("p2_r8x4_2bit_r128_dual", {**_dual_base(5.0, lam_bp, 20), "r": 128, "quant": "2bit_lloyd"}),
        ("p2_r8x4_1bit_r128_dual", {**_dual_base(5.0, lam_bp, 20), "r": 128, "quant": "1bit"}),
        ("p2_r8x4_2bit_r128_pt", {**_dual_base(0.0, lam_bp, 20), "r": 128, "quant": "2bit_lloyd"}),
        ("p2_r8x4_fp16_pca_r128_dual", {**_dual_base(5.0, lam_bp, 20), "r": 128, "quant": "fp16"}),
        ("p2_r8x4_kd_online", dict(method="kd_online", kd_alpha=kd_alpha, kd_temp=4.0)),
        ("p2_r8x4_dkd_online", dict(method="dkd_online", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=dkd_beta, warmup_epochs=20)),
        ("p2_r8x4_dist_online", dict(method="dist_online", kd_temp=4.0, dist_beta=dist_beta, dist_gamma=dist_gamma, dist_scale_t2=True)),
        ("p2_r8x4_online_fp32_rel", dict(method="online_fp32_rel", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20)),
    ]
    if only:
        specs = [s for s in specs if s[0] in only]

    out_path = os.path.join(cfg.results_dir, "summary_phase2_crd_r32x4_r8x4_fp32.json")
    summary: dict[str, Any] = {
        "protocol": "CIFAR-100 ResNet-32x4 (78.58%, 28.42 MB) -> ResNet-8x4 (4.70 MB), 240 ep CRD, strict IEEE FP32",
        "seeds": seeds,
        "methods": {},
    }
    if os.path.exists(out_path):
        summary["methods"].update(json.load(open(out_path)).get("methods", {}))

    for tag, kw in specs:
        runs = [
            _run_if_missing(cfg, td32, "resnet8x4", "resnet32x4", t_ckpt, tag=tag, seed=s, epochs=240, **crd_kw, **kw)
            for s in seeds
        ]
        summary["methods"][tag] = _pack(runs)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def run_mobilenet_stage(
    cfg: Config,
    seeds: list[int],
    lam_bp: float,
    kd_alpha: float,
    dist_beta: float,
    dist_gamma: float,
    only: set[str] | None = None,
) -> dict[str, Any]:
    set_seed(42)
    t_ckpt = "results/teacher_resnet32x4_s42.pth"
    td32 = prepare_teacher_cache(cfg, teacher_arch="resnet32x4", teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)
    specs: list[tuple[str, dict[str, Any]]] = [
        ("p2_mob_ce", dict(method="baseline")),
        ("p2_mob_2bit_r64_dual", {**_dual_base(5.0, lam_bp, 10), "r": 64, "quant": "2bit_lloyd"}),
        ("p2_mob_2bit_r32_dual", {**_dual_base(5.0, lam_bp, 10), "r": 32, "quant": "2bit_lloyd"}),
        ("p2_mob_1bit_r64_dual", {**_dual_base(5.0, lam_bp, 10), "r": 64, "quant": "1bit"}),
        ("p2_mob_kd_online", dict(method="kd_online", kd_alpha=kd_alpha, kd_temp=4.0)),
        ("p2_mob_dist_online", dict(method="dist_online", kd_temp=4.0, dist_beta=dist_beta, dist_gamma=dist_gamma, dist_scale_t2=True)),
    ]
    if only:
        specs = [s for s in specs if s[0] in only]

    out_path = os.path.join(cfg.results_dir, "summary_phase2_mobilenet_fp32.json")
    summary: dict[str, Any] = {
        "protocol": "CIFAR-100 ResNet-32x4 (28.42 MB, C_T=256) -> MobileNetV2-CIFAR (C_S=160), 100 ep Cosine, strict FP32",
        "seeds": seeds,
        "methods": {},
    }
    if os.path.exists(out_path):
        summary["methods"].update(json.load(open(out_path)).get("methods", {}))

    for tag, kw in specs:
        runs = [
            _run_if_missing(cfg, td32, "mobilenetv2", "resnet32x4", t_ckpt, tag=tag, seed=s, epochs=100, **kw)
            for s in seeds
        ]
        summary["methods"][tag] = _pack(runs)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def run_pareto_stage(
    cfg: Config,
    seeds: list[int],
    lam_bp: float,
    lam_bp_1bit: float,
    kd_alpha: float,
    only: set[str] | None = None,
) -> dict[str, Any]:
    set_seed(42)
    t_ckpt = "results/teacher_resnet56_s42.pth"
    td56 = prepare_teacher_cache(cfg, teacher_arch="resnet56", teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)
    specs: list[tuple[str, dict[str, Any]]] = [
        ("p2_par_ce", dict(method="baseline")),
        ("p2_par_1bit_r16", {**_dual_base(5.0, lam_bp_1bit, 10), "r": 16, "quant": "1bit"}),
        ("p2_par_1bit_r32", {**_dual_base(5.0, lam_bp_1bit, 10), "r": 32, "quant": "1bit"}),
        ("p2_par_1bit_r64", {**_dual_base(5.0, lam_bp_1bit, 10), "r": 64, "quant": "1bit", "use_pca_rand_orth": False}),
        ("p2_par_1bit_r128", {**_dual_base(5.0, lam_bp_1bit, 10), "r": 128, "quant": "1bit", "use_pca_rand_orth": False}),
        ("p2_par_2bit_r16", {**_dual_base(5.0, lam_bp, 10), "r": 16, "quant": "2bit_lloyd"}),
        ("p2_par_2bit_r32", {**_dual_base(5.0, lam_bp, 10), "r": 32, "quant": "2bit_lloyd"}),
        ("p2_par_2bit_r64", {**_dual_base(5.0, lam_bp, 10), "r": 64, "quant": "2bit_lloyd"}),
        ("p2_par_int8_r8", {**_dual_base(5.0, lam_bp, 10), "r": 8, "quant": "int8"}),
        ("p2_par_fp16_r64", {**_dual_base(5.0, lam_bp, 10), "r": 64, "quant": "fp16"}),
        ("p2_par_kd_online", dict(method="kd_online", kd_alpha=kd_alpha, kd_temp=4.0)),
    ]
    if only:
        specs = [s for s in specs if s[0] in only]

    out_path = os.path.join(cfg.results_dir, "summary_phase2_pareto_e100_fp32.json")
    summary: dict[str, Any] = {
        "protocol": "CIFAR-100 ResNet-56 -> ResNet-20 storage Pareto frontier, 100 ep Cosine BS=128, strict FP32",
        "seeds": seeds,
        "methods": {},
    }
    if os.path.exists(out_path):
        summary["methods"].update(json.load(open(out_path)).get("methods", {}))

    for tag, kw in specs:
        runs = [
            _run_if_missing(cfg, td56, "resnet20", "resnet56", t_ckpt, tag=tag, seed=s, epochs=100, **kw)
            for s in seeds
        ]
        summary["methods"][tag] = _pack(runs)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def run_stl10_stage(
    cfg: Config,
    seeds: list[int],
    lam_bp: float,
    kd_alpha: float,
    epochs: int = 150,
    only: set[str] | None = None,
) -> dict[str, Any]:
    device = cfg.device
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)
    t_ckpt = os.path.join(cfg.results_dir, "stl10_teacher_resnet56.pth")
    feat_path = os.path.join(cfg.results_dir, "stl10_teacher_feats.pt")
    t_info = json.load(open(os.path.join(cfg.results_dir, "stl10_teacher_resnet56_history.json")))
    tdata = torch.load(feat_path, map_location="cpu", weights_only=False)

    f3_c = F.normalize(tdata["l3"].float() - tdata["l3"].float().mean(0, keepdim=True), dim=1)
    R64, _ = make_pca_rand_orth_matrix(f3_c, 64, seed=42)
    pack_1b = quantize_fingerprints(f3_c @ R64, mode="1bit")
    pack_2b = quantize_fingerprints(f3_c @ R64, mode="2bit_lloyd")
    sk_1b = dequantize_fingerprints(pack_1b, device=device)
    sk_2b = dequantize_fingerprints(pack_2b, device=device)
    sb_1b = compute_pack_bytes(pack_1b) + 4
    sb_2b = compute_pack_bytes(pack_2b) + 4

    specs = [
        ("ce", 0),
        ("kd_online", int(t_info["size_bytes"])),
        ("online_fp32_rel", int(t_info["size_bytes"])),
        ("1bit_r64_dual", sb_1b),
        ("2bit_r64_dual", sb_2b),
    ]
    if only:
        specs = [s for s in specs if s[0] in only]

    out_path = os.path.join(cfg.results_dir, "summary_phase2_stl10_fp32.json")
    summary: dict[str, Any] = {
        "protocol": f"STL-10 64x64 ResNet-56 ({t_info['best_acc']:.2f}%) -> ResNet-20, {epochs} ep, strict FP32",
        "seeds": seeds,
        "methods": {},
    }
    if os.path.exists(out_path):
        summary["methods"].update(json.load(open(out_path)).get("methods", {}))

    for mkey, sb in specs:
        runs = []
        for seed in seeds:
            out_j = os.path.join(cfg.results_dir, f"p2_stl10_{mkey}_s{seed}_e{epochs}.json")
            if os.path.exists(out_j):
                h = json.load(open(out_j))
                print(f"[SKIP STL-10] {mkey} s{seed}: Final {h['last_test_acc']:.2f}% | Best {h['best_test_acc']:.2f}%", flush=True)
                runs.append(h)
                continue

            set_seed(seed)
            student = get_model("resnet20", num_classes=10).to(device)
            bg_proj = (
                BussgangProjector(64, 64, orth_param="matrix_exp").to(device)
                if mkey in ("1bit_r64_dual", "2bit_r64_dual")
                else None
            )
            if bg_proj is not None:
                opt = optim.SGD(
                    [
                        {"params": list(student.parameters()), "weight_decay": 5e-4},
                        {"params": list(bg_proj.parameters()), "weight_decay": 0.0},
                    ],
                    lr=0.1, momentum=0.9,
                )
            else:
                opt = optim.SGD(student.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
            sched = CosineAnnealingLR(opt, T_max=epochs)
            tr_loader = FastCIFAR100TensorLoader(
                x_tr, y_tr, STL_MEAN, STL_STD, batch_size=64, shuffle=True, augment=True,
                return_index=True, device=device,
            )
            te_loader = FastCIFAR100TensorLoader(
                x_te, y_te, STL_MEAN, STL_STD, batch_size=128, shuffle=False, augment=False,
                return_index=False, device=device,
            )
            teacher = None
            if mkey in ("kd_online", "online_fp32_rel"):
                teacher = get_model("resnet56", num_classes=10).to(device)
                teacher.load_state_dict(torch.load(t_ckpt, map_location=device, weights_only=True))
                teacher.eval()
                for p in teacher.parameters():
                    p.requires_grad = False

            ema_s = torch.zeros(1, 64, device=device)
            ema_t = torch.zeros(1, 64, device=device)
            ema_init = False
            best_acc, last_acc = 0.0, 0.0
            sync_device(device)
            t0 = torch.cuda.Event(enable_timing=True) if False else None  # noqa: F841
            import time
            t_start = time.time()

            for ep in range(1, epochs + 1):
                student.train()
                if bg_proj is not None:
                    bg_proj.train()
                w_scale = min(1.0, ep / 15.0)
                for x, y, idx in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    if mkey in ("ce", "kd_online"):
                        logits = student(x)
                        if mkey == "ce":
                            loss = F.cross_entropy(logits, y)
                        else:
                            assert teacher is not None
                            with torch.no_grad():
                                t_logits = teacher(x)
                            kd = F.kl_div(
                                F.log_softmax(logits / 4.0, dim=1),
                                F.softmax(t_logits / 4.0, dim=1),
                                reduction="batchmean",
                            ) * 16.0
                            loss = (1.0 - kd_alpha) * F.cross_entropy(logits, y) + kd_alpha * kd
                    else:
                        logits, fmap = student(x, return_features=True)
                        f_s = F.adaptive_avg_pool2d(fmap.float(), (1, 1)).flatten(1)
                        with torch.no_grad():
                            bm = f_s.mean(0, keepdim=True)
                            if not ema_init:
                                ema_s.copy_(bm)
                            else:
                                ema_s.mul_(0.9).add_(bm, alpha=0.1)
                        s_norm = center_and_normalize(f_s, ema_s)
                        ce = F.cross_entropy(logits, y)
                        if mkey == "online_fp32_rel":
                            assert teacher is not None
                            with torch.no_grad():
                                _, t_fmap = teacher(x, return_features=True)
                                f_t = F.adaptive_avg_pool2d(t_fmap.float(), (1, 1)).flatten(1)
                                bmt = f_t.mean(0, keepdim=True)
                                if not ema_init:
                                    ema_t.copy_(bmt)
                                else:
                                    ema_t.mul_(0.9).add_(bmt, alpha=0.1)
                            t_norm = center_and_normalize(f_t, ema_t)
                            loss = ce + (w_scale * 5.0) * csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=0.15)
                        else:
                            is_1b = (mkey == "1bit_r64_dual")
                            sk = sk_1b if is_1b else sk_2b
                            assert bg_proj is not None
                            l_rel = csd_jl_relational_loss(s_norm, sk[idx], is_1bit=is_1b, tau=0.15)
                            l_bg = bussgang_1bit_loss(bg_proj, s_norm, sk[idx], mode="orth_cos", orth_weight=0.0)
                            loss = ce + w_scale * (5.0 * l_rel + lam_bp * l_bg)
                        ema_init = True
                    loss.backward()
                    opt.step()
                sched.step()
                _, acc = evaluate_model(student, te_loader, device, tta=False)
                last_acc = acc
                best_acc = max(best_acc, acc)

            sync_device(device)
            sec_ep = (time.time() - t_start) / epochs
            h = {
                "method": mkey,
                "seed": seed,
                "epochs": epochs,
                "last_test_acc": round(last_acc, 2),
                "best_test_acc": round(best_acc, 2),
                "tta_test_acc": None,
                "storage_bytes": sb,
                "storage_str": format_bytes(sb),
                "sec_per_epoch": round(sec_ep, 2),
            }
            with open(out_j, "w") as f:
                json.dump(h, f, indent=2)
            print(f"[STL-10 DONE] {mkey} s{seed}: Final {last_acc:.2f}% | Best {best_acc:.2f}% | {sec_ep:.2f}s/ep", flush=True)
            runs.append(h)
            del student, teacher, bg_proj
            empty_cache(device)

        summary["methods"][mkey] = _pack(runs)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def run_probe_stage(cfg: Config) -> dict[str, Any]:
    ckpts = {
        "Student-only (CE)": os.path.join(cfg.results_dir, "p2_crd_ce_resnet20_s42_e240_last.pth"),
        "1-bit Rel-Only (r=64)": os.path.join(cfg.results_dir, "p2_crd_1bit_r64_rel_resnet20_s42_e240_last.pth"),
        "1-bit Dual (r=64)": os.path.join(cfg.results_dir, "p2_crd_1bit_r64_dual_resnet20_s42_e240_last.pth"),
        "2-bit Dual (r=32, 8B)": os.path.join(cfg.results_dir, "p2_crd_2bit_r32_dual_resnet20_s42_e240_last.pth"),
        "2-bit Dual (r=64, 16B)": os.path.join(cfg.results_dir, "p2_crd_2bit_r64_dual_resnet20_s42_e240_last.pth"),
        "2-bit Pointwise-Only (r=64)": os.path.join(cfg.results_dir, "p2_crd_2bit_r64_pt_resnet20_s42_e240_last.pth"),
        "FP16 PCA Dual Oracle (r=64)": os.path.join(cfg.results_dir, "p2_crd_fp16_pca_r64_dual_resnet20_s42_e240_last.pth"),
    }
    return run_probe_suite(
        teacher_arch="resnet56",
        teacher_ckpt="results/teacher_resnet56_s42.pth",
        student_arch="resnet20",
        student_ckpts=ckpts,
        out_path=os.path.join(cfg.results_dir, "summary_student_linear_probe.json"),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 Final Multi-Seed Suite (Strict IEEE FP32)")
    p.add_argument(
        "--stage",
        required=True,
        choices=["r56_r20_core", "r56_r20_online", "r32x4_r8x4", "mobilenet", "pareto", "stl10", "probe"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--lam-bp", type=float, default=15.0)
    p.add_argument("--lam-bp-r32", type=float, default=10.0)
    p.add_argument("--lam-bp-1bit", type=float, default=10.0)
    p.add_argument("--lam-bp-fp16", type=float, default=10.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--dkd-beta", type=float, default=8.0)
    p.add_argument("--dist-beta", type=float, default=1.0)
    p.add_argument("--dist-gamma", type=float, default=1.0)
    p.add_argument("--only", nargs="+", default=None)
    args = p.parse_args()

    cfg = Config()
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.results_dir = "results"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    only = set(args.only) if args.only else None

    if args.stage in ("r56_r20_core", "r56_r20_online"):
        run_r56_r20_stage(
            cfg, args.stage, args.seeds, args.lam_bp, args.lam_bp_r32, args.lam_bp_1bit, args.lam_bp_fp16,
            args.kd_alpha, args.dkd_beta, args.dist_beta, args.dist_gamma, only=only,
        )
    elif args.stage == "r32x4_r8x4":
        run_r32x4_r8x4_stage(
            cfg, args.seeds, args.lam_bp, args.kd_alpha, args.dkd_beta,
            args.dist_beta, args.dist_gamma, only=only,
        )
    elif args.stage == "mobilenet":
        run_mobilenet_stage(
            cfg, args.seeds, args.lam_bp, args.kd_alpha, args.dist_beta, args.dist_gamma, only=only,
        )
    elif args.stage == "pareto":
        run_pareto_stage(cfg, args.seeds, args.lam_bp, args.lam_bp_1bit, args.kd_alpha, only=only)
    elif args.stage == "stl10":
        run_stl10_stage(cfg, args.seeds, args.lam_bp, args.kd_alpha, only=only)
    elif args.stage == "probe":
        run_probe_stage(cfg)


if __name__ == "__main__":
    main()
