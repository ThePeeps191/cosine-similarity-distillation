"""ICML Main Confirmatory & Mechanistic Experiment Suite (Zero Leakage, Final-Epoch Only).

Clean, resumable, config-hashed experiment runner supporting:
  1. ``--stage teachers``:
       Trains fresh FINAL-epoch full-data teachers (ZERO test-epoch selection, ZERO
       intermediate test evaluation!) for CIFAR-100 R56 (200 ep), CIFAR-100 R32x4
       (120 ep), and STL-10 R56 (150 ep), while saving intermediate analysis-only
       snapshots to measure the longitudinal NC1 / Proposition 1 trajectory at ZERO
       extra teacher training cost -> ``artifacts/summary_longitudinal_nc1.json``.
  2. ``--stage fallback_and_nullspace``:
       Fast mechanistic downstream breakthrough experiments on leak-free 45k R32x4->R8x4:
       - 10% conditioning-label perturbation (separate y_cond vs clean y_train!) with
         ordinary residual vs 1-bit argmax fallback vs 1-bit min_kl fallback.
       - Classifier-Nullspace Intervention (U vs U-null-shuffle vs U-null-drop holding
         teacher softmax predictions bit-for-bit identical!).
       - Mixed-Bit Logits + Relational (M+Rel) giving direct logits relational supervision.
  3. ``--stage mobilenet``:
       Cross-architecture ResNet-32x4 -> MobileNetV2 (100 ep, Cosine, BS=128, lr=0.1)
       comparing CE, Global 2-bit, Readout L, Mixed-Bit M, Unified U.
  4. ``--stage stl10_confirm``:
       Clean FINAL-epoch STL-10 (64x64, 150 ep, 3 seeds, zero best-test peeking!)
       comparing CE, Online Rel, FP16 r=64, 1-bit r=128, 2-bit r=64, 4-bit r=32,
       INT8-angular r=16, FP16 Logits, Readout L (r=60), Unified U (r=60).
  5. ``--stage cifar_r56_confirm`` / ``--stage cifar_r32x4_confirm``:
       Locked FINAL-only confirmatory 3-seed matrices on fresh FINAL-epoch 50k teachers
       (saving `_last.pth` checkpoints for every student, evaluating test ONCE at final
       epoch!), followed by ``--stage eval_probes`` for Residual Gram, Procrustes,
       STL-10 frozen linear transfer, calibration (ECE/NLL/Brier), and Gaussian corruption.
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
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    build_csd_artifacts,
    bussgang_1bit_loss,
    center_and_normalize,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_pca_rand_orth_matrix,
    quantize_fingerprints,
    reconstruct_l3_sketches,
    zkd_loss_fn,
)
from simhash_csd.data import FastCIFAR100TensorLoader, _load_raw_cifar100, augment_cifar_batch
from simhash_csd.models import get_model
from simhash_csd.trainer import (
    evaluate_model,
    prepare_teacher_cache,
    train_student,
    train_teacher_model,
)
from simhash_csd.utils import empty_cache, format_bytes, get_model_size_bytes, set_seed, sync_device
from scripts.eval_student_linear_probe import run_probe_suite
from scripts.run_stl10_bench import STL_MEAN, STL_STD, _eval_stl, _load_stl10_tensors
from scripts.verify_icml_theory import eval_cache_distortion


CODEC_VERSION = "v3_icml_zkd"


def _file_sha1_prefix(path: str, n: int = 10) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _cfg_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def _make_perturbed_cond_labels(
    labels: torch.Tensor,
    train_indices: torch.Tensor,
    frac: float = 0.10,
    num_classes: int = 100,
    seed: int = 777,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact class-count-preserving cyclic perturbation strictly on `train_indices` (val untouched!)."""
    y = labels.detach().cpu().long().clone()
    tr_idx = train_indices.detach().cpu().long()
    rng = np.random.RandomState(seed)
    n_changed = 0
    per_class_sel: list[np.ndarray] = []
    for c in range(num_classes):
        c_rows = tr_idx[y[tr_idx] == c].numpy()
        k = int(round(frac * len(c_rows)))
        per_class_sel.append(rng.choice(c_rows, size=k, replace=False) if k > 0 else np.array([], dtype=np.int64))
    # Cyclic shift c -> (c + 1) % num_classes preserves EVERY class count identically!
    for c in range(num_classes):
        rows = per_class_sel[c]
        if len(rows) > 0:
            y[rows] = (c + 1) % num_classes
            n_changed += len(rows)
    tr_counts = torch.bincount(y[tr_idx], minlength=num_classes)
    info = {
        "n_train": int(len(tr_idx)),
        "n_changed": int(n_changed),
        "realized_frac": round(float(n_changed) / float(max(1, len(tr_idx))), 6),
        "train_class_count_min": int(tr_counts.min().item()),
        "train_class_count_max": int(tr_counts.max().item()),
    }
    return y, info


@torch.no_grad()
def _compute_nc1_pseudoinv(feats: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, float]:
    """Compute classical NC1 = (1/K) Tr(Sigma_W Sigma_B^+), trace ratio, and numerical rank of Sigma_B."""
    f = feats.detach().cpu().double()
    y = labels.detach().cpu().long()
    mu_g = f.mean(dim=0, keepdim=True)
    N, C = f.shape
    mu_c = torch.zeros(num_classes, C, dtype=torch.float64)
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for c in range(num_classes):
        m = y == c
        if m.any():
            mu_c[c] = f[m].mean(dim=0)
            counts[c] = float(m.sum().item())
    e_w = f - mu_c[y]
    sig_w = (e_w.T @ e_w) / float(N)
    d_b = mu_c - mu_g
    w_c = (counts / float(N)).unsqueeze(1)
    sig_b = (d_b * w_c).T @ d_b
    tr_w = float(torch.trace(sig_w).item())
    tr_b = float(torch.trace(sig_b).item())
    ev_b = torch.linalg.eigvalsh(sig_b).clamp(min=0.0)
    rank_b = int((ev_b > 1e-6 * ev_b.max().clamp(min=1e-12)).sum().item())
    sig_b_pinv = torch.linalg.pinv(sig_b, rcond=1e-6)
    nc1_pinv = float(torch.trace(sig_w @ sig_b_pinv).item() / float(num_classes))
    return {
        "nc1_pinv": round(nc1_pinv, 5),
        "tr_w_over_tr_b": round(tr_w / max(tr_b, 1e-12), 5),
        "sigma_b_num_rank": rank_b,
    }


def _train_stl10_final_teacher(
    cfg: Config, save_path: str, snapshot_epochs: list[int], snapshot_dir: str, epochs: int = 150, seed: int = 42,
) -> dict[str, Any]:
    """Train a clean FINAL-epoch STL-10 ResNet-56 teacher (zero test-epoch selection!)."""
    meta_path = save_path.replace(".pth", "_history.json")
    if os.path.exists(save_path) and os.path.exists(meta_path):
        print(f"[SKIP STL10 Teacher] Using existing FINAL-epoch teacher: {save_path}", flush=True)
        return json.load(open(meta_path))

    device = cfg.device
    set_seed(seed)
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)
    raw_t = get_model("resnet56", num_classes=10).to(device)
    opt = optim.SGD(raw_t.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    tr_loader = FastCIFAR100TensorLoader(x_tr, y_tr, STL_MEAN, STL_STD, batch_size=64, shuffle=True, augment=True, device=device)

    os.makedirs(snapshot_dir, exist_ok=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        raw_t.train()
        for bx, by in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(raw_t(bx), by)
            loss.backward()
            opt.step()
        sched.step()
        if ep in snapshot_epochs:
            st = {k: v.detach().cpu().clone() for k, v in raw_t.state_dict().items()}
            torch.save(st, os.path.join(snapshot_dir, f"ep{ep:03d}.pth"))
        if ep == 1 or ep % 50 == 0 or ep == epochs:
            print(f"[STL-10 FINAL Teacher R56] Ep {ep:3d}/{epochs} | {(time.time()-t0)/60:.1f}m", flush=True)

    final_acc = _eval_stl(raw_t, x_te, y_te, device)
    final_state = {k: v.detach().cpu().clone() for k, v in raw_t.state_dict().items()}
    torch.save(final_state, save_path)
    meta = {
        "arch": "resnet56", "dataset": "stl10_64x64", "epochs": epochs, "seed": seed,
        "save_final_only": True, "final_test_acc": round(final_acc, 2),
        "size_bytes": get_model_size_bytes(raw_t), "wall_minutes": round((time.time() - t0) / 60.0, 2),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[STL-10 FINAL Teacher DONE] Final Test={final_acc:.2f}% -> {save_path}", flush=True)
    del raw_t
    empty_cache(device)
    return meta


@torch.no_grad()
def _extract_stl10_teacher_cache(cfg: Config, t_ckpt: str) -> dict[str, torch.Tensor]:
    t_sha = _file_sha1_prefix(t_ckpt, 10)
    out_path = os.path.join(cfg.results_dir, f"stl10_teacher_final_feats_{t_sha}.pt")
    if os.path.exists(out_path):
        return torch.load(out_path, map_location="cpu", weights_only=False)
    set_seed(42)
    device = cfg.device
    x_tr, y_tr, _, _ = _load_stl10_tensors(img_size=64)
    mean = torch.tensor(STL_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STL_STD, device=device).view(1, 3, 1, 1)
    teacher = get_model("resnet56", num_classes=10).to(device)
    teacher.load_state_dict(torch.load(t_ckpt, map_location=device, weights_only=True))
    teacher.eval()
    N = len(x_tr)
    l2_dim, l3_dim = teacher.feature_dims
    f2_all = torch.zeros(N, l2_dim)
    f3_all = torch.zeros(N, l3_dim)
    logits_all = torch.zeros(N, 10)
    for i in range(0, N, 128):
        bx = x_tr[i : i + 128].to(device)
        s2 = torch.zeros(bx.size(0), l2_dim, device=device)
        s3 = torch.zeros(bx.size(0), l3_dim, device=device)
        sl = torch.zeros(bx.size(0), 10, device=device)
        for v in range(8):
            xv = bx if v == 0 else augment_cifar_batch(bx, pad=4, flip_prob=0.5)
            xv = (xv - mean) / std
            lg, l2, l3 = teacher(xv, return_features="multi")
            s2 += F.adaptive_avg_pool2d(l2.float(), (1, 1)).flatten(1)
            s3 += F.adaptive_avg_pool2d(l3.float(), (1, 1)).flatten(1)
            sl += lg.float()
        f2_all[i : i + 128] = (s2 / 8.0).cpu()
        f3_all[i : i + 128] = (s3 / 8.0).cpu()
        logits_all[i : i + 128] = (sl / 8.0).cpu()
    blob = {
        "l2": f2_all, "l3": f3_all, "logits": logits_all, "labels": y_tr.clone(),
        "classifier_weight": teacher.classifier_weight.detach().cpu().float(),
        "teacher_sha1": t_sha,
    }
    torch.save(blob, out_path)
    del teacher
    empty_cache(device)
    return blob


@torch.no_grad()
def analyze_longitudinal_nc1(cfg: Config) -> dict[str, Any]:
    """Compute longitudinal NC1 & Proposition 1 prediction trajectory across saved teacher snapshots."""
    device = cfg.device
    tr_imgs, tr_y = _load_raw_cifar100("./data", train=True)
    # Deterministic balanced 10,000-image CIFAR-100 probe subset (100/class) for fast clean analysis
    rng = np.random.RandomState(42)
    y_np = tr_y.numpy()
    sub_idx = np.concatenate([rng.choice(np.where(y_np == c)[0], size=100, replace=False) for c in range(100)])
    c_imgs, c_y = tr_imgs[sub_idx], tr_y[sub_idx]
    c_mean = torch.tensor(cfg.cifar_mean, device=device).view(1, 3, 1, 1)
    c_std = torch.tensor(cfg.cifar_std, device=device).view(1, 3, 1, 1)

    stl_x, stl_y, _, _ = _load_stl10_tensors(img_size=64)
    s_mean = torch.tensor(STL_MEAN, device=device).view(1, 3, 1, 1)
    s_std = torch.tensor(STL_STD, device=device).view(1, 3, 1, 1)

    specs = [
        ("cifar100_r56", "resnet56", 100, 60, os.path.join(cfg.results_dir, "snapshots_final50k_resnet56"), [1, 5, 10, 25, 50, 100, 150, 200], c_imgs, c_y, c_mean, c_std),
        ("cifar100_r32x4", "resnet32x4", 100, 124, os.path.join(cfg.results_dir, "snapshots_final50k_resnet32x4"), [1, 5, 10, 20, 40, 60, 90, 120], c_imgs, c_y, c_mean, c_std),
        ("stl10_r56", "resnet56", 10, 60, os.path.join(cfg.results_dir, "snapshots_final_stl10_r56"), [1, 10, 25, 50, 75, 100, 150], stl_x, stl_y, s_mean, s_std),
    ]

    out: dict[str, Any] = {}
    for name, arch, n_cls, r, sdir, eps, imgs, ys, mean, std in specs:
        rows = []
        for ep in eps:
            p = os.path.join(sdir, f"ep{ep:03d}.pth")
            if not os.path.exists(p):
                continue
            model = get_model(arch, num_classes=n_cls).to(device)
            model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            model.eval()
            feats = []
            corr = 0
            for i in range(0, len(imgs), 256):
                bx = (imgs[i : i + 256].to(device) - mean) / std
                lg, fm = model(bx, return_features=True)
                feats.append(F.adaptive_avg_pool2d(fm.float(), (1, 1)).flatten(1).cpu())
                corr += int(lg.argmax(dim=1).cpu().eq(ys[i : i + 256]).sum().item())
            f_all = torch.cat(feats, dim=0)
            nc = _compute_nc1_pseudoinv(f_all, ys, n_cls)
            dist = eval_cache_distortion(f_all, ys, n_cls, r, seeds=[0, 1, 2])
            row = {"epoch": ep, "train_sub_acc": round(100.0 * corr / len(ys), 2), **nc, **dist}
            rows.append(row)
            print(
                f"[Longitudinal {name}] Ep {ep:3d} | Acc={row['train_sub_acc']:5.1f}% | "
                f"NC1={row['nc1_pinv']:.4f} rho={row['rho_r']:.4f} | "
                f"Pred={row['pred_gain_proj']:.2f}x Obs={row['obs_gain_proj']:.2f}x (err={row['pred_rel_err_pct']:.2f}%)",
                flush=True,
            )
            del model
        out[name] = rows

    out_path = "artifacts/summary_longitudinal_nc1.json"
    os.makedirs("artifacts", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved longitudinal NC1 trajectory -> {out_path}", flush=True)
    return out


def run_teachers_stage(cfg: Config) -> None:
    """Train all 3 fresh FINAL-epoch teachers (zero test peeking) + longitudinal NC1 snapshots."""
    r56_ckpt = os.path.join(cfg.results_dir, "teacher50k_resnet56_final_s42.pth")
    r56_snaps = [1, 5, 10, 25, 50, 100, 150, 200]
    if not os.path.exists(r56_ckpt):
        train_teacher_model(
            cfg, arch="resnet56", epochs=200, seed=42, save_path=r56_ckpt,
            save_final_only=True, eval_test_during_train=False,
            save_snapshot_epochs=r56_snaps,
            snapshot_dir=os.path.join(cfg.results_dir, "snapshots_final50k_resnet56"),
        )
    set_seed(42)
    prepare_teacher_cache(cfg, teacher_arch="resnet56", teacher_ckpt=r56_ckpt, cache_key_by_ckpt=True)

    r32_ckpt = os.path.join(cfg.results_dir, "teacher50k_resnet32x4_final_s42.pth")
    r32_snaps = [1, 5, 10, 20, 40, 60, 90, 120]
    if not os.path.exists(r32_ckpt):
        train_teacher_model(
            cfg, arch="resnet32x4", epochs=120, seed=42, save_path=r32_ckpt,
            save_final_only=True, eval_test_during_train=False,
            save_snapshot_epochs=r32_snaps,
            snapshot_dir=os.path.join(cfg.results_dir, "snapshots_final50k_resnet32x4"),
        )
    set_seed(42)
    prepare_teacher_cache(cfg, teacher_arch="resnet32x4", teacher_ckpt=r32_ckpt, cache_key_by_ckpt=True)

    stl_ckpt = os.path.join(cfg.results_dir, "stl10_teacher_resnet56_final_s42.pth")
    stl_snaps = [1, 10, 25, 50, 75, 100, 150]
    _train_stl10_final_teacher(
        cfg, stl_ckpt, snapshot_epochs=stl_snaps,
        snapshot_dir=os.path.join(cfg.results_dir, "snapshots_final_stl10_r56"),
        epochs=150, seed=42,
    )
    _extract_stl10_teacher_cache(cfg, stl_ckpt)
    analyze_longitudinal_nc1(cfg)


def _stratified_45k_train_indices(labels: torch.Tensor, val_fraction: float = 0.1, split_seed: int = 0) -> torch.Tensor:
    y = labels.detach().cpu().numpy()
    rng = np.random.RandomState(split_seed)
    tr_list = []
    for c in sorted(np.unique(y)):
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        nv = int(round(len(ci) * val_fraction))
        tr_list.append(ci[nv:])
    return torch.from_numpy(np.sort(np.concatenate(tr_list))).long()


def run_fallback_and_nullspace_stage(cfg: Config, seeds: list[int] = [42], only: list[str] | None = None) -> None:
    """Fast high-leverage mechanistic experiments on leak-free 45k R32x4 -> R8x4 (zero test peeking)."""
    t_ckpt = os.path.join(cfg.results_dir, "teacher45k_resnet32x4_final_s42.pth")
    if not os.path.exists(t_ckpt):
        raise FileNotFoundError(f"Missing leak-free 45k teacher checkpoint: {t_ckpt}")
    t_sha = _file_sha1_prefix(t_ckpt, 10)
    set_seed(42)
    td = prepare_teacher_cache(cfg, teacher_arch="resnet32x4", teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)
    tr_idx_45k = _stratified_45k_train_indices(td["labels"], val_fraction=0.1, split_seed=0)
    y_pert10, pert_info = _make_perturbed_cond_labels(td["labels"], tr_idx_45k, frac=0.10, num_classes=100, seed=777)

    base = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, use_pca_rand_orth=True, tau_rel=0.15)
    orth = dict(bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0)
    res_g10 = {**base, **orth, "r": 124, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
    dkd_ro = {"lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}
    dkd_uni = {"lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 1.0, "sem_loss_mode": "dkd", "sem_dkd_alpha": 1.0, "sem_dkd_beta": 8.0, "sem_nckd_temp": 4.0}
    sched_kw = dict(epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep", warmup_epochs=20)

    cands: list[tuple[str, dict[str, Any]]] = [
        # 1. Matched untreated controls + 10% exact balanced conditioning-label perturbation + 1-bit fallback repair
        ("mech_r8x4_clean_ro", {**res_g10, **dkd_ro, "residual_fallback": "none"}),
        ("mech_r8x4_glob_ro", {**base, **orth, "r": 124, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **dkd_ro}),
        ("mech_r8x4_pert10_plain", {**res_g10, **dkd_ro, "cond_labels_override": y_pert10, "residual_fallback": "none"}),
        ("mech_r8x4_pert10_fb_argmax", {**res_g10, **dkd_ro, "cond_labels_override": y_pert10, "residual_fallback": "argmax"}),
        ("mech_r8x4_pert10_fb_minkl", {**res_g10, **dkd_ro, "cond_labels_override": y_pert10, "residual_fallback": "min_kl"}),
        # 2. Matched untreated Unified control + Classifier-nullspace intervention (identical softmax predictions!)
        ("mech_r8x4_clean_uni", {**res_g10, **dkd_uni, "nullspace_control": "none"}),
        ("mech_r8x4_uni_null_shuffle", {**res_g10, **dkd_uni, "nullspace_control": "shuffle"}),
        ("mech_r8x4_uni_null_drop", {**res_g10, **dkd_uni, "nullspace_control": "drop"}),
        # 3. Direct Mixed-Bit Logits + Relational supervision (M+Rel competitor!)
        ("mech_r8x4_mixed_rel", dict(method="offline_mixed_logit", r=124, quant="2bit_lloyd", residual_mode="class_residual", offline_logit_loss="dkd", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0, lam_rel=2.5, tau_rel=0.15)),
    ]
    if only:
        cands = [(t, kw) for t, kw in cands if t in set(only)]

    out_path = "artifacts/summary_icml_mechanisms_45k.json"
    summary: dict[str, Any] = {
        "teacher_ckpt": t_ckpt, "teacher_sha1": t_sha, "codec_version": CODEC_VERSION,
        "perturbation_info": pert_info, "candidates": {},
    }
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        if old.get("teacher_sha1") == t_sha:
            # Preserve previously verified entries across codec-version bumps (never silently erase!)
            summary["candidates"].update(old.get("candidates", {}))
            if old.get("codec_version") != CODEC_VERSION:
                summary["prior_codec_version"] = old.get("codec_version")

    for tag, kw in cands:
        kw_for_hash = {k: ("pert10_s777" if k == "cond_labels_override" else v) for k, v in kw.items()}
        chash = _cfg_hash({"teacher_sha1": t_sha, "codec": CODEC_VERSION, "sched": sched_kw, "kw": kw_for_hash})
        runs = []
        for s in seeds:
            hp = os.path.join(cfg.results_dir, f"{tag}_resnet8x4_s{s}_e240_history.json")
            ckpt_p = os.path.join(cfg.results_dir, f"{tag}_resnet8x4_s{s}_e240_last.pth")
            if os.path.exists(hp) and os.path.exists(ckpt_p):
                h = json.load(open(hp))
                if h.get("val_only") and h.get("best_test_acc") is None and h.get("mech_cfg_hash") == chash:
                    print(f"[SKIP] {tag} s{s} | Val Last={h['last_val_acc']:.2f}%", flush=True)
                    runs.append(h)
                    continue
            h = train_student(
                config=cfg, student_arch="resnet8x4", teacher_arch="resnet32x4", teacher_ckpt=t_ckpt,
                teacher_data=td, seed=s, sketch_seed=0, val_fraction=0.1, val_split_seed=0,
                tag=tag, save_ckpt=False, save_last_ckpt=True, save_eval_preds=True, **sched_kw, **kw,
            )
            h["mech_cfg_hash"] = chash
            with open(hp, "w") as f:
                json.dump(h, f, indent=2)
            runs.append(h)
        lasts = [float(r["last_val_acc"]) for r in runs]
        summary["candidates"][tag] = {
            "cfg_hash": chash,
            "n_seeds": len(runs),
            "val_last_mean": round(float(np.mean(lasts)), 2),
            "val_last_std": round(float(np.std(lasts, ddof=1)), 2) if len(lasts) > 1 else 0.0,
            "per_seed_val_last": [round(x, 2) for x in lasts],
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


def run_stl10_confirm_stage(cfg: Config, epochs: int = 150, seeds: list[int] = [42, 123, 456], only: list[str] | None = None) -> None:
    """Clean FINAL-epoch STL-10 (64x64) 10-arm confirmatory suite (zero best-test selection!)."""
    t_ckpt = os.path.join(cfg.results_dir, "stl10_teacher_resnet56_final_s42.pth")
    if not os.path.exists(t_ckpt):
        _train_stl10_final_teacher(
            cfg, t_ckpt, snapshot_epochs=[1, 10, 25, 50, 75, 100, 150],
            snapshot_dir=os.path.join(cfg.results_dir, "snapshots_final_stl10_r56"),
            epochs=epochs, seed=42,
        )
    t_sha = _file_sha1_prefix(t_ckpt, 10)
    td = _extract_stl10_teacher_cache(cfg, t_ckpt)
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)
    device = cfg.device

    # Pre-build artifacts with fixed sketch_seed=0
    f3 = td["l3"].float()
    c_l2 = F.normalize(f3 - f3.mean(0, keepdim=True), p=2, dim=1)

    def _mk_glob_pack(r_dim: int, qmode: str) -> tuple[torch.Tensor, int]:
        R, _ = make_pca_rand_orth_matrix(c_l2, r_dim, seed=0)
        pk = quantize_fingerprints(c_l2 @ R, mode=qmode)
        return dequantize_fingerprints(pk, device=device), compute_pack_bytes(pk) + 4

    art_res = build_csd_artifacts(
        td, num_classes=10, r=60, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        save_classifier_readout=True, seed=0,
    )
    fp_res, z_res = reconstruct_l3_sketches(art_res["sample_jl_artifacts"], labels=td["labels"], device=device)
    assert z_res is not None
    res_bytes = art_res["storage_bytes"]["csd_rel_l3"]
    fp16_logits = td["logits"].half().float().to(device)
    fp16_logits_bytes = compute_pack_bytes(td["logits"].half())

    t_meta = json.load(open(t_ckpt.replace(".pth", "_history.json")))
    arms: list[tuple[str, dict[str, Any]]] = [
        ("ce", dict(kind="ce")),
        ("online_fp32_rel", dict(kind="online_rel")),
        ("fp16_r64_dual", dict(kind="glob_dual", r=64, quant="fp16")),
        ("1bit_r128_dual", dict(kind="glob_dual", r=128, quant="1bit")),
        ("2bit_r64_dual", dict(kind="glob_dual", r=64, quant="2bit_lloyd")),
        ("4bit_r32_dual", dict(kind="glob_dual", r=32, quant="4bit_lloyd")),
        ("int8_ang_r16_dual", dict(kind="glob_dual", r=16, quant="int8_angular")),
        ("fp16_logits_zkd", dict(kind="fp16_logits_zkd")),
        ("res_r60_readout_zkd", dict(kind="res_readout_zkd")),
        ("res_r60_unified_zkd", dict(kind="res_unified_zkd")),
    ]

    if only:
        arms = [(t, sp) for t, sp in arms if t in set(only)]

    out_path = "artifacts/summary_icml_stl10_confirm.json"
    summary: dict[str, Any] = {
        "teacher_meta": t_meta, "teacher_sha1": t_sha, "codec_version": CODEC_VERSION,
        "epochs": epochs, "seeds": seeds, "methods": {},
    }
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        if old.get("teacher_sha1") == t_sha:
            summary["methods"].update(old.get("methods", {}))
            if old.get("codec_version") != CODEC_VERSION:
                summary["prior_codec_version"] = old.get("codec_version")

    for tag, spec in arms:
        chash = _cfg_hash({"teacher_sha1": t_sha, "codec": CODEC_VERSION, "epochs": epochs, "spec": spec})
        finals, secs, sbytes = [], [], 0
        for seed in seeds:
            rj = os.path.join(cfg.results_dir, f"icml_stl10_{tag}_s{seed}_e{epochs}.json")
            if os.path.exists(rj):
                rec = json.load(open(rj))
                if rec.get("stl_cfg_hash") == chash:
                    finals.append(float(rec["final_acc"]))
                    secs.append(float(rec["sec_per_epoch"]))
                    sbytes = int(rec["storage_bytes"])
                    print(f"[SKIP STL10 Confirm] {tag} s{seed}: Final={rec['final_acc']:.2f}%", flush=True)
                    continue

            set_seed(seed)
            student = get_model("resnet20", num_classes=10).to(device)
            extra: list[nn.Module] = []
            bg_proj: BussgangProjector | None = None
            sk_tbl: torch.Tensor | None = None
            is_1bit = False
            online_t: nn.Module | None = None

            if spec["kind"] == "ce":
                sbytes = 0
            elif spec["kind"] == "online_rel":
                online_t = get_model("resnet56", num_classes=10).to(device)
                online_t.load_state_dict(torch.load(t_ckpt, map_location=device, weights_only=True))
                online_t.eval()
                for p in online_t.parameters():
                    p.requires_grad = False
                sbytes = int(t_meta["size_bytes"])
            elif spec["kind"] == "glob_dual":
                sk_tbl, sbytes = _mk_glob_pack(spec["r"], spec["quant"])
                is_1bit = (spec["quant"] == "1bit")
                bg_proj = BussgangProjector(64, spec["r"], orth_param="matrix_exp").to(device)
                extra.append(bg_proj)
            elif spec["kind"] == "fp16_logits_zkd":
                sbytes = fp16_logits_bytes
            elif spec["kind"] == "res_readout_zkd":
                sbytes = res_bytes
            elif spec["kind"] == "res_unified_zkd":
                sbytes = res_bytes
                bg_proj = BussgangProjector(64, 60, orth_param="matrix_exp").to(device)
                extra.append(bg_proj)

            pg = [{"params": list(student.parameters()), "lr": 0.1, "weight_decay": 5e-4}]
            if extra:
                pg.append({"params": [p for m in extra for p in m.parameters()], "lr": 0.1, "weight_decay": 0.0})
            opt = optim.SGD(pg, momentum=0.9)
            sched = CosineAnnealingLR(opt, T_max=epochs)
            tr_loader = FastCIFAR100TensorLoader(
                x_tr, y_tr, STL_MEAN, STL_STD, batch_size=64, shuffle=True, augment=True,
                return_index=True, device=device,
            )
            ema_s = torch.zeros(1, 64, device=device)
            ema_t = torch.zeros(1, 64, device=device)
            ema_init = False
            ep_times = []

            for ep in range(1, epochs + 1):
                sync_device(device)
                t_ep = time.time()
                student.train()
                for m in extra:
                    m.train()
                warm = min(1.0, ep / 15.0)
                for bx, by, bidx in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    logits, l3 = student(bx, return_features=True)
                    f3_s = F.adaptive_avg_pool2d(l3.float(), (1, 1)).flatten(1)
                    logits_f = logits.float()
                    with torch.no_grad():
                        bm = f3_s.mean(0, keepdim=True)
                        if not ema_init:
                            ema_s.copy_(bm)
                            ema_init = True
                        else:
                            ema_s.mul_(0.9).add_(bm, alpha=0.1)
                    ce = F.cross_entropy(logits_f, by)
                    kind = spec["kind"]
                    if kind == "ce":
                        loss = ce
                    elif kind == "online_rel":
                        assert online_t is not None
                        with torch.no_grad():
                            _, tl3 = online_t(bx, return_features=True)
                            tf3 = F.adaptive_avg_pool2d(tl3.float(), (1, 1)).flatten(1)
                            tm = tf3.mean(0, keepdim=True)
                            ema_t.copy_(tm) if (ep == 1 and ema_t.abs().sum() == 0) else ema_t.mul_(0.9).add_(tm, alpha=0.1)
                            tn = center_and_normalize(tf3, ema_t)
                        sn = center_and_normalize(f3_s, ema_s)
                        loss = ce + (5.0 * warm) * csd_jl_relational_loss(sn, tn, is_1bit=False, tau=0.15)
                    elif kind == "glob_dual":
                        assert sk_tbl is not None and bg_proj is not None
                        sn = center_and_normalize(f3_s, ema_s)
                        tb = sk_tbl[bidx]
                        l_rel = csd_jl_relational_loss(sn, tb, is_1bit=is_1bit, tau=0.15)
                        l_pt = bussgang_1bit_loss(bg_proj, sn, tb, mode="orth_cos", orth_weight=0.0)
                        loss = ce + warm * (5.0 * l_rel + 10.0 * l_pt)
                    elif kind == "fp16_logits_zkd":
                        loss = ce + (9.0 * warm) * zkd_loss_fn(logits_f, fp16_logits[bidx], T=2.0)
                    elif kind == "res_readout_zkd":
                        loss = ce + (9.0 * warm) * zkd_loss_fn(logits_f, z_res[bidx], T=2.0)
                    elif kind == "res_unified_zkd":
                        assert bg_proj is not None
                        sn = center_and_normalize(f3_s, ema_s)
                        s_raw = f3_s - ema_s
                        tb = fp_res[bidx]
                        l_rel = csd_jl_relational_loss(sn, tb, is_1bit=False, tau=0.15)
                        l_pt = bussgang_1bit_loss(bg_proj, s_raw, tb, mode="orth_cos", orth_weight=0.0)
                        l_sem = zkd_loss_fn(logits_f, z_res[bidx], T=2.0)
                        loss = ce + warm * (2.5 * l_rel + 5.0 * l_pt + 9.0 * l_sem)
                    else:
                        raise ValueError(kind)
                    loss.backward()
                    opt.step()
                sched.step()
                sync_device(device)
                ep_times.append(time.time() - t_ep)

            # Evaluate strictly ONCE at the final epoch!
            final_acc = _eval_stl(student, x_te, y_te, device)
            sec_ep = float(np.mean(ep_times[1:])) if len(ep_times) > 1 else ep_times[0]
            rec = {
                "tag": tag, "seed": seed, "epochs": epochs, "final_acc": round(final_acc, 2),
                "sec_per_epoch": round(sec_ep, 2), "storage_bytes": sbytes, "storage_str": format_bytes(sbytes),
                "stl_cfg_hash": chash,
            }
            with open(rj, "w") as f:
                json.dump(rec, f, indent=2)
            print(f"[STL10 Confirm] {tag:<20s} s{seed} | FINAL={final_acc:.2f}% | {sec_ep:.2f}s/ep | {format_bytes(sbytes)}", flush=True)
            finals.append(final_acc)
            secs.append(sec_ep)
            del student, extra, online_t
            empty_cache(device)

        summary["methods"][tag] = {
            "n_seeds": len(finals),
            "final_mean": round(float(np.mean(finals)), 2),
            "final_std": round(float(np.std(finals, ddof=1)), 2) if len(finals) > 1 else 0.0,
            "per_seed_final": [round(x, 2) for x in finals],
            "storage_bytes": sbytes,
            "storage_str": format_bytes(sbytes),
            "sec_per_epoch": round(float(np.mean(secs)), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


def _get_cifar_confirm_registry(teacher_arch: str, student_arch: str) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]], str]:
    """Unified, trimmed Z-KD (T=2, w=9) confirmatory registry across ALL vision architectures.

    Standardizes ONE predictive loss (Z-KD, T=2, w=9) across R56->R20, R32x4->R8x4, and
    R32x4->MobileNetV2, passes explicit ``lam_rel=0.0`` on pure M (fixing silent M+Rel
    leakage), promotes M+Rel, Resid-Sparse, and U_from_M as mandatory competitive baselines,
    and trims low-ROI duplicate arms (~34% compute savings).
    """
    base = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, use_pca_rand_orth=True, tau_rel=0.15)
    orth = dict(bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0)
    pred_ro = {"lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}
    pred_uni = {"lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}
    live_kw = dict(method="zkd_online", kd_temp=2.0, kd_alpha=9.0)
    off_kw = dict(offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)
    oracle_kw = dict(method="offline_zkd_oracle", quant="fp16", kd_temp=2.0, kd_alpha=9.0)

    if student_arch == "mobilenetv2":
        sched_kw = dict(epochs=100, batch_size_override=128, lr_override=0.1, lr_schedule="cosine", warmup_epochs=10)
        r_res, r_glob = 124, 128
        res_g10 = {**base, **orth, "r": r_res, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        arms: list[tuple[str, dict[str, Any]]] = [
            ("ce", dict(method="baseline")),
            ("fp16_logits_oracle", oracle_kw),
            ("mixed_bit_logits", dict(method="offline_mixed_logit", r=r_res, quant="2bit_lloyd", residual_mode="class_residual", lam_rel=0.0, **off_kw)),
            ("mixed_rel", dict(method="offline_mixed_logit", r=r_res, quant="2bit_lloyd", residual_mode="class_residual", lam_rel=2.5, tau_rel=0.15, **off_kw)),
            ("glob_unified", {**base, **orth, "r": r_res, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "none", "bussgang_mode": "orth_cos", **pred_uni}),
            ("res_readout", {**res_g10, **pred_ro}),
            ("res_unified", {**res_g10, **pred_uni}),
            ("glob_2bit_dual", {**base, **orth, "r": r_glob, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "lam_rel": 2.5, "bussgang_mode": "orth_cos", "lam_bussgang": 5.0}),
            ("live_matched_kd", live_kw),
        ]
        return sched_kw, arms, "artifacts/summary_icml_mobilenet_confirm.json"

    sched_kw = dict(epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep", warmup_epochs=20)
    is_r56 = (teacher_arch == "resnet56")
    r_res, r_glob = (60, 64) if is_r56 else (124, 128)
    top_m_sp = 6 if is_r56 else 14
    res_g10 = {**base, **orth, "r": r_res, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
    glob_dual_w = {"lam_rel": 5.0, "lam_bussgang": 10.0} if is_r56 else {"lam_rel": 2.5, "lam_bussgang": 5.0}

    arms = [
        ("ce", dict(method="baseline")),
        ("live_matched_kd", live_kw),
        ("fp16_logits_oracle", oracle_kw),
        ("mixed_bit_logits", dict(method="offline_mixed_logit", r=r_res, quant="2bit_lloyd", residual_mode="class_residual", lam_rel=0.0, **off_kw)),
        ("mixed_rel", dict(method="offline_mixed_logit", r=r_res, quant="2bit_lloyd", residual_mode="class_residual", lam_rel=2.5, tau_rel=0.15, **off_kw)),
        ("resid_sparse", dict(method="offline_resid_sparse_kd", top_m=top_m_sp, **off_kw)),
        ("glob_readout", {**base, **orth, "r": r_res, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **pred_ro}),
        ("res_readout", {**res_g10, **pred_ro}),
        ("glob_unified", {**base, **orth, "r": r_res, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "none", "bussgang_mode": "orth_cos", **pred_uni}),
        ("res_unified", {**res_g10, **pred_uni}),
        ("res_feat_only", {**res_g10, "lam_rel": 2.5, "lam_bussgang": 5.0}),
        ("glob_2bit_dual", {**base, **orth, "r": r_glob, "quant": "2bit_lloyd", "feat_norm_mode": "center_l2", "bussgang_mode": "orth_cos", **glob_dual_w}),
        ("pre_pca_r16_ro", {**res_g10, "r": 16, "residual_pca_mode": "pre_pca", **pred_ro}),
        ("glob_r16_ro", {**base, **orth, "r": 16, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **pred_ro}),
    ]
    if is_r56:
        arms.extend([
            (
                "u_from_m",
                dict(
                    method="offline_mixed_logit", r=r_res, quant="2bit_lloyd", residual_mode="class_residual",
                    lam_rel=2.5, tau_rel=0.15, lam_bussgang=5.0, bussgang_mode="orth_cos",
                    bussgang_orth_param="matrix_exp", bussgang_orth_weight=0.0, proj_weight_decay=0.0,
                    student_bg_norm="center_raw", mixed_rebuild_features=True, **off_kw,
                ),
            ),
            # P5 instance-identity confirmatory controls (50k FINAL teacher, 3 seeds)
            ("ctrl_centroid", {**res_g10, **pred_ro, "residual_control": "centroid_only"}),
            ("ctrl_shuf_resid", {**res_g10, **pred_ro, "residual_control": "shuffle_residual"}),
            ("ctrl_cent_feat_u", {**res_g10, **pred_uni, "residual_control": "centroid_feat_only"}),
        ])
    return sched_kw, arms, f"artifacts/summary_icml_{teacher_arch}_{student_arch}_confirm.json"


def run_cifar_confirm_stage(
    cfg: Config, teacher_arch: str, student_arch: str, seeds: list[int], only: list[str] | None = None,
) -> None:
    """Locked FINAL-only confirmatory 3-seed CIFAR-100 matrix on fresh FINAL-epoch 50k teachers."""
    t_ckpt = os.path.join(cfg.results_dir, f"teacher50k_{teacher_arch}_final_s42.pth")
    if not os.path.exists(t_ckpt):
        raise FileNotFoundError(f"Fresh FINAL-epoch teacher missing: {t_ckpt}. Run --stage teachers first!")
    t_sha = _file_sha1_prefix(t_ckpt, 10)
    set_seed(42)
    td = prepare_teacher_cache(cfg, teacher_arch=teacher_arch, teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)
    sched_kw, arms, out_path = _get_cifar_confirm_registry(teacher_arch, student_arch)

    if only:
        valid_tags = {t for t, _ in arms}
        unknown = [t for t in only if t not in valid_tags]
        if unknown:
            raise ValueError(f"Unknown --only arm(s): {unknown}. Valid: {sorted(valid_tags)}")
        allowed = set(only)
        arms = [(t, kw) for t, kw in arms if t in allowed]

    summary: dict[str, Any] = {
        "teacher_arch": teacher_arch, "student_arch": student_arch, "teacher_ckpt": t_ckpt,
        "teacher_sha1": t_sha, "codec_version": CODEC_VERSION,
        "sketch_seed": 0, "schedule": sched_kw, "methods": {},
    }
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        if old.get("teacher_sha1") == t_sha:
            summary["methods"].update(old.get("methods", {}))
            if old.get("codec_version") != CODEC_VERSION:
                summary["prior_codec_version"] = old.get("codec_version")

    for tag, kw in arms:
        full_tag = f"conf_{teacher_arch}_{tag}"
        chash = _cfg_hash({"teacher_sha1": t_sha, "codec": CODEC_VERSION, "sched": sched_kw, "kw": kw})
        runs = []
        for s in seeds:
            hp = os.path.join(cfg.results_dir, f"{full_tag}_{student_arch}_s{s}_e{sched_kw['epochs']}_history.json")
            ckpt_p = os.path.join(cfg.results_dir, f"{full_tag}_{student_arch}_s{s}_e{sched_kw['epochs']}_last.pth")
            if os.path.exists(hp) and os.path.exists(ckpt_p):
                h = json.load(open(hp))
                if h.get("conf_cfg_hash") == chash and not h.get("val_only"):
                    print(f"[SKIP Confirm] {full_tag} s{s} | Final={h['last_test_acc']:.2f}%", flush=True)
                    runs.append(h)
                    continue
            h = train_student(
                config=cfg, student_arch=student_arch, teacher_arch=teacher_arch, teacher_ckpt=t_ckpt,
                teacher_data=td, seed=s, sketch_seed=0, val_fraction=0.0,
                eval_test_during_train=False, save_ckpt=False, save_last_ckpt=True, save_eval_preds=True,
                tag=full_tag, **sched_kw, **kw,
            )
            h["conf_cfg_hash"] = chash
            with open(hp, "w") as f:
                json.dump(h, f, indent=2)
            runs.append(h)

        finals = [float(r["last_test_acc"]) for r in runs]
        seed_map: dict[str, float] = {}
        old_entry = summary["methods"].get(tag, {})
        if old_entry.get("cfg_hash") == chash and isinstance(old_entry.get("per_seed_map"), dict):
            seed_map.update({str(k): float(v) for k, v in old_entry["per_seed_map"].items()})
        for s_val, acc_val in zip(seeds, finals):
            seed_map[str(s_val)] = round(acc_val, 2)
        sorted_seeds = sorted(seed_map.keys(), key=lambda x: int(x))
        all_finals = [seed_map[k] for k in sorted_seeds]
        summary["methods"][tag] = {
            "cfg_hash": chash,
            "seeds": [int(k) for k in sorted_seeds],
            "n_seeds": len(all_finals),
            "final_mean": round(float(np.mean(all_finals)), 2),
            "final_std": round(float(np.std(all_finals, ddof=1)), 2) if len(all_finals) > 1 else 0.0,
            "per_seed_final": all_finals,
            "per_seed_map": seed_map,
            "storage_bytes": int(runs[0]["storage_bytes"]),
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


def run_eval_probes_stage(
    cfg: Config, teacher_arch: str, student_arch: str, seeds: list[int], only: list[str] | None = None,
) -> None:
    """Evaluate all saved FINAL-epoch confirmatory checkpoints across ALL requested seeds."""
    t_ckpt = os.path.join(cfg.results_dir, f"teacher50k_{teacher_arch}_final_s42.pth")
    if not os.path.exists(t_ckpt):
        raise FileNotFoundError(f"Missing teacher checkpoint for probes: {t_ckpt}")
    sched_kw, arms, _ = _get_cifar_confirm_registry(teacher_arch, student_arch)
    epochs = int(sched_kw["epochs"])
    tags = [t for t, _ in arms if (not only or t in set(only))]

    for seed in seeds:
        ckpts = {}
        missing = []
        for t in tags:
            p = os.path.join(cfg.results_dir, f"conf_{teacher_arch}_{t}_{student_arch}_s{seed}_e{epochs}_last.pth")
            if os.path.exists(p):
                ckpts[t] = p
            elif only:
                missing.append(p)
        if missing:
            raise FileNotFoundError(f"Requested probe checkpoints missing for s{seed}: {missing}")
        if not ckpts:
            print(f"[WARN] No saved confirmatory checkpoints found for {teacher_arch}->{student_arch} s{seed}.", flush=True)
            continue
        out_p = f"artifacts/summary_icml_probes_{teacher_arch}_{student_arch}_s{seed}.json"
        run_probe_suite(teacher_arch, t_ckpt, student_arch, ckpts, out_p, split="test")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage", required=True,
        choices=["teachers", "fallback_and_nullspace", "stl10_confirm", "mobilenet", "cifar_r56_confirm", "cifar_r32x4_confirm", "eval_probes"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--teacher-arch", default="resnet56", choices=["resnet56", "resnet32x4"])
    p.add_argument("--student-arch", default="resnet20", choices=["resnet20", "resnet8x4", "mobilenetv2"])
    args = p.parse_args()

    cfg = Config()
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.results_dir = "results"

    if args.stage == "teachers":
        run_teachers_stage(cfg)
    elif args.stage == "fallback_and_nullspace":
        run_fallback_and_nullspace_stage(cfg, seeds=args.seeds, only=args.only)
    elif args.stage == "stl10_confirm":
        run_stl10_confirm_stage(cfg, seeds=args.seeds, only=args.only)
    elif args.stage == "mobilenet":
        run_cifar_confirm_stage(cfg, "resnet32x4", "mobilenetv2", seeds=args.seeds, only=args.only)
    elif args.stage == "cifar_r56_confirm":
        run_cifar_confirm_stage(cfg, "resnet56", "resnet20", seeds=args.seeds, only=args.only)
    elif args.stage == "cifar_r32x4_confirm":
        run_cifar_confirm_stage(cfg, "resnet32x4", "resnet8x4", seeds=args.seeds, only=args.only)
    elif args.stage == "eval_probes":
        run_eval_probes_stage(cfg, args.teacher_arch, args.student_arch, seeds=args.seeds, only=args.only)


if __name__ == "__main__":
    main()
