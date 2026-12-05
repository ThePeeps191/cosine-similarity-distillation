"""Complete Turnkey Cloud-GPU ImageNet-1K Suite (ResNet-34 -> ResNet-18).

Implements the full pre-registered cloud-GPU ImageNet-1K workflow:
  Stage 1 (`preflight`)   : Verify ImageNet-1K layout (1,000 train/val classes) and writable storage.
  Stage 2 (`diagnose`)    : Zero-training-cost offline ResNet-34 feature diagnostics at r = 64, 128, 256:
                            PCA explained variance (eta_r), unweighted Gram MAE/MSE, exact Proposition 2
                            mini-batch (B=256) KL softmax-weighted share & MSE ratio vs iso-storage INT8,
                            held-out linear Bussgang subspace recovery cosine, and neural collapse (NC_1).
  Stage 3 (`profile_gpu`) : Exact NVIDIA CUDA GPU efficiency benchmark (ms/step, img/s, projected
                            100-epoch GPU-hours, peak allocated & reserved VRAM MB) across:
                            baseline, simhash (Rel-Only), simhash_bussgang (Dual), sp_online, kd_online.
  Stage 4 (`pilot`)       : Held-out ImageNet-100 (or train-slice) pilot with ZERO peeking at ImageNet's
                            50k val/test split. Directly tests the RandomResizedCrop mismatch risk by
                            comparing three sketch extraction modes:
                              - `center_1view`   : 1 center crop per image (16 B/img at r=128 -> 19.6 MB)
                              - `multiview_5avg` : 1 center + 4 RandomResizedCrop views averaged before
                                                   sketching (0 extra storage bytes vs center_1view)
                              - `fkd_kcrop`      : K=4 deterministic crop boxes per image (stateless
                                                   deterministic RNG -> 0 bytes for crop coords; exact
                                                   zero crop mismatch during student training; 78.2 MB)
                            Tunes (crop_mode, r, tau_rel, lam_rel, lam_bg) on held-out pilot-val and
                            locks the winner to `work_dir/locked_imagenet_config.json`.
  Stage 5 (`extract`)     : Single-pass offline ResNet-34 sketch extraction on full 1.28M ImageNet-1K
                            for the chosen crop_mode and r (then discards the teacher permanently).
  Stage 6 (`train`/`suite`): Full 100-epoch ImageNet-1K training (standard recipe: BS=256, SGD lr=0.1,
                            momentum=0.9, wd=1e-4, MultiStepLR [30, 60, 90] x0.1, strict FP32 default).
                            `--stage suite` runs in exact budget-safe priority order with atomic
                            per-epoch checkpoints and optional `--max-hours` cutoff:
                              1. baseline          (Student-only CE sanity check vs published ~69.8%)
                              2. simhash_bussgang  (Dual SimHash-CSD, orth_cos)
                              3. simhash           (Rel-Only ablation)
                              4. sp_online         (Our own live ResNet-34 Online SP Oracle)
                              5. kd_online         (Live ResNet-34 Online KD sanity check)
                            Published ImageNet baselines under this exact recipe for comparison:
                            ResNet-18 CE ~69.75%, KD 70.66-71.03%, CRD 71.17%, DKD 71.70%, DIST 72.07%.

Usage:
    python scripts/run_imagenet_colab.py --stage diagnose --data-dir /data/imagenet --work-dir /out
    python scripts/run_imagenet_colab.py --stage profile_gpu --data-dir /data/imagenet --work-dir /out
    python scripts/run_imagenet_colab.py --stage pilot --data-dir /data/imagenet --work-dir /out
    python scripts/run_imagenet_colab.py --stage suite --data-dir /data/imagenet --work-dir /out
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
import math
import os
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    charikar_cosine_matrix,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.utils import format_bytes, set_seed


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PRIORITY_SUITE_ORDER = ["baseline", "simhash_bussgang", "simhash", "sp_online", "kd_online"]
_BIT_SHIFTS = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)


# ============================================================================
# Deterministic Crop Helpers (Zero-Byte Crop Coordinates for FKD K-Crop Mode)
# ============================================================================

def deterministic_rrc_params(
    width: int,
    height: int,
    sample_idx: int,
    crop_k: int,
    crop_seed: int = 2026,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
) -> tuple[int, int, int, int, bool]:
    """Stateless deterministic RandomResizedCrop + HFlip parameters (top, left, h, w, hflip).

    Because the parameters depend ONLY on (width, height, sample_idx, crop_k, crop_seed),
    teacher extraction and student training reproduce pixel-identical crops with ZERO
    extra storage bytes for crop coordinates.
    """
    mix = (
        (crop_seed * 0x9E3779B1)
        ^ (sample_idx * 0x85EBCA77)
        ^ (crop_k * 0xC2B2AE3D)
        ^ 0x27D4EB2F
    ) & 0xFFFFFFFFFFFFFFFF
    rng = random.Random(mix)

    area = float(height * width)
    log_ratio_lo = math.log(ratio[0])
    log_ratio_hi = math.log(ratio[1])
    hflip = rng.random() < 0.5

    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(log_ratio_lo, log_ratio_hi))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            top = rng.randint(0, height - h)
            left = rng.randint(0, width - w)
            return top, left, h, w, hflip

    # Standard torchvision center-crop fallback
    in_ratio = float(width) / float(max(1, height))
    if in_ratio < ratio[0]:
        w = width
        h = int(round(w / ratio[0]))
    elif in_ratio > ratio[1]:
        h = height
        w = int(round(h * ratio[1]))
    else:
        w = width
        h = height
    h = max(1, min(h, height))
    w = max(1, min(w, width))
    top = (height - h) // 2
    left = (width - w) // 2
    return top, left, h, w, hflip


def apply_deterministic_rrc(
    img: Any,
    sample_idx: int,
    crop_k: int,
    crop_seed: int = 2026,
    size: int = 224,
    scale: tuple[float, float] = (0.08, 1.0),
) -> torch.Tensor:
    """Apply exact deterministic crop (sample_idx, crop_k) and ImageNet normalization."""
    width, height = TF.get_image_size(img)
    top, left, h, w, hflip = deterministic_rrc_params(
        width, height, sample_idx=sample_idx, crop_k=crop_k, crop_seed=crop_seed, scale=scale,
    )
    out = TF.resized_crop(img, top, left, h, w, [size, size], interpolation=InterpolationMode.BILINEAR)
    if hflip:
        out = TF.hflip(out)
    t = TF.to_tensor(out)
    return TF.normalize(t, list(IMAGENET_MEAN), list(IMAGENET_STD))


def _eval_transform(size: int = 224) -> T.Compose:
    resize_sz = int(round(size * 256.0 / 224.0))
    return T.Compose([
        T.Resize(resize_sz),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _train_transform(size: int = 224) -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(size),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ============================================================================
# Datasets (Standard Indexed, Multi-View Average Extraction, FKD K-Crop)
# ============================================================================

class IndexedImageFolder(Dataset):
    """ImageFolder wrapper returning (image, label, local_index, crop_k=0)."""

    def __init__(
        self,
        root: str,
        transform: Any = None,
        subset_indices: list[int] | None = None,
        label_remap: dict[int, int] | None = None,
    ) -> None:
        self.ds = torchvision.datasets.ImageFolder(root=root, transform=transform)
        self.subset_indices = subset_indices
        self.label_remap = label_remap

    def __len__(self) -> int:
        return len(self.subset_indices) if self.subset_indices is not None else len(self.ds)

    def __getitem__(self, local_idx: int) -> tuple[torch.Tensor, int, int, int]:
        raw_idx = self.subset_indices[local_idx] if self.subset_indices is not None else local_idx
        img, label = self.ds[raw_idx]
        if self.label_remap is not None:
            label = self.label_remap[label]
        return img, label, local_idx, 0


class MultiViewExtractImageFolder(Dataset):
    """Returns stacked V views per image for multiview_5avg or fkd_kcrop offline extraction."""

    def __init__(
        self,
        root: str,
        crop_mode: str,
        num_crops: int = 4,
        crop_seed: int = 2026,
        size: int = 224,
        subset_indices: list[int] | None = None,
    ) -> None:
        assert crop_mode in ("multiview_5avg", "fkd_kcrop")
        self.ds = torchvision.datasets.ImageFolder(root=root, transform=None)
        self.crop_mode = crop_mode
        self.num_crops = num_crops
        self.crop_seed = crop_seed
        self.size = size
        self.subset_indices = subset_indices
        self.center_tf = _eval_transform(size)

    def __len__(self) -> int:
        return len(self.subset_indices) if self.subset_indices is not None else len(self.ds)

    def __getitem__(self, local_idx: int) -> tuple[torch.Tensor, int, int]:
        raw_idx = self.subset_indices[local_idx] if self.subset_indices is not None else local_idx
        img, label = self.ds[raw_idx]
        views: list[torch.Tensor] = []
        if self.crop_mode == "multiview_5avg":
            # 1 center crop + 4 wider RandomResizedCrop views averaged before sketching
            views.append(self.center_tf(img))
            for k in range(4):
                views.append(apply_deterministic_rrc(
                    img, sample_idx=local_idx, crop_k=k, crop_seed=self.crop_seed,
                    size=self.size, scale=(0.25, 1.0),
                ))
        else:
            # Exact K deterministic RandomResizedCrop + HFlip views matching FKD training
            for k in range(self.num_crops):
                views.append(apply_deterministic_rrc(
                    img, sample_idx=local_idx, crop_k=k, crop_seed=self.crop_seed,
                    size=self.size, scale=(0.08, 1.0),
                ))
        return torch.stack(views, dim=0), label, local_idx


class FKDCropTrainImageFolder(Dataset):
    """Training dataset for fkd_kcrop: randomly samples k in [0, K) and applies exact stored view k."""

    def __init__(
        self,
        root: str,
        num_crops: int = 4,
        crop_seed: int = 2026,
        size: int = 224,
        subset_indices: list[int] | None = None,
        label_remap: dict[int, int] | None = None,
    ) -> None:
        self.ds = torchvision.datasets.ImageFolder(root=root, transform=None)
        self.num_crops = num_crops
        self.crop_seed = crop_seed
        self.size = size
        self.subset_indices = subset_indices
        self.label_remap = label_remap

    def __len__(self) -> int:
        return len(self.subset_indices) if self.subset_indices is not None else len(self.ds)

    def __getitem__(self, local_idx: int) -> tuple[torch.Tensor, int, int, int]:
        raw_idx = self.subset_indices[local_idx] if self.subset_indices is not None else local_idx
        img, label = self.ds[raw_idx]
        if self.label_remap is not None:
            label = self.label_remap[label]
        k = random.randrange(self.num_crops)
        tensor = apply_deterministic_rrc(
            img, sample_idx=local_idx, crop_k=k, crop_seed=self.crop_seed,
            size=self.size, scale=(0.08, 1.0),
        )
        return tensor, label, local_idx, k


# ============================================================================
# Model & Bit-Packing Helpers
# ============================================================================

def _extract_penultimate(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward standard torchvision ResNet returning (logits, pooled_features)."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    feat = torch.flatten(model.avgpool(x), 1)
    logits = model.fc(feat)
    return logits, feat


def _pack_1bit_signs(proj: torch.Tensor) -> torch.Tensor:
    """Pack float tensor (..., r) into uint8 bit-packed tensor (..., ceil(r / 8))."""
    orig_shape = proj.shape[:-1]
    r = proj.shape[-1]
    flat = (proj.reshape(-1, r) >= 0).cpu().numpy().astype(np.uint8)
    packed = np.packbits(flat, axis=1)
    return torch.from_numpy(packed).reshape(*orig_shape, packed.shape[1])


def _unpack_batch_signs(
    packed_bits: torch.Tensor,
    idx: torch.Tensor,
    r: int,
    device: torch.device,
    crop_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch vectorized bit-unpacking directly on target device (zero CPU-GPU sync).

    Supports both 2D tables (N, r//8) and 3D FKD K-crop tables (N, K, r//8).
    """
    idx_dev = idx.to(packed_bits.device)
    if packed_bits.ndim == 3:
        assert crop_k is not None, "crop_k tensor required for 3D fkd_kcrop sketch tables"
        k_dev = crop_k.to(packed_bits.device)
        sub = packed_bits[idx_dev, k_dev].to(device, non_blocking=True)
    else:
        sub = packed_bits[idx_dev].to(device, non_blocking=True)
    shifts = _BIT_SHIFTS.to(device)
    bits = ((sub.unsqueeze(-1) >> shifts) & 1).reshape(sub.size(0), -1)[:, :r]
    return bits.float().mul_(2.0).sub_(1.0)


def _atomic_torch_save(obj: Any, path: str) -> None:
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _preflight_check(data_dir: str, work_dir: str, expected_classes: int = 1000) -> None:
    for split in ("train", "val"):
        sp = os.path.join(data_dir, split)
        if not os.path.isdir(sp):
            raise FileNotFoundError(f"Missing ImageNet split directory: {sp}")
        n_cls = sum(1 for d in os.scandir(sp) if d.is_dir())
        if expected_classes > 0 and n_cls != expected_classes:
            raise RuntimeError(f"Expected {expected_classes} class folders in {sp}, found {n_cls}")
    os.makedirs(work_dir, exist_ok=True)
    probe = os.path.join(work_dir, ".write_test")
    with open(probe, "w") as f:
        f.write("ok")
    os.remove(probe)
    print(f"[Preflight OK] {data_dir} & writable {work_dir}", flush=True)


def _sketch_filename(work_dir: str, r: int, crop_mode: str, num_crops: int, tag: str = "imagenet") -> str:
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    return os.path.join(work_dir, f"{tag}_resnet34_simhash_r{r}_{suffix}_1bit.pt")


# ============================================================================
# Stage 2: Offline ResNet-34 Teacher Diagnostics (Zero Student Training Cost!)
# ============================================================================

def _find_dominance_cos_threshold(rhs: float, C_T: int) -> float:
    lo, hi = 0.0, 0.9999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        theta = math.acos(mid)
        s = math.sin(theta)
        h_val = float("inf") if s < 1e-8 else (theta * (math.pi - theta) / (s * s))
        kappa = (C_T / (C_T - 1.0)) * ((C_T / (C_T + 2.0)) * (mid * mid) + (1.0 - mid * mid))
        if h_val < rhs * kappa:
            lo = mid
        else:
            hi = mid
    return lo


def compute_teacher_diagnostics_from_features(
    feats: torch.Tensor,
    labels: torch.Tensor,
    r_values: list[int] = [64, 128, 256],
    tau_values: list[float] = [0.10, 0.15, 0.20],
    batch_size: int = 256,
    seed: int = 42,
    eval_pairs_n: int = 2048,
) -> dict[str, Any]:
    """Compute zero-training-cost offline diagnostics on teacher features (N, C_T).

    Metrics per r:
      - PCA explained variance ratio eta_r
      - Pairwise Gram MAE / MSE (PCA+RandOrth 1-bit, Haar RandOrth 1-bit, iso-storage INT8)
      - Exact Proposition 2 mini-batch KL softmax-weighted share & MSE ratio (INT8 / 1-bit)
      - Held-out Ridge Bussgang 1-bit subspace recovery cosine
      - Teacher neural collapse geometry: NC_1 = Tr(Sigma_W)/Tr(Sigma_B), mu_intra, sigma_inter
    """
    feats_f = feats.float()
    N, C_T = feats_f.shape
    u_all = center_and_normalize(feats_f)

    # Neural collapse & class-clustering geometry
    uniq_classes = torch.unique(labels)
    global_mean = u_all.mean(dim=0, keepdim=True)
    centroids = []
    tr_w_sum = 0.0
    intra_cos_list = []
    for c in uniq_classes:
        m = labels == c
        uc = u_all[m]
        if uc.size(0) < 2:
            continue
        mu_c = uc.mean(dim=0, keepdim=True)
        centroids.append(mu_c)
        tr_w_sum += float(((uc - mu_c) ** 2).sum())
        mu_c_norm = F.normalize(mu_c, dim=1)
        intra_cos_list.append(float((uc @ mu_c_norm.T).mean()))

    tr_w = tr_w_sum / max(1, N)
    if len(centroids) >= 2:
        C_mat = torch.cat(centroids, dim=0)
        tr_b = float(((C_mat - global_mean) ** 2).sum() / C_mat.size(0))
        nc1 = tr_w / max(tr_b, 1e-12)
        C_norm = F.normalize(C_mat, dim=1)
        inter_gram = C_norm @ C_norm.T
        inter_mask = ~torch.eye(C_norm.size(0), dtype=torch.bool)
        sigma_inter = float(inter_gram[inter_mask].std())
    else:
        tr_b, nc1, sigma_inter = 0.0, 0.0, 0.0
    mu_intra = float(np.mean(intra_cos_list)) if intra_cos_list else 0.0

    # Deterministic subsample for Gram & softmax-weighted diagnostics
    gen = torch.Generator().manual_seed(seed)
    n_sub = min(N, eval_pairs_n)
    n_sub = max(batch_size, (n_sub // batch_size) * batch_size) if N >= batch_size else N
    perm = torch.randperm(N, generator=gen)[:n_sub]
    u_sub = u_all[perm]
    G_true = u_sub @ u_sub.T
    off_mask = ~torch.eye(n_sub, dtype=torch.bool)

    # Held-out 80/20 split for linear Bussgang subspace recovery check
    n_bg = min(N, 8000)
    u_bg = u_all[torch.randperm(N, generator=gen)[:n_bg]]
    n_tr = max(1, int(0.8 * n_bg))

    per_r: dict[str, Any] = {}
    for r in r_values:
        if r > C_T:
            continue
        R_pca, eta_r = make_pca_rand_orth_matrix(u_all, r=r, seed=seed, max_fit=min(N, 50000))
        R_haar = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        r_int8 = max(2, r // 8)
        R_int8 = make_random_matrix(C_T, r_int8, seed=seed, orthogonal=True)

        s1_pca = dequantize_fingerprints(quantize_fingerprints(u_sub @ R_pca, mode="1bit"))
        s1_haar = dequantize_fingerprints(quantize_fingerprints(u_sub @ R_haar, mode="1bit"))
        s8 = F.normalize(dequantize_fingerprints(quantize_fingerprints(u_sub @ R_int8, mode="int8")), p=2, dim=1)

        G_pca = charikar_cosine_matrix(s1_pca)
        G_haar = charikar_cosine_matrix(s1_haar)
        G_int8 = s8 @ s8.T

        c_max = _find_dominance_cos_threshold(8.0 - float(r) / float(C_T), C_T=C_T)
        frac_in_zone = float((G_true[off_mask].abs() < c_max).float().mean())

        # Exact mini-batch KL softmax-weighted stats
        eff_bs = min(batch_size, n_sub)
        n_batches = max(1, n_sub // eff_bs)
        eye = torch.eye(eff_bs, dtype=torch.bool)
        sw_by_tau: dict[str, Any] = {}
        for tau in tau_values:
            shares, m_pca, m_haar, m_i8 = [], [], [], []
            for bi in range(n_batches):
                sl = slice(bi * eff_bs, (bi + 1) * eff_bs)
                gt = G_true[sl, sl]
                w = torch.softmax(gt.masked_fill(eye, -1e9) / tau, dim=1)
                shares.append(float((w * (gt.abs() < c_max).float()).sum(dim=1).mean()))
                m_pca.append(float((w * (G_pca[sl, sl] - gt) ** 2).sum(dim=1).mean()))
                m_haar.append(float((w * (G_haar[sl, sl] - gt) ** 2).sum(dim=1).mean()))
                m_i8.append(float((w * (G_int8[sl, sl] - gt) ** 2).sum(dim=1).mean()))
            sw_by_tau[f"tau_{tau:.2f}"] = {
                "softmax_weight_in_prop2_zone": round(float(np.mean(shares)), 5),
                "sw_mse_1bit_pca": round(float(np.mean(m_pca)), 5),
                "sw_mse_1bit_haar": round(float(np.mean(m_haar)), 5),
                "sw_mse_int8": round(float(np.mean(m_i8)), 5),
                "ratio_int8_over_1bit_pca": round(float(np.mean(m_i8) / max(np.mean(m_pca), 1e-12)), 2),
                "ratio_int8_over_1bit_haar": round(float(np.mean(m_i8) / max(np.mean(m_haar), 1e-12)), 2),
            }

        # Held-out Ridge Bussgang 1-bit recovery cosine onto top-r PCA subspace
        Y_all = u_bg @ R_pca
        B_all = torch.where(Y_all >= 0, 1.0, -1.0)
        B_tr, Y_tr = B_all[:n_tr], Y_all[:n_tr]
        B_te, Y_te = B_all[n_tr:], Y_all[n_tr:]
        reg = 10.0 * torch.eye(r)
        W_hat = torch.linalg.solve(B_tr.T @ B_tr + reg, B_tr.T @ Y_tr)
        Y_pred = B_te @ W_hat
        bg_cos = float(F.cosine_similarity(Y_pred, Y_te, dim=1).mean()) if Y_te.size(0) > 0 else 0.0

        per_r[f"r{r}"] = {
            "r": r,
            "r_int8_isostorage": r_int8,
            "storage_1m28_1view_mb": round(1281167.0 * (r / 8.0) / (1024.0 * 1024.0), 2),
            "storage_1m28_fkd4_mb": round(4.0 * 1281167.0 * (r / 8.0) / (1024.0 * 1024.0), 2),
            "pca_eta_r": round(float(eta_r), 4),
            "prop2_c_max": round(float(c_max), 4),
            "prop2_theta_min_deg": round(math.degrees(math.acos(c_max)), 1),
            "unweighted_frac_in_prop2_zone": round(frac_in_zone, 5),
            "gram_mae_1bit_pca": round(float((G_pca[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mae_1bit_haar": round(float((G_haar[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mae_int8": round(float((G_int8[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mse_1bit_pca": round(float(((G_pca[off_mask] - G_true[off_mask]) ** 2).mean()), 5),
            "gram_mse_int8": round(float(((G_int8[off_mask] - G_true[off_mask]) ** 2).mean()), 5),
            "bussgang_subspace_recovery_cos": round(bg_cos, 4),
            "softmax_weighted": sw_by_tau,
        }

    # Recommend smallest r with pca_eta_r >= 0.70 (else largest r tested)
    rec_r = max(r_values)
    for r in sorted(r_values):
        key = f"r{r}"
        if key in per_r and per_r[key]["pca_eta_r"] >= 0.70:
            rec_r = r
            break

    return {
        "n_samples": int(N),
        "feature_dim_C_T": int(C_T),
        "n_classes_sampled": int(uniq_classes.numel()),
        "geometry": {
            "tr_sigma_w": round(tr_w, 5),
            "tr_sigma_b": round(tr_b, 5),
            "nc1_trw_over_trb": round(nc1, 4),
            "mu_intra_cos": round(mu_intra, 4),
            "sigma_inter_cos": round(sigma_inter, 4),
        },
        "per_r": per_r,
        "recommended_r": rec_r,
    }


@torch.no_grad()
def run_offline_diagnostics(
    data_dir: str,
    work_dir: str,
    n_samples: int = 50000,
    batch_size: int = 256,
    num_workers: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract stratified ResNet-34 features on n_samples images and compute offline diagnostics."""
    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, "imagenet_teacher_diagnostics.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_ds = torchvision.datasets.ImageFolder(root=os.path.join(data_dir, "train"))
    N_total = len(raw_ds)
    rng = np.random.RandomState(seed)
    if n_samples < N_total:
        # Stratified sample across classes
        by_cls: dict[int, list[int]] = {}
        for idx, (_, y) in enumerate(raw_ds.samples):
            by_cls.setdefault(y, []).append(idx)
        per_cls = max(2, n_samples // max(1, len(by_cls)))
        chosen: list[int] = []
        for cls in sorted(by_cls.keys()):
            pool = by_cls[cls]
            k = min(len(pool), per_cls)
            chosen.extend(rng.choice(pool, size=k, replace=False).tolist())
        chosen.sort()
    else:
        chosen = list(range(N_total))

    ds = IndexedImageFolder(os.path.join(data_dir, "train"), transform=_eval_transform(224), subset_indices=chosen)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
    feats = torch.empty((len(ds), 512), dtype=torch.float16)
    labels = torch.empty((len(ds),), dtype=torch.long)

    t0 = time.time()
    for step, (imgs, y, idx, _) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        _, f = _extract_penultimate(teacher, imgs)
        feats[idx] = f.half().cpu()
        labels[idx] = y
        if step % 100 == 0:
            print(f"[Diagnose Extract] {min((step + 1) * batch_size, len(ds)):,}/{len(ds):,} ({time.time()-t0:.1f}s)", flush=True)

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    diag = compute_teacher_diagnostics_from_features(
        feats, labels, r_values=[64, 128, 256], tau_values=[0.10, 0.15, 0.20], batch_size=256, seed=seed,
    )
    diag["extract_seconds"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(diag, f, indent=2)

    print("\n" + "=" * 106)
    print(f"IMAGENET RESNET-34 OFFLINE DIAGNOSTICS (N={diag['n_samples']:,}, NC_1={diag['geometry']['nc1_trw_over_trb']:.3f}, mu_intra={diag['geometry']['mu_intra_cos']:.3f})")
    print("=" * 106)
    for k, st in diag["per_r"].items():
        sw = st["softmax_weighted"]["tau_0.15"]
        print(
            f"  {k:<4s} | eta_r={st['pca_eta_r']:.3f} | Gram MAE (PCA/Haar/INT8): "
            f"{st['gram_mae_1bit_pca']:.4f}/{st['gram_mae_1bit_haar']:.4f}/{st['gram_mae_int8']:.4f} | "
            f"Prop2(tau=0.15): {100*sw['softmax_weight_in_prop2_zone']:.2f}% ({sw['ratio_int8_over_1bit_pca']:.2f}x) | "
            f"BG cos={st['bussgang_subspace_recovery_cos']:.3f} | 1-view {st['storage_1m28_1view_mb']:.1f}MB / FKD4 {st['storage_1m28_fkd4_mb']:.1f}MB"
        )
    print(f"Recommended r: {diag['recommended_r']} | Saved -> {out_path}", flush=True)
    return diag


# ============================================================================
# Stage 3: CUDA GPU Efficiency & Peak Memory Profiler
# ============================================================================

def profile_gpu_efficiency(
    work_dir: str,
    r: int = 128,
    batch_size: int = 256,
    warmup_steps: int = 10,
    bench_steps: int = 40,
    use_bf16: bool = False,
    img_size: int = 224,
    num_classes: int = 1000,
    pretrained_teacher: bool = False,
) -> dict[str, Any]:
    """Measure exact GPU step latency, throughput, projected 100-ep GPU-hours, and peak VRAM MB."""
    os.makedirs(work_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    methods = ["baseline", "simhash", "simhash_bussgang", "sp_online", "kd_online"]
    steps_per_imagenet_epoch = 1281167 // batch_size

    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    if device.type == "cuda":
        x = x.to(memory_format=torch.channels_last)
    y = torch.randint(0, num_classes, (batch_size,), device=device)
    idx = torch.arange(batch_size, device=device)
    packed = torch.randint(0, 256, (max(batch_size, 1024), (r + 7) // 8), dtype=torch.uint8, device=device)

    rows: dict[str, Any] = {}
    for method in methods:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        student = torchvision.models.resnet18(weights=None, num_classes=num_classes).to(device)
        if device.type == "cuda":
            student = student.to(memory_format=torch.channels_last)
        bg_proj = BussgangProjector(512, r).to(device) if method == "simhash_bussgang" else None
        teacher = None
        if method in ("sp_online", "kd_online"):
            w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_teacher else None
            teacher = torchvision.models.resnet34(weights=w, num_classes=num_classes).to(device).eval()
            if device.type == "cuda":
                teacher = teacher.to(memory_format=torch.channels_last)
            for p in teacher.parameters():
                p.requires_grad = False

        params = list(student.parameters()) + (list(bg_proj.parameters()) if bg_proj is not None else [])
        opt = torch.optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=1e-4)
        ema_s = torch.zeros(1, 512, device=device)
        ema_t = torch.zeros(1, 512, device=device)
        amp_en = (device.type == "cuda") and use_bf16

        def _step() -> None:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_en):
                logits, feat = _extract_penultimate(student, x)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits, t_feat = _extract_penultimate(teacher, x)
            logits_f, feat_f = logits.float(), feat.float()
            ce = F.cross_entropy(logits_f, y)
            if method == "baseline":
                loss = ce
            elif method == "kd_online":
                t_lf = t_logits.float()
                kl = F.kl_div(F.log_softmax(logits_f, dim=1), F.softmax(t_lf, dim=1), reduction="batchmean")
                loss = 0.5 * ce + 0.5 * kl
            elif method == "sp_online":
                t_ff = t_feat.float()
                ema_s.mul_(0.9).add_(feat_f.detach().mean(0, keepdim=True), alpha=0.1)
                ema_t.mul_(0.9).add_(t_ff.detach().mean(0, keepdim=True), alpha=0.1)
                s_norm = center_and_normalize(feat_f, ema_s)
                t_norm = center_and_normalize(t_ff, ema_t)
                loss = ce + 5.0 * csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=0.15, kl_weight=1.0, mse_weight=1.0)
            else:
                ema_s.mul_(0.9).add_(feat_f.detach().mean(0, keepdim=True), alpha=0.1)
                s_norm = center_and_normalize(feat_f, ema_s)
                t_b = _unpack_batch_signs(packed, idx, r, device)
                l_rel = csd_jl_relational_loss(s_norm, t_b, is_1bit=True, tau=0.15, kl_weight=1.0, mse_weight=1.0)
                loss = ce + 5.0 * l_rel
                if bg_proj is not None:
                    loss = loss + 5.0 * bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_cos", orth_weight=1.0)
            loss.backward()
            opt.step()

        for _ in range(warmup_steps):
            _step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            _step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        ms_step = 1000.0 * elapsed / max(1, bench_steps)
        img_s = batch_size / max(elapsed / max(1, bench_steps), 1e-9)
        proj_sec_ep = (ms_step / 1000.0) * steps_per_imagenet_epoch
        proj_100ep_hrs = (proj_sec_ep * 100.0) / 3600.0
        peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        peak_res_mb = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0

        rows[method] = {
            "ms_per_step": round(ms_step, 3),
            "images_per_sec": round(img_s, 1),
            "projected_sec_per_epoch": round(proj_sec_ep, 1),
            "projected_100ep_gpu_hours": round(proj_100ep_hrs, 2),
            "peak_alloc_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_res_mb, 1),
        }
        del student, bg_proj, teacher, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dual_ms = rows["simhash_bussgang"]["ms_per_step"]
    summary = {
        "device": gpu_name,
        "precision": "bf16" if use_bf16 else "fp32",
        "batch_size": batch_size,
        "r": r,
        "speedup_dual_vs_sp_online": round(rows["sp_online"]["ms_per_step"] / max(dual_ms, 1e-9), 3),
        "speedup_dual_vs_kd_online": round(rows["kd_online"]["ms_per_step"] / max(dual_ms, 1e-9), 3),
        "methods": rows,
    }
    out_path = os.path.join(work_dir, "imagenet_gpu_efficiency_profile.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 104)
    print(f"IMAGENET GPU EFFICIENCY PROFILE ({gpu_name}, {summary['precision'].upper()}, BS={batch_size}, r={r})")
    print("=" * 104)
    for m, st in rows.items():
        print(
            f"  {m:<18s} | {st['ms_per_step']:6.2f} ms/step | {st['images_per_sec']:7.1f} img/s | "
            f"~{st['projected_sec_per_epoch']:5.0f}s/ep (~{st['projected_100ep_gpu_hours']:4.2f}h/100ep) | "
            f"Peak VRAM: {st['peak_alloc_mb']:6.1f} MB (res {st['peak_reserved_mb']:6.1f} MB)"
        )
    print(
        f"Dual speedup: {summary['speedup_dual_vs_sp_online']:.2f}x vs Online SP | "
        f"{summary['speedup_dual_vs_kd_online']:.2f}x vs Online KD | Saved -> {out_path}",
        flush=True,
    )
    return summary


# ============================================================================
# Stage 5: Offline ResNet-34 Sketch Extraction (All 3 Crop Modes)
# ============================================================================

@torch.no_grad()
def extract_imagenet_sketches(
    data_dir: str,
    work_dir: str,
    r: int = 128,
    crop_mode: str = "center_1view",
    num_crops: int = 4,
    crop_seed: int = 2026,
    batch_size: int = 256,
    num_workers: int = 8,
    use_pca_rand_orth: bool = True,
    seed: int = 42,
    subset_indices: list[int] | None = None,
    tag: str = "imagenet",
    img_size: int = 224,
    teacher_model: nn.Module | None = None,
) -> str:
    """Phase 1: Single-pass ResNet-34 extraction -> compact 1-bit packed uint8 sketches.

    Supports three crop strategies:
      - `center_1view`   : 1 center crop per image (N, r//8)
      - `multiview_5avg` : 1 center + 4 RandomResizedCrop views averaged before sketching (N, r//8)
      - `fkd_kcrop`      : K deterministic RandomResizedCrop views packed separately (N, K, r//8)
    """
    assert crop_mode in ("center_1view", "multiview_5avg", "fkd_kcrop")
    os.makedirs(work_dir, exist_ok=True)
    out_path = _sketch_filename(work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, tag=tag)
    if os.path.exists(out_path):
        print(f"[SKIP] Sketch table already exists: {out_path}", flush=True)
        return out_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    train_root = os.path.join(data_dir, "train")

    if crop_mode == "center_1view":
        ds: Dataset = IndexedImageFolder(train_root, transform=_eval_transform(img_size), subset_indices=subset_indices)
        eff_bs = batch_size
    else:
        ds = MultiViewExtractImageFolder(
            train_root, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            size=img_size, subset_indices=subset_indices,
        )
        n_views = 5 if crop_mode == "multiview_5avg" else num_crops
        eff_bs = max(16, batch_size // n_views)

    loader = DataLoader(ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    if teacher_model is None:
        teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
    else:
        teacher = teacher_model.to(device).eval()

    N = len(ds)
    C_T = 512

    if crop_mode == "fkd_kcrop":
        feats = torch.empty((N, num_crops, C_T), dtype=torch.float16)
        for step, (views, _, idx) in enumerate(loader):
            B, K, C, H, W = views.shape
            flat_imgs = views.reshape(B * K, C, H, W).to(device, non_blocking=True)
            _, f = _extract_penultimate(teacher, flat_imgs)
            feats[idx] = f.reshape(B, K, C_T).half().cpu()
            if step % 250 == 0:
                print(f"[Extract {crop_mode}] {min((step + 1) * eff_bs, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)
    elif crop_mode == "multiview_5avg":
        feats = torch.empty((N, C_T), dtype=torch.float16)
        for step, (views, _, idx) in enumerate(loader):
            B, V, C, H, W = views.shape
            flat_imgs = views.reshape(B * V, C, H, W).to(device, non_blocking=True)
            _, f = _extract_penultimate(teacher, flat_imgs)
            feats[idx] = f.reshape(B, V, C_T).mean(dim=1).half().cpu()
            if step % 250 == 0:
                print(f"[Extract {crop_mode}] {min((step + 1) * eff_bs, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)
    else:
        feats = torch.empty((N, C_T), dtype=torch.float16)
        for step, (imgs, _, idx, _) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            _, f = _extract_penultimate(teacher, imgs)
            feats[idx] = f.half().cpu()
            if step % 500 == 0:
                print(f"[Extract {crop_mode}] {min((step + 1) * eff_bs, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)

    if teacher_model is None:
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Mean-center, L2-normalize, fit projection matrix R, and pack exact 1-bit sketches
    if crop_mode == "fkd_kcrop":
        # Compute mean across all views and fit PCA on view 0 (memory-friendly for 1.28M x 4)
        mean = feats[:, 0, :].float().mean(dim=0, keepdim=True)
        u0 = F.normalize(feats[:, 0, :].float() - mean, p=2, dim=1)
        if use_pca_rand_orth:
            R, eta_r = make_pca_rand_orth_matrix(u0, r=r, seed=seed, max_fit=min(N, 50000))
        else:
            R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
            eta_r = min(1.0, float(r) / float(C_T))
        del u0

        # Chunked projection + bit-packing to keep RAM bounded on 1.28M x 4 images
        packed_chunks = []
        chunk_sz = 32768
        for start in range(0, N, chunk_sz):
            end = min(N, start + chunk_sz)
            u_chunk = F.normalize(feats[start:end].float() - mean.unsqueeze(1), p=2, dim=-1)
            packed_chunks.append(_pack_1bit_signs(u_chunk @ R))
        packed = torch.cat(packed_chunks, dim=0)
    else:
        mean = feats.float().mean(dim=0, keepdim=True)
        u = F.normalize(feats.float() - mean, p=2, dim=1)
        if use_pca_rand_orth:
            R, eta_r = make_pca_rand_orth_matrix(u, r=r, seed=seed, max_fit=min(N, 50000))
        else:
            R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
            eta_r = min(1.0, float(r) / float(C_T))
        packed = _pack_1bit_signs(u @ R)

    payload_bytes = int(packed.numel() * packed.element_size()) + 4  # +4 bytes for PRNG seed
    _atomic_torch_save({
        "packed_bits": packed,
        "shape": (N, num_crops, r) if crop_mode == "fkd_kcrop" else (N, r),
        "r": r,
        "crop_mode": crop_mode,
        "num_crops": num_crops if crop_mode == "fkd_kcrop" else 1,
        "crop_seed": crop_seed,
        "eta_r": float(eta_r),
        "seed": seed,
        "payload_bytes": payload_bytes,
        "extract_seconds": round(time.time() - t0, 1),
    }, out_path)
    print(
        f"[Extract DONE] {out_path} ({crop_mode}, {format_bytes(payload_bytes)}, "
        f"eta_r={eta_r:.3f}) in {(time.time()-t0)/60:.1f}m",
        flush=True,
    )
    return out_path


# ============================================================================
# Evaluation & Phase 2 Student Training (All 5 Methods + Atomic Resume)
# ============================================================================

@torch.no_grad()
def evaluate_imagenet(model: nn.Module, loader: DataLoader, device: torch.device, use_bf16: bool = False) -> tuple[float, float]:
    model.eval()
    c1, c5, total = 0, 0, 0
    amp_en = (device.type == "cuda") and use_bf16
    for batch in loader:
        imgs, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_en):
            logits = model(imgs)
        k_top = min(5, logits.size(1))
        _, pred = logits.topk(k_top, dim=1)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))
        c1 += correct[:, :1].sum().item()
        c5 += correct[:, :k_top].sum().item()
        total += targets.size(0)
    return 100.0 * c1 / max(1, total), 100.0 * c5 / max(1, total)


def train_imagenet_student(
    data_dir: str,
    work_dir: str,
    sketch_path: str | None = None,
    method: str = "simhash_bussgang",
    crop_mode: str = "center_1view",
    num_crops: int = 4,
    crop_seed: int = 2026,
    epochs: int = 100,
    batch_size: int = 256,
    num_workers: int = 8,
    lr: float = 0.1,
    weight_decay: float = 1e-4,
    tau_rel: float = 0.15,
    lam_rel: float = 5.0,
    lam_bg: float = 5.0,
    kd_alpha: float = 0.5,
    kd_temp: float = 1.0,
    use_bf16: bool = False,
    seed: int = 42,
    # Optional overrides for held-out pilot or unit tests
    train_subset_indices: list[int] | None = None,
    val_subset_indices: list[int] | None = None,
    val_from_train_dir: bool = False,
    label_remap: dict[int, int] | None = None,
    num_classes: int = 1000,
    img_size: int = 224,
    run_tag: str | None = None,
    teacher_model: nn.Module | None = None,
    max_hours: float | None = None,
) -> dict[str, Any]:
    """Phase 2: Train ResNet-18 student on ImageNet-1K (or held-out pilot split) with atomic resume."""
    assert method in PRIORITY_SUITE_ORDER, f"Unknown method {method}; expected one of {PRIORITY_SUITE_ORDER}"
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(work_dir, exist_ok=True)

    # Load offline sketch table or live online teacher
    teacher = None
    packed_bits = None
    r, eta_r, payload_bytes = 0, 1.0, 0
    if method in ("simhash", "simhash_bussgang"):
        assert sketch_path is not None and os.path.exists(sketch_path), f"Missing sketch file: {sketch_path}"
        sk = torch.load(sketch_path, map_location="cpu", weights_only=False)
        packed_bits = sk["packed_bits"].to(device)
        r = int(sk["r"])
        eta_r = float(sk["eta_r"])
        payload_bytes = int(sk["payload_bytes"])
        crop_mode = str(sk.get("crop_mode", crop_mode))
        num_crops = int(sk.get("num_crops", num_crops))
        crop_seed = int(sk.get("crop_seed", crop_seed))
    elif method in ("sp_online", "kd_online"):
        if teacher_model is not None:
            teacher = teacher_model.to(device).eval()
        else:
            teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
        if device.type == "cuda":
            teacher = teacher.to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad = False
        payload_bytes = int(sum(p.numel() * p.element_size() for p in teacher.parameters()))

    # Build datasets (matching crop_mode cleanly)
    train_root = os.path.join(data_dir, "train")
    val_root = train_root if val_from_train_dir else os.path.join(data_dir, "val")

    if method in ("simhash", "simhash_bussgang") and crop_mode == "fkd_kcrop":
        train_ds: Dataset = FKDCropTrainImageFolder(
            train_root, num_crops=num_crops, crop_seed=crop_seed, size=img_size,
            subset_indices=train_subset_indices, label_remap=label_remap,
        )
    else:
        train_ds = IndexedImageFolder(
            train_root, transform=_train_transform(img_size),
            subset_indices=train_subset_indices, label_remap=label_remap,
        )
    val_ds = IndexedImageFolder(
        val_root, transform=_eval_transform(img_size),
        subset_indices=val_subset_indices, label_remap=label_remap,
    )

    drop_last = len(train_ds) >= batch_size
    eff_bs = min(batch_size, len(train_ds))
    train_loader = DataLoader(
        train_ds, batch_size=eff_bs, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )

    student = torchvision.models.resnet18(weights=None, num_classes=num_classes).to(device)
    if device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    bg_proj = BussgangProjector(512, r).to(device) if method == "simhash_bussgang" else None
    params = list(student.parameters()) + (list(bg_proj.parameters()) if bg_proj is not None else [])
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

    if epochs >= 100:
        sched: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[30, 60, 90], gamma=0.1)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    tag_str = run_tag or f"{method}_{crop_mode}_r{r}_s{seed}"
    ckpt_path = os.path.join(work_dir, f"ckpt_{tag_str}.pt")
    summary_path = os.path.join(work_dir, f"summary_{tag_str}.json")

    start_ep, best_top1, best_top5 = 1, 0.0, 0.0
    final_top1, final_top5 = 0.0, 0.0
    ema_s = torch.zeros(1, 512, device=device)
    ema_t = torch.zeros(1, 512, device=device)
    ema_init = False
    ema_t_init = False
    ep_times: list[float] = []
    prev_peak_alloc_mb = 0.0
    prev_peak_res_mb = 0.0

    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(st["student"])
        if bg_proj is not None and st.get("bg_proj"):
            bg_proj.load_state_dict(st["bg_proj"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        ema_s.copy_(st["ema_s"])
        ema_init = bool(st["ema_init"])
        if "ema_t" in st:
            ema_t.copy_(st["ema_t"])
            ema_t_init = bool(st.get("ema_t_init", False))
        start_ep = int(st["epoch"]) + 1
        best_top1, best_top5 = float(st["best_top1"]), float(st["best_top5"])
        final_top1, final_top5 = float(st.get("final_top1", best_top1)), float(st.get("final_top5", best_top5))
        ep_times = list(st.get("ep_times", []))
        prev_peak_alloc_mb = float(st.get("peak_cuda_alloc_mb", 0.0))
        prev_peak_res_mb = float(st.get("peak_cuda_reserved_mb", 0.0))
        print(f"[Resume] Loaded {ckpt_path} at epoch {start_ep}/{epochs} (best Top-1={best_top1:.2f}%)", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    stopped_early = False
    completed_ep = start_ep - 1
    amp_en = (device.type == "cuda") and use_bf16

    for ep in range(start_ep, epochs + 1):
        if max_hours is not None and (time.time() - t0) / 3600.0 >= max_hours:
            stopped_early = True
            print(f"[Budget Stop] Reached max_hours={max_hours:.2f}h before epoch {ep}. Checkpoint saved.", flush=True)
            break

        student.train()
        if bg_proj is not None:
            bg_proj.train()
        warm = min(1.0, ep / 5.0)
        ep_t0 = time.time()

        for imgs, targets, idx, crop_k in train_loader:
            if device.type == "cuda":
                imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                imgs = imgs.to(device)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_en):
                logits, feat = _extract_penultimate(student, imgs)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits, t_feat = _extract_penultimate(teacher, imgs)

            logits_f, feat_f = logits.float(), feat.float()
            ce = F.cross_entropy(logits_f, targets)

            if method == "baseline":
                loss = ce
            elif method == "kd_online":
                t_logits_f = t_logits.float()
                kl = F.kl_div(
                    F.log_softmax(logits_f / kd_temp, dim=1),
                    F.softmax(t_logits_f / kd_temp, dim=1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp)
                loss = (1.0 - kd_alpha) * ce + kd_alpha * kl
            elif method == "sp_online":
                t_feat_f = t_feat.float()
                with torch.no_grad():
                    bm = feat_f.mean(0, keepdim=True)
                    tm = t_feat_f.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm, alpha=0.1)
                    if not ema_t_init:
                        ema_t.copy_(tm)
                        ema_t_init = True
                    else:
                        ema_t.mul_(0.9).add_(tm, alpha=0.1)
                    t_norm = center_and_normalize(t_feat_f, ema_t)
                s_norm = center_and_normalize(feat_f, ema_s)
                l_rel = csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=tau_rel, kl_weight=1.0, mse_weight=1.0)
                loss = ce + warm * lam_rel * l_rel
            else:
                with torch.no_grad():
                    bm = feat_f.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm, alpha=0.1)
                s_norm = center_and_normalize(feat_f, ema_s)
                t_b = _unpack_batch_signs(packed_bits, idx, r, device, crop_k=crop_k)
                l_rel = csd_jl_relational_loss(s_norm, t_b, is_1bit=True, tau=tau_rel, kl_weight=1.0, mse_weight=1.0)
                loss = ce + warm * lam_rel * l_rel
                if bg_proj is not None and lam_bg > 0.0:
                    l_bg = bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_cos", orth_weight=1.0)
                    loss = loss + warm * lam_bg * l_bg

            loss.backward()
            opt.step()

        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.time() - ep_t0
        ep_times.append(ep_sec)
        completed_ep = ep

        top1, top5 = evaluate_imagenet(student, val_loader, device, use_bf16=use_bf16)
        final_top1, final_top5 = top1, top5
        if top1 > best_top1:
            best_top1, best_top5 = top1, top5

        cur_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        cur_res_mb = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        prev_peak_alloc_mb = max(prev_peak_alloc_mb, cur_alloc_mb)
        prev_peak_res_mb = max(prev_peak_res_mb, cur_res_mb)

        _atomic_torch_save({
            "epoch": ep,
            "student": student.state_dict(),
            "bg_proj": bg_proj.state_dict() if bg_proj is not None else {},
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "ema_s": ema_s,
            "ema_init": ema_init,
            "ema_t": ema_t,
            "ema_t_init": ema_t_init,
            "best_top1": best_top1,
            "best_top5": best_top5,
            "final_top1": final_top1,
            "final_top5": final_top5,
            "ep_times": ep_times,
            "peak_cuda_alloc_mb": prev_peak_alloc_mb,
            "peak_cuda_reserved_mb": prev_peak_res_mb,
        }, ckpt_path)
        print(
            f"[ImageNet {tag_str}] Ep {ep:3d}/{epochs} | Top-1 {top1:.2f}% (Best {best_top1:.2f}%) | "
            f"Top-5 {top5:.2f}% | {ep_sec:.1f}s/ep",
            flush=True,
        )

    peak_alloc_mb = max(prev_peak_alloc_mb, float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0)
    peak_res_mb = max(prev_peak_res_mb, float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0)
    mean_sec_ep = float(np.mean(ep_times)) if ep_times else 0.0

    summary = {
        "tag": tag_str,
        "method": method,
        "crop_mode": crop_mode if method in ("simhash", "simhash_bussgang") else "standard_rrc",
        "num_crops": num_crops if (method in ("simhash", "simhash_bussgang") and crop_mode == "fkd_kcrop") else 1,
        "r": r,
        "eta_r": round(eta_r, 4),
        "epochs_completed": completed_ep,
        "epochs_target": epochs,
        "completed": (completed_ep >= epochs) and not stopped_early,
        "seed": seed,
        "precision": "bf16" if use_bf16 else "fp32",
        "lr": lr,
        "weight_decay": weight_decay,
        "tau_rel": tau_rel,
        "lam_rel": lam_rel,
        "lam_bg": lam_bg,
        "kd_alpha": kd_alpha,
        "kd_temp": kd_temp,
        "final_top1": round(final_top1, 2),
        "final_top5": round(final_top5, 2),
        "best_top1": round(best_top1, 2),
        "best_top5": round(best_top5, 2),
        "sec_per_epoch": round(mean_sec_ep, 2),
        "total_gpu_hours": round(float(sum(ep_times)) / 3600.0, 3),
        "peak_cuda_alloc_mb": round(peak_alloc_mb, 1),
        "peak_cuda_reserved_mb": round(peak_res_mb, 1),
        "payload_bytes": payload_bytes,
        "storage_str": format_bytes(payload_bytes),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ============================================================================
# Stage 4: Held-Out ImageNet-100 Pilot (Crop-Mismatch + Hyperparam Lock)
# ============================================================================

def build_heldout_pilot_split(
    train_root: str,
    n_classes: int = 100,
    max_per_class: int = 600,
    val_frac: float = 0.10,
    split_seed: int = 0,
) -> tuple[list[int], list[int], dict[int, int]]:
    """Construct a deterministic ImageNet-100 held-out train/val split from `train/` ONLY.

    NEVER touches ImageNet's 50k `val/` evaluation split.
    """
    raw_ds = torchvision.datasets.ImageFolder(root=train_root)
    total_classes = len(raw_ds.classes)
    step = max(1, total_classes // n_classes)
    chosen_classes = list(range(0, total_classes, step))[:n_classes]
    label_remap = {orig_c: new_c for new_c, orig_c in enumerate(chosen_classes)}
    chosen_set = set(chosen_classes)

    by_cls: dict[int, list[int]] = {c: [] for c in chosen_classes}
    for idx, (_, y) in enumerate(raw_ds.samples):
        if y in chosen_set:
            by_cls[y].append(idx)

    rng = np.random.RandomState(split_seed)
    tr_idx, va_idx = [], []
    for c in chosen_classes:
        pool = list(by_cls[c])
        rng.shuffle(pool)
        if max_per_class > 0:
            pool = pool[:max_per_class]
        n_val = max(1, int(round(len(pool) * val_frac)))
        va_idx.extend(pool[:n_val])
        tr_idx.extend(pool[n_val:])

    tr_idx.sort()
    va_idx.sort()
    return tr_idx, va_idx, label_remap


def run_heldout_pilot(
    data_dir: str,
    work_dir: str,
    pilot_classes: int = 100,
    pilot_max_per_class: int = 600,
    pilot_epochs: int = 30,
    batch_size: int = 256,
    num_workers: int = 8,
    num_crops: int = 4,
    use_bf16: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Held-out ImageNet-100 pilot: Step A compares crop modes; Step B locks (r, tau, lam_rel, lam_bg)."""
    pilot_dir = os.path.join(work_dir, "pilot_in100")
    os.makedirs(pilot_dir, exist_ok=True)
    tr_idx, va_idx, label_remap = build_heldout_pilot_split(
        os.path.join(data_dir, "train"),
        n_classes=pilot_classes,
        max_per_class=pilot_max_per_class,
        val_frac=0.10,
        split_seed=0,
    )
    print(
        f"\n[Pilot] Held-out ImageNet-{len(label_remap)} split from train/ ONLY "
        f"({len(tr_idx):,} train / {len(va_idx):,} pilot-val; ZERO peeking at 50k val/)",
        flush=True,
    )

    # Read diagnostic recommended r if available, else default 128
    diag_path = os.path.join(work_dir, "imagenet_teacher_diagnostics.json")
    r_diag = 128
    if os.path.exists(diag_path):
        r_diag = int(json.load(open(diag_path)).get("recommended_r", 128))
    r_alt = 256 if r_diag <= 128 else 128

    common_kw = dict(
        data_dir=data_dir,
        work_dir=pilot_dir,
        epochs=pilot_epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        lr=0.1,
        weight_decay=1e-4,
        use_bf16=use_bf16,
        seed=seed,
        train_subset_indices=tr_idx,
        val_subset_indices=va_idx,
        val_from_train_dir=True,
        label_remap=label_remap,
        num_classes=len(label_remap),
    )

    # Step A: Crop-Mismatch Ablation (baseline vs center_1view vs multiview_5avg vs fkd_kcrop)
    crop_results: dict[str, Any] = {}
    crop_results["baseline"] = train_imagenet_student(
        method="baseline", run_tag="pilot_baseline", **common_kw,
    )
    for cm in ("center_1view", "multiview_5avg", "fkd_kcrop"):
        sk = extract_imagenet_sketches(
            data_dir, pilot_dir, r=r_diag, crop_mode=cm, num_crops=num_crops,
            batch_size=batch_size, num_workers=num_workers, seed=seed,
            subset_indices=tr_idx, tag="pilot_in100",
        )
        crop_results[cm] = train_imagenet_student(
            sketch_path=sk, method="simhash_bussgang", crop_mode=cm, num_crops=num_crops,
            tau_rel=0.15, lam_rel=5.0, lam_bg=5.0,
            run_tag=f"pilot_crop_{cm}_r{r_diag}", **common_kw,
        )

    best_crop_mode = max(
        ("center_1view", "multiview_5avg", "fkd_kcrop"),
        key=lambda m: crop_results[m]["final_top1"],
    )
    print(f"\n[Pilot Step A Winner] crop_mode={best_crop_mode} (Pilot-Val Final Top-1={crop_results[best_crop_mode]['final_top1']:.2f}%)", flush=True)

    # Step B: Targeted Hyperparameter Sweep on Winning Crop Mode
    sk_diag = _sketch_filename(pilot_dir, r=r_diag, crop_mode=best_crop_mode, num_crops=num_crops, tag="pilot_in100")
    sk_alt = extract_imagenet_sketches(
        data_dir, pilot_dir, r=r_alt, crop_mode=best_crop_mode, num_crops=num_crops,
        batch_size=batch_size, num_workers=num_workers, seed=seed,
        subset_indices=tr_idx, tag="pilot_in100",
    )

    hp_candidates = [
        ("cfg_default", dict(r=r_diag, sk=sk_diag, tau_rel=0.15, lam_rel=5.0, lam_bg=5.0)),
        ("cfg_tau10",   dict(r=r_diag, sk=sk_diag, tau_rel=0.10, lam_rel=5.0, lam_bg=5.0)),
        ("cfg_lam25",   dict(r=r_diag, sk=sk_diag, tau_rel=0.15, lam_rel=2.5, lam_bg=2.5)),
        ("cfg_ralt",    dict(r=r_alt,  sk=sk_alt,  tau_rel=0.15, lam_rel=5.0, lam_bg=5.0)),
    ]
    hp_results: dict[str, Any] = {}
    for name, c in hp_candidates:
        if name == "cfg_default":
            hp_results[name] = {**crop_results[best_crop_mode], "r": r_diag, "tau_rel": 0.15, "lam_rel": 5.0, "lam_bg": 5.0}
        else:
            hp_results[name] = train_imagenet_student(
                sketch_path=c["sk"], method="simhash_bussgang", crop_mode=best_crop_mode, num_crops=num_crops,
                tau_rel=c["tau_rel"], lam_rel=c["lam_rel"], lam_bg=c["lam_bg"],
                run_tag=f"pilot_hp_{name}_{best_crop_mode}_r{c['r']}", **common_kw,
            )

    best_hp_name = max(hp_results.keys(), key=lambda k: hp_results[k]["final_top1"])
    win = hp_results[best_hp_name]

    locked = {
        "locked_from_pilot": True,
        "pilot_classes": len(label_remap),
        "pilot_train_samples": len(tr_idx),
        "pilot_val_samples": len(va_idx),
        "pilot_epochs": pilot_epochs,
        "crop_mode": best_crop_mode,
        "num_crops": num_crops if best_crop_mode == "fkd_kcrop" else 1,
        "r": int(win["r"]),
        "tau_rel": float(win["tau_rel"]),
        "lam_rel": float(win["lam_rel"]),
        "lam_bg": float(win["lam_bg"]),
        "epochs": 100,
        "batch_size": 256,
        "lr": 0.1,
        "weight_decay": 1e-4,
        "lr_milestones": [30, 60, 90],
        "precision": "bf16" if use_bf16 else "fp32",
        "pilot_crop_ablation": {k: {"final_top1": v["final_top1"], "best_top1": v["best_top1"]} for k, v in crop_results.items()},
        "pilot_hp_sweep": {k: {"final_top1": v["final_top1"], "best_top1": v["best_top1"], "r": v["r"], "tau_rel": v["tau_rel"], "lam_rel": v["lam_rel"], "lam_bg": v["lam_bg"]} for k, v in hp_results.items()},
    }
    lock_path = os.path.join(work_dir, "locked_imagenet_config.json")
    with open(lock_path, "w") as f:
        json.dump(locked, f, indent=2)
    print(
        f"\n[Pilot LOCKED] crop_mode={locked['crop_mode']} | r={locked['r']} | "
        f"tau={locked['tau_rel']} | lam_rel={locked['lam_rel']} | lam_bg={locked['lam_bg']} -> {lock_path}",
        flush=True,
    )
    return locked


# ============================================================================
# Stage 6: Priority-Ordered Full ImageNet-1K Suite Orchestrator
# ============================================================================

def run_priority_suite(
    data_dir: str,
    work_dir: str,
    methods: list[str] | None = None,
    config_override: dict[str, Any] | None = None,
    num_workers: int = 8,
    seed: int = 42,
    max_hours: float | None = None,
) -> dict[str, Any]:
    """Run full 100-epoch ImageNet-1K suite in exact priority order, stopping cleanly on budget."""
    lock_path = os.path.join(work_dir, "locked_imagenet_config.json")
    cfg: dict[str, Any] = {
        "crop_mode": "center_1view",
        "num_crops": 4,
        "r": 128,
        "tau_rel": 0.15,
        "lam_rel": 5.0,
        "lam_bg": 5.0,
        "epochs": 100,
        "batch_size": 256,
        "lr": 0.1,
        "weight_decay": 1e-4,
        "precision": "fp32",
    }
    if os.path.exists(lock_path):
        cfg.update(json.load(open(lock_path)))
        print(f"[Suite] Loaded locked config from {lock_path}", flush=True)
    if config_override:
        cfg.update(config_override)

    run_order = methods or list(PRIORITY_SUITE_ORDER)
    needs_sketches = any(m in ("simhash", "simhash_bussgang") for m in run_order)
    sk_path = None
    if needs_sketches:
        sk_path = extract_imagenet_sketches(
            data_dir=data_dir,
            work_dir=work_dir,
            r=int(cfg["r"]),
            crop_mode=str(cfg["crop_mode"]),
            num_crops=int(cfg["num_crops"]),
            batch_size=int(cfg["batch_size"]),
            num_workers=num_workers,
            seed=seed,
        )

    suite_t0 = time.time()
    results: dict[str, Any] = {}
    out_path = os.path.join(work_dir, "summary_imagenet_suite.json")

    for method in run_order:
        rem_hours = None
        if max_hours is not None:
            elapsed_h = (time.time() - suite_t0) / 3600.0
            rem_hours = max_hours - elapsed_h
            if rem_hours <= 0.0:
                print(f"[Suite Budget Stop] Out of budget before starting '{method}'.", flush=True)
                break

        res = train_imagenet_student(
            data_dir=data_dir,
            work_dir=work_dir,
            sketch_path=sk_path,
            method=method,
            crop_mode=str(cfg["crop_mode"]),
            num_crops=int(cfg["num_crops"]),
            epochs=int(cfg["epochs"]),
            batch_size=int(cfg["batch_size"]),
            num_workers=num_workers,
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
            tau_rel=float(cfg["tau_rel"]),
            lam_rel=float(cfg["lam_rel"]),
            lam_bg=float(cfg["lam_bg"]),
            use_bf16=(cfg["precision"] == "bf16"),
            seed=seed,
            max_hours=rem_hours,
        )
        results[method] = res
        with open(out_path, "w") as f:
            json.dump({"config": cfg, "priority_order": run_order, "methods": results}, f, indent=2)
        if not res["completed"]:
            break

    print("\n" + "=" * 110)
    print("IMAGENET-1K SUITE SUMMARY (ResNet-34 -> ResNet-18, 100 ep)")
    print("=" * 110)
    for m, st in results.items():
        print(
            f"  {m:<18s} | Ep {st['epochs_completed']:3d}/{st['epochs_target']} | "
            f"Final Top-1 {st['final_top1']:5.2f}% (Best {st['best_top1']:5.2f}%) | "
            f"Top-5 {st['final_top5']:5.2f}% | {st['storage_str']:>9s} | "
            f"{st['sec_per_epoch']:5.1f}s/ep ({st['total_gpu_hours']:.2f}h) | VRAM {st['peak_cuda_alloc_mb']:.0f}MB"
        )
    print(f"Published FP32 Anchors: CE ~69.75% | KD 70.66-71.03% | CRD 71.17% | DKD 71.70% | DIST 72.07%")
    print(f"Saved -> {out_path}", flush=True)
    return {"config": cfg, "methods": results}


# ============================================================================
# CLI Entry Point
# ============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Turnkey Cloud-GPU ImageNet-1K Suite (ResNet-34 -> ResNet-18)")
    p.add_argument(
        "--stage",
        default="suite",
        choices=["preflight", "diagnose", "profile_gpu", "pilot", "extract", "train", "both", "suite"],
    )
    p.add_argument("--data-dir", required=False, default="", help="Path to ImageNet-1K root (contains train/ and val/)")
    p.add_argument("--work-dir", required=True, help="Writable checkpoint & summary directory (e.g., persistent disk / Drive)")
    p.add_argument("--method", default="simhash_bussgang", choices=PRIORITY_SUITE_ORDER)
    p.add_argument("--suite-methods", nargs="+", default=None, choices=PRIORITY_SUITE_ORDER)
    p.add_argument("--crop-mode", default="center_1view", choices=["center_1view", "multiview_5avg", "fkd_kcrop"])
    p.add_argument("--num-crops", type=int, default=4, help="Number of deterministic crops K for fkd_kcrop mode")
    p.add_argument("--r", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--tau-rel", type=float, default=0.15)
    p.add_argument("--lam-rel", type=float, default=5.0)
    p.add_argument("--lam-bg", type=float, default=5.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast (default: exact FP32 matching mdistiller)")
    p.add_argument("--diag-samples", type=int, default=50000)
    p.add_argument("--pilot-classes", type=int, default=100)
    p.add_argument("--pilot-max-per-class", type=int, default=600)
    p.add_argument("--pilot-epochs", type=int, default=30)
    p.add_argument("--max-hours", type=float, default=None, help="Optional soft wall-clock budget in hours for preemptible cloud GPUs")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.stage == "profile_gpu":
        profile_gpu_efficiency(
            work_dir=args.work_dir, r=args.r, batch_size=args.batch_size, use_bf16=args.bf16,
        )
        return

    if not args.data_dir:
        raise ValueError(f"--data-dir is required for --stage {args.stage}")

    _preflight_check(args.data_dir, args.work_dir)
    if args.stage == "preflight":
        return

    if args.stage == "diagnose":
        run_offline_diagnostics(
            args.data_dir, args.work_dir, n_samples=args.diag_samples,
            batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        )
        return

    if args.stage == "pilot":
        run_heldout_pilot(
            args.data_dir, args.work_dir,
            pilot_classes=args.pilot_classes, pilot_max_per_class=args.pilot_max_per_class,
            pilot_epochs=args.pilot_epochs, batch_size=args.batch_size,
            num_workers=args.num_workers, num_crops=args.num_crops,
            use_bf16=args.bf16, seed=args.seed,
        )
        return

    if args.stage == "suite":
        override = None
        if not os.path.exists(os.path.join(args.work_dir, "locked_imagenet_config.json")):
            override = {
                "crop_mode": args.crop_mode,
                "num_crops": args.num_crops,
                "r": args.r,
                "tau_rel": args.tau_rel,
                "lam_rel": args.lam_rel,
                "lam_bg": args.lam_bg,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "precision": "bf16" if args.bf16 else "fp32",
            }
        run_priority_suite(
            args.data_dir, args.work_dir, methods=args.suite_methods,
            config_override=override, num_workers=args.num_workers,
            seed=args.seed, max_hours=args.max_hours,
        )
        return

    sk_path = _sketch_filename(args.work_dir, r=args.r, crop_mode=args.crop_mode, num_crops=args.num_crops)
    if args.stage in ("extract", "both") and args.method in ("simhash", "simhash_bussgang"):
        sk_path = extract_imagenet_sketches(
            args.data_dir, args.work_dir, r=args.r, crop_mode=args.crop_mode,
            num_crops=args.num_crops, batch_size=args.batch_size,
            num_workers=args.num_workers, seed=args.seed,
        )
    if args.stage in ("train", "both"):
        train_imagenet_student(
            args.data_dir, args.work_dir, sketch_path=sk_path, method=args.method,
            crop_mode=args.crop_mode, num_crops=args.num_crops,
            epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, weight_decay=args.weight_decay,
            tau_rel=args.tau_rel, lam_rel=args.lam_rel, lam_bg=args.lam_bg,
            kd_alpha=args.kd_alpha, kd_temp=args.kd_temp,
            use_bf16=args.bf16, num_workers=args.num_workers,
            seed=args.seed, max_hours=args.max_hours,
        )


if __name__ == "__main__":
    main()
