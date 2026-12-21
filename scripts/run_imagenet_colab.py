"""Complete Turnkey Cloud-GPU ImageNet-1K Suite (ResNet-34 -> ResNet-18).

Implements the hardened, pre-registered cloud-GPU ImageNet-1K workflow:
  Stage 1 (`preflight`)      : Verify ImageNet-1K layout (1,000 train/val classes) and disk writability.
  Stage 2 (`diagnose`)       : Zero-training-cost offline ResNet-34 feature diagnostics at r = 64, 128, 256:
                               PCA explained variance (eta_r), unweighted Gram MAE/MSE across 1-bit
                               PCA+RandOrth, 1-bit Haar RandOrth, iso-storage Random INT8, PCA+INT8,
                               and Product Quantization (PQ), exact Proposition 2 mini-batch (B=256)
                               KL softmax-weighted share & MSE ratio, held-out Bussgang recovery
                               cosine, and teacher neural collapse (NC_1).
  Stage 3 (`profile_gpu`)    : Synthetic GPU compute/VRAM benchmark across all 5 methods.
  Stage 4 (`profile_loader`) : Real-data 200-step JPEG DataLoader + GPU throughput benchmark for
                               `baseline` and `kd_online` so you know exact wall-clock hours on
                               your specific Colab/cloud VM BEFORE starting a 100-epoch run!
  Stage 5 (`pilot`)          : Held-out 1,000-class train-slice pilot (default: 1,000 classes x
                               100 imgs/class, 90/10 split drawn strictly from `train/` — ZERO
                               peeking at ImageNet's 50k `val/` set, while matching ImageNet-1K's
                               exact 1,000-class mini-batch relational sparsity!). Compares
                               `multiview_5avg` vs `center_1view` vs `fkd_kcrop` (with CE-on-FKD
                               augmentation control and a 1.0 pp tie-break favoring 1x-storage
                               19.6 MB modes, gated by --max-sketch-mb <= 80 MB). Locks winner to
                               `work_dir/locked_imagenet_config.json`.
  Stage 6 (`extract`)        : Single-pass offline ResNet-34 sketch extraction on full 1.28M
                               ImageNet-1K with SHA-1 dataset alignment fingerprint.
  Stage 7 (`train`/`suite`)  : Full 100-epoch ImageNet-1K training (BS=256, SGD lr=0.1, momentum=0.9,
                               wd=1e-4, MultiStepLR [30, 60, 90] x0.1, strict IEEE FP32 default
                               with optional --tf32 or --bf16). Preemption-safe atomic resume with
                               checkpoint config validation, per-epoch RNG non-replay, and
                               --max-hours budget guard (including extraction + eval wall time).

Priority run order (`--stage suite`):
  1. baseline          (Student-only CE sanity check vs published ~69.75%)
  2. simhash_bussgang  (Dual SimHash-CSD, orth_cos)
  3. simhash           (Rel-Only ablation)
  4. sp_online         (Live ResNet-34 Online SP ablation with identical Eq. 4 loss)
  5. kd_online         (Live ResNet-34 Online KD sanity check vs published 70.66-71.03%)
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
import math
import os
import random
import shutil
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
    LLOYD_2BIT_LEVELS,
    LLOYD_2BIT_THRESH,
    BussgangProjector,
    _gaussian_lloyd_max_codebook,
    bussgang_1bit_loss,
    center_and_normalize,
    charikar_cosine_matrix,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    dkd_loss_fn,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    pack_mixed_bit_residual,
    pack_sparse_topk,
    quantize_fingerprints,
    zkd_loss_fn,
)
from simhash_csd.utils import format_bytes, set_seed


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PRIORITY_SUITE_ORDER = ["baseline", "simhash_bussgang", "simhash", "sp_online", "kd_online"]
EXTENDED_IMAGENET_METHODS = [
    "dual_2bit_global",
    "residual_readout_zkd",
    "residual_readout_dkd",
    "residual_unified_zkd",
    "residual_unified_dkd",
    "mixed_bit_logits",
    "sparse_topk_logits",
]
ALL_IMAGENET_METHODS = PRIORITY_SUITE_ORDER + EXTENDED_IMAGENET_METHODS
_BIT_SHIFTS = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)
_TWO_BIT_SHIFTS = torch.tensor([6, 4, 2, 0], dtype=torch.uint8)


# ============================================================================
# Backend Precision & cuDNN Configuration
# ============================================================================

def configure_cuda_backend(allow_tf32: bool = False, deterministic: bool = False) -> dict[str, bool]:
    """Configure TF32 and cuDNN consistently across training and profiling.

    Avoids the silent cuDNN deterministic slowdown introduced by set_seed()
    and makes FP32 vs TF32 explicit and auditable.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    return {"allow_tf32": bool(allow_tf32), "cudnn_deterministic": bool(deterministic)}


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
    """Stateless deterministic RandomResizedCrop + HFlip parameters (top, left, h, w, hflip)."""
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
# Datasets & Alignment Fingerprinting
# ============================================================================

def compute_dataset_samples_sha1(root: str, subset_indices: list[int] | None = None) -> tuple[int, str]:
    """Compute (N, SHA-1) over ordered relative sample paths to verify sketch-dataset alignment."""
    ds = torchvision.datasets.ImageFolder(root=root)
    indices = subset_indices if subset_indices is not None else range(len(ds.samples))
    h = hashlib.sha1()
    count = 0
    for raw_idx in indices:
        path, cls = ds.samples[raw_idx]
        rel = os.path.relpath(path, root)
        h.update(f"{rel}:{cls}\n".encode("utf-8"))
        count += 1
    return count, h.hexdigest()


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
            # 1 center crop + 4 RandomResizedCrop views averaged before sketching
            views.append(self.center_tf(img))
            for k in range(4):
                views.append(apply_deterministic_rrc(
                    img, sample_idx=local_idx, crop_k=k, crop_seed=self.crop_seed,
                    size=self.size, scale=(0.25, 1.0),
                ))
        else:
            for k in range(self.num_crops):
                views.append(apply_deterministic_rrc(
                    img, sample_idx=local_idx, crop_k=k, crop_seed=self.crop_seed,
                    size=self.size, scale=(0.08, 1.0),
                ))
        return torch.stack(views, dim=0), label, local_idx


class FKDCropTrainImageFolder(Dataset):
    """Training dataset for fkd_kcrop: picks k in [0, K) per sample and applies exact view k."""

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
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.subset_indices) if self.subset_indices is not None else len(self.ds)

    def __getitem__(self, local_idx: int) -> tuple[torch.Tensor, int, int, int]:
        raw_idx = self.subset_indices[local_idx] if self.subset_indices is not None else local_idx
        img, label = self.ds[raw_idx]
        if self.label_remap is not None:
            label = self.label_remap[label]
        # Deterministic crop selection from (crop_seed, epoch, local_idx) for exact replay across resume!
        mix = (
            (self.crop_seed * 0x9E3779B1)
            ^ (self.epoch * 0x85EBCA77)
            ^ (local_idx * 0xC2B2AE3D)
        ) & 0xFFFFFFFFFFFFFFFF
        k = int(mix % max(1, self.num_crops))
        tensor = apply_deterministic_rrc(
            img, sample_idx=local_idx, crop_k=k, crop_seed=self.crop_seed,
            size=self.size, scale=(0.08, 1.0),
        )
        return tensor, label, local_idx, k


# ============================================================================
# Model, Bit-Packing, & Atomic Checkpointing Helpers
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


def _pack_2bit_lloyd_nd(proj: torch.Tensor, sigma: float) -> torch.Tensor:
    """Pack 2D (N, r) or 3D (N, M, r) projections into uint8 using 4-level Gaussian Lloyd-Max."""
    orig_shape = proj.shape[:-1]
    r = proj.shape[-1]
    z = proj.detach().cpu().float().reshape(-1, r) / max(float(sigma), 1e-8)
    q = torch.zeros(z.shape, dtype=torch.uint8)
    q = torch.where(z >= -LLOYD_2BIT_THRESH, torch.ones_like(q), q)
    q = torch.where(z >= 0.0, torch.full_like(q, 2), q)
    q = torch.where(z >= LLOYD_2BIT_THRESH, torch.full_like(q, 3), q)
    pad = (4 - (r % 4)) % 4
    if pad > 0:
        q = F.pad(q, (0, pad), value=0)
    packed = (
        (q[:, 0::4] << 6) | (q[:, 1::4] << 4) | (q[:, 2::4] << 2) | q[:, 3::4]
    ).contiguous()
    return packed.reshape(*orig_shape, packed.shape[1])


def _unpack_batch_2bit_and_readout(
    sk_runtime: dict[str, Any],
    idx: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    crop_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """True per-minibatch O(B*(r+K)) packed 2-bit decoder (supports 2D/3D, residuals, 1-bit fallback, readout).

    Never materializes a full N x r or N x K decoded table in host or device memory.
    """
    packed = sk_runtime["packed_bits"]
    r = int(sk_runtime["r"])
    idx_dev = idx.to(packed.device)
    if packed.ndim == 3:
        assert crop_k is not None, "crop_k required for 3D fkd_kcrop 2-bit tables"
        k_dev = crop_k.to(packed.device)
        sub = packed[idx_dev, k_dev].to(device, non_blocking=True)
        flat_idx = idx_dev.long() * int(packed.shape[1]) + k_dev.long()
    else:
        sub = packed[idx_dev].to(device, non_blocking=True)
        flat_idx = idx_dev.long()

    shifts = _TWO_BIT_SHIFTS.to(device)
    codes = ((sub.unsqueeze(-1) >> shifts) & 3).reshape(sub.size(0), -1)[:, :r].long()
    lut = sk_runtime["lloyd_lut"]
    sigma_r = float(sk_runtime["sigma"])
    q_vals = lut[codes]  # (B, r) in {-1.5104, -0.4528, +0.4528, +1.5104}
    raw = q_vals * sigma_r

    if sk_runtime.get("centroids") is not None:
        m_hat = sk_runtime["centroids"]
        h = m_hat[labels.to(device=device, dtype=torch.long)] + raw
        if sk_runtime.get("fallback_bits") is not None:
            fb_bytes = sk_runtime["fallback_bits"]
            f_cpu = flat_idx.to(fb_bytes.device)
            fb_flag = ((fb_bytes[f_cpu >> 3] >> (7 - (f_cpu & 7))) & 1).bool().to(device, non_blocking=True)
            sigma_g = float(sk_runtime["fallback_sigma_g"])
            h = torch.where(fb_flag.unsqueeze(1), q_vals * sigma_g, h)
    else:
        h = raw

    readout_logits: torch.Tensor | None = None
    if sk_runtime.get("W_proj") is not None:
        readout_logits = h @ sk_runtime["W_proj"].T + sk_runtime["mean_logits"]
    return h, readout_logits


def _prepare_mixed_bit_runtime(pack: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Precompute small shared tables (centroids, V_hat, Lloyd LUTs) for O(B*K) packed decoding."""
    active_bits = pack["bits"].cpu().numpy().astype(np.int32)
    luts = [torch.from_numpy(_gaussian_lloyd_max_codebook(int(b))[0]).to(device) for b in active_bits]
    offsets = np.cumsum([0] + [int(b) for b in active_bits[:-1]]).tolist() if len(active_bits) > 0 else []
    centroids = dequantize_fingerprints(pack["centroids"], device=device)
    v_hat = dequantize_fingerprints(pack["V_T"], device=device).T if len(active_bits) > 0 else None
    sigmas = pack["sigmas"].to(device=device, dtype=torch.float32)
    return {
        "stream": pack["stream"].contiguous(),  # kept packed uint8 on host (tiny)
        "total_bits": int(pack["total_bits_per_sample"]),
        "active_bits": [int(b) for b in active_bits],
        "bit_offsets": offsets,
        "luts": luts,
        "sigmas": sigmas,
        "V_hat": v_hat,
        "centroids": centroids,
        "use_class_residual": bool(pack["use_class_residual"]),
        "num_crops": int(pack.get("num_crops", 1)),
    }


def _unpack_batch_mixed_bit_logits(
    rt: dict[str, Any],
    idx: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    crop_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """True per-minibatch O(B*K) packed bitstream decoder for mixed-bit residual logits.

    Handles arbitrary bit-widths crossing byte boundaries without ever unpacking the full dataset!
    """
    B = int(idx.numel())
    total_b = rt["total_bits"]
    if rt["use_class_residual"]:
        base = rt["centroids"][labels.to(device=device, dtype=torch.long)]
    else:
        base = rt["centroids"].expand(B, -1)
    if total_b == 0 or rt["V_hat"] is None:
        return base

    idx_np = idx.detach().cpu().numpy().astype(np.int64)
    if rt["num_crops"] > 1 and crop_k is not None:
        flat_np = idx_np * rt["num_crops"] + crop_k.detach().cpu().numpy().astype(np.int64)
    else:
        flat_np = idx_np

    stream_np = rt["stream"].numpy()
    n_bytes_stream = len(stream_np)
    # Extract exact per-row bit slice for ONLY the B selected rows (handles arbitrary byte crossings)
    max_span_bytes = (total_b + 7) // 8 + 1
    row_bits = np.zeros((B, total_b), dtype=np.uint8)
    for row_i, r_idx in enumerate(flat_np):
        bit_start = int(r_idx) * total_b
        byte_start = bit_start >> 3
        bit_shift = bit_start & 7
        byte_end = min(n_bytes_stream, byte_start + max_span_bytes)
        unpacked = np.unpackbits(stream_np[byte_start:byte_end])
        row_bits[row_i] = unpacked[bit_shift : bit_shift + total_b]

    row_bits_t = torch.from_numpy(row_bits).to(device=device, dtype=torch.long)
    d_act = len(rt["active_bits"])
    coeffs = torch.empty((B, d_act), device=device, dtype=torch.float32)
    for col_j, (b_int, pos) in enumerate(zip(rt["active_bits"], rt["bit_offsets"])):
        codes = torch.zeros(B, device=device, dtype=torch.long)
        for s in range(b_int):
            codes = (codes << 1) | row_bits_t[:, pos + s]
        coeffs[:, col_j] = rt["luts"][col_j][codes] * rt["sigmas"][col_j]
    return base + coeffs @ rt["V_hat"].T


def _unpack_batch_sparse_logits(
    pack: dict[str, Any],
    idx: torch.Tensor,
    device: torch.device,
    crop_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """True per-minibatch O(B*K) packed decoder for sparse INT8 top-k logits."""
    num_crops = int(pack.get("num_crops", 1))
    flat_idx = (idx.long() * num_crops + crop_k.long()) if (num_crops > 1 and crop_k is not None) else idx.long()
    f_cpu = flat_idx.cpu()
    K = int(pack["shape"][1])
    b_idx = pack["indices"][f_cpu].to(device=device, dtype=torch.long)
    vmin = pack["vmin"][f_cpu].to(device=device, dtype=torch.float32).unsqueeze(1)
    span = pack["span"][f_cpu].to(device=device, dtype=torch.float32).unsqueeze(1)
    vals = vmin + (pack["values"][f_cpu].to(device=device, dtype=torch.float32) / 255.0) * span
    out = vmin.expand(len(f_cpu), K).clone()
    out.scatter_(1, b_idx, vals)
    return out


def _atomic_torch_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = f"{dst}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _preflight_check(data_dir: str, work_dir: str, expected_classes: int = 1000) -> None:
    split_classes: dict[str, list[str]] = {}
    for split in ("train", "val"):
        sp = os.path.join(data_dir, split)
        if not os.path.isdir(sp):
            raise FileNotFoundError(f"Missing ImageNet split directory: {sp}")
        cls_names = sorted(d.name for d in os.scandir(sp) if d.is_dir())
        if expected_classes > 0 and len(cls_names) != expected_classes:
            raise RuntimeError(f"Expected {expected_classes} class folders in {sp}, found {len(cls_names)}")
        split_classes[split] = cls_names
    if split_classes["train"] != split_classes["val"]:
        raise RuntimeError("Class folder names in train/ and val/ do not match!")
    os.makedirs(work_dir, exist_ok=True)
    probe = os.path.join(work_dir, ".write_test")
    with open(probe, "w") as f:
        f.write("ok")
    os.remove(probe)
    print(f"[Preflight OK] {data_dir} & writable {work_dir}", flush=True)


def _sketch_filename(
    work_dir: str,
    r: int,
    crop_mode: str,
    num_crops: int,
    tag: str = "imagenet",
    quant_mode: str = "1bit",
    residual_mode: str = "none",
    residual_fallback: str = "none",
) -> str:
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    if quant_mode == "1bit" and residual_mode == "none":
        return os.path.join(work_dir, f"{tag}_resnet34_simhash_r{r}_{suffix}_1bit.pt")
    fb_s = f"_fb{residual_fallback}" if residual_fallback != "none" else ""
    res_s = "_res" if residual_mode == "class_residual" else "_glob"
    return os.path.join(work_dir, f"{tag}_resnet34_{quant_mode}{res_s}{fb_s}_r{r}_{suffix}.pt")


def _make_loader(
    ds: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    kw: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    if generator is not None:
        kw["generator"] = generator
    if num_workers > 0:
        kw["prefetch_factor"] = 4
        kw["persistent_workers"] = True
    return DataLoader(ds, **kw)


def _proportional_multistep_lr(opt: torch.optim.Optimizer, epochs: int) -> torch.optim.lr_scheduler.MultiStepLR:
    """Proportional [30%, 60%, 90%] MultiStepLR so pilot and 100-ep full runs share the exact schedule family."""
    m1 = max(1, int(round(0.3 * epochs)))
    m2 = max(m1 + 1, int(round(0.6 * epochs)))
    m3 = max(m2 + 1, int(round(0.9 * epochs)))
    milestones = [m for m in (m1, m2, m3) if m < epochs]
    return torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1)


# ============================================================================
# Stage 2: Offline ResNet-34 Teacher Diagnostics (Zero Student Training Cost!)
# ============================================================================

def _find_dominance_cos_threshold(rhs: float, C_T: int) -> float:
    """Exact Proposition 2 dominance threshold using kappa(C_T) = C_T^2 / ((C_T - 1)(C_T + 2))."""
    lo, hi = 0.0, 0.9999
    kappa = (C_T * C_T) / ((C_T - 1.0) * (C_T + 2.0))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        theta = math.acos(mid)
        s = math.sin(theta)
        h_val = float("inf") if s < 1e-8 else (theta * (math.pi - theta) / (s * s))
        if h_val < rhs * kappa:
            lo = mid
        else:
            hi = mid
    return lo


def _pq_reconstruct_unit(
    u_fit: torch.Tensor,
    u_eval: torch.Tensor,
    n_subspaces: int,
    n_centroids: int = 256,
    n_iters: int = 10,
    seed: int = 42,
) -> torch.Tensor:
    """Simple zero-dependency Product Quantization (M subspaces x 8-bit codebooks = M bytes/sample)."""
    N_fit, C = u_fit.shape
    M = min(n_subspaces, C)
    if C % M != 0:
        # Pad or crop to divisible multiple
        pad = M - (C % M)
        u_fit = F.pad(u_fit, (0, pad))
        u_eval = F.pad(u_eval, (0, pad))
    d_sub = u_fit.shape[1] // M
    K = min(n_centroids, max(2, N_fit // 2))
    gen = torch.Generator().manual_seed(seed)

    recon_parts = []
    for m in range(M):
        sl = slice(m * d_sub, (m + 1) * d_sub)
        x_f = u_fit[:, sl]
        x_e = u_eval[:, sl]
        init_idx = torch.randperm(N_fit, generator=gen)[:K]
        centroids = x_f[init_idx].clone()
        for _ in range(n_iters):
            dists = torch.cdist(x_f, centroids)
            assign = dists.argmin(dim=1)
            new_c = torch.zeros_like(centroids)
            counts = torch.zeros(K, dtype=x_f.dtype)
            new_c.index_add_(0, assign, x_f)
            counts.index_add_(0, assign, torch.ones(N_fit, dtype=x_f.dtype))
            valid = counts > 0
            centroids[valid] = new_c[valid] / counts[valid].unsqueeze(1)
        assign_e = torch.cdist(x_e, centroids).argmin(dim=1)
        recon_parts.append(centroids[assign_e])
    recon = torch.cat(recon_parts, dim=1)[:, :C]
    return F.normalize(recon, p=2, dim=1)


def compute_teacher_diagnostics_from_features(
    feats: torch.Tensor,
    labels: torch.Tensor,
    r_values: list[int] = [64, 128, 256],
    tau_values: list[float] = [0.10, 0.15, 0.20],
    batch_size: int = 256,
    seed: int = 42,
    eval_pairs_n: int = 2048,
    include_pq: bool = True,
) -> dict[str, Any]:
    """Compute zero-training-cost offline diagnostics on teacher features (N, C_T).

    Includes 1-bit PCA+RandOrth, 1-bit Haar RandOrth, iso-storage Random INT8,
    iso-storage PCA+INT8, and iso-storage Product Quantization (PQ) Gram checks.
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

    gen = torch.Generator().manual_seed(seed)
    n_sub = min(N, eval_pairs_n)
    n_sub = max(batch_size, (n_sub // batch_size) * batch_size) if N >= batch_size else N
    perm = torch.randperm(N, generator=gen)[:n_sub]
    u_sub = u_all[perm]
    G_true = u_sub @ u_sub.T
    off_mask = ~torch.eye(n_sub, dtype=torch.bool)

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
        R_int8_rand = make_random_matrix(C_T, r_int8, seed=seed, orthogonal=True)
        R_int8_pca, eta_int8_pca = make_pca_rand_orth_matrix(u_all, r=r_int8, seed=seed, max_fit=min(N, 50000))

        s1_pca = dequantize_fingerprints(quantize_fingerprints(u_sub @ R_pca, mode="1bit"))
        s1_haar = dequantize_fingerprints(quantize_fingerprints(u_sub @ R_haar, mode="1bit"))
        s8_rand = F.normalize(dequantize_fingerprints(quantize_fingerprints(u_sub @ R_int8_rand, mode="int8")), p=2, dim=1)
        s8_pca = F.normalize(dequantize_fingerprints(quantize_fingerprints(u_sub @ R_int8_pca, mode="int8")), p=2, dim=1)

        G_pca = charikar_cosine_matrix(s1_pca)
        G_haar = charikar_cosine_matrix(s1_haar)
        G_int8 = s8_rand @ s8_rand.T
        G_int8_pca = s8_pca @ s8_pca.T

        pq_mae, pq_mse = None, None
        if include_pq and r_int8 >= 4:
            u_pq = _pq_reconstruct_unit(u_bg[:min(n_tr, 4096)], u_sub, n_subspaces=r_int8, n_centroids=min(256, max(16, n_tr // 4)), n_iters=8, seed=seed)
            G_pq = u_pq @ u_pq.T
            pq_mae = round(float((G_pq[off_mask] - G_true[off_mask]).abs().mean()), 5)
            pq_mse = round(float(((G_pq[off_mask] - G_true[off_mask]) ** 2).mean()), 5)

        c_max = _find_dominance_cos_threshold(8.0 - float(r) / float(C_T), C_T=C_T)
        frac_in_zone = float((G_true[off_mask].abs() < c_max).float().mean())

        eff_bs = min(batch_size, n_sub)
        n_batches = max(1, n_sub // eff_bs)
        eye = torch.eye(eff_bs, dtype=torch.bool)
        sw_by_tau: dict[str, Any] = {}
        for tau in tau_values:
            shares, m_pca, m_haar, m_i8, m_i8_pca = [], [], [], [], []
            for bi in range(n_batches):
                sl = slice(bi * eff_bs, (bi + 1) * eff_bs)
                gt = G_true[sl, sl]
                w = torch.softmax(gt.masked_fill(eye, -1e9) / tau, dim=1)
                shares.append(float((w * (gt.abs() < c_max).float()).sum(dim=1).mean()))
                m_pca.append(float((w * (G_pca[sl, sl] - gt) ** 2).sum(dim=1).mean()))
                m_haar.append(float((w * (G_haar[sl, sl] - gt) ** 2).sum(dim=1).mean()))
                m_i8.append(float((w * (G_int8[sl, sl] - gt) ** 2).sum(dim=1).mean()))
                m_i8_pca.append(float((w * (G_int8_pca[sl, sl] - gt) ** 2).sum(dim=1).mean()))
            sw_by_tau[f"tau_{tau:.2f}"] = {
                "softmax_weight_in_prop2_zone": round(float(np.mean(shares)), 5),
                "sw_mse_1bit_pca": round(float(np.mean(m_pca)), 5),
                "sw_mse_1bit_haar": round(float(np.mean(m_haar)), 5),
                "sw_mse_int8_rand": round(float(np.mean(m_i8)), 5),
                "sw_mse_int8_pca": round(float(np.mean(m_i8_pca)), 5),
                "ratio_int8rand_over_1bit_pca": round(float(np.mean(m_i8) / max(np.mean(m_pca), 1e-12)), 2),
                "ratio_int8pca_over_1bit_pca": round(float(np.mean(m_i8_pca) / max(np.mean(m_pca), 1e-12)), 2),
                "ratio_int8rand_over_1bit_haar": round(float(np.mean(m_i8) / max(np.mean(m_haar), 1e-12)), 2),
            }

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
            "pca_eta_int8_isostorage": round(float(eta_int8_pca), 4),
            "prop2_c_max": round(float(c_max), 4),
            "prop2_theta_min_deg": round(math.degrees(math.acos(c_max)), 1),
            "unweighted_frac_in_prop2_zone": round(frac_in_zone, 5),
            "gram_mae_1bit_pca": round(float((G_pca[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mae_1bit_haar": round(float((G_haar[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mae_int8_rand": round(float((G_int8[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mae_int8_pca": round(float((G_int8_pca[off_mask] - G_true[off_mask]).abs().mean()), 5),
            "gram_mae_pq_isostorage": pq_mae,
            "gram_mse_1bit_pca": round(float(((G_pca[off_mask] - G_true[off_mask]) ** 2).mean()), 5),
            "gram_mse_int8_rand": round(float(((G_int8[off_mask] - G_true[off_mask]) ** 2).mean()), 5),
            "gram_mse_int8_pca": round(float(((G_int8_pca[off_mask] - G_true[off_mask]) ** 2).mean()), 5),
            "gram_mse_pq_isostorage": pq_mse,
            "bussgang_subspace_recovery_cos": round(bg_cos, 4),
            "softmax_weighted": sw_by_tau,
        }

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
    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, "imagenet_teacher_diagnostics.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_ds = torchvision.datasets.ImageFolder(root=os.path.join(data_dir, "train"))
    N_total = len(raw_ds)
    rng = np.random.RandomState(seed)
    if n_samples < N_total:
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
    loader = _make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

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

    print("\n" + "=" * 114)
    print(f"IMAGENET RESNET-34 OFFLINE DIAGNOSTICS (N={diag['n_samples']:,}, NC_1={diag['geometry']['nc1_trw_over_trb']:.3f}, mu_intra={diag['geometry']['mu_intra_cos']:.3f})")
    print("=" * 114)
    for k, st in diag["per_r"].items():
        sw = st["softmax_weighted"]["tau_0.15"]
        pq_s = f"{st['gram_mae_pq_isostorage']:.4f}" if st["gram_mae_pq_isostorage"] is not None else "n/a"
        print(
            f"  {k:<4s} | eta={st['pca_eta_r']:.3f} | MAE 1b-PCA/Haar/INT8-R/INT8-P/PQ: "
            f"{st['gram_mae_1bit_pca']:.4f}/{st['gram_mae_1bit_haar']:.4f}/{st['gram_mae_int8_rand']:.4f}/{st['gram_mae_int8_pca']:.4f}/{pq_s} | "
            f"Prop2(0.15): {100*sw['softmax_weight_in_prop2_zone']:.2f}% ({sw['ratio_int8rand_over_1bit_pca']:.2f}x R / {sw['ratio_int8pca_over_1bit_pca']:.2f}x P) | "
            f"BG={st['bussgang_subspace_recovery_cos']:.3f}"
        )
    print(f"Recommended r: {diag['recommended_r']} | Saved -> {out_path}", flush=True)
    return diag


# ============================================================================
# Stage 3 & 4: Synthetic GPU Profiler & Real-Data DataLoader Benchmark
# ============================================================================

def profile_gpu_efficiency(
    work_dir: str,
    r: int = 128,
    batch_size: int = 256,
    warmup_steps: int = 10,
    bench_steps: int = 40,
    use_bf16: bool = False,
    allow_tf32: bool = False,
    img_size: int = 224,
    num_classes: int = 1000,
    pretrained_teacher: bool = False,
) -> dict[str, Any]:
    """Measure synthetic GPU compute latency & peak VRAM (excludes JPEG decode; run profile_loader too!)."""
    os.makedirs(work_dir, exist_ok=True)
    backend_cfg = configure_cuda_backend(allow_tf32=allow_tf32, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    methods = list(PRIORITY_SUITE_ORDER)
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
            "compute_only_sec_per_epoch": round(proj_sec_ep, 1),
            "compute_only_100ep_gpu_hours": round(proj_100ep_hrs, 2),
            "peak_alloc_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_res_mb, 1),
        }
        del student, bg_proj, teacher, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dual_ms = rows["simhash_bussgang"]["ms_per_step"]
    summary = {
        "device": gpu_name,
        "precision": "bf16" if use_bf16 else ("tf32" if allow_tf32 else "fp32_strict"),
        "backend": backend_cfg,
        "batch_size": batch_size,
        "r": r,
        "note": "Synthetic on-device tensors (GPU compute only; run --stage profile_loader for real JPEG decode throughput).",
        "speedup_dual_vs_sp_online": round(rows["sp_online"]["ms_per_step"] / max(dual_ms, 1e-9), 3),
        "speedup_dual_vs_kd_online": round(rows["kd_online"]["ms_per_step"] / max(dual_ms, 1e-9), 3),
        "methods": rows,
    }
    out_path = os.path.join(work_dir, "imagenet_gpu_efficiency_profile.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 108)
    print(f"IMAGENET SYNTHETIC GPU COMPUTE PROFILE ({gpu_name}, {summary['precision']}, BS={batch_size}, r={r})")
    print("=" * 108)
    for m, st in rows.items():
        print(
            f"  {m:<18s} | {st['ms_per_step']:6.2f} ms/step | {st['images_per_sec']:7.1f} img/s | "
            f"compute-only ~{st['compute_only_100ep_gpu_hours']:4.2f}h/100ep | "
            f"VRAM: {st['peak_alloc_mb']:6.1f} MB (res {st['peak_reserved_mb']:6.1f} MB)"
        )
    print(f"Saved -> {out_path}", flush=True)
    return summary


def profile_real_loader(
    data_dir: str,
    work_dir: str,
    batch_size: int = 256,
    num_workers: int = 8,
    bench_steps: int = 200,
    warmup_steps: int = 20,
    use_bf16: bool = False,
    allow_tf32: bool = False,
    img_size: int = 224,
    num_classes: int = 1000,
    pretrained_teacher: bool = False,
) -> dict[str, Any]:
    """Measure real-data end-to-end throughput (JPEG decoding + GPU train) for baseline & kd_online."""
    os.makedirs(work_dir, exist_ok=True)
    configure_cuda_backend(allow_tf32=allow_tf32, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = IndexedImageFolder(os.path.join(data_dir, "train"), transform=_train_transform(img_size))
    eff_bs = min(batch_size, len(ds))
    loader = _make_loader(ds, batch_size=eff_bs, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"), drop_last=len(ds) >= eff_bs)
    steps_per_ep = max(1, len(ds) // eff_bs)

    out: dict[str, Any] = {"batch_size": eff_bs, "num_workers": num_workers, "dataset_size": len(ds), "methods": {}}
    for method in ("baseline", "kd_online"):
        student = torchvision.models.resnet18(weights=None, num_classes=num_classes).to(device)
        if device.type == "cuda":
            student = student.to(memory_format=torch.channels_last)
        teacher = None
        if method == "kd_online":
            w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_teacher else None
            teacher = torchvision.models.resnet34(weights=w, num_classes=num_classes).to(device).eval()
            if device.type == "cuda":
                teacher = teacher.to(memory_format=torch.channels_last)
            for p in teacher.parameters():
                p.requires_grad = False
        opt = torch.optim.SGD(student.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        amp_en = (device.type == "cuda") and use_bf16

        step = 0
        t0 = 0.0
        measured = 0
        it = iter(loader)
        total_needed = warmup_steps + bench_steps
        while step < total_needed:
            try:
                imgs, targets, _, _ = next(it)
            except StopIteration:
                it = iter(loader)
                imgs, targets, _, _ = next(it)
            if step == warmup_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            if device.type == "cuda":
                imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                imgs = imgs.to(device)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_en):
                logits, _ = _extract_penultimate(student, imgs)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits, _ = _extract_penultimate(teacher, imgs)
            ce = F.cross_entropy(logits.float(), targets)
            if teacher is not None:
                kl = F.kl_div(F.log_softmax(logits.float(), dim=1), F.softmax(t_logits.float(), dim=1), reduction="batchmean")
                loss = 0.5 * ce + 0.5 * kl
            else:
                loss = ce
            loss.backward()
            opt.step()
            step += 1
            if step > warmup_steps:
                measured += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        img_s = (measured * eff_bs) / max(elapsed, 1e-9)
        sec_ep = (elapsed / max(1, measured)) * steps_per_ep
        out["methods"][method] = {
            "real_images_per_sec": round(img_s, 1),
            "projected_sec_per_epoch": round(sec_ep, 1),
            "projected_100ep_hours": round((sec_ep * 100.0) / 3600.0, 2),
        }
        del student, teacher, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out["real_speedup_offline_vs_kd_online"] = round(
        out["methods"]["baseline"]["real_images_per_sec"] / max(out["methods"]["kd_online"]["real_images_per_sec"], 1e-9),
        3,
    )
    out_path = os.path.join(work_dir, "imagenet_real_loader_profile.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== REAL-DATA DATALOADER + GPU PROFILE ===", flush=True)
    for m, st in out["methods"].items():
        print(f"  {m:<12s} | {st['real_images_per_sec']:7.1f} img/s | ~{st['projected_sec_per_epoch']:6.1f} s/ep | ~{st['projected_100ep_hours']:5.2f} h / 100 ep", flush=True)
    print(f"Real end-to-end offline vs online speedup: {out['real_speedup_offline_vs_kd_online']:.2f}x | Saved -> {out_path}", flush=True)
    return out


# ============================================================================
# Stage 6: Offline ResNet-34 Sketch Extraction (All 3 Crop Modes + SHA-1 Check)
# ============================================================================

@torch.no_grad()
def extract_imagenet_sketches(
    data_dir: str,
    work_dir: str,
    r: int = 128,
    crop_mode: str = "multiview_5avg",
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
    quant_mode: str = "1bit",
    residual_mode: str = "none",
    residual_fallback: str = "none",
    save_classifier_readout: bool = False,
    num_classes: int = 1000,
    label_remap: dict[int, int] | None = None,
) -> str:
    """Phase 1: Single-pass ResNet-34 extraction -> packed 1-bit or 2-bit (global or class-residual + INT8 readout + 1-bit fallback)."""
    assert crop_mode in ("center_1view", "multiview_5avg", "fkd_kcrop")
    assert quant_mode in ("1bit", "2bit_lloyd")
    assert residual_mode in ("none", "class_residual")
    assert residual_fallback in ("none", "argmax", "norm")
    os.makedirs(work_dir, exist_ok=True)
    train_root = os.path.join(data_dir, "train")
    expected_n, expected_sha1 = compute_dataset_samples_sha1(train_root, subset_indices=subset_indices)
    out_path = _sketch_filename(
        work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, tag=tag,
        quant_mode=quant_mode, residual_mode=residual_mode, residual_fallback=residual_fallback,
    )

    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if sk.get("num_samples") == expected_n and sk.get("samples_sha1") == expected_sha1:
            print(f"[SKIP] Verified sketch table already exists: {out_path} (N={expected_n:,}, sha1={expected_sha1[:8]})", flush=True)
            return out_path
        raise RuntimeError(
            f"Existing sketch file {out_path} does NOT match dataset at {train_root}! "
            f"Sketch has (N={sk.get('num_samples')}, sha1={str(sk.get('samples_sha1'))[:8]}) vs "
            f"dataset (N={expected_n}, sha1={expected_sha1[:8]}). Remove or rename the stale file."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    if crop_mode == "center_1view":
        ds: Dataset = IndexedImageFolder(
            train_root, transform=_eval_transform(img_size),
            subset_indices=subset_indices, label_remap=label_remap,
        )
        eff_bs = batch_size
    else:
        ds = MultiViewExtractImageFolder(
            train_root, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            size=img_size, subset_indices=subset_indices,
        )
        n_views = 5 if crop_mode == "multiview_5avg" else num_crops
        eff_bs = max(16, batch_size // n_views)

    loader = _make_loader(ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    if teacher_model is None:
        teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
    else:
        teacher = teacher_model.to(device).eval()

    W_T = teacher.fc.weight.detach().cpu().float()
    b_T = teacher.fc.bias.detach().cpu().float() if teacher.fc.bias is not None else torch.zeros(W_T.shape[0])
    K_cls = int(W_T.shape[0]) if num_classes <= 0 else int(num_classes)
    N = len(ds)
    C_T = int(W_T.shape[1])
    labels_all = torch.empty(N, dtype=torch.long)
    need_logits = save_classifier_readout or (residual_fallback == "argmax")
    # Track mean logits & per-crop argmax without keeping huge FP32 N x M x K logit tables in RAM!
    mean_logits_sum = torch.zeros(K_cls, dtype=torch.float64)
    mean_logits_cnt = 0
    argmax_all = torch.empty((N, num_crops) if crop_mode == "fkd_kcrop" else (N,), dtype=torch.int16) if need_logits else None

    if crop_mode == "fkd_kcrop":
        feats = torch.empty((N, num_crops, C_T), dtype=torch.float16)
        for step, (views, y_b, idx) in enumerate(loader):
            if label_remap is not None:
                y_b = torch.tensor([label_remap[int(v)] for v in y_b], dtype=torch.long)
            labels_all[idx] = y_b.long()
            B, K_v, C, H, W = views.shape
            flat_imgs = views.reshape(B * K_v, C, H, W).to(device, non_blocking=True)
            lg, f = _extract_penultimate(teacher, flat_imgs)
            feats[idx] = f.reshape(B, K_v, C_T).half().cpu()
            if need_logits and argmax_all is not None:
                lg_cpu = lg.float().cpu()
                mean_logits_sum += lg_cpu.double().sum(dim=0)
                mean_logits_cnt += lg_cpu.shape[0]
                argmax_all[idx] = lg_cpu.argmax(dim=1).reshape(B, K_v).to(torch.int16)
            if step % 250 == 0:
                print(f"[Extract {crop_mode}] {min((step + 1) * eff_bs, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)
    elif crop_mode == "multiview_5avg":
        feats = torch.empty((N, C_T), dtype=torch.float16)
        for step, (views, y_b, idx) in enumerate(loader):
            if label_remap is not None:
                y_b = torch.tensor([label_remap[int(v)] for v in y_b], dtype=torch.long)
            labels_all[idx] = y_b.long()
            B, V, C, H, W = views.shape
            flat_imgs = views.reshape(B * V, C, H, W).to(device, non_blocking=True)
            lg, f = _extract_penultimate(teacher, flat_imgs)
            feats[idx] = f.reshape(B, V, C_T).mean(dim=1).half().cpu()
            if need_logits and argmax_all is not None:
                lg_avg = lg.float().reshape(B, V, -1).mean(dim=1).cpu()
                mean_logits_sum += lg_avg.double().sum(dim=0)
                mean_logits_cnt += lg_avg.shape[0]
                argmax_all[idx] = lg_avg.argmax(dim=1).to(torch.int16)
            if step % 250 == 0:
                print(f"[Extract {crop_mode}] {min((step + 1) * eff_bs, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)
    else:
        feats = torch.empty((N, C_T), dtype=torch.float16)
        for step, (imgs, y_b, idx, _) in enumerate(loader):
            labels_all[idx] = y_b.long()
            imgs = imgs.to(device, non_blocking=True)
            lg, f = _extract_penultimate(teacher, imgs)
            feats[idx] = f.half().cpu()
            if need_logits and argmax_all is not None:
                lg_cpu = lg.float().cpu()
                mean_logits_sum += lg_cpu.double().sum(dim=0)
                mean_logits_cnt += lg_cpu.shape[0]
                argmax_all[idx] = lg_cpu.argmax(dim=1).to(torch.int16)
            if step % 500 == 0:
                print(f"[Extract {crop_mode}] {min((step + 1) * eff_bs, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)

    if teacher_model is None:
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    use_center_std = (residual_mode == "class_residual") or save_classifier_readout
    is_3d = (crop_mode == "fkd_kcrop")
    # Compute global mean & RMS across all extracted rows (streaming-safe over chunks)
    if is_3d:
        mean = feats.float().mean(dim=(0, 1)).unsqueeze(0)  # (1, C_T)
        sq_sum = 0.0
        for s0 in range(0, N, 16384):
            dc = feats[s0 : s0 + 16384].float() - mean.unsqueeze(1)
            sq_sum += float(dc.pow(2).sum().item())
        rms_val = max(math.sqrt(sq_sum / float(max(1, N * num_crops))), 1e-8)
        # Fit PCA on a balanced sample of all crops (eliminates view-0 bias)
        fit_n = min(N, 50000)
        fit_rows = feats[:fit_n, 0, :].float() - mean
    else:
        mean = feats.float().mean(dim=0, keepdim=True)
        d_all = feats.float() - mean
        rms_val = max(float(d_all.norm(p=2, dim=1).pow(2).mean().sqrt().item()), 1e-8)
        fit_rows = d_all

    u_fit = (fit_rows / rms_val) if use_center_std else F.normalize(fit_rows, p=2, dim=1)
    if use_pca_rand_orth:
        R, eta_r = make_pca_rand_orth_matrix(u_fit, r=r, seed=seed, max_fit=min(len(u_fit), 50000))
    else:
        R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        eta_r = min(1.0, float(r) / float(C_T))
    del u_fit, fit_rows

    extra_artifacts: dict[str, Any] = {}
    if quant_mode == "1bit":
        if is_3d:
            packed_chunks = []
            for start in range(0, N, 32768):
                end = min(N, start + 32768)
                u_chunk = F.normalize(feats[start:end].float() - mean.unsqueeze(1), p=2, dim=-1)
                packed_chunks.append(_pack_1bit_signs(u_chunk @ R))
            packed = torch.cat(packed_chunks, dim=0)
        else:
            u_all = F.normalize(feats.float() - mean, p=2, dim=1)
            packed = _pack_1bit_signs(u_all @ R)
        payload_bytes = int(packed.numel() * packed.element_size()) + 4
    else:
        # 2-bit Lloyd-Max (Global or Class-Conditional Residual + optional 1-bit fallback + INT8 W_T R readout)
        if is_3d:
            phi_list = []
            for start in range(0, N, 16384):
                end = min(N, start + 16384)
                dc = feats[start:end].float() - mean.unsqueeze(1)
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=-1)
                phi_list.append(uc @ R)
            phi = torch.cat(phi_list, dim=0)  # (N, M, r)
            y_exp = labels_all.unsqueeze(1).expand(N, num_crops).reshape(-1)
            phi_flat = phi.reshape(-1, r)
        else:
            dc = feats.float() - mean
            uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
            phi = uc @ R  # (N, r)
            y_exp = labels_all
            phi_flat = phi

        if residual_mode == "class_residual":
            m_c = torch.zeros(K_cls, r, dtype=torch.float32)
            for c in range(K_cls):
                m = y_exp == c
                if m.any():
                    m_c[c] = phi_flat[m].mean(dim=0)
            centroids_pack = quantize_fingerprints(m_c, mode="int8")
            m_hat = dequantize_fingerprints(centroids_pack)
            e_flat = phi_flat - m_hat[y_exp]
            extra_artifacts["class_centroids"] = centroids_pack

            if residual_fallback in ("argmax", "norm"):
                if residual_fallback == "argmax":
                    assert argmax_all is not None
                    fb_mask = y_exp != argmax_all.reshape(-1).long()
                else:
                    fb_mask = e_flat.pow(2).sum(dim=1) > phi_flat.pow(2).sum(dim=1)
                res_rows = ~fb_mask
                sigma_r = float(e_flat[res_rows].pow(2).mean().sqrt().clamp(min=1e-8).item()) if res_rows.any() else float(e_flat.pow(2).mean().sqrt().clamp(min=1e-8).item())
                sigma_g = float(phi_flat[fb_mask].pow(2).mean().sqrt().clamp(min=1e-8).item()) if int(fb_mask.sum().item()) >= 64 else float(phi_flat.pow(2).mean().sqrt().clamp(min=1e-8).item())
                target_flat = torch.where(fb_mask.unsqueeze(1), phi_flat * (sigma_r / sigma_g), e_flat)
                extra_artifacts["fallback_bits"] = torch.from_numpy(np.packbits(fb_mask.numpy().astype(np.uint8)))
                extra_artifacts["fallback_sigma_g"] = torch.tensor([sigma_g], dtype=torch.float32)
                extra_artifacts["fallback_rate"] = round(float(fb_mask.float().mean().item()), 4)
            else:
                sigma_r = float(e_flat.pow(2).mean().sqrt().clamp(min=1e-8).item())
                target_flat = e_flat
            target_nd = target_flat.reshape(phi.shape)
            packed = _pack_2bit_lloyd_nd(target_nd, sigma_r)
            extra_artifacts["sigma"] = torch.tensor([sigma_r], dtype=torch.float32)
        else:
            sigma_g = float(phi_flat.pow(2).mean().sqrt().clamp(min=1e-8).item())
            packed = _pack_2bit_lloyd_nd(phi, sigma_g)
            extra_artifacts["sigma"] = torch.tensor([sigma_g], dtype=torch.float32)

        if save_classifier_readout:
            W_proj = (rms_val * (W_T @ R)).float()  # (K_cls, r)
            mean_lg = (mean_logits_sum / float(max(1, mean_logits_cnt))).float().half()
            extra_artifacts["classifier_readout"] = {
                "W_proj": quantize_fingerprints(W_proj, mode="int8"),
                "mean_logits": mean_lg,
            }

        payload_bytes = int(packed.numel() * packed.element_size()) + 4 + compute_pack_bytes(extra_artifacts)

    blob = {
        "packed_bits": packed,
        "quant_mode": quant_mode,
        "residual_mode": residual_mode,
        "residual_fallback": residual_fallback,
        "feat_norm_mode": "center_std" if use_center_std else "center_l2",
        "shape": (N, num_crops, r) if is_3d else (N, r),
        "num_samples": expected_n,
        "samples_sha1": expected_sha1,
        "r": r,
        "crop_mode": crop_mode,
        "num_crops": num_crops if is_3d else 1,
        "crop_seed": crop_seed,
        "eta_r": float(eta_r),
        "seed": seed,
        "payload_bytes": payload_bytes,
        "extract_seconds": round(time.time() - t0, 1),
        **extra_artifacts,
    }
    _atomic_torch_save(blob, out_path)
    print(
        f"[Extract DONE] {out_path} ({quant_mode}/{residual_mode}/fb={residual_fallback}, {crop_mode}, "
        f"{format_bytes(payload_bytes)}, eta_r={eta_r:.3f}, sha1={expected_sha1[:8]}) in {(time.time()-t0)/60:.1f}m",
        flush=True,
    )
    return out_path


@torch.no_grad()
def extract_imagenet_logit_baseline(
    data_dir: str,
    work_dir: str,
    codec: str = "mixed_bit",
    target_total_bytes: int = 0,
    top_m: int = 10,
    crop_mode: str = "multiview_5avg",
    num_crops: int = 4,
    crop_seed: int = 2026,
    batch_size: int = 256,
    num_workers: int = 8,
    subset_indices: list[int] | None = None,
    tag: str = "imagenet",
    img_size: int = 224,
    num_classes: int = 1000,
    label_remap: dict[int, int] | None = None,
    teacher_model: nn.Module | None = None,
) -> str:
    """Extract packed mixed-bit class-residual logits or sparse top-k logits for fair ImageNet comparison."""
    assert codec in ("mixed_bit", "sparse_topk")
    os.makedirs(work_dir, exist_ok=True)
    train_root = os.path.join(data_dir, "train")
    expected_n, expected_sha1 = compute_dataset_samples_sha1(train_root, subset_indices=subset_indices)
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    out_path = os.path.join(work_dir, f"{tag}_resnet34_{codec}_{suffix}.pt")
    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if sk.get("num_samples") == expected_n and sk.get("samples_sha1") == expected_sha1:
            return out_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if crop_mode == "center_1view":
        ds: Dataset = IndexedImageFolder(train_root, transform=_eval_transform(img_size), subset_indices=subset_indices, label_remap=label_remap)
        eff_bs = batch_size
    else:
        ds = MultiViewExtractImageFolder(train_root, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed, size=img_size, subset_indices=subset_indices)
        n_v = 5 if crop_mode == "multiview_5avg" else num_crops
        eff_bs = max(16, batch_size // n_v)
    loader = _make_loader(ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    teacher = (
        torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
        if teacher_model is None else teacher_model.to(device).eval()
    )
    N = len(ds)
    is_3d = (crop_mode == "fkd_kcrop")
    M = num_crops if is_3d else 1
    logits_all = torch.empty((N, M, num_classes) if is_3d else (N, num_classes), dtype=torch.float32)
    labels_all = torch.empty(N, dtype=torch.long)

    for batch in loader:
        if crop_mode == "center_1view":
            imgs, y_b, idx, _ = batch
            labels_all[idx] = y_b.long()
            lg, _ = _extract_penultimate(teacher, imgs.to(device, non_blocking=True))
            logits_all[idx] = lg.float().cpu()
        else:
            views, y_b, idx = batch
            if label_remap is not None:
                y_b = torch.tensor([label_remap[int(v)] for v in y_b], dtype=torch.long)
            labels_all[idx] = y_b.long()
            B, V, C, H, W = views.shape
            lg, _ = _extract_penultimate(teacher, views.reshape(B * V, C, H, W).to(device, non_blocking=True))
            lg = lg.float().reshape(B, V, -1).cpu()
            logits_all[idx] = lg if is_3d else lg.mean(dim=1)

    if teacher_model is None:
        del teacher

    flat_logits = logits_all.reshape(-1, num_classes)
    flat_labels = labels_all.unsqueeze(1).expand(N, M).reshape(-1) if is_3d else labels_all
    if codec == "mixed_bit":
        budget = target_total_bytes if target_total_bytes > 0 else int(flat_logits.shape[0] * 32 + num_classes * (num_classes + 2) + 4096)
        pack = pack_mixed_bit_residual(flat_logits, flat_labels, target_total_bytes=budget, num_classes=num_classes)
    else:
        pack = pack_sparse_topk(flat_logits, top_m=top_m, quant="int8")
    pack["num_crops"] = M
    payload_bytes = compute_pack_bytes(pack)
    _atomic_torch_save({
        "codec": codec,
        "pack": pack,
        "num_samples": expected_n,
        "samples_sha1": expected_sha1,
        "crop_mode": crop_mode,
        "num_crops": M,
        "crop_seed": crop_seed,
        "payload_bytes": payload_bytes,
    }, out_path)
    return out_path


# ============================================================================
# Evaluation & Phase 2 Student Training (All 5 Methods + Safe Atomic Resume)
# ============================================================================

@torch.no_grad()
def evaluate_imagenet(model: nn.Module, loader: DataLoader, device: torch.device, use_bf16: bool = False) -> tuple[float, float]:
    model.eval()
    c1, c5, total = 0, 0, 0
    amp_en = (device.type == "cuda") and use_bf16
    for batch in loader:
        imgs, targets = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        if device.type == "cuda":
            imgs = imgs.to(memory_format=torch.channels_last)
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
    crop_mode: str = "multiview_5avg",
    train_aug: str = "auto",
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
    allow_tf32: bool = False,
    seed: int = 42,
    train_subset_indices: list[int] | None = None,
    val_subset_indices: list[int] | None = None,
    val_from_train_dir: bool = False,
    label_remap: dict[int, int] | None = None,
    num_classes: int = 1000,
    img_size: int = 224,
    run_tag: str | None = None,
    teacher_model: nn.Module | None = None,
    max_hours: float | None = None,
    local_ckpt_dir: str | None = None,
    drive_sync_every: int = 5,
) -> dict[str, Any]:
    """Phase 2: Train ResNet-18 student on ImageNet-1K (or pilot split) with true per-minibatch packed decoding."""
    assert method in ALL_IMAGENET_METHODS, f"Unknown method {method}; expected one of {ALL_IMAGENET_METHODS}"
    assert train_aug in ("auto", "standard", "fkd")
    set_seed(seed)
    backend_cfg = configure_cuda_backend(allow_tf32=allow_tf32, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(work_dir, exist_ok=True)

    train_root = os.path.join(data_dir, "train")
    val_root = train_root if val_from_train_dir else os.path.join(data_dir, "val")

    teacher = None
    packed_bits = None
    sk_runtime: dict[str, Any] | None = None
    mixed_rt: dict[str, Any] | None = None
    sparse_pack: dict[str, Any] | None = None
    r, eta_r, payload_bytes = 0, 1.0, 0
    offline_feature_methods = (
        "simhash", "simhash_bussgang", "dual_2bit_global",
        "residual_readout_zkd", "residual_readout_dkd",
        "residual_unified_zkd", "residual_unified_dkd",
    )
    if method in offline_feature_methods or method in ("mixed_bit_logits", "sparse_topk_logits"):
        assert sketch_path is not None and os.path.exists(sketch_path), f"Missing artifact file: {sketch_path}"
        sk = torch.load(sketch_path, map_location="cpu", weights_only=False)
        exp_n, exp_sha1 = compute_dataset_samples_sha1(train_root, subset_indices=train_subset_indices)
        if sk.get("num_samples") != exp_n or sk.get("samples_sha1") != exp_sha1:
            raise RuntimeError(
                f"Sketch alignment mismatch! {sketch_path} has (N={sk.get('num_samples')}, sha1={str(sk.get('samples_sha1'))[:8]}) "
                f"but active dataset has (N={exp_n}, sha1={exp_sha1[:8]})."
            )
        payload_bytes = int(sk["payload_bytes"])
        crop_mode = str(sk.get("crop_mode", crop_mode))
        num_crops = int(sk.get("num_crops", num_crops))
        crop_seed = int(sk.get("crop_seed", crop_seed))
        if method in ("simhash", "simhash_bussgang"):
            packed_bits = sk["packed_bits"].to(device)
            r = int(sk["r"])
            eta_r = float(sk["eta_r"])
        elif method in offline_feature_methods:
            r = int(sk["r"])
            eta_r = float(sk["eta_r"])
            sk_runtime = {
                "packed_bits": sk["packed_bits"].to(device),
                "r": r,
                "sigma": float(sk["sigma"].item()),
                "lloyd_lut": torch.tensor(LLOYD_2BIT_LEVELS, device=device, dtype=torch.float32),
                "centroids": dequantize_fingerprints(sk["class_centroids"], device=device) if "class_centroids" in sk else None,
                "fallback_bits": sk["fallback_bits"].to(device) if "fallback_bits" in sk else None,
                "fallback_sigma_g": float(sk["fallback_sigma_g"].item()) if "fallback_sigma_g" in sk else 0.0,
                "W_proj": dequantize_fingerprints(sk["classifier_readout"]["W_proj"], device=device) if "classifier_readout" in sk else None,
                "mean_logits": sk["classifier_readout"]["mean_logits"].to(device=device, dtype=torch.float32).unsqueeze(0) if "classifier_readout" in sk else None,
            }
        elif method == "mixed_bit_logits":
            mixed_rt = _prepare_mixed_bit_runtime(sk["pack"], device=device)
        elif method == "sparse_topk_logits":
            sparse_pack = sk["pack"]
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

    use_fkd_aug = (train_aug == "fkd") or (train_aug == "auto" and method in (offline_feature_methods + ("mixed_bit_logits", "sparse_topk_logits")) and crop_mode == "fkd_kcrop")
    if use_fkd_aug:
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
    dl_gen = torch.Generator()
    train_loader = _make_loader(
        train_ds, batch_size=eff_bs, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), drop_last=drop_last, generator=dl_gen,
    )
    val_loader = _make_loader(
        val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )

    student = torchvision.models.resnet18(weights=None, num_classes=num_classes).to(device)
    if device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    needs_proj = method in ("simhash_bussgang", "dual_2bit_global", "residual_unified_zkd", "residual_unified_dkd")
    orth_p = "matrix_exp" if method in ("dual_2bit_global", "residual_unified_zkd", "residual_unified_dkd") else "soft"
    bg_proj = BussgangProjector(512, r, orth_param=orth_p).to(device) if needs_proj else None
    if bg_proj is not None and orth_p == "matrix_exp":
        opt = torch.optim.SGD(
            [
                {"params": list(student.parameters()), "lr": lr, "weight_decay": weight_decay},
                {"params": list(bg_proj.parameters()), "lr": lr, "weight_decay": 0.0},
            ],
            momentum=0.9,
        )
    else:
        params = list(student.parameters()) + (list(bg_proj.parameters()) if bg_proj is not None else [])
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    sched = _proportional_multistep_lr(opt, epochs=epochs)

    precision_str = "bf16" if use_bf16 else ("tf32" if allow_tf32 else "fp32_strict")
    if run_tag is not None:
        tag_str = run_tag
    elif method in ("simhash", "simhash_bussgang"):
        tag_str = f"{method}_{crop_mode}_r{r}_s{seed}"
    else:
        tag_str = f"{method}_s{seed}" if not use_fkd_aug else f"{method}_fkd{num_crops}_s{seed}"

    drive_ckpt_path = os.path.join(work_dir, f"ckpt_{tag_str}.pt")
    local_ckpt_path = os.path.join(local_ckpt_dir, f"ckpt_{tag_str}.pt") if local_ckpt_dir else drive_ckpt_path
    summary_path = os.path.join(work_dir, f"summary_{tag_str}.json")

    run_cfg = {
        "method": method,
        "crop_mode": crop_mode if method in ("simhash", "simhash_bussgang") else ("fkd_kcrop" if use_fkd_aug else "standard_rrc"),
        "train_aug": "fkd" if use_fkd_aug else "standard",
        "num_crops": num_crops if use_fkd_aug else 1,
        "r": r,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "tau_rel": tau_rel,
        "lam_rel": lam_rel,
        "lam_bg": lam_bg,
        "kd_alpha": kd_alpha,
        "kd_temp": kd_temp,
        "precision": precision_str,
        "seed": seed,
    }

    start_ep, best_top1, best_top5 = 1, 0.0, 0.0
    final_top1, final_top5 = 0.0, 0.0
    ema_s = torch.zeros(1, 512, device=device)
    ema_t = torch.zeros(1, 512, device=device)
    ema_init = False
    ema_t_init = False
    ep_train_times: list[float] = []
    ep_wall_times: list[float] = []
    prev_peak_alloc_mb = 0.0
    prev_peak_res_mb = 0.0

    # Pick whichever checkpoint (local SSD or Drive) has the strictly higher epoch
    resume_path = None
    best_resume_ep = -1
    for cand in dict.fromkeys([local_ckpt_path, drive_ckpt_path]):
        if cand and os.path.exists(cand):
            try:
                cand_st = torch.load(cand, map_location="cpu", weights_only=False)
                cand_ep = int(cand_st.get("epoch", 0))
                if cand_ep > best_resume_ep:
                    best_resume_ep = cand_ep
                    resume_path = cand
            except Exception as exc:
                print(f"[Resume WARN] Ignoring unreadable checkpoint {cand}: {exc}", flush=True)
    if resume_path is not None:
        st = torch.load(resume_path, map_location=device, weights_only=False)
        saved_cfg = st.get("run_cfg")
        if saved_cfg is not None and saved_cfg != run_cfg:
            raise RuntimeError(
                f"Checkpoint config mismatch at {resume_path}!\n"
                f"  Saved:   {saved_cfg}\n"
                f"  Current: {run_cfg}\n"
                "Refusing silent mismatched resume. Use a distinct --work-dir or run_tag."
            )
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
        ep_train_times = list(st.get("ep_train_times", st.get("ep_times", [])))
        ep_wall_times = list(st.get("ep_wall_times", ep_train_times))
        prev_peak_alloc_mb = float(st.get("peak_cuda_alloc_mb", 0.0))
        prev_peak_res_mb = float(st.get("peak_cuda_reserved_mb", 0.0))
        print(f"[Resume] Verified & loaded {resume_path} at epoch {start_ep}/{epochs} (best Top-1={best_top1:.2f}%)", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    stopped_early = False
    completed_ep = start_ep - 1
    last_synced_ep = completed_ep
    amp_en = (device.type == "cuda") and use_bf16

    try:
        for ep in range(start_ep, epochs + 1):
            # Budget safety check: reserve 1.15x recent full epoch wall time (train + eval) so session never overruns!
            if max_hours is not None:
                elapsed_h = (time.time() - t0) / 3600.0
                est_next_h = (float(np.mean(ep_wall_times[-3:])) * 1.15 / 3600.0) if ep_wall_times else 0.0
                if elapsed_h + est_next_h >= max_hours:
                    stopped_early = True
                    print(
                        f"[Budget Stop] elapsed={elapsed_h:.2f}h + est_next={est_next_h:.2f}h >= max_hours={max_hours:.2f}h "
                        f"before epoch {ep}. Checkpoint preserved.",
                        flush=True,
                    )
                    break

            # Deterministic per-epoch RNG (prevents RNG replay across Colab disconnects!)
            ep_seed = seed * 100003 + ep
            dl_gen.manual_seed(ep_seed)
            random.seed(ep_seed)
            np.random.seed(ep_seed % (2**32 - 1))
            if isinstance(train_ds, FKDCropTrainImageFolder):
                train_ds.set_epoch(ep)

            student.train()
            if bg_proj is not None:
                bg_proj.train()
            # Proportional 10% distillation warmup (matches paper protocol across pilot & 100-ep full runs)
            warm = min(1.0, ep / max(1.0, 0.1 * epochs))
            ep_t0 = time.time()
            n_steps = len(train_loader)

            for step_idx, (imgs, targets, idx, crop_k) in enumerate(train_loader, 1):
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
                elif method in ("simhash", "simhash_bussgang"):
                    with torch.no_grad():
                        bm = feat_f.mean(0, keepdim=True)
                        if not ema_init:
                            ema_s.copy_(bm)
                            ema_init = True
                        else:
                            ema_s.mul_(0.9).add_(bm, alpha=0.1)
                    s_norm = center_and_normalize(feat_f, ema_s)
                    assert packed_bits is not None
                    t_b = _unpack_batch_signs(packed_bits, idx, r, device, crop_k=crop_k)
                    l_rel = csd_jl_relational_loss(s_norm, t_b, is_1bit=True, tau=tau_rel, kl_weight=1.0, mse_weight=1.0)
                    loss = ce + warm * lam_rel * l_rel
                    if bg_proj is not None and lam_bg > 0.0:
                        l_bg = bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_cos", orth_weight=1.0)
                        loss = loss + warm * lam_bg * l_bg
                elif method in ("dual_2bit_global", "residual_readout_zkd", "residual_readout_dkd", "residual_unified_zkd", "residual_unified_dkd"):
                    assert sk_runtime is not None
                    t_h, t_z = _unpack_batch_2bit_and_readout(sk_runtime, idx, targets, device, crop_k=crop_k)
                    loss = ce
                    if method in ("dual_2bit_global", "residual_unified_zkd", "residual_unified_dkd"):
                        with torch.no_grad():
                            bm = feat_f.mean(0, keepdim=True)
                            if not ema_init:
                                ema_s.copy_(bm)
                                ema_init = True
                            else:
                                ema_s.mul_(0.9).add_(bm, alpha=0.1)
                        s_norm = center_and_normalize(feat_f, ema_s)
                        s_bg = (feat_f - ema_s) if method != "dual_2bit_global" else s_norm
                        w_rel = lam_rel if method == "dual_2bit_global" else (0.5 * lam_rel)
                        w_bg = lam_bg if method == "dual_2bit_global" else (0.5 * lam_bg)
                        l_rel = csd_jl_relational_loss(s_norm, t_h, is_1bit=False, tau=tau_rel, kl_weight=1.0, mse_weight=1.0)
                        loss = loss + warm * w_rel * l_rel
                        if bg_proj is not None and w_bg > 0.0:
                            l_bg = bussgang_1bit_loss(bg_proj, s_bg, t_h, mode="orth_cos", orth_weight=0.0)
                            loss = loss + warm * w_bg * l_bg
                    if method in ("residual_readout_zkd", "residual_unified_zkd"):
                        assert t_z is not None
                        loss = loss + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                    elif method in ("residual_readout_dkd", "residual_unified_dkd"):
                        assert t_z is not None
                        loss = loss + warm * dkd_loss_fn(logits_f, t_z, targets, T=1.0, alpha=1.0, beta=2.0)
                elif method == "mixed_bit_logits":
                    assert mixed_rt is not None
                    t_z = _unpack_batch_mixed_bit_logits(mixed_rt, idx, targets, device, crop_k=crop_k)
                    loss = ce + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                elif method == "sparse_topk_logits":
                    assert sparse_pack is not None
                    t_z = _unpack_batch_sparse_logits(sparse_pack, idx, device, crop_k=crop_k)
                    loss = ce + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                else:
                    raise ValueError(f"Unsupported method: {method}")

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at epoch {ep}, step {step_idx}: {loss.item()}")

                loss.backward()
                opt.step()

                if step_idx % 250 == 0:
                    dt = max(time.time() - ep_t0, 1e-6)
                    ips = (step_idx * eff_bs) / dt
                    print(f"  [Ep {ep:3d} {step_idx:4d}/{n_steps}] loss={loss.item():.4f} | {ips:.0f} img/s", flush=True)

            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_train_sec = time.time() - ep_t0

            top1, top5 = evaluate_imagenet(student, val_loader, device, use_bf16=use_bf16)
            ep_wall_sec = time.time() - ep_t0
            ep_train_times.append(ep_train_sec)
            ep_wall_times.append(ep_wall_sec)
            completed_ep = ep

            final_top1, final_top5 = top1, top5
            if top1 > best_top1:
                best_top1, best_top5 = top1, top5

            cur_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
            cur_res_mb = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
            prev_peak_alloc_mb = max(prev_peak_alloc_mb, cur_alloc_mb)
            prev_peak_res_mb = max(prev_peak_res_mb, cur_res_mb)

            ckpt_obj = {
                "epoch": ep,
                "run_cfg": run_cfg,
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
                "ep_train_times": ep_train_times,
                "ep_wall_times": ep_wall_times,
                "peak_cuda_alloc_mb": prev_peak_alloc_mb,
                "peak_cuda_reserved_mb": prev_peak_res_mb,
            }
            _atomic_torch_save(ckpt_obj, local_ckpt_path)
            if local_ckpt_dir and (ep % max(1, drive_sync_every) == 0 or ep == epochs):
                _atomic_copy(local_ckpt_path, drive_ckpt_path)
                last_synced_ep = ep

            print(
                f"[ImageNet {tag_str}] Ep {ep:3d}/{epochs} | Top-1 {top1:.2f}% (Best {best_top1:.2f}%) | "
                f"Top-5 {top5:.2f}% | train {ep_train_sec:.1f}s / wall {ep_wall_sec:.1f}s",
                flush=True,
            )
    finally:
        # Always mirror any newer local checkpoint atomically to persistent Drive (budget stop, exception, or interrupt)
        if local_ckpt_dir and completed_ep > last_synced_ep and os.path.exists(local_ckpt_path):
            _atomic_copy(local_ckpt_path, drive_ckpt_path)

    peak_alloc_mb = max(prev_peak_alloc_mb, float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0)
    peak_res_mb = max(prev_peak_res_mb, float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0)

    summary = {
        "tag": tag_str,
        "method": method,
        "crop_mode": run_cfg["crop_mode"],
        "train_aug": run_cfg["train_aug"],
        "num_crops": run_cfg["num_crops"],
        "r": r,
        "eta_r": round(eta_r, 4),
        "epochs_completed": completed_ep,
        "epochs_target": epochs,
        "completed": (completed_ep >= epochs) and not stopped_early,
        "seed": seed,
        "precision": precision_str,
        "backend": backend_cfg,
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
        "sec_per_epoch_train": round(float(np.mean(ep_train_times)), 2) if ep_train_times else 0.0,
        "sec_per_epoch_wall": round(float(np.mean(ep_wall_times)), 2) if ep_wall_times else 0.0,
        "total_gpu_hours": round(float(sum(ep_wall_times)) / 3600.0, 3),
        "peak_cuda_alloc_mb": round(peak_alloc_mb, 1),
        "peak_cuda_reserved_mb": round(peak_res_mb, 1),
        "payload_bytes": payload_bytes,
        "storage_str": format_bytes(payload_bytes),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ============================================================================
# Stage 5: Held-Out 1,000-Class Pilot (Matches ImageNet-1K Batch Sparsity!)
# ============================================================================

def build_heldout_pilot_split(
    train_root: str,
    n_classes: int = 1000,
    max_per_class: int = 100,
    val_frac: float = 0.10,
    split_seed: int = 0,
) -> tuple[list[int], list[int], dict[int, int]]:
    """Construct a deterministic train/pilot-val split strictly from `train/` ONLY.

    Default (n_classes=1000, max_per_class=100) keeps ALL 1,000 ImageNet classes so
    mini-batch relational sparsity (~0.25 same-class partners at BS=256) matches
    full ImageNet-1K 100%, while NEVER peeking at ImageNet's 50k `val/` set.
    """
    raw_ds = torchvision.datasets.ImageFolder(root=train_root)
    total_classes = len(raw_ds.classes)
    eff_classes = min(n_classes, total_classes)
    step = max(1, total_classes // eff_classes)
    chosen_classes = list(range(0, total_classes, step))[:eff_classes]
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


def _estimated_full_imagenet_sketch_mb(
    r: int,
    crop_mode: str,
    num_crops: int,
    quant_mode: str = "1bit",
    residual_mode: str = "none",
    residual_fallback: str = "none",
    num_classes: int = 1000,
) -> float:
    """Exact full-ImageNet (1,281,167 images) tensor-payload estimate in MiB (Eq. D.6-D.7)."""
    n_img = 1281167
    m = num_crops if crop_mode == "fkd_kcrop" else 1
    if quant_mode == "1bit":
        row_bytes = (r + 7) // 8
        total_b = n_img * m * row_bytes + 4
    else:
        row_bytes = (r + 3) // 4
        total_b = n_img * m * row_bytes + 8
        if residual_mode == "class_residual":
            total_b += num_classes * (2 * r + 6) + 4
        if residual_fallback != "none":
            total_b += (n_img * m + 7) // 8 + 4
    return float(total_b) / (1024.0 * 1024.0)


def run_heldout_pilot(
    data_dir: str,
    work_dir: str,
    pilot_classes: int = 1000,
    pilot_max_per_class: int = 100,
    pilot_epochs: int = 30,
    batch_size: int = 256,
    num_workers: int = 8,
    num_crops: int = 4,
    max_sketch_mb: float = 80.0,
    fkd_tiebreak_pp: float = 1.0,
    use_bf16: bool = False,
    allow_tf32: bool = False,
    seed: int = 42,
    max_hours: float | None = None,
    local_ckpt_dir: str | None = None,
    drive_sync_every: int = 5,
    img_size: int = 224,
    teacher_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Held-out 1,000-class train-slice pilot: crop-mismatch ablation + bounded HP lock."""
    pilot_t0 = time.time()
    pilot_dir = os.path.join(work_dir, "pilot_split")
    os.makedirs(pilot_dir, exist_ok=True)
    pilot_local_ckpt = os.path.join(local_ckpt_dir, "pilot_split") if local_ckpt_dir else None
    if pilot_local_ckpt:
        os.makedirs(pilot_local_ckpt, exist_ok=True)
    tr_idx, va_idx, label_remap = build_heldout_pilot_split(
        os.path.join(data_dir, "train"),
        n_classes=pilot_classes,
        max_per_class=pilot_max_per_class,
        val_frac=0.10,
        split_seed=0,
    )
    print(
        f"\n[Pilot] Held-out {len(label_remap)}-class split from train/ ONLY "
        f"({len(tr_idx):,} train / {len(va_idx):,} pilot-val; ZERO peeking at 50k val/)",
        flush=True,
    )

    diag_path = os.path.join(work_dir, "imagenet_teacher_diagnostics.json")
    r_diag = 128
    if os.path.exists(diag_path):
        r_diag = int(json.load(open(diag_path)).get("recommended_r", 128))
    r_alt = {64: 128, 128: 256, 256: 128}.get(r_diag, 128)

    common_kw = dict(
        data_dir=data_dir,
        work_dir=pilot_dir,
        epochs=pilot_epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        lr=0.1,
        weight_decay=1e-4,
        use_bf16=use_bf16,
        allow_tf32=allow_tf32,
        seed=seed,
        local_ckpt_dir=pilot_local_ckpt,
        drive_sync_every=drive_sync_every,
        train_subset_indices=tr_idx,
        val_subset_indices=va_idx,
        val_from_train_dir=True,
        label_remap=label_remap,
        num_classes=len(label_remap),
        img_size=img_size,
    )

    def _pilot_rem_hours() -> float | None:
        if max_hours is None:
            return None
        rem = max_hours - (time.time() - pilot_t0) / 3600.0
        return max(0.0, rem)

    def _run_pilot_train(**kw: Any) -> dict[str, Any]:
        rem = _pilot_rem_hours()
        if rem is not None and rem <= 0.0:
            return {"completed": False, "budget_stopped": True}
        res = train_imagenet_student(max_hours=rem, **common_kw, **kw)
        return res

    # Step A: Crop-Mismatch Ablation (with CE-on-FKD-crops control!)
    crop_results: dict[str, Any] = {}
    for key, kw in (
        ("baseline_standard", dict(method="baseline", train_aug="standard", run_tag="pilot_baseline_std")),
        ("baseline_fkd", dict(method="baseline", train_aug="fkd", num_crops=num_crops, run_tag=f"pilot_baseline_fkd{num_crops}")),
    ):
        res = _run_pilot_train(**kw)
        if not res.get("completed", False):
            print(f"[Pilot Budget Stop] Interrupted during '{key}'. Re-run identical command to resume.", flush=True)
            return {"locked_from_pilot": False, "completed": False, "stopped_at": key}
        crop_results[key] = res

    candidate_modes = ["multiview_5avg", "center_1view"]
    if _estimated_full_imagenet_sketch_mb(r_diag, "fkd_kcrop", num_crops) <= max_sketch_mb:
        candidate_modes.append("fkd_kcrop")

    for cm in candidate_modes:
        sk = extract_imagenet_sketches(
            data_dir, pilot_dir, r=r_diag, crop_mode=cm, num_crops=num_crops,
            batch_size=batch_size, num_workers=num_workers, seed=seed,
            subset_indices=tr_idx, tag="pilot", img_size=img_size, teacher_model=teacher_model,
        )
        res = _run_pilot_train(
            sketch_path=sk, method="simhash_bussgang", crop_mode=cm, num_crops=num_crops,
            tau_rel=0.15, lam_rel=5.0, lam_bg=5.0,
            run_tag=f"pilot_crop_{cm}_r{r_diag}",
        )
        if not res.get("completed", False):
            print(f"[Pilot Budget Stop] Interrupted during crop mode '{cm}'. Re-run identical command to resume.", flush=True)
            return {"locked_from_pilot": False, "completed": False, "stopped_at": cm}
        crop_results[cm] = res

    # Pre-registered tie-break: prefer 1x-storage (19.6 MB) modes unless fkd_kcrop beats best 1x by >= fkd_tiebreak_pp!
    best_1x = max(("multiview_5avg", "center_1view"), key=lambda m: crop_results[m]["final_top1"])
    best_crop_mode = best_1x
    if "fkd_kcrop" in crop_results:
        if crop_results["fkd_kcrop"]["final_top1"] >= crop_results[best_1x]["final_top1"] + fkd_tiebreak_pp:
            best_crop_mode = "fkd_kcrop"

    base_acc = crop_results["baseline_standard"]["final_top1"]
    win_crop_acc = crop_results[best_crop_mode]["final_top1"]
    if win_crop_acc <= base_acc:
        print(
            f"[WARN] Pilot Step A winner {best_crop_mode} ({win_crop_acc:.2f}%) did NOT beat "
            f"baseline ({base_acc:.2f}%)! Inspect before spending full ImageNet-1K GPU hours.",
            flush=True,
        )
    print(f"\n[Pilot Step A Winner] crop_mode={best_crop_mode} (Pilot-Val Final Top-1={win_crop_acc:.2f}% vs CE={base_acc:.2f}%)", flush=True)

    # Step B: Targeted Hyperparameter Sweep (gated strictly by max_sketch_mb!)
    sk_diag = _sketch_filename(pilot_dir, r=r_diag, crop_mode=best_crop_mode, num_crops=num_crops, tag="pilot")
    hp_candidates: list[tuple[str, dict[str, Any]]] = [
        ("cfg_default", dict(r=r_diag, sk=sk_diag, tau_rel=0.15, lam_rel=5.0, lam_bg=5.0)),
        ("cfg_tau10",   dict(r=r_diag, sk=sk_diag, tau_rel=0.10, lam_rel=5.0, lam_bg=5.0)),
        ("cfg_lam25",   dict(r=r_diag, sk=sk_diag, tau_rel=0.15, lam_rel=2.5, lam_bg=2.5)),
    ]
    if _estimated_full_imagenet_sketch_mb(r_alt, best_crop_mode, num_crops) <= max_sketch_mb:
        sk_alt = extract_imagenet_sketches(
            data_dir, pilot_dir, r=r_alt, crop_mode=best_crop_mode, num_crops=num_crops,
            batch_size=batch_size, num_workers=num_workers, seed=seed,
            subset_indices=tr_idx, tag="pilot", img_size=img_size, teacher_model=teacher_model,
        )
        hp_candidates.append(("cfg_ralt", dict(r=r_alt, sk=sk_alt, tau_rel=0.15, lam_rel=5.0, lam_bg=5.0)))

    hp_results: dict[str, Any] = {}
    for name, c in hp_candidates:
        if name == "cfg_default":
            hp_results[name] = {**crop_results[best_crop_mode], "r": r_diag, "tau_rel": 0.15, "lam_rel": 5.0, "lam_bg": 5.0}
        else:
            res = _run_pilot_train(
                sketch_path=c["sk"], method="simhash_bussgang", crop_mode=best_crop_mode, num_crops=num_crops,
                tau_rel=c["tau_rel"], lam_rel=c["lam_rel"], lam_bg=c["lam_bg"],
                run_tag=f"pilot_hp_{name}_{best_crop_mode}_r{c['r']}",
            )
            if not res.get("completed", False):
                print(f"[Pilot Budget Stop] Interrupted during HP '{name}'. Re-run identical command to resume.", flush=True)
                return {"locked_from_pilot": False, "completed": False, "stopped_at": name}
            hp_results[name] = res

    best_hp_name = max(hp_results.keys(), key=lambda k: hp_results[k]["final_top1"])
    win = hp_results[best_hp_name]

    locked = {
        "locked_from_pilot": True,
        "pilot_classes": len(label_remap),
        "pilot_train_samples": len(tr_idx),
        "pilot_val_samples": len(va_idx),
        "pilot_epochs": pilot_epochs,
        "max_sketch_mb": max_sketch_mb,
        "fkd_tiebreak_pp": fkd_tiebreak_pp,
        "crop_mode": best_crop_mode,
        "num_crops": num_crops if best_crop_mode == "fkd_kcrop" else 1,
        "r": int(win["r"]),
        "tau_rel": float(win["tau_rel"]),
        "lam_rel": float(win["lam_rel"]),
        "lam_bg": float(win["lam_bg"]),
        "epochs": 100,
        "batch_size": batch_size,
        "lr": 0.1,
        "weight_decay": 1e-4,
        "lr_milestones": [30, 60, 90],
        "precision": "bf16" if use_bf16 else ("tf32" if allow_tf32 else "fp32_strict"),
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
# Stage 7: Priority-Ordered Full ImageNet-1K Suite Orchestrator
# ============================================================================

def run_priority_suite(
    data_dir: str,
    work_dir: str,
    methods: list[str] | None = None,
    config_override: dict[str, Any] | None = None,
    num_workers: int = 8,
    seed: int = 42,
    max_hours: float | None = None,
    local_ckpt_dir: str | None = None,
    drive_sync_every: int = 5,
    img_size: int = 224,
    num_classes: int = 1000,
    teacher_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Run full 100-epoch ImageNet-1K suite in exact priority order, stopping cleanly on budget."""
    suite_t0 = time.time()  # Clock starts BEFORE extraction so --max-hours protects the full session!

    lock_path = os.path.join(work_dir, "locked_imagenet_config.json")
    cfg: dict[str, Any] = {
        "crop_mode": "multiview_5avg",
        "num_crops": 4,
        "r": 128,
        "tau_rel": 0.15,
        "lam_rel": 5.0,
        "lam_bg": 5.0,
        "kd_alpha": 0.5,
        "kd_temp": 1.0,
        "epochs": 100,
        "batch_size": 256,
        "lr": 0.1,
        "weight_decay": 1e-4,
        "precision": "fp32_strict",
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
            img_size=img_size,
            teacher_model=teacher_model,
        )

    out_path = os.path.join(work_dir, "summary_imagenet_suite.json")
    results: dict[str, Any] = {}
    if os.path.exists(out_path):
        try:
            prev_suite = json.load(open(out_path))
            if isinstance(prev_suite.get("methods"), dict):
                results.update(prev_suite["methods"])
        except Exception as exc:
            print(f"[Suite WARN] Could not merge existing {out_path}: {exc}", flush=True)

    for method in run_order:
        rem_hours = None
        if max_hours is not None:
            elapsed_h = (time.time() - suite_t0) / 3600.0
            rem_hours = max_hours - elapsed_h
            if rem_hours <= 0.0:
                print(f"[Suite Budget Stop] Out of budget ({elapsed_h:.2f}h >= {max_hours:.2f}h) before starting '{method}'.", flush=True)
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
            kd_alpha=float(cfg["kd_alpha"]),
            kd_temp=float(cfg["kd_temp"]),
            use_bf16=(cfg["precision"] == "bf16"),
            allow_tf32=(cfg["precision"] == "tf32"),
            seed=seed,
            max_hours=rem_hours,
            local_ckpt_dir=local_ckpt_dir,
            drive_sync_every=drive_sync_every,
            img_size=img_size,
            num_classes=num_classes,
            teacher_model=teacher_model,
        )
        results[method] = res
        with open(out_path, "w") as f:
            json.dump({"config": cfg, "priority_order": run_order, "methods": results}, f, indent=2)
        if not res["completed"]:
            break

    print("\n" + "=" * 114)
    print(f"IMAGENET-1K SUITE SUMMARY (ResNet-34 -> ResNet-18, {cfg['epochs']} ep, precision={cfg['precision']})")
    print("=" * 114)
    for m, st in results.items():
        print(
            f"  {m:<18s} | Ep {st['epochs_completed']:3d}/{st['epochs_target']} | "
            f"Final Top-1 {st['final_top1']:5.2f}% (Best {st['best_top1']:5.2f}%) | "
            f"Top-5 {st['final_top5']:5.2f}% | {st['storage_str']:>9s} | "
            f"wall {st['sec_per_epoch_wall']:5.1f}s/ep ({st['total_gpu_hours']:.2f}h) | VRAM {st['peak_cuda_alloc_mb']:.0f}MB"
        )
    print("Published FP32 Anchors: CE ~69.75% | KD 70.66-71.03% | CRD 71.17% | DKD 71.70% | DIST 72.07%")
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
        choices=["preflight", "diagnose", "profile_gpu", "profile_loader", "pilot", "extract", "train", "both", "suite"],
    )
    p.add_argument("--data-dir", required=False, default="", help="Path to ImageNet-1K root (contains train/ and val/)")
    p.add_argument("--work-dir", required=True, help="Writable persistent checkpoint & summary directory (e.g., Drive)")
    p.add_argument("--local-ckpt-dir", default=None, help="Optional fast local SSD dir for per-epoch checkpoints (synced to work-dir periodically)")
    p.add_argument("--drive-sync-every", type=int, default=5, help="Copy local checkpoint to work-dir every N epochs")
    p.add_argument("--method", default="simhash_bussgang", choices=ALL_IMAGENET_METHODS)
    p.add_argument("--suite-methods", nargs="+", default=None, choices=ALL_IMAGENET_METHODS)
    p.add_argument("--quant-mode", default="1bit", choices=["1bit", "2bit_lloyd"])
    p.add_argument("--residual-mode", default="none", choices=["none", "class_residual"])
    p.add_argument("--residual-fallback", default="none", choices=["none", "argmax", "norm"])
    p.add_argument("--crop-mode", default="multiview_5avg", choices=["center_1view", "multiview_5avg", "fkd_kcrop"])
    p.add_argument("--train-aug", default="auto", choices=["auto", "standard", "fkd"])
    p.add_argument("--num-crops", type=int, default=4, help="Number of deterministic crops K for fkd_kcrop mode")
    p.add_argument("--max-sketch-mb", type=float, default=80.0, help="Hard storage cap (MB) for pilot candidates (below 83.15 MB ResNet-34 weights)")
    p.add_argument("--r", type=int, default=128)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--tau-rel", type=float, default=0.15)
    p.add_argument("--lam-rel", type=float, default=5.0)
    p.add_argument("--lam-bg", type=float, default=5.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast")
    p.add_argument("--tf32", action="store_true", help="Enable TensorFloat-32 on A100/H100 (default: strict IEEE FP32)")
    p.add_argument("--diag-samples", type=int, default=50000)
    p.add_argument("--pilot-classes", type=int, default=1000)
    p.add_argument("--pilot-max-per-class", type=int, default=100)
    p.add_argument("--pilot-epochs", type=int, default=30)
    p.add_argument("--max-hours", type=float, default=None, help="Soft wall-clock budget in hours (covers extraction + eval + next-epoch safety margin)")
    p.add_argument("--num-workers", type=int, default=min(12, os.cpu_count() or 8))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    eff_bs = args.batch_size if args.batch_size is not None else 256
    eff_epochs = args.epochs if args.epochs is not None else 100
    eff_lr = args.lr if args.lr is not None else 0.1

    if args.stage == "profile_gpu":
        profile_gpu_efficiency(
            work_dir=args.work_dir, r=args.r, batch_size=eff_bs, use_bf16=args.bf16, allow_tf32=args.tf32,
        )
        return

    if not args.data_dir:
        raise ValueError(f"--data-dir is required for --stage {args.stage}")

    _preflight_check(args.data_dir, args.work_dir)
    if args.stage == "preflight":
        return

    if args.stage == "profile_loader":
        profile_real_loader(
            args.data_dir, args.work_dir, batch_size=eff_bs, num_workers=args.num_workers,
            use_bf16=args.bf16, allow_tf32=args.tf32,
        )
        return

    if args.stage == "diagnose":
        run_offline_diagnostics(
            args.data_dir, args.work_dir, n_samples=args.diag_samples,
            batch_size=eff_bs, num_workers=args.num_workers, seed=args.seed,
        )
        return

    if args.stage == "pilot":
        run_heldout_pilot(
            args.data_dir, args.work_dir,
            pilot_classes=args.pilot_classes, pilot_max_per_class=args.pilot_max_per_class,
            pilot_epochs=args.pilot_epochs, batch_size=eff_bs,
            num_workers=args.num_workers, num_crops=args.num_crops,
            max_sketch_mb=args.max_sketch_mb, use_bf16=args.bf16,
            allow_tf32=args.tf32, seed=args.seed,
            max_hours=args.max_hours, local_ckpt_dir=args.local_ckpt_dir,
            drive_sync_every=args.drive_sync_every,
        )
        return

    if args.stage == "suite":
        lock_exists = os.path.exists(os.path.join(args.work_dir, "locked_imagenet_config.json"))
        override: dict[str, Any] = {"kd_alpha": args.kd_alpha, "kd_temp": args.kd_temp}
        if not lock_exists:
            override.update({
                "crop_mode": args.crop_mode,
                "num_crops": args.num_crops,
                "r": args.r,
                "tau_rel": args.tau_rel,
                "lam_rel": args.lam_rel,
                "lam_bg": args.lam_bg,
            })
        # Always honor explicit non-tuned runtime overrides
        if args.epochs is not None:
            override["epochs"] = args.epochs
        if args.batch_size is not None:
            override["batch_size"] = args.batch_size
        if args.lr is not None:
            override["lr"] = args.lr
        if args.bf16:
            override["precision"] = "bf16"
        elif args.tf32:
            override["precision"] = "tf32"
        run_priority_suite(
            args.data_dir, args.work_dir, methods=args.suite_methods,
            config_override=override, num_workers=args.num_workers,
            seed=args.seed, max_hours=args.max_hours,
            local_ckpt_dir=args.local_ckpt_dir, drive_sync_every=args.drive_sync_every,
        )
        return

    sk_path = _sketch_filename(args.work_dir, r=args.r, crop_mode=args.crop_mode, num_crops=args.num_crops)
    if args.stage in ("extract", "both") and args.method in ("simhash", "simhash_bussgang"):
        sk_path = extract_imagenet_sketches(
            args.data_dir, args.work_dir, r=args.r, crop_mode=args.crop_mode,
            num_crops=args.num_crops, batch_size=eff_bs,
            num_workers=args.num_workers, seed=args.seed,
        )
    if args.stage in ("train", "both"):
        train_imagenet_student(
            args.data_dir, args.work_dir, sketch_path=sk_path, method=args.method,
            crop_mode=args.crop_mode, train_aug=args.train_aug, num_crops=args.num_crops,
            epochs=eff_epochs, batch_size=eff_bs,
            lr=eff_lr, weight_decay=args.weight_decay,
            tau_rel=args.tau_rel, lam_rel=args.lam_rel, lam_bg=args.lam_bg,
            kd_alpha=args.kd_alpha, kd_temp=args.kd_temp,
            use_bf16=args.bf16, allow_tf32=args.tf32, num_workers=args.num_workers,
            seed=args.seed, max_hours=args.max_hours,
            local_ckpt_dir=args.local_ckpt_dir, drive_sync_every=args.drive_sync_every,
        )


if __name__ == "__main__":
    main()
