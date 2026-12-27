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
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
import torchvision
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

from ctq_kd.core import (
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
    logit_standardize,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    pack_mixed_bit_residual,
    pack_sparse_topk,
    quantize_fingerprints,
    unpack_sparse_topk,
    zkd_loss_fn,
)
from ctq_kd.utils import format_bytes, set_seed


EQUAL_BUDGET_75MB_ARMS: dict[str, dict[str, Any]] = {
    "1v_r240": {"crop_mode": "multiview_5avg", "num_crops": 1, "r": 240},
    "2c_r120": {"crop_mode": "fkd_kcrop", "num_crops": 2, "r": 120},
    "4c_r60":  {"crop_mode": "fkd_kcrop", "num_crops": 4, "r": 60},
}


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PRIORITY_SUITE_ORDER = [
    "baseline_fkd",
    "residual_readout_zkd",
    "global_readout_zkd",
    "mixed_bit_logits",
    "residual_unified_zkd",
    "sparse_topk_logits",
    "zkd_online",
]
EXTENDED_IMAGENET_METHODS = [
    "baseline",
    "simhash_bussgang",
    "simhash",
    "sp_online",
    "kd_online",
    "dual_2bit_global",
    "residual_readout_dkd",
    "residual_unified_dkd",
    "rvq_logits",
    "rvq_class_logits",
    "class_mean_logits",
    "rvq_wide_logits",
    "alloc_logits",
    "alloc_repaired_logits",
    "sparse_topk_repaired_logits",
    "exact_logits",
    "shared_error_logits",
    "random_sign_logits",
]
# Logit targets that decode as a sum of table rows. All but the class means use r // 4 bytes per row:
#   rvq_logits             residual VQ, 256 words per stage, no label
#   rvq_class_logits       the same on class residuals
#   rvq_wide_logits        residual VQ whose first codebook has at least as many words as there are classes, no label
#   alloc_logits           scalar code with optimized bit allocation, no label (tuned class-blind reference)
#   alloc_repaired_logits  the same plus one INT8 row of mean logit error per class
# A top-k cache as stored, and plus one INT8 row of mean logit error per stored top class (no label used)
SPARSE_LOGIT_METHODS = ("sparse_topk_logits", "sparse_topk_repaired_logits")
# References and the added-error test. All three decode exact teacher logits from FP16 features:
#   exact_logits           the upper reference
#   shared_error_logits    plus the class-mean error of alloc_logits, the same for every image of a class
#   random_sign_logits     plus the same vectors with a random sign per image, scaled to equal Z-KL
EXACT_LOGIT_METHODS = ("exact_logits", "shared_error_logits", "random_sign_logits")
VQ_LOGIT_METHODS = ("rvq_logits", "rvq_class_logits", "class_mean_logits", "rvq_wide_logits", "alloc_logits", "alloc_repaired_logits")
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

def _deterministic_fkd_crop_k(local_idx: int, epoch: int, crop_seed: int, num_crops: int) -> int:
    mix = (
        (int(crop_seed) * 0x9E3779B1)
        ^ (int(epoch) * 0x85EBCA77)
        ^ (int(local_idx) * 0xC2B2AE3D)
    ) & 0xFFFFFFFFFFFFFFFF
    return int(mix % max(1, int(num_crops)))


class _EpochFKDSampler(Sampler[tuple[int, int]]):
    """Main-process epoch-indexed sampler yielding (local_idx, crop_k) so persistent_workers NEVER freeze crops!"""

    def __init__(
        self,
        n_samples: int,
        num_crops: int,
        crop_seed: int,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        self.n_samples = int(n_samples)
        self.num_crops = int(num_crops)
        self.crop_seed = int(crop_seed)
        self.shuffle = bool(shuffle)
        self.generator = generator
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_samples

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.n_samples, generator=self.generator).tolist()
        else:
            perm = list(range(self.n_samples))
        ep = self.epoch
        cs = self.crop_seed
        nc = self.num_crops
        for i in perm:
            yield (i, _deterministic_fkd_crop_k(i, ep, cs, nc))


class FKDCropTrainImageFolder(Dataset):
    """Student training loader that applies the exact deterministic FKD crop k and returns (img, y, idx, k).

    Accepts either ``local_idx: int`` (for direct indexing) or ``(local_idx, crop_k)`` tuples from
    ``_EpochFKDSampler`` so multi-worker persistent DataLoaders rotate crops identically across epochs & resume.
    """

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

    def __getitem__(self, item: int | tuple[int, int]) -> tuple[torch.Tensor, int, int, int]:
        if isinstance(item, tuple):
            local_idx, k = int(item[0]), int(item[1])
        else:
            local_idx = int(item)
            k = _deterministic_fkd_crop_k(local_idx, self.epoch, self.crop_seed, self.num_crops)
        raw_idx = self.subset_indices[local_idx] if self.subset_indices is not None else local_idx
        img, label = self.ds[raw_idx]
        if self.label_remap is not None:
            label = self.label_remap[label]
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


def _nearest_centroid_states(
    rows: Callable[[int, int], torch.Tensor],
    labels: torch.Tensor,
    num_classes: int,
    dim: int,
    chunk_n: int = 16384,
) -> torch.Tensor:
    """One nearest-centroid reassignment from the given labels, then one refit (no other supervision).

    ``rows(s0, s1)`` returns normalized features for stored rows ``s0:s1``; ``labels`` has one entry
    per stored row. Classes with no rows are never assigned.
    """
    n = int(labels.numel())
    state = labels.long().clone()
    for _ in range(2):
        c_sum = torch.zeros(num_classes, dim, dtype=torch.float64)
        c_cnt = torch.zeros(num_classes, dtype=torch.long)
        for s0 in range(0, n, chunk_n):
            st = state[s0 : s0 + chunk_n]
            c_sum.index_add_(0, st, rows(s0, min(n, s0 + chunk_n)).double())
            c_cnt.index_add_(0, st, torch.ones_like(st))
        cent = (c_sum / c_cnt.clamp(min=1).unsqueeze(1).double()).float()
        new_state = torch.empty_like(state)
        for s0 in range(0, n, chunk_n):
            d2 = torch.cdist(rows(s0, min(n, s0 + chunk_n)).float(), cent)
            d2[:, c_cnt == 0] = float("inf")
            new_state[s0 : s0 + chunk_n] = d2.argmin(dim=1)
        state = new_state
    return state


def _pack_exception_index(state: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, torch.Tensor]:
    """One flag per row plus ceil(log2 K) bits of state on rows where the state differs from the label."""
    flag = (state != labels).numpy()
    bits = max(1, math.ceil(math.log2(num_classes)))
    vals = state.numpy()[flag].astype(np.int64)
    code = ((vals[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    return {
        "exception_flags": torch.from_numpy(np.packbits(flag.astype(np.uint8))),
        "exception_states": torch.from_numpy(np.packbits(code.reshape(-1))),
    }


def _unpack_exception_index(pack: dict[str, Any], n_rows: int, num_classes: int) -> torch.Tensor:
    """Dense int16 lookup: stored state on flagged rows, -1 where the label is the state."""
    bits = max(1, math.ceil(math.log2(num_classes)))
    flag = np.unpackbits(pack["exception_flags"].numpy())[:n_rows].astype(bool)
    n_exc = int(flag.sum())
    code = np.unpackbits(pack["exception_states"].numpy())[: n_exc * bits].reshape(n_exc, bits).astype(np.int64)
    out = np.full(n_rows, -1, dtype=np.int16)
    out[flag] = (code << np.arange(bits - 1, -1, -1)).sum(axis=1).astype(np.int16)
    return torch.from_numpy(out)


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
    is_pre_pca = sk_runtime.get("pre_pca_basis") is not None
    y_dev = labels.to(device=device, dtype=torch.long)
    if sk_runtime.get("state_override") is not None:
        ov = sk_runtime["state_override"]
        ov_b = ov[flat_idx.to(ov.device)].to(device, non_blocking=True).long()
        y_dev = torch.where(ov_b >= 0, ov_b, y_dev)

    fb_flag: torch.Tensor | None = None
    raw_g: torch.Tensor | None = None
    if sk_runtime.get("fallback_bits") is not None:
        fb_bytes = sk_runtime["fallback_bits"]
        f_cpu = flat_idx.to(fb_bytes.device)
        fb_flag = ((fb_bytes[f_cpu >> 3] >> (7 - (f_cpu & 7))) & 1).bool().to(device, non_blocking=True)
        raw_g = q_vals * float(sk_runtime["fallback_sigma_g"])

    if is_pre_pca:
        R_u = sk_runtime["pre_pca_basis"]  # (d, r)
        R_g = sk_runtime.get("pre_pca_global_basis")
        if R_g is None:
            R_g = R_u
        m_hat = sk_runtime["centroids"]    # (K, d)
        h = m_hat[y_dev] + raw @ R_u.T
        if fb_flag is not None and raw_g is not None:
            h = torch.where(fb_flag.unsqueeze(1), raw_g @ R_g.T, h)
        readout_logits: torch.Tensor | None = None
        if sk_runtime.get("W_proj") is not None:
            c_lg = sk_runtime["class_logits_res"]
            readout_logits = sk_runtime["mean_logits"] + c_lg[y_dev] + raw @ sk_runtime["W_proj"].T
            if fb_flag is not None and raw_g is not None:
                W_g = sk_runtime.get("W_proj_global")
                if W_g is None:
                    W_g = sk_runtime["W_proj"]
                g_lg = sk_runtime["mean_logits"] + raw_g @ W_g.T
                readout_logits = torch.where(fb_flag.unsqueeze(1), g_lg, readout_logits)
        return h, readout_logits

    if sk_runtime.get("centroids") is not None:
        m_hat = sk_runtime["centroids"]
        h = m_hat[y_dev] + raw
        if fb_flag is not None and raw_g is not None:
            h = torch.where(fb_flag.unsqueeze(1), raw_g, h)
    else:
        h = raw

    readout_logits = None
    if sk_runtime.get("W_proj") is not None:
        readout_logits = h @ sk_runtime["W_proj"].T + sk_runtime["mean_logits"]
    return h, readout_logits


def _pack_mixed_bit_residual_streaming(
    logits_fp16: torch.Tensor,
    labels: torch.Tensor,
    target_total_bytes: int,
    num_classes: int = 1000,
    max_bits: int = 5,
    chunk_n: int = 16384,
) -> dict[str, Any]:
    """Memory-safe multipass streaming mixed-bit class-residual logit PCA encoder.

    Never materializes full (N*M, K) FP32 matrices or full unpacked bit arrays in host RAM,
    keeping peak extra working memory under ~128 MiB even at 4-crop ImageNet-1K scale (5.12M rows).
    """
    N_tot, D = logits_fp16.shape
    y = labels.detach().cpu().long()
    assert len(y) == N_tot

    # Pass 1: exact FP64 per-class means -> INT8 centroids
    c_sum = torch.zeros(num_classes, D, dtype=torch.float64)
    c_cnt = torch.zeros(num_classes, dtype=torch.long)
    for s0 in range(0, N_tot, chunk_n):
        s1 = min(N_tot, s0 + chunk_n)
        xc = logits_fp16[s0:s1].float()
        xc = xc - xc.mean(dim=1, keepdim=True)
        yc = y[s0:s1]
        c_sum.index_add_(0, yc, xc.double())
        c_cnt.index_add_(0, yc, torch.ones_like(yc))
    centroids_f = (c_sum / c_cnt.clamp(min=1).unsqueeze(1).double()).float()
    centroids_pack = quantize_fingerprints(centroids_f, mode="int8")
    centroids_hat = dequantize_fingerprints(centroids_pack)

    # Pass 2: exact FP64 residual covariance (K x K = 8 MiB for K=1000)
    cov = torch.zeros(D, D, dtype=torch.float64)
    for s0 in range(0, N_tot, chunk_n):
        s1 = min(N_tot, s0 + chunk_n)
        xc = logits_fp16[s0:s1].float()
        xc = xc - xc.mean(dim=1, keepdim=True)
        ec = (xc - centroids_hat[y[s0:s1]]).double()
        cov += ec.T @ ec
    cov /= float(max(1, N_tot))
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=0.0).numpy()
    V = evecs[:, order].float()  # (D, D)

    d_curve = {0: 1.0}
    codebooks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for b in range(1, max_bits + 1):
        lv, th, dist_b = _gaussian_lloyd_max_codebook(b)
        d_curve[b] = float(dist_b)
        codebooks[b] = (lv, th)

    centroid_bytes = compute_pack_bytes(centroids_pack)

    def _cost_bytes(tot_bits: int, active_cols: int) -> int:
        v_bytes = active_cols * (D + 2)
        meta_bytes = active_cols * 3
        stream_bytes = (N_tot * tot_bits + 7) // 8
        return centroid_bytes + v_bytes + meta_bytes + stream_bytes

    bits = np.zeros(D, dtype=np.int32)
    tot_bits = 0
    active_cols = 0
    while True:
        best_j = -1
        best_gain_per_byte = 0.0
        cur_bytes = _cost_bytes(tot_bits, active_cols)
        for j in range(D):
            bj = int(bits[j])
            if bj >= max_bits or evals[j] <= 1e-12:
                continue
            new_tot = tot_bits + 1
            new_act = active_cols + (1 if bj == 0 else 0)
            new_bytes = _cost_bytes(new_tot, new_act)
            if new_bytes > target_total_bytes:
                continue
            delta_b = max(new_bytes - cur_bytes, 1)
            gain = float(evals[j]) * (d_curve[bj] - d_curve[bj + 1])
            score = gain / float(delta_b)
            if score > best_gain_per_byte:
                best_gain_per_byte = score
                best_j = j
        if best_j < 0:
            break
        if bits[best_j] == 0:
            active_cols += 1
        bits[best_j] += 1
        tot_bits += 1

    active_idx = np.where(bits > 0)[0]
    active_bits = bits[active_idx]
    V_act = V[:, active_idx]  # (D, d_act)
    V_pack = quantize_fingerprints(V_act.T, mode="int8")
    V_hat = dequantize_fingerprints(V_pack).T  # (D, d_act)
    d_act = len(active_idx)
    total_bits_per_sample = int(active_bits.sum())

    # Pass 3: exact FP64 per-component RMS sigmas
    sq_c = torch.zeros(d_act, dtype=torch.float64)
    if d_act > 0:
        for s0 in range(0, N_tot, chunk_n):
            s1 = min(N_tot, s0 + chunk_n)
            xc = logits_fp16[s0:s1].float()
            xc = xc - xc.mean(dim=1, keepdim=True)
            ec = xc - centroids_hat[y[s0:s1]]
            cc = (ec @ V_hat).double()
            sq_c += cc.pow(2).sum(dim=0)
    sigmas = (sq_c / float(max(1, N_tot))).sqrt().clamp(min=1e-8).float()

    # Pass 4: streaming chunked bit-packing directly into final packed uint8 stream!
    n_stream_bytes = (N_tot * total_bits_per_sample + 7) // 8 if total_bits_per_sample > 0 else 0
    stream_np = np.zeros(n_stream_bytes, dtype=np.uint8)
    if total_bits_per_sample > 0:
        sig_np = sigmas.numpy()
        # Use chunk size divisible by 8 so every chunk aligns on exact byte boundaries!
        pack_chunk = max(8, (chunk_n // 8) * 8)
        for s0 in range(0, N_tot, pack_chunk):
            s1 = min(N_tot, s0 + pack_chunk)
            bs = s1 - s0
            xc = logits_fp16[s0:s1].float()
            xc = xc - xc.mean(dim=1, keepdim=True)
            ec = xc - centroids_hat[y[s0:s1]]
            c_np = (ec @ V_hat).numpy()  # (bs, d_act)
            row_bits = np.empty((bs, total_bits_per_sample), dtype=np.uint8)
            pos = 0
            for j in range(d_act):
                bj = int(active_bits[j])
                _, th = codebooks[bj]
                z = c_np[:, j] / sig_np[j]
                q = np.searchsorted(th, z, side="right").astype(np.int32)
                for shift in range(bj - 1, -1, -1):
                    row_bits[:, pos] = (q >> shift) & 1
                    pos += 1
            packed_c = np.packbits(row_bits.reshape(-1))
            b_start = (s0 * total_bits_per_sample) >> 3
            stream_np[b_start : b_start + len(packed_c)] = packed_c

    return {
        "mode": "mixed_bit_residual",
        "use_class_residual": True,
        "center_rows": True,
        "centroids": centroids_pack,
        "V_T": V_pack,
        "bits": torch.from_numpy(active_bits.astype(np.uint8)),
        "sigmas": sigmas.half(),
        "stream": torch.from_numpy(stream_np),
        "total_bits_per_sample": total_bits_per_sample,
        "shape": (N_tot, D),
    }


def _prepare_mixed_bit_runtime(pack: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Precompute small shared tables & bit-group index tensors ONCE for O(B*K) packed decoding."""
    active_bits = pack["bits"].cpu().numpy().astype(np.int32)
    luts = [torch.from_numpy(_gaussian_lloyd_max_codebook(int(b))[0]).to(device) for b in active_bits]
    offsets = np.cumsum([0] + [int(b) for b in active_bits[:-1]]).tolist() if len(active_bits) > 0 else []
    centroids = dequantize_fingerprints(pack["centroids"], device=device)
    v_hat = dequantize_fingerprints(pack["V_T"], device=device).T if len(active_bits) > 0 else None
    sigmas = pack["sigmas"].to(device=device, dtype=torch.float32)
    b_arr = [int(b) for b in active_bits]
    grp_specs = []
    for b_int in sorted(set(b_arr)):
        cols = [j for j, bj in enumerate(b_arr) if bj == b_int]
        pos_list = [offsets[j] for j in cols]
        bit_pos = torch.tensor([[p + s for s in range(b_int)] for p in pos_list], device=device, dtype=torch.long)
        weights = (1 << torch.arange(b_int - 1, -1, -1, device=device, dtype=torch.long)).view(1, 1, b_int)
        col_t = torch.tensor(cols, device=device, dtype=torch.long)
        grp_specs.append((bit_pos, weights, luts[cols[0]], col_t, sigmas[col_t].unsqueeze(0)))
    return {
        "stream": pack["stream"].contiguous(),
        "total_bits": int(pack["total_bits_per_sample"]),
        "active_bits": b_arr,
        "bit_offsets": offsets,
        "luts": luts,
        "sigmas": sigmas,
        "grp_specs": grp_specs,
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
    """Vectorized per-minibatch O(B*(K + sum_j b_j)) packed bitstream decoder for mixed-bit residual logits.

    Handles arbitrary bit-widths crossing byte boundaries without Python per-sample/per-bit loops
    and without ever unpacking the full dataset!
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
    # Vectorized byte-window gather across all B rows (zero per-sample Python loops)
    max_span_bytes = (total_b + 7) // 8 + 1
    bit_starts = flat_np * total_b
    byte_starts = bit_starts >> 3
    bit_shifts = bit_starts & 7
    byte_grid = np.minimum(byte_starts[:, None] + np.arange(max_span_bytes, dtype=np.int64)[None, :], n_bytes_stream - 1)
    gathered_bytes = stream_np[byte_grid]  # (B, max_span_bytes) uint8
    unpacked_grid = np.unpackbits(gathered_bytes, axis=1)  # (B, max_span_bytes * 8)
    bit_col_idx = bit_shifts[:, None] + np.arange(total_b, dtype=np.int64)[None, :]
    row_bits_np = np.take_along_axis(unpacked_grid, bit_col_idx, axis=1)  # (B, total_b) uint8

    row_bits_t = torch.from_numpy(row_bits_np).to(device=device, dtype=torch.long)
    d_act = len(rt["active_bits"])
    coeffs = torch.empty((B, d_act), device=device, dtype=torch.float32)
    for bit_pos, weights, lut, col_t, sig_c in rt["grp_specs"]:
        codes_grp = (row_bits_t[:, bit_pos] * weights).sum(dim=-1)
        coeffs[:, col_t] = lut[codes_grp] * sig_c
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
    if "class_logits" in pack:
        rows = pack["class_rows"] if "class_rows" in pack else dequantize_fingerprints(pack["class_logits"], device=device)
        out = out + rows[b_idx[:, 0]]
    return out


def _prepare_vq_logit_runtime(pack: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "codes": pack["codes"].to(device) if "codes" in pack else None,
        "words": dequantize_fingerprints(pack["word_logits"], device=device) if "word_logits" in pack else None,
        "class_logits": dequantize_fingerprints(pack["class_logits"], device=device) if "class_logits" in pack else None,
        "mean_logits": pack["mean_logits"].to(device=device, dtype=torch.float32).unsqueeze(0),
        "num_crops": int(pack["num_crops"]),
        "stage_bits": [int(b) for b in pack["stage_bits"]] if "stage_bits" in pack else None,
    }


def _wide_stage_bits(n_bytes: int, num_classes: int) -> list[int]:
    """Bits per stage for ``n_bytes`` per row when the first codebook has at least ``num_classes`` words."""
    first = min(16, max(8, math.ceil(math.log2(max(2, num_classes)))))
    left = 8 * n_bytes - first
    if left < 0:
        raise ValueError(f"{n_bytes} bytes cannot hold an index over {num_classes} classes")
    return [first] + [8] * (left // 8) + ([left % 8] if left % 8 else [])


def _pack_stage_indices(index: torch.Tensor, bits: list[int]) -> torch.Tensor:
    """(N, stages) indices to (N, sum(bits) / 8) bytes, first stage in the lowest bits."""
    if all(b == 8 for b in bits):
        return index.to(torch.uint8)
    assert sum(bits) % 8 == 0 and sum(bits) <= 56
    word = torch.zeros(len(index), dtype=torch.int64, device=index.device)
    shift = 0
    for st, b in enumerate(bits):
        word |= index[:, st].long() << shift
        shift += b
    return torch.stack([(word >> (8 * j)) & 255 for j in range(sum(bits) // 8)], 1).to(torch.uint8)


def _unpack_stage_indices(codes: torch.Tensor, bits: list[int]) -> torch.Tensor:
    if all(b == 8 for b in bits):
        return codes.long()
    word = torch.zeros(len(codes), dtype=torch.int64, device=codes.device)
    for j in range(codes.shape[1]):
        word |= codes[:, j].long() << (8 * j)
    out, shift = [], 0
    for b in bits:
        out.append((word >> shift) & ((1 << b) - 1))
        shift += b
    return torch.stack(out, 1)


def _allocated_byte_code(lam: torch.Tensor, n_bytes: int) -> list[list[tuple[int, int, torch.Tensor, torch.Tensor]]]:
    """Greedy bit allocation for a Gaussian with variances ``lam``, packed so that every byte holds whole coordinates.

    Returns, per byte, tuples (coordinate, bits, levels, thresholds). Coordinates get at most 6 bits. If the
    coordinates do not fit into the bytes exactly, the last bits are given to the best coordinates that do fit.
    """
    from ctq_kd.core import _gaussian_lloyd_max_codebook

    books = {b: _gaussian_lloyd_max_codebook(b) for b in range(1, 7)}
    dist = [1.0] + [float(books[b][2]) for b in range(1, 7)]
    v = lam.clamp_min(1e-15).double().cpu().numpy()
    bits = np.zeros(len(v), dtype=int)

    def fits(b: np.ndarray) -> list[list[int]] | None:
        room, groups = [8] * n_bytes, [[] for _ in range(n_bytes)]
        for i in sorted(np.flatnonzero(b), key=lambda j: -b[j]):  # best fit, largest first
            ok = [g for g in range(n_bytes) if room[g] >= b[i]]
            if not ok:
                return None
            g = min(ok, key=lambda h: room[h])
            room[g] -= int(b[i])
            groups[g].append(int(i))
        return groups

    while bits.sum() < 8 * n_bytes:
        gain = [x * (dist[b] - dist[b + 1]) if b < 6 else -1.0 for x, b in zip(v, bits)]
        for i in np.argsort(gain)[::-1]:
            trial = bits.copy()
            trial[i] += 1
            if gain[i] > 0 and fits(trial) is not None:
                bits = trial
                break
        else:
            break
    out = []
    for group in fits(bits) or []:
        rows = []
        for i in group:
            lv, th, _ = books[int(bits[i])]
            sd = math.sqrt(v[i])
            rows.append((i, int(bits[i]), sd * torch.tensor(lv, dtype=torch.float32), sd * torch.tensor(th, dtype=torch.float32)))
        out.append(rows)
    return out


def _unpack_batch_vq_logits(
    rt: dict[str, Any], idx: torch.Tensor, labels: torch.Tensor, device: torch.device, crop_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """mean + class logits (if stored) + one codeword's logit contribution per stage."""
    out = rt["mean_logits"].expand(len(idx), -1)
    if rt["class_logits"] is not None:
        out = out + rt["class_logits"][labels.to(device).long()]
    if rt["codes"] is not None:
        row = idx.to(device).long()
        if rt["num_crops"] > 1:
            assert crop_k is not None, "crop_k required for multi-crop tables"
            row = row * rt["num_crops"] + crop_k.to(device).long()
        codes = rt["codes"][row].long()  # (B, bytes per row)
        bits = rt.get("stage_bits") or [8] * codes.shape[1]
        if any(b != 8 for b in bits):
            codes = _unpack_stage_indices(codes, bits)
        first = 0
        for st, b in enumerate(bits):
            out = out + rt["words"][first + codes[:, st]]
            first += 1 << b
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
    residual_pca_mode: str = "post_pca",
    residual_fallback: str = "none",
    save_classifier_readout: bool = False,
    crop_seed: int = 2026,
) -> str:
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    cs_s = f"_cs{crop_seed}" if crop_seed != 2026 else ""
    if quant_mode == "1bit" and residual_mode == "none" and not save_classifier_readout:
        return os.path.join(work_dir, f"{tag}_resnet34_simhash_r{r}_{suffix}{cs_s}_1bit.pt")
    fb_s = f"_fb{residual_fallback}" if residual_fallback != "none" else ""
    res_s = (f"_res_{residual_pca_mode}" if residual_pca_mode == "pre_pca" else "_res") if residual_mode == "class_residual" else "_glob"
    ro_s = "_ro" if save_classifier_readout else ""
    return os.path.join(work_dir, f"{tag}_resnet34_{quant_mode}{res_s}{ro_s}{fb_s}_r{r}_{suffix}{cs_s}.pt")


def _make_loader(
    ds: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool = False,
    generator: torch.Generator | None = None,
    sampler: Sampler | None = None,
) -> DataLoader:
    kw: dict[str, Any] = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    if sampler is not None:
        kw["sampler"] = sampler
        kw["shuffle"] = False
    else:
        kw["shuffle"] = shuffle
        if generator is not None:
            kw["generator"] = generator
    if num_workers > 0:
        kw["prefetch_factor"] = 2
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
        s8_rand = F.normalize(dequantize_fingerprints(quantize_fingerprints(u_sub @ R_int8_rand, mode="int8_angular")), p=2, dim=1)
        s8_pca = F.normalize(dequantize_fingerprints(quantize_fingerprints(u_sub @ R_int8_pca, mode="int8_angular")), p=2, dim=1)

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


def _spherical_2bit_mse_pred(norms: np.ndarray, r: int) -> float:
    """Zero-parameter finite-rank Beta spherical 2-bit expected MSE (Proposition 2)."""
    from scipy.special import betainc, gammaln

    n = np.asarray(norms, dtype=np.float64)
    s = max(math.sqrt(float(np.mean(n * n)) / float(r)), 1e-8)
    t = float(LLOYD_2BIT_THRESH)
    l1, l2 = float(LLOYD_2BIT_LEVELS[2]), float(LLOYD_2BIT_LEVELS[3])
    nu = 0.5 * (r - 1.0)
    m_r = math.exp(gammaln(0.5 * r) - 0.5 * math.log(math.pi) - gammaln(0.5 * (r + 1.0)))
    out = np.empty_like(n)
    zero = n <= 0.0
    out[zero] = r * s * s * l1 * l1
    nz = n[~zero]
    z = np.minimum(1.0, (t * s) / nz)
    z2 = z * z
    m0 = betainc(0.5, nu, z2)
    m1 = m_r * betainc(1.0, nu, z2)
    out[~zero] = (
        nz * nz
        + r * s * s * (l1 * l1 * m0 + l2 * l2 * (1.0 - m0))
        - 2.0 * r * nz * s * (l1 * m1 + l2 * (m_r - m1))
    )
    return float(np.mean(out))


def _exact_sparse_flat_tail_kl_batch(probs: np.ndarray, k: int) -> float:
    """Exact contiguous-window k-sparse flat-tail lower bound (Theorem 1), mean T^2*KL (T=2)."""
    N, K = probs.shape
    m = K - k
    if m <= 1:
        return 0.0
    ps = np.sort(probs, axis=1)[:, ::-1]  # descending
    c_p = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(ps, axis=1)], axis=1)
    plogp = np.where(ps > 1e-15, ps * np.log(np.maximum(ps, 1e-15)), 0.0)
    c_h = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(plogp, axis=1)], axis=1)
    log_m = math.log(float(m))
    best = np.full(N, np.inf, dtype=np.float64)
    for s in range(k + 1):
        tau = np.maximum(c_p[:, s + m] - c_p[:, s], 1e-15)
        sum_plogp = c_h[:, s + m] - c_h[:, s]
        # tau * (log(m) - H(p_T / tau)) = tau * log(m) + sum_{j in T} p_j log(p_j) - tau * log(tau)
        val = np.maximum(0.0, tau * (log_m - np.log(tau)) + sum_plogp)
        best = np.minimum(best, val)
    return float(4.0 * np.mean(best))  # T^2 = 4 for T=2


def _wc_cos_standardized(z_true: torch.Tensor, z_hat: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Within-class standardized logit cosine (WC-Cos)."""
    zt = z_true.float()
    zh = z_hat.float()
    y = labels.long()
    cnt = torch.bincount(y, minlength=num_classes).clamp(min=1).float().unsqueeze(1)
    mt = torch.zeros(num_classes, zt.shape[1], dtype=torch.float32)
    mh = torch.zeros(num_classes, zh.shape[1], dtype=torch.float32)
    mt.index_add_(0, y, zt)
    mh.index_add_(0, y, zh)
    ut = zt - (mt / cnt)[y]
    uh = zh - (mh / cnt)[y]
    return float(F.cosine_similarity(ut, uh, dim=1).mean().item())


@torch.no_grad()
def compute_ctq_imagenet_diagnostics(
    feats_tr: torch.Tensor,
    labels_tr: torch.Tensor,
    W_T: torch.Tensor,
    b_T: torch.Tensor,
    feats_va: torch.Tensor | None = None,
    labels_va: torch.Tensor | None = None,
    r_values: tuple[int, ...] = (32, 60, 120, 124, 240),
    seed: int = 42,
    n_rotations: int = 3,
) -> dict[str, Any]:
    """Zero-student-training prospective evaluation of ImageNet hypotheses IN1-IN6."""
    f_tr = feats_tr.float()
    y_tr = labels_tr.long()
    W = W_T.float()
    b = b_T.float()
    N, d = f_tr.shape
    K = int(W.shape[0])
    mean = f_tr.mean(dim=0, keepdim=True)
    dc = f_tr - mean
    rms = max(math.sqrt(float(dc.pow(2).sum().item()) / float(max(1, N))), 1e-8)
    x_tr = dc / rms
    lg_tr = f_tr @ W.T + b.unsqueeze(0)
    z_tr = logit_standardize(lg_tr)
    p_tr = F.softmax(z_tr / 2.0, dim=1)
    ml = lg_tr.mean(dim=0, keepdim=True)

    # Full-space centroids & exact covariances Sigma_T, Sigma_W, Sigma_B
    c_sum = torch.zeros(K, d, dtype=torch.float64)
    c_cnt = torch.zeros(K, dtype=torch.long)
    c_sum.index_add_(0, y_tr, x_tr.double())
    c_cnt.index_add_(0, y_tr, torch.ones_like(y_tr))
    m_full = (c_sum / c_cnt.clamp(min=1).unsqueeze(1).double()).float()
    m_hat_full = dequantize_fingerprints(quantize_fingerprints(m_full, mode="int8"))
    u_full = x_tr - m_full[y_tr]
    rho_full = float(u_full.pow(2).sum().item() / max(float(x_tr.pow(2).sum().item()), 1e-12))

    cov_t = (x_tr.double().T @ x_tr.double()) / float(max(1, N))
    cov_w = (u_full.double().T @ u_full.double()) / float(max(1, N))
    cov_b = cov_t - cov_w
    evals_t, evecs_t = torch.linalg.eigh(cov_t)
    evals_w, evecs_w = torch.linalg.eigh(cov_w)
    evals_t_pos = evals_t.clamp(min=0.0)
    tr_t = float(evals_t_pos.sum().clamp(min=1e-12).item())

    lut = torch.tensor(LLOYD_2BIT_LEVELS, dtype=torch.float32)

    def _q2_deq(mat: torch.Tensor, sig: float) -> torch.Tensor:
        z = mat / max(sig, 1e-8)
        codes = torch.zeros_like(z, dtype=torch.long)
        codes = torch.where(z >= -LLOYD_2BIT_THRESH, torch.ones_like(codes), codes)
        codes = torch.where(z >= 0.0, torch.full_like(codes, 2), codes)
        codes = torch.where(z >= LLOYD_2BIT_THRESH, torch.full_like(codes, 3), codes)
        return lut[codes] * sig

    def _zkl_vec(p_ref: torch.Tensor, lg_hat: torch.Tensor) -> torch.Tensor:
        zh = logit_standardize(lg_hat)
        return 4.0 * (p_ref * (p_ref.clamp(min=1e-12).log() - F.log_softmax(zh / 2.0, dim=1))).sum(dim=1)

    valid_rs = [r for r in r_values if 2 <= r <= d]
    in1_in2_in6: dict[str, Any] = {}
    for r in valid_rs:
        P_t = evecs_t[:, -r:].float()
        P_w = evecs_w[:, -r:].float()
        eta_r = float((evals_t_pos[-r:].sum() / tr_t).item())

        # IN2: Exact Pre-PCA Advantage Theorem Decomposition
        Pt_proj = P_t.double() @ P_t.double().T
        Pw_proj = P_w.double() @ P_w.double().T
        omit_cent = float(torch.trace((torch.eye(d, dtype=torch.float64) - Pt_proj) @ cov_b).item())
        subsp_re = float(torch.trace((Pw_proj - Pt_proj) @ cov_w).item())
        e_post_unq = float(((x_tr - (x_tr @ P_t) @ P_t.T) ** 2).sum(dim=1).mean().item())
        e_pre_unq = float(((u_full - (u_full @ P_w) @ P_w.T) ** 2).sum(dim=1).mean().item())
        thm_err = abs((e_post_unq - e_pre_unq) - (omit_cent + subsp_re))

        # IN1: Rotation-averaged Beta predictor vs 1/rho_r
        h_pca = x_tr @ P_t
        m_p_sum = torch.zeros(K, r, dtype=torch.float64)
        m_p_sum.index_add_(0, y_tr, h_pca.double())
        m_p = (m_p_sum / c_cnt.clamp(min=1).unsqueeze(1).double()).float()
        u_p = h_pca - m_p[y_tr]
        rho_r = float(u_p.pow(2).sum().item() / max(float(h_pca.pow(2).sum().item()), 1e-12))
        pred_g_mse = _spherical_2bit_mse_pred(h_pca.norm(dim=1).numpy(), r)
        pred_r_mse = _spherical_2bit_mse_pred(u_p.norm(dim=1).numpy(), r)
        pred_beta_gain = pred_g_mse / max(pred_r_mse, 1e-12)
        naive_gain = 1.0 / max(rho_r, 1e-12)

        obs_gains = []
        last_metrics: dict[str, float] = {}
        for rot_i in range(n_rotations):
            Q_t = make_random_matrix(r, r, seed=seed + 100 * rot_i, orthogonal=True)
            Q_w = make_random_matrix(r, r, seed=seed + 100 * rot_i + 17, orthogonal=True)
            R_t = P_t @ Q_t
            R_w = P_w @ Q_w
            h_g = x_tr @ R_t
            m_rt = dequantize_fingerprints(quantize_fingerprints(m_p @ Q_t, mode="int8"))
            v_post = h_g - m_rt[y_tr]
            sg = max(math.sqrt(float(h_g.pow(2).mean().item())), 1e-8)
            sr = max(math.sqrt(float(v_post.pow(2).mean().item())), 1e-8)
            hq_g = _q2_deq(h_g, sg)
            hq_post = m_rt[y_tr] + _q2_deq(v_post, sr)
            mse_g = float((hq_g - h_g).pow(2).sum(dim=1).mean().item())
            mse_r = float((hq_post - h_g).pow(2).sum(dim=1).mean().item())
            obs_gains.append(mse_g / max(mse_r, 1e-12))
            if rot_i == 0:
                W_t_hat = dequantize_fingerprints(quantize_fingerprints((rms * (W @ R_t)).float(), mode="int8"))
                W_w_hat = dequantize_fingerprints(quantize_fingerprints((rms * (W @ R_w)).float(), mode="int8"))
                cl_hat = dequantize_fingerprints(quantize_fingerprints((rms * (m_hat_full @ W.T)).float(), mode="int8"))
                u_pre_in = x_tr - m_hat_full[y_tr]
                v_mid = u_pre_in @ R_t
                v_pre = u_pre_in @ R_w
                s_mid = max(math.sqrt(float(v_mid.pow(2).mean().item())), 1e-8)
                s_pre = max(math.sqrt(float(v_pre.pow(2).mean().item())), 1e-8)
                lg_g = ml + hq_g @ W_t_hat.T
                lg_post = ml + hq_post @ W_t_hat.T
                lg_mid = ml + cl_hat[y_tr] + _q2_deq(v_mid, s_mid) @ W_t_hat.T
                lg_pre = ml + cl_hat[y_tr] + _q2_deq(v_pre, s_pre) @ W_w_hat.T
                last_metrics = {
                    "zkl_global": round(float(_zkl_vec(p_tr, lg_g).mean().item()), 5),
                    "zkl_post_pca": round(float(_zkl_vec(p_tr, lg_post).mean().item()), 5),
                    "zkl_mid_pca": round(float(_zkl_vec(p_tr, lg_mid).mean().item()), 5),
                    "zkl_pre_pca": round(float(_zkl_vec(p_tr, lg_pre).mean().item()), 5),
                    "wc_cos_global": round(_wc_cos_standardized(z_tr, logit_standardize(lg_g), y_tr, K), 4),
                    "wc_cos_post_pca": round(_wc_cos_standardized(z_tr, logit_standardize(lg_post), y_tr, K), 4),
                    "wc_cos_mid_pca": round(_wc_cos_standardized(z_tr, logit_standardize(lg_mid), y_tr, K), 4),
                    "wc_cos_pre_pca": round(_wc_cos_standardized(z_tr, logit_standardize(lg_pre), y_tr, K), 4),
                }

        obs_gain_mean = float(np.mean(obs_gains))
        beta_rel_err = abs(pred_beta_gain - obs_gain_mean) / max(obs_gain_mean, 1e-12)
        naive_rel_err = abs(naive_gain - obs_gain_mean) / max(obs_gain_mean, 1e-12)
        # IN6: Label-Worth-in-Bits Amplification
        scalar_bits = 0.5 * float(r) * math.log2(max(obs_gain_mean, 1e-12))
        label_bits = math.log2(float(max(2, K)))
        in1_in2_in6[f"r{r}"] = {
            "r": r,
            "eta_r": round(eta_r, 4),
            "rho_r": round(rho_r, 4),
            "obs_gain_mean": round(obs_gain_mean, 4),
            "pred_beta_gain": round(pred_beta_gain, 4),
            "naive_1_over_rho": round(naive_gain, 4),
            "beta_rel_err_pct": round(100.0 * beta_rel_err, 3),
            "naive_rel_err_pct": round(100.0 * naive_rel_err, 3),
            "prepca_omit_cent": round(omit_cent, 5),
            "prepca_subsp_re": round(subsp_re, 5),
            "prepca_omit_cent_share_pct": round(100.0 * omit_cent / max(omit_cent + subsp_re, 1e-12), 2),
            "prepca_thm_abs_err": float(f"{thm_err:.2e}"),
            "label_worth_scalar_bits": round(scalar_bits, 2),
            "label_entropy_log2_K": round(label_bits, 2),
            "label_worth_amplification_x": round(scalar_bits / max(label_bits, 1e-12), 2),
            **last_metrics,
        }

    # IN3: Held-Out Validation (or train fallback) Q1-Q4 Quartiles & Two-Basis 1-Bit min_kl Router at r_ref
    r_ref = 124 if 124 in valid_rs else valid_rs[-1]
    P_t_ref = evecs_t[:, -r_ref:].float()
    P_w_ref = evecs_w[:, -r_ref:].float()
    R_t_ref = P_t_ref @ make_random_matrix(r_ref, r_ref, seed=seed, orthogonal=True)
    R_w_ref = P_w_ref @ make_random_matrix(r_ref, r_ref, seed=seed + 17, orthogonal=True)
    W_t_ref = dequantize_fingerprints(quantize_fingerprints((rms * (W @ R_t_ref)).float(), mode="int8"))
    W_w_ref = dequantize_fingerprints(quantize_fingerprints((rms * (W @ R_w_ref)).float(), mode="int8"))
    cl_ref = dequantize_fingerprints(quantize_fingerprints((rms * (m_hat_full @ W.T)).float(), mode="int8"))
    sg_ref = max(math.sqrt(float((x_tr @ R_t_ref).pow(2).mean().item())), 1e-8)
    sr_ref = max(math.sqrt(float(((x_tr - m_hat_full[y_tr]) @ R_w_ref).pow(2).mean().item())), 1e-8)

    eval_split = "val" if (feats_va is not None and labels_va is not None and len(labels_va) >= 16) else "train"
    f_ev = feats_va.float() if eval_split == "val" else f_tr
    y_ev = labels_va.long() if eval_split == "val" else y_tr
    x_ev = (f_ev - mean) / rms
    lg_ev = f_ev @ W.T + b.unsqueeze(0)
    p_ev = F.softmax(logit_standardize(lg_ev) / 2.0, dim=1)
    lg_ev_g = ml + _q2_deq(x_ev @ R_t_ref, sg_ref) @ W_t_ref.T
    lg_ev_pre = ml + cl_ref[y_ev] + _q2_deq((x_ev - m_hat_full[y_ev]) @ R_w_ref, sr_ref) @ W_w_ref.T
    kl_ev_g = _zkl_vec(p_ev, lg_ev_g)
    kl_ev_pre = _zkl_vec(p_ev, lg_ev_pre)
    kl_ev_2b = torch.minimum(kl_ev_g, kl_ev_pre)
    fb_rate = float((kl_ev_g < kl_ev_pre).float().mean().item())
    viol_g = int((kl_ev_2b > kl_ev_g + 1e-7).sum().item())
    viol_pre = int((kl_ev_2b > kl_ev_pre + 1e-7).sum().item())
    conf_ev = F.softmax(lg_ev, dim=1).max(dim=1).values
    qs = torch.quantile(conf_ev, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    quartiles: dict[str, Any] = {}
    for qi in range(4):
        mask = (conf_ev >= qs[qi]) & (conf_ev <= qs[qi + 1] if qi == 3 else conf_ev < qs[qi + 1])
        if mask.any():
            quartiles[f"Q{qi + 1}"] = {
                "n": int(mask.sum().item()),
                "zkl_global": round(float(kl_ev_g[mask].mean().item()), 5),
                "zkl_pre_pca": round(float(kl_ev_pre[mask].mean().item()), 5),
                "zkl_two_basis_min_kl": round(float(kl_ev_2b[mask].mean().item()), 5),
                "fallback_rate": round(float((kl_ev_g[mask] < kl_ev_pre[mask]).float().mean().item()), 4),
            }

    # Stored (training) rows: label state vs two-basis fallback bit vs exception index.
    def _pre_pca_logits(state: torch.Tensor) -> torch.Tensor:
        cs = torch.zeros(K, d, dtype=torch.float64).index_add_(0, state, x_tr.double())
        cn = torch.zeros(K, dtype=torch.long).index_add_(0, state, torch.ones_like(state))
        m_s = dequantize_fingerprints(quantize_fingerprints((cs / cn.clamp(min=1).unsqueeze(1).double()).float(), mode="int8"))
        u_s = x_tr - m_s[state]
        _, ev_s = torch.linalg.eigh(u_s.double().T @ u_s.double())
        R_s = ev_s[:, -r_ref:].float() @ make_random_matrix(r_ref, r_ref, seed=seed + 17, orthogonal=True)
        W_s = dequantize_fingerprints(quantize_fingerprints((rms * (W @ R_s)).float(), mode="int8"))
        cl_s = dequantize_fingerprints(quantize_fingerprints((rms * (m_s @ W.T)).float(), mode="int8"))
        e_s = u_s @ R_s
        return ml + cl_s[state] + _q2_deq(e_s, max(math.sqrt(float(e_s.pow(2).mean().item())), 1e-8)) @ W_s.T

    state_x = _nearest_centroid_states(lambda a, b_: x_tr[a:b_], y_tr, K, d)
    lg_state = {
        "global": ml + _q2_deq(x_tr @ R_t_ref, sg_ref) @ W_t_ref.T,
        "label": _pre_pca_logits(y_tr),
        "exception": _pre_pca_logits(state_x),
    }
    kl_state = {k_: _zkl_vec(p_tr, v) for k_, v in lg_state.items()}
    use_g = kl_state["global"] < kl_state["label"]
    lg_state["two_basis_min_kl"] = torch.where(use_g.unsqueeze(1), lg_state["global"], lg_state["label"])
    kl_state["two_basis_min_kl"] = torch.minimum(kl_state["global"], kl_state["label"])
    exc_rate = float((state_x != y_tr).float().mean().item())
    joint = torch.bincount(y_tr * K + state_x, minlength=K * K).double().view(K, K)
    p_joint = joint / joint.sum()
    p_cond = joint / joint.sum(dim=1, keepdim=True).clamp(min=1.0)
    h_s_given_y = float(-(p_joint * p_cond.clamp(min=1e-300).log2()).sum().item())
    training_state = {
        "r_ref": r_ref,
        "exception_rate": round(exc_rate, 4),
        "exception_bits_per_row": round(1.0 + exc_rate * math.ceil(math.log2(max(2, K))), 3),
        "entropy_state_given_label_bits": round(h_s_given_y, 3),
        "zkl": {k_: round(float(v.mean().item()), 5) for k_, v in kl_state.items()},
        "wc_cos": {k_: round(_wc_cos_standardized(z_tr, logit_standardize(v), y_tr, K), 4) for k_, v in lg_state.items()},
    }

    # IN4: Contiguous-Window Flat-Tail Lower Bound on a subsample of rows (fast & exact)
    n_sp = min(2048, N)
    sp_rows = torch.randperm(N, generator=torch.Generator().manual_seed(seed))[:n_sp]  # rows arrive sorted by class
    p_sp = p_tr[sp_rows].numpy().astype(np.float64)
    target_kl = in1_in2_in6[f"r{r_ref}"]["zkl_pre_pca"]
    k_grid = sorted({k for k in (4, 8, 10, 16, 32, 64, 128, 256, 512) if 1 <= k < K})
    sparse_curve = {f"k{k}": round(_exact_sparse_flat_tail_kl_batch(p_sp, k), 5) for k in k_grid}
    k_star = K
    for k in k_grid:
        if sparse_curve[f"k{k}"] <= target_kl:
            k_star = k
            break

    # IN5: Spectral Rate-Distortion Law sqrt(Gamma(b)) at equal 32 B/img (256 bits -> r = 256,128,64,32)
    # Using gain-optimal normalized distortion D_gain_b for Gaussian Lloyd-Max
    d_gain_map = {1: 1.0 - 2.0 / math.pi, 2: 0.11748185, 4: 0.009497, 8: 0.000016}
    srd_rows: dict[str, Any] = {}
    u_unit = F.normalize(dc, p=2, dim=1)
    cov_u = (u_unit.double().T @ u_unit.double()) / float(max(1, N))
    ev_u, vec_u = torch.linalg.eigh(cov_u)
    ev_u = ev_u.clamp(min=0.0)
    tr_u = float(ev_u.sum().clamp(min=1e-12).item())
    for b_bits, r_b in ((1, min(256, d)), (2, min(128, d)), (4, min(64, d)), (8, min(32, d))):
        if r_b < 2 or r_b > d:
            continue
        eta_b = float((ev_u[-r_b:].sum() / tr_u).item())
        pred_cos = math.sqrt(max(0.0, eta_b * (1.0 - d_gain_map[b_bits])))
        Rb = vec_u[:, -r_b:].float() @ make_random_matrix(r_b, r_b, seed=seed + b_bits, orthogonal=True)
        hb = u_unit @ Rb
        if b_bits == 1:
            q_hb = torch.where(hb >= 0, 1.0, -1.0)
        elif b_bits == 2:
            sb = max(math.sqrt(float(hb.pow(2).mean().item())), 1e-8)
            q_hb = _q2_deq(hb, sb)
        elif b_bits == 8:
            q_hb = dequantize_fingerprints(quantize_fingerprints(hb, mode="int8"))
        else:
            sb = max(math.sqrt(float(hb.pow(2).mean().item())), 1e-8)
            lv, th, _ = _gaussian_lloyd_max_codebook(b_bits)
            z_np = (hb / sb).numpy()
            q_idx = np.searchsorted(th, z_np, side="right")
            q_hb = torch.from_numpy(lv[q_idx] * sb).float()
        x_hat = q_hb @ Rb.T
        obs_cos = float(F.cosine_similarity(u_unit, x_hat, dim=1).mean().item())
        srd_rows[f"{b_bits}bit_r{r_b}"] = {
            "bits": b_bits, "r": r_b, "eta_r": round(eta_b, 4),
            "pred_sqrt_gamma": round(pred_cos, 4), "obs_cos": round(obs_cos, 4),
            "abs_err": round(abs(pred_cos - obs_cos), 4),
        }

    return {
        "n_train_diag": int(N),
        "n_val_diag": int(len(y_ev)) if eval_split == "val" else 0,
        "d": int(d),
        "K": int(K),
        "rho_full": round(rho_full, 4),
        "in1_in2_in6_per_r": in1_in2_in6,
        "in3_two_basis_routing": {
            "eval_split": eval_split,
            "r_ref": r_ref,
            "zkl_global": round(float(kl_ev_g.mean().item()), 5),
            "zkl_pre_pca": round(float(kl_ev_pre.mean().item()), 5),
            "zkl_two_basis_min_kl": round(float(kl_ev_2b.mean().item()), 5),
            "fallback_rate": round(fb_rate, 4),
            "violations_vs_global": viol_g,
            "violations_vs_pre_pca": viol_pre,
            "quartiles": quartiles,
        },
        "training_rows_state_comparison": training_state,
        "in4_sparse_flat_tail": {
            "r_ref": r_ref,
            "target_pre_pca_zkl": target_kl,
            "lower_bound_curve": sparse_curve,
            "k_star_grid_upper": k_star,
        },
        "in5_spectral_rd_32B": srd_rows,
    }


@torch.no_grad()
def compute_label_value_by_codebook(
    feats: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    codebook_sizes: tuple[int, ...] = (64, 256, 1024, 4096),
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Bits the label saves a residual vector quantizer, for several codebook sizes, on held-out rows.

    Class means and codebooks are fitted on two thirds of the rows and evaluated on the rest. Every
    integer bit budget has its own code, so no value is interpolated (see scripts/verify_label_value.py).
    A value of None means the class-blind code did not reach the distortion within its budget.
    """
    from scripts.verify_label_value import label_value, rvq_curve

    perm = torch.randperm(len(feats), generator=torch.Generator().manual_seed(seed))
    fit, ev = perm[: 2 * len(perm) // 3], perm[2 * len(perm) // 3 :]
    x = feats.float().to(device)
    y = labels.long().to(device)
    xa, xb, ya, yb = x[fit.to(device)], x[ev.to(device)], y[fit.to(device)], y[ev.to(device)]
    mean = xa.mean(0)
    xa, xb = xa - mean, xb - mean
    cnt = torch.bincount(ya, minlength=num_classes)
    keep = cnt[yb] > 0  # classes never seen in the fit split have no mean
    xb, yb = xb[keep], yb[keep]
    m = torch.zeros(num_classes, x.shape[1], device=x.device).index_add_(0, ya, xa) / cnt.clamp(min=1).unsqueeze(1)
    rows = []
    for k in codebook_sizes:
        if 8 * k > len(xa):
            continue
        b = int(math.log2(k))
        gen = [torch.Generator(device=x.device).manual_seed(seed) for _ in range(2)]
        cond = rvq_curve(xa - m[ya], 3 * b, gen[0], k=k, x_eval=xb - m[yb])
        blind = rvq_curve(xa, 3 * b + 80, gen[1], k=k, x_eval=xb)
        vals = [v["value"] for v in label_value(blind, cond, list(range(b, 3 * b + 1)))]
        med = float(np.median([math.inf if v is None else v for v in vals]))
        rows.append({"k": k, "codewords_per_class": round(k / num_classes, 4), "values": vals, "median_value": med if math.isfinite(med) else None})
    return {"num_classes": num_classes, "log2_K": round(math.log2(num_classes), 3), "n_fit": len(xa), "n_eval": len(xb), "by_codebook": rows}


@torch.no_grad()
def compute_shared_error_by_code(
    feats: torch.Tensor,
    labels: torch.Tensor,
    W: torch.Tensor,
    bias: torch.Tensor,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Class-shared and image-specific error of low-rate codes for the teacher logits, their lower bound, and class-mean repair.

    Predictions are in artifacts/prereg_imagenet_shared_error.json. Squared errors are shares of the energy of
    the centered logits. The bound is the between-class energy beyond the dimensions a class-blind code can reach
    (see scripts/verify_shared_floor.py). Z-KL is measured at T = 2 before and after adding one INT8 row of mean
    logit error per class. Top-k tables are also repaired by the top class they store, which needs no label, and by one
    correction for all images (artifacts/prereg_imagenet_repair_groups.json). All statistics use the same rows, which is what a stored table contains.
    """
    from scripts.shared_error import class_means, error_split, int8_rows, topk_logits
    from scripts.verify_label_value import alloc_decode, kmeans, pca, scalar_2bit
    from scripts.verify_repair_groups import repair_by
    from scripts.verify_shared_floor import between_eigenvalues, center, error_shares

    y = labels.long().to(device)
    present, y = torch.unique(y, return_inverse=True)  # class statistics need at least one row per class
    logits = feats.float().to(device) @ W.float().to(device).T + bias.float().to(device)
    x = center(logits)
    offset, energy = logits - x, float(x.pow(2).sum(1).mean())
    ev = between_eigenvalues(x, y)
    n_cls, rank = len(present), min(feats.shape[1], x.shape[1], len(x))
    codes: dict[str, dict[str, Any]] = {}
    zkl: dict[str, dict[str, Any]] = {}

    def add(name: str, dec: torch.Tensor, bits: int, dims: int, students: bool = False) -> None:
        codes[name] = {"bits": bits, "dimensions": dims, **error_shares(x, dec, y), "bound": float(ev[dims:].sum()) / energy}
        if students:
            stored = dec + offset
            fixed = stored + int8_rows(class_means(logits, y) - class_means(stored, y))[y]
            zkl[name] = {"stored": error_split(logits, stored, y), "repaired": error_split(logits, fixed, y)}

    for r in (8, 16, 32, 64):
        if r <= rank:
            add(f"scalar_r{r}", scalar_2bit(x, [x], r, torch.Generator().manual_seed(seed))[0], 2 * r, r, r == 16)
    dec, used = alloc_decode(x, 32)
    add("alloc_32bit", dec, 32, used, True)
    basis = pca(x, rank)
    k_wide = _wide_stage_bits(4, W.shape[0])
    for name, stage_bits in (("vq256", [8] * 4), ("vq_wide", k_wide), ("vq4096", [12])):
        if 4 << max(stage_bits) > len(x):
            continue
        gen = torch.Generator(device=x.device).manual_seed(seed)
        res, total = x @ basis, torch.zeros(len(x), basis.shape[1], device=x.device)
        for st, b in enumerate(stage_bits):
            c = kmeans(res, 1 << b, gen)
            q = c[torch.cdist(res, c).argmin(1)]
            res, total = res - q, total + q
            spent = stage_bits[: st + 1]
            add(f"{name}_s{st + 1}", total @ basis.T, sum(spent), sum((1 << v) - 1 for v in spent), sum(spent) == 32)
    means = int8_rows(class_means(logits, y))[y]
    for k in (5, 10):
        stored = topk_logits(logits, k)
        groups = {"repaired": y, "repaired_by_stored_top1": stored.argmax(1), "one_correction": torch.zeros_like(y)}
        zkl[f"top{k}"] = {"stored": error_split(logits, stored, y), **{n: error_split(logits, repair_by(logits, stored, g, logits.shape[1]), y) for n, g in groups.items()}}
    return {
        "num_classes_present": n_cls, "n_rows": len(x), "between_class_share": float(ev.sum()) / energy, "codes": codes,
        "zkl": {"class_means_only": {"stored": error_split(logits, means, y)}, **zkl},
        "bound_violations": sum(c["shared"] < c["bound"] - 1e-5 for c in codes.values()),
    }


@torch.no_grad()
def run_offline_diagnostics(
    data_dir: str,
    work_dir: str,
    n_samples: int = 50000,
    batch_size: int = 256,
    num_workers: int = 8,
    seed: int = 42,
    use_val: bool = False,
) -> dict[str, Any]:
    """Diagnosis on training images. The official validation images are read only with ``use_val``."""
    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, "imagenet_teacher_diagnostics.json")
    ctq_path = os.path.join(work_dir, "imagenet_ctq_diagnostics.json")
    if os.path.exists(ctq_path):
        raise SystemExit(f"{ctq_path} exists and holds scored predictions. Use another --work-dir for a second diagnosis.")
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
    W_T = teacher.fc.weight.detach().cpu().float()
    b_T = teacher.fc.bias.detach().cpu().float() if teacher.fc.bias is not None else torch.zeros(W_T.shape[0])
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

    # Up to 10,000 validation features for the older IN3 routing check, only on request
    feats_va, labels_va = None, None
    val_dir = os.path.join(data_dir, "val")
    if use_val and os.path.isdir(val_dir):
        raw_val = torchvision.datasets.ImageFolder(root=val_dir)
        n_va = min(10000, len(raw_val))
        va_idx = sorted(rng.choice(len(raw_val), size=n_va, replace=False).tolist()) if n_va < len(raw_val) else list(range(len(raw_val)))
        val_ds = IndexedImageFolder(val_dir, transform=_eval_transform(224), subset_indices=va_idx)
        val_loader = _make_loader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
        feats_va = torch.empty((len(val_ds), 512), dtype=torch.float16)
        labels_va = torch.empty((len(val_ds),), dtype=torch.long)
        for imgs, y, idx, _ in val_loader:
            _, f = _extract_penultimate(teacher, imgs.to(device, non_blocking=True))
            feats_va[idx] = f.half().cpu()
            labels_va[idx] = y

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    diag = compute_teacher_diagnostics_from_features(
        feats, labels, r_values=[64, 128, 256], tau_values=[0.10, 0.15, 0.20], batch_size=256, seed=seed,
    )
    ctq_diag = compute_ctq_imagenet_diagnostics(
        feats, labels, W_T, b_T, feats_va=feats_va, labels_va=labels_va, seed=seed,
    )
    ctq_diag["label_value_by_codebook"] = compute_label_value_by_codebook(feats, labels, int(W_T.shape[0]), device=device)
    ctq_diag["shared_error_by_code"] = compute_shared_error_by_code(feats, labels, W_T, b_T, device=device)
    diag["ctq_prospective"] = ctq_diag
    diag["extract_seconds"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(diag, f, indent=2)
    with open(ctq_path, "w") as f:
        json.dump(ctq_diag, f, indent=2)

    print("\n" + "=" * 114)
    print(f"IMAGENET RESNET-34 CTQ PROSPECTIVE DIAGNOSTICS (N_tr={ctq_diag['n_train_diag']:,}, N_va={ctq_diag['n_val_diag']:,}, rho_full={ctq_diag['rho_full']:.4f})")
    print("=" * 114)
    for rk, row in ctq_diag["in1_in2_in6_per_r"].items():
        print(
            f"  {rk:<5s} | rho_r={row['rho_r']:.4f} | Gain obs={row['obs_gain_mean']:.3f}x Beta={row['pred_beta_gain']:.3f}x "
            f"(err {row['beta_rel_err_pct']:.2f}% vs naive {row['naive_rel_err_pct']:.2f}%) | "
            f"Z-KL G/Post/Mid/Pre={row['zkl_global']:.4f}/{row['zkl_post_pca']:.4f}/{row['zkl_mid_pca']:.4f}/{row['zkl_pre_pca']:.4f} | "
            f"WC-Cos G/Pre={row['wc_cos_global']:.3f}/{row['wc_cos_pre_pca']:.3f} | LabelBits={row['label_worth_amplification_x']:.1f}x"
        )
    r3 = ctq_diag["in3_two_basis_routing"]
    print(
        f"  IN3 ({r3['eval_split']}, r={r3['r_ref']}): Z-KL Glob={r3['zkl_global']:.4f} | Pre-PCA={r3['zkl_pre_pca']:.4f} | "
        f"Two-Basis 1-bit={r3['zkl_two_basis_min_kl']:.4f} (fb={100*r3['fallback_rate']:.1f}%, viol={r3['violations_vs_global']}/{r3['violations_vs_pre_pca']})"
    )
    ts = ctq_diag["training_rows_state_comparison"]
    print(
        f"  STATE (train, r={ts['r_ref']}): Z-KL label={ts['zkl']['label']:.4f} | two-basis bit={ts['zkl']['two_basis_min_kl']:.4f} | "
        f"exception={ts['zkl']['exception']:.4f} at {ts['exception_bits_per_row']:.2f} bits/row (rate {100*ts['exception_rate']:.1f}%, "
        f"H(S|Y)={ts['entropy_state_given_label_bits']:.2f}) | WC-Cos label/exception={ts['wc_cos']['label']:.3f}/{ts['wc_cos']['exception']:.3f}"
    )
    lv = ctq_diag["label_value_by_codebook"]
    print(f"  LABEL VALUE (K={lv['num_classes']}, log2 K={lv['log2_K']:.2f}): " + ", ".join(f"k={r['k']}: {r['median_value']} bits" for r in lv["by_codebook"]))
    se = ctq_diag["shared_error_by_code"]
    print(f"  SHARED ERROR (between-class share {se['between_class_share']:.3f}, bound violations {se['bound_violations']})")
    for name, c in se["codes"].items():
        print(f"    {name:12s} {c['bits']:3d} bits | total {c['total']:.4f} | shared {c['shared']:.4f} | bound {c['bound']:.4f}")
    for name, z in se["zkl"].items():
        print(f"    {name:16s} " + " | ".join(f"Z-KL {k} {v['zkl']:.4f} (shared {v['zkl_shared']:.4f})" for k, v in z.items()))
    print(f"Saved -> {out_path} and {ctq_path}", flush=True)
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
    packed_2b = torch.randint(0, 256, (max(batch_size, 1024), (r + 3) // 4), dtype=torch.uint8, device=device)
    sk_rt_prof = {
        "packed_bits": packed_2b, "r": r, "sigma": 0.15,
        "lloyd_lut": torch.tensor(LLOYD_2BIT_LEVELS, device=device, dtype=torch.float32),
        "centroids": torch.randn(num_classes, r, device=device) * 0.1,
        "pre_pca_basis": None, "fallback_bits": None, "fallback_sigma_g": 0.0,
        "W_proj": torch.randn(num_classes, r, device=device) * 0.1,
        "class_logits_res": None, "mean_logits": torch.zeros(1, num_classes, device=device),
        "residual_mode": "class_residual", "residual_pca_mode": "post_pca", "residual_fallback": "none",
    }
    synth_logits = torch.randn(batch_size, num_classes, device=device)

    rows: dict[str, Any] = {}
    for method in methods:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        student = torchvision.models.resnet18(weights=None, num_classes=num_classes).to(device)
        if device.type == "cuda":
            student = student.to(memory_format=torch.channels_last)
        bg_proj = (
            BussgangProjector(512, r, orth_param="matrix_exp" if method == "residual_unified_zkd" else "soft").to(device)
            if method in ("simhash_bussgang", "residual_unified_zkd")
            else None
        )
        teacher = None
        if method in ("sp_online", "kd_online", "zkd_online"):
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
            if method in ("baseline", "baseline_fkd"):
                loss = ce
            elif method == "kd_online":
                t_lf = t_logits.float()
                kl = F.kl_div(F.log_softmax(logits_f, dim=1), F.softmax(t_lf, dim=1), reduction="batchmean")
                loss = 0.5 * ce + 0.5 * kl
            elif method == "zkd_online":
                loss = ce + 9.0 * zkd_loss_fn(logits_f, t_logits.float(), T=2.0)
            elif method == "sp_online":
                t_ff = t_feat.float()
                ema_s.mul_(0.9).add_(feat_f.detach().mean(0, keepdim=True), alpha=0.1)
                ema_t.mul_(0.9).add_(t_ff.detach().mean(0, keepdim=True), alpha=0.1)
                s_norm = center_and_normalize(feat_f, ema_s)
                t_norm = center_and_normalize(t_ff, ema_t)
                loss = ce + 5.0 * csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=0.15, kl_weight=1.0, mse_weight=1.0)
            elif method in ("global_readout_zkd", "residual_readout_zkd", "residual_unified_zkd"):
                t_h, t_z = _unpack_batch_2bit_and_readout(sk_rt_prof, idx, y, device)
                assert t_z is not None
                loss = ce + 9.0 * zkd_loss_fn(logits_f, t_z, T=2.0)
                if method == "residual_unified_zkd":
                    ema_s.mul_(0.9).add_(feat_f.detach().mean(0, keepdim=True), alpha=0.1)
                    s_norm = center_and_normalize(feat_f, ema_s)
                    loss = loss + 2.5 * csd_jl_relational_loss(s_norm, t_h, is_1bit=False, tau=0.15, kl_weight=1.0, mse_weight=1.0)
                    assert bg_proj is not None
                    loss = loss + 5.0 * bussgang_1bit_loss(bg_proj, feat_f - ema_s, t_h, mode="orth_cos", orth_weight=0.0)
            elif method in ("mixed_bit_logits", *SPARSE_LOGIT_METHODS, *VQ_LOGIT_METHODS, *EXACT_LOGIT_METHODS):
                loss = ce + 9.0 * zkd_loss_fn(logits_f, synth_logits, T=2.0)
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

    ro_ms = rows.get("residual_readout_zkd", rows.get("simhash_bussgang", {})).get("ms_per_step", 0.0)
    uni_ms = rows.get("residual_unified_zkd", rows.get("simhash_bussgang", {})).get("ms_per_step", 0.0)
    online_ms = rows.get("zkd_online", rows.get("kd_online", rows.get("sp_online", {}))).get("ms_per_step", 0.0)
    summary = {
        "device": gpu_name,
        "precision": "bf16" if use_bf16 else ("tf32" if allow_tf32 else "fp32_strict"),
        "backend": backend_cfg,
        "batch_size": batch_size,
        "r": r,
        "note": "Synthetic on-device tensors (GPU compute only; run --stage profile_loader for real JPEG decode throughput).",
        "speedup_readout_vs_online": round(online_ms / max(ro_ms, 1e-9), 3) if ro_ms > 0 and online_ms > 0 else None,
        "speedup_unified_vs_online": round(online_ms / max(uni_ms, 1e-9), 3) if uni_ms > 0 and online_ms > 0 else None,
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
    residual_pca_mode: str = "post_pca",
    residual_fallback: str = "none",
    save_classifier_readout: bool = False,
    num_classes: int = 1000,
    label_remap: dict[int, int] | None = None,
) -> str:
    """Phase 1: Single-pass ResNet-34 extraction -> packed 1-bit or 2-bit (Post-PCA / Pre-PCA + INT8 readout + 1-bit fallback)."""
    assert crop_mode in ("center_1view", "multiview_5avg", "fkd_kcrop")
    assert quant_mode in ("1bit", "2bit_lloyd")
    assert residual_mode in ("none", "class_residual")
    assert residual_pca_mode in ("post_pca", "pre_pca")
    assert residual_fallback in ("none", "argmax", "norm", "min_kl", "exception")
    assert residual_fallback != "exception" or (residual_mode == "class_residual" and quant_mode != "1bit")
    os.makedirs(work_dir, exist_ok=True)
    train_root = os.path.join(data_dir, "train")
    expected_n, expected_sha1 = compute_dataset_samples_sha1(train_root, subset_indices=subset_indices)
    out_path = _sketch_filename(
        work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, tag=tag,
        quant_mode=quant_mode, residual_mode=residual_mode, residual_pca_mode=residual_pca_mode,
        residual_fallback=residual_fallback, save_classifier_readout=save_classifier_readout, crop_seed=crop_seed,
    )

    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if (
            sk.get("num_samples") == expected_n
            and sk.get("samples_sha1") == expected_sha1
            and sk.get("quant_mode", "1bit") == quant_mode
            and sk.get("residual_mode", "none") == residual_mode
            and sk.get("residual_pca_mode", "post_pca") == residual_pca_mode
            and sk.get("residual_fallback", "none") == residual_fallback
            and bool("classifier_readout" in sk) == bool(save_classifier_readout)
            and int(sk.get("crop_seed", crop_seed)) == int(crop_seed)
            and int(sk.get("seed", seed)) == int(seed)
            and int(sk.get("img_size", img_size)) == int(img_size)
        ):
            print(f"[SKIP] Verified sketch table already exists: {out_path} (N={expected_n:,}, sha1={expected_sha1[:8]})", flush=True)
            return out_path
        raise RuntimeError(
            f"Existing sketch file {out_path} does NOT match dataset/config at {train_root}! "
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

    W_T_raw = teacher.fc.weight.detach().cpu().float()
    b_T_raw = teacher.fc.bias.detach().cpu().float() if teacher.fc.bias is not None else torch.zeros(W_T_raw.shape[0])
    # Align teacher classifier rows cleanly if pilot uses a reduced class subset (label_remap)
    cls_slice_idx: torch.Tensor | None = None
    if label_remap is not None and len(label_remap) < W_T_raw.shape[0]:
        inv_map = {new_c: old_c for old_c, new_c in label_remap.items()}
        cls_slice_idx = torch.tensor([inv_map[c] for c in range(len(label_remap))], dtype=torch.long)
        W_T = W_T_raw[cls_slice_idx].contiguous()
        b_T = b_T_raw[cls_slice_idx].contiguous()
    else:
        W_T = W_T_raw
        b_T = b_T_raw
    K_cls = int(W_T.shape[0])
    N = len(ds)
    C_T = int(W_T.shape[1])
    labels_all = torch.empty(N, dtype=torch.long)
    need_logits = save_classifier_readout or (residual_fallback in ("argmax", "min_kl"))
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
                if cls_slice_idx is not None:
                    lg_cpu = lg_cpu[:, cls_slice_idx]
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
                if cls_slice_idx is not None:
                    lg_avg = lg_avg[:, cls_slice_idx]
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
                if cls_slice_idx is not None:
                    lg_cpu = lg_cpu[:, cls_slice_idx]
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
    M = num_crops if is_3d else 1
    chunk_n = 16384

    # Pass 1 (streaming, 2 MiB host overhead): exact global mean, RMS, and unbiased FP64 covariance over ALL rows & ALL crops!
    sum_f = torch.zeros(C_T, dtype=torch.float64)
    total_rows = N * M
    for s0 in range(0, N, chunk_n):
        fc = feats[s0 : s0 + chunk_n].reshape(-1, C_T).double()
        sum_f += fc.sum(dim=0)
    mean = (sum_f / float(max(1, total_rows))).float().unsqueeze(0)  # (1, C_T)

    sq_sum = 0.0
    for s0 in range(0, N, chunk_n):
        dc = feats[s0 : s0 + chunk_n].reshape(-1, C_T).float() - mean
        sq_sum += float(dc.pow(2).sum().item())
    rms_val = max(math.sqrt(sq_sum / float(max(1, total_rows))), 1e-8)

    is_pre_pca = (residual_mode == "class_residual" and residual_pca_mode == "pre_pca" and quant_mode != "1bit")
    m_hat_full: torch.Tensor | None = None
    extra_artifacts: dict[str, Any] = {}

    # Conditioning state per stored row: the label, or its exception-coded nearest-centroid correction.
    states_all = labels_all.unsqueeze(1).expand(-1, M).reshape(-1).contiguous()
    if residual_fallback == "exception":
        feats_flat = feats.reshape(-1, C_T)
        row_labels = states_all
        states_all = _nearest_centroid_states(
            lambda a, b: (feats_flat[a:b].float() - mean) / rms_val, row_labels, K_cls, C_T, chunk_n=chunk_n,
        )
        extra_artifacts.update(_pack_exception_index(states_all, row_labels, K_cls))
        extra_artifacts["exception_rate"] = round(float((states_all != row_labels).float().mean().item()), 4)

    if is_pre_pca:
        # Pre-PCA full-d INT8 class centroids -> residual-subspace FP64 covariance PCA+RandOrth
        c_sum_full = torch.zeros(K_cls, C_T, dtype=torch.float64)
        c_cnt_full = torch.zeros(K_cls, dtype=torch.long)
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            dc = feats[s0:s1].reshape(-1, C_T).float() - mean
            uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
            yc = states_all[s0 * M : s1 * M]
            c_sum_full.index_add_(0, yc, uc.double())
            c_cnt_full.index_add_(0, yc, torch.ones_like(yc))
        m_full = (c_sum_full / c_cnt_full.clamp(min=1).unsqueeze(1).double()).float()
        centroids_full_pack = quantize_fingerprints(m_full, mode="int8")
        m_hat_full = dequantize_fingerprints(centroids_full_pack)
        extra_artifacts["class_centroids"] = centroids_full_pack
        if use_pca_rand_orth and r < C_T:
            cov = torch.zeros(C_T, C_T, dtype=torch.float64)
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                dc = feats[s0:s1].reshape(-1, C_T).float() - mean
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                yc = states_all[s0 * M : s1 * M]
                u_res = (uc - m_hat_full[yc]).double()
                cov += u_res.T @ u_res
            cov /= float(max(1, total_rows))
            evals, evecs = torch.linalg.eigh(cov)
            evals_pos = evals.clamp(min=0.0)
            eta_r = float((evals_pos[-r:].sum() / evals_pos.sum().clamp(min=1e-12)).item())
            p_pca = evecs[:, -r:].float()
            q_rand = make_random_matrix(r, r, seed=seed, orthogonal=True, device="cpu")
            R = F.normalize(p_pca @ q_rand, p=2, dim=0)
        else:
            R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
            eta_r = 1.0 if r >= C_T else min(1.0, float(r) / float(C_T))
        extra_artifacts["pre_pca_basis"] = R.half().contiguous()
        # Two-basis 1-bit router: also fit Total-PCA basis R_global so fallback rows decode in Total-PCA!
        if residual_fallback in ("argmax", "norm", "min_kl") and use_pca_rand_orth and r < C_T:
            cov_g = torch.zeros(C_T, C_T, dtype=torch.float64)
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                dc = feats[s0:s1].reshape(-1, C_T).float() - mean
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                uc_d = uc.double()
                cov_g += uc_d.T @ uc_d
            cov_g /= float(max(1, total_rows))
            _, evecs_g = torch.linalg.eigh(cov_g)
            p_pca_g = evecs_g[:, -r:].float()
            q_rand_g = make_random_matrix(r, r, seed=seed, orthogonal=True, device="cpu")
            R_global = F.normalize(p_pca_g @ q_rand_g, p=2, dim=0)
            extra_artifacts["pre_pca_global_basis"] = R_global.half().contiguous()
        else:
            R_global = R
    elif use_pca_rand_orth and r < C_T:
        cov = torch.zeros(C_T, C_T, dtype=torch.float64)
        for s0 in range(0, N, chunk_n):
            dc = feats[s0 : s0 + chunk_n].reshape(-1, C_T).float() - mean
            uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
            uc_d = uc.double()
            cov += uc_d.T @ uc_d
        cov /= float(max(1, total_rows))
        evals, evecs = torch.linalg.eigh(cov)
        evals_pos = evals.clamp(min=0.0)
        eta_r = float((evals_pos[-r:].sum() / evals_pos.sum().clamp(min=1e-12)).item())
        p_pca = evecs[:, -r:].float()
        q_rand = make_random_matrix(r, r, seed=seed, orthogonal=True, device="cpu")
        R = F.normalize(p_pca @ q_rand, p=2, dim=0)
        R_global = R
    else:
        R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        eta_r = 1.0 if r >= C_T else min(1.0, float(r) / float(C_T))
        R_global = R

    R_pinv_T = R if r <= C_T else torch.linalg.pinv(R).T
    if quant_mode == "1bit":
        row_b = (r + 7) // 8
        packed = torch.empty((N, M, row_b) if is_3d else (N, row_b), dtype=torch.uint8)
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            fc = feats[s0:s1].float()
            dc = fc - (mean.unsqueeze(1) if is_3d else mean)
            uc = F.normalize(dc, p=2, dim=-1)
            packed[s0:s1] = _pack_1bit_signs(uc @ R)
        payload_bytes = int(packed.numel() * packed.element_size()) + 4
    else:
        # Streaming chunked 2-bit Lloyd-Max (ZERO full N x M x r FP32 temporary in host RAM!)
        row_b = (r + 3) // 4
        packed = torch.empty((N, M, row_b) if is_3d else (N, row_b), dtype=torch.uint8)
        mean_lg_f = (mean_logits_sum / float(max(1, mean_logits_cnt))).float().half() if need_logits else torch.zeros(K_cls, dtype=torch.float16)
        W_proj_hat: torch.Tensor | None = None
        W_proj_global_hat: torch.Tensor | None = None
        cls_logits_hat: torch.Tensor | None = None
        has_two_basis = is_pre_pca and ("pre_pca_global_basis" in extra_artifacts)
        if save_classifier_readout or residual_fallback == "min_kl":
            W_proj_pk = quantize_fingerprints((rms_val * (W_T @ R_pinv_T)).float(), mode="int8")
            W_proj_hat = dequantize_fingerprints(W_proj_pk)
            if has_two_basis:
                W_proj_g_pk = quantize_fingerprints((rms_val * (W_T @ R_global)).float(), mode="int8")
                W_proj_global_hat = dequantize_fingerprints(W_proj_g_pk)
            else:
                W_proj_g_pk = None
                W_proj_global_hat = W_proj_hat
            if save_classifier_readout:
                ro_dict: dict[str, Any] = {"W_proj": W_proj_pk, "mean_logits": mean_lg_f}
                if is_pre_pca:
                    assert m_hat_full is not None
                    cl_pk = quantize_fingerprints((rms_val * (m_hat_full @ W_T.T)).float(), mode="int8")
                    cls_logits_hat = dequantize_fingerprints(cl_pk)
                    ro_dict["class_logits_res"] = cl_pk
                    if W_proj_g_pk is not None:
                        ro_dict["W_proj_global"] = W_proj_g_pk
                extra_artifacts["classifier_readout"] = ro_dict
            elif is_pre_pca:
                assert m_hat_full is not None
                cl_pk = quantize_fingerprints((rms_val * (m_hat_full @ W_T.T)).float(), mode="int8")
                cls_logits_hat = dequantize_fingerprints(cl_pk)

        if residual_mode == "class_residual":
            if not is_pre_pca:
                c_sum = torch.zeros(K_cls, r, dtype=torch.float64)
                c_cnt = torch.zeros(K_cls, dtype=torch.long)
                for s0 in range(0, N, chunk_n):
                    s1 = min(N, s0 + chunk_n)
                    dc = feats[s0:s1].reshape(-1, C_T).float() - mean
                    uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                    phi_c = uc @ R
                    yc = states_all[s0 * M : s1 * M]
                    c_sum.index_add_(0, yc, phi_c.double())
                    c_cnt.index_add_(0, yc, torch.ones_like(yc))
                m_c = (c_sum / c_cnt.clamp(min=1).unsqueeze(1).double()).float()
                centroids_pack = quantize_fingerprints(m_c, mode="int8")
                m_hat = dequantize_fingerprints(centroids_pack)
                extra_artifacts["class_centroids"] = centroids_pack
            else:
                assert m_hat_full is not None
                m_hat = m_hat_full @ R

            # Pass A: compute fixed global/residual scales and routing mask
            fb_mask_all = torch.zeros(total_rows, dtype=torch.bool) if residual_fallback in ("argmax", "norm", "min_kl") else None
            res_sq_sum, res_cnt = 0.0, 0
            fb_sq_sum, fb_cnt = 0.0, 0
            glob_sq_sum = 0.0
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                dc = feats[s0:s1].reshape(-1, C_T).float() - mean
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                phi_c = uc @ R_global
                yc = states_all[s0 * M : s1 * M]
                e_c = ((uc - m_hat_full[yc]) @ R) if is_pre_pca else ((uc @ R) - m_hat[yc])
                glob_sq_sum += float(phi_c.pow(2).sum().item())
                if residual_fallback in ("argmax", "norm") and fb_mask_all is not None:
                    if residual_fallback == "argmax":
                        assert argmax_all is not None
                        fb_c = yc != argmax_all[s0:s1].reshape(-1).long()
                    elif is_pre_pca:
                        assert m_hat_full is not None
                        fb_c = (uc - m_hat_full[yc]).pow(2).sum(dim=1) > uc.pow(2).sum(dim=1)
                    else:
                        fb_c = e_c.pow(2).sum(dim=1) > phi_c.pow(2).sum(dim=1)
                    fb_mask_all[s0 * M : s1 * M] = fb_c
                    if (~fb_c).any():
                        res_sq_sum += float(e_c[~fb_c].pow(2).sum().item())
                        res_cnt += int((~fb_c).sum().item())
                    if fb_c.any():
                        fb_sq_sum += float(phi_c[fb_c].pow(2).sum().item())
                        fb_cnt += int(fb_c.sum().item())
                else:
                    res_sq_sum += float(e_c.pow(2).sum().item())
                    res_cnt += len(e_c)

            sigma_r = max(math.sqrt(res_sq_sum / float(max(1, res_cnt * r))), 1e-8)
            sigma_g = (
                max(math.sqrt(fb_sq_sum / float(fb_cnt * r)), 1e-8)
                if (residual_fallback in ("argmax", "norm") and fb_cnt >= 64)
                else max(math.sqrt(glob_sq_sum / float(max(1, total_rows * r))), 1e-8)
            )
            lut_cpu = torch.tensor(LLOYD_2BIT_LEVELS, dtype=torch.float32)
            ml_1 = mean_lg_f.float().unsqueeze(0)

            # Pass B: streaming fixed-scale packing (and exact chunked min_kl selection with 0 dominance violations!)
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                f_flat = feats[s0:s1].reshape(-1, C_T).float()
                dc = f_flat - mean
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                phi_c = uc @ R_global
                yc = states_all[s0 * M : s1 * M]
                e_c = ((uc - m_hat_full[yc]) @ R) if is_pre_pca else ((uc @ R) - m_hat[yc])
                pk_r = _pack_2bit_lloyd_nd(e_c, sigma_r)
                if fb_mask_all is not None:
                    pk_g = _pack_2bit_lloyd_nd(phi_c, sigma_g)
                    if residual_fallback == "min_kl":
                        assert W_proj_hat is not None and W_proj_global_hat is not None
                        # Exact fixed-scale dequantization for both candidates -> pointwise optimal min-KL bit!
                        codes_r = ((pk_r.unsqueeze(-1) >> _TWO_BIT_SHIFTS) & 3).reshape(len(e_c), -1)[:, :r].long()
                        codes_g = ((pk_g.unsqueeze(-1) >> _TWO_BIT_SHIFTS) & 3).reshape(len(e_c), -1)[:, :r].long()
                        vr = lut_cpu[codes_r] * sigma_r
                        vg = lut_cpu[codes_g] * sigma_g
                        if is_pre_pca:
                            assert cls_logits_hat is not None
                            lr_c = ml_1 + cls_logits_hat[yc] + vr @ W_proj_hat.T
                            lg_c = ml_1 + vg @ W_proj_global_hat.T
                        else:
                            lr_c = (m_hat[yc] + vr) @ W_proj_hat.T + ml_1
                            lg_c = vg @ W_proj_global_hat.T + ml_1
                        true_lg = f_flat @ W_T.T + b_T.unsqueeze(0)
                        pt_c = F.softmax(logit_standardize(true_lg) / 2.0, dim=1)
                        kl_r_c = (pt_c * (pt_c.clamp(min=1e-12).log() - F.log_softmax(logit_standardize(lr_c) / 2.0, dim=1))).sum(dim=1)
                        kl_g_c = (pt_c * (pt_c.clamp(min=1e-12).log() - F.log_softmax(logit_standardize(lg_c) / 2.0, dim=1))).sum(dim=1)
                        fb_c = kl_g_c < kl_r_c
                        fb_mask_all[s0 * M : s1 * M] = fb_c
                    else:
                        fb_c = fb_mask_all[s0 * M : s1 * M]
                    pk_c = torch.where(fb_c.unsqueeze(1), pk_g, pk_r)
                else:
                    pk_c = pk_r
                packed[s0:s1] = pk_c.reshape(s1 - s0, M, row_b) if is_3d else pk_c

            if fb_mask_all is not None:
                extra_artifacts["fallback_bits"] = torch.from_numpy(np.packbits(fb_mask_all.numpy().astype(np.uint8)))
                extra_artifacts["fallback_sigma_g"] = torch.tensor([sigma_g], dtype=torch.float32)
                extra_artifacts["fallback_rate"] = round(float(fb_mask_all.float().mean().item()), 4)
            extra_artifacts["sigma"] = torch.tensor([sigma_r], dtype=torch.float32)
        else:
            glob_sq_sum = 0.0
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                dc = feats[s0:s1].reshape(-1, C_T).float() - mean
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                glob_sq_sum += float((uc @ R).pow(2).sum().item())
            sigma_g = max(math.sqrt(glob_sq_sum / float(max(1, total_rows * r))), 1e-8)
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n)
                dc = feats[s0:s1].reshape(-1, C_T).float() - mean
                uc = (dc / rms_val) if use_center_std else F.normalize(dc, p=2, dim=1)
                pk_c = _pack_2bit_lloyd_nd(uc @ R, sigma_g)
                packed[s0:s1] = pk_c.reshape(s1 - s0, M, row_b) if is_3d else pk_c
            extra_artifacts["sigma"] = torch.tensor([sigma_g], dtype=torch.float32)

        payload_bytes = int(packed.numel() * packed.element_size()) + 4 + compute_pack_bytes(extra_artifacts)

    blob = {
        "packed_bits": packed,
        "quant_mode": quant_mode,
        "residual_mode": residual_mode,
        "residual_pca_mode": residual_pca_mode,
        "residual_fallback": residual_fallback,
        "feat_norm_mode": "center_std" if use_center_std else "center_l2",
        "shape": (N, num_crops, r) if is_3d else (N, r),
        "num_samples": expected_n,
        "samples_sha1": expected_sha1,
        "img_size": img_size,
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


def _teacher_and_digest(teacher_model: nn.Module | None) -> tuple[nn.Module, str]:
    teacher = (
        torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        if teacher_model is None else teacher_model
    ).eval()
    h = hashlib.sha1()
    for name, v in sorted(teacher.state_dict().items()):
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return teacher, h.hexdigest()


@torch.no_grad()
def extract_teacher_features(
    data_dir: str,
    work_dir: str,
    crop_mode: str = "center_1view",
    num_crops: int = 4,
    crop_seed: int = 2026,
    batch_size: int = 256,
    num_workers: int = 8,
    subset_indices: list[int] | None = None,
    tag: str = "imagenet",
    img_size: int = 224,
    teacher_model: nn.Module | None = None,
) -> str:
    """One teacher pass over the training set. FP16 penultimate features, labels and the classifier.

    Every logit table is built from this file, so the teacher runs once per view setting. The file is also the
    artifact of ``exact_logits``: features times classifier give the teacher logits up to FP16 rounding.
    """
    os.makedirs(work_dir, exist_ok=True)
    train_root = os.path.join(data_dir, "train")
    n, sha1 = compute_dataset_samples_sha1(train_root, subset_indices=subset_indices)
    teacher, digest = _teacher_and_digest(teacher_model)
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    out_path = os.path.join(work_dir, f"{tag}_resnet34_features_{suffix}_cs{crop_seed}.pt")
    want = {"num_samples": n, "samples_sha1": sha1, "img_size": img_size, "teacher_sha1": digest}
    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        bad = {k: (sk.get(k), v) for k, v in want.items() if sk.get(k) != v}
        if bad:
            raise RuntimeError(f"{out_path} was built for other data or another teacher: {sorted(bad)}. Remove or rename it.")
        return out_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if crop_mode == "center_1view":
        ds: Dataset = IndexedImageFolder(train_root, transform=_eval_transform(img_size), subset_indices=subset_indices)
        eff_bs = batch_size
    else:
        ds = MultiViewExtractImageFolder(train_root, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed, size=img_size, subset_indices=subset_indices)
        eff_bs = max(16, batch_size // (5 if crop_mode == "multiview_5avg" else num_crops))
    loader = _make_loader(ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    teacher = teacher.to(device)
    M = num_crops if crop_mode == "fkd_kcrop" else 1
    d = teacher.fc.weight.shape[1]
    feats, y = torch.empty((n * M, d), dtype=torch.float16), torch.empty(n, dtype=torch.long)
    t0 = time.time()
    for step, batch in enumerate(loader):
        imgs, y_b, idx = batch[0], batch[1], batch[2].long()
        y[idx] = y_b.long()
        if imgs.ndim == 5:
            B, V = imgs.shape[:2]
            _, f = _extract_penultimate(teacher, imgs.flatten(0, 1).to(device, non_blocking=True))
            f = f.float().reshape(B, V, d)
            if M == 1:
                feats[idx] = f.mean(1).half().cpu()
            else:
                feats[(idx.unsqueeze(1) * M + torch.arange(M)).reshape(-1)] = f.reshape(-1, d).half().cpu()
        else:
            _, f = _extract_penultimate(teacher, imgs.to(device, non_blocking=True))
            feats[idx] = f.half().cpu()
        if step % 500 == 0:
            print(f"[Teacher features] {min((step + 1) * eff_bs, n):,}/{n:,} ({time.time() - t0:.0f}s)", flush=True)
    W, bias = teacher.fc.weight.detach().float().cpu(), teacher.fc.bias.detach().float().cpu()
    _atomic_torch_save({
        **want, "codec": "features", "feats": feats, "labels": y, "W": W, "bias": bias, "crop_mode": crop_mode, "num_crops": M,
        "crop_seed": crop_seed, "payload_bytes": compute_pack_bytes({"feats": feats, "W": W, "bias": bias}),
    }, out_path)
    print(f"[Extract DONE] {out_path} (teacher features, {time.time() - t0:.0f}s)", flush=True)
    return out_path


def _load_teacher_features(label_remap: dict[int, int] | None = None, **kw: Any) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """The cache, and labels, classifier and bias restricted to the active classes."""
    fc = torch.load(extract_teacher_features(**kw), map_location="cpu", weights_only=False)
    y, W, bias = fc["labels"], fc["W"], fc["bias"]
    if label_remap is not None:
        y = torch.tensor([label_remap[int(v)] for v in y])
        if len(label_remap) < W.shape[0]:
            inv = {new: old for old, new in label_remap.items()}
            sel = torch.tensor([inv[c] for c in range(len(label_remap))])
            W, bias = W[sel], bias[sel]
    return fc, y, W, bias


@torch.no_grad()
def extract_added_error_targets(
    data_dir: str, work_dir: str, method: str, r: int = 16, crop_mode: str = "center_1view", seed: int = 42,
    tag: str = "imagenet", num_classes: int = 1000, label_remap: dict[int, int] | None = None, match_rows: int = 50_000, **kw: Any,
) -> str:
    """Exact logits plus the class-mean error of ``alloc_logits`` in Z-scored logits, with equal or random signs.

    Signs are drawn from ``seed`` per stored view and balanced within every class. The random-sign error is scaled so that its Z-KL
    on ``match_rows`` random rows equals that of the same-sign error, as in the CIFAR-100 experiment.
    """
    from scripts.shared_error import random_signs

    assert method in ("shared_error_logits", "random_sign_logits")
    common = dict(data_dir=data_dir, work_dir=work_dir, crop_mode=crop_mode, tag=tag, label_remap=label_remap, **kw)
    table = torch.load(extract_imagenet_vq_logits(method="alloc_logits", stages=max(1, r // 4), seed=seed, num_classes=num_classes, **common), map_location="cpu", weights_only=False)
    out_path = os.path.join(work_dir, f"{tag}_resnet34_{method}_r{r}_{table['crop_mode']}_cs{table['crop_seed']}_seed{seed}.pt")
    fc, y, W, bias = _load_teacher_features(**common)
    same = ("num_samples", "samples_sha1", "img_size", "teacher_sha1")
    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if all(sk.get(k) == fc[k] for k in same):
            return out_path
        raise RuntimeError(f"{out_path} does not match the data or the teacher. Remove or rename the stale file.")
    M = fc["num_crops"]
    y = y.repeat_interleave(M)  # one row per stored view
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rt, W, bias, rows = _prepare_vq_logit_runtime(table["pack"], device), W.to(device), bias.to(device), len(y)
    err = torch.zeros(num_classes, num_classes, dtype=torch.float64, device=device)

    def exact(i: torch.Tensor) -> torch.Tensor:
        return logit_standardize(fc["feats"][i].to(device).float() @ W.T + bias)

    for s0 in range(0, rows, 16384):
        i = torch.arange(s0, min(rows, s0 + 16384))
        err.index_add_(0, y[i].to(device), (logit_standardize(_unpack_batch_vq_logits(rt, i // M, y[i], device, i % M)) - exact(i)).double())
    b = (err / torch.bincount(y, minlength=num_classes).clamp(min=1).to(device)[:, None]).float()
    signs, gain = torch.ones(rows), 1.0
    pick = torch.randperm(rows, generator=torch.Generator().manual_seed(seed))[:match_rows]

    def zkl(sign: torch.Tensor, g: float) -> float:
        total = 0.0
        for j in pick.split(8192):
            z = exact(j)
            p, q = (torch.log_softmax(logit_standardize(v) / 2.0, 1) for v in (z, z + g * sign[j].to(device)[:, None] * b[y[j].to(device)]))
            total += float((p.exp() * (p - q)).sum())
        return 4.0 * total / len(pick)

    goal = zkl(signs, 1.0)
    if method == "random_sign_logits":
        signs = random_signs(y, seed)
        lo, hi = 0.25, 4.0
        for _ in range(16):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if zkl(signs, mid) < goal else (lo, mid)
        gain = (lo + hi) / 2
    hits = float(np.mean([float((exact(j).argmax(1) == (exact(j) + gain * signs[j].to(device)[:, None] * b[y[j].to(device)]).argmax(1)).float().mean()) for j in pick.split(8192)]))
    stats = {"zkl": zkl(signs, gain), "zkl_same_sign": goal, "gain": gain, "top1_agreement": hits}
    print(f"[Extract DONE] {out_path} {stats}", flush=True)
    _atomic_torch_save({
        **{k: fc[k] for k in same}, "codec": method, "class_error": b.cpu(), "signs": signs.to(torch.int8), "gain": gain, "stats": stats,
        "features": {k: fc[k] for k in ("feats",)}, "W": W.cpu(), "bias": bias.cpu(), "crop_mode": fc["crop_mode"], "num_crops": M,
        "crop_seed": fc["crop_seed"], "payload_bytes": fc["payload_bytes"],
    }, out_path)
    return out_path


def _prepare_exact_logit_runtime(sk: dict[str, Any], device: torch.device, label_remap: dict[int, int] | None = None) -> dict[str, Any]:
    W, bias = sk["W"], sk["bias"]
    if label_remap is not None and len(label_remap) < W.shape[0]:
        inv = {new: old for old, new in label_remap.items()}
        sel = torch.tensor([inv[c] for c in range(len(label_remap))])
        W, bias = W[sel], bias[sel]
    rt = {"feats": (sk["features"]["feats"] if "features" in sk else sk["feats"]).to(device), "W": W.to(device), "bias": bias.to(device), "num_crops": int(sk["num_crops"])}
    if "class_error" in sk:
        rt.update(class_error=sk["class_error"].to(device), signs=sk["signs"].to(device), gain=float(sk["gain"]))
    return rt


def _unpack_batch_exact_logits(
    rt: dict[str, Any], idx: torch.Tensor, labels: torch.Tensor, device: torch.device, crop_k: torch.Tensor | None = None,
) -> torch.Tensor:
    row = idx.to(device).long()
    if rt["num_crops"] > 1:
        assert crop_k is not None, "crop_k required for multi-crop tables"
        row = row * rt["num_crops"] + crop_k.to(device).long()
    out = rt["feats"][row].float() @ rt["W"].T + rt["bias"]
    if "class_error" in rt:
        out = logit_standardize(out) + rt["gain"] * rt["signs"][row].float()[:, None] * rt["class_error"][labels.to(device).long()]
    return out


@torch.no_grad()
def check_stored_tables(work_dir: str, tag: str = "imagenet", n_rows: int = 50_000, seed: int = 0) -> dict[str, Any]:
    """Z-KL, shared Z-KL and top-1 agreement of every logit table in ``work_dir``, decoded as in training.

    The diagnosis measures codes in their ideal form. This stage measures the packed tables that students read,
    on random training rows. It needs the feature cache of the same view and trains nothing.
    """
    import glob

    from scripts.shared_error import error_split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: dict[str, Any] = {}
    paths = sorted(glob.glob(os.path.join(work_dir, f"{tag}_resnet34_*.pt")))
    for ref in (p for p in paths if "_resnet34_features_" in p):
        fc = torch.load(ref, map_location="cpu", weights_only=False)
        rt0, M, n = _prepare_exact_logit_runtime(fc, device), int(fc["num_crops"]), int(fc["num_samples"])
        g = torch.Generator().manual_seed(seed)
        i = torch.randperm(n, generator=g)[:n_rows]
        ck, y = torch.randint(0, M, (len(i),), generator=g), fc["labels"][i]
        truth = _unpack_batch_exact_logits(rt0, i, y, device, ck).cpu()
        _, yc = torch.unique(y, return_inverse=True)  # classes without a sampled row have no class average
        for path in paths:
            if path == ref:
                continue
            sk = torch.load(path, map_location="cpu", weights_only=False)
            if any(sk.get(k) != fc.get(k) for k in ("samples_sha1", "crop_mode", "num_crops", "crop_seed", "teacher_sha1")):
                continue
            codec, parts = str(sk.get("codec", "")), []
            for s0 in range(0, len(i), 8192):
                a = (i[s0 : s0 + 8192], y[s0 : s0 + 8192])
                if codec in VQ_LOGIT_METHODS:
                    parts.append(_unpack_batch_vq_logits(_prepare_vq_logit_runtime(sk["pack"], device), *a, device, ck[s0 : s0 + 8192]).cpu())
                elif codec == "sparse_topk":
                    parts.append(_unpack_batch_sparse_logits(sk["pack"], a[0], device, ck[s0 : s0 + 8192]).cpu())
                elif codec in EXACT_LOGIT_METHODS:
                    parts.append(_unpack_batch_exact_logits(_prepare_exact_logit_runtime(sk, device), *a, device, ck[s0 : s0 + 8192]).cpu())
            if parts:
                e = error_split(truth, torch.cat(parts), yc)
                e.pop("true_class_prob")
                out[os.path.basename(path)] = {**e, "payload_bytes": int(sk["payload_bytes"]), "rows": len(i)}
                print(f"  {os.path.basename(path):70s} Z-KL {e['zkl']:.4f} | shared {e['zkl_shared']:.4f} | top-1 agreement {e['top1_agreement']:.3f} | {format_bytes(int(sk['payload_bytes']))}", flush=True)
    with open(os.path.join(work_dir, "stored_table_errors.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


@torch.no_grad()
def _sparse_table_from_features(out_path: str, top_m: int, repaired: bool, num_classes: int, label_remap: dict[int, int] | None, **kw: Any) -> str:
    """Top-k INT8 logits with a flat tail at the mean omitted logit, optionally with one INT8 row per stored top class."""
    fc, _, W, bias = _load_teacher_features(label_remap=label_remap, **kw)
    k = min(int(top_m), num_classes)
    want = {**{a: fc[a] for a in ("num_samples", "samples_sha1", "img_size", "teacher_sha1", "crop_seed")}, "top_m": k, "repaired": repaired, "num_classes": num_classes}
    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if all(sk.get(a) == v for a, v in want.items()):
            return out_path
        raise RuntimeError(f"{out_path} does not match the data, the teacher or the options. Remove or rename the stale file.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W, bias, rows, parts = W.to(device), bias.to(device), len(fc["feats"]), []
    err_sum, err_n = torch.zeros(num_classes, num_classes, dtype=torch.float64), torch.zeros(num_classes, dtype=torch.float64)
    for s0 in range(0, rows, 8192):
        lg = (fc["feats"][s0 : s0 + 8192].to(device).float() @ W.T + bias).cpu()
        pk = pack_sparse_topk(lg, top_m=k, quant="int8")
        parts.append(pk)
        if repaired:
            top = pk["indices"][:, 0].long()  # torch.topk sorts, so the first index is the top class
            err_sum.index_add_(0, top, (lg - unpack_sparse_topk(pk)).double())
            err_n.index_add_(0, top, torch.ones(len(top), dtype=torch.float64))
    pack: dict[str, Any] = {"mode": "sparse_int8", **{a: torch.cat([q[a] for q in parts]) for a in ("indices", "values", "vmin", "span")}, "shape": (rows, num_classes), "num_crops": fc["num_crops"]}
    if repaired:
        pack["class_logits"] = quantize_fingerprints((err_sum / err_n.clamp(min=1)[:, None]).float(), mode="int8")
    payload = compute_pack_bytes({a: v for a, v in pack.items() if a != "num_crops"})
    _atomic_torch_save({**want, "codec": "sparse_topk", "pack": pack, "crop_mode": fc["crop_mode"], "num_crops": fc["num_crops"], "payload_bytes": payload}, out_path)
    print(f"[Extract DONE] {out_path} (top-{k}{', repaired' if repaired else ''}, {format_bytes(payload)})", flush=True)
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
    repaired: bool = False,
) -> str:
    """Extract packed mixed-bit class-residual logits or sparse top-k logits for fair ImageNet comparison.

    ``repaired`` adds one INT8 row of mean logit error per stored top class to a top-k table. It uses no label.
    """
    assert codec in ("mixed_bit", "sparse_topk")
    assert not repaired or codec == "sparse_topk"
    os.makedirs(work_dir, exist_ok=True)
    train_root = os.path.join(data_dir, "train")
    expected_n, expected_sha1 = compute_dataset_samples_sha1(train_root, subset_indices=subset_indices)
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    cs_s = f"_cs{crop_seed}" if crop_seed != 2026 else ""
    cfg_tag = f"b{target_total_bytes}" if codec == "mixed_bit" else f"k{top_m}{'_repaired' if repaired else ''}"
    out_path = os.path.join(work_dir, f"{tag}_resnet34_{codec}_{cfg_tag}_{suffix}{cs_s}.pt")
    if os.path.exists(out_path) and codec == "mixed_bit":
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if (
            sk.get("num_samples") == expected_n
            and sk.get("samples_sha1") == expected_sha1
            and int(sk.get("crop_seed", crop_seed)) == int(crop_seed)
            and int(sk.get("target_total_bytes", target_total_bytes)) == int(target_total_bytes)
        ):
            return out_path

    if codec == "sparse_topk":
        return _sparse_table_from_features(
            out_path, top_m, repaired, num_classes, label_remap, data_dir=data_dir, work_dir=work_dir, crop_mode=crop_mode, num_crops=num_crops,
            crop_seed=crop_seed, batch_size=batch_size, num_workers=num_workers, subset_indices=subset_indices, tag=tag, img_size=img_size, teacher_model=teacher_model,
        )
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
    total_rows = N * M

    # Slice teacher logits when running reduced-class pilots (label_remap maps orig_cls -> [0..num_classes-1])
    active_cls_idx: torch.Tensor | None = None
    if label_remap is not None:
        inv_map = {new_c: orig_c for orig_c, new_c in label_remap.items()}
        active_cls_idx = torch.tensor([inv_map[i] for i in range(num_classes)], dtype=torch.long)

    # Store FP16 logits (2x lower RAM than FP32) and guard against full-ImageNet host OOM
    logits_fp16 = torch.empty((N, M, num_classes) if is_3d else (N, num_classes), dtype=torch.float16)
    labels_all = torch.empty(N, dtype=torch.long)
    for batch in loader:
        if crop_mode == "center_1view":
            imgs, y_b, idx, _ = batch
            labels_all[idx] = y_b.long()
            lg, _ = _extract_penultimate(teacher, imgs.to(device, non_blocking=True))
            lg_c = lg.float().cpu()
            if active_cls_idx is not None and lg_c.shape[-1] > num_classes:
                lg_c = lg_c[:, active_cls_idx]
            logits_fp16[idx] = lg_c.half()
        else:
            views, y_b, idx = batch
            if label_remap is not None:
                y_b = torch.tensor([label_remap[int(v)] for v in y_b], dtype=torch.long)
            labels_all[idx] = y_b.long()
            B, V, C, H, W = views.shape
            lg, _ = _extract_penultimate(teacher, views.reshape(B * V, C, H, W).to(device, non_blocking=True))
            lg = lg.float().reshape(B, V, -1).cpu()
            if active_cls_idx is not None and lg.shape[-1] > num_classes:
                lg = lg[:, :, active_cls_idx]
            logits_fp16[idx] = (lg if is_3d else lg.mean(dim=1)).half()
    flat_logits = logits_fp16.reshape(-1, num_classes)
    flat_labels = labels_all.unsqueeze(1).expand(N, M).reshape(-1) if is_3d else labels_all
    budget = target_total_bytes if target_total_bytes > 0 else int(flat_logits.shape[0] * 32 + num_classes * (num_classes + 2) + 4096)
    pack = _pack_mixed_bit_residual_streaming(flat_logits, flat_labels, target_total_bytes=budget, num_classes=num_classes, chunk_n=4096)
    pack["num_crops"] = M

    if teacher_model is None:
        del teacher

    payload_bytes = compute_pack_bytes(pack)
    _atomic_torch_save({
        "codec": codec,
        "pack": pack,
        "num_samples": expected_n,
        "samples_sha1": expected_sha1,
        "crop_mode": crop_mode,
        "num_crops": M,
        "crop_seed": crop_seed,
        "top_m": top_m,
        "target_total_bytes": target_total_bytes,
        "payload_bytes": payload_bytes,
    }, out_path)
    return out_path


@torch.no_grad()
def extract_imagenet_vq_logits(
    data_dir: str,
    work_dir: str,
    method: str,
    stages: int = 4,
    crop_mode: str = "center_1view",
    num_crops: int = 4,
    crop_seed: int = 2026,
    batch_size: int = 256,
    num_workers: int = 8,
    seed: int = 42,
    subset_indices: list[int] | None = None,
    tag: str = "imagenet",
    img_size: int = 224,
    num_classes: int = 1000,
    label_remap: dict[int, int] | None = None,
    teacher_model: nn.Module | None = None,
    fit_rows: int = 200_000,
) -> str:
    """Additive logit targets: residual VQ with or without the label, allocated scalar codes, or class means alone.

    Codebooks are fitted on teacher features. Only their INT8 logit contributions are stored, so the
    table holds ``stages`` bytes per row plus shared tables. Class means use every row; codebooks use at
    most ``fit_rows`` random rows.
    """
    from scripts.verify_label_value import kmeans, pca

    assert method in VQ_LOGIT_METHODS
    os.makedirs(work_dir, exist_ok=True)
    if method == "rvq_wide_logits":  # fail before the teacher pass, not after it
        _wide_stage_bits(stages, num_classes)
        if stages > 7:
            raise ValueError("rvq_wide_logits packs at most 7 bytes per row. Use --r 28 or less.")
    fc, y, W, bias = _load_teacher_features(
        label_remap=label_remap, data_dir=data_dir, work_dir=work_dir, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
        batch_size=batch_size, num_workers=num_workers, subset_indices=subset_indices, tag=tag, img_size=img_size, teacher_model=teacher_model,
    )
    n, M, feats = fc["num_samples"], fc["num_crops"], fc["feats"]
    suffix = f"fkd{num_crops}" if crop_mode == "fkd_kcrop" else crop_mode
    st_s = "" if method == "class_mean_logits" else f"_s{stages}"
    out_path = os.path.join(work_dir, f"{tag}_resnet34_{method}{st_s}_{suffix}_cs{crop_seed}_seed{seed}.pt")
    want = {**{k: fc[k] for k in ("num_samples", "samples_sha1", "img_size", "teacher_sha1")}, "fit_rows": fit_rows, "num_classes": num_classes}
    if os.path.exists(out_path):
        sk = torch.load(out_path, map_location="cpu", weights_only=False)
        if all(sk.get(k) == v for k, v in want.items()):
            return out_path
        raise RuntimeError(f"{out_path} does not match the data, the teacher or the options. Remove or rename the stale file.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W, bias = W.to(device), bias.to(device)
    d = W.shape[1]
    rows, chunk = n * M, 16384
    y_rows = y.repeat_interleave(M)
    total = torch.zeros(d, dtype=torch.float64, device=device)
    for s0 in range(0, rows, chunk):
        total += feats[s0 : s0 + chunk].to(device).double().sum(0)
    mean = (total / rows).float()
    pack: dict[str, Any] = {"mean_logits": (W @ mean + bias).half().cpu(), "num_crops": M}
    centers = torch.zeros(num_classes, d, device=device)
    if method in ("rvq_class_logits", "class_mean_logits"):
        c_sum = torch.zeros(num_classes, d, dtype=torch.float64, device=device)
        for s0 in range(0, rows, chunk):
            c_sum.index_add_(0, y_rows[s0 : s0 + chunk].to(device), (feats[s0 : s0 + chunk].to(device).float() - mean).double())
        centers = (c_sum / torch.bincount(y_rows, minlength=num_classes).clamp(min=1).to(device).unsqueeze(1)).float()
        pack["class_logits"] = quantize_fingerprints((centers @ W.T).cpu(), mode="int8")
    if method != "class_mean_logits":
        gen_cpu = torch.Generator().manual_seed(seed)
        gen = torch.Generator(device=device).manual_seed(seed)

        def source(rows_idx: torch.Tensor | slice) -> torch.Tensor:
            return feats[rows_idx].to(device).float() - mean - centers[y_rows[rows_idx].to(device)]

        fit = torch.randperm(rows, generator=gen_cpu)[: min(rows, fit_rows)]
        x_fit = source(fit)
        basis = pca(x_fit, min(256, d))
        r_fit = x_fit @ basis
        words: list[torch.Tensor] = []
        bits = _wide_stage_bits(stages, num_classes) if method == "rvq_wide_logits" else [8] * stages
        if method.startswith("alloc"):
            groups = _allocated_byte_code(r_fit.pow(2).mean(0), stages)
            for group in groups:
                w, value, shift = torch.zeros(256, basis.shape[1], device=device), torch.arange(256, device=device), 0
                for i, b, lv, _ in group:
                    w[:, i] = lv.to(device)[(value >> shift) & ((1 << b) - 1)]
                    shift += b
                words.append(w)

            def encode(res: torch.Tensor) -> torch.Tensor:
                out = torch.zeros((len(res), stages), dtype=torch.long, device=device)
                for g, group in enumerate(groups):
                    shift = 0
                    for i, b, _, th in group:
                        out[:, g] |= torch.bucketize(res[:, i].contiguous(), th.to(device)) << shift
                        shift += b
                return out
        else:
            for b in bits:
                k = 1 << b
                c = kmeans(r_fit, min(k, len(r_fit)), gen)
                if len(c) < k:  # tiny smoke-test datasets only
                    c = torch.cat([c, c[:1].expand(k - len(c), -1)])
                r_fit = r_fit - c[torch.cdist(r_fit, c).argmin(1)]
                words.append(c)

            def encode(res: torch.Tensor) -> torch.Tensor:
                out = []
                for c in words:
                    out.append(torch.cdist(res, c).argmin(1))
                    res = res - c[out[-1]]
                return torch.stack(out, 1)

        pack["word_logits"] = quantize_fingerprints((torch.cat(words) @ basis.T @ W.T).cpu(), mode="int8")
        if any(b != 8 for b in bits):
            pack["stage_bits"] = torch.tensor(bits, dtype=torch.uint8)
        table = dequantize_fingerprints(pack["word_logits"], device=device)
        first = torch.tensor([sum(1 << b for b in bits[:st]) for st in range(len(bits))], device=device)
        codes = torch.empty((rows, stages), dtype=torch.uint8)
        err = torch.zeros(num_classes, W.shape[0], dtype=torch.float64, device=device)
        for s0 in range(0, rows, chunk):
            x = source(slice(s0, s0 + chunk))
            index = encode(x @ basis)
            codes[s0 : s0 + chunk] = _pack_stage_indices(index, bits).cpu()
            if method == "alloc_repaired_logits":
                err.index_add_(0, y_rows[s0 : s0 + chunk].to(device), (x @ W.T - table[index + first].sum(1)).double())
        pack["codes"] = codes
        if method == "alloc_repaired_logits":
            count = torch.bincount(y_rows, minlength=num_classes).clamp(min=1).to(device).unsqueeze(1)
            pack["class_logits"] = quantize_fingerprints((err / count).float().cpu(), mode="int8")
    payload = compute_pack_bytes({k: v for k, v in pack.items() if k != "num_crops"})
    _atomic_torch_save({
        **want, "codec": method, "pack": pack, "crop_mode": crop_mode, "num_crops": M,
        "crop_seed": crop_seed, "stages": 0 if method == "class_mean_logits" else stages, "payload_bytes": payload,
    }, out_path)
    print(f"[Extract DONE] {out_path} ({method}, {format_bytes(payload)})", flush=True)
    return out_path


def _resolve_or_extract_artifact(
    method: str,
    data_dir: str,
    work_dir: str,
    r: int,
    crop_mode: str,
    num_crops: int,
    crop_seed: int = 2026,
    quant_mode: str = "1bit",
    residual_mode: str = "none",
    residual_pca_mode: str = "post_pca",
    residual_fallback: str = "none",
    top_m: int = 9,
    target_total_bytes: int = 0,
    batch_size: int = 256,
    num_workers: int = 4,
    seed: int = 42,
    subset_indices: list[int] | None = None,
    tag: str = "imagenet",
    img_size: int = 224,
    num_classes: int = 1000,
    label_remap: dict[int, int] | None = None,
    teacher_model: nn.Module | None = None,
) -> str | None:
    """Single unified method-to-artifact resolver used by extract, train, both, pilot, and suite."""
    if method in ("baseline", "baseline_fkd", "sp_online", "kd_online", "zkd_online"):
        return None
    if method in ("simhash", "simhash_bussgang"):
        return extract_imagenet_sketches(
            data_dir, work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, seed=seed, subset_indices=subset_indices,
            tag=tag, img_size=img_size, teacher_model=teacher_model,
            quant_mode="1bit", residual_mode="none", residual_fallback="none",
            save_classifier_readout=False, num_classes=num_classes, label_remap=label_remap,
        )
    if method == "dual_2bit_global":
        return extract_imagenet_sketches(
            data_dir, work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, seed=seed, subset_indices=subset_indices,
            tag=tag, img_size=img_size, teacher_model=teacher_model,
            quant_mode="2bit_lloyd", residual_mode="none", residual_fallback="none",
            save_classifier_readout=False, num_classes=num_classes, label_remap=label_remap,
        )
    if method == "global_readout_zkd":
        return extract_imagenet_sketches(
            data_dir, work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, seed=seed, subset_indices=subset_indices,
            tag=tag, img_size=img_size, teacher_model=teacher_model,
            quant_mode="2bit_lloyd", residual_mode="none", residual_pca_mode="post_pca",
            residual_fallback="none", save_classifier_readout=True,
            num_classes=num_classes, label_remap=label_remap,
        )
    if method in ("residual_readout_zkd", "residual_readout_dkd", "residual_unified_zkd", "residual_unified_dkd"):
        if residual_mode == "none":
            raise ValueError(
                f"Method '{method}' requires residual_mode='class_residual' (use 'global_readout_zkd' for global 2-bit)."
            )
        return extract_imagenet_sketches(
            data_dir, work_dir, r=r, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, seed=seed, subset_indices=subset_indices,
            tag=tag, img_size=img_size, teacher_model=teacher_model,
            quant_mode="2bit_lloyd", residual_mode="class_residual", residual_pca_mode=residual_pca_mode,
            residual_fallback=residual_fallback, save_classifier_readout=True,
            num_classes=num_classes, label_remap=label_remap,
        )
    if method == "mixed_bit_logits":
        return extract_imagenet_logit_baseline(
            data_dir, work_dir, codec="mixed_bit", target_total_bytes=target_total_bytes,
            crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, subset_indices=subset_indices,
            tag=tag, img_size=img_size, num_classes=num_classes, label_remap=label_remap,
            teacher_model=teacher_model,
        )
    if method in SPARSE_LOGIT_METHODS:
        return extract_imagenet_logit_baseline(
            data_dir, work_dir, codec="sparse_topk", top_m=top_m, repaired=(method == "sparse_topk_repaired_logits"),
            crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, subset_indices=subset_indices,
            tag=tag, img_size=img_size, num_classes=num_classes, label_remap=label_remap,
            teacher_model=teacher_model,
        )
    if method in EXACT_LOGIT_METHODS:
        kw = dict(
            data_dir=data_dir, work_dir=work_dir, crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed, batch_size=batch_size,
            num_workers=num_workers, subset_indices=subset_indices, tag=tag, img_size=img_size, teacher_model=teacher_model,
        )
        if method == "exact_logits":
            return extract_teacher_features(**kw)
        return extract_added_error_targets(method=method, r=r, seed=seed, num_classes=num_classes, label_remap=label_remap, **kw)
    if method in VQ_LOGIT_METHODS:
        # r // 4 one-byte stages, so the row code has the size of a 2-bit rank-r scalar code
        return extract_imagenet_vq_logits(
            data_dir, work_dir, method=method, stages=max(1, r // 4),
            crop_mode=crop_mode, num_crops=num_crops, crop_seed=crop_seed,
            batch_size=batch_size, num_workers=num_workers, seed=seed, subset_indices=subset_indices,
            tag=tag, img_size=img_size, num_classes=num_classes, label_remap=label_remap, teacher_model=teacher_model,
        )
    raise ValueError(f"Unsupported method for artifact resolution: {method}")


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
    logit_loss: str = "zkd",
    eval_val_during_train: bool = True,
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
    vq_rt: dict[str, Any] | None = None
    exact_rt: dict[str, Any] | None = None
    r, eta_r, payload_bytes = 0, 1.0, 0
    offline_feature_methods = (
        "simhash", "simhash_bussgang", "dual_2bit_global",
        "global_readout_zkd",
        "residual_readout_zkd", "residual_readout_dkd",
        "residual_unified_zkd", "residual_unified_dkd",
    )
    if method in offline_feature_methods or method in ("mixed_bit_logits", *SPARSE_LOGIT_METHODS, *VQ_LOGIT_METHODS, *EXACT_LOGIT_METHODS):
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
                "pre_pca_basis": sk["pre_pca_basis"].to(device=device, dtype=torch.float32) if "pre_pca_basis" in sk else None,
                "pre_pca_global_basis": sk["pre_pca_global_basis"].to(device=device, dtype=torch.float32) if "pre_pca_global_basis" in sk else None,
                "fallback_bits": sk["fallback_bits"].to(device) if "fallback_bits" in sk else None,
                "fallback_sigma_g": float(sk["fallback_sigma_g"].item()) if "fallback_sigma_g" in sk else 0.0,
                "state_override": (
                    _unpack_exception_index(sk, int(np.prod(sk["packed_bits"].shape[:-1])), num_classes).to(device)
                    if "exception_flags" in sk else None
                ),
                "W_proj": dequantize_fingerprints(sk["classifier_readout"]["W_proj"], device=device) if "classifier_readout" in sk else None,
                "W_proj_global": dequantize_fingerprints(sk["classifier_readout"]["W_proj_global"], device=device) if ("classifier_readout" in sk and "W_proj_global" in sk["classifier_readout"]) else None,
                "class_logits_res": dequantize_fingerprints(sk["classifier_readout"]["class_logits_res"], device=device) if ("classifier_readout" in sk and "class_logits_res" in sk["classifier_readout"]) else None,
                "mean_logits": sk["classifier_readout"]["mean_logits"].to(device=device, dtype=torch.float32).unsqueeze(0) if "classifier_readout" in sk else None,
                "residual_mode": str(sk.get("residual_mode", "none")),
                "residual_pca_mode": str(sk.get("residual_pca_mode", "post_pca")),
                "residual_fallback": str(sk.get("residual_fallback", "none")),
            }
        elif method == "mixed_bit_logits":
            mixed_rt = _prepare_mixed_bit_runtime(sk["pack"], device=device)
        elif method in SPARSE_LOGIT_METHODS:
            sparse_pack = dict(sk["pack"])
            if "class_logits" in sparse_pack:
                sparse_pack["class_rows"] = dequantize_fingerprints(sparse_pack["class_logits"], device=device)
        elif method in VQ_LOGIT_METHODS:
            vq_rt = _prepare_vq_logit_runtime(sk["pack"], device=device)
        elif method in EXACT_LOGIT_METHODS:
            exact_rt = _prepare_exact_logit_runtime(sk, device, label_remap)
    elif method in ("sp_online", "kd_online", "zkd_online"):
        if teacher_model is not None:
            teacher = teacher_model.to(device).eval()
        else:
            teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
        if device.type == "cuda":
            teacher = teacher.to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad = False
        payload_bytes = int(sum(p.numel() * p.element_size() for p in teacher.parameters()))

    use_fkd_aug = (
        (train_aug == "fkd")
        or (method == "baseline_fkd" and crop_mode == "fkd_kcrop")
        or (train_aug == "auto" and method in (offline_feature_methods + ("mixed_bit_logits",) + SPARSE_LOGIT_METHODS + VQ_LOGIT_METHODS + EXACT_LOGIT_METHODS) and crop_mode == "fkd_kcrop")
    )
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
    fkd_sampler: _EpochFKDSampler | None = None
    if isinstance(train_ds, FKDCropTrainImageFolder):
        fkd_sampler = _EpochFKDSampler(
            len(train_ds), num_crops=num_crops, crop_seed=crop_seed, shuffle=True, generator=dl_gen,
        )
        train_loader = _make_loader(
            train_ds, batch_size=eff_bs, shuffle=False, num_workers=num_workers,
            pin_memory=(device.type == "cuda"), drop_last=drop_last, sampler=fkd_sampler,
        )
    else:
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
    proj_out_dim = int(sk_runtime["pre_pca_basis"].shape[0]) if (sk_runtime is not None and sk_runtime.get("pre_pca_basis") is not None) else r
    bg_proj = BussgangProjector(512, proj_out_dim, orth_param=orth_p).to(device) if needs_proj else None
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

    artifact_id = os.path.basename(sketch_path) if sketch_path else "none"
    run_cfg = {
        "method": method,
        "artifact": artifact_id,
        "crop_mode": crop_mode if method in (offline_feature_methods + ("mixed_bit_logits",) + SPARSE_LOGIT_METHODS + VQ_LOGIT_METHODS + EXACT_LOGIT_METHODS) else ("fkd_kcrop" if use_fkd_aug else "standard_rrc"),
        "train_aug": "fkd" if use_fkd_aug else "standard",
        "num_crops": num_crops if use_fkd_aug else 1,
        "crop_seed": crop_seed if use_fkd_aug else 0,
        "r": r,
        "residual_mode": sk_runtime.get("residual_mode", "none") if sk_runtime is not None else "none",
        "residual_pca_mode": sk_runtime.get("residual_pca_mode", "post_pca") if sk_runtime is not None else "post_pca",
        "residual_fallback": sk_runtime.get("residual_fallback", "none") if sk_runtime is not None else "none",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "tau_rel": tau_rel,
        "lam_rel": lam_rel,
        "lam_bg": lam_bg,
        "kd_alpha": kd_alpha,
        "kd_temp": kd_temp,
        "logit_loss": logit_loss,
        "precision": precision_str,
        "seed": seed,
        "train_samples_sha1": compute_dataset_samples_sha1(train_root, subset_indices=train_subset_indices)[1],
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
            if fkd_sampler is not None:
                fkd_sampler.set_epoch(ep)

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

                if method in ("baseline", "baseline_fkd"):
                    loss = ce
                elif method == "zkd_online":
                    t_logits_f = t_logits.float()
                    loss = ce + (warm * 9.0) * zkd_loss_fn(logits_f, t_logits_f, T=2.0)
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
                elif method in ("dual_2bit_global", "global_readout_zkd", "residual_readout_zkd", "residual_readout_dkd", "residual_unified_zkd", "residual_unified_dkd"):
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
                    if method in ("global_readout_zkd", "residual_readout_zkd", "residual_unified_zkd"):
                        assert t_z is not None
                        loss = loss + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                    elif method in ("residual_readout_dkd", "residual_unified_dkd"):
                        assert t_z is not None
                        loss = loss + warm * dkd_loss_fn(logits_f, t_z, targets, T=1.0, alpha=1.0, beta=2.0)
                elif method == "mixed_bit_logits":
                    assert mixed_rt is not None
                    t_z = _unpack_batch_mixed_bit_logits(mixed_rt, idx, targets, device, crop_k=crop_k)
                    if logit_loss == "dkd":
                        loss = ce + warm * dkd_loss_fn(logits_f, t_z, targets, T=1.0, alpha=1.0, beta=2.0)
                    else:
                        loss = ce + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                elif method in SPARSE_LOGIT_METHODS:
                    assert sparse_pack is not None
                    t_z = _unpack_batch_sparse_logits(sparse_pack, idx, device, crop_k=crop_k)
                    if logit_loss == "dkd":
                        loss = ce + warm * dkd_loss_fn(logits_f, t_z, targets, T=1.0, alpha=1.0, beta=2.0)
                    else:
                        loss = ce + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                elif method in VQ_LOGIT_METHODS or method in EXACT_LOGIT_METHODS:
                    if exact_rt is not None:
                        t_z = _unpack_batch_exact_logits(exact_rt, idx, targets, device, crop_k=crop_k)
                    else:
                        assert vq_rt is not None
                        t_z = _unpack_batch_vq_logits(vq_rt, idx, targets, device, crop_k=crop_k)
                    if logit_loss == "dkd":
                        loss = ce + warm * dkd_loss_fn(logits_f, t_z, targets, T=1.0, alpha=1.0, beta=2.0)
                    else:
                        loss = ce + (warm * 9.0) * zkd_loss_fn(logits_f, t_z, T=2.0)
                else:
                    raise ValueError(f"Unsupported method: {method}")

                if (step_idx == 1 or step_idx % 50 == 0 or step_idx == n_steps) and not torch.isfinite(loss):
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

            if eval_val_during_train or ep == epochs:
                top1, top5 = evaluate_imagenet(student, val_loader, device, use_bf16=use_bf16)
                final_top1, final_top5 = top1, top5
                if top1 > best_top1:
                    best_top1, best_top5 = top1, top5
            else:
                top1, top5 = final_top1, final_top5
            ep_wall_sec = time.time() - ep_t0
            ep_train_times.append(ep_train_sec)
            ep_wall_times.append(ep_wall_sec)
            completed_ep = ep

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
    save_classifier_readout: bool | None = None,
    num_classes: int = 1000,
    residual_pca_mode: str = "post_pca",
    feat_dim: int = 512,
    n_img: int = 1281167,
    exception_rate: float = 0.30,
) -> float:
    """Full-ImageNet (1,281,167 images) tensor-payload estimate in MiB matching extract_imagenet_sketches.

    Exact for every mode except ``exception``, whose size depends on the share of rows that leave
    their label's cluster; ``exception_rate`` is the planning value.
    """
    m = num_crops if crop_mode == "fkd_kcrop" else 1
    if save_classifier_readout is None:
        save_classifier_readout = (residual_mode == "class_residual")
    if quant_mode == "1bit":
        row_bytes = (r + 7) // 8
        total_b = n_img * m * row_bytes + 4
    else:
        row_bytes = (r + 3) // 4
        total_b = n_img * m * row_bytes + 8
        if residual_mode == "class_residual":
            if residual_pca_mode == "pre_pca":
                total_b += num_classes * (feat_dim + 2) + 2 * feat_dim * r
            else:
                total_b += num_classes * (r + 2)
        if save_classifier_readout:
            total_b += num_classes * (r + 4)
            if residual_mode == "class_residual" and residual_pca_mode == "pre_pca":
                total_b += num_classes * (num_classes + 2)
        if residual_fallback == "exception":
            n_rows = n_img * m
            state_bits = max(1, math.ceil(math.log2(num_classes)))
            total_b += (n_rows + 7) // 8 + (math.ceil(exception_rate * n_rows) * state_bits + 7) // 8
        elif residual_fallback != "none":
            total_b += (n_img * m + 7) // 8 + 4
            if residual_mode == "class_residual" and residual_pca_mode == "pre_pca" and r < feat_dim:
                total_b += 2 * feat_dim * r
                if save_classifier_readout:
                    total_b += num_classes * (r + 2)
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
    pilot_mode: str = "legacy_1bit",
    r_2bit: int = 124,
) -> dict[str, Any]:
    """Held-out 1,000-class train-slice pilot (supports legacy_1bit and icml_4phase codecs)."""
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
        f"\n[Pilot ({pilot_mode})] Student-held-out {len(label_remap)}-class split from train/ ONLY "
        f"({len(tr_idx):,} train / {len(va_idx):,} pilot-val; ZERO peeking at 50k val/)",
        flush=True,
    )

    if pilot_mode == "icml_4phase":
        common_4p = dict(
            data_dir=data_dir, work_dir=pilot_dir, epochs=pilot_epochs, batch_size=batch_size,
            num_workers=num_workers, lr=0.1, weight_decay=1e-4, use_bf16=use_bf16,
            allow_tf32=allow_tf32, seed=seed, local_ckpt_dir=pilot_local_ckpt,
            drive_sync_every=drive_sync_every, train_subset_indices=tr_idx,
            val_subset_indices=va_idx, val_from_train_dir=True, label_remap=label_remap,
            num_classes=len(label_remap), img_size=img_size,
        )
        phase_res: dict[str, Any] = {}
        pilot_incomplete = False

        def _run_4p(key: str, method: str, crop_m: str, r_cur: int, res_m: str = "class_residual", pca_m: str = "post_pca", fb_m: str = "none", top_m: int = 9, target_b: int = 0, **extra_kw: Any) -> dict[str, Any]:
            nonlocal pilot_incomplete
            sk = _resolve_or_extract_artifact(
                method=method, data_dir=data_dir, work_dir=pilot_dir, r=r_cur,
                crop_mode=crop_m, num_crops=num_crops, quant_mode="2bit_lloyd",
                residual_mode=res_m, residual_pca_mode=pca_m, residual_fallback=fb_m, top_m=top_m,
                target_total_bytes=target_b, batch_size=batch_size, num_workers=num_workers,
                seed=seed, subset_indices=tr_idx, tag="pilot4p", img_size=img_size,
                num_classes=len(label_remap), label_remap=label_remap, teacher_model=teacher_model,
            )
            rem = (max_hours - (time.time() - pilot_t0) / 3600.0) if max_hours is not None else None
            res = train_imagenet_student(
                sketch_path=sk, method=method, crop_mode=crop_m, num_crops=num_crops,
                max_hours=rem, run_tag=f"p4_{key}", **common_4p, **extra_kw,
            )
            phase_res[key] = res
            if not res.get("completed", False):
                pilot_incomplete = True
            return res

        def _incomplete_return() -> dict[str, Any]:
            print("[Pilot 4-Phase] Budget exhausted before completion — NOT locking config; resume to finish.", flush=True)
            return {
                "locked_from_pilot": False,
                "pilot_mode": "icml_4phase",
                "results": {k: {"final_top1": v["final_top1"], "completed": bool(v.get("completed", False))} for k, v in phase_res.items()},
            }

        # Phase 1: Crop control (CE-std, CE-FKD, Global 2-bit under feasible crop modes)
        _run_4p("ce_std", "baseline", "multiview_5avg", r_2bit, train_aug="standard")
        if pilot_incomplete:
            return _incomplete_return()
        _run_4p("ce_fkd", "baseline", "fkd_kcrop", r_2bit, train_aug="fkd")
        if pilot_incomplete:
            return _incomplete_return()
        crop_cands = [("multiview_5avg", r_2bit), ("center_1view", r_2bit)]
        fkd_r = r_2bit if _estimated_full_imagenet_sketch_mb(r_2bit, "fkd_kcrop", num_crops, "2bit_lloyd", "class_residual", "min_kl", True, residual_pca_mode="pre_pca") <= max_sketch_mb else 60
        if _estimated_full_imagenet_sketch_mb(fkd_r, "fkd_kcrop", num_crops, "2bit_lloyd", "class_residual", "min_kl", True, residual_pca_mode="pre_pca") <= max_sketch_mb:
            crop_cands.append(("fkd_kcrop", fkd_r))
        for cm, rc in crop_cands:
            _run_4p(f"glob_{cm}", "dual_2bit_global", cm, rc, res_m="none", lam_rel=5.0, lam_bg=10.0)
            if pilot_incomplete:
                return _incomplete_return()

        # Select winning crop mode by gain over matched CE control (1.0 pp tie-break favoring 1x storage)
        gain_1x = {
            cm: phase_res[f"glob_{cm}"]["final_top1"] - phase_res["ce_std"]["final_top1"]
            for cm in ("multiview_5avg", "center_1view")
        }
        best_cm = max(gain_1x.keys(), key=lambda c: gain_1x[c])
        best_r = r_2bit
        if "glob_fkd_kcrop" in phase_res:
            gain_fkd = phase_res["glob_fkd_kcrop"]["final_top1"] - phase_res["ce_fkd"]["final_top1"]
            if gain_fkd >= gain_1x[best_cm] + fkd_tiebreak_pp:
                best_cm, best_r = "fkd_kcrop", fkd_r

        # Phase 2: Codec control (Global vs Post-PCA vs Pre-PCA vs Pre-PCA+min_kl vs Pre-PCA+exception index: any can legitimately win!)
        p2_specs = [
            ("codec_glob_ro", "global_readout_zkd", "none", "post_pca", "none"),
            ("codec_post_ro", "residual_readout_zkd", "class_residual", "post_pca", "none"),
            ("codec_pre_ro", "residual_readout_zkd", "class_residual", "pre_pca", "none"),
            ("codec_pre_fb_minkl", "residual_readout_zkd", "class_residual", "pre_pca", "min_kl"),
            ("codec_pre_exception", "residual_readout_zkd", "class_residual", "pre_pca", "exception"),
        ]
        for k2, meth2, rm2, pm2, fb2 in p2_specs:
            _run_4p(k2, meth2, best_cm, best_r, res_m=rm2, pca_m=pm2, fb_m=fb2)
            if pilot_incomplete:
                return _incomplete_return()
        win_k2, win_ro_meth, win_res_m, win_pca_m, win_fb = max(p2_specs, key=lambda sp: phase_res[sp[0]]["final_top1"])
        win_bytes = int(phase_res[win_k2]["payload_bytes"])

        # Phase 3: Consumer control (Readout vs Unified under winning codec)
        uni_meth = "residual_unified_zkd" if win_res_m == "class_residual" else "dual_2bit_global"
        _run_4p("cons_unified", uni_meth, best_cm, best_r, res_m=win_res_m, pca_m=win_pca_m, fb_m=win_fb, lam_rel=5.0, lam_bg=10.0)
        if pilot_incomplete:
            return _incomplete_return()
        win_method = uni_meth if phase_res["cons_unified"]["final_top1"] >= phase_res[win_k2]["final_top1"] else win_ro_meth

        # Phase 4: Competitive controls (Mixed-Bit Logits & Sparse Top-k under matched byte cap)
        m_views = num_crops if best_cm == "fkd_kcrop" else 1
        row_cap = max(12.0, float(win_bytes) / float(len(tr_idx) * m_views))
        sp_k = max(1, int((row_cap - 4.0) // (2 if len(label_remap) <= 256 else 3)))
        _run_4p("comp_mixed", "mixed_bit_logits", best_cm, best_r, target_b=win_bytes)
        if pilot_incomplete:
            return _incomplete_return()
        _run_4p("comp_sparse", "sparse_topk_logits", best_cm, best_r, top_m=sp_k)
        if pilot_incomplete:
            return _incomplete_return()

        locked = {
            "locked_from_pilot": True,
            "pilot_mode": "icml_4phase",
            "pilot_classes": len(label_remap),
            "pilot_train_samples": len(tr_idx),
            "pilot_val_samples": len(va_idx),
            "pilot_epochs": pilot_epochs,
            "max_sketch_mb": max_sketch_mb,
            "crop_mode": best_cm,
            "num_crops": num_crops if best_cm == "fkd_kcrop" else 1,
            "r": best_r,
            "quant_mode": "2bit_lloyd",
            "residual_mode": win_res_m,
            "residual_pca_mode": win_pca_m,
            "residual_fallback": win_fb,
            "winning_method": win_method,
            "matched_pilot_bytes": win_bytes,
            "sparse_top_m": sp_k,
            "tau_rel": 0.15,
            "lam_rel": 5.0,
            "lam_bg": 10.0,
            "epochs": 100,
            "batch_size": batch_size,
            "lr": 0.1,
            "weight_decay": 1e-4,
            "precision": "bf16" if use_bf16 else ("tf32" if allow_tf32 else "fp32_strict"),
            "results": {k: {"final_top1": v["final_top1"], "payload_bytes": v["payload_bytes"]} for k, v in phase_res.items()},
        }
        lock_path = os.path.join(work_dir, "locked_imagenet_config.json")
        tmp_lock = f"{lock_path}.tmp"
        with open(tmp_lock, "w") as f:
            json.dump(locked, f, indent=2)
        os.replace(tmp_lock, lock_path)
        return locked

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

    out_path = os.path.join(work_dir, "summary_imagenet_suite.json")
    results: dict[str, Any] = {}
    keyed_results: dict[str, Any] = {}
    if os.path.exists(out_path):
        try:
            prev_suite = json.load(open(out_path))
            if isinstance(prev_suite.get("methods"), dict):
                results.update(prev_suite["methods"])
            if isinstance(prev_suite.get("runs"), dict):
                keyed_results.update(prev_suite["runs"])
        except Exception as exc:
            print(f"[Suite WARN] Could not merge existing {out_path}: {exc}", flush=True)

    # Derive exact full-dataset matched byte cap & sparse top-m from the active training set size
    n_train_full, _ = compute_dataset_samples_sha1(os.path.join(data_dir, "train"))
    suite_m = int(cfg["num_crops"]) if str(cfg["crop_mode"]) == "fkd_kcrop" else 1
    exact_suite_mb = _estimated_full_imagenet_sketch_mb(
        r=int(cfg["r"]), crop_mode=str(cfg["crop_mode"]), num_crops=int(cfg["num_crops"]),
        quant_mode=str(cfg.get("quant_mode", "2bit_lloyd")),
        residual_mode=str(cfg.get("residual_mode", "class_residual")),
        residual_fallback=str(cfg.get("residual_fallback", "none")),
        save_classifier_readout=True, num_classes=num_classes,
        residual_pca_mode=str(cfg.get("residual_pca_mode", "post_pca")),
        n_img=n_train_full,
    )
    matched_full_bytes = int(cfg.get("target_total_bytes", 0)) or int(round(exact_suite_mb * 1024.0 * 1024.0))
    row_cap_full = max(12.0, float(matched_full_bytes) / float(max(1, n_train_full * suite_m)))
    matched_sparse_k = int(cfg.get("sparse_top_m_override", 0)) or max(1, int((row_cap_full - 4.0) // (2 if num_classes <= 256 else 3)))

    for method in run_order:
        if max_hours is not None and ((time.time() - suite_t0) / 3600.0) >= max_hours:
            print(f"[Suite Budget Stop] Out of budget before starting '{method}'.", flush=True)
            break

        sk_path = _resolve_or_extract_artifact(
            method=method,
            data_dir=data_dir,
            work_dir=work_dir,
            r=int(cfg["r"]),
            crop_mode=str(cfg["crop_mode"]),
            num_crops=int(cfg["num_crops"]),
            quant_mode=str(cfg.get("quant_mode", "2bit_lloyd" if method not in ("simhash", "simhash_bussgang") else "1bit")),
            residual_mode=str(cfg.get("residual_mode", "class_residual" if "residual" in method else "none")),
            residual_pca_mode=str(cfg.get("residual_pca_mode", "post_pca")),
            residual_fallback=str(cfg.get("residual_fallback", "none")),
            top_m=matched_sparse_k,
            target_total_bytes=matched_full_bytes,
            batch_size=int(cfg["batch_size"]),
            num_workers=num_workers,
            seed=seed,
            img_size=img_size,
            num_classes=num_classes,
            teacher_model=teacher_model,
        )
        # Recompute remaining time AFTER extraction so extraction never overflows the suite budget
        rem_hours = (max_hours - (time.time() - suite_t0) / 3600.0) if max_hours is not None else None
        if rem_hours is not None and rem_hours <= 0.0:
            print(f"[Suite Budget Stop] Budget exhausted during extraction of '{method}'.", flush=True)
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
            logit_loss=str(cfg.get("logit_loss", "zkd")),
            eval_val_during_train=bool(cfg.get("eval_val_during_train", True)),
        )
        run_key = f"{method}_r{int(cfg['r'])}_{str(cfg['crop_mode'])}_m{int(cfg['num_crops'])}_s{seed}"
        results[method] = res
        keyed_results[run_key] = res
        with open(out_path, "w") as f:
            json.dump({"config": cfg, "priority_order": run_order, "methods": results, "runs": keyed_results}, f, indent=2)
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

def _hours_left(started: float, max_hours: float | None) -> float | None:
    """Hours left for training: the per-call budget counted from process start, and the shell's CTQ_DEADLINE (epoch seconds)."""
    left = [] if max_hours is None else [max_hours - (time.time() - started) / 3600.0]
    if os.environ.get("CTQ_DEADLINE"):
        left.append((float(os.environ["CTQ_DEADLINE"]) - time.time()) / 3600.0)
    return min(left) if left else None


def main() -> None:
    started = time.time()
    p = argparse.ArgumentParser(description="Turnkey Cloud-GPU ImageNet-1K Suite (ResNet-34 -> ResNet-18)")
    p.add_argument(
        "--stage",
        default="suite",
        choices=["preflight", "diagnose", "profile_gpu", "profile_loader", "pilot", "extract", "train", "both", "check_tables", "suite"],
    )
    p.add_argument("--data-dir", required=False, default="", help="Path to ImageNet-1K root (contains train/ and val/)")
    p.add_argument("--work-dir", required=True, help="Writable persistent checkpoint & summary directory (e.g., Drive)")
    p.add_argument("--local-ckpt-dir", default=None, help="Optional fast local SSD dir for per-epoch checkpoints (synced to work-dir periodically)")
    p.add_argument("--drive-sync-every", type=int, default=5, help="Copy local checkpoint to work-dir every N epochs")
    p.add_argument("--method", default="residual_readout_zkd", choices=ALL_IMAGENET_METHODS)
    p.add_argument("--suite-methods", nargs="+", default=None, choices=ALL_IMAGENET_METHODS)
    p.add_argument("--quant-mode", default="2bit_lloyd", choices=["1bit", "2bit_lloyd"])
    p.add_argument("--residual-mode", default="class_residual", choices=["none", "class_residual"])
    p.add_argument("--residual-pca-mode", default="pre_pca", choices=["post_pca", "pre_pca"])
    p.add_argument("--residual-fallback", default="min_kl", choices=["none", "argmax", "norm", "min_kl", "exception"])
    p.add_argument("--logit-loss", default="zkd", choices=["zkd", "dkd"])
    p.add_argument("--sparse-top-m", type=int, default=0, help="0 = auto-matched to exact locked codec bytes")
    p.add_argument("--target-total-bytes", type=int, default=0)
    p.add_argument("--pilot-mode", default="icml_4phase", choices=["legacy_1bit", "icml_4phase"])
    p.add_argument("--final-val-only", action="store_true", default=True, help="Evaluate official ImageNet val/ only on the final epoch (default True)")
    p.add_argument("--eval-val-every-epoch", action="store_true", help="Override default final-val-only hygiene and evaluate val/ every epoch")
    p.add_argument("--crop-mode", default="multiview_5avg", choices=["center_1view", "multiview_5avg", "fkd_kcrop"])
    p.add_argument("--equal-budget-arm", default=None, choices=sorted(EQUAL_BUDGET_75MB_ARMS.keys()),
                   help="Optional equal-budget ~75 MiB ImageNet arm preset (1v_r240, 2c_r120, 4c_r60)")
    p.add_argument("--train-aug", default="auto", choices=["auto", "standard", "fkd"])
    p.add_argument("--num-crops", type=int, default=4, help="Number of deterministic crops K for fkd_kcrop mode")
    p.add_argument("--max-sketch-mb", type=float, default=80.0, help="Hard storage cap (MB) for pilot candidates (below 83.15 MB ResNet-34 weights)")
    p.add_argument("--r", type=int, default=124)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--tau-rel", type=float, default=0.15)
    p.add_argument("--lam-rel", type=float, default=5.0)
    p.add_argument("--lam-bg", type=float, default=10.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast")
    p.add_argument("--tf32", action="store_true", help="Enable TensorFloat-32 on A100/H100 (default: strict IEEE FP32)")
    p.add_argument("--diag-samples", type=int, default=50000)
    p.add_argument("--diag-use-val", action="store_true", help="Also read 10,000 official validation images in --stage diagnose (off by default)")
    p.add_argument("--pilot-classes", type=int, default=1000)
    p.add_argument("--pilot-max-per-class", type=int, default=100)
    p.add_argument("--pilot-epochs", type=int, default=30)
    p.add_argument("--max-hours", type=float, default=None, help="Soft wall-clock budget in hours (covers extraction + eval + next-epoch safety margin)")
    p.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 4))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.equal_budget_arm is not None:
        arm = EQUAL_BUDGET_75MB_ARMS[args.equal_budget_arm]
        args.crop_mode = arm["crop_mode"]
        args.num_crops = arm["num_crops"]
        args.r = arm["r"]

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
            batch_size=eff_bs, num_workers=args.num_workers, seed=args.seed, use_val=args.diag_use_val,
        )
        return

    if args.stage == "check_tables":
        check_stored_tables(args.work_dir)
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
            pilot_mode=args.pilot_mode, r_2bit=args.r,
        )
        return

    if args.stage == "suite":
        lock_exists = os.path.exists(os.path.join(args.work_dir, "locked_imagenet_config.json"))
        override: dict[str, Any] = {
            "kd_alpha": args.kd_alpha, "kd_temp": args.kd_temp, "logit_loss": args.logit_loss,
            "eval_val_during_train": bool(args.eval_val_every_epoch),
        }
        if args.sparse_top_m > 0:
            override["sparse_top_m_override"] = args.sparse_top_m
        if args.target_total_bytes > 0:
            override["target_total_bytes"] = args.target_total_bytes
        if not lock_exists:
            override.update({
                "crop_mode": args.crop_mode,
                "num_crops": args.num_crops,
                "r": args.r,
                "quant_mode": args.quant_mode,
                "residual_mode": args.residual_mode,
                "residual_pca_mode": args.residual_pca_mode,
                "residual_fallback": args.residual_fallback,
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

    logit_tables = ("mixed_bit_logits", *SPARSE_LOGIT_METHODS, *VQ_LOGIT_METHODS, *EXACT_LOGIT_METHODS)
    if args.method in logit_tables and args.logit_loss == "zkd" and (args.kd_alpha, args.kd_temp) != (p.get_default("kd_alpha"), p.get_default("kd_temp")):
        raise SystemExit("--kd-alpha and --kd-temp have no effect here. Stored logit tables use Z-score KD with T=2 and weight 9.")
    left = _hours_left(started, args.max_hours)
    if left is not None and left <= 0:
        print("[Budget Stop] The session deadline has passed. Nothing was started.", flush=True)
        raise SystemExit(3)
    top_m = args.sparse_top_m if args.sparse_top_m > 0 else 9
    sk_path = _resolve_or_extract_artifact(
        method=args.method, data_dir=args.data_dir, work_dir=args.work_dir, r=args.r,
        crop_mode=args.crop_mode, num_crops=args.num_crops, quant_mode=args.quant_mode,
        residual_mode=args.residual_mode, residual_pca_mode=args.residual_pca_mode,
        residual_fallback=args.residual_fallback,
        top_m=top_m, target_total_bytes=args.target_total_bytes,
        batch_size=eff_bs, num_workers=args.num_workers, seed=args.seed,
    )
    if args.stage in ("train", "both"):
        # One checkpoint name per configuration, so that a timing run or another table never meets this run's checkpoint
        parts = [args.method, args.crop_mode + (f"{args.num_crops}" if args.crop_mode == "fkd_kcrop" else "")]
        parts += [f"k{top_m}"] if args.method in SPARSE_LOGIT_METHODS else [f"r{args.r}"] if sk_path is not None else []
        parts += [args.logit_loss] if args.logit_loss != "zkd" else []
        res = train_imagenet_student(
            args.data_dir, args.work_dir, sketch_path=sk_path, method=args.method,
            crop_mode=args.crop_mode, train_aug=args.train_aug, num_crops=args.num_crops,
            epochs=eff_epochs, batch_size=eff_bs,
            lr=eff_lr, weight_decay=args.weight_decay,
            tau_rel=args.tau_rel, lam_rel=args.lam_rel, lam_bg=args.lam_bg,
            kd_alpha=args.kd_alpha, kd_temp=args.kd_temp,
            use_bf16=args.bf16, allow_tf32=args.tf32, num_workers=args.num_workers,
            seed=args.seed, max_hours=_hours_left(started, args.max_hours),
            local_ckpt_dir=args.local_ckpt_dir, drive_sync_every=args.drive_sync_every,
            logit_loss=args.logit_loss, eval_val_during_train=bool(args.eval_val_every_epoch),
            run_tag="_".join([*parts, f"ep{eff_epochs}", f"s{args.seed}"]),
        )
        if not res["completed"]:
            raise SystemExit(3)  # lets a shell loop stop instead of starting the next arm


if __name__ == "__main__":
    main()
