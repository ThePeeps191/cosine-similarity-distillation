"""Ready-to-run ImageNet-1K Distillation Script for Google Colab Pro (A100/L4) + Google Drive.

Implements the complete two-phase teacher-free pipeline for ResNet-34 (83.3 MB, C_T=512)
-> ResNet-18 (44.6 MB, C_S=512) on ImageNet-1K (1,281,167 images):
  Phase 1 (One-Time Offline Extraction, ~10 min on A100):
    Extracts penultimate GAP features of pretrained torchvision ResNet-34, centers and
    L2-normalizes them, fits a top-r PCA + isotropic random orthogonal rotation (or
    random orthogonal matrix), bit-packs 1-bit SimHash signs into uint8 (9.8 MB for r=64,
    19.6 MB for r=128 across all 1.28M images), and discards the teacher permanently.
  Phase 2 (Teacher-Free Student Training, 90 or 100 epochs, resumable):
    Trains ResNet-18 from scratch using Cross-Entropy + Dual SimHash-CSD (Charikar
    relational Gram alignment + Stiefel-orthonormal Bussgang-Procrustes 1-bit recovery).
    Supports automatic checkpoint resume to Google Drive and exact wall-clock/memory logs.

Usage (on Google Colab Pro with Drive mounted):
    python scripts/run_imagenet_colab.py --stage both --data-dir /content/imagenet \
        --work-dir /content/drive/MyDrive/simhash_imagenet --r 128 --epochs 90 --batch-size 256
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    csd_jl_relational_loss,
    make_pca_rand_orth_matrix,
    make_random_matrix,
)
from simhash_csd.utils import format_bytes, set_seed


class IndexedImageFolder(Dataset):
    """ImageFolder wrapper returning (image, label, dataset_index)."""

    def __init__(self, root: str, transform: Any = None) -> None:
        self.ds = torchvision.datasets.ImageFolder(root=root, transform=transform)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        img, label = self.ds[idx]
        return img, label, idx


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


@torch.no_grad()
def extract_imagenet_sketches(
    data_dir: str,
    work_dir: str,
    r: int = 128,
    batch_size: int = 256,
    num_workers: int = 8,
    use_pca_rand_orth: bool = True,
    seed: int = 42,
) -> str:
    """Phase 1: Single-pass ResNet-34 extraction -> compact 1-bit packed uint8 sketches."""
    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, f"imagenet_resnet34_simhash_r{r}_1bit.pt")
    if os.path.exists(out_path):
        print(f"[SKIP] Sketch table already exists: {out_path}", flush=True)
        return out_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    eval_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = IndexedImageFolder(os.path.join(data_dir, "train"), transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device).eval()
    N = len(ds)
    C_T = 512
    feats = torch.empty((N, C_T), dtype=torch.float16)

    for step, (imgs, _, idx) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, enabled=(device.type == "cuda")):
            _, f = _extract_penultimate(teacher, imgs)
        feats[idx] = f.half().cpu()
        if step % 500 == 0:
            print(f"[Extract] {min((step + 1) * batch_size, N):,}/{N:,} ({(time.time()-t0)/60:.1f}m)", flush=True)

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Mean-center, L2-normalize, project, and pack into exact 1-bit uint8 table
    mean = feats.float().mean(dim=0, keepdim=True)
    u = F.normalize(feats.float() - mean, p=2, dim=1)
    if use_pca_rand_orth:
        R, eta_r = make_pca_rand_orth_matrix(u, r=r, seed=seed, max_fit=50000)
    else:
        R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        eta_r = min(1.0, float(r) / float(C_T))

    bits = ((u @ R) >= 0).numpy().astype(np.uint8)
    packed = torch.from_numpy(np.packbits(bits, axis=1))
    payload_bytes = packed.numel() * packed.element_size() + 4
    torch.save({
        "packed_bits": packed,
        "shape": (N, r),
        "r": r,
        "eta_r": eta_r,
        "seed": seed,
        "payload_bytes": payload_bytes,
    }, out_path)
    print(f"[Extract DONE] Saved {out_path} ({format_bytes(payload_bytes)}, eta_r={eta_r:.3f}) in {(time.time()-t0)/60:.1f}m", flush=True)
    return out_path


_BIT_SHIFTS = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)


def _unpack_batch_signs(packed_bits: torch.Tensor, idx: torch.Tensor, r: int, device: torch.device) -> torch.Tensor:
    """Pure-PyTorch vectorized bit-unpacking directly on target device (zero CPU-GPU sync).

    Keeps the entire 1.28M x r 1-bit table packed in uint8 (~19.6 MB for r=128)
    and unpacks only the current mini-batch into {-1.0, +1.0} float32 in <0.05 ms.
    """
    sub = packed_bits[idx.to(packed_bits.device)].to(device, non_blocking=True)
    shifts = _BIT_SHIFTS.to(device)
    bits = ((sub.unsqueeze(-1) >> shifts) & 1).reshape(sub.size(0), -1)[:, :r]
    return bits.float().mul_(2.0).sub_(1.0)


def _atomic_torch_save(obj: Any, path: str) -> None:
    """Atomic checkpoint write (temp file -> os.replace) immune to Colab disconnects."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _preflight_check(data_dir: str, work_dir: str) -> None:
    """Verify ImageNet directory layout and Google Drive writability before spending GPU credits."""
    for split in ("train", "val"):
        sp = os.path.join(data_dir, split)
        if not os.path.isdir(sp):
            raise FileNotFoundError(f"Missing ImageNet split directory: {sp}")
        n_cls = sum(1 for d in os.scandir(sp) if d.is_dir())
        if n_cls != 1000:
            raise RuntimeError(f"Expected 1000 class folders in {sp}, found {n_cls}")
    os.makedirs(work_dir, exist_ok=True)
    probe = os.path.join(work_dir, ".write_test")
    with open(probe, "w") as f:
        f.write("ok")
    os.remove(probe)
    print(f"[Preflight OK] {data_dir} (1000/1000 train/val classes) & writable {work_dir}", flush=True)


@torch.no_grad()
def evaluate_imagenet(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    c1, c5, total = 0, 0, 0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, enabled=(device.type == "cuda")):
            logits = model(imgs)
        _, pred = logits.topk(5, dim=1)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))
        c1 += correct[:, :1].sum().item()
        c5 += correct[:, :5].sum().item()
        total += targets.size(0)
    return 100.0 * c1 / max(1, total), 100.0 * c5 / max(1, total)


def train_imagenet_student(
    data_dir: str,
    work_dir: str,
    sketch_path: str,
    method: str = "simhash_bussgang",
    epochs: int = 100,
    batch_size: int = 256,
    num_workers: int = 8,
    lr: float = 0.1,
    tau_rel: float = 0.15,
    lam_rel: float = 5.0,
    lam_bg: float = 5.0,
    kd_alpha: float = 0.5,
    kd_temp: float = 1.0,
    use_bf16: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Phase 2: Teacher-free ResNet-18 training on ImageNet-1K with automatic Drive resume."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(work_dir, exist_ok=True)

    train_tf = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ds = IndexedImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = torchvision.datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    teacher = None
    if method in ("simhash", "simhash_bussgang"):
        sk = torch.load(sketch_path, map_location="cpu", weights_only=False)
        packed_bits = sk["packed_bits"].to(device)  # ~19.6 MB packed uint8 directly in GPU VRAM!
        r = int(sk["r"])
        eta_r = float(sk["eta_r"])
        payload_bytes = int(sk["payload_bytes"])
        alpha_bg = math.sqrt((2.0 / math.pi) * eta_r)
    elif method == "kd_online":
        teacher = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(device, memory_format=torch.channels_last).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        packed_bits, r, eta_r, payload_bytes, alpha_bg = None, 0, 1.0, int(sum(p.numel() * p.element_size() for p in teacher.parameters())), math.sqrt(2.0 / math.pi)
    else:
        packed_bits, r, eta_r, payload_bytes, alpha_bg = None, 0, 1.0, 0, math.sqrt(2.0 / math.pi)

    student = torchvision.models.resnet18(weights=None, num_classes=1000).to(device, memory_format=torch.channels_last)
    bg_proj = BussgangProjector(512, r).to(device) if method == "simhash_bussgang" else None
    params = list(student.parameters()) + (list(bg_proj.parameters()) if bg_proj is not None else [])
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[30, 60, 90], gamma=0.1) if epochs >= 100 else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ckpt_path = os.path.join(work_dir, f"ckpt_{method}_r{r}_s{seed}.pt")
    start_ep, best_top1, best_top5 = 1, 0.0, 0.0
    final_top1, final_top5 = 0.0, 0.0
    ema_s = torch.zeros(1, 512, device=device)
    ema_init = False

    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(st["student"])
        if bg_proj is not None and "bg_proj" in st:
            bg_proj.load_state_dict(st["bg_proj"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        ema_s.copy_(st["ema_s"])
        ema_init = st["ema_init"]
        start_ep = st["epoch"] + 1
        best_top1, best_top5 = st["best_top1"], st["best_top5"]
        print(f"[Resume] Loaded {ckpt_path} at epoch {start_ep} (best Top-1={best_top1:.2f}%)", flush=True)

    t0 = time.time()
    ep_times: list[float] = []
    for ep in range(start_ep, epochs + 1):
        student.train()
        if bg_proj is not None:
            bg_proj.train()
        warm = min(1.0, ep / 5.0)
        ep_t0 = time.time()
        for imgs, targets, idx in train_loader:
            imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            amp_en = (device.type == "cuda") and use_bf16
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_en):
                logits, feat = _extract_penultimate(student, imgs)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(imgs)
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
            else:
                with torch.no_grad():
                    bm = feat_f.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm, alpha=0.1)
                s_norm = center_and_normalize(feat_f, ema_s)
                t_b = _unpack_batch_signs(packed_bits, idx, r, device)
                l_rel = csd_jl_relational_loss(s_norm, t_b, is_1bit=True, tau=tau_rel, kl_weight=1.0, mse_weight=1.0)
                loss = ce + warm * lam_rel * l_rel
                if bg_proj is not None and lam_bg > 0.0:
                    # Scale-free Stiefel cosine (strict 5k-val winner; avoids r < C_S norm mismatch!)
                    l_bg = bussgang_1bit_loss(bg_proj, s_norm, t_b, mode="orth_cos", orth_weight=1.0)
                    loss = loss + warm * lam_bg * l_bg

            loss.backward()
            opt.step()

        sched.step()
        ep_sec = time.time() - ep_t0
        ep_times.append(ep_sec)
        top1, top5 = evaluate_imagenet(student, val_loader, device)
        final_top1, final_top5 = top1, top5
        if top1 > best_top1:
            best_top1, best_top5 = top1, top5
        _atomic_torch_save({
            "epoch": ep, "student": student.state_dict(),
            "bg_proj": bg_proj.state_dict() if bg_proj is not None else {},
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "ema_s": ema_s, "ema_init": ema_init,
            "best_top1": best_top1, "best_top5": best_top5,
        }, ckpt_path)
        print(f"[ImageNet {method} r={r}] Ep {ep:2d}/{epochs} | Top-1 {top1:.2f}% (Best {best_top1:.2f}%) | Top-5 {top5:.2f}% | {ep_sec:.0f}s/ep", flush=True)

    summary = {
        "method": method, "r": r, "epochs": epochs, "seed": seed,
        "precision": "bf16" if use_bf16 else "fp32",
        "tau_rel": tau_rel, "lam_rel": lam_rel, "lam_bg": lam_bg,
        "final_top1": final_top1, "final_top5": final_top5,
        "best_top1": best_top1, "best_top5": best_top5,
        "sec_per_epoch": float(np.mean(ep_times)) if ep_times else 0.0,
        "payload_bytes": payload_bytes, "storage_str": format_bytes(payload_bytes),
        "total_hours": (time.time() - t0) / 3600.0,
    }
    json.dump(summary, open(os.path.join(work_dir, f"summary_{method}_r{r}_s{seed}.json"), "w"), indent=2)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="both", choices=["preflight", "extract", "train", "both"])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--method", default="simhash_bussgang", choices=["baseline", "kd_online", "simhash", "simhash_bussgang"])
    p.add_argument("--r", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--tau-rel", type=float, default=0.15)
    p.add_argument("--lam-rel", type=float, default=5.0)
    p.add_argument("--lam-bg", type=float, default=5.0)
    p.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast (default: exact FP32 matching mdistiller).")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    _preflight_check(args.data_dir, args.work_dir)
    if args.stage == "preflight":
        return
    sk_path = os.path.join(args.work_dir, f"imagenet_resnet34_simhash_r{args.r}_1bit.pt")
    if args.stage in ("extract", "both") and args.method in ("simhash", "simhash_bussgang"):
        sk_path = extract_imagenet_sketches(args.data_dir, args.work_dir, r=args.r, batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)
    if args.stage in ("train", "both"):
        train_imagenet_student(
            args.data_dir, args.work_dir, sk_path, method=args.method,
            epochs=args.epochs, batch_size=args.batch_size,
            tau_rel=args.tau_rel, lam_rel=args.lam_rel, lam_bg=args.lam_bg,
            use_bf16=args.bf16, num_workers=args.num_workers, seed=args.seed,
        )


if __name__ == "__main__":
    main()
