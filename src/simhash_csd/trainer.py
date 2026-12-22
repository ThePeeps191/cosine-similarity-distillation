"""Unified, reproducible experiment engine for CSD & CSD++ on Apple MPS / CUDA / CPU.

Supports:
- Teacher training (ResNet-56, ResNet-32x4, etc.) with CosineAnnealingLR / MultiStepLR + AMP + torch.compile
- Single-pass offline teacher artifact extraction + quantitative privacy inversion audit
- All baselines & CSD++ methods with exact byte accounting and wall-clock/memory profiling:
    1. baseline            : Student-only Cross-Entropy
    2. label_smooth        : CE with label smoothing (eps=0.1)
    3. kd_online           : Online Hinton KD (teacher resident every batch)
    4. fitnet_online       : Online FitNet with learnable projector (works cross-architecture!)
    5. offline_class_kd    : Offline Class-Averaged Logit KD (~20 KB, fair ultra-compact baseline)
    6. offline_sparse_kd   : Offline Sparse Top-m Quantized Logit KD (~1.1 MB, fair per-sample baseline)
    7. csd_v41_class       : Faithful reproduction of original CSD v4.1 per-class (uncentered, shared R, r=128)
    8. csd_v41_sample      : Faithful reproduction of original CSD v4.1 per-sample (uncentered, shared R, r=128)
    9. csd_proto_random    : Control with RANDOM orthogonal prototypes (proves teacher geometry matters!)
   10. csd_proto           : CSD++ Ultra-Compact (~25-40 KB, 100% arch-agnostic: centered class prototype
                             JL alignment + KxK semantic anchor KL + classifier Gram alignment)
   11. csd_rel             : CSD++ Pure JL Relational (~0.4-1.5 MB, 0 extra params, 100% arch-agnostic:
                             intra-batch pairwise cosine matrix distillation from quantized/1-bit JL sketches)
   12. csd_pp              : CSD++ Full (~1.2-2.0 MB, STILL < teacher size, 100% arch-agnostic:
                             centered projector JL alignment + JL batch-relational cosine + sparse
                             per-sample prototype-anchored semantic KL + class Gram alignment)

All evaluations report BOTH standard Top-1 accuracy (last epoch & best) AND 10-crop TTA Top-1 accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    CRDLoss,
    MLPProjector,
    ProjectorHead,
    ResidualRelHead,
    SimHashRelationalQueue,
    audit_privacy_inversion,
    build_csd_artifacts,
    build_zero_byte_sketch_prototypes,
    bussgang_1bit_loss,
    center_and_normalize,
    compute_pack_bytes,
    csd_anchor_semantic_loss,
    csd_jl_relational_loss,
    csd_projected_cosine_loss,
    denoise_1bit_sketches,
    dequantize_fingerprints,
    dequantize_norms_uint8,
    dist_loss_fn,
    dkd_loss_fn,
    extract_teacher_features,
    logit_standardize,
    make_random_matrix,
    nckd_loss_fn,
    pack_mixed_bit_residual,
    pack_resid_sparse_topk,
    quantize_fingerprints,
    reconstruct_l3_sketches,
    rkd_loss_fn,
    simhash_prototype_dist_loss,
    tung_sp_loss_fn,
    unpack_mixed_bit_residual,
    unpack_resid_sparse_topk,
    unpack_sparse_topk,
    zkd_loss_fn,
)
from simhash_csd.data import get_fast_cifar100_loaders
from simhash_csd.models import get_model
from simhash_csd.utils import (
    count_parameters,
    empty_cache,
    format_bytes,
    get_model_size_bytes,
    set_seed,
    sync_device,
)


# ============================================================================
# Evaluation helpers (standard + 10-crop TTA)
# ============================================================================

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    tta: bool = False,
) -> tuple[float, float]:
    """Evaluate model returning (avg_loss, top1_accuracy_percent)."""
    model.eval()
    running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    correct_t = torch.zeros((), device=device, dtype=torch.long)
    total = 0
    for batch in loader:
        inputs, labels = batch[0].to(device), batch[1].to(device)
        if tta:
            B, C, H, W = inputs.shape
            padded = F.pad(inputs, [4, 4, 4, 4], mode="reflect")
            crops = [
                padded[:, :, :H, :W],
                padded[:, :, :H, 8:],
                padded[:, :, 4 : 4 + H, 4 : 4 + W],
                padded[:, :, 8:, :W],
                padded[:, :, 8:, 8:],
            ]
            tta_batch = torch.cat(crops + [c.flip(-1) for c in crops], dim=0)
            logits = model(tta_batch).view(10, B, -1).mean(dim=0)
        else:
            logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        running_loss_t += loss.detach() * inputs.size(0)
        correct_t += logits.argmax(dim=1).eq(labels).sum()
        total += labels.size(0)
    return running_loss_t.item() / max(1, total), 100.0 * correct_t.item() / max(1, total)


def _maybe_compile(model: nn.Module, config: Config) -> nn.Module:
    if config.use_compile and config.device.type in ("cuda", "mps"):
        try:
            return torch.compile(model)
        except Exception as e:
            print(f"[WARN] torch.compile unavailable ({e}); continuing eagerly.")
    return model


def _build_scheduler(
    optimizer: optim.Optimizer,
    epochs: int,
    config: Config,
    lr_schedule: str | None = None,
) -> optim.lr_scheduler.LRScheduler:
    sched_mode = lr_schedule or config.scheduler
    if sched_mode == "crd_multistep":
        return MultiStepLR(optimizer, milestones=[150, 180, 210], gamma=0.1)
    if sched_mode == "cosine":
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    return MultiStepLR(optimizer, milestones=config.milestones, gamma=config.gamma)


def _get_classifier_weight(model: nn.Module) -> torch.Tensor:
    """Safely access classifier_weight even when model is wrapped by torch.compile."""
    orig = getattr(model, "_orig_mod", model)
    return orig.classifier_weight


def _get_feature_dims(model: nn.Module) -> tuple[int, int]:
    orig = getattr(model, "_orig_mod", model)
    return orig.feature_dims


def _unwrap_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    orig = getattr(model, "_orig_mod", model)
    return {k: v.detach().cpu().clone() for k, v in orig.state_dict().items()}


# ============================================================================
# Teacher training & offline extraction
# ============================================================================

def _compute_offline_logit_loss(
    logits_f: torch.Tensor,
    t_logits: torch.Tensor,
    y: torch.Tensor,
    loss_mode: str,
    kd_temp: float,
    kd_alpha: float,
    dkd_alpha: float,
    dkd_beta: float,
    dist_beta: float,
    dist_gamma: float,
    dist_scale_t2: bool,
    warm_scale: float,
) -> torch.Tensor:
    """Shared matched logit distillation consumer for all offline logit baselines."""
    ce = F.cross_entropy(logits_f, y)
    if loss_mode == "kd":
        kd = F.kl_div(
            F.log_softmax(logits_f / kd_temp, dim=1),
            F.softmax(t_logits / kd_temp, dim=1),
            reduction="batchmean",
        ) * (kd_temp * kd_temp)
        return (1.0 - kd_alpha) * ce + kd_alpha * kd
    if loss_mode == "dkd":
        return ce + warm_scale * dkd_loss_fn(logits_f, t_logits, y, T=kd_temp, alpha=dkd_alpha, beta=dkd_beta)
    if loss_mode == "zkd":
        return ce + (warm_scale * kd_alpha) * zkd_loss_fn(logits_f, t_logits, T=kd_temp)
    if loss_mode == "zdkd":
        return ce + warm_scale * dkd_loss_fn(
            logit_standardize(logits_f), logit_standardize(t_logits),
            y, T=kd_temp, alpha=dkd_alpha, beta=dkd_beta,
        )
    if loss_mode == "dist":
        return ce + dist_loss_fn(
            logits_f, t_logits, T=kd_temp, beta=dist_beta, gamma=dist_gamma, scale_by_t2=dist_scale_t2,
        )
    raise ValueError(f"Unknown offline_logit_loss mode: {loss_mode}")


def train_teacher_model(
    config: Config,
    arch: str = "resnet56",
    epochs: int = 200,
    seed: int = 42,
    save_path: str | None = None,
    save_final_only: bool = False,
    eval_test_during_train: bool = True,
    save_snapshot_epochs: list[int] | None = None,
    snapshot_dir: str | None = None,
) -> dict[str, Any]:
    """Train a teacher model on CIFAR-100 with fast GPU loader + AMP + torch.compile.

    When ``save_final_only=True``, saves strictly the final-epoch weights (eliminating
    test-epoch checkpoint selection). When ``eval_test_during_train=False``, evaluates
    the test set only once at the final epoch.
    """
    set_seed(seed)
    os.makedirs(config.results_dir, exist_ok=True)
    save_path = save_path or os.path.join(config.results_dir, f"teacher_{arch}_s{seed}.pth")

    train_loader, test_loader = get_fast_cifar100_loaders(config, return_index=False)
    raw_model = get_model(arch, num_classes=config.num_classes).to(config.device)
    model = _maybe_compile(raw_model, config)

    optimizer = optim.SGD(
        raw_model.parameters(), lr=config.lr, momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    scheduler = _build_scheduler(optimizer, epochs, config)

    history: dict[str, Any] = {
        "arch": arch, "seed": seed, "epochs": epochs, "scheduler": config.scheduler,
        "save_final_only": save_final_only,
        "params": count_parameters(raw_model),
        "size_bytes": get_model_size_bytes(raw_model),
        "train_loss": [], "train_acc": [], "test_acc": [],
    }
    best_acc = 0.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        r_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                config.device.type, dtype=config.amp_dtype,
                enabled=config.use_amp and config.device.type in ("cuda", "mps"),
            ):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            r_loss += loss.item() * x.size(0)
            correct += logits.argmax(dim=1).eq(y).sum().item()
            total += y.size(0)

        scheduler.step()
        train_loss = r_loss / total
        train_acc = 100.0 * correct / total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        if eval_test_during_train or epoch == epochs:
            _, test_acc = evaluate_model(raw_model, test_loader, config.device, tta=False)
            history["test_acc"].append(test_acc)
            if test_acc > best_acc:
                best_acc = test_acc
                best_state = _unwrap_state_dict(raw_model)
        else:
            test_acc = float("nan")
            history["test_acc"].append(None)

        if save_snapshot_epochs and epoch in save_snapshot_epochs:
            sdir = snapshot_dir or os.path.join(config.results_dir, f"snapshots_{arch}_s{seed}")
            os.makedirs(sdir, exist_ok=True)
            torch.save(_unwrap_state_dict(raw_model), os.path.join(sdir, f"ep{epoch:03d}.pth"))

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            elapsed = (time.time() - t0) / 60.0
            test_s = f"{test_acc:.2f}%" if not math.isnan(test_acc) else "N/A"
            print(
                f"[Teacher {arch}] Ep {epoch:3d}/{epochs} | "
                f"LR {optimizer.param_groups[0]['lr']:.5f} | "
                f"Loss {train_loss:.4f} | Train {train_acc:.2f}% | "
                f"Test {test_s} | Best {best_acc:.2f}% | {elapsed:.1f}m",
                flush=True,
            )

    final_state = _unwrap_state_dict(raw_model)
    saved_state = final_state if save_final_only else (best_state if best_state is not None else final_state)
    torch.save(saved_state, save_path)
    raw_model.load_state_dict(saved_state)
    _, tta_acc = evaluate_model(raw_model, test_loader, config.device, tta=True)

    history["best_acc"] = best_acc
    history["last_acc"] = history["test_acc"][-1]
    history["saved_acc"] = history["last_acc"] if save_final_only else best_acc
    history["tta_acc"] = tta_acc
    history["wall_minutes"] = (time.time() - t0) / 60.0

    hist_path = save_path.replace(".pth", "_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(
        f"[Teacher {arch}] DONE ({'FINAL-ONLY' if save_final_only else 'BEST'}): "
        f"Saved={history['saved_acc']:.2f}%, Last={history['last_acc']:.2f}%, "
        f"TTA={tta_acc:.2f}% in {history['wall_minutes']:.1f}m",
        flush=True,
    )
    empty_cache(config.device)
    return history


def prepare_teacher_cache(
    config: Config,
    teacher_arch: str = "resnet56",
    teacher_ckpt: str | None = None,
    n_augmentations: int = 8,
    force: bool = False,
    cache_key_by_ckpt: bool = False,
) -> dict[str, torch.Tensor]:
    """Load or extract multi-view teacher features once, then discard teacher."""
    import hashlib

    teacher_ckpt = teacher_ckpt or os.path.join(config.results_dir, f"teacher_{teacher_arch}_s42.pth")
    if cache_key_by_ckpt:
        if not os.path.exists(teacher_ckpt):
            raise FileNotFoundError(
                f"cache_key_by_ckpt=True requires existing teacher checkpoint, not found: {teacher_ckpt}"
            )
        h = hashlib.sha1()
        with open(teacher_ckpt, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        prec_tag = "bf16" if (config.use_amp and config.amp_dtype == torch.bfloat16) else "fp32"
        cache_path = os.path.join(
            config.results_dir,
            f"teacher_{teacher_arch}_feats_n{n_augmentations}_{prec_tag}_{h.hexdigest()[:10]}.pt",
        )
    else:
        cache_path = os.path.join(config.results_dir, f"teacher_{teacher_arch}_feats_n{n_augmentations}.pt")

    if os.path.exists(cache_path) and not force:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    teacher = get_model(teacher_arch, num_classes=config.num_classes).to(config.device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=config.device, weights_only=True))
    teacher.eval()

    data = extract_teacher_features(teacher, config, n_augmentations=n_augmentations)
    torch.save(data, cache_path)
    del teacher
    empty_cache(config.device)
    print(f"[Teacher Cache] Extracted {n_augmentations}-view features in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return data


# ============================================================================
# Unified Student Distillation Trainer
# ============================================================================

def train_student(
    config: Config,
    method: str,
    student_arch: str = "resnet20",
    teacher_arch: str = "resnet56",
    teacher_ckpt: str | None = None,
    teacher_data: dict[str, torch.Tensor] | None = None,
    epochs: int = 200,
    seed: int = 42,
    sketch_seed: int | None = None,
    r: int = 32,
    r_l2: int | None = None,
    quant: str = "int8",
    orthogonal: bool = True,
    top_m: int = 12,
    center: bool = True,
    use_projector: bool = True,
    use_multi_layer: bool = True,
    # Loss weights
    lam_proj: float = 1.0,
    lam_rel: float | None = None,
    lam_anchor: float = 2.0,
    rel_kl_weight: float = 1.0,
    rel_mse_weight: float = 1.0,
    rel_corr_weight: float = 0.0,
    rel_snr_weight: bool = False,
    lsh_batch_bits: int = 0,
    proto_mode: str = "none",  # "none", "ema", "classifier", "logits"
    lam_proto: float = 0.0,
    tau_proto: float = 0.20,
    proto_t_temp: float = 4.0,
    proto_kl_weight: float = 0.0,
    proto_dist_weight: float = 16.0,
    proto_gram_weight: float = 0.0,
    proto_dkd_alpha: float = 0.0,
    proto_dkd_beta: float = 0.0,
    use_itq: bool = False,
    use_pca_rand_orth: bool = False,
    denoise_knn: int = 0,
    denoise_tau: float = 0.10,
    use_rel_head: bool = False,
    bussgang_mode: str = "none",  # "none", "orth_cos", "orth_mse", "orth_smooth_l1", "orth_l2_raw", "linear_mse", "linear_cos", "orth_bce", "bn_mse", "bn_mse_global_t", "bn_logsum", "bn_logpower4", "bn_smooth_l1"
    lam_bussgang: float = 0.0,
    bussgang_orth_weight: float = 1.0,
    bussgang_unnorm: bool = False,
    bussgang_auto_alpha: bool = False,
    bussgang_alpha_override: float | None = None,
    bussgang_multi_layer: bool = False,
    bussgang_exact_orth: bool = False,
    bussgang_orth_param: str = "soft",  # "soft", "newton_schulz", "cayley", "matrix_exp"
    bussgang_proj_type: str = "linear",  # "linear", "mlp"
    bussgang_use_bias: bool = False,
    bussgang_bce_temp: float = 1.0,
    proj_weight_decay: float | None = None,
    proj_lr_mult: float = 1.0,
    feat_norm_mode: str = "center_l2",  # "center_l2", "layer_norm", "center_std"
    student_bg_norm: str = "same",      # "same", "center_unnorm", "layer_norm", "raw"
    save_norm_uint8: bool = False,
    whiten_beta: float = 0.0,
    class_mean_control: bool = False,
    residual_mode: str = "none",        # "none", "class_residual"
    residual_pca_mode: str = "post_pca",  # "post_pca", "pre_pca"
    residual_boost: float | str = 1.0,  # float gamma or "auto" for closed-form variance calibration
    residual_control: str = "none",     # "none", "centroid_only", "centroid_feat_only", "shuffle_residual", "shuffle_feat_only", "shuffle_pred_only"
    residual_fallback: str = "none",    # "none", "argmax", "norm", "min_mse", "min_kl"
    cond_labels_override: torch.Tensor | None = None,  # independent conditioning labels (keeps CE/DKD clean!)
    nullspace_control: str = "none",    # "none", "shuffle", "drop" (intervenes only on readout nullspace!)
    offline_logit_loss: str = "default",  # "default", "kd", "dkd", "zkd", "zdkd", "dist"
    target_total_bytes: int | None = None,
    mixed_max_bits: int = 5,
    mixed_uniform_bits: int | None = None,
    mixed_use_class_residual: bool = True,
    mixed_rebuild_features: bool = False,
    eval_test_during_train: bool = True,
    lam_sem_nckd: float = 0.0,
    sem_nckd_temp: float = 4.0,
    sem_loss_mode: str = "nckd",        # "nckd", "dkd", "kd", "dist"
    sem_dkd_alpha: float = 1.0,
    sem_dkd_beta: float = 2.0,
    distill_decay_start: int = 0,
    distill_decay_end: int = 0,
    distill_pt_min: float = 1.0,
    distill_rel_min: float = 1.0,
    distill_sem_min: float = 1.0,
    tung_sp_gamma: float = 3000.0,
    gram_weight: float = 0.5,
    l2_weight: float = 0.2,
    l2_rel_weight: float | None = None,
    tau_rel: float = 0.15,
    tau_anchor: float = 0.10,
    kd_alpha: float = 0.9,
    kd_temp: float = 4.0,
    dkd_alpha: float = 1.0,
    dkd_beta: float = 4.0,
    dist_beta: float = 2.0,
    dist_gamma: float = 2.0,
    dist_scale_t2: bool = True,
    crd_beta: float = 0.8,
    fitnet_beta: float = 10.0,
    queue_size: int = 0,
    warmup_epochs: int = 20,
    lr_override: float | None = None,
    batch_size_override: int | None = None,
    lr_schedule: str | None = None,
    val_fraction: float = 0.0,
    val_split_seed: int | None = None,
    tag: str | None = None,
    save_ckpt: bool = True,
    save_last_ckpt: bool = False,
    save_resume_at_epoch: int = 0,
    save_resume_path: str | None = None,
    resume_from_path: str | None = None,
    save_eval_preds: bool = False,
) -> dict[str, Any]:
    """Train a student model under any baseline or offline/online distillation method.

    Strict zero-test-peeking guarantee: whenever ``val_fraction > 0.0``, the held-out
    test loader is NEVER evaluated, saved, or printed.
    """
    # Normalize alias: online_fp32_rel / online_fp32_dual are accurate names for sp_online / sp_dual_online
    if method == "online_fp32_rel":
        method = "sp_online"
    elif method == "online_fp32_dual":
        method = "sp_dual_online"
    # Prevent silent relational loss leakage into pure mixed-bit logit baselines:
    # offline_mixed_logit / offline_uniform_logit default to lam_rel=0.0 unless explicitly set.
    lam_rel = (
        0.0 if method in ("offline_mixed_logit", "offline_uniform_logit") else 2.0
    ) if lam_rel is None else float(lam_rel)
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    set_seed(seed)
    torch.backends.cudnn.deterministic = prev_det
    torch.backends.cudnn.benchmark = prev_bench
    if torch.cuda.is_available() and not config.use_amp:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    os.makedirs(config.results_dir, exist_ok=True)
    device = config.device
    teacher_ckpt = teacher_ckpt or os.path.join(config.results_dir, f"teacher_{teacher_arch}_s42.pth")

    needs_index = method in (
        "csd_v41_sample", "csd_rel", "csd_pp", "csd_sample_proj",
        "csd_anchor_sample", "offline_sparse_kd", "offline_resid_sparse_kd",
        "offline_dist_oracle", "offline_dkd_oracle", "offline_kd_oracle",
        "offline_zkd_oracle", "offline_mixed_logit", "offline_uniform_logit",
        "csd_hybrid", "csd_dkd_hybrid", "crd_online",
    )
    test_loader = None
    if val_fraction > 0.0:
        s_split = val_split_seed if val_split_seed is not None else seed
        train_loader, eval_loader, _ = get_fast_cifar100_loaders(
            config, return_index=needs_index, val_fraction=val_fraction, split_seed=s_split,
            batch_size=batch_size_override,
        )
    else:
        train_loader, test_loader = get_fast_cifar100_loaders(
            config, return_index=needs_index, val_fraction=0.0,
            batch_size=batch_size_override,
        )
        eval_loader = test_loader

    raw_student = get_model(student_arch, num_classes=config.num_classes).to(device)
    s_l2_dim, s_l3_dim = raw_student.feature_dims

    # Load online teacher ONLY for online methods (kd_online, fitnet_online, etc.)
    online_teacher: nn.Module | None = None
    crd_criterion: CRDLoss | None = None
    storage_bytes = 0
    teacher_forwards_train = 0
    extra_modules: list[nn.Module] = []

    if method in ("kd_online", "zkd_online", "fitnet_online", "sp_online", "sp_dual_online", "tung_sp_online", "dist_online", "dkd_online", "rkd_online", "crd_online"):
        online_teacher = get_model(teacher_arch, num_classes=config.num_classes).to(device)
        online_teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))
        online_teacher.eval()
        for p in online_teacher.parameters():
            p.requires_grad = False
        storage_bytes = get_model_size_bytes(online_teacher)
        teacher_forwards_train = len(train_loader) * epochs

        if method == "fitnet_online":
            _, t_l3_dim = online_teacher.feature_dims
            if s_l3_dim != t_l3_dim:
                fitnet_proj = nn.Linear(s_l3_dim, t_l3_dim, bias=False).to(device)
                extra_modules.append(fitnet_proj)
        elif method == "crd_online":
            _, t_l3_dim = online_teacher.feature_dims
            crd_criterion = CRDLoss(s_dim=s_l3_dim, t_dim=t_l3_dim, n_data=train_loader.n, feat_dim=128, nce_k=16384, nce_t=0.07, nce_m=0.5).to(device)
            extra_modules.append(crd_criterion)
        elif method == "sp_dual_online":
            _, t_l3_dim = online_teacher.feature_dims
            bussgang_proj_online = BussgangProjector(
                s_l3_dim, t_l3_dim, exact_orth=bussgang_exact_orth,
                orth_param=bussgang_orth_param, use_bias=bussgang_use_bias,
            ).to(device)
            extra_modules.append(bussgang_proj_online)

    # Prepare offline teacher-free artifacts (teacher NOT loaded!)
    artifacts: dict[str, Any] | None = None
    proj_l3: nn.Module | None = None
    proj_l2: nn.Module | None = None
    rel_head_l3: nn.Module | None = None
    bussgang_proj_l3: nn.Module | None = None
    bussgang_proj_l2: nn.Module | None = None
    bussgang_alpha_l3: float | None = None
    bussgang_alpha_l2: float | None = None
    R3_shared: torch.Tensor | None = None
    R2_shared: torch.Tensor | None = None
    fp_l3_table: torch.Tensor | None = None
    fp_l2_table: torch.Tensor | None = None
    norm_l3_table: torch.Tensor | None = None
    readout_logits_table: torch.Tensor | None = None
    t_l3_global_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    t_l2_global_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    class_gram_T: torch.Tensor | None = None
    anchor_profile_table: torch.Tensor | None = None
    offline_logits_table: torch.Tensor | None = None
    is_1bit = (quant == "1bit")
    rel_is_1bit = is_1bit
    eff_sketch_seed = seed if sketch_seed is None else int(sketch_seed)
    eff_l2_rel_weight = l2_weight if l2_rel_weight is None else float(l2_rel_weight)

    offline_methods = {
        "offline_class_kd", "offline_sparse_kd", "offline_resid_sparse_kd",
        "offline_dist_oracle", "offline_dkd_oracle", "offline_kd_oracle",
        "offline_zkd_oracle", "offline_mixed_logit", "offline_uniform_logit",
        "csd_v41_class", "csd_v41_sample",
        "csd_proto_random", "csd_proto", "csd_rel",
        "csd_sample_proj", "csd_anchor_sample", "csd_pp",
        "csd_hybrid", "csd_dkd_hybrid",
    }

    if method in offline_methods:
        if teacher_data is None and method != "csd_proto_random":
            teacher_data = prepare_teacher_cache(config, teacher_arch=teacher_arch, teacher_ckpt=teacher_ckpt)

        if method in ("csd_v41_class", "csd_v41_sample"):
            # Faithful reproduction of original CSD v4.1: uncentered, Gaussian R (r=128), fp32, shared R
            assert teacher_data is not None
            t_l2 = F.normalize(teacher_data["l2"].float(), p=2, dim=1)
            t_l3 = F.normalize(teacher_data["l3"].float(), p=2, dim=1)
            assert s_l3_dim == t_l3.shape[1], "Original CSD v4.1 requires C_S == C_T!"
            R3_shared = make_random_matrix(s_l3_dim, r, seed=seed, orthogonal=False, device=device)
            R2_shared = make_random_matrix(s_l2_dim, r, seed=seed + 1, orthogonal=False, device=device)
            phi_l3_all = t_l3 @ R3_shared.cpu()
            phi_l2_all = t_l2 @ R2_shared.cpu()
            if method == "csd_v41_class":
                labels_t = teacher_data["labels"].long()
                cf3 = torch.stack([phi_l3_all[labels_t == c].mean(0) for c in range(config.num_classes)])
                cf2 = torch.stack([phi_l2_all[labels_t == c].mean(0) for c in range(config.num_classes)])
                fp_l3_table = cf3.to(device)
                fp_l2_table = cf2.to(device)
                storage_bytes = (
                    compute_pack_bytes(cf3) + (compute_pack_bytes(cf2) if use_multi_layer else 0)
                    + compute_pack_bytes(R3_shared.cpu()) + (compute_pack_bytes(R2_shared.cpu()) if use_multi_layer else 0)
                )
            else:
                fp_l3_table = phi_l3_all.to(device)
                fp_l2_table = phi_l2_all.to(device)
                storage_bytes = (
                    compute_pack_bytes(phi_l3_all) + (compute_pack_bytes(phi_l2_all) if use_multi_layer else 0)
                    + compute_pack_bytes(R3_shared.cpu()) + (compute_pack_bytes(R2_shared.cpu()) if use_multi_layer else 0)
                )

        elif method == "csd_proto_random":
            # Sanity-check control: random orthogonal class prototypes (ZERO teacher information!)
            # Tests whether teacher geometry actually beats generic ETF/simplex prototype alignment.
            gen = torch.Generator(device="cpu").manual_seed(seed + 999)
            rand_proto = F.normalize(torch.randn(config.num_classes, r, generator=gen), p=2, dim=1)
            fp_l3_table = rand_proto.to(device)
            class_gram_T = (rand_proto @ rand_proto.T).to(device)
            anchor_profile_table = class_gram_T.clone()
            proj_l3 = ProjectorHead(s_l3_dim, r, hidden_dim=max(s_l3_dim, r)).to(device)
            extra_modules.append(proj_l3)
            storage_bytes = 0

        else:
            assert teacher_data is not None
            tr_idx_fit = train_loader.original_indices if val_fraction > 0.0 else None
            # Optional independent conditioning labels (e.g. 10% perturbed conditioning while CE/DKD stay clean)
            td_for_art = (
                {**teacher_data, "labels": cond_labels_override.detach().cpu().long()}
                if cond_labels_override is not None
                else teacher_data
            )
            cond_labels_used = td_for_art["labels"]
            artifacts = build_csd_artifacts(
                td_for_art, num_classes=config.num_classes,
                r=r, r_l2=r_l2, quant=quant, orthogonal=orthogonal, seed=eff_sketch_seed,
                top_m=top_m, center=center, use_itq=use_itq,
                use_pca_rand_orth=use_pca_rand_orth,
                train_indices=tr_idx_fit,
                whiten_beta=whiten_beta,
                feat_norm_mode=feat_norm_mode,
                save_norm_uint8=save_norm_uint8,
                class_mean_control=class_mean_control,
                residual_mode=residual_mode,
                residual_pca_mode=residual_pca_mode,
                residual_fallback=residual_fallback,
                save_classifier_readout=(
                    lam_sem_nckd > 0.0
                    or method in ("offline_mixed_logit", "offline_uniform_logit")
                ),
            )

            if method == "offline_class_kd":
                offline_logits_table = dequantize_fingerprints(artifacts["offline_class_logits"], device=device)
                storage_bytes = artifacts["storage_bytes"]["offline_class_logits"]

            elif method == "offline_sparse_kd":
                offline_logits_table = unpack_sparse_topk(artifacts["offline_sparse_logits"], device=device)
                storage_bytes = artifacts["storage_bytes"]["offline_sparse_logits"]

            elif method == "offline_resid_sparse_kd":
                rs_pack = pack_resid_sparse_topk(
                    td_for_art["logits"],
                    cond_labels_used,
                    top_m=top_m,
                    num_classes=config.num_classes,
                    fit_indices=tr_idx_fit,
                )
                offline_logits_table = unpack_resid_sparse_topk(rs_pack, labels=cond_labels_used, device=device)
                storage_bytes = compute_pack_bytes(rs_pack)

            elif method in ("offline_dist_oracle", "offline_dkd_oracle", "offline_kd_oracle", "offline_zkd_oracle"):
                if quant == "fp16":
                    raw_l = teacher_data["logits"].half()
                    offline_logits_table = raw_l.float().to(device)
                    storage_bytes = compute_pack_bytes(raw_l)
                else:
                    raw_l = teacher_data["logits"].float()
                    offline_logits_table = raw_l.to(device)
                    storage_bytes = compute_pack_bytes(raw_l)

            elif method in ("offline_mixed_logit", "offline_uniform_logit"):
                budget_b = (
                    int(target_total_bytes)
                    if target_total_bytes is not None
                    else int(artifacts["storage_bytes"]["csd_rel_l3"])
                )
                pinv_pack: dict[str, Any] | None = None
                pinv_mean_l: torch.Tensor | None = None
                extra_inv_bytes = 0
                if mixed_rebuild_features:
                    # "One message, decoded twice" (U_from_M): centered ridge pseudoinverse of J*W_T
                    # packed in INT8 (matching pack_mixed_bit_residual's row-centered logits) and
                    # deducted from the mixed-bit logit budget for strict iso-byte parity.
                    W_t = td_for_art["classifier_weight"].float().cpu()  # (K, d)
                    W_c = W_t - W_t.mean(dim=0, keepdim=True)  # J * W_T (zero column-mean)
                    d_t = W_c.shape[1]
                    gram_w = W_c.T @ W_c + 1e-4 * torch.eye(d_t, dtype=torch.float32)
                    pinv_w = torch.linalg.solve(gram_w, W_c.T)  # (d, K)
                    pinv_pack = quantize_fingerprints(pinv_w, mode="int8")
                    src_f = tr_idx_fit.cpu().long() if tr_idx_fit is not None else torch.arange(td_for_art["logits"].shape[0])
                    lg_fit = td_for_art["logits"][src_f].float()
                    lg_fit_c = lg_fit - lg_fit.mean(dim=1, keepdim=True)
                    pinv_mean_l = lg_fit_c.mean(dim=0).half()
                    extra_inv_bytes = compute_pack_bytes(pinv_pack) + compute_pack_bytes(pinv_mean_l)
                    budget_b = max(budget_b - extra_inv_bytes, 1024)

                u_bits = (2 if mixed_uniform_bits is None else int(mixed_uniform_bits)) if method == "offline_uniform_logit" else None
                m_pack = pack_mixed_bit_residual(
                    td_for_art["logits"],
                    cond_labels_used,
                    target_total_bytes=budget_b,
                    num_classes=config.num_classes,
                    fit_indices=tr_idx_fit,
                    center_rows=True,
                    max_bits=mixed_max_bits,
                    uniform_bits=u_bits,
                    use_class_residual=mixed_use_class_residual,
                )
                offline_logits_table = unpack_mixed_bit_residual(
                    m_pack, labels=cond_labels_used, device=device,
                )
                storage_bytes = compute_pack_bytes(m_pack) + extra_inv_bytes
                if mixed_rebuild_features and pinv_pack is not None and pinv_mean_l is not None:
                    pinv_hat = dequantize_fingerprints(pinv_pack, device=device)  # (d, K)
                    ml_dev = pinv_mean_l.to(device=device, dtype=torch.float32).unsqueeze(0)
                    f_rec = (offline_logits_table - ml_dev) @ pinv_hat.T  # (N, d)
                    fit_rows_dev = train_loader.original_indices.to(device=device, dtype=torch.long)
                    f_rms = f_rec[fit_rows_dev].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
                    fp_l3_table = f_rec / f_rms
                    if bussgang_mode != "none" and lam_bussgang > 0.0:
                        bussgang_proj_l3 = BussgangProjector(
                            s_l3_dim, fp_l3_table.shape[1], exact_orth=bussgang_exact_orth,
                            orth_param=bussgang_orth_param, use_bias=bussgang_use_bias,
                        ).to(device)
                        extra_modules.append(bussgang_proj_l3)
                        bussgang_alpha_l3 = 1.0

            elif method == "csd_proto":
                ca = artifacts["class_artifacts"]
                fp_l3_table = dequantize_fingerprints(ca["fp_l3"], device=device)
                class_gram_T = dequantize_fingerprints(ca["class_gram"], device=device)
                anchor_profile_table = dequantize_fingerprints(ca["class_anchor_profile"], device=device)
                if use_projector:
                    proj_l3 = ProjectorHead(s_l3_dim, r, hidden_dim=max(s_l3_dim, r)).to(device)
                    extra_modules.append(proj_l3)
                else:
                    R3_shared = make_random_matrix(s_l3_dim, r, seed=seed, orthogonal=orthogonal, device=device)
                if use_multi_layer:
                    fp_l2_table = dequantize_fingerprints(ca["fp_l2"], device=device)
                    if use_projector:
                        proj_l2 = ProjectorHead(s_l2_dim, r).to(device)
                        extra_modules.append(proj_l2)
                    else:
                        R2_shared = make_random_matrix(s_l2_dim, r, seed=seed + 1, orthogonal=orthogonal, device=device)
                    storage_bytes = artifacts["storage_bytes"]["csd_proto_full"]
                else:
                    storage_bytes = artifacts["storage_bytes"]["csd_proto_l3_only"]

            elif method == "csd_rel":
                sja = artifacts["sample_jl_artifacts"]
                fp_l3_table, readout_logits_table = reconstruct_l3_sketches(
                    sja,
                    labels=cond_labels_used,
                    device=device,
                    residual_boost=residual_boost,
                    residual_control=residual_control,
                    shuffle_seed=eff_sketch_seed,
                    train_indices=tr_idx_fit,
                )
                if nullspace_control in ("shuffle", "drop") and "classifier_readout" in sja:
                    # Classifier-nullspace intervention: modify ONLY P_perp h_i in the exact nullspace
                    # of the class-centered decoded classifier J_K W_proj, leaving readout_logits_table
                    # (and every teacher softmax distribution) bit-for-bit unchanged!
                    w_dec = dequantize_fingerprints(sja["classifier_readout"]["W_proj"], device="cpu").double()
                    w_cent = w_dec - w_dec.mean(dim=0, keepdim=True)  # (K, r)
                    _, s_vals, vt_mat = torch.linalg.svd(w_cent, full_matrices=True)
                    rank_w = int((s_vals > 1e-6 * s_vals[0].clamp(min=1e-12)).sum().item())
                    if rank_w < w_cent.shape[1]:
                        v_null = vt_mat[rank_w:, :].T.float().to(device)  # (r, r - rank_w)
                        p_null = v_null @ v_null.T  # exact orthogonal projector onto ker(J_K W_proj)
                        h_null = fp_l3_table @ p_null
                        if nullspace_control == "drop":
                            fp_l3_table = fp_l3_table - h_null
                        else:
                            y_cpu = teacher_data["labels"].detach().cpu().long()
                            idx_pool = tr_idx_fit.detach().cpu().long() if tr_idx_fit is not None else torch.arange(len(y_cpu))
                            gen_ns = torch.Generator(device="cpu").manual_seed(eff_sketch_seed + 909)
                            h_null_shuf = h_null.clone()
                            for c in range(config.num_classes):
                                c_rows = idx_pool[y_cpu[idx_pool] == c]
                                if len(c_rows) > 1:
                                    perm = c_rows[torch.randperm(len(c_rows), generator=gen_ns)]
                                    h_null_shuf[c_rows.to(device)] = h_null[perm.to(device)]
                            fp_l3_table = fp_l3_table + (h_null_shuf - h_null)
                elif nullspace_control not in ("none", "shuffle", "drop"):
                    raise ValueError(f"Unknown nullspace_control: {nullspace_control}")
                if residual_mode == "class_residual":
                    rel_is_1bit = False
                if "norm_l3" in sja:
                    norm_l3_table = dequantize_norms_uint8(sja["norm_l3"], device=device)
                if lsh_batch_bits > 0 and is_1bit:
                    train_loader.set_lsh_batching(fp_l3_table, bits=lsh_batch_bits, cluster_k=4)
                if use_multi_layer:
                    fp_l2_table = dequantize_fingerprints(sja["l2"], device=device)
                    storage_bytes = artifacts["storage_bytes"]["csd_rel_multi"]
                elif residual_mode == "class_residual" and residual_control == "centroid_only":
                    storage_bytes = artifacts["storage_bytes"]["csd_rel_l3_centroids_only"]
                    if "classifier_readout" in sja:
                        storage_bytes += compute_pack_bytes(sja["classifier_readout"])
                elif lam_rel <= 0.0 and lam_bussgang <= 0.0 and "csd_rel_l3_readout_only" in artifacts["storage_bytes"]:
                    storage_bytes = artifacts["storage_bytes"]["csd_rel_l3_readout_only"]
                else:
                    storage_bytes = artifacts["storage_bytes"]["csd_rel_l3"]
                # Global per-coordinate target statistics fit strictly on training rows (0 extra disk bytes)
                fit_rows_dev = train_loader.original_indices.to(device=device, dtype=torch.long)
                t3_fit = fp_l3_table[fit_rows_dev]
                t_l3_global_stats = (
                    t3_fit.mean(dim=0, keepdim=True),
                    t3_fit.var(dim=0, unbiased=False, keepdim=True).add(1e-5).sqrt(),
                )
                if fp_l2_table is not None:
                    t2_fit = fp_l2_table[fit_rows_dev]
                    t_l2_global_stats = (
                        t2_fit.mean(dim=0, keepdim=True),
                        t2_fit.var(dim=0, unbiased=False, keepdim=True).add(1e-5).sqrt(),
                    )
                if use_rel_head:
                    rel_head_l3 = ResidualRelHead(s_l3_dim).to(device)
                    extra_modules.append(rel_head_l3)
                if bussgang_mode != "none" and lam_bussgang > 0.0:
                    if bussgang_proj_type == "mlp":
                        bussgang_proj_l3 = MLPProjector(s_l3_dim, fp_l3_table.shape[1]).to(device)
                    else:
                        bussgang_proj_l3 = BussgangProjector(
                            s_l3_dim, fp_l3_table.shape[1], exact_orth=bussgang_exact_orth,
                            orth_param=bussgang_orth_param, use_bias=bussgang_use_bias,
                        ).to(device)
                    extra_modules.append(bussgang_proj_l3)
                    if bussgang_alpha_override is not None:
                        bussgang_alpha_l3 = float(bussgang_alpha_override)
                    elif bussgang_auto_alpha:
                        bussgang_alpha_l3 = math.sqrt((2.0 / math.pi) * float(artifacts.get("energy_l3", 1.0)))
                    elif not is_1bit:
                        bussgang_alpha_l3 = 1.0
                    if bussgang_multi_layer and use_multi_layer and fp_l2_table is not None:
                        if bussgang_proj_type == "mlp":
                            bussgang_proj_l2 = MLPProjector(s_l2_dim, fp_l2_table.shape[1]).to(device)
                        else:
                            bussgang_proj_l2 = BussgangProjector(
                                s_l2_dim, fp_l2_table.shape[1], exact_orth=bussgang_exact_orth,
                                orth_param=bussgang_orth_param, use_bias=bussgang_use_bias,
                            ).to(device)
                        extra_modules.append(bussgang_proj_l2)
                        if bussgang_alpha_override is not None:
                            bussgang_alpha_l2 = float(bussgang_alpha_override)
                        elif bussgang_auto_alpha:
                            bussgang_alpha_l2 = math.sqrt((2.0 / math.pi) * float(artifacts.get("energy_l2", 1.0)))
                        elif not is_1bit:
                            bussgang_alpha_l2 = 1.0

            elif method == "csd_sample_proj":
                sja = artifacts["sample_jl_artifacts"]
                fp_l3_table = dequantize_fingerprints(sja["l3"], device=device)
                if use_projector:
                    proj_l3 = ProjectorHead(s_l3_dim, r, hidden_dim=max(s_l3_dim, r)).to(device)
                    extra_modules.append(proj_l3)
                else:
                    R3_shared = make_random_matrix(s_l3_dim, r, seed=seed, orthogonal=orthogonal, device=device)
                storage_bytes = artifacts["storage_bytes"]["csd_rel_l3"]

            elif method == "csd_anchor_sample":
                anchor_profile_table = unpack_sparse_topk(artifacts["sample_anchor_artifacts"]["sparse_anchor"], device=device)
                class_gram_T = dequantize_fingerprints(artifacts["class_artifacts"]["class_gram"], device=device)
                storage_bytes = (
                    artifacts["storage_bytes"]["csd_anchor_sparse"]
                    + compute_pack_bytes(artifacts["class_artifacts"]["class_gram"])
                )

            elif method == "csd_pp":
                sja = artifacts["sample_jl_artifacts"]
                ca = artifacts["class_artifacts"]
                fp_l3_table = dequantize_fingerprints(sja["l3"], device=device)
                class_gram_T = dequantize_fingerprints(ca["class_gram"], device=device)
                anchor_profile_table = unpack_sparse_topk(artifacts["sample_anchor_artifacts"]["sparse_anchor"], device=device)
                if use_projector:
                    proj_l3 = ProjectorHead(s_l3_dim, r, hidden_dim=max(s_l3_dim, r)).to(device)
                    extra_modules.append(proj_l3)
                storage_bytes = artifacts["storage_bytes"]["csd_pp_full"]

            elif method in ("csd_hybrid", "csd_dkd_hybrid"):
                sja = artifacts["sample_jl_artifacts"]
                fp_l3_table = dequantize_fingerprints(sja["l3"], device=device)
                offline_logits_table = unpack_sparse_topk(artifacts["offline_sparse_logits"], device=device)
                storage_bytes = (
                    artifacts["storage_bytes"]["csd_rel_l3"]
                    + artifacts["storage_bytes"]["offline_sparse_logits"]
                )
                if use_multi_layer:
                    fp_l2_table = dequantize_fingerprints(sja["l2"], device=device)
                    storage_bytes = (
                        artifacts["storage_bytes"]["csd_rel_multi"]
                        + artifacts["storage_bytes"]["offline_sparse_logits"]
                    )

    student = _maybe_compile(raw_student, config)
    base_lr = lr_override if lr_override is not None else config.lr
    extra_params: list[torch.nn.Parameter] = []
    for m in extra_modules:
        extra_params.extend(list(m.parameters()))

    if extra_params and (proj_weight_decay is not None or proj_lr_mult != 1.0):
        param_groups: list[dict[str, Any]] = [
            {"params": list(raw_student.parameters()), "lr": base_lr, "weight_decay": config.weight_decay},
            {
                "params": extra_params,
                "lr": base_lr * proj_lr_mult,
                "weight_decay": config.weight_decay if proj_weight_decay is None else proj_weight_decay,
            },
        ]
        optimizer = optim.SGD(param_groups, momentum=config.momentum)
    else:
        params = list(raw_student.parameters()) + extra_params
        optimizer = optim.SGD(
            params, lr=base_lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    scheduler = _build_scheduler(optimizer, epochs, config, lr_schedule=lr_schedule)

    # EMA feature means for stable centering across mini-batches
    ema_mean_l3 = torch.zeros(1, s_l3_dim, device=device)
    ema_mean_l2 = torch.zeros(1, s_l2_dim, device=device)
    ema_t_mean_l3 = None
    if online_teacher is not None and method in ("sp_online", "sp_dual_online"):
        ema_t_mean_l3 = torch.zeros(1, online_teacher.feature_dims[1], device=device)
    ema_initialized = False
    ema_momentum = 0.9

    # Optional zero-disk-storage FIFO relational memory queue
    rel_queue_l3: SimHashRelationalQueue | None = None
    if queue_size > 0 and fp_l3_table is not None:
        rel_queue_l3 = SimHashRelationalQueue(queue_size, s_l3_dim, fp_l3_table.shape[1], device=device)

    # Optional zero-byte global prototype sketches computed directly from raw 1-bit sketch table
    t_proto_sketches: torch.Tensor | None = None
    ema_s_centroids: torch.Tensor | None = None
    ema_s_seen: torch.Tensor | None = None
    if method == "csd_rel" and proto_mode != "none" and lam_proto > 0.0 and fp_l3_table is not None:
        t_proto_sketches = build_zero_byte_sketch_prototypes(
            fp_l3_table[train_loader.original_indices], train_loader.labels, config.num_classes,
        )
        if proto_mode == "ema":
            ema_s_centroids = torch.zeros(config.num_classes, s_l3_dim, device=device)
            ema_s_seen = torch.zeros(config.num_classes, dtype=torch.bool, device=device)

    # Optional zero-byte unsupervised Hamming k-NN sketch denoising (computed once at startup)
    if method == "csd_rel" and denoise_knn > 0 and is_1bit and fp_l3_table is not None:
        fp_l3_table = denoise_1bit_sketches(
            fp_l3_table, k=denoise_knn, tau=denoise_tau,
            train_indices=train_loader.original_indices,
        )
        if fp_l2_table is not None:
            fp_l2_table = denoise_1bit_sketches(
                fp_l2_table, k=denoise_knn, tau=denoise_tau,
                train_indices=train_loader.original_indices,
            )
        rel_is_1bit = False

    history: dict[str, Any] = {
        "method": method, "tag": tag or method,
        "student_arch": student_arch, "teacher_arch": teacher_arch,
        "seed": seed, "sketch_seed": eff_sketch_seed, "epochs": epochs, "r": r, "quant": quant,
        "storage_bytes": storage_bytes, "storage_str": format_bytes(storage_bytes),
        "teacher_forwards_train": teacher_forwards_train,
        "student_params": count_parameters(raw_student),
        "train_loss": [], "train_acc": [], "val_acc": [], "fp_alignment": [],
        "ce_loss": [], "rel_loss": [], "pt_loss": [], "sem_loss": [], "norm_corr": [],
    }
    best_acc = 0.0
    best_state = None
    start_epoch = 1

    # Optional mid-training checkpoint resume (enables exact trajectory branching e.g. at Ep 150)
    if resume_from_path is not None and os.path.exists(resume_from_path):
        ckpt = torch.load(resume_from_path, map_location="cpu", weights_only=False)
        raw_student.load_state_dict(ckpt["student"])
        for m, sd in zip(extra_modules, ckpt["extra_modules"]):
            m.load_state_dict(sd)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        ema_mean_l3.copy_(ckpt["ema_mean_l3"].to(device))
        ema_mean_l2.copy_(ckpt["ema_mean_l2"].to(device))
        ema_initialized = bool(ckpt["ema_initialized"])
        best_acc = float(ckpt["best_acc"])
        best_state = ckpt["best_state"]
        start_epoch = int(ckpt["epoch"]) + 1
        for k_h in ("train_loss", "train_acc", "val_acc", "fp_alignment", "ce_loss", "rel_loss", "pt_loss", "sem_loss", "norm_corr"):
            if k_h in ckpt.get("history", {}):
                history[k_h] = list(ckpt["history"][k_h])
        if "cpu_rng" in ckpt:
            torch.set_rng_state(ckpt["cpu_rng"])
        if device.type == "mps" and "mps_rng" in ckpt and ckpt["mps_rng"] is not None:
            torch.mps.set_rng_state(ckpt["mps_rng"])
        elif device.type == "cuda" and "cuda_rng" in ckpt and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"])

    sync_device(device)
    t_start = time.time()
    epoch_times: list[float] = []

    for epoch in range(start_epoch, epochs + 1):
        sync_device(device)
        t_ep = time.time()
        student.train()
        for m in extra_modules:
            m.train()

        # Linear warmup + optional late-epoch cosine distillation relaxation
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            warm_scale = epoch / float(warmup_epochs)
        else:
            warm_scale = 1.0
        if distill_decay_end > distill_decay_start > 0 and epoch >= distill_decay_start:
            prog = min(max((epoch - distill_decay_start) / float(distill_decay_end - distill_decay_start), 0.0), 1.0)
            dec = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = 1.0
        pt_scale = warm_scale * (distill_pt_min + (1.0 - distill_pt_min) * dec)
        rel_scale = warm_scale * (distill_rel_min + (1.0 - distill_rel_min) * dec)
        sem_scale = warm_scale * (distill_sem_min + (1.0 - distill_sem_min) * dec)

        r_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        r_ce_t = torch.zeros((), device=device, dtype=torch.float32)
        r_rel_t = torch.zeros((), device=device, dtype=torch.float32)
        r_pt_t = torch.zeros((), device=device, dtype=torch.float32)
        r_sem_t = torch.zeros((), device=device, dtype=torch.float32)
        r_fp_t = torch.zeros((), device=device, dtype=torch.float32)
        r_ncorr_t = torch.zeros((), device=device, dtype=torch.float32)
        correct_t = torch.zeros((), device=device, dtype=torch.long)
        r_fp_sim, total = 0.0, 0

        for batch in train_loader:
            if needs_index:
                x, y, idx = batch
            else:
                x, y = batch
                idx = None

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device.type, dtype=config.amp_dtype,
                enabled=config.use_amp and device.type in ("cuda", "mps"),
            ):
                if method in (
                    "baseline", "label_smooth", "kd_online", "zkd_online", "dist_online",
                    "dkd_online", "offline_class_kd", "offline_sparse_kd", "offline_resid_sparse_kd",
                    "offline_dist_oracle", "offline_dkd_oracle", "offline_kd_oracle", "offline_zkd_oracle",
                ) or (
                    method in ("offline_mixed_logit", "offline_uniform_logit")
                    and lam_rel <= 0.0 and not mixed_rebuild_features
                ):
                    logits = student(x)
                    f_l2 = f_l3 = None
                elif use_multi_layer and method in ("csd_v41_class", "csd_v41_sample", "csd_proto", "csd_rel", "csd_hybrid", "csd_dkd_hybrid"):
                    logits, fmap_l2, fmap_l3 = student(x, return_features="multi")
                    f_l2 = F.adaptive_avg_pool2d(fmap_l2, (1, 1)).flatten(1)
                    f_l3 = F.adaptive_avg_pool2d(fmap_l3, (1, 1)).flatten(1)
                else:
                    logits, fmap_l3 = student(x, return_features=True)
                    f_l3 = F.adaptive_avg_pool2d(fmap_l3, (1, 1)).flatten(1)
                    f_l2 = None

            # Compute losses in fp32 for full numerical stability
            logits_f = logits.float()
            f_l3_f = f_l3.float() if f_l3 is not None else None
            f_l2_f = f_l2.float() if f_l2 is not None else None

            # Update EMA feature means for centering
            if f_l3_f is not None and center:
                with torch.no_grad():
                    bm3 = f_l3_f.mean(dim=0, keepdim=True)
                    if not ema_initialized:
                        ema_mean_l3.copy_(bm3)
                        if f_l2_f is not None:
                            ema_mean_l2.copy_(f_l2_f.mean(dim=0, keepdim=True))
                        ema_initialized = True
                    else:
                        ema_mean_l3.mul_(ema_momentum).add_(bm3, alpha=1.0 - ema_momentum)
                        if f_l2_f is not None:
                            ema_mean_l2.mul_(ema_momentum).add_(f_l2_f.mean(dim=0, keepdim=True), alpha=1.0 - ema_momentum)

            fp_sim_val = 0.0

            if method == "baseline":
                loss = F.cross_entropy(logits_f, y)

            elif method == "label_smooth":
                loss = F.cross_entropy(logits_f, y, label_smoothing=0.1)

            elif method == "kd_online":
                assert online_teacher is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        t_logits = online_teacher(x).float()
                ce = F.cross_entropy(logits_f, y)
                kd = F.kl_div(
                    F.log_softmax(logits_f / kd_temp, dim=1),
                    F.softmax(t_logits / kd_temp, dim=1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp)
                loss = (1.0 - kd_alpha) * ce + kd_alpha * kd

            elif method == "zkd_online":
                assert online_teacher is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        t_logits = online_teacher(x).float()
                ce = F.cross_entropy(logits_f, y)
                loss = ce + (warm_scale * kd_alpha) * zkd_loss_fn(logits_f, t_logits, T=kd_temp)

            elif method == "dist_online":
                assert online_teacher is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        t_logits = online_teacher(x).float()
                ce = F.cross_entropy(logits_f, y)
                dist = dist_loss_fn(logits_f, t_logits, T=kd_temp, beta=dist_beta, gamma=dist_gamma, scale_by_t2=dist_scale_t2)
                loss = ce + dist

            elif method == "dkd_online":
                assert online_teacher is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        t_logits = online_teacher(x).float()
                ce = F.cross_entropy(logits_f, y)
                dkd = dkd_loss_fn(logits_f, t_logits, y, T=kd_temp, alpha=dkd_alpha, beta=dkd_beta)
                loss = ce + warm_scale * dkd

            elif method == "crd_online":
                assert online_teacher is not None and f_l3_f is not None and crd_criterion is not None and idx is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        _, t_fmap = online_teacher(x, return_features=True)
                    t_pooled = F.adaptive_avg_pool2d(t_fmap.float(), (1, 1)).flatten(1)
                ce = F.cross_entropy(logits_f, y)
                loss = ce + crd_beta * crd_criterion(f_l3_f, t_pooled, idx)

            elif method == "rkd_online":
                assert online_teacher is not None and f_l3_f is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        _, t_fmap = online_teacher(x, return_features=True)
                    t_pooled = F.adaptive_avg_pool2d(t_fmap.float(), (1, 1)).flatten(1)
                ce = F.cross_entropy(logits_f, y)
                loss = ce + rkd_loss_fn(f_l3_f, t_pooled, w_dist=25.0, w_angle=50.0)

            elif method == "fitnet_online":
                assert online_teacher is not None and f_l3_f is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        _, t_fmap = online_teacher(x, return_features=True)
                    t_pooled = F.adaptive_avg_pool2d(t_fmap.float(), (1, 1)).flatten(1)
                ce = F.cross_entropy(logits_f, y)
                s_aligned = extra_modules[0](f_l3_f) if extra_modules else f_l3_f
                loss = ce + fitnet_beta * F.mse_loss(s_aligned, t_pooled)

            elif method == "tung_sp_online":
                # True Similarity-Preserving KD (Tung & Mori, ICCV 2019): uncentered row-L2-normalized Gram Frobenius
                assert online_teacher is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        _, t_fmap = online_teacher(x, return_features=True)
                ce = F.cross_entropy(logits_f, y)
                loss = ce + tung_sp_gamma * tung_sp_loss_fn(fmap_l3.float(), t_fmap.float())

            elif method in ("sp_online", "sp_dual_online"):
                # Online FP32 Relational (Same Loss): full-precision live teacher using the exact
                # centered KL+MSE relational objective (and optional orthogonal head for sp_dual_online).
                assert online_teacher is not None and f_l3_f is not None
                with torch.no_grad():
                    with torch.autocast(
                        device.type, dtype=config.amp_dtype,
                        enabled=config.use_amp and device.type in ("cuda", "mps"),
                    ):
                        _, t_fmap = online_teacher(x, return_features=True)
                    t_pooled = F.adaptive_avg_pool2d(t_fmap.float(), (1, 1)).flatten(1)
                    if center and ema_t_mean_l3 is not None:
                        tm = t_pooled.mean(dim=0, keepdim=True)
                        if epoch == 1 and total == 0:
                            ema_t_mean_l3.copy_(tm)
                        else:
                            ema_t_mean_l3.mul_(ema_momentum).add_(tm, alpha=1.0 - ema_momentum)
                        t_norm = center_and_normalize(t_pooled, ema_t_mean_l3)
                    else:
                        t_norm = F.normalize(t_pooled, p=2, dim=1)
                ce = F.cross_entropy(logits_f, y)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None) if center else F.normalize(f_l3_f, p=2, dim=1)
                l_rel = csd_jl_relational_loss(
                    s3_norm, t_norm, is_1bit=False, tau=tau_rel,
                    kl_weight=rel_kl_weight, mse_weight=rel_mse_weight,
                )
                loss = ce + (warm_scale * lam_rel) * l_rel
                if method == "sp_dual_online" and lam_bussgang > 0.0:
                    bg_proj_on = extra_modules[0]
                    assert isinstance(bg_proj_on, BussgangProjector)
                    bg_mode_on = bussgang_mode if bussgang_mode != "none" else "orth_mse"
                    l_bg = bussgang_1bit_loss(
                        bg_proj_on, s3_norm, t_norm,
                        mode=bg_mode_on, orth_weight=bussgang_orth_weight,
                        bussgang_alpha=1.0,
                    )
                    loss = loss + (warm_scale * lam_bussgang) * l_bg

            elif method == "offline_class_kd":
                assert offline_logits_table is not None
                t_logits = offline_logits_table[y]
                lmode = "kd" if offline_logit_loss == "default" else offline_logit_loss
                loss = _compute_offline_logit_loss(
                    logits_f, t_logits, y, lmode, kd_temp, kd_alpha,
                    dkd_alpha, dkd_beta, dist_beta, dist_gamma, dist_scale_t2, warm_scale,
                )

            elif method in ("offline_sparse_kd", "offline_resid_sparse_kd"):
                assert offline_logits_table is not None and idx is not None
                t_logits = offline_logits_table[idx]
                lmode = "kd" if offline_logit_loss == "default" else offline_logit_loss
                loss = _compute_offline_logit_loss(
                    logits_f, t_logits, y, lmode, kd_temp, kd_alpha,
                    dkd_alpha, dkd_beta, dist_beta, dist_gamma, dist_scale_t2, warm_scale,
                )

            elif method in ("offline_dist_oracle", "offline_dkd_oracle", "offline_kd_oracle", "offline_zkd_oracle", "offline_mixed_logit", "offline_uniform_logit"):
                assert offline_logits_table is not None and idx is not None
                t_logits = offline_logits_table[idx]
                default_map = {
                    "offline_dist_oracle": "dist",
                    "offline_dkd_oracle": "dkd",
                    "offline_kd_oracle": "kd",
                    "offline_zkd_oracle": "zkd",
                    "offline_mixed_logit": "zkd",
                    "offline_uniform_logit": "zkd",
                }
                lmode = default_map[method] if offline_logit_loss == "default" else offline_logit_loss
                loss = _compute_offline_logit_loss(
                    logits_f, t_logits, y, lmode, kd_temp, kd_alpha,
                    dkd_alpha, dkd_beta, dist_beta, dist_gamma, dist_scale_t2, warm_scale,
                )
                if method in ("offline_mixed_logit", "offline_uniform_logit") and f_l3_f is not None:
                    bs_cur = y.size(0)
                    if mixed_rebuild_features and fp_l3_table is not None:
                        t_feat_rec = fp_l3_table[idx]
                        s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                        if lam_rel > 0.0:
                            l_rel_m = csd_jl_relational_loss(
                                s3_norm, t_feat_rec, is_1bit=False, tau=tau_rel, mse_weight=1.0,
                            )
                            loss = loss + (rel_scale * lam_rel) * l_rel_m
                            r_rel_t += l_rel_m.detach() * bs_cur
                        if bussgang_proj_l3 is not None and bussgang_mode != "none" and lam_bussgang > 0.0:
                            s3_bg = (f_l3_f - ema_mean_l3) if (student_bg_norm == "center_raw" and center) else s3_norm
                            l_bg_m = bussgang_1bit_loss(
                                bussgang_proj_l3, s3_bg, t_feat_rec,
                                mode=bussgang_mode, orth_weight=bussgang_orth_weight,
                                bussgang_alpha=bussgang_alpha_l3,
                            )
                            loss = loss + (pt_scale * lam_bussgang) * l_bg_m
                            r_pt_t += l_bg_m.detach() * bs_cur
                    elif lam_rel > 0.0:
                        # M+Rel competitor: relational Gram alignment on centered reconstructed logits
                        s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                        t_lg_norm = center_and_normalize(t_logits, None)
                        l_rel_m = csd_jl_relational_loss(
                            s3_norm, t_lg_norm, is_1bit=False, tau=tau_rel, mse_weight=1.0,
                        )
                        loss = loss + (warm_scale * lam_rel) * l_rel_m
                        r_rel_t += l_rel_m.detach() * bs_cur

            elif method in ("csd_v41_class", "csd_v41_sample"):
                assert f_l3_f is not None and R3_shared is not None and fp_l3_table is not None
                ce = F.cross_entropy(logits_f, y)
                phi_s3 = F.normalize(f_l3_f, p=2, dim=1) @ R3_shared
                target3 = fp_l3_table[y] if method == "csd_v41_class" else fp_l3_table[idx]
                d3, sim3 = csd_projected_cosine_loss(phi_s3, target3)
                distil = d3
                fp_sim_val = sim3
                if use_multi_layer and f_l2_f is not None and R2_shared is not None and fp_l2_table is not None:
                    phi_s2 = F.normalize(f_l2_f, p=2, dim=1) @ R2_shared
                    target2 = fp_l2_table[y] if method == "csd_v41_class" else fp_l2_table[idx]
                    d2, sim2 = csd_projected_cosine_loss(phi_s2, target2)
                    distil = distil + l2_weight * d2
                    fp_sim_val = 0.5 * (sim3 + sim2)
                loss = ce + (warm_scale * lam_proj) * distil

            elif method in ("csd_proto", "csd_proto_random"):
                assert f_l3_f is not None and fp_l3_table is not None
                assert anchor_profile_table is not None and class_gram_T is not None
                ce = F.cross_entropy(logits_f, y)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)

                # 1. Centered projected class-prototype alignment
                if proj_l3 is not None:
                    phi_s3 = proj_l3(s3_norm)
                else:
                    assert R3_shared is not None
                    phi_s3 = s3_norm @ R3_shared
                l_proj, fp_sim_val = csd_projected_cosine_loss(phi_s3, fp_l3_table[y])

                if use_multi_layer and f_l2_f is not None and fp_l2_table is not None:
                    s2_norm = center_and_normalize(f_l2_f, ema_mean_l2 if center else None)
                    phi_s2 = proj_l2(s2_norm) if proj_l2 is not None else (s2_norm @ R2_shared)
                    l_proj2, sim2 = csd_projected_cosine_loss(phi_s2, fp_l2_table[y])
                    l_proj = l_proj + l2_weight * l_proj2
                    fp_sim_val = 0.5 * (fp_sim_val + sim2)

                # 2. Prototype-anchored semantic similarity KL + classifier Gram alignment
                w_s = _get_classifier_weight(raw_student).float()
                l_anchor = csd_anchor_semantic_loss(
                    s3_norm, w_s, anchor_profile_table[y],
                    t_class_gram=class_gram_T, tau=tau_anchor, gram_weight=gram_weight,
                )

                loss = ce + warm_scale * (lam_proj * l_proj + lam_anchor * l_anchor)

            elif method == "csd_rel":
                assert f_l3_f is not None and fp_l3_table is not None and idx is not None
                ce = F.cross_entropy(logits_f, y)
                if feat_norm_mode == "layer_norm":
                    s3_norm = F.layer_norm(f_l3_f, (f_l3_f.shape[1],)) / math.sqrt(float(f_l3_f.shape[1]))
                elif center:
                    s3_norm = center_and_normalize(f_l3_f, ema_mean_l3)
                else:
                    s3_norm = F.normalize(f_l3_f, p=2, dim=1)
                s3_rel = rel_head_l3(s3_norm) if rel_head_l3 is not None else s3_norm
                t3_batch = fp_l3_table[idx]
                loss = ce
                bs_cur = x.size(0)
                r_ce_t += ce.detach() * bs_cur
                if lam_rel > 0.0 and rel_scale > 0.0:
                    sq, tq = rel_queue_l3.get() if (rel_queue_l3 is not None and epoch > 5) else (None, None)
                    l_rel = csd_jl_relational_loss(
                        s3_rel, t3_batch, is_1bit=rel_is_1bit, tau=tau_rel,
                        kl_weight=rel_kl_weight, mse_weight=rel_mse_weight,
                        corr_weight=rel_corr_weight, snr_weight=rel_snr_weight,
                        s_queue=sq, t_queue=tq,
                    )
                    if rel_queue_l3 is not None:
                        rel_queue_l3.enqueue(s3_rel, t3_batch)
                    if use_multi_layer and eff_l2_rel_weight > 0.0 and f_l2_f is not None and fp_l2_table is not None:
                        if feat_norm_mode == "layer_norm":
                            s2_norm = F.layer_norm(f_l2_f, (f_l2_f.shape[1],)) / math.sqrt(float(f_l2_f.shape[1]))
                        else:
                            s2_norm = center_and_normalize(f_l2_f, ema_mean_l2 if center else None) if center else F.normalize(f_l2_f, p=2, dim=1)
                        l_rel2 = csd_jl_relational_loss(
                            s2_norm, fp_l2_table[idx], is_1bit=is_1bit, tau=tau_rel,
                            kl_weight=rel_kl_weight, mse_weight=rel_mse_weight,
                        )
                        l_rel = l_rel + eff_l2_rel_weight * l_rel2
                    loss = loss + (rel_scale * lam_rel) * l_rel
                    r_rel_t += l_rel.detach() * bs_cur

                if bussgang_proj_l3 is not None and lam_bussgang > 0.0 and pt_scale > 0.0:
                    if student_bg_norm == "center_unnorm":
                        d3 = (f_l3_f - ema_mean_l3) if center else f_l3_f
                        s_rms = d3.norm(p=2, dim=1).pow(2).mean().sqrt().detach().clamp(min=1e-6)
                        s_bg = d3 / s_rms
                    elif student_bg_norm == "layer_norm":
                        s_bg = F.layer_norm(f_l3_f, (f_l3_f.shape[1],)) / math.sqrt(float(f_l3_f.shape[1]))
                    elif student_bg_norm == "raw":
                        s_bg = f_l3_f
                    elif student_bg_norm == "center_raw":
                        s_bg = (f_l3_f - ema_mean_l3) if center else f_l3_f
                    elif bussgang_unnorm:
                        s_bg = (f_l3_f - ema_mean_l3) if center else f_l3_f
                    else:
                        s_bg = s3_norm
                    batch_norms = norm_l3_table[idx] if norm_l3_table is not None else None
                    l_bg = bussgang_1bit_loss(
                        bussgang_proj_l3, s_bg, t3_batch,
                        mode=bussgang_mode, orth_weight=bussgang_orth_weight,
                        bussgang_alpha=bussgang_alpha_l3,
                        bce_temp=bussgang_bce_temp,
                        target_norms=batch_norms,
                        target_stats=t_l3_global_stats,
                    )
                    # Lightweight zero-sync alignment & norm-correlation diagnostics
                    with torch.no_grad():
                        z_s_diag = bussgang_proj_l3(s_bg.detach())
                        r_fp_t += F.cosine_similarity(z_s_diag, t3_batch, dim=1, eps=1e-8).mean() * bs_cur
                        sn = (f_l3_f.detach() - ema_mean_l3).norm(p=2, dim=1)
                        tn = t3_batch.norm(p=2, dim=1)
                        sn_c = sn - sn.mean()
                        tn_c = tn - tn.mean()
                        denom = (sn_c.norm() * tn_c.norm()).clamp(min=1e-8)
                        r_ncorr_t += ((sn_c * tn_c).sum() / denom) * bs_cur
                    if bussgang_proj_l2 is not None and f_l2_f is not None and fp_l2_table is not None:
                        if student_bg_norm == "raw":
                            s2_bg = f_l2_f
                        elif student_bg_norm == "center_raw":
                            s2_bg = (f_l2_f - ema_mean_l2) if center else f_l2_f
                        elif student_bg_norm == "layer_norm" or feat_norm_mode == "layer_norm":
                            s2_bg = F.layer_norm(f_l2_f, (f_l2_f.shape[1],)) / math.sqrt(float(f_l2_f.shape[1]))
                        elif student_bg_norm == "center_unnorm":
                            d2 = (f_l2_f - ema_mean_l2) if center else f_l2_f
                            s2_rms = d2.norm(p=2, dim=1).pow(2).mean().sqrt().detach().clamp(min=1e-6)
                            s2_bg = d2 / s2_rms
                        else:
                            s2_bg = center_and_normalize(f_l2_f, ema_mean_l2 if center else None) if center else F.normalize(f_l2_f, p=2, dim=1)
                        l_bg2 = bussgang_1bit_loss(
                            bussgang_proj_l2, s2_bg, fp_l2_table[idx],
                            mode=bussgang_mode, orth_weight=bussgang_orth_weight,
                            bussgang_alpha=bussgang_alpha_l2,
                            bce_temp=bussgang_bce_temp,
                            target_stats=t_l2_global_stats,
                        )
                        l_bg = l_bg + l2_weight * l_bg2
                    loss = loss + (pt_scale * lam_bussgang) * l_bg
                    r_pt_t += l_bg.detach() * bs_cur

                if readout_logits_table is not None and lam_sem_nckd > 0.0 and sem_scale > 0.0:
                    z_hat_b = readout_logits_table[idx]
                    if sem_loss_mode == "dkd":
                        l_sem = dkd_loss_fn(logits_f, z_hat_b, y, T=sem_nckd_temp, alpha=sem_dkd_alpha, beta=sem_dkd_beta)
                    elif sem_loss_mode == "zdkd":
                        l_sem = dkd_loss_fn(
                            logit_standardize(logits_f), logit_standardize(z_hat_b),
                            y, T=sem_nckd_temp, alpha=sem_dkd_alpha, beta=sem_dkd_beta,
                        )
                    elif sem_loss_mode == "zkd":
                        l_sem = zkd_loss_fn(logits_f, z_hat_b, T=sem_nckd_temp)
                    elif sem_loss_mode == "znckd":
                        l_sem = nckd_loss_fn(logit_standardize(logits_f), logit_standardize(z_hat_b), y, T=sem_nckd_temp)
                    elif sem_loss_mode == "kd":
                        l_sem = F.kl_div(
                            F.log_softmax(logits_f / sem_nckd_temp, dim=1),
                            F.softmax(z_hat_b / sem_nckd_temp, dim=1),
                            reduction="batchmean",
                        ) * (sem_nckd_temp * sem_nckd_temp)
                    elif sem_loss_mode == "dist":
                        l_sem = dist_loss_fn(logits_f, z_hat_b, T=sem_nckd_temp, beta=sem_dkd_alpha, gamma=sem_dkd_beta, scale_by_t2=True)
                    else:
                        l_sem = nckd_loss_fn(logits_f, z_hat_b, y, T=sem_nckd_temp)
                    loss = loss + (sem_scale * lam_sem_nckd) * l_sem
                    r_sem_t += l_sem.detach() * bs_cur

                if t_proto_sketches is not None and lam_proto > 0.0:
                    if proto_mode == "ema" and ema_s_centroids is not None and ema_s_seen is not None:
                        with torch.no_grad():
                            # Fully vectorized class centroid update (zero per-class GPU sync)
                            c_sum = torch.zeros_like(ema_s_centroids)
                            c_cnt = torch.zeros(config.num_classes, device=device, dtype=torch.float32)
                            c_sum.index_add_(0, y, s3_norm.detach())
                            c_cnt.index_add_(0, y, torch.ones(y.size(0), device=device, dtype=torch.float32))
                            present = c_cnt > 0
                            c_mean = c_sum / c_cnt.clamp(min=1.0).unsqueeze(1)
                            first_seen = present & (~ema_s_seen)
                            upd_seen = present & ema_s_seen
                            ema_s_centroids = torch.where(first_seen.unsqueeze(1), c_mean, ema_s_centroids)
                            ema_s_centroids = torch.where(
                                upd_seen.unsqueeze(1),
                                0.9 * ema_s_centroids + 0.1 * c_mean,
                                ema_s_centroids,
                            )
                            ema_s_seen = ema_s_seen | present
                        if epoch > 2:
                            l_proto = simhash_prototype_dist_loss(
                                s3_norm, ema_s_centroids, fp_l3_table[idx], t_proto_sketches,
                                s_logits=None, labels=y, tau_p=tau_proto, t_temp=proto_t_temp,
                                kl_weight=proto_kl_weight, dist_weight=proto_dist_weight,
                                gram_weight=0.0,
                            )
                            loss = loss + (warm_scale * lam_proto) * l_proto
                    elif proto_mode == "classifier":
                        w_s = _get_classifier_weight(raw_student).float()
                        l_proto = simhash_prototype_dist_loss(
                            s3_norm, w_s, fp_l3_table[idx], t_proto_sketches,
                            s_logits=None, labels=y, tau_p=tau_proto, t_temp=proto_t_temp,
                            kl_weight=proto_kl_weight, dist_weight=proto_dist_weight,
                            gram_weight=proto_gram_weight,
                        )
                        loss = loss + (warm_scale * lam_proto) * l_proto
                    elif proto_mode == "logits":
                        w_s = _get_classifier_weight(raw_student).float() if proto_gram_weight > 0.0 else None
                        l_proto = simhash_prototype_dist_loss(
                            s3_norm, w_s, fp_l3_table[idx], t_proto_sketches,
                            s_logits=logits_f, labels=y, tau_p=tau_proto, t_temp=proto_t_temp,
                            kl_weight=proto_kl_weight, dist_weight=proto_dist_weight,
                            gram_weight=proto_gram_weight,
                            dkd_alpha=proto_dkd_alpha, dkd_beta=proto_dkd_beta,
                        )
                        loss = loss + (warm_scale * lam_proto) * l_proto

            elif method == "csd_sample_proj":
                assert f_l3_f is not None and fp_l3_table is not None and idx is not None
                ce = F.cross_entropy(logits_f, y)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                phi_s3 = proj_l3(s3_norm) if proj_l3 is not None else (s3_norm @ R3_shared)
                l_proj, fp_sim_val = csd_projected_cosine_loss(phi_s3, fp_l3_table[idx])
                loss = ce + (warm_scale * lam_proj) * l_proj

            elif method == "csd_anchor_sample":
                assert f_l3_f is not None and anchor_profile_table is not None and idx is not None
                ce = F.cross_entropy(logits_f, y)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                w_s = _get_classifier_weight(raw_student).float()
                l_anchor = csd_anchor_semantic_loss(
                    s3_norm, w_s, anchor_profile_table[idx],
                    t_class_gram=class_gram_T, tau=tau_anchor, gram_weight=gram_weight,
                )
                loss = ce + (warm_scale * lam_anchor) * l_anchor

            elif method == "csd_pp":
                assert f_l3_f is not None and fp_l3_table is not None
                assert anchor_profile_table is not None and idx is not None
                ce = F.cross_entropy(logits_f, y)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                t_sketch = fp_l3_table[idx]

                # A. Centered projected cosine alignment (via training-only projector)
                l_proj = torch.tensor(0.0, device=device)
                if proj_l3 is not None and lam_proj > 0.0 and not is_1bit:
                    phi_s3 = proj_l3(s3_norm)
                    l_proj, fp_sim_val = csd_projected_cosine_loss(phi_s3, t_sketch)

                # B. JL intra-batch relational cosine distillation
                l_rel = torch.tensor(0.0, device=device)
                if lam_rel > 0.0:
                    l_rel = csd_jl_relational_loss(
                        s3_norm, t_sketch, is_1bit=is_1bit, tau=tau_rel, mse_weight=1.0,
                    )

                # C. Per-sample prototype-anchored semantic cosine KL + class Gram alignment
                l_anchor = torch.tensor(0.0, device=device)
                if lam_anchor > 0.0:
                    w_s = _get_classifier_weight(raw_student).float()
                    l_anchor = csd_anchor_semantic_loss(
                        s3_norm, w_s, anchor_profile_table[idx],
                        t_class_gram=class_gram_T, tau=tau_anchor, gram_weight=gram_weight,
                    )

                loss = ce + warm_scale * (lam_proj * l_proj + lam_rel * l_rel + lam_anchor * l_anchor)

            elif method == "csd_hybrid":
                assert f_l3_f is not None and fp_l3_table is not None
                assert offline_logits_table is not None and idx is not None
                t_logits = offline_logits_table[idx]
                ce = F.cross_entropy(logits_f, y)
                kd = F.kl_div(
                    F.log_softmax(logits_f / kd_temp, dim=1),
                    F.softmax(t_logits / kd_temp, dim=1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                sq, tq = rel_queue_l3.get() if (rel_queue_l3 is not None and epoch > 5) else (None, None)
                l_rel = csd_jl_relational_loss(
                    s3_norm, fp_l3_table[idx], is_1bit=is_1bit, tau=tau_rel, mse_weight=1.0,
                    s_queue=sq, t_queue=tq,
                )
                if rel_queue_l3 is not None:
                    rel_queue_l3.enqueue(s3_norm, fp_l3_table[idx])
                if use_multi_layer and f_l2_f is not None and fp_l2_table is not None:
                    s2_norm = center_and_normalize(f_l2_f, ema_mean_l2 if center else None)
                    l_rel2 = csd_jl_relational_loss(
                        s2_norm, fp_l2_table[idx], is_1bit=is_1bit, tau=tau_rel, mse_weight=1.0,
                    )
                    l_rel = l_rel + l2_weight * l_rel2
                loss = (1.0 - kd_alpha) * ce + kd_alpha * kd + (warm_scale * lam_rel) * l_rel

            elif method == "csd_dkd_hybrid":
                assert f_l3_f is not None and fp_l3_table is not None
                assert offline_logits_table is not None and idx is not None
                t_logits = offline_logits_table[idx]
                ce = F.cross_entropy(logits_f, y)
                dkd = dkd_loss_fn(logits_f, t_logits, y, T=kd_temp, alpha=dkd_alpha, beta=dkd_beta)
                s3_norm = center_and_normalize(f_l3_f, ema_mean_l3 if center else None)
                sq, tq = rel_queue_l3.get() if (rel_queue_l3 is not None and epoch > 5) else (None, None)
                l_rel = csd_jl_relational_loss(
                    s3_norm, fp_l3_table[idx], is_1bit=is_1bit, tau=tau_rel, mse_weight=1.0,
                    s_queue=sq, t_queue=tq,
                )
                if rel_queue_l3 is not None:
                    rel_queue_l3.enqueue(s3_norm, fp_l3_table[idx])
                loss = ce + warm_scale * (dkd + lam_rel * l_rel)

            else:
                raise ValueError(f"Unknown method: {method}")

            loss.backward()
            optimizer.step()

            bs = x.size(0)
            r_loss_t += loss.detach() * bs
            r_fp_sim += fp_sim_val * bs
            correct_t += logits_f.detach().argmax(dim=1).eq(y).sum()
            total += bs

        scheduler.step()
        sync_device(device)
        epoch_times.append(time.time() - t_ep)

        train_loss = r_loss_t.item() / total
        train_acc = 100.0 * correct_t.item() / total
        fp_align = (r_fp_t.item() / total) if (method == "csd_rel" and bussgang_proj_l3 is not None) else (r_fp_sim / total)
        do_eval = (val_fraction > 0.0) or eval_test_during_train or (epoch == epochs)
        if do_eval:
            _, eval_acc = evaluate_model(raw_student, eval_loader, device, tta=False)
        else:
            eval_acc = float("nan")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(None if math.isnan(eval_acc) else eval_acc)
        history["fp_alignment"].append(fp_align)
        history["ce_loss"].append(r_ce_t.item() / total)
        history["rel_loss"].append(r_rel_t.item() / total)
        history["pt_loss"].append(r_pt_t.item() / total)
        history["sem_loss"].append(r_sem_t.item() / total)
        history["norm_corr"].append(r_ncorr_t.item() / total)

        if not math.isnan(eval_acc) and eval_acc > best_acc:
            best_acc = eval_acc
            best_state = _unwrap_state_dict(raw_student)

        if save_resume_at_epoch > 0 and epoch == save_resume_at_epoch and save_resume_path is not None:
            os.makedirs(os.path.dirname(save_resume_path) or ".", exist_ok=True)
            resume_blob = {
                "epoch": epoch,
                "student": _unwrap_state_dict(raw_student),
                "extra_modules": [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in extra_modules],
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "ema_mean_l3": ema_mean_l3.detach().cpu().clone(),
                "ema_mean_l2": ema_mean_l2.detach().cpu().clone(),
                "ema_initialized": ema_initialized,
                "best_acc": best_acc,
                "best_state": best_state,
                "history": {k_h: list(history[k_h]) for k_h in ("train_loss", "train_acc", "val_acc", "fp_alignment", "ce_loss", "rel_loss", "pt_loss", "sem_loss", "norm_corr")},
                "cpu_rng": torch.get_rng_state(),
                "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            }
            torch.save(resume_blob, save_resume_path)

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            elapsed = (time.time() - t_start) / 60.0
            eval_s = f"{eval_acc:.2f}%" if not math.isnan(eval_acc) else "N/A"
            print(
                f"[{tag or method} {student_arch} s={seed}] Ep {epoch:3d}/{epochs} | "
                f"Loss {train_loss:.4f} | Tr {train_acc:.2f}% | Val {eval_s} | "
                f"Best {best_acc:.2f}% | FP {fp_align:.3f} | NC {history['norm_corr'][-1]:.3f} | {elapsed:.1f}m",
                flush=True,
            )

    run_name = f"{tag or method}_{student_arch}_s{seed}_e{epochs}"
    last_state = _unwrap_state_dict(raw_student)
    if best_state is None:
        best_state = last_state

    if save_eval_preds:
        raw_student.eval()
        preds_list: list[torch.Tensor] = []
        with torch.no_grad():
            for bx, _ in eval_loader:
                preds_list.append(raw_student(bx).argmax(dim=1).cpu())
        history["last_eval_preds"] = torch.cat(preds_list, dim=0).tolist()

    history["best_val_acc"] = best_acc
    history["last_val_acc"] = history["val_acc"][-1]
    history["val_only"] = val_fraction > 0.0
    history["sec_per_epoch"] = float(sum(epoch_times[1:]) / max(1, len(epoch_times) - 1)) if len(epoch_times) > 1 else epoch_times[0]
    history["wall_minutes"] = (time.time() - t_start) / 60.0

    if val_fraction > 0.0:
        # Strict zero-test-peeking: NEVER touch, evaluate, or print test_loader!
        history["best_test_acc"] = None
        history["last_test_acc"] = None
        history["tta_test_acc"] = None
        if save_ckpt:
            torch.save(best_state, os.path.join(config.results_dir, f"{run_name}.pth"))
        if save_last_ckpt:
            torch.save(last_state, os.path.join(config.results_dir, f"{run_name}_last.pth"))
        with open(os.path.join(config.results_dir, f"{run_name}_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(
            f"[{run_name}] DONE (VAL-ONLY, zero test peeking) | Val Last: {history['last_val_acc']:.2f}% "
            f"(Best {best_acc:.2f}%) | Storage: {format_bytes(storage_bytes)} | "
            f"{history['sec_per_epoch']:.2f}s/ep ({history['wall_minutes']:.1f}m)",
            flush=True,
        )
    else:
        assert test_loader is not None
        # Final evaluation on test set (both last-epoch and best-checkpoint, std & TTA)
        _, last_test_acc = evaluate_model(raw_student, test_loader, device, tta=False)
        if save_last_ckpt:
            torch.save(last_state, os.path.join(config.results_dir, f"{run_name}_last.pth"))
        if eval_test_during_train:
            raw_student.load_state_dict(best_state)
            _, best_test_acc = evaluate_model(raw_student, test_loader, device, tta=False)
            _, best_test_tta = evaluate_model(raw_student, test_loader, device, tta=True)
        else:
            best_test_acc = last_test_acc
            best_test_tta = None
        if save_ckpt:
            torch.save(best_state, os.path.join(config.results_dir, f"{run_name}.pth"))

        history["best_test_acc"] = best_test_acc
        history["last_test_acc"] = last_test_acc
        history["tta_test_acc"] = best_test_tta

        with open(os.path.join(config.results_dir, f"{run_name}_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        tta_s = f"{best_test_tta:.2f}%" if best_test_tta is not None else "N/A"
        print(
            f"[{run_name}] DONE | Final: {last_test_acc:.2f}% (Best {best_test_acc:.2f}%) | "
            f"TTA: {tta_s} | Storage: {format_bytes(storage_bytes)} | "
            f"{history['sec_per_epoch']:.2f}s/ep ({history['wall_minutes']:.1f}m)",
            flush=True,
        )

    del online_teacher, raw_student, student, extra_modules
    empty_cache(device)
    return history


def run_privacy_audit_cli(config: Config, teacher_arch: str = "resnet56") -> list[dict[str, Any]]:
    """Run quantitative feature-inversion privacy audit and save JSON."""
    teacher_data = prepare_teacher_cache(config, teacher_arch=teacher_arch)
    results = audit_privacy_inversion(
        teacher_data["l3"],
        r_values=[8, 16, 32, 64, 128],
        quant_modes=["fp32", "int8", "1bit"],
        seed=42,
        orthogonal=True,
    )
    out_path = os.path.join(config.results_dir, f"privacy_audit_{teacher_arch}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== QUANTITATIVE PRIVACY INVERSION AUDIT ===")
    print(f"{'r':>4s} {'quant':>6s} {'Storage':>10s} {'Recon Cos':>10s} {'JL MAE':>10s}")
    for row in results:
        print(
            f"{row['r']:4d} {row['quant']:>6s} {format_bytes(row['storage_bytes']):>10s} "
            f"{row['recon_cosine']:10.4f} {row['jl_pairwise_mae']:10.4f}"
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSD++ Experiment Runner")
    parser.add_argument("--mode", type=str, required=True, choices=["teacher", "cache", "privacy", "student"])
    parser.add_argument("--method", type=str, default="csd_pp")
    parser.add_argument("--student", type=str, default="resnet20")
    parser.add_argument("--teacher", type=str, default="resnet56")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--r", type=int, default=32)
    parser.add_argument("--quant", type=str, default="int8")
    parser.add_argument("--top_m", type=int, default=12)
    parser.add_argument("--lam_proj", type=float, default=1.0)
    parser.add_argument("--lam_rel", type=float, default=2.0)
    parser.add_argument("--lam_anchor", type=float, default=2.0)
    parser.add_argument("--gram_weight", type=float, default=0.5)
    parser.add_argument("--tau_rel", type=float, default=0.15)
    parser.add_argument("--tau_anchor", type=float, default=0.10)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--no_center", action="store_true")
    parser.add_argument("--no_proj", action="store_true")
    parser.add_argument("--no_multi_layer", action="store_true")
    parser.add_argument("--no_orthogonal", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--scheduler", type=str, default="cosine")
    args = parser.parse_args()

    cfg = Config()
    cfg.scheduler = args.scheduler

    if args.mode == "teacher":
        train_teacher_model(cfg, arch=args.teacher, epochs=args.epochs, seed=args.seed)
    elif args.mode == "cache":
        prepare_teacher_cache(cfg, teacher_arch=args.teacher)
    elif args.mode == "privacy":
        run_privacy_audit_cli(cfg, teacher_arch=args.teacher)
    elif args.mode == "student":
        train_student(
            cfg, method=args.method, student_arch=args.student, teacher_arch=args.teacher,
            epochs=args.epochs, seed=args.seed, r=args.r, quant=args.quant,
            orthogonal=not args.no_orthogonal, top_m=args.top_m,
            center=not args.no_center, use_projector=not args.no_proj,
            use_multi_layer=not args.no_multi_layer,
            lam_proj=args.lam_proj, lam_rel=args.lam_rel, lam_anchor=args.lam_anchor,
            gram_weight=args.gram_weight, tau_rel=args.tau_rel, tau_anchor=args.tau_anchor,
            warmup_epochs=args.warmup, tag=args.tag,
        )
