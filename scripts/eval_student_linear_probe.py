"""Held-out student-to-teacher linear & Procrustes probe (replaces flawed teacher-to-teacher Prop. 3 check).

Fits both regularized Ridge regression AND an exact Orthogonal Procrustes rotation from
trained student penultimate features f_S(x) to continuous teacher penultimate features f_T(x)
on CIFAR-100 training images, then evaluates representation recovery strictly on the 10,000
held-out CIFAR-100 test images:
  - Held-out Ridge cosine similarity & R^2
  - Held-out Orthogonal Procrustes cosine similarity (pure isometric rotation)
  - Held-out test pairwise cosine Gram MAE & Pearson correlation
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
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from simhash_csd.config import Config
from simhash_csd.data import _load_raw_cifar100
from simhash_csd.models import get_model


@torch.no_grad()
def _extract_clean_features(
    arch: str,
    ckpt_path: str,
    imgs: torch.Tensor,
    cfg: Config,
    batch_size: int = 256,
) -> torch.Tensor:
    device = cfg.device
    model = get_model(arch, num_classes=cfg.num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    mean = torch.tensor(cfg.cifar_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(cfg.cifar_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    feats = []
    for i in range(0, len(imgs), batch_size):
        x = (imgs[i : i + batch_size].to(device) - mean) / std
        _, fmap = model(x, return_features=True)
        pooled = F.adaptive_avg_pool2d(fmap.float(), (1, 1)).flatten(1)
        feats.append(pooled.cpu())
    del model
    return torch.cat(feats, dim=0)


def probe_student_vs_teacher(
    s_tr: torch.Tensor,
    s_te: torch.Tensor,
    t_tr: torch.Tensor,
    t_te: torch.Tensor,
    ridge_alpha: float = 10.0,
) -> dict[str, float]:
    """Fit Ridge and Orthogonal Procrustes on train features; score strictly on held-out test."""
    # Center using training means only (zero test leakage)
    s_mu = s_tr.mean(dim=0, keepdim=True)
    t_mu = t_tr.mean(dim=0, keepdim=True)
    X_tr = F.normalize(s_tr - s_mu, p=2, dim=1)
    X_te = F.normalize(s_te - s_mu, p=2, dim=1)
    Y_tr = F.normalize(t_tr - t_mu, p=2, dim=1)
    Y_te = F.normalize(t_te - t_mu, p=2, dim=1)

    C_S = X_tr.shape[1]
    # 1. Held-out Ridge probe: X W -> Y
    XtX = X_tr.T @ X_tr + ridge_alpha * torch.eye(C_S)
    XtY = X_tr.T @ Y_tr
    W_ridge = torch.linalg.solve(XtX, XtY)
    Y_hat_ridge = X_te @ W_ridge
    ridge_cos = float(F.cosine_similarity(Y_hat_ridge, Y_te, dim=1).mean())
    ss_res = float((Y_te - Y_hat_ridge).pow(2).sum())
    ss_tot = float((Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum())
    ridge_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # 2. Held-out Orthogonal Procrustes: max_{Q^T Q = I} <X Q, Y>
    U, _, Vt = torch.linalg.svd(X_tr.T @ Y_tr, full_matrices=False)
    Q_proc = U @ Vt  # (C_S, C_T) semi-orthogonal
    Y_hat_proc = X_te @ Q_proc
    proc_cos = float(F.cosine_similarity(Y_hat_proc, Y_te, dim=1).mean())

    # 3. Held-out Test Pairwise Cosine Gram Fidelity (2048 deterministic test images)
    sub_n = min(2048, len(X_te))
    G_s = X_te[:sub_n] @ X_te[:sub_n].T
    G_t = Y_te[:sub_n] @ Y_te[:sub_n].T
    mask = ~torch.eye(sub_n, dtype=torch.bool)
    gs_v = G_s[mask]
    gt_v = G_t[mask]
    gram_mae = float((gs_v - gt_v).abs().mean())
    gram_pearson = float(
        F.cosine_similarity(
            (gs_v - gs_v.mean()).unsqueeze(0),
            (gt_v - gt_v.mean()).unsqueeze(0),
        ).item()
    )

    # 4. Held-out Test Centered Feature Norm Correlation (magnitude/margin preservation)
    s_norm_te = (s_te - s_mu).norm(p=2, dim=1)
    t_norm_te = (t_te - t_mu).norm(p=2, dim=1)
    norm_pearson = float(
        F.cosine_similarity(
            (s_norm_te - s_norm_te.mean()).unsqueeze(0),
            (t_norm_te - t_norm_te.mean()).unsqueeze(0),
        ).item()
    )

    return {
        "test_ridge_cos": round(ridge_cos, 4),
        "test_ridge_r2": round(ridge_r2, 4),
        "test_procrustes_cos": round(proc_cos, 4),
        "test_gram_mae": round(gram_mae, 4),
        "test_gram_pearson": round(gram_pearson, 4),
        "test_norm_pearson": round(norm_pearson, 4),
    }


def run_probe_suite(
    teacher_arch: str,
    teacher_ckpt: str,
    student_arch: str,
    student_ckpts: dict[str, str],
    out_path: str,
) -> dict[str, Any]:
    cfg = Config()
    tr_imgs, _ = _load_raw_cifar100("./data", train=True)
    te_imgs, _ = _load_raw_cifar100("./data", train=False)
    # Deterministic 10k subset of train for fast probe fitting; ALL 10k test for evaluation
    gen = torch.Generator().manual_seed(42)
    tr_sub = tr_imgs[torch.randperm(len(tr_imgs), generator=gen)[:10000]]

    t_tr = _extract_clean_features(teacher_arch, teacher_ckpt, tr_sub, cfg)
    t_te = _extract_clean_features(teacher_arch, teacher_ckpt, te_imgs, cfg)

    results: dict[str, Any] = {
        "teacher_arch": teacher_arch,
        "teacher_ckpt": teacher_ckpt,
        "student_arch": student_arch,
        "n_fit_train": len(tr_sub),
        "n_eval_test": len(te_imgs),
        "probes": {},
    }
    for name, ckpt in student_ckpts.items():
        if not os.path.exists(ckpt):
            print(f"[SKIP Probe] Missing checkpoint for {name}: {ckpt}", flush=True)
            continue
        s_tr = _extract_clean_features(student_arch, ckpt, tr_sub, cfg)
        s_te = _extract_clean_features(student_arch, ckpt, te_imgs, cfg)
        metrics = probe_student_vs_teacher(s_tr, s_te, t_tr, t_te)
        results["probes"][name] = {"ckpt": ckpt, **metrics}
        print(
            f"[Probe] {name:<26s} | Ridge cos={metrics['test_ridge_cos']:.4f} (R2={metrics['test_ridge_r2']:.4f}) | "
            f"Procrustes cos={metrics['test_procrustes_cos']:.4f} | Test Gram r={metrics['test_gram_pearson']:.4f} (MAE={metrics['test_gram_mae']:.4f}) | "
            f"Norm r={metrics['test_norm_pearson']:.4f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Held-out student-to-teacher linear & Procrustes probe")
    p.add_argument("--teacher-arch", default="resnet56")
    p.add_argument("--teacher-ckpt", default="results/teacher_resnet56_s42.pth")
    p.add_argument("--student-arch", default="resnet20")
    p.add_argument("--entry", action="append", required=True, help="name=ckpt_path (repeatable)")
    p.add_argument("--out", default="results/summary_student_linear_probe.json")
    args = p.parse_args()

    ckpts = {}
    for item in args.entry:
        k, v = item.split("=", 1)
        ckpts[k] = v
    run_probe_suite(args.teacher_arch, args.teacher_ckpt, args.student_arch, ckpts, args.out)


if __name__ == "__main__":
    main()
