"""Held-out student representation, within-class geometry, calibration, corruption & transfer evaluator.

Evaluates locked FINAL-epoch student checkpoints across five complementary axes:
  1. Global teacher-student representation alignment (Ridge cosine/R^2, Orthogonal
     Procrustes cosine, pairwise cosine Gram Pearson/MAE, feature-norm Pearson).
  2. Within-class instance-specific representation geometry (residual Procrustes cosine,
     residual Gram Pearson, residual effective rank on e_i = f_i - mu_{y_i}, isolating
     genuine instance-level dark knowledge from class clustering).
  3. Predictive uncertainty & calibration (NLL, 15-bin ECE, Brier score).
  4. Deterministic Gaussian pixel-corruption robustness (sigma in {0.025, 0.05, 0.10, 0.15}).
  5. Optional frozen external linear transfer probe on STL-10 (resized to 32x32).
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
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from simhash_csd.config import Config
from simhash_csd.data import _load_raw_cifar100
from simhash_csd.models import get_model


@torch.no_grad()
def _extract_clean_features_and_logits(
    arch: str,
    ckpt_path: str,
    imgs: torch.Tensor,
    cfg: Config,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = cfg.device
    model = get_model(arch, num_classes=cfg.num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    mean = torch.tensor(cfg.cifar_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(cfg.cifar_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    feats, logits_list = [], []
    for i in range(0, len(imgs), batch_size):
        x = (imgs[i : i + batch_size].to(device) - mean) / std
        logits, fmap = model(x, return_features=True)
        pooled = F.adaptive_avg_pool2d(fmap.float(), (1, 1)).flatten(1)
        feats.append(pooled.cpu())
        logits_list.append(logits.float().cpu())
    del model
    return torch.cat(feats, dim=0), torch.cat(logits_list, dim=0)


def _extract_clean_features(
    arch: str, ckpt_path: str, imgs: torch.Tensor, cfg: Config, batch_size: int = 256,
) -> torch.Tensor:
    f, _ = _extract_clean_features_and_logits(arch, ckpt_path, imgs, cfg, batch_size=batch_size)
    return f


def _effective_ranks(x: torch.Tensor) -> tuple[float, float]:
    """Return (Roy-Vetterli singular-value eff. rank, covariance spectral eff. rank)."""
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(xc.double()).clamp(min=0.0)
    p_sv = sv / sv.sum().clamp(min=1e-12)
    p_sv = p_sv[p_sv > 1e-12]
    sv_rank = float(torch.exp(-(p_sv * p_sv.log()).sum()).item())

    ev = sv.pow(2)
    p_ev = ev / ev.sum().clamp(min=1e-12)
    p_ev = p_ev[p_ev > 1e-12]
    cov_rank = float(torch.exp(-(p_ev * p_ev.log()).sum()).item())
    return sv_rank, cov_rank


def _stratified_subset_indices(y: torch.Tensor | None, n_total: int, max_n: int = 2048, seed: int = 0) -> torch.Tensor:
    """Deterministic class-balanced subset indices (avoids class-ordered slicing bias)."""
    if n_total <= max_n:
        return torch.arange(n_total, dtype=torch.long)
    rng = np.random.RandomState(seed)
    if y is None:
        return torch.from_numpy(np.sort(rng.choice(n_total, size=max_n, replace=False))).long()
    y_np = y.detach().cpu().numpy()
    classes = np.unique(y_np)
    per_c = max(1, max_n // len(classes))
    picked = []
    for c in classes:
        ci = np.where(y_np == c)[0]
        k = min(len(ci), per_c)
        picked.append(rng.choice(ci, size=k, replace=False))
    idx = np.concatenate(picked)
    if len(idx) < max_n:
        rem = np.setdiff1d(np.arange(n_total), idx, assume_unique=True)
        if len(rem) > 0:
            extra = rng.choice(rem, size=min(len(rem), max_n - len(idx)), replace=False)
            idx = np.concatenate([idx, extra])
    return torch.from_numpy(np.sort(idx[:max_n])).long()


def compute_calibration_metrics(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> dict[str, float]:
    """Compute clean top-1, NLL, 15-bin ECE, and multiclass Brier score."""
    logits_f = logits.float()
    y = labels.long()
    probs = F.softmax(logits_f, dim=1)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(y).float()
    acc = float(correct.mean().item() * 100.0)
    nll = float(F.cross_entropy(logits_f, y).item())

    # Multiclass Brier score: mean_i sum_c (p_{ic} - y_{ic})^2
    y_oh = F.one_hot(y, num_classes=logits_f.shape[1]).float()
    brier = float((probs - y_oh).pow(2).sum(dim=1).mean().item())

    # Equal-width 15-bin ECE
    ece = 0.0
    n = float(len(y))
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b].item(), edges[b + 1].item()
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum().item()) / n) * abs(float(correct[mask].mean().item()) - float(conf[mask].mean().item()))
    return {
        "clean_acc": round(acc, 2),
        "nll": round(nll, 4),
        "ece_15": round(ece * 100.0, 2),
        "brier": round(brier, 4),
    }


def probe_student_vs_teacher(
    s_tr: torch.Tensor,
    s_te: torch.Tensor,
    t_tr: torch.Tensor,
    t_te: torch.Tensor,
    y_tr: torch.Tensor | None = None,
    y_te: torch.Tensor | None = None,
    num_classes: int = 100,
    ridge_alpha: float = 10.0,
) -> dict[str, float]:
    """Fit Ridge, Procrustes, and Within-Class Residual geometry on train; score on held-out eval."""
    s_mu = s_tr.mean(dim=0, keepdim=True)
    t_mu = t_tr.mean(dim=0, keepdim=True)
    X_tr = F.normalize(s_tr - s_mu, p=2, dim=1)
    X_te = F.normalize(s_te - s_mu, p=2, dim=1)
    Y_tr = F.normalize(t_tr - t_mu, p=2, dim=1)
    Y_te = F.normalize(t_te - t_mu, p=2, dim=1)

    C_S = X_tr.shape[1]
    XtX = X_tr.T @ X_tr + ridge_alpha * torch.eye(C_S)
    W_ridge = torch.linalg.solve(XtX, X_tr.T @ Y_tr)
    Y_hat_ridge = X_te @ W_ridge
    ridge_cos = float(F.cosine_similarity(Y_hat_ridge, Y_te, dim=1).mean())
    ss_res = float((Y_te - Y_hat_ridge).pow(2).sum())
    ss_tot = float((Y_te - Y_te.mean(dim=0, keepdim=True)).pow(2).sum())
    ridge_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    U, _, Vt = torch.linalg.svd(X_tr.T @ Y_tr, full_matrices=False)
    Q_proc = U @ Vt
    proc_cos = float(F.cosine_similarity(X_te @ Q_proc, Y_te, dim=1).mean())

    sub_idx = _stratified_subset_indices(y_te, len(X_te), max_n=2048, seed=0)
    sub_n = len(sub_idx)
    G_s = X_te[sub_idx] @ X_te[sub_idx].T
    G_t = Y_te[sub_idx] @ Y_te[sub_idx].T
    mask = ~torch.eye(sub_n, dtype=torch.bool)
    gs_v, gt_v = G_s[mask], G_t[mask]
    gram_mae = float((gs_v - gt_v).abs().mean())
    gram_pearson = float(
        F.cosine_similarity((gs_v - gs_v.mean()).unsqueeze(0), (gt_v - gt_v.mean()).unsqueeze(0)).item()
    )

    s_norm_te = (s_te - s_mu).norm(p=2, dim=1)
    t_norm_te = (t_te - t_mu).norm(p=2, dim=1)
    norm_pearson = float(
        F.cosine_similarity((s_norm_te - s_norm_te.mean()).unsqueeze(0), (t_norm_te - t_norm_te.mean()).unsqueeze(0)).item()
    )

    s_sv_rank, s_cov_rank = _effective_ranks(s_te)
    t_sv_rank, t_cov_rank = _effective_ranks(t_te)
    out: dict[str, float] = {
        "test_ridge_cos": round(ridge_cos, 4),
        "test_ridge_r2": round(ridge_r2, 4),
        "test_procrustes_cos": round(proc_cos, 4),
        "test_gram_mae": round(gram_mae, 4),
        "test_gram_pearson": round(gram_pearson, 4),
        "test_norm_pearson": round(norm_pearson, 4),
        "student_sv_eff_rank": round(s_sv_rank, 2),
        "student_cov_eff_rank": round(s_cov_rank, 2),
        "teacher_sv_eff_rank": round(t_sv_rank, 2),
        "teacher_cov_eff_rank": round(t_cov_rank, 2),
    }

    # Within-class residual geometry: subtract training class centroids to isolate pure instance knowledge!
    if y_tr is not None and y_te is not None:
        s_cls = torch.zeros(num_classes, s_tr.shape[1])
        t_cls = torch.zeros(num_classes, t_tr.shape[1])
        for c in range(num_classes):
            m = y_tr == c
            if m.any():
                s_cls[c] = s_tr[m].mean(dim=0)
                t_cls[c] = t_tr[m].mean(dim=0)
        e_s_tr = F.normalize(s_tr - s_cls[y_tr], p=2, dim=1)
        e_s_te = F.normalize(s_te - s_cls[y_te], p=2, dim=1)
        e_t_tr = F.normalize(t_tr - t_cls[y_tr], p=2, dim=1)
        e_t_te = F.normalize(t_te - t_cls[y_te], p=2, dim=1)

        Ur, _, Vtr = torch.linalg.svd(e_s_tr.T @ e_t_tr, full_matrices=False)
        res_proc = float(F.cosine_similarity(e_s_te @ (Ur @ Vtr), e_t_te, dim=1).mean())

        # Stratified all-pair, cross-class, AND exact class-balanced within-class (y_i == y_j, i != j) residual Gram!
        Gr_s = e_s_te[sub_idx] @ e_s_te[sub_idx].T
        Gr_t = e_t_te[sub_idx] @ e_t_te[sub_idx].T
        y_sub = y_te[sub_idx]
        same_cls = (y_sub.unsqueeze(1) == y_sub.unsqueeze(0)) & mask
        diff_cls = (y_sub.unsqueeze(1) != y_sub.unsqueeze(0)) & mask

        def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
            if a.numel() < 2:
                return float("nan")
            return float(F.cosine_similarity((a - a.mean()).unsqueeze(0), (b - b.mean()).unsqueeze(0)).item())

        res_gram_all = _corr(Gr_s[mask], Gr_t[mask])
        res_gram_cross = _corr(Gr_s[diff_cls], Gr_t[diff_cls])

        # Compute exact class-balanced within-class residual Gram over ALL eval rows per class
        # + within-class teacher-row permutation null proving alignment exceeds class-conditioned chance
        within_corrs = []
        within_null_corrs = []
        gen_null = torch.Generator(device="cpu").manual_seed(12345)
        for c in range(num_classes):
            mc = (y_te == c)
            if int(mc.sum().item()) >= 3:
                es_c = e_s_te[mc]
                et_c = e_t_te[mc]
                nc = len(es_c)
                om = ~torch.eye(nc, dtype=torch.bool)
                gs_c = (es_c @ es_c.T)[om]
                r_c = _corr(gs_c, (et_c @ et_c.T)[om])
                if np.isfinite(r_c):
                    within_corrs.append(r_c)
                et_perm = et_c[torch.randperm(nc, generator=gen_null)]
                r_null = _corr(gs_c, (et_perm @ et_perm.T)[om])
                if np.isfinite(r_null):
                    within_null_corrs.append(r_null)
        res_gram_within = float(np.mean(within_corrs)) if within_corrs else float("nan")
        res_gram_within_null = float(np.mean(within_null_corrs)) if within_null_corrs else float("nan")

        r_sv_s, r_cov_s = _effective_ranks(s_te - s_cls[y_te])
        r_sv_t, r_cov_t = _effective_ranks(t_te - t_cls[y_te])
        out["resid_procrustes_cos"] = round(res_proc, 4)
        out["resid_gram_pearson"] = round(res_gram_all, 4)
        out["resid_gram_within_class"] = round(res_gram_within, 4)
        out["resid_gram_within_null"] = round(res_gram_within_null, 4)
        out["resid_gram_cross_class"] = round(res_gram_cross, 4)
        out["resid_student_sv_eff_rank"] = round(r_sv_s, 2)
        out["resid_student_cov_eff_rank"] = round(r_cov_s, 2)
        out["resid_teacher_sv_eff_rank"] = round(r_sv_t, 2)
        out["resid_teacher_cov_eff_rank"] = round(r_cov_t, 2)
    return out


@torch.no_grad()
def evaluate_gaussian_corruption(
    arch: str,
    ckpt_path: str,
    te_imgs: torch.Tensor,
    te_labels: torch.Tensor,
    cfg: Config,
    sigmas: tuple[float, ...] = (0.025, 0.05, 0.10, 0.15),
    noise_seed: int = 1234,
) -> dict[str, float]:
    """Deterministic Gaussian noise robustness in raw [0,1] pixel space before normalization."""
    device = cfg.device
    model = get_model(arch, num_classes=cfg.num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    mean = torch.tensor(cfg.cifar_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(cfg.cifar_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    unit_noise = torch.randn(te_imgs.shape, generator=gen, dtype=torch.float32)

    accs: dict[str, float] = {}
    vals = []
    for sig in sigmas:
        noisy = (te_imgs + sig * unit_noise).clamp(0.0, 1.0)
        corr = 0
        for i in range(0, len(noisy), 256):
            x = (noisy[i : i + 256].to(device) - mean) / std
            preds = model(x).argmax(dim=1).cpu()
            corr += int(preds.eq(te_labels[i : i + 256]).sum().item())
        a = 100.0 * corr / float(len(te_labels))
        accs[f"corrupt_s{sig:.3f}"] = round(a, 2)
        vals.append(a)
    del model
    accs["corrupt_mean_acc"] = round(float(np.mean(vals)), 2)
    return accs


@torch.no_grad()
def evaluate_stl10_frozen_probe(
    arch: str,
    ckpt_path: str,
    cfg: Config,
    stl_tr_imgs: torch.Tensor,
    stl_tr_y: torch.Tensor,
    stl_te_imgs: torch.Tensor,
    stl_te_y: torch.Tensor,
    ridge_alpha: float = 10.0,
) -> float:
    """Closed-form Ridge linear probe on frozen student features transferred to STL-10 (32x32)."""
    f_tr, _ = _extract_clean_features_and_logits(arch, ckpt_path, stl_tr_imgs, cfg)
    f_te, _ = _extract_clean_features_and_logits(arch, ckpt_path, stl_te_imgs, cfg)
    mu = f_tr.mean(dim=0, keepdim=True)
    X_tr = F.normalize(f_tr - mu, p=2, dim=1)
    X_te = F.normalize(f_te - mu, p=2, dim=1)
    # Bias column
    X_tr_b = torch.cat([X_tr, torch.ones(len(X_tr), 1)], dim=1)
    X_te_b = torch.cat([X_te, torch.ones(len(X_te), 1)], dim=1)
    Y_oh = F.one_hot(stl_tr_y.long(), num_classes=10).float()
    reg = ridge_alpha * torch.eye(X_tr_b.shape[1])
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ Y_oh)
    preds = (X_te_b @ W).argmax(dim=1)
    return round(float(preds.eq(stl_te_y.long()).float().mean().item() * 100.0), 2)


def _load_stl10_32x32() -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, str | None]:
    try:
        import torchvision
        tr = torchvision.datasets.STL10("./data", split="train", download=False)
        te = torchvision.datasets.STL10("./data", split="test", download=False)
        tr_x = F.interpolate(torch.from_numpy(tr.data).float().div_(255.0), size=(32, 32), mode="bilinear", align_corners=False)
        te_x = F.interpolate(torch.from_numpy(te.data).float().div_(255.0), size=(32, 32), mode="bilinear", align_corners=False)
        return (tr_x, torch.tensor(tr.labels, dtype=torch.long), te_x, torch.tensor(te.labels, dtype=torch.long)), None
    except Exception as exc:
        return None, str(exc)


def run_probe_suite(
    teacher_arch: str,
    teacher_ckpt: str,
    student_arch: str,
    student_ckpts: dict[str, str],
    out_path: str,
    split: str = "test",
    run_corruption: bool = True,
    run_stl10_transfer: bool = True,
) -> dict[str, Any]:
    cfg = Config()
    cfg.use_amp = False
    tr_imgs_all, tr_y_all = _load_raw_cifar100("./data", train=True)
    if split == "val":
        rng = np.random.RandomState(0)
        tr_list, va_list = [], []
        y_np = tr_y_all.numpy()
        for c in range(100):
            ci = np.where(y_np == c)[0]
            rng.shuffle(ci)
            nv = int(round(len(ci) * 0.1))
            va_list.append(ci[:nv])
            tr_list.append(ci[nv:])
        tr_idx = torch.from_numpy(np.concatenate(tr_list)).long()
        ev_idx = torch.from_numpy(np.concatenate(va_list)).long()
        tr_pool_x, tr_pool_y = tr_imgs_all[tr_idx], tr_y_all[tr_idx]
        ev_imgs, ev_y = tr_imgs_all[ev_idx], tr_y_all[ev_idx]
    else:
        tr_pool_x, tr_pool_y = tr_imgs_all, tr_y_all
        ev_imgs, ev_y = _load_raw_cifar100("./data", train=False)

    # Exact class-stratified 10k training subset (100/class) for unbiased centroid & probe fitting
    rng_s = np.random.RandomState(42)
    y_pool_np = tr_pool_y.numpy()
    strat_idx = np.concatenate([
        rng_s.choice(np.where(y_pool_np == c)[0], size=min(100, int((y_pool_np == c).sum())), replace=False)
        for c in range(100)
    ])
    perm = torch.from_numpy(strat_idx).long()
    tr_sub_x, tr_sub_y = tr_pool_x[perm], tr_pool_y[perm]

    t_tr, _ = _extract_clean_features_and_logits(teacher_arch, teacher_ckpt, tr_sub_x, cfg)
    t_te, t_ev_logits = _extract_clean_features_and_logits(teacher_arch, teacher_ckpt, ev_imgs, cfg)
    t_cal = compute_calibration_metrics(t_ev_logits, ev_y)

    stl_pack, stl_err = _load_stl10_32x32() if run_stl10_transfer else (None, None)

    results: dict[str, Any] = {
        "teacher_arch": teacher_arch,
        "teacher_ckpt": teacher_ckpt,
        "teacher_calibration": t_cal,
        "student_arch": student_arch,
        "split": split,
        "n_fit_train": len(tr_sub_x),
        "n_eval": len(ev_imgs),
        "stl10_transfer_error": stl_err,
        "probes": {},
    }
    if os.path.exists(out_path):
        try:
            old = json.load(open(out_path))
            if (
                old.get("teacher_ckpt") == teacher_ckpt
                and old.get("student_arch") == student_arch
                and old.get("split") == split
            ):
                results["probes"].update(old.get("probes", {}))
        except Exception:
            pass
    for name, ckpt in student_ckpts.items():
        if not os.path.exists(ckpt):
            print(f"[SKIP Probe] Missing checkpoint for {name}: {ckpt}", flush=True)
            continue
        s_tr, _ = _extract_clean_features_and_logits(student_arch, ckpt, tr_sub_x, cfg)
        s_te, s_ev_logits = _extract_clean_features_and_logits(student_arch, ckpt, ev_imgs, cfg)
        metrics = probe_student_vs_teacher(s_tr, s_te, t_tr, t_te, y_tr=tr_sub_y, y_te=ev_y)
        cal = compute_calibration_metrics(s_ev_logits, ev_y)
        entry: dict[str, Any] = {"ckpt": ckpt, **cal, **metrics}
        if run_corruption:
            entry.update(evaluate_gaussian_corruption(student_arch, ckpt, ev_imgs, ev_y, cfg))
        if stl_pack is not None:
            entry["stl10_frozen_probe_acc"] = evaluate_stl10_frozen_probe(student_arch, ckpt, cfg, *stl_pack)
        elif run_stl10_transfer:
            entry["stl10_frozen_probe_acc"] = None
        results["probes"][name] = entry
        stl_s = f"{entry['stl10_frozen_probe_acc']:5.2f}%" if entry.get("stl10_frozen_probe_acc") is not None else "  N/A "
        print(
            f"[Probe] {name:<26s} | Acc={entry['clean_acc']:5.2f}% ECE={entry['ece_15']:4.2f}% NLL={entry['nll']:.3f} | "
            f"Proc={entry['test_procrustes_cos']:.4f} WithinGram={entry.get('resid_gram_within_class', 0.0):.4f} | "
            f"Corrupt={entry.get('corrupt_mean_acc', 0.0):5.2f}% STL10={stl_s}",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Held-out student representation, calibration, corruption & transfer probe")
    p.add_argument("--teacher-arch", default="resnet56")
    p.add_argument("--teacher-ckpt", default="results/teacher_resnet56_s42.pth")
    p.add_argument("--student-arch", default="resnet20")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--no-corruption", action="store_true")
    p.add_argument("--no-stl10", action="store_true")
    p.add_argument("--entry", action="append", required=True, help="name=ckpt_path (repeatable)")
    p.add_argument("--out", default="results/summary_student_linear_probe.json")
    args = p.parse_args()

    ckpts = {}
    for item in args.entry:
        k, v = item.split("=", 1)
        ckpts[k] = v
    run_probe_suite(
        args.teacher_arch, args.teacher_ckpt, args.student_arch, ckpts, args.out,
        split=args.split, run_corruption=not args.no_corruption, run_stl10_transfer=not args.no_stl10,
    )


if __name__ == "__main__":
    main()
