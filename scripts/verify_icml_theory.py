"""Reproducible CPU Verification of All Mechanistic Theory Claims & Figure Data.

Generates ``artifacts/summary_theory_verification.json`` covering:
  1. Proposition 1: Exact finite-rank Haar-spherical 2-bit Lloyd-Max distortion
     predictor (zero fitted parameters, Beta(1/2, (r-1)/2) incomplete-beta law)
     across 6 supervised teacher caches (STL-10 ViT-B/16, STL-10 R56, CIFAR-100
     45k/50k R56, CIFAR-100 45k/50k R32x4) + PCA truncation floor crossover.
  2. Controlled Centroid Intervention (Figure 1b): h_i(alpha) = u_i + alpha * mu_{y_i}
     for alpha in {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0} on 45k R32x4 and R56.
  3. Theorem 1 (Figure 3): Exact sparse flat-tail KL lower bound
     tau * [log(K-k) - H(p_{S^c}/tau)] vs practical INT8 top-k vs Global 2-bit
     Readout, Class-Residual 2-bit Readout, Uniform 2-bit Residual Logit PCA,
     and Mixed-Bit Class-Residual Logit PCA at matched byte budgets.
  4. Label-Reliability Failure Mode & 1-Bit Fallback Repair (Figure 5):
     Perturbation fractions {0, 2, 5, 10, 25, 50, 100}% across 5 seeds on 45k R56
     and R32x4, comparing ordinary residual, global, 1-bit argmax fallback, and
     1-bit purely geometric norm fallback.
  5. Headless NLP BGE-large equal-byte (32 B/sent) bit-width distortion check.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import math
import os
from typing import Any

import numpy as np
import scipy.special as sp
import torch
import torch.nn.functional as F

from simhash_csd.core import (
    LLOYD_2BIT_LEVELS,
    LLOYD_2BIT_THRESH,
    build_csd_artifacts,
    compute_pack_bytes,
    dequantize_fingerprints,
    logit_standardize,
    make_pca_rand_orth_matrix,
    pack_mixed_bit_residual,
    pack_sparse_topk,
    quantize_fingerprints,
    reconstruct_l3_sketches,
    unpack_mixed_bit_residual,
    unpack_sparse_topk,
)


def stratified_split_indices(labels: torch.Tensor, num_classes: int = 100, val_fraction: float = 0.1, split_seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact stratified split matching ``get_fast_cifar100_loaders``."""
    rng = np.random.RandomState(split_seed)
    tr_list, va_list = [], []
    y_np = labels.detach().cpu().numpy()
    for c in range(num_classes):
        c_idx = np.where(y_np == c)[0]
        rng.shuffle(c_idx)
        n_val = int(round(len(c_idx) * val_fraction))
        va_list.append(c_idx[:n_val])
        tr_list.append(c_idx[n_val:])
    return torch.from_numpy(np.concatenate(tr_list)).long(), torch.from_numpy(np.concatenate(va_list)).long()


def finite_rank_spherical_2bit_nmse(vectors: torch.Tensor) -> float:
    """Exact zero-parameter Haar-spherical expectation of normalized 2-bit Lloyd-Max MSE.

    For x_i in R^r with ||x_i||_2 = R_i and global coordinate RMS sigma = sqrt(mean(x^2)),
    a random orthogonal rotation produces coordinates W = a_i * U where a_i = R_i / sigma
    and U^2 ~ Beta(1/2, (r-1)/2). Evaluates E[(W - Q_2(W))^2] in closed form.
    """
    x = vectors.detach().cpu().double()
    N, r = x.shape
    norms = x.norm(p=2, dim=1).numpy()  # (N,)
    sigma = math.sqrt(float((norms ** 2).mean() / float(r)))
    if sigma < 1e-12:
        return 0.0
    a = norms / sigma  # mean(a^2) == r

    t = float(LLOYD_2BIT_THRESH)
    l1 = float(LLOYD_2BIT_LEVELS[2])
    l2 = float(LLOYD_2BIT_LEVELS[3])
    half_r_minus_1 = 0.5 * (r - 1)
    beta_val = float(sp.beta(0.5, half_r_minus_1))
    e_abs_u_total = 2.0 / ((r - 1) * beta_val)

    # u0 = min(1, (t / a)^2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u0 = np.where(a > t, (t / a) ** 2, 1.0)
    p1 = sp.betainc(0.5, half_r_minus_1, u0)
    p2 = 1.0 - p1

    tail_pow = np.power(np.clip(1.0 - u0, 0.0, 1.0), half_r_minus_1)
    e_u_in = e_abs_u_total * (1.0 - tail_pow)
    e_u_out = e_abs_u_total * tail_pow

    ew2 = (a ** 2) / float(r)
    eq2 = p1 * (l1 ** 2) + p2 * (l2 ** 2)
    ewq = a * (l1 * e_u_in + l2 * e_u_out)
    per_row = ew2 - 2.0 * ewq + eq2
    return float(np.mean(per_row))


def eval_cache_distortion(
    feats: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    r: int,
    fit_idx: torch.Tensor | None = None,
    seeds: list[int] = [0, 1, 2, 3, 4],
) -> dict[str, Any]:
    """Measure global vs class-residual 2-bit distortion and exact spherical prediction."""
    f = feats.detach().cpu().float()
    y = labels.detach().cpu().long()
    N, C = f.shape
    src = fit_idx.cpu().long() if fit_idx is not None else torch.arange(N, dtype=torch.long)

    # Global centering + RMS normalization fit strictly on src
    mean_f = f[src].mean(dim=0, keepdim=True)
    d = f - mean_f
    rms = d[src].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
    c_all = d / rms
    c_src = c_all[src]
    y_src = y[src]

    # PCA subspace (independent of random orthogonal seed)
    r_eff = min(r, C)
    cov = (c_src.T @ c_src) / float(len(src))
    evals, evecs = torch.linalg.eigh(cov.double())
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=0.0)
    eta_r = float((evals[:r_eff].sum() / evals.sum().clamp(min=1e-12)).item())

    # Compute exact projected-subspace class energy & residuals (rotation-invariant!)
    V_pca = evecs[:, order[:r_eff]].float()
    z_pca = c_src @ V_pca  # (N_src, r_eff)
    mu_pca = torch.zeros(num_classes, r_eff, dtype=torch.float32)
    for c in range(num_classes):
        m = y_src == c
        if m.any():
            mu_pca[c] = z_pca[m].mean(dim=0)
    u_pca = z_pca - mu_pca[y_src]
    e_tot = float(z_pca.pow(2).sum().item())
    e_within = float(u_pca.pow(2).sum().item())
    rho_r = e_within / max(e_tot, 1e-12)

    # Full-space within-class fraction
    mu_full = torch.zeros(num_classes, C, dtype=torch.float32)
    for c in range(num_classes):
        m = y_src == c
        if m.any():
            mu_full[c] = c_src[m].mean(dim=0)
    rho_full = float((c_src - mu_full[y_src]).pow(2).sum().item() / max(float(c_src.pow(2).sum().item()), 1e-12))

    # Exact zero-parameter finite-rank spherical predictions (rotation-invariant!)
    d_g_pred = finite_rank_spherical_2bit_nmse(z_pca)
    d_r_pred = finite_rank_spherical_2bit_nmse(u_pca)

    # Empirical measurement across 5 random orthogonal rotations (with INT8 centroids)
    g_mses, r_mses, eps_mus = [], [], []
    g_full_mses, r_full_mses = [], []
    g_nmse_obs, r_nmse_obs = [], []
    for sd in seeds:
        R, _ = make_pca_rand_orth_matrix(c_src, r_eff, seed=sd)
        h = c_src @ R  # (N_src, r_eff)
        # Global 2-bit
        pk_g = quantize_fingerprints(h, mode="2bit_lloyd")
        h_g = dequantize_fingerprints(pk_g)
        mse_g = float((h - h_g).pow(2).mean().item())
        nmse_g = float((h - h_g).pow(2).sum().item() / max(float(h.pow(2).sum().item()), 1e-12))

        # Class-residual 2-bit with INT8 centroids
        m_c = torch.zeros(num_classes, r_eff, dtype=torch.float32)
        for c in range(num_classes):
            m = y_src == c
            if m.any():
                m_c[c] = h[m].mean(dim=0)
        m_pack = quantize_fingerprints(m_c, mode="int8")
        m_hat = dequantize_fingerprints(m_pack)
        eps_mu = float((m_c[y_src] - m_hat[y_src]).pow(2).sum().item() / max(float(h.pow(2).sum().item()), 1e-12))
        e_res = h - m_hat[y_src]
        pk_r = quantize_fingerprints(e_res, mode="2bit_lloyd")
        h_r = m_hat[y_src] + dequantize_fingerprints(pk_r)
        mse_r = float((h - h_r).pow(2).mean().item())
        nmse_r = float((e_res - dequantize_fingerprints(pk_r)).pow(2).sum().item() / max(float(e_res.pow(2).sum().item()), 1e-12))

        # Full-space reconstruction MSE (normalized by full feature energy E[||c||^2]/C)
        c_g_full = h_g @ R.T
        c_r_full = h_r @ R.T
        g_full_mses.append(float((c_src - c_g_full).pow(2).mean().item()))
        r_full_mses.append(float((c_src - c_r_full).pow(2).mean().item()))

        g_mses.append(mse_g)
        r_mses.append(mse_r)
        eps_mus.append(eps_mu)
        g_nmse_obs.append(nmse_g)
        r_nmse_obs.append(nmse_r)

    eps_mu_mean = float(np.mean(eps_mus))
    pred_gain_proj = d_g_pred / max((rho_r + eps_mu_mean) * d_r_pred, 1e-12)
    obs_gain_proj = float(np.mean(g_mses) / max(np.mean(r_mses), 1e-12))
    pred_gain_full = (1.0 - eta_r + eta_r * d_g_pred) / max(1.0 - eta_r + eta_r * (rho_r + eps_mu_mean) * d_r_pred, 1e-12)
    obs_gain_full = float(np.mean(g_full_mses) / max(np.mean(r_full_mses), 1e-12))
    rel_err_pct = 100.0 * abs(pred_gain_proj - obs_gain_proj) / obs_gain_proj

    return {
        "N_eval": int(len(src)),
        "C": int(C),
        "K": int(num_classes),
        "r": int(r_eff),
        "eta_r": round(eta_r, 5),
        "rho_r": round(rho_r, 5),
        "rho_full": round(rho_full, 5),
        "between_class_frac_r": round(1.0 - rho_r, 5),
        "naive_1_over_rho": round(1.0 / max(rho_r, 1e-12), 4),
        "eps_mu": round(eps_mu_mean, 7),
        "D_G_pred": round(d_g_pred, 5),
        "D_G_obs": round(float(np.mean(g_nmse_obs)), 5),
        "D_R_pred": round(d_r_pred, 5),
        "D_R_obs": round(float(np.mean(r_nmse_obs)), 5),
        "pred_gain_proj": round(pred_gain_proj, 4),
        "obs_gain_proj": round(obs_gain_proj, 4),
        "pred_rel_err_pct": round(rel_err_pct, 2),
        "pred_gain_full": round(pred_gain_full, 4),
        "obs_gain_full": round(obs_gain_full, 4),
    }


def run_centroid_intervention(
    feats: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    r: int,
    fit_idx: torch.Tensor,
    alphas: list[float] = [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0],
    seeds: list[int] = [0, 1, 2, 3, 4],
) -> list[dict[str, Any]]:
    """Controlled intervention h_i(alpha) = u_i + alpha * mu_{y_i} holding residuals fixed."""
    f = feats[fit_idx].detach().cpu().float()
    y = labels[fit_idx].detach().cpu().long()
    mean_f = f.mean(dim=0, keepdim=True)
    d = f - mean_f
    rms = d.norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
    c_src = d / rms

    # Fix PCA basis from the unperturbed (alpha=1) representation
    cov = (c_src.T @ c_src) / float(len(c_src))
    evals, evecs = torch.linalg.eigh(cov.double())
    order = torch.argsort(evals, descending=True)
    V_pca = evecs[:, order[:r]].float()
    z0 = c_src @ V_pca

    mu0 = torch.zeros(num_classes, r, dtype=torch.float32)
    for c in range(num_classes):
        m = y == c
        if m.any():
            mu0[c] = z0[m].mean(dim=0)
    u0 = z0 - mu0[y]

    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        z_a = u0 + float(alpha) * mu0[y]
        rho_a = float(u0.pow(2).sum().item() / max(float(z_a.pow(2).sum().item()), 1e-12))
        d_g_pred = finite_rank_spherical_2bit_nmse(z_a)
        d_r_pred = finite_rank_spherical_2bit_nmse(u0)

        g_mses, r_mses, eps_mus = [], [], []
        for sd in seeds:
            gen = torch.Generator(device="cpu").manual_seed(sd + 1000)
            q_mat, _ = torch.linalg.qr(torch.randn(r, r, generator=gen))
            h_a = z_a @ q_mat
            # Global 2-bit
            h_g = dequantize_fingerprints(quantize_fingerprints(h_a, mode="2bit_lloyd"))
            g_mses.append(float((h_a - h_g).pow(2).sum(dim=1).mean().item()))
            # Class-residual 2-bit (with INT8 centroids)
            m_c = torch.zeros(num_classes, r, dtype=torch.float32)
            for c in range(num_classes):
                m = y == c
                if m.any():
                    m_c[c] = h_a[m].mean(dim=0)
            m_hat = dequantize_fingerprints(quantize_fingerprints(m_c, mode="int8"))
            eps_mus.append(float((m_c[y] - m_hat[y]).pow(2).sum().item() / max(float(h_a.pow(2).sum().item()), 1e-12)))
            e_res = h_a - m_hat[y]
            h_r = m_hat[y] + dequantize_fingerprints(quantize_fingerprints(e_res, mode="2bit_lloyd"))
            r_mses.append(float((h_a - h_r).pow(2).sum(dim=1).mean().item()))

        eps_m = float(np.mean(eps_mus))
        pred_gain = d_g_pred / max((rho_a + eps_m) * d_r_pred, 1e-12)
        obs_gain = float(np.mean(g_mses) / max(np.mean(r_mses), 1e-12))
        rows.append({
            "alpha": alpha,
            "rho_r": round(rho_a, 5),
            "global_mse": round(float(np.mean(g_mses)), 5),
            "residual_mse": round(float(np.mean(r_mses)), 5),
            "pred_gain": round(pred_gain, 3),
            "obs_gain": round(obs_gain, 3),
        })
    return rows


def _kl_metrics(pred_logits: torch.Tensor, true_logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Compute Z-KL (T=2), Raw KL (T=4), NCKD-KL (T=4), and top-1 agreement."""
    # Z-KL at T=2 (unscaled KL without T^2 multiplier, matching Astra diagnostic convention)
    zp = logit_standardize(pred_logits)
    zt = logit_standardize(true_logits)
    p_t_z = F.softmax(zt / 2.0, dim=1)
    log_p_s_z = F.log_softmax(zp / 2.0, dim=1)
    zkl = float(F.kl_div(log_p_s_z, p_t_z, reduction="batchmean").item())

    # Raw KL at T=4
    p_t_4 = F.softmax(true_logits / 4.0, dim=1)
    log_p_s_4 = F.log_softmax(pred_logits / 4.0, dim=1)
    raw_kl = float(F.kl_div(log_p_s_4, p_t_4, reduction="batchmean").item())

    # NCKD-KL at T=4
    gt_mask = torch.zeros_like(true_logits, dtype=torch.bool)
    gt_mask.scatter_(1, labels.unsqueeze(1), True)
    mask_v = 1000.0 * gt_mask.float()
    p_t_nc = F.softmax(true_logits / 4.0 - mask_v, dim=1)
    log_p_s_nc = F.log_softmax(pred_logits / 4.0 - mask_v, dim=1)
    nckd_kl = float(F.kl_div(log_p_s_nc, p_t_nc, reduction="batchmean").item())

    top1_agree = float((pred_logits.argmax(dim=1) == true_logits.argmax(dim=1)).float().mean().item())
    return {
        "z_kl_T2": round(zkl, 6),
        "raw_kl_T4": round(raw_kl, 6),
        "nckd_kl_T4": round(nckd_kl, 6),
        "top1_agree": round(top1_agree, 5),
    }


def run_sparse_tail_and_codec_comparison(
    td: dict[str, torch.Tensor],
    r: int,
    tr_idx: torch.Tensor,
    val_idx: torch.Tensor,
    num_classes: int = 100,
) -> dict[str, Any]:
    """Verify Theorem 1 sparse-tail KL lower bound + iso-byte codec comparison."""
    logits = td["logits"].float()
    labels = td["labels"].long()
    N = logits.shape[0]

    # Exact theoretical flat-tail oracle KL lower bound on Z-standardized softmax (T=2)
    zt_val = logit_standardize(logits[val_idx])
    p_val = F.softmax(zt_val / 2.0, dim=1).double()  # (N_val, K)
    p_sorted, _ = torch.sort(p_val, dim=1, descending=True)

    # Also on training rows (matching cache-level diagnostic)
    zt_tr = logit_standardize(logits[tr_idx])
    p_tr = F.softmax(zt_tr / 2.0, dim=1).double()
    p_tr_sorted, _ = torch.sort(p_tr, dim=1, descending=True)

    ks = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40, 48, 56, 60, 62, 64, 70, 80, 90, 95]
    oracle_curve = []
    for k in range(1, num_classes):
        rem = num_classes - k
        # Tail probabilities on tr and val
        for_curve = {}
        tail_val = p_sorted[:, k:]
        tau_val = tail_val.sum(dim=1).clamp(min=1e-15)
        q_norm_v = (tail_val / tau_val.unsqueeze(1)).clamp(min=1e-15)
        h_tail_v = -(q_norm_v * q_norm_v.log()).sum(dim=1)
        kl_floor_v = float((tau_val * (math.log(rem) - h_tail_v)).mean().item())

        tail_tr = p_tr_sorted[:, k:]
        tau_tr = tail_tr.sum(dim=1).clamp(min=1e-15)
        q_norm_t = (tail_tr / tau_tr.unsqueeze(1)).clamp(min=1e-15)
        h_tail_t = -(q_norm_t * q_norm_t.log()).sum(dim=1)
        kl_floor_t = float((tau_tr * (math.log(rem) - h_tail_t)).mean().item())

        for_curve = {
            "k": k,
            "oracle_zkl_tr": round(kl_floor_t, 6),
            "oracle_zkl_val": round(kl_floor_v, 6),
        }
        if k in ks:
            # Practical INT8 top-k decoder
            sp_pk = pack_sparse_topk(logits, top_m=k, quant="int8")
            sp_rec = unpack_sparse_topk(sp_pk)
            m_tr = _kl_metrics(sp_rec[tr_idx], logits[tr_idx], labels[tr_idx])
            m_val = _kl_metrics(sp_rec[val_idx], logits[val_idx], labels[val_idx])
            for_curve["sparse_int8_bytes_per_img"] = round(compute_pack_bytes(sp_pk) / float(N), 3)
            for_curve["sparse_int8_tr"] = m_tr
            for_curve["sparse_int8_val"] = m_val
        oracle_curve.append(for_curve)

    # Codecs at matched budget
    # 1. Class-Residual 2-bit Feature + INT8 Readout (exact target budget)
    art_res = build_csd_artifacts(
        td, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    _, z_res = reconstruct_l3_sketches(art_res["sample_jl_artifacts"], labels=labels)
    assert z_res is not None
    budget = art_res["storage_bytes"]["csd_rel_l3"]

    # 2. Matched-rank Global 2-bit Feature + INT8 Readout
    art_glob = build_csd_artifacts(
        td, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="none",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    _, z_glob = reconstruct_l3_sketches(art_glob["sample_jl_artifacts"], labels=labels)
    assert z_glob is not None

    # 3. Centroid-only readout
    _, z_cent = reconstruct_l3_sketches(art_res["sample_jl_artifacts"], labels=labels, residual_control="centroid_only")
    assert z_cent is not None

    # 4. Exact FP16 class-mean logits
    z_clsmean = dequantize_fingerprints(art_res["offline_class_logits"])[labels]

    # 5. Uniform 2-bit Class-Residual Logit PCA (exact budget)
    pk_ulog = pack_mixed_bit_residual(
        logits, labels, target_total_bytes=budget, num_classes=num_classes,
        fit_indices=tr_idx, center_rows=True, uniform_bits=2, use_class_residual=True,
    )
    z_ulog = unpack_mixed_bit_residual(pk_ulog, labels=labels)

    # 6. Mixed-Bit Class-Residual Logit PCA (exact budget)
    pk_mlog = pack_mixed_bit_residual(
        logits, labels, target_total_bytes=budget, num_classes=num_classes,
        fit_indices=tr_idx, center_rows=True, max_bits=5, uniform_bits=None, use_class_residual=True,
    )
    z_mlog = unpack_mixed_bit_residual(pk_mlog, labels=labels)

    # Find exact oracle crossover k* where oracle flat-tail Z-KL <= class-residual feature Z-KL
    res_zkl_tr = _kl_metrics(z_res[tr_idx], logits[tr_idx], labels[tr_idx])["z_kl_T2"]
    res_zkl_val = _kl_metrics(z_res[val_idx], logits[val_idx], labels[val_idx])["z_kl_T2"]
    mlog_zkl_tr = _kl_metrics(z_mlog[tr_idx], logits[tr_idx], labels[tr_idx])["z_kl_T2"]
    k_oracle_res_tr = next((row["k"] for row in oracle_curve if row["oracle_zkl_tr"] <= res_zkl_tr), num_classes)
    k_oracle_res_val = next((row["k"] for row in oracle_curve if row["oracle_zkl_val"] <= res_zkl_val), num_classes)
    k_oracle_mlog_tr = next((row["k"] for row in oracle_curve if row["oracle_zkl_tr"] <= mlog_zkl_tr), num_classes)

    return {
        "r": r,
        "target_budget_bytes": int(budget),
        "target_bytes_per_img": round(budget / float(N), 3),
        "oracle_crossover_k_res_tr": int(k_oracle_res_tr),
        "oracle_crossover_k_res_val": int(k_oracle_res_val),
        "oracle_crossover_k_mixed_logit_tr": int(k_oracle_mlog_tr),
        "codecs": {
            "class_mean_fp16": {
                "bytes_per_img": round(art_res["storage_bytes"]["offline_class_logits"] / float(N), 3),
                "tr": _kl_metrics(z_clsmean[tr_idx], logits[tr_idx], labels[tr_idx]),
                "val": _kl_metrics(z_clsmean[val_idx], logits[val_idx], labels[val_idx]),
            },
            "centroid_only_readout": {
                "bytes_per_img": round(
                    (art_res["storage_bytes"]["csd_rel_l3_centroids_only"]
                     + compute_pack_bytes(art_res["sample_jl_artifacts"]["classifier_readout"])) / float(N), 3
                ),
                "tr": _kl_metrics(z_cent[tr_idx], logits[tr_idx], labels[tr_idx]),
                "val": _kl_metrics(z_cent[val_idx], logits[val_idx], labels[val_idx]),
            },
            "global_2bit_feat_readout": {
                "bytes_per_img": round(art_glob["storage_bytes"]["csd_rel_l3"] / float(N), 3),
                "tr": _kl_metrics(z_glob[tr_idx], logits[tr_idx], labels[tr_idx]),
                "val": _kl_metrics(z_glob[val_idx], logits[val_idx], labels[val_idx]),
            },
            "class_residual_2bit_feat_readout": {
                "bytes_per_img": round(budget / float(N), 3),
                "tr": _kl_metrics(z_res[tr_idx], logits[tr_idx], labels[tr_idx]),
                "val": _kl_metrics(z_res[val_idx], logits[val_idx], labels[val_idx]),
            },
            "uniform_2bit_residual_logit_pca": {
                "bytes_per_img": round(compute_pack_bytes(pk_ulog) / float(N), 3),
                "active_pcs": int(len(pk_ulog["bits"])),
                "tr": _kl_metrics(z_ulog[tr_idx], logits[tr_idx], labels[tr_idx]),
                "val": _kl_metrics(z_ulog[val_idx], logits[val_idx], labels[val_idx]),
            },
            "mixed_bit_residual_logit_pca": {
                "bytes_per_img": round(compute_pack_bytes(pk_mlog) / float(N), 3),
                "active_pcs": int(len(pk_mlog["bits"])),
                "total_bits_per_img": int(pk_mlog["total_bits_per_sample"]),
                "tr": _kl_metrics(z_mlog[tr_idx], logits[tr_idx], labels[tr_idx]),
                "val": _kl_metrics(z_mlog[val_idx], logits[val_idx], labels[val_idx]),
            },
        },
        "sparse_curve": [row for row in oracle_curve if "sparse_int8_tr" in row or row["k"] in (k_oracle_res_tr, k_oracle_res_val, k_oracle_mlog_tr)],
    }


def run_label_perturbation_and_fallback(
    td: dict[str, torch.Tensor],
    r: int,
    tr_idx: torch.Tensor,
    num_classes: int = 100,
    fracs: list[float] = [0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0],
    seeds: list[int] = [0, 1, 2, 3, 4],
) -> list[dict[str, Any]]:
    """Verify the label-reliability failure mode & 1-bit fallback (both argmax and geometric norm)."""
    true_labels = td["labels"].long()
    logits = td["logits"].float()
    N = len(true_labels)

    # Precompute fixed global reference on tr_idx (label-free, invariant to perturbation)
    art_g = build_csd_artifacts(
        td, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="none",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    fp_g, z_g = reconstruct_l3_sketches(art_g["sample_jl_artifacts"], labels=true_labels)
    assert z_g is not None
    # True projected features for exact projected MSE measurement
    f_l3 = td["l3"].float()
    d = f_l3 - f_l3[tr_idx].mean(dim=0, keepdim=True)
    rms = d[tr_idx].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
    c_l3 = d / rms
    R3, _ = make_pca_rand_orth_matrix(c_l3[tr_idx], r, seed=0)
    phi_true = (c_l3 @ R3)[tr_idx]

    global_mse = float((phi_true - fp_g[tr_idx]).pow(2).mean().item())
    global_zkl = _kl_metrics(z_g[tr_idx], logits[tr_idx], true_labels[tr_idx])["z_kl_T2"]

    rows: list[dict[str, Any]] = []
    for p in fracs:
        cur_seeds = [0] if p == 0.0 else seeds
        plain_mse_l, plain_zkl_l = [], []
        arg_mse_l, arg_zkl_l, arg_fb_rate = [], [], []
        nrm_mse_l, nrm_zkl_l, nrm_fb_rate = [], [], []
        mkl_mse_l, mkl_zkl_l, mkl_fb_rate = [], [], []
        clean_zkl_l, dirty_zkl_l = [], []

        for sd in cur_seeds:
            rng = np.random.RandomState(sd + 500)
            y_pert = true_labels.clone()
            n_flip = int(round(p * N))
            if n_flip > 0:
                flip_pos = rng.choice(N, size=n_flip, replace=False)
                # Uniformly reassign to a different class
                offsets = rng.randint(1, num_classes, size=n_flip)
                y_pert[flip_pos] = (y_pert[flip_pos] + torch.from_numpy(offsets)) % num_classes
            td_p = {**td, "labels": y_pert}

            # 1. Ordinary class-residual
            a_p = build_csd_artifacts(
                td_p, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
                feat_norm_mode="center_std", residual_mode="class_residual",
                residual_fallback="none", save_classifier_readout=True, seed=0, train_indices=tr_idx,
            )
            fp_p, z_p = reconstruct_l3_sketches(a_p["sample_jl_artifacts"], labels=y_pert)
            assert z_p is not None
            plain_mse_l.append(float((phi_true - fp_p[tr_idx]).pow(2).mean().item()))
            plain_zkl_l.append(_kl_metrics(z_p[tr_idx], logits[tr_idx], true_labels[tr_idx])["z_kl_T2"])

            # Separate clean vs perturbed row Z-KL
            changed_tr = y_pert[tr_idx] != true_labels[tr_idx]
            if changed_tr.any() and (~changed_tr).any():
                clean_zkl_l.append(_kl_metrics(z_p[tr_idx][~changed_tr], logits[tr_idx][~changed_tr], true_labels[tr_idx][~changed_tr])["z_kl_T2"])
                dirty_zkl_l.append(_kl_metrics(z_p[tr_idx][changed_tr], logits[tr_idx][changed_tr], true_labels[tr_idx][changed_tr])["z_kl_T2"])

            # 2. 1-bit argmax fallback
            a_arg = build_csd_artifacts(
                td_p, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
                feat_norm_mode="center_std", residual_mode="class_residual",
                residual_fallback="argmax", save_classifier_readout=True, seed=0, train_indices=tr_idx,
            )
            fp_arg, z_arg = reconstruct_l3_sketches(a_arg["sample_jl_artifacts"], labels=y_pert)
            assert z_arg is not None
            arg_mse_l.append(float((phi_true - fp_arg[tr_idx]).pow(2).mean().item()))
            arg_zkl_l.append(_kl_metrics(z_arg[tr_idx], logits[tr_idx], true_labels[tr_idx])["z_kl_T2"])
            arg_fb_rate.append(float((y_pert[tr_idx] != logits[tr_idx].argmax(dim=1)).float().mean().item()))

            # 3. 1-bit purely geometric norm fallback (zero teacher logits needed!)
            a_nrm = build_csd_artifacts(
                td_p, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
                feat_norm_mode="center_std", residual_mode="class_residual",
                residual_fallback="norm", save_classifier_readout=True, seed=0, train_indices=tr_idx,
            )
            fp_nrm, z_nrm = reconstruct_l3_sketches(a_nrm["sample_jl_artifacts"], labels=y_pert)
            assert z_nrm is not None
            nrm_mse_l.append(float((phi_true - fp_nrm[tr_idx]).pow(2).mean().item()))
            nrm_zkl_l.append(_kl_metrics(z_nrm[tr_idx], logits[tr_idx], true_labels[tr_idx])["z_kl_T2"])
            fb_bits = np.unpackbits(a_nrm["sample_jl_artifacts"]["residual_fallback"]["bits"].numpy())[:N]
            nrm_fb_rate.append(float(fb_bits[tr_idx.numpy()].mean()))

            # 4. 1-bit encoder-optimal min_kl fallback (guaranteed <= min(global, residual)!)
            a_mkl = build_csd_artifacts(
                td_p, num_classes=num_classes, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
                feat_norm_mode="center_std", residual_mode="class_residual",
                residual_fallback="min_kl", save_classifier_readout=True, seed=0, train_indices=tr_idx,
            )
            fp_mkl, z_mkl = reconstruct_l3_sketches(a_mkl["sample_jl_artifacts"], labels=y_pert)
            assert z_mkl is not None
            mkl_mse_l.append(float((phi_true - fp_mkl[tr_idx]).pow(2).mean().item()))
            mkl_zkl_l.append(_kl_metrics(z_mkl[tr_idx], logits[tr_idx], true_labels[tr_idx])["z_kl_T2"])
            mkl_bits = np.unpackbits(a_mkl["sample_jl_artifacts"]["residual_fallback"]["bits"].numpy())[:N]
            mkl_fb_rate.append(float(mkl_bits[tr_idx.numpy()].mean()))

        rows.append({
            "perturbation_frac": p,
            "global_mse": round(global_mse, 6),
            "global_zkl": round(global_zkl, 6),
            "plain_residual_mse_gain": round(global_mse / max(float(np.mean(plain_mse_l)), 1e-12), 3),
            "plain_residual_zkl": round(float(np.mean(plain_zkl_l)), 6),
            "plain_clean_row_zkl": round(float(np.mean(clean_zkl_l)), 6) if clean_zkl_l else None,
            "plain_perturbed_row_zkl": round(float(np.mean(dirty_zkl_l)), 6) if dirty_zkl_l else None,
            "fallback_argmax_mse_gain": round(global_mse / max(float(np.mean(arg_mse_l)), 1e-12), 3),
            "fallback_argmax_zkl": round(float(np.mean(arg_zkl_l)), 6),
            "fallback_argmax_rate": round(float(np.mean(arg_fb_rate)), 4),
            "fallback_norm_mse_gain": round(global_mse / max(float(np.mean(nrm_mse_l)), 1e-12), 3),
            "fallback_norm_zkl": round(float(np.mean(nrm_zkl_l)), 6),
            "fallback_norm_rate": round(float(np.mean(nrm_fb_rate)), 4),
            "fallback_minkl_mse_gain": round(global_mse / max(float(np.mean(mkl_mse_l)), 1e-12), 3),
            "fallback_minkl_zkl": round(float(np.mean(mkl_zkl_l)), 6),
            "fallback_minkl_rate": round(float(np.mean(mkl_fb_rate)), 4),
        })
    return rows


def run_nlp_equal_byte_distortion(cache_path: str) -> dict[str, Any]:
    """Verify equal-byte (32 B/sent) distortion across 1-bit, 2-bit, 4-bit, INT8 on headless BGE-large."""
    d = torch.load(cache_path, map_location="cpu", weights_only=False)
    feats = d["teacher_feats_fp16"].float()
    N, C = feats.shape
    c_all = F.normalize(feats - feats.mean(dim=0, keepdim=True), p=2, dim=1)
    # Use 512 random samples for pairwise Gram MAE
    gen = torch.Generator().manual_seed(0)
    sub = torch.randperm(N, generator=gen)[:512]
    G_true = c_all[sub] @ c_all[sub].T
    off = ~torch.eye(512, dtype=torch.bool)

    configs = [
        ("1bit_r256", 256, "1bit"),
        ("2bit_r128", 128, "2bit_lloyd"),
        ("4bit_r64", 64, "4bit_lloyd"),
        ("int8_ang_r32", 32, "int8_angular"),
        ("int8_scaled_r30", 30, "int8"),
        ("fp16_r128", 128, "fp16"),
    ]
    out: dict[str, Any] = {"N": N, "C": C, "fp16_full_mib": round(N * C * 2 / (1024 ** 2), 2), "configs": {}}
    for name, r, qmode in configs:
        R, eta_r = make_pca_rand_orth_matrix(c_all, r, seed=0)
        phi = c_all @ R
        pk = quantize_fingerprints(phi, mode=qmode)
        phi_hat = dequantize_fingerprints(pk)
        b_total = compute_pack_bytes(pk)
        # Reconstructed feature cosine in full C-dim space
        c_hat = F.normalize(phi_hat @ R.T, p=2, dim=1)
        recon_cos = float(F.cosine_similarity(c_all, c_hat, dim=1).mean().item())
        if qmode == "1bit":
            dot = ((phi_hat[sub] @ phi_hat[sub].T) / float(r)).clamp(-1.0, 1.0)
            G_est = torch.sin((math.pi / 2.0) * dot)
        else:
            u_sub = F.normalize(phi_hat[sub], p=2, dim=1)
            G_est = u_sub @ u_sub.T
        gram_mae = float((G_true[off] - G_est[off]).abs().mean().item())
        out["configs"][name] = {
            "r": r,
            "quant": qmode,
            "eta_r": round(eta_r, 4),
            "bytes_per_sent": round(b_total / float(N), 2),
            "total_mib": round(b_total / (1024 ** 2), 2),
            "full_recon_cosine": round(recon_cos, 4),
            "gram_mae": round(gram_mae, 4),
        }
    return out


def main() -> None:
    r56_45k = torch.load("results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt", map_location="cpu", weights_only=False)
    tr_t, val_t = stratified_split_indices(r56_45k["labels"], num_classes=100, val_fraction=0.1, split_seed=0)
    r56_50k_p = (
        "results/teacher_resnet56_feats_n8_fp32_27376cbd93.pt"
        if os.path.exists("results/teacher_resnet56_feats_n8_fp32_27376cbd93.pt")
        else "results/teacher_resnet56_feats_n8_fp32_a97e7dd4ef.pt"
    )
    r56_50k = torch.load(r56_50k_p, map_location="cpu", weights_only=False)
    r32_45k = torch.load("results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt", map_location="cpu", weights_only=False)
    r32_50k_p = (
        "results/teacher_resnet32x4_feats_n8_fp32_217f0bd7c9.pt"
        if os.path.exists("results/teacher_resnet32x4_feats_n8_fp32_217f0bd7c9.pt")
        else "results/teacher_resnet32x4_feats_n8.pt"
    )
    r32_50k = torch.load(r32_50k_p, map_location="cpu", weights_only=False)
    stl_r56_p = (
        "results/stl10_teacher_final_feats_8b86257822.pt"
        if os.path.exists("results/stl10_teacher_final_feats_8b86257822.pt")
        else "results/stl10_teacher_feats.pt"
    )
    stl_r56 = torch.load(stl_r56_p, map_location="cpu", weights_only=False)
    stl_vit = torch.load("results/stl10_vitb16_feats.pt", map_location="cpu", weights_only=False)

    print("=== 1. Six-Cache Finite-Rank Spherical Distortion Validation (Prop 1) ===", flush=True)
    six_caches = {
        "stl10_vitb16_r64": eval_cache_distortion(stl_vit["cls"], stl_vit["labels"], 10, 64),
        "cifar100_r56_45k_r60": eval_cache_distortion(r56_45k["l3"], r56_45k["labels"], 100, 60, fit_idx=tr_t),
        "cifar100_r56_50k_r60": eval_cache_distortion(r56_50k["l3"], r56_50k["labels"], 100, 60),
        "stl10_r56_r60": eval_cache_distortion(stl_r56["l3"], stl_r56["labels"], 10, 60),
        "cifar100_r32x4_45k_r124": eval_cache_distortion(r32_45k["l3"], r32_45k["labels"], 100, 124, fit_idx=tr_t),
        "cifar100_r32x4_50k_r124": eval_cache_distortion(r32_50k["l3"], r32_50k["labels"], 100, 124),
        # Truncation-floor small-rank demonstration
        "cifar100_r32x4_45k_r28": eval_cache_distortion(r32_45k["l3"], r32_45k["labels"], 100, 28, fit_idx=tr_t),
        "cifar100_r32x4_45k_r64": eval_cache_distortion(r32_45k["l3"], r32_45k["labels"], 100, 64, fit_idx=tr_t),
    }
    for k, v in six_caches.items():
        print(
            f"  {k:<26s} | r={v['r']:3d} eta={v['eta_r']:.4f} rho={v['rho_r']:.4f} | "
            f"1/rho={v['naive_1_over_rho']:5.2f}x | Pred={v['pred_gain_proj']:5.2f}x Obs={v['obs_gain_proj']:5.2f}x "
            f"(err={v['pred_rel_err_pct']:.2f}%) | Full Pred={v['pred_gain_full']:.2f}x Obs={v['obs_gain_full']:.2f}x",
            flush=True,
        )

    print("\n=== 2. Controlled Centroid Intervention (Figure 1b) ===", flush=True)
    interv_r32 = run_centroid_intervention(r32_45k["l3"], r32_45k["labels"], 100, 124, tr_t)
    interv_r56 = run_centroid_intervention(r56_45k["l3"], r56_45k["labels"], 100, 60, tr_t)
    for row in interv_r32:
        print(
            f"  R32x4 alpha={row['alpha']:4.2f} | rho={row['rho_r']*100:5.1f}% | "
            f"Glob={row['global_mse']:.5f} Res={row['residual_mse']:.5f} | "
            f"Pred={row['pred_gain']:5.2f}x Obs={row['obs_gain']:5.2f}x",
            flush=True,
        )

    print("\n=== 3. Sparse-Tail Oracle Lower Bound & Iso-Byte Codecs (Theorem 1 / Fig 3) ===", flush=True)
    sparse_r56 = run_sparse_tail_and_codec_comparison(r56_45k, 60, tr_t, val_t)
    sparse_r32 = run_sparse_tail_and_codec_comparison(r32_45k, 124, tr_t, val_t)
    for name, sp_d in (("R56_45k", sparse_r56), ("R32x4_45k", sparse_r32)):
        print(
            f"  {name}: budget={sp_d['target_bytes_per_img']:.2f} B/img | "
            f"Oracle k* (FeatReadout tr/val)={sp_d['oracle_crossover_k_res_tr']}/{sp_d['oracle_crossover_k_res_val']} | "
            f"Oracle k* (MixedLogit tr)={sp_d['oracle_crossover_k_mixed_logit_tr']}",
            flush=True,
        )
        for cname, cv in sp_d["codecs"].items():
            print(
                f"    {cname:<34s} | {cv['bytes_per_img']:6.2f} B/img | "
                f"Z-KL tr={cv['tr']['z_kl_T2']:.5f} val={cv['val']['z_kl_T2']:.5f} | "
                f"NCKD tr={cv['tr']['nckd_kl_T4']:.5f} | Top1={cv['tr']['top1_agree']*100:.2f}%",
                flush=True,
            )

    print("\n=== 4. Label-Reliability Failure Mode & 1-Bit Fallback (Figure 5) ===", flush=True)
    pert_r56 = run_label_perturbation_and_fallback(r56_45k, 60, tr_t)
    pert_r32 = run_label_perturbation_and_fallback(r32_45k, 124, tr_t)
    for name, rows in (("R56_45k", pert_r56), ("R32x4_45k", pert_r32)):
        print(f"  -- {name} --", flush=True)
        for r0 in rows:
            print(
                f"    p={r0['perturbation_frac']*100:5.1f}% | MSEgain={r0['plain_residual_mse_gain']:4.2f}x | "
                f"Glob={r0['global_zkl']:.5f} PlainRes={r0['plain_residual_zkl']:.5f} | "
                f"FB-argmax={r0['fallback_argmax_zkl']:.5f} ({r0['fallback_argmax_rate']*100:4.1f}%) | "
                f"FB-norm={r0['fallback_norm_zkl']:.5f} | FB-minKL={r0['fallback_minkl_zkl']:.5f}",
                flush=True,
            )

    print("\n=== 5. Headless NLP BGE-large Equal-Byte (32 B/sent) Distortion ===", flush=True)
    nlp_dist = run_nlp_equal_byte_distortion("results/nlp_bge_large_cache_50000.pt")
    for k, v in nlp_dist["configs"].items():
        print(
            f"  {k:<12s} | r={v['r']:3d} eta={v['eta_r']:.4f} | {v['bytes_per_sent']:6.2f} B/sent ({v['total_mib']:5.2f} MiB) | "
            f"Cos={v['full_recon_cosine']:.4f} GramMAE={v['gram_mae']:.4f}",
            flush=True,
        )

    out = {
        "six_caches_prop1": six_caches,
        "centroid_intervention": {"r32x4_45k_r124": interv_r32, "r56_45k_r60": interv_r56},
        "sparse_tail_and_codecs": {"r56_45k_r60": sparse_r56, "r32x4_45k_r124": sparse_r32},
        "label_perturbation_fallback": {"r56_45k_r60": pert_r56, "r32x4_45k_r124": pert_r32},
        "nlp_equal_byte_distortion": nlp_dist,
    }
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/summary_theory_verification.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved -> artifacts/summary_theory_verification.json", flush=True)


if __name__ == "__main__":
    main()
