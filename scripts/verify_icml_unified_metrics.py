"""Zero-GPU Verification of Unified CTQ Metrics, Pre-PCA Theorem, 2D Phase Diagram, & Unsupervised BGE Clustering.

Produces tracked artifact ``artifacts/summary_icml_unified_metrics.json`` backing:
  1. Within-Class Cosine (WC-Cos) vs Total Z-KL as student accuracy predictor (R56 45k, Spearman=1.00, Pearson=0.976).
  2. Exact Pre-PCA Advantage Theorem: E_Post - E_Pre = tr[(I-P_T)Sigma_B] + tr[(P_W-P_T)Sigma_W]
     + Intermediate (Mid-PCA) + Two-Basis 1-Bit Router across R32x4 and R56 ranks.
  3. Causal 2D Phase Diagram (centroid separation alpha x label corruption pi) holding residuals fixed.
  4. Longitudinal 23-checkpoint predictor comparison (Naive 1/rho_r vs Finite-Rank Beta).
  5. Label-Worth-in-Bits scalar amplification + Unsupervised k-Means Pre-PCA on 335M BGE-large (31.06 B/sent).
  6. Exact Gaussian Lloyd-Max bit-doubling constants (q1, q2, q4).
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
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import MiniBatchKMeans

from simhash_csd.core import (
    build_csd_artifacts,
    center_and_normalize,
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
from scripts.verify_icml_theory import stratified_split_indices


def _zkl_t2(lg_true: torch.Tensor, lg_hat: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    zt = logit_standardize(lg_true)
    zh = logit_standardize(lg_hat)
    pt = F.softmax(zt / T, dim=1)
    return (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(zh / T, dim=1))).sum(1) * (T * T)


def _wc_metrics(lg_true: torch.Tensor, lg_hat: torch.Tensor, y: torch.Tensor, K: int = 100) -> dict[str, float]:
    zt = logit_standardize(lg_true)
    zh = logit_standardize(lg_hat)
    zkl = float(_zkl_t2(lg_true, lg_hat).mean().item())
    zc_t = torch.zeros(K, K)
    zc_h = torch.zeros(K, K)
    for c in range(K):
        m = y == c
        if m.any():
            zc_t[c] = zt[m].mean(0)
            zc_h[c] = zh[m].mean(0)
    ut = zt - zc_t[y]
    uh = zh - zc_h[y]
    wc_cos = float(F.cosine_similarity(uh, ut, dim=1, eps=1e-8).mean().item())
    mask_nt = torch.ones_like(uh, dtype=torch.bool)
    mask_nt.scatter_(1, y.unsqueeze(1), False)
    nt_wc_cos = float(F.cosine_similarity(uh[mask_nt].view(-1, K - 1), ut[mask_nt].view(-1, K - 1), dim=1, eps=1e-8).mean().item())
    wc_r2 = float(1.0 - (ut - uh).pow(2).sum().item() / ut.pow(2).sum().clamp(min=1e-12).item())
    return {"zkl_t2": round(zkl, 5), "wc_cos": round(wc_cos, 5), "nt_wc_cos": round(nt_wc_cos, 5), "wc_r2": round(wc_r2, 5)}


def compute_r56_student_predictor_audit() -> dict[str, Any]:
    td = torch.load("results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt", map_location="cpu", weights_only=False)
    y = td["labels"].long()
    logits = td["logits"].float()
    K = 100
    tr_idx, _ = stratified_split_indices(y, K, 0.1, 0)
    art_g = build_csd_artifacts(td, r=60, num_classes=K, quant="2bit_lloyd", orthogonal=True, center=True, seed=0, use_pca_rand_orth=True, train_indices=tr_idx, feat_norm_mode="center_std", residual_mode="none", save_classifier_readout=True)
    _, lg_g = reconstruct_l3_sketches(art_g["sample_jl_artifacts"], labels=y)
    art_r = build_csd_artifacts(td, r=60, num_classes=K, quant="2bit_lloyd", orthogonal=True, center=True, seed=0, use_pca_rand_orth=True, train_indices=tr_idx, feat_norm_mode="center_std", residual_mode="class_residual", save_classifier_readout=True)
    _, lg_r = reconstruct_l3_sketches(art_r["sample_jl_artifacts"], labels=y)
    _, lg_cen = reconstruct_l3_sketches(art_r["sample_jl_artifacts"], labels=y, residual_control="centroid_only")
    _, lg_shuf = reconstruct_l3_sketches(art_r["sample_jl_artifacts"], labels=y, residual_control="shuffle_residual", shuffle_seed=42, train_indices=tr_idx)
    cls_lg = torch.zeros(K, K)
    for c in range(K):
        cls_lg[c] = logits[tr_idx[y[tr_idx] == c]].mean(dim=0)
    lg_cm = cls_lg[y]
    lg_sp = unpack_sparse_topk(pack_sparse_topk(logits, top_m=6, quant="int8"))
    lg_m = unpack_mixed_bit_residual(pack_mixed_bit_residual(logits, y, target_total_bytes=art_r["storage_bytes"]["csd_rel_l3"], num_classes=K, fit_indices=tr_idx), labels=y)

    lf = json.load(open("artifacts/summary_leakfree45k_resnet56_crd240.json"))["candidates"]
    entries = [
        ("centroid_only", "Centroid-Only", lg_cen, lf["p0_r20_ctrl_centroid_zkd"]["per_seed_val_last"][0]),
        ("class_mean", "Class-Mean", lg_cm, lf["p0_r20_classmean_zkd"]["per_seed_val_last"][0]),
        ("shuffled_resid", "Shuffled-Resid", lg_shuf, lf["p0_r20_ctrl_shuf_zkd"]["per_seed_val_last"][0]),
        ("flat_sparse_6", "Flat Sparse-6", lg_sp, lf["p0_r20_sparse6_zkd"]["per_seed_val_last"][0]),
        ("glob_r60", "Global r60 (G_L)", lg_g, lf["p0_r20_readout_glob_r60_zkd"]["per_seed_val_last"][0]),
        ("res_r60", "Resid r60 (L)", lg_r, lf["lf_r20_readout_zkd"]["per_seed_val_last"][0]),
        ("mixed_bit", "Mixed-Bit (M)", lg_m, lf["p0_r20_mixed_logit_zkd"]["per_seed_val_last"][0]),
        ("fp16_oracle", "FP16 Oracle", logits, lf["p0_r20_fp16_logits_zkd"]["per_seed_val_last"][0]),
    ]
    out_codecs: dict[str, Any] = {}
    accs, zkls, wccs, nts, r2s = [], [], [], [], []
    for k_id, label, lg_h, acc in entries:
        assert lg_h is not None
        m = _wc_metrics(logits[tr_idx], lg_h[tr_idx], y[tr_idx], K)
        out_codecs[k_id] = {"label": label, "val_last_s42": float(acc), **m}
        accs.append(float(acc)); zkls.append(-m["zkl_t2"]); wccs.append(m["wc_cos"]); nts.append(m["nt_wc_cos"]); r2s.append(m["wc_r2"])
    corrs = {}
    for name, vec in [("neg_zkl", zkls), ("wc_cos", wccs), ("nt_wc_cos", nts), ("wc_r2", r2s)]:
        corrs[name] = {
            "spearman": round(float(spearmanr(accs, vec).statistic), 4),
            "pearson": round(float(pearsonr(accs, vec).statistic), 4),
        }
    return {"codecs": out_codecs, "correlations": corrs}


def compute_prepca_decomposition_and_two_basis() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tag, path, ranks in [
        ("r32x4_45k", "results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt", [8, 16, 32, 64, 124]),
        ("r56_45k", "results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt", [8, 16, 32, 60]),
    ]:
        td = torch.load(path, map_location="cpu", weights_only=False)
        f, y, W_T, lg = td["l3"].float(), td["labels"].long(), td["classifier_weight"].float(), td["logits"].float()
        K = W_T.shape[0]
        tr, va = stratified_split_indices(y, K, 0.1, 0)
        mu_g = f[tr].mean(0, keepdim=True)
        rms = float((f[tr] - mu_g).norm(p=2, dim=1).pow(2).mean().sqrt().item())
        x = (f - mu_g) / rms
        d = x.shape[1]
        M = torch.zeros(K, d)
        for c in range(K):
            M[c] = x[tr[y[tr] == c]].mean(0)
        u = x - M[y]
        M_hat = dequantize_fingerprints(quantize_fingerprints(M, mode="int8"))
        u_dep = x - M_hat[y]
        Sig_T = (x[tr].T @ x[tr]) / float(len(tr))
        Sig_W = (u[tr].T @ u[tr]) / float(len(tr))
        Sig_B = Sig_T - Sig_W
        _, ev_T = torch.linalg.eigh(Sig_T.double())
        _, ev_W = torch.linalg.eigh(Sig_W.double())
        ev_T, ev_W = ev_T.float(), ev_W.float()
        ml = lg[tr].mean(0).half().float().unsqueeze(0)
        cl_hat = dequantize_fingerprints(quantize_fingerprints((rms * (M_hat @ W_T.T)).float(), mode="int8"))
        rows = []
        for r in ranks:
            P_T = ev_T[:, -r:] @ ev_T[:, -r:].T
            P_W = ev_W[:, -r:] @ ev_W[:, -r:].T
            I_d = torch.eye(d)
            omit_cent = float(torch.trace((I_d - P_T) @ Sig_B).item())
            subsp_re = float(torch.trace((P_W - P_T) @ Sig_W).item())
            obs_diff = float(
                (x[tr] - (M[y[tr]] @ P_T + u[tr] @ P_T)).pow(2).sum(1).mean().item()
                - (x[tr] - (M[y[tr]] + u[tr] @ P_W)).pow(2).sum(1).mean().item()
            )
            R_T, _ = make_pca_rand_orth_matrix(x[tr], r, seed=0)
            R_W, _ = make_pca_rand_orth_matrix(u_dep[tr], r, seed=0)
            W_g = dequantize_fingerprints(quantize_fingerprints((rms * (W_T @ R_T)).float(), mode="int8"))
            W_w = dequantize_fingerprints(quantize_fingerprints((rms * (W_T @ R_W)).float(), mode="int8"))
            h_g = x @ R_T
            lg_g = dequantize_fingerprints(quantize_fingerprints(h_g, mode="2bit_lloyd", fit_indices=tr)) @ W_g.T + ml
            m_p = torch.zeros(K, r)
            for c in range(K):
                m_p[c] = h_g[tr[y[tr] == c]].mean(0)
            m_ph = dequantize_fingerprints(quantize_fingerprints(m_p, mode="int8"))
            lg_p = (m_ph[y] + dequantize_fingerprints(quantize_fingerprints(h_g - m_ph[y], mode="2bit_lloyd", fit_indices=tr))) @ W_g.T + ml
            lg_mid = cl_hat[y] + dequantize_fingerprints(quantize_fingerprints(u_dep @ R_T, mode="2bit_lloyd", fit_indices=tr)) @ W_g.T + ml
            lg_pre = cl_hat[y] + dequantize_fingerprints(quantize_fingerprints(u_dep @ R_W, mode="2bit_lloyd", fit_indices=tr)) @ W_w.T + ml
            lg_gw = dequantize_fingerprints(quantize_fingerprints(x @ R_W, mode="2bit_lloyd", fit_indices=tr)) @ W_w.T + ml
            val_g, val_pre, val_gw = _zkl_t2(lg[va], lg_g[va]), _zkl_t2(lg[va], lg_pre[va]), _zkl_t2(lg[va], lg_gw[va])
            rows.append({
                "r": r,
                "omit_centroid_energy": round(omit_cent, 6),
                "subspace_reallocation": round(subsp_re, 6),
                "theorem_sum": round(omit_cent + subsp_re, 6),
                "observed_unquant_diff": round(obs_diff, 6),
                "tr_zkl_global": round(float(_zkl_t2(lg[tr], lg_g[tr]).mean()), 5),
                "tr_zkl_post": round(float(_zkl_t2(lg[tr], lg_p[tr]).mean()), 5),
                "tr_zkl_mid": round(float(_zkl_t2(lg[tr], lg_mid[tr]).mean()), 5),
                "tr_zkl_pre": round(float(_zkl_t2(lg[tr], lg_pre[tr]).mean()), 5),
                "val_zkl_global": round(float(val_g.mean()), 5),
                "val_zkl_1basis_fb": round(float(torch.minimum(val_pre, val_gw).mean()), 5),
                "val_zkl_2basis_fb": round(float(torch.minimum(val_pre, val_g).mean()), 5),
                "wc_cos_global": _wc_metrics(lg[tr], lg_g[tr], y[tr], K)["wc_cos"],
                "wc_cos_mid": _wc_metrics(lg[tr], lg_mid[tr], y[tr], K)["wc_cos"],
                "wc_cos_pre": _wc_metrics(lg[tr], lg_pre[tr], y[tr], K)["wc_cos"],
            })
        out[tag] = {"d": d, "K": K, "tr_sigma_b": round(float(Sig_B.trace()), 5), "tr_sigma_w": round(float(Sig_W.trace()), 5), "ranks": rows}
    return out


def compute_causal_2d_phase_diagram() -> dict[str, Any]:
    td = torch.load("results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt", map_location="cpu", weights_only=False)
    f, y, W_T, lg = td["l3"].float(), td["labels"].long(), td["classifier_weight"].float(), td["logits"].float()
    tr, _ = stratified_split_indices(y, 100, 0.1, 0)
    mu_g = f[tr].mean(0, keepdim=True)
    rms = float((f[tr] - mu_g).norm(p=2, dim=1).pow(2).mean().sqrt().item())
    x = (f - mu_g) / rms
    R, _ = make_pca_rand_orth_matrix(x[tr], 124, seed=0)
    h0, y_tr = x[tr] @ R, y[tr]
    mu_c = torch.zeros(100, 124)
    for c in range(100):
        mu_c[c] = h0[y_tr == c].mean(0)
    u0 = h0 - mu_c[y_tr]
    W_p = (rms * (W_T @ R)).float()
    ml0 = lg[tr].mean(0, keepdim=True)
    alphas = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    pis = [0.0, 0.01, 0.02, 0.05, 0.10, 0.25]
    rng = np.random.RandomState(42)
    grid = []
    for alpha in alphas:
        ha = u0 + alpha * mu_c[y_tr]
        lg_a = ha @ W_p.T + ml0
        rho_a = float(u0.pow(2).sum(1).mean() / ha.pow(2).sum(1).mean())
        pk_g = quantize_fingerprints(ha, mode="2bit_lloyd")
        kl_g = float(_zkl_t2(lg_a, dequantize_fingerprints(pk_g) @ W_p.T + ml0).mean())
        row_ratios = {}
        for p in pis:
            y_n = y_tr.clone()
            n_c = int(round(p * len(y_tr)))
            if n_c > 0:
                idx_c = torch.from_numpy(rng.choice(len(y_tr), size=n_c, replace=False))
                y_n[idx_c] = (y_n[idx_c] + torch.from_numpy(rng.randint(1, 100, size=n_c))) % 100
            mc_n = torch.zeros(100, 124)
            for c in range(100):
                mc_n[c] = ha[y_n == c].mean(0)
            mc_nh = dequantize_fingerprints(quantize_fingerprints(mc_n, mode="int8"))
            pk_r = quantize_fingerprints(ha - mc_nh[y_n], mode="2bit_lloyd")
            kl_r = float(_zkl_t2(lg_a, (mc_nh[y_n] + dequantize_fingerprints(pk_r)) @ W_p.T + ml0).mean())
            row_ratios[str(p)] = round(kl_r / kl_g, 4)
        grid.append({"alpha": alpha, "rho": round(rho_a, 4), "kl_ratio_res_over_glob": row_ratios})
    return {"alphas": alphas, "pis": pis, "grid": grid}


def compute_low_rate_router_under_noise(r: int = 16, pis: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40)) -> dict[str, Any]:
    """One- vs two-basis 1-bit routing at low rate with corrupted conditioning labels (training rows).

    The one-basis router falls back to global coding in the residual basis R_u. The two-basis router
    falls back to global coding in the total-feature PCA basis, i.e. the actual Global codec.
    """
    out: dict[str, Any] = {"r": r}
    for tag, path in [
        ("r32x4_45k", "results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt"),
        ("r56_45k", "results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt"),
    ]:
        td = torch.load(path, map_location="cpu", weights_only=False)
        y0, W_T = td["labels"].long(), td["classifier_weight"].float()
        K = W_T.shape[0]
        tr, _ = stratified_split_indices(y0, K, 0.1, 0)
        f, lg, y0 = td["l3"].float()[tr], td["logits"].float()[tr], y0[tr]
        mu_g = f.mean(0, keepdim=True)
        rms = float((f - mu_g).pow(2).sum(1).mean().sqrt())
        x = (f - mu_g) / rms
        ml = lg.mean(0, keepdim=True).half().float()

        def _global(basis: torch.Tensor) -> torch.Tensor:
            W = dequantize_fingerprints(quantize_fingerprints((rms * (W_T @ basis)).float(), mode="int8"))
            return _zkl_t2(lg, dequantize_fingerprints(quantize_fingerprints(x @ basis, mode="2bit_lloyd")) @ W.T + ml)

        R_T, _ = make_pca_rand_orth_matrix(x, r, seed=0)
        kl_g = _global(R_T)
        rows = []
        for pi in pis:
            rng = np.random.RandomState(777)
            y = y0.clone()
            n = int(round(pi * len(y)))
            if n:
                idx = torch.from_numpy(rng.choice(len(y), size=n, replace=False))
                y[idx] = (y[idx] + torch.from_numpy(rng.randint(1, K, size=n))) % K
            M = torch.stack([x[y == c].mean(0) for c in range(K)])
            M_hat = dequantize_fingerprints(quantize_fingerprints(M, mode="int8"))
            u = x - M_hat[y]
            R_u, _ = make_pca_rand_orth_matrix(u, r, seed=0)
            W_u = dequantize_fingerprints(quantize_fingerprints((rms * (W_T @ R_u)).float(), mode="int8"))
            C_hat = dequantize_fingerprints(quantize_fingerprints((rms * (M_hat @ W_T.T)).float(), mode="int8"))
            kl_p = _zkl_t2(lg, C_hat[y] + dequantize_fingerprints(quantize_fingerprints(u @ R_u, mode="2bit_lloyd")) @ W_u.T + ml)
            kl_1, kl_2 = torch.minimum(kl_p, _global(R_u)), torch.minimum(kl_p, kl_g)
            # Exception index: send the nearest-centroid state only where it differs from the label.
            # One reassignment/refit step; decoder needs (label, flag, 7-bit state on flagged rows).
            s_1 = torch.cdist(x, M_hat).argmin(1)
            M_s = dequantize_fingerprints(quantize_fingerprints(torch.stack([x[s_1 == c].mean(0) for c in range(K)]), mode="int8"))
            state = torch.cdist(x, M_s).argmin(1)
            u_s = x - M_s[state]
            R_s, _ = make_pca_rand_orth_matrix(u_s, r, seed=0)
            W_s = dequantize_fingerprints(quantize_fingerprints((rms * (W_T @ R_s)).float(), mode="int8"))
            C_s = dequantize_fingerprints(quantize_fingerprints((rms * (M_s @ W_T.T)).float(), mode="int8"))
            lg_s = C_s[state] + dequantize_fingerprints(quantize_fingerprints(u_s @ R_s, mode="2bit_lloyd")) @ W_s.T + ml
            q = float((state != y).float().mean())
            joint = torch.bincount(y * K + state, minlength=K * K).double().view(K, K) / len(y)
            h_joint = float(-(joint[joint > 0] * joint[joint > 0].log2()).sum())
            p_y = joint.sum(1)
            h_cond = h_joint - float(-(p_y[p_y > 0] * p_y[p_y > 0].log2()).sum())
            rows.append({
                "pi": pi, "global": round(float(kl_g.mean()), 5), "pre_pca": round(float(kl_p.mean()), 5),
                "one_basis": round(float(kl_1.mean()), 5), "two_basis": round(float(kl_2.mean()), 5),
                "one_basis_rows_worse_than_global_pct": round(100.0 * float((kl_1 > kl_g + 1e-6).float().mean()), 2),
                "fallback_rate_pct": round(100.0 * float((kl_g < kl_p).float().mean()), 2),
                "exception_index": round(float(_zkl_t2(lg, lg_s).mean()), 5),
                "exception_rate_pct": round(100.0 * q, 2),
                "exception_bits_per_row": round(1.0 + q * math.ceil(math.log2(K)), 3),
                "entropy_state_given_label_bits": round(h_cond, 3),
                "wc_cos_pre_pca": _wc_metrics(lg, C_hat[y] + dequantize_fingerprints(quantize_fingerprints(u @ R_u, mode="2bit_lloyd")) @ W_u.T + ml, y0, K)["wc_cos"],
                "wc_cos_exception_index": _wc_metrics(lg, lg_s, y0, K)["wc_cos"],
            })
        out[tag] = rows
    return out


def compute_bge_kmeans_and_bits_audit() -> dict[str, Any]:
    cache = torch.load("results/nlp_bge_large_cache_50000.pt", map_location="cpu", weights_only=False)
    x = center_and_normalize(cache["teacher_feats_fp16"].float())
    N, d = x.shape
    R_g, eta_g = make_pca_rand_orth_matrix(x, 128, seed=42)
    xh_g = dequantize_fingerprints(quantize_fingerprints(x @ R_g, mode="2bit_lloyd")) @ R_g.T
    cos_g = float(F.cosine_similarity(x, xh_g, dim=1).mean().item())
    mse_g = float((x - xh_g).pow(2).sum(1).mean().item())
    km_res = {"global_2bit_r128": {"bytes_per_sent": 32.0, "eta": round(eta_g, 5), "mean_cos": round(cos_g, 5), "mse": round(mse_g, 5)}}
    for K_c, idx_b in [(64, 0.75), (256, 1.0)]:
        km = MiniBatchKMeans(n_clusters=K_c, random_state=42, batch_size=2048, n_init=3, max_iter=100)
        cid = torch.from_numpy(km.fit_predict(x.numpy())).long()
        cent_hat = dequantize_fingerprints(quantize_fingerprints(torch.from_numpy(km.cluster_centers_).float(), mode="int8"))
        u = x - cent_hat[cid]
        rho = float(u.pow(2).sum(1).mean().item())
        cent_b = (K_c * (d + 2)) / float(N)
        r_iso = int(((32.0 - idx_b - cent_b) * 4) // 4 * 4)
        for tag, r_use in [(f"k{K_c}_total32_r{r_iso}", r_iso), (f"k{K_c}_row32_r124", 124)]:
            R_u, eta_u = make_pca_rand_orth_matrix(u, r_use, seed=42)
            xh_u = cent_hat[cid] + dequantize_fingerprints(quantize_fingerprints(u @ R_u, mode="2bit_lloyd")) @ R_u.T
            cos_u = float(F.cosine_similarity(x, xh_u, dim=1).mean().item())
            mse_u = float((x - xh_u).pow(2).sum(1).mean().item())
            km_res[tag] = {
                "K_c": K_c, "r": r_use, "bytes_per_sent": round(r_use / 4.0 + idx_b + cent_b, 3),
                "rho": round(rho, 5), "eta_u": round(eta_u, 5),
                "mean_cos": round(cos_u, 5), "cos_delta": round(cos_u - cos_g, 5),
                "mse": round(mse_u, 5), "mse_gain": round(mse_g / mse_u, 4),
            }

    # Longitudinal 23-ckpt comparison (Naive 1/rho_r vs Finite-Rank Beta)
    longit = json.load(open("artifacts/summary_longitudinal_nc1.json"))
    naive_errs, beta_errs, beta_wins = [], [], 0
    for seq in longit.values():
        for r in seq:
            ne = abs(r["naive_1_over_rho"] - r["obs_gain_proj"]) / r["obs_gain_proj"] * 100.0
            be = float(r["pred_rel_err_pct"])
            naive_errs.append(ne); beta_errs.append(be)
            if be < ne:
                beta_wins += 1

    # Exact bit-doubling constants from summary_icml_spectral_and_cert.json D_b values
    spec = json.load(open("artifacts/summary_icml_spectral_and_cert.json"))["spectral_rate_distortion"]["d_gauss"]
    q_const = {
        "q_1_to_2": round(math.log2((1.0 - spec["2"]) / (1.0 - spec["1"])), 4),
        "q_2_to_4": round(math.log2((1.0 - spec["4"]) / (1.0 - spec["2"])), 4),
        "q_4_to_8": round(math.log2((1.0 - spec["8"]) / (1.0 - spec["4"])), 4),
    }
    return {
        "bge_kmeans_prepca": km_res,
        "longitudinal_23ckpt_comparison": {
            "n_checkpoints": len(beta_errs),
            "naive_1_over_rho_median_pct": round(float(np.median(naive_errs)), 2),
            "naive_1_over_rho_mean_pct": round(float(np.mean(naive_errs)), 2),
            "naive_1_over_rho_max_pct": round(float(np.max(naive_errs)), 2),
            "beta_pred_median_pct": round(float(np.median(beta_errs)), 2),
            "beta_pred_mean_pct": round(float(np.mean(beta_errs)), 2),
            "beta_pred_max_pct": round(float(np.max(beta_errs)), 2),
            "beta_wins_count": beta_wins,
        },
        "bit_doubling_constants": q_const,
    }


def main() -> None:
    out = {
        "r56_student_predictor_audit": compute_r56_student_predictor_audit(),
        "prepca_decomposition_and_two_basis": compute_prepca_decomposition_and_two_basis(),
        "causal_2d_phase_diagram": compute_causal_2d_phase_diagram(),
        "low_rate_router_under_noise": compute_low_rate_router_under_noise(),
        **compute_bge_kmeans_and_bits_audit(),
    }
    os.makedirs("artifacts", exist_ok=True)
    out_path = "artifacts/summary_icml_unified_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)
    print("WC-Cos correlations:", out["r56_student_predictor_audit"]["correlations"])
    print("23-ckpt comparison:", out["longitudinal_23ckpt_comparison"])
    print("Bit-doubling constants:", out["bit_doubling_constants"])


if __name__ == "__main__":
    main()
