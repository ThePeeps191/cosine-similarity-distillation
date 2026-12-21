"""Zero-GPU Mechanistic Verification Suite for ICML Main Paper.

Computes and saves four reproducible mechanistic diagnostics strictly on the
leak-free 45k/5k teacher caches -> ``artifacts/summary_icml_mechanistic_cpu.json``:
  1. Pre-PCA Full-d Centroids + Residual-Subspace PCA vs Total-Feature PCA across ranks r
     (establishing the r < min(d, K-1) truncation-floor crossover critical for ImageNet-1K).
  2. Structured-Tail Sparse Residual Logits vs Flat-Tail Sparse vs Feature Readout (L) vs
     Mixed-Bit Residual Logit PCA (M) on BOTH Train (45k) and Held-Out Val (5k), under BOTH
     Z-KL (T=2) and DKD discrepancy (T=4, a=1, b=8), stratified by teacher correctness and
     confidence quartiles (Q1-Q4), plus 1-bit fallback repair on held-out val!
  3. Within-Class Classifier-Nullspace Energy Decomposition (total vs within-class residual
     energy inside ker(J_K W_proj) for R56 r=60 and R32x4 r=124).
  4. Exact Four-Way Logit Error Attribution (PCA truncation, INT8 centroid quantization,
     2-bit scalar residual quantization, and INT8 classifier readout quantization).
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from simhash_csd.core import (
    build_csd_artifacts,
    dequantize_fingerprints,
    dkd_loss_fn,
    logit_standardize,
    make_pca_rand_orth_matrix,
    pack_mixed_bit_residual,
    pack_sparse_topk,
    quantize_fingerprints,
    reconstruct_l3_sketches,
    unpack_mixed_bit_residual,
    unpack_sparse_topk,
    zkd_loss_fn,
)


def _stratified_split(labels: torch.Tensor, val_fraction: float = 0.1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    y = labels.cpu().numpy()
    rng = np.random.RandomState(seed)
    tr, va = [], []
    for c in sorted(np.unique(y)):
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        nv = int(round(len(ci) * val_fraction))
        va.append(ci[:nv])
        tr.append(ci[nv:])
    return torch.from_numpy(np.sort(np.concatenate(tr))).long(), torch.from_numpy(np.sort(np.concatenate(va))).long()


def _quant_int8_row(mat: torch.Tensor) -> torch.Tensor:
    sc = mat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(mat / sc).clamp(-127, 127).to(torch.int8)
    return q.float() * sc.half().float()


@torch.no_grad()
def analyze_pre_vs_post_pca(td: dict[str, torch.Tensor], tr_idx: torch.Tensor, ranks: list[int], num_classes: int = 100) -> list[dict[str, Any]]:
    """Compare Total-PCA + Post-Centroids vs Pre-PCA Full-d Centroids + Residual-Subspace PCA."""
    f = td["l3"].float()
    y = td["labels"].long()
    lg = td["logits"].float()
    w_cls = td["classifier_weight"].float()
    N_tr, d = len(tr_idx), f.shape[1]

    mu_f = f[tr_idx].mean(dim=0, keepdim=True)
    df = f - mu_f
    rms = float(df[tr_idx].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8).item())
    x = df / rms
    x_tr, y_tr = x[tr_idx], y[tr_idx]

    M_full = torch.zeros(num_classes, d)
    for c in range(num_classes):
        m = y_tr == c
        if m.any():
            M_full[c] = x_tr[m].mean(dim=0)
    M_full_hat = _quant_int8_row(M_full)
    u_full = x - M_full_hat[y]
    u_full_tr = u_full[tr_idx]
    rho_full = float(u_full_tr.pow(2).sum(dim=1).mean().item())
    mean_lg = lg[tr_idx].mean(dim=0, keepdim=True).half().float()

    rows = []
    for r in ranks:
        if r >= d:
            continue
        # Post-PCA (Total-feature PCA -> projected centroids -> 2-bit residual)
        R_tot, eta_tot = make_pca_rand_orth_matrix(x_tr, r=r, seed=0)
        h_tot = x @ R_tot
        m_tot = torch.zeros(num_classes, r)
        for c in range(num_classes):
            m = y_tr == c
            if m.any():
                m_tot[c] = h_tot[tr_idx[m]].mean(dim=0)
        m_tot_hat = _quant_int8_row(m_tot)
        pk_tot = quantize_fingerprints(h_tot - m_tot_hat[y], mode="2bit_lloyd", fit_indices=tr_idx)
        h_tot_hat = m_tot_hat[y] + dequantize_fingerprints(pk_tot)
        mse_tot = float((x_tr - (h_tot_hat[tr_idx] @ R_tot.T)).pow(2).sum(dim=1).mean().item())
        A_tot_hat = _quant_int8_row(rms * (w_cls @ R_tot))
        zkl_tot = float(zkd_loss_fn(h_tot_hat[tr_idx] @ A_tot_hat.T + mean_lg, lg[tr_idx], T=2.0).item())
        b_tot = (N_tr * ((r + 3) // 4) + 4 + 2 * num_classes * (r + 2) + 2 * num_classes) / N_tr

        # Pre-PCA (Full-d INT8 centroids -> Residual-Subspace PCA -> 2-bit residual)
        R_res, eta_u = make_pca_rand_orth_matrix(u_full_tr, r=r, seed=0)
        v_res = u_full @ R_res
        pk_res = quantize_fingerprints(v_res, mode="2bit_lloyd", fit_indices=tr_idx)
        v_res_hat = dequantize_fingerprints(pk_res)
        x_res_hat = M_full_hat[y] + v_res_hat @ R_res.T
        mse_res = float((x_tr - x_res_hat[tr_idx]).pow(2).sum(dim=1).mean().item())
        A_res_hat = _quant_int8_row(rms * (w_cls @ R_res))
        class_lg_hat = _quant_int8_row(rms * (M_full_hat @ w_cls.T))
        zkl_res = float(zkd_loss_fn(class_lg_hat[y_tr] + v_res_hat[tr_idx] @ A_res_hat.T + mean_lg, lg[tr_idx], T=2.0).item())
        b_res = (
            N_tr * ((r + 3) // 4) + 4 + num_classes * (d + 2)
            + num_classes * (r + 2) + num_classes * (num_classes + 2) + 2 * num_classes
        ) / N_tr

        rows.append({
            "r": r, "rho_full": round(rho_full, 5),
            "eta_tot": round(eta_tot, 4), "eta_res": round(eta_u, 4),
            "post_pca_full_mse": round(mse_tot, 5), "pre_pca_full_mse": round(mse_res, 5),
            "full_mse_gain_x": round(mse_tot / max(mse_res, 1e-12), 2),
            "post_pca_zkl_t2": round(zkl_tot, 5), "pre_pca_zkl_t2": round(zkl_res, 5),
            "zkl_gain_x": round(zkl_tot / max(zkl_res, 1e-12), 2),
            "post_pca_bytes_per_img": round(b_tot, 2), "pre_pca_bytes_per_img": round(b_res, 2),
        })
    return rows


@torch.no_grad()
def analyze_structured_sparse_and_buckets(
    td: dict[str, torch.Tensor], tr_idx: torch.Tensor, va_idx: torch.Tensor, r: int, num_classes: int = 100,
) -> dict[str, Any]:
    """Compare Flat Sparse, Class-Residual Sparse, Global/Residual/Fallback Readout, and Mixed-Bit PCA on train & held-out val."""
    lg = td["logits"].float()
    y = td["labels"].long()
    K = num_classes
    N_all = len(y)
    # Match exact 50k amortized byte budget of Feature Readout L
    target_bytes_all = N_all * ((r + 3) // 4) + 8 + 2 * K * (r + 2) + 2 * K
    b_per_img = target_bytes_all / float(N_all)

    art_g = build_csd_artifacts(
        td, num_classes=K, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="none", save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    art_r = build_csd_artifacts(
        td, num_classes=K, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual", residual_fallback="none",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    art_fb_arg = build_csd_artifacts(
        td, num_classes=K, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual", residual_fallback="argmax",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    art_fb_mkl = build_csd_artifacts(
        td, num_classes=K, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual", residual_fallback="min_kl",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    _, z_g = reconstruct_l3_sketches(art_g["sample_jl_artifacts"], labels=y)
    _, z_r = reconstruct_l3_sketches(art_r["sample_jl_artifacts"], labels=y)
    _, z_fb_arg = reconstruct_l3_sketches(art_fb_arg["sample_jl_artifacts"], labels=y)
    _, z_fb_mkl = reconstruct_l3_sketches(art_fb_mkl["sample_jl_artifacts"], labels=y)
    assert z_g is not None and z_r is not None and z_fb_arg is not None and z_fb_mkl is not None

    pk_m = pack_mixed_bit_residual(lg, y, num_classes=K, target_total_bytes=target_bytes_all, fit_indices=tr_idx)
    z_m = unpack_mixed_bit_residual(pk_m, y)

    k_flat = max(1, int((b_per_img - 4.0) // 2))
    z_flat = unpack_sparse_topk(pack_sparse_topk(lg, top_m=k_flat))

    # Structured-tail Class-Residual Sparse Top-k (fit INT8 class-mean logits strictly on tr_idx)
    mean_c = torch.zeros(K, K)
    for c in range(K):
        mc = y[tr_idx] == c
        if mc.any():
            mean_c[c] = lg[tr_idx[mc]].mean(dim=0)
    mean_c_hat = _quant_int8_row(mean_c)
    res_lg = lg - mean_c_hat[y]
    centroid_b = (K * (K + 2)) / float(N_all)
    k_res = max(1, int((b_per_img - centroid_b - 2.0) // 2))
    vals, idx_k = torch.topk(res_lg.abs(), k=k_res, dim=1)
    signed = torch.gather(res_lg, 1, idx_k)
    sc = vals[:, :1].clamp(min=1e-8) / 127.0
    q = torch.round(signed / sc).clamp(-127, 127).to(torch.int8)
    rec_res = torch.zeros_like(res_lg)
    rec_res.scatter_(1, idx_k, q.float() * sc.half().float())
    z_spres = mean_c_hat[y] + rec_res

    def _row_zkl(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        pt = F.softmax(logit_standardize(tgt) / 2.0, dim=1)
        return 4.0 * (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(logit_standardize(pred) / 2.0, dim=1))).sum(dim=1)

    def _dkd_disc(pred: torch.Tensor, tgt: torch.Tensor, ys: torch.Tensor) -> float:
        # DKD(pred || tgt) - DKD(tgt || tgt) = exact excess DKD discrepancy (T=4, a=1, b=8)
        d1 = float(dkd_loss_fn(pred, tgt, ys, T=4.0, alpha=1.0, beta=8.0).item())
        d0 = float(dkd_loss_fn(tgt, tgt, ys, T=4.0, alpha=1.0, beta=8.0).item())
        return round(max(0.0, d1 - d0), 5)

    # Confidence quartiles on held-out val
    val_probs = F.softmax(lg[va_idx], dim=1)
    val_conf = val_probs.amax(dim=1)
    val_corr = lg[va_idx].argmax(dim=1) == y[va_idx]
    qs = torch.quantile(val_conf, torch.tensor([0.25, 0.50, 0.75]))
    q_masks = [
        val_conf <= qs[0],
        (val_conf > qs[0]) & (val_conf <= qs[1]),
        (val_conf > qs[1]) & (val_conf <= qs[2]),
        val_conf > qs[2],
    ]

    codecs = {
        f"flat_sparse_k{k_flat}": z_flat,
        f"resid_sparse_k{k_res}": z_spres,
        "global_2bit_readout": z_g,
        "resid_2bit_readout_L": z_r,
        "resid_2bit_fb_argmax": z_fb_arg,
        "resid_2bit_fb_minkl": z_fb_mkl,
        "mixed_bit_logit_pca_M": z_m,
    }
    out_codecs: dict[str, Any] = {}
    for cname, z_hat in codecs.items():
        r_tr = _row_zkl(z_hat[tr_idx], lg[tr_idx])
        r_va = _row_zkl(z_hat[va_idx], lg[va_idx])
        tot_va = float(r_va.sum().item())
        wrong_share = float(r_va[~val_corr].sum().item() / max(tot_va, 1e-12))
        out_codecs[cname] = {
            "train_zkl_t2": round(float(r_tr.mean().item()), 5),
            "val_zkl_t2": round(float(r_va.mean().item()), 5),
            "train_dkd_disc": _dkd_disc(z_hat[tr_idx], lg[tr_idx], y[tr_idx]),
            "val_dkd_disc": _dkd_disc(z_hat[va_idx], lg[va_idx], y[va_idx]),
            "val_top1_agree_pct": round(100.0 * float((z_hat[va_idx].argmax(dim=1) == lg[va_idx].argmax(dim=1)).float().mean().item()), 2),
            "val_zkl_correct": round(float(r_va[val_corr].mean().item()), 5),
            "val_zkl_wrong": round(float(r_va[~val_corr].mean().item()), 5),
            "val_wrong_error_share_pct": round(100.0 * wrong_share, 2),
            "val_zkl_quartiles_Q1_to_Q4": [round(float(r_va[qm].mean().item()), 5) for qm in q_masks],
        }

    return {
        "budget_bytes_per_img": round(b_per_img, 3),
        "val_teacher_error_rate_pct": round(100.0 * float((~val_corr).float().mean().item()), 2),
        "codecs": out_codecs,
    }


@torch.no_grad()
def analyze_nullspace_and_error_attribution(
    td: dict[str, torch.Tensor], tr_idx: torch.Tensor, r: int, num_classes: int = 100,
) -> dict[str, Any]:
    """Measure total & within-class nullspace energy AND exact 4-way logit error attribution."""
    f = td["l3"].float()
    y = td["labels"].long()
    lg = td["logits"].float()
    w_cls = td["classifier_weight"].float()
    K = num_classes

    art = build_csd_artifacts(
        td, num_classes=K, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    sja = art["sample_jl_artifacts"]
    h_dec, z_dec = reconstruct_l3_sketches(sja, labels=y)
    assert z_dec is not None

    # 1. Exact nullspace energy decomposition (total vs within-class residual!)
    w_dec = dequantize_fingerprints(sja["classifier_readout"]["W_proj"], device="cpu").double()
    w_cent = w_dec - w_dec.mean(dim=0, keepdim=True)
    _, sv, vt = torch.linalg.svd(w_cent, full_matrices=True)
    rank_w = int((sv > 1e-6 * sv[0].clamp(min=1e-12)).sum().item())
    null_dim = r - rank_w
    h_tr = h_dec[tr_idx].double()
    y_tr = y[tr_idx]
    m_tr = torch.zeros(K, r, dtype=torch.float64)
    for c in range(K):
        mc = y_tr == c
        if mc.any():
            m_tr[c] = h_tr[mc].mean(dim=0)
    u_tr = h_tr - m_tr[y_tr]

    if null_dim > 0:
        v_null = vt[rank_w:, :].T
        p_null = v_null @ v_null.T
        tot_null_frac = float(((h_tr @ p_null).pow(2).sum() / h_tr.pow(2).sum().clamp(min=1e-12)).item())
        within_null_frac = float(((u_tr @ p_null).pow(2).sum() / u_tr.pow(2).sum().clamp(min=1e-12)).item())
        between_null_frac = float((((h_tr - u_tr) @ p_null).pow(2).sum() / (h_tr - u_tr).pow(2).sum().clamp(min=1e-12)).item())
    else:
        tot_null_frac = within_null_frac = between_null_frac = 0.0

    # 2. Exact 4-stage cumulative Z-KL error attribution (PCA trunc -> INT8 readout -> INT8 centroids -> 2-bit residual)
    mu_f = f[tr_idx].mean(dim=0, keepdim=True)
    df = f - mu_f
    rms = float(df[tr_idx].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8).item())
    x = df / rms
    R, eta_r = make_pca_rand_orth_matrix(x[tr_idx], r=r, seed=0)
    h_exact = x @ R
    A_exact = rms * (w_cls @ R)
    A_int8 = dequantize_fingerprints(sja["classifier_readout"]["W_proj"])
    ml_exact = lg[tr_idx].mean(dim=0, keepdim=True)
    ml_fp16 = sja["classifier_readout"]["mean_logits"].float().unsqueeze(0)

    z_pca_only = h_exact[tr_idx] @ A_exact.T + ml_exact
    z_pca_plus_int8w = h_exact[tr_idx] @ A_int8.T + ml_fp16
    # Continuous exact centroids vs INT8 centroids with 2-bit residuals
    m_exact = torch.zeros(K, r)
    for c in range(K):
        mc = y_tr == c
        if mc.any():
            m_exact[c] = h_exact[tr_idx[mc]].mean(dim=0)
    pk_exact_c = quantize_fingerprints(h_exact - m_exact[y], mode="2bit_lloyd", fit_indices=tr_idx)
    h_2bit_exact_c = m_exact[y] + dequantize_fingerprints(pk_exact_c)
    z_2bit_exact_c_exact_w = h_2bit_exact_c[tr_idx] @ A_exact.T + ml_exact

    return {
        "r": r,
        "eta_r": round(eta_r, 5),
        "centered_classifier_rank": rank_w,
        "nullspace_dim": null_dim,
        "nullspace_total_energy_pct": round(100.0 * tot_null_frac, 3),
        "nullspace_within_class_energy_pct": round(100.0 * within_null_frac, 3),
        "nullspace_between_class_energy_pct": round(100.0 * between_null_frac, 3),
        "zkl_t2_attribution": {
            "stage1_pca_truncation_only": round(float(zkd_loss_fn(z_pca_only, lg[tr_idx], T=2.0).item()), 6),
            "stage2_pca_plus_int8_readout": round(float(zkd_loss_fn(z_pca_plus_int8w, lg[tr_idx], T=2.0).item()), 6),
            "stage3_pca_plus_2bit_exact_centroids_exact_w": round(float(zkd_loss_fn(z_2bit_exact_c_exact_w, lg[tr_idx], T=2.0).item()), 6),
            "stage4_full_deployed_codec": round(float(zkd_loss_fn(z_dec[tr_idx], lg[tr_idx], T=2.0).item()), 6),
        },
    }


def main() -> None:
    r56 = torch.load("results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt", map_location="cpu", weights_only=False)
    r32 = torch.load("results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt", map_location="cpu", weights_only=False)
    tr56, va56 = _stratified_split(r56["labels"], 0.1, 0)
    tr32, va32 = _stratified_split(r32["labels"], 0.1, 0)

    out = {
        "pre_vs_post_pca": {
            "cifar100_r56_45k": analyze_pre_vs_post_pca(r56, tr56, [16, 28, 32, 48, 60]),
            "cifar100_r32x4_45k": analyze_pre_vs_post_pca(r32, tr32, [16, 28, 32, 60, 64, 96, 124]),
        },
        "structured_sparse_and_buckets": {
            "cifar100_r56_45k": analyze_structured_sparse_and_buckets(r56, tr56, va56, r=60),
            "cifar100_r32x4_45k": analyze_structured_sparse_and_buckets(r32, tr32, va32, r=124),
        },
        "nullspace_and_attribution": {
            "cifar100_r56_45k": analyze_nullspace_and_error_attribution(r56, tr56, r=60),
            "cifar100_r32x4_45k": analyze_nullspace_and_error_attribution(r32, tr32, r=124),
        },
    }
    os.makedirs("artifacts", exist_ok=True)
    out_p = "artifacts/summary_icml_mechanistic_cpu.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)

    for k, na in out["nullspace_and_attribution"].items():
        print(
            f"[Nullspace {k}] rank={na['centered_classifier_rank']}/{na['r']} (null={na['nullspace_dim']}) | "
            f"Total={na['nullspace_total_energy_pct']:.2f}% | WithinClass={na['nullspace_within_class_energy_pct']:.2f}% | "
            f"BetweenClass={na['nullspace_between_class_energy_pct']:.2f}% | Attr={na['zkl_t2_attribution']}"
        )
    for k, sb in out["structured_sparse_and_buckets"].items():
        print(f"\n[Val/Train Codecs {k}] budget={sb['budget_bytes_per_img']} B/img | val_err={sb['val_teacher_error_rate_pct']}%")
        for cn, st in sb["codecs"].items():
            print(
                f"  {cn:<24s} | trZKL={st['train_zkl_t2']:.5f} vaZKL={st['val_zkl_t2']:.5f} | "
                f"trDKD={st['train_dkd_disc']:.4f} vaDKD={st['val_dkd_disc']:.4f} | "
                f"vaTop1={st['val_top1_agree_pct']:5.2f}% | wrongShare={st['val_wrong_error_share_pct']:5.1f}%"
            )
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
