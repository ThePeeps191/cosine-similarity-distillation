"""Monte Carlo and Real-Feature Verification of Revised Theorem 1 & Proposition 2.

Verifies:
1. Pairwise variance / MSE of normalized continuous orthogonal cosine estimator
   c_norm = (u^T P v) / (||u_|| ||v_||) vs 1-bit SimHash Charikar estimator G_1bit
   at identical bit budget B, confirming:
     Var(c_norm) ~= (b/B - 1/C_T) * sin^4(theta)
     Var(G_1bit) <= theta*(pi - theta)/B * sin^2(theta)
   and exact dominance interval: theta*(pi - theta) / sin^2(theta) < b - B/C_T.
2. Exact fraction of real feature pairs from ResNet-56 (CIFAR-100, C_T=64) and
   BGE-large (AllNLI, C_T=1024) lying inside the Theorem 1 dominance interval.
3. Exact bias vs RMSE trade-off of PCA+RandOrth vs Haar RandOrth on ResNet-32x4
   (C_T=256, r=64) and BGE-large (C_T=1024, r=128).
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from simhash_csd.core import (
    center_and_normalize,
    charikar_cosine_matrix,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    quantize_fingerprints,
    dequantize_fingerprints,
)


def h_theta(theta: float) -> float:
    s = math.sin(theta)
    if s < 1e-8:
        return float("inf")
    return theta * (math.pi - theta) / (s * s)


def find_dominance_cos_threshold(rhs: float, C_T: int | None = None) -> float:
    """Find c_max > 0 such that h(arccos(c)) < rhs * kappa(C_T, c) for all |c| < c_max."""
    lo, hi = 0.0, 0.9999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if C_T is not None:
            kappa = (C_T / (C_T - 1.0)) * ((C_T / (C_T + 2.0)) * (mid * mid) + (1.0 - mid * mid))
        else:
            kappa = 1.0
        if h_theta(math.acos(mid)) < rhs * kappa:
            lo = mid
        else:
            hi = mid
    return lo


def _softmax_weighted_stats(
    G_true: torch.Tensor,
    G_1bit: torch.Tensor,
    G_int8: torch.Tensor,
    c_max: float,
    tau: float,
    batch_size: int = 128,
) -> dict[str, float]:
    """Compute exact mini-batch softmax-weighted dominance share and weighted MSE."""
    n = G_true.shape[0]
    n_batches = n // batch_size
    shares, mse1_list, mse8_list = [], [], []
    eye = torch.eye(batch_size, dtype=torch.bool)
    for bi in range(n_batches):
        sl = slice(bi * batch_size, (bi + 1) * batch_size)
        gt = G_true[sl, sl]
        g1 = G_1bit[sl, sl]
        g8 = G_int8[sl, sl]
        logits = gt.masked_fill(eye, -1e9) / tau
        w = torch.softmax(logits, dim=1)  # exact row-wise KL target weights
        in_zone = (gt.abs() < c_max).float()
        shares.append(float((w * in_zone).sum(dim=1).mean()))
        mse1_list.append(float((w * (g1 - gt) ** 2).sum(dim=1).mean()))
        mse8_list.append(float((w * (g8 - gt) ** 2).sum(dim=1).mean()))
    return {
        "tau": tau,
        "batch_size": batch_size,
        "softmax_weight_in_dominance_zone": round(float(np.mean(shares)), 5),
        "softmax_weighted_mse_1bit": round(float(np.mean(mse1_list)), 5),
        "softmax_weighted_mse_int8": round(float(np.mean(mse8_list)), 5),
        "softmax_weighted_mse_ratio_int8_over_1bit": round(float(np.mean(mse8_list) / max(np.mean(mse1_list), 1e-12)), 2),
    }


def verify_normalized_estimator_mc(C: int = 64, B: int = 64, b: int = 8, n_trials: int = 5000) -> list[dict]:
    """Compare exact MC MSE of 1-bit QR-SimHash vs noiseless normalized orthogonal JL."""
    r_b = B // b
    r_1 = B
    rng = np.random.RandomState(42)
    cos_grid = [0.0, 0.25, 0.5, 0.7, 0.85, 0.92, 0.96]
    rows = []

    for c in cos_grid:
        theta = math.acos(c)
        u = np.zeros(C, dtype=np.float64)
        v = np.zeros(C, dtype=np.float64)
        u[0] = 1.0
        v[0] = c
        v[1] = math.sqrt(max(0.0, 1.0 - c * c))

        err_cont_norm = []
        err_cont_unnorm = []
        err_1bit_iid = []
        err_1bit_orth = []

        # Vectorized batching for speed
        for _ in range(n_trials):
            # Haar random orthogonal C x C
            G = rng.randn(C, C)
            Q, R = np.linalg.qr(G)
            Q = Q * np.sign(np.diag(R))
            # Continuous r_b-dim orthogonal projection (noiseless!)
            Q_b = Q[:, :r_b]
            u_p = Q_b.T @ u
            v_p = Q_b.T @ v
            c_unnorm = (C / r_b) * float(u_p @ v_p)
            c_norm = float(u_p @ v_p) / (np.linalg.norm(u_p) * np.linalg.norm(v_p) + 1e-12)
            err_cont_unnorm.append((c_unnorm - c) ** 2)
            err_cont_norm.append((c_norm - c) ** 2)

            # 1-bit QR-orthogonal SimHash (r_1 = C = 64)
            Q_1 = Q[:, :r_1]
            bu = np.where(Q_1.T @ u >= 0, 1.0, -1.0)
            bv = np.where(Q_1.T @ v >= 0, 1.0, -1.0)
            g_orth = math.sin(0.5 * math.pi * float(bu @ bv) / r_1)
            err_1bit_orth.append((g_orth - c) ** 2)

            # 1-bit i.i.d. Gaussian SimHash
            W = rng.randn(C, r_1)
            bu_i = np.where(W.T @ u >= 0, 1.0, -1.0)
            bv_i = np.where(W.T @ v >= 0, 1.0, -1.0)
            g_iid = math.sin(0.5 * math.pi * float(bu_i @ bv_i) / r_1)
            err_1bit_iid.append((g_iid - c) ** 2)

        theo_norm = ((1.0 / r_b) - (1.0 / C)) * (C / (C - 1.0)) * ((1.0 - c * c) ** 2)
        theo_1bit = (theta * (math.pi - theta) / r_1) * (math.sin(theta) ** 2)
        rows.append({
            "cos": c,
            "theta_deg": round(math.degrees(theta), 1),
            "h_theta": round(h_theta(theta), 3),
            "mc_mse_cont_norm": round(float(np.mean(err_cont_norm)), 5),
            "theo_var_cont_norm": round(theo_norm, 5),
            "mc_mse_cont_unnorm": round(float(np.mean(err_cont_unnorm)), 5),
            "mc_mse_1bit_iid": round(float(np.mean(err_1bit_iid)), 5),
            "mc_mse_1bit_orth": round(float(np.mean(err_1bit_orth)), 5),
            "theo_var_1bit_iid": round(theo_1bit, 5),
            "1bit_orth_wins_vs_norm": float(np.mean(err_1bit_orth)) < float(np.mean(err_cont_norm)),
        })
    return rows


def check_real_pair_distributions() -> dict:
    out = {}
    # 1. ResNet-56 CIFAR-100 (C_T=64, B=64, b=8 -> rhs = 7.0)
    r56_path = "results/teacher_resnet56_feats_n8.pt"
    if os.path.exists(r56_path):
        d = torch.load(r56_path, map_location="cpu", weights_only=False)
        u = center_and_normalize(d["l3"].float())[:2048]
        G = u @ u.T
        mask = ~torch.eye(len(u), dtype=torch.bool)
        vals = G[mask].abs().numpy()
        c_max = find_dominance_cos_threshold(8.0 - 64.0 / 64.0, C_T=64)
        frac_in = float((vals < c_max).mean())
        # Also measure actual empirical pairwise MAE: 1-bit r=64 vs INT8 r=8 (normalized)
        R64 = make_random_matrix(64, 64, seed=42, orthogonal=True)
        R8 = make_random_matrix(64, 8, seed=42, orthogonal=True)
        s1 = dequantize_fingerprints(quantize_fingerprints(u @ R64, mode="1bit"))
        s8 = F.normalize(dequantize_fingerprints(quantize_fingerprints(u @ R8, mode="int8")), p=2, dim=1)
        G_1bit = charikar_cosine_matrix(s1)
        G_int8 = s8 @ s8.T
        sw = _softmax_weighted_stats(G, G_1bit, G_int8, c_max=c_max, tau=0.15, batch_size=128)
        out["resnet56_c64_b64"] = {
            "rhs": 7.0,
            "c_max": round(c_max, 4),
            "theta_min_deg": round(math.degrees(math.acos(c_max)), 1),
            "frac_pairs_in_dominance_zone": round(frac_in, 5),
            "emp_mse_1bit_r64": round(float(((G_1bit[mask] - G[mask]) ** 2).mean()), 5),
            "emp_mse_int8_r8_norm": round(float(((G_int8[mask] - G[mask]) ** 2).mean()), 5),
            "emp_mae_1bit_r64": round(float((G_1bit[mask] - G[mask]).abs().mean()), 5),
            "emp_mae_int8_r8_norm": round(float((G_int8[mask] - G[mask]).abs().mean()), 5),
            **sw,
        }

    # 2. ResNet-32x4 (C_T=256, r=64): PCA+RandOrth vs Haar RandOrth bias-variance check
    r32_path = "results/teacher_resnet32x4_feats_n8.pt"
    if os.path.exists(r32_path):
        d = torch.load(r32_path, map_location="cpu", weights_only=False)
        u_all = center_and_normalize(d["l3"].float())
        u = u_all[:2048]
        G_true = u @ u.T
        mask = ~torch.eye(len(u), dtype=torch.bool)
        R_rand = make_random_matrix(256, 64, seed=42, orthogonal=True)
        R_pca, eta = make_pca_rand_orth_matrix(u_all, 64, seed=42)
        G_rand = charikar_cosine_matrix(dequantize_fingerprints(quantize_fingerprints(u @ R_rand, mode="1bit")))
        G_pca = charikar_cosine_matrix(dequantize_fingerprints(quantize_fingerprints(u @ R_pca, mode="1bit")))
        # Subspace cosine ground truth (what PCA+RandOrth estimates unbiasedly)
        u_sub = F.normalize(u @ R_pca, p=2, dim=1)
        G_sub = u_sub @ u_sub.T
        out["resnet32x4_pca_vs_rand_r64"] = {
            "eta_r": round(eta, 4),
            "rand_mae_vs_full": round(float((G_rand[mask] - G_true[mask]).abs().mean()), 5),
            "rand_bias_vs_full": round(float((G_rand[mask] - G_true[mask]).mean()), 5),
            "pca_mae_vs_full": round(float((G_pca[mask] - G_true[mask]).abs().mean()), 5),
            "pca_bias_vs_full": round(float((G_pca[mask] - G_true[mask]).mean()), 5),
            "pca_subspace_shift_mae": round(float((G_sub[mask] - G_true[mask]).abs().mean()), 5),
            "pca_mae_vs_subspace": round(float((G_pca[mask] - G_sub[mask]).abs().mean()), 5),
        }

    # 3. BGE-large (C_T=1024, B=128 and B=256): Dominance zone & PCA+RandOrth bias-variance
    nlp_path = "results/nlp_bge_large_cache_50000.pt"
    if os.path.exists(nlp_path):
        d = torch.load(nlp_path, map_location="cpu", weights_only=False)
        u_all = center_and_normalize(d["teacher_feats_fp16"].float())
        u = u_all[:2048]
        G_true = u @ u.T
        mask = ~torch.eye(len(u), dtype=torch.bool)
        vals = G_true[mask].abs().numpy()
        c_max_128 = find_dominance_cos_threshold(8.0 - 128.0 / 1024.0, C_T=1024)
        c_max_256 = find_dominance_cos_threshold(8.0 - 256.0 / 1024.0, C_T=1024)

        R_1bit_128 = make_random_matrix(1024, 128, seed=42, orthogonal=True)
        R_pca_128, eta_128 = make_pca_rand_orth_matrix(u_all, 128, seed=42)
        R_pca_256, eta_256 = make_pca_rand_orth_matrix(u_all, 256, seed=42)
        R_int8_32 = make_random_matrix(1024, 32, seed=42, orthogonal=True)
        G_1bit = charikar_cosine_matrix(dequantize_fingerprints(quantize_fingerprints(u @ R_1bit_128, mode="1bit")))
        G_pca = charikar_cosine_matrix(dequantize_fingerprints(quantize_fingerprints(u @ R_pca_128, mode="1bit")))
        G_pca_256 = charikar_cosine_matrix(dequantize_fingerprints(quantize_fingerprints(u @ R_pca_256, mode="1bit")))
        s8 = F.normalize(dequantize_fingerprints(quantize_fingerprints(u @ R_int8_32, mode="int8")), p=2, dim=1)
        G_int8 = s8 @ s8.T
        u_sub = F.normalize(u @ R_pca_128, p=2, dim=1)
        G_sub = u_sub @ u_sub.T
        sw_128 = _softmax_weighted_stats(G_true, G_1bit, G_int8, c_max=c_max_128, tau=0.07, batch_size=128)
        sw_256 = _softmax_weighted_stats(G_true, G_pca_256, G_int8, c_max=c_max_256, tau=0.07, batch_size=128)

        out["bge_large_c1024"] = {
            "c_max_B128": round(c_max_128, 4),
            "frac_in_zone_B128": round(float((vals < c_max_128).mean()), 5),
            "c_max_B256": round(c_max_256, 4),
            "frac_in_zone_B256": round(float((vals < c_max_256).mean()), 5),
            "eta_128_pca": round(eta_128, 4),
            "eta_256_pca": round(eta_256, 4),
            "emp_mse_1bit_rand_r128": round(float(((G_1bit[mask] - G_true[mask]) ** 2).mean()), 5),
            "emp_mse_1bit_pca_r128": round(float(((G_pca[mask] - G_true[mask]) ** 2).mean()), 5),
            "emp_mse_1bit_pca_r256": round(float(((G_pca_256[mask] - G_true[mask]) ** 2).mean()), 5),
            "emp_mse_int8_r32_norm": round(float(((G_int8[mask] - G_true[mask]) ** 2).mean()), 5),
            "pca_subspace_shift_mae": round(float((G_sub[mask] - G_true[mask]).abs().mean()), 5),
            "softmax_B128_rand": sw_128,
            "softmax_B256_pca": sw_256,
        }
    return out


def main() -> None:
    print("=== 1. Monte Carlo: 1-bit SimHash vs Normalized Continuous Orthogonal JL (C=64, B=64, b=8) ===", flush=True)
    mc = verify_normalized_estimator_mc(C=64, B=64, b=8, n_trials=4000)
    for row in mc:
        print(
            f"  cos={row['cos']:4.2f} ({row['theta_deg']:4.1f} deg, h={row['h_theta']:5.2f}) | "
            f"Norm-JL MC={row['mc_mse_cont_norm']:.5f} (theo {row['theo_var_cont_norm']:.5f}) | "
            f"1bit-Orth MC={row['mc_mse_1bit_orth']:.5f} (iid {row['mc_mse_1bit_iid']:.5f}, theo {row['theo_var_1bit_iid']:.5f}) | "
            f"1bit wins: {row['1bit_orth_wins_vs_norm']}"
        )

    print("\n=== 2. Real Feature Pair Distributions & PCA+RandOrth Bias-Variance ===", flush=True)
    real = check_real_pair_distributions()
    print(json.dumps(real, indent=2))

    os.makedirs("results", exist_ok=True)
    with open("results/summary_theory_verification.json", "w") as f:
        json.dump({"mc_c64_b64_b8": mc, "real_features": real}, f, indent=2)
    print("\nSaved results/summary_theory_verification.json")


if __name__ == "__main__":
    main()
