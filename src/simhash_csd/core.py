"""Core mathematics, compression, losses, and privacy auditing for CSD++.

Implements:
1. Seed-generated orthogonal / Gaussian Johnson-Lindenstrauss (JL) reference matrices (4-byte storage).
2. Fingerprint quantization & bit-packing (fp32, fp16, int8, 1-bit SimHash) with exact byte accounting.
3. Fast vectorized offline teacher feature & artifact extraction (single teacher pass, then discarded).
4. Training-only learnable projection heads (zero inference overhead, enables cross-architecture KD).
5. Principled CSD++ loss components:
   - Centered Projected Cosine Alignment (L_proj)
   - Johnson-Lindenstrauss Intra-Batch Relational Cosine Distillation (L_rel, 100% architecture-agnostic)
   - Prototype-Anchored Semantic Cosine Similarity Distillation (L_anchor, ultra-compact & architecture-agnostic)
6. Quantitative feature-inversion privacy audit (linear Ridge + MLP attackers).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from simhash_csd.data import _load_raw_cifar100, augment_cifar_batch


# ============================================================================
# 1. Seed-Generated Random Reference Matrices (4-byte storage!)
# ============================================================================

def make_random_matrix(
    in_dim: int,
    r: int,
    seed: int = 42,
    orthogonal: bool = True,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create a frozen random reference matrix R of shape (in_dim, r) with unit-norm columns.

    When ``orthogonal=True``:
    - If ``r <= in_dim``, columns are strictly orthonormal via QR decomposition (Stiefel manifold),
      achieving strictly lower Johnson-Lindenstrauss variance than i.i.d. Gaussian projections.
    - If ``r > in_dim``, stacks orthogonal blocks so columns remain maximally spread.

    Storage cost: only the 32-bit integer ``seed`` (4 bytes) is needed to regenerate R.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    if orthogonal:
        blocks = []
        remaining = r
        while remaining > 0:
            k = min(in_dim, remaining)
            g = torch.randn(in_dim, k, generator=gen)
            q, _ = torch.linalg.qr(g, mode="reduced")
            blocks.append(q)
            remaining -= k
        R = torch.cat(blocks, dim=1)
    else:
        R = torch.randn(in_dim, r, generator=gen)

    R = F.normalize(R, p=2, dim=0)
    return R.to(device)


def make_pca_rand_orth_matrix(
    features_unit: torch.Tensor,
    r: int,
    seed: int = 42,
    max_fit: int = 15000,
    device: torch.device | str = "cpu",
    whiten_beta: float = 0.0,
) -> tuple[torch.Tensor, float]:
    """Top-r PCA subspace followed by an isotropic random orthogonal rotation.

    When r < C_T (e.g. wide teachers such as ResNet-32x4 C_T=256 or BGE-large
    C_T=1024), pure isotropic random projection retains only r/C_T of the feature
    variance. Projecting onto the top-r PCA basis P_pca first and then applying
    an isotropic random orthogonal rotation Q_rand preserves Charikar's
    asymptotically unbiased angle estimator within the top-r subspace (avoiding
    ITQ cube-corner snapping) while capturing >90% of teacher variance at zero
    extra offline storage bytes.

    When ``whiten_beta > 0``, applies soft spectral whitening ``Sigma^{-beta/2}``
    inside the top-r PCA subspace before ``Q_rand`` to raise bits of information
    per quantized coordinate.

    Returns ``(R, energy_frac)`` where ``energy_frac`` is the retained variance
    fraction eta_r in (0, 1].
    """
    x = features_unit.detach().cpu().float()
    N, C = x.shape
    if r > C or (r == C and whiten_beta == 0.0):
        R = make_random_matrix(C, r, seed=seed, orthogonal=True, device=device)
        return R, 1.0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    if N > max_fit:
        perm = torch.randperm(N, generator=gen)[:max_fit]
        v_tr = x[perm]
    else:
        v_tr = x

    cov = (v_tr.T @ v_tr) / float(max(1, v_tr.shape[0]))
    evals, evecs = torch.linalg.eigh(cov)
    evals_pos = evals.clamp(min=0.0)
    energy_frac = float((evals_pos[-r:].sum() / evals_pos.sum().clamp(min=1e-12)).item())
    p_pca = evecs[:, -r:]  # (C, r)
    q_rand = make_random_matrix(r, r, seed=seed, orthogonal=True, device="cpu")
    if whiten_beta > 0.0:
        ev_top = evals_pos[-r:]
        eps = float(ev_top.max().item()) * 1e-4 + 1e-8
        scale = (ev_top + eps).pow(-0.5 * whiten_beta)
        # Preserve overall RMS energy of the top-r subspace
        scale = scale / scale.pow(2).mean().sqrt().clamp(min=1e-8)
        R = (p_pca * scale.unsqueeze(0)) @ q_rand
    else:
        R = F.normalize(p_pca @ q_rand, p=2, dim=0)
    return R.to(device), energy_frac


def make_itq_matrix(
    features_unit: torch.Tensor,
    r: int,
    seed: int = 42,
    n_iter: int = 15,
    max_fit: int = 15000,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Data-adaptive PCA + Iterative Quantization (ITQ) orthonormal rotation matrix.

    Finds an orthonormal projection R in R^{C x r} maximizing variance preservation
    (top-r PCA subspace) and minimizing 1-bit sign quantization distortion via ITQ
    (Gong et al., CVPR 2011). Because R is discarded immediately after offline
    teacher hashing and is never used by the student, it requires ZERO extra storage
    bytes compared to isotropic random orthogonal projections.
    """
    x = features_unit.detach().cpu().float()
    N, C = x.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    if N > max_fit:
        perm = torch.randperm(N, generator=gen)[:max_fit]
        v_tr = x[perm]
    else:
        v_tr = x

    k_pca = min(r, C)
    cov = (v_tr.T @ v_tr) / float(max(1, v_tr.shape[0]))
    _, evecs = torch.linalg.eigh(cov)
    p_pca = evecs[:, -k_pca:]  # (C, k_pca) top orthonormal eigenvectors
    z_pca = v_tr @ p_pca       # (M, k_pca)

    q_itq = make_random_matrix(k_pca, k_pca, seed=seed, orthogonal=True, device="cpu")
    for _ in range(n_iter):
        b_z = torch.where(z_pca @ q_itq >= 0, 1.0, -1.0)
        u_s, _, vt_s = torch.linalg.svd(z_pca.T @ b_z, full_matrices=False)
        q_itq = u_s @ vt_s

    r_main = p_pca @ q_itq  # (C, k_pca)
    if r > C:
        r_extra = make_random_matrix(C, r - C, seed=seed + 1009, orthogonal=True, device="cpu")
        R = torch.cat([r_main, r_extra], dim=1)
    else:
        R = r_main
    R = F.normalize(R, p=2, dim=0)
    return R.to(device)


# ============================================================================
# 2. Quantization, Bit-Packing, and Exact Byte Accounting
# ============================================================================

# Exact 2-bit optimal Gaussian Lloyd-Max quantizer constants for N(0, 1) (Max, 1960):
# Thresholds: {-inf, -0.98159883, 0.0, +0.98159883, +inf}
# Reconstruction levels: {-1.51041761, -0.45278004, +0.45278004, +1.51041761}
# Theoretical MSE distortion D_2 = 0.117482 (11.75% vs 36.34% for 1-bit sign).
LLOYD_2BIT_THRESH: float = 0.98159883
LLOYD_2BIT_LEVELS: tuple[float, float, float, float] = (
    -1.51041761,
    -0.45278004,
    0.45278004,
    1.51041761,
)


def quantize_fingerprints(
    x: torch.Tensor,
    mode: str = "int8",
    fit_indices: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Quantize a (N, r) fingerprint tensor into a compact storage pack.

    Modes:
        - ``"fp32"``      : uncompressed float32 (4 bytes/elem)
        - ``"fp16"``      : float16 (2 bytes/elem)
        - ``"int8"``      : per-row symmetric int8 + fp16 scale (1 byte/elem + 2 bytes/row)
        - ``"2bit_lloyd"``: 4-level global Gaussian Lloyd-Max bit-packed into uint8
                            (0.25 bytes/elem = 2 bits/elem + 4 bytes global sigma total, 0 per-row scale bytes!)
        - ``"1bit"``      : SimHash sign bit-packing into uint8 (0.125 bytes/elem = 1 bit/elem!)
    """
    x_cpu = x.detach().cpu().float()
    N, r = x_cpu.shape

    if mode == "fp32":
        return {"mode": "fp32", "data": x_cpu, "shape": (N, r)}
    elif mode == "fp16":
        return {"mode": "fp16", "data": x_cpu.half(), "shape": (N, r)}
    elif mode == "int8":
        scale = x_cpu.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(x_cpu / scale).clamp(-127, 127).to(torch.int8)
        return {"mode": "int8", "data": q, "scale": scale.half().squeeze(1), "shape": (N, r)}
    elif mode == "int8_angular":
        # Per-row max-abs INT8 without storing FP16 row scales (1.0 B/coord exact):
        # valid for scale-invariant angular/cosine/relational feature objectives.
        scale = x_cpu.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(x_cpu / scale).clamp(-127, 127).to(torch.int8)
        return {"mode": "int8_angular", "data": q, "shape": (N, r)}
    elif mode == "4bit_lloyd":
        x_fit = x_cpu[fit_indices.cpu().long()] if fit_indices is not None else x_cpu
        sigma = x_fit.pow(2).mean().sqrt().clamp(min=1e-8)
        z = (x_cpu / sigma).numpy()
        _, thresh, _ = _gaussian_lloyd_max_codebook(4)
        q = torch.from_numpy(np.searchsorted(thresh, z).astype(np.uint8))  # in [0, 15]
        if r % 2 != 0:
            q_pad = F.pad(q, (0, 1), value=0)
        else:
            q_pad = q
        packed = ((q_pad[:, 0::2] << 4) | q_pad[:, 1::2]).contiguous()
        return {
            "mode": "4bit_lloyd",
            "data": packed,
            "sigma": sigma.reshape(1).to(torch.float32),
            "shape": (N, r),
        }
    elif mode == "2bit_lloyd":
        x_fit = x_cpu[fit_indices.cpu().long()] if fit_indices is not None else x_cpu
        sigma = x_fit.pow(2).mean().sqrt().clamp(min=1e-8)
        z = x_cpu / sigma
        # Map into 2-bit codes {0, 1, 2, 3}:
        #   0: z < -t, 1: -t <= z < 0, 2: 0 <= z < t, 3: z >= t
        q = torch.zeros((N, r), dtype=torch.uint8)
        q = torch.where(z >= -LLOYD_2BIT_THRESH, torch.ones_like(q), q)
        q = torch.where(z >= 0.0, torch.full_like(q, 2), q)
        q = torch.where(z >= LLOYD_2BIT_THRESH, torch.full_like(q, 3), q)
        pad = (4 - (r % 4)) % 4
        if pad > 0:
            q_pad = F.pad(q, (0, pad), value=0)
        else:
            q_pad = q
        packed = (
            (q_pad[:, 0::4] << 6)
            | (q_pad[:, 1::4] << 4)
            | (q_pad[:, 2::4] << 2)
            | q_pad[:, 3::4]
        ).contiguous()
        return {
            "mode": "2bit_lloyd",
            "data": packed,
            "sigma": sigma.reshape(1).to(torch.float32),
            "shape": (N, r),
        }
    elif mode == "1bit":
        bits = (x_cpu >= 0).numpy().astype(np.uint8)
        packed = np.packbits(bits, axis=1)
        return {"mode": "1bit", "data": torch.from_numpy(packed), "shape": (N, r)}
    else:
        raise ValueError(f"Unknown quantization mode: {mode}")


def dequantize_fingerprints(pack: dict[str, Any], device: torch.device | str = "cpu") -> torch.Tensor:
    """Reconstruct float32 tensor of shape (N, r) from a quantized pack.

    For ``"1bit"``, returns ``{-1.0, +1.0}`` sign vectors of shape (N, r).
    For ``"2bit_lloyd"``, returns ``{-1.5104, -0.4528, +0.4528, +1.5104} * sigma`` of shape (N, r).
    """
    mode = pack["mode"]
    N, r = pack["shape"]
    if mode == "fp32":
        return pack["data"].to(device=device, dtype=torch.float32)
    elif mode == "fp16":
        return pack["data"].to(device=device, dtype=torch.float32)
    elif mode == "int8":
        q = pack["data"].to(device=device, dtype=torch.float32)
        s = pack["scale"].to(device=device, dtype=torch.float32).unsqueeze(1)
        return q * s
    elif mode == "int8_angular":
        return pack["data"].to(device=device, dtype=torch.float32) / 127.0
    elif mode == "4bit_lloyd":
        packed = pack["data"].to(device=device)
        hi = (packed >> 4) & 15
        lo = packed & 15
        codes = torch.stack([hi, lo], dim=2).reshape(N, -1)[:, :r].long()
        levels, _, _ = _gaussian_lloyd_max_codebook(4)
        lut = torch.from_numpy(levels).to(device=device, dtype=torch.float32)
        sigma = pack["sigma"].to(device=device, dtype=torch.float32)
        return lut[codes] * sigma
    elif mode == "2bit_lloyd":
        packed = pack["data"].to(device=device)
        b0 = (packed >> 6) & 3
        b1 = (packed >> 4) & 3
        b2 = (packed >> 2) & 3
        b3 = packed & 3
        codes = torch.stack([b0, b1, b2, b3], dim=2).reshape(N, -1)[:, :r].long()
        lut = torch.tensor(LLOYD_2BIT_LEVELS, device=device, dtype=torch.float32)
        sigma = pack["sigma"].to(device=device, dtype=torch.float32)
        return lut[codes] * sigma
    elif mode == "1bit":
        unpacked = np.unpackbits(pack["data"].numpy(), axis=1)[:, :r]
        signs = torch.from_numpy(unpacked.astype(np.float32) * 2.0 - 1.0)
        return signs.to(device=device)
    else:
        raise ValueError(f"Unknown quantization mode: {mode}")


def quantize_norms_uint8(
    norms: torch.Tensor,
    fit_indices: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Quantize per-sample scalar feature L2 norms into 1 byte/sample (+ 8 bytes global bounds)."""
    v = norms.detach().cpu().float().reshape(-1)
    v_fit = v[fit_indices.cpu().long()] if fit_indices is not None else v
    vmin = torch.quantile(v_fit, 0.005)
    vmax = torch.quantile(v_fit, 0.995)
    span = (vmax - vmin).clamp(min=1e-6)
    q = torch.round(((v.clamp(vmin, vmax) - vmin) / span) * 255.0).clamp(0, 255).to(torch.uint8)
    return {
        "mode": "norm_uint8",
        "data": q,
        "bounds": torch.stack([vmin, span]).to(torch.float32),
        "shape": (v.numel(),),
    }


def dequantize_norms_uint8(pack: dict[str, Any], device: torch.device | str = "cpu") -> torch.Tensor:
    """Reconstruct per-sample scalar L2 norms from a 1-byte/sample pack."""
    q = pack["data"].to(device=device, dtype=torch.float32)
    bounds = pack["bounds"].to(device=device, dtype=torch.float32)
    return bounds[0] + (q / 255.0) * bounds[1]


_GAUSS_LLOYD_CACHE: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}


def _gaussian_lloyd_max_codebook(bits: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact 1D standard-Gaussian Lloyd-Max (levels, thresholds, normalized_mse) for b in 1..6.

    Iterates until exact centroid-threshold convergence (tol=1e-12) and evaluates the
    exact Gaussian MSE integral (never assuming convergence via 1 - E[Q^2]).
    """
    if bits in _GAUSS_LLOYD_CACHE:
        return _GAUSS_LLOYD_CACHE[bits]
    assert 1 <= bits <= 6
    m = 1 << bits
    # Symmetric initialization spanning [-3.0, +3.0]
    levels = np.linspace(-3.0, 3.0, m, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2500):
        thresh = 0.5 * (levels[:-1] + levels[1:])
        edges = np.concatenate(([-np.inf], thresh, [np.inf]))
        new_levels = np.empty_like(levels)
        for k in range(m):
            a, b = edges[k], edges[k + 1]
            pa = 0.0 if np.isneginf(a) else 0.5 * (1.0 + math.erf(a * inv_sqrt2))
            pb = 1.0 if np.isposinf(b) else 0.5 * (1.0 + math.erf(b * inv_sqrt2))
            mass = max(pb - pa, 1e-15)
            fa = 0.0 if np.isneginf(a) else inv_sqrt2pi * math.exp(-0.5 * a * a)
            fb = 0.0 if np.isposinf(b) else inv_sqrt2pi * math.exp(-0.5 * b * b)
            new_levels[k] = (fa - fb) / mass
        if float(np.max(np.abs(new_levels - levels))) < 1e-12:
            levels = new_levels
            break
        levels = new_levels
    thresh = 0.5 * (levels[:-1] + levels[1:])
    # Exact general Gaussian MSE integral: 1 + sum_k [q_k^2*(Phi(b)-Phi(a)) - 2*q_k*(phi(a)-phi(b))]
    edges = np.concatenate(([-np.inf], thresh, [np.inf]))
    nmse = 1.0
    for k in range(m):
        a, b = edges[k], edges[k + 1]
        pa = 0.0 if np.isneginf(a) else 0.5 * (1.0 + math.erf(a * inv_sqrt2))
        pb = 1.0 if np.isposinf(b) else 0.5 * (1.0 + math.erf(b * inv_sqrt2))
        fa = 0.0 if np.isneginf(a) else inv_sqrt2pi * math.exp(-0.5 * a * a)
        fb = 0.0 if np.isposinf(b) else inv_sqrt2pi * math.exp(-0.5 * b * b)
        qk = float(levels[k])
        nmse += (qk * qk) * (pb - pa) - 2.0 * qk * (fa - fb)
    nmse = max(0.0, float(nmse))
    res = (levels.astype(np.float32), thresh.astype(np.float32), nmse)
    _GAUSS_LLOYD_CACHE[bits] = res
    return res


def pack_mixed_bit_residual(
    matrix: torch.Tensor,
    labels: torch.Tensor,
    target_total_bytes: int,
    num_classes: int = 100,
    fit_indices: torch.Tensor | None = None,
    center_rows: bool = True,
    max_bits: int = 5,
    uniform_bits: int | None = None,
    use_class_residual: bool = True,
) -> dict[str, Any]:
    """Exact-budget class-conditional residual transform codec (mixed-bit or uniform PCA).

    Fits class centroids (INT8), within-class residual PCA basis (INT8), per-component
    bit allocation (1..max_bits via greedy Gaussian marginal distortion reduction), and
    Lloyd-Max scales strictly on ``fit_indices`` (zero validation leakage).
    Packs codes into an exact tight bitstream strictly within ``target_total_bytes``.
    """
    x = matrix.detach().cpu().float()
    if center_rows:
        x = x - x.mean(dim=1, keepdim=True)
    N, D = x.shape
    y = labels.detach().cpu().long()
    fit_idx = fit_indices.detach().cpu().long() if fit_indices is not None else torch.arange(N, dtype=torch.long)
    y_fit = y[fit_idx]

    if use_class_residual:
        m_c = torch.zeros(num_classes, D, dtype=torch.float32)
        for c in range(num_classes):
            mask = y_fit == c
            if mask.any():
                m_c[c] = x[fit_idx[mask]].mean(dim=0)
        centroids_pack = quantize_fingerprints(m_c, mode="int8")
        m_hat = dequantize_fingerprints(centroids_pack)
        e_all = x - m_hat[y]
        centroid_bytes = compute_pack_bytes(centroids_pack)
    else:
        g_mean = x[fit_idx].mean(dim=0, keepdim=True)
        centroids_pack = {"mode": "fp16", "data": g_mean.half(), "shape": (1, D)}
        m_hat = g_mean.half().float()
        e_all = x - m_hat
        centroid_bytes = compute_pack_bytes(centroids_pack)

    if target_total_bytes < centroid_bytes:
        raise ValueError(
            f"Infeasible target_total_bytes={target_total_bytes}: mandatory centroid table "
            f"requires {centroid_bytes} bytes."
        )

    # Fit PCA strictly on training-row residuals
    e_fit = e_all[fit_idx]
    cov = (e_fit.T @ e_fit) / float(max(1, len(fit_idx)))
    evals, evecs = torch.linalg.eigh(cov.double())
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=0.0).float()
    V = evecs[:, order].float()  # (D, D)
    # Drop null modes (e.g. constant-shift zero eigenvalue when center_rows=True)
    valid_d = int((evals > 1e-10 * evals[0].clamp(min=1e-12)).sum().item())
    valid_d = max(1, min(valid_d, D))
    evals = evals[:valid_d]
    V = V[:, :valid_d]

    # Distortion factors D(b) for b = 0..max_bits
    dist_tbl = [1.0] + [_gaussian_lloyd_max_codebook(b)[2] for b in range(1, max_bits + 1)]

    # Allocate bits greedily while respecting exact total byte budget (shared tables + bitstream)
    bits_alloc = np.zeros(valid_d, dtype=np.int32)
    n_active = 0

    def _cost_bytes(total_bits_per_sample: int, active_cols: int) -> int:
        # Exact tensor-payload byte formula matching compute_pack_bytes(pack):
        # V_T is INT8 (active_cols, D) + FP16 scale per active col (2B)
        v_bytes = active_cols * (D + 2) if active_cols > 0 else 0
        meta_bytes = active_cols * 3  # FP16 sigma (2B) + uint8 bit-width (1B) per active PC
        stream_bytes = (N * total_bits_per_sample + 7) // 8
        return centroid_bytes + v_bytes + meta_bytes + stream_bytes

    if uniform_bits is not None:
        ub = int(uniform_bits)
        for j in range(valid_d):
            if _cost_bytes((j + 1) * ub, j + 1) <= target_total_bytes:
                bits_alloc[j] = ub
            else:
                break
    else:
        cur_bits = 0
        while True:
            best_j = -1
            best_gain = -1.0
            for j in range(valid_d):
                b = int(bits_alloc[j])
                if b >= max_bits:
                    continue
                next_active = n_active + (1 if b == 0 else 0)
                if _cost_bytes(cur_bits + 1, next_active) > target_total_bytes:
                    continue
                gain = float(evals[j].item()) * (dist_tbl[b] - dist_tbl[b + 1])
                if gain > best_gain:
                    best_gain = gain
                    best_j = j
            if best_j < 0 or best_gain <= 0.0:
                break
            if bits_alloc[best_j] == 0:
                n_active += 1
            bits_alloc[best_j] += 1
            cur_bits += 1

    active_idx = np.where(bits_alloc > 0)[0]
    active_bits = bits_alloc[active_idx].astype(np.uint8)
    V_act = V[:, active_idx]  # (D, d_act)
    # Quantize V_act^T (d_act, D) so each principal component column has its own INT8 scale
    V_pack = quantize_fingerprints(V_act.T.contiguous(), mode="int8")
    V_hat = dequantize_fingerprints(V_pack).T  # (D, d_act)

    # Project residuals onto quantized basis and quantize each component with exact b_j-bit Lloyd-Max
    coeffs = (e_all @ V_hat).numpy()  # (N, d_act)
    coeffs_fit = coeffs[fit_idx.numpy()]
    sigmas = np.sqrt(np.mean(coeffs_fit ** 2, axis=0)).clip(min=1e-8).astype(np.float32)

    # Pack bitstream tightly into uint8 array
    total_b = int(active_bits.sum())
    bit_chunks: list[np.ndarray] = []
    for k_col, b in enumerate(active_bits):
        b_int = int(b)
        _, thresh, _ = _gaussian_lloyd_max_codebook(b_int)
        z_col = coeffs[:, k_col] / sigmas[k_col]
        codes = np.searchsorted(thresh, z_col).astype(np.uint8)  # in [0, 2^b - 1]
        for shift in range(b_int - 1, -1, -1):
            bit_chunks.append(((codes >> shift) & 1).astype(np.uint8))
    if bit_chunks:
        bit_matrix = np.stack(bit_chunks, axis=1).reshape(-1)  # length N * total_b
        packed_stream = torch.from_numpy(np.packbits(bit_matrix))
    else:
        packed_stream = torch.zeros(0, dtype=torch.uint8)

    pack_out = {
        "mode": "mixed_bit_residual",
        "use_class_residual": use_class_residual,
        "centroids": centroids_pack,
        "V_T": V_pack,
        "sigmas": torch.from_numpy(sigmas).half(),
        "bits": torch.from_numpy(active_bits),
        "stream": packed_stream,
        "shape": (N, D),
        "total_bits_per_sample": total_b,
    }
    realized = compute_pack_bytes(pack_out)
    assert realized <= target_total_bytes, f"Budget overflow: {realized} > {target_total_bytes}"
    return pack_out


def unpack_mixed_bit_residual(
    pack: dict[str, Any],
    labels: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Reconstruct dense (N, D) float32 matrix from a ``mixed_bit_residual`` pack."""
    N, D = pack["shape"]
    if pack["use_class_residual"]:
        assert labels is not None
        m_hat = dequantize_fingerprints(pack["centroids"], device="cpu")
        base = m_hat[labels.detach().cpu().long()]
    else:
        base = dequantize_fingerprints(pack["centroids"], device="cpu").expand(N, D)

    active_bits = pack["bits"].numpy().astype(np.int32)
    total_b = int(active_bits.sum())
    if total_b == 0:
        return base.to(device=device, dtype=torch.float32)

    raw_bits = np.unpackbits(pack["stream"].numpy())[: N * total_b].reshape(N, total_b)
    sigmas = pack["sigmas"].float().numpy()
    d_act = len(active_bits)
    coeffs_hat = np.empty((N, d_act), dtype=np.float32)
    pos = 0
    for k_col, b in enumerate(active_bits):
        b_int = int(b)
        levels, _, _ = _gaussian_lloyd_max_codebook(b_int)
        codes = np.zeros(N, dtype=np.int32)
        for s in range(b_int):
            codes = (codes << 1) | raw_bits[:, pos + s].astype(np.int32)
        pos += b_int
        coeffs_hat[:, k_col] = levels[codes] * sigmas[k_col]

    V_hat = dequantize_fingerprints(pack["V_T"], device="cpu").T  # (D, d_act)
    recon = base + torch.from_numpy(coeffs_hat) @ V_hat.T
    return recon.to(device=device, dtype=torch.float32)


def pack_sparse_topk(
    matrix: torch.Tensor,
    top_m: int = 12,
    quant: str = "int8",
) -> dict[str, Any]:
    """Compress a (N, K) similarity or logit matrix by storing only top-m entries per row.

    Also stores the per-row mean of the remaining (K - m) entries (or the row minimum
    when m == K) as a constant flat-tail fill for omitted coordinates.
    """
    x = matrix.detach().cpu().float()
    N, K = x.shape
    m = min(top_m, K)
    vals, idx = torch.topk(x, k=m, dim=1)  # (N, m)

    # Compute mean of non-top-m entries per row (when m == K, anchor at row minimum)
    if m < K:
        total_sum = x.sum(dim=1)
        top_sum = vals.sum(dim=1)
        rest_mean = (total_sum - top_sum) / float(K - m)
    else:
        rest_mean = vals.amin(dim=1)

    idx_dtype = torch.uint8 if K <= 256 else torch.int16
    idx_packed = idx.to(idx_dtype)

    if quant == "int8":
        vmin = rest_mean.unsqueeze(1)
        vmax = vals.amax(dim=1, keepdim=True)
        span = (vmax - vmin).clamp(min=1e-6)
        q = torch.round(((vals - vmin) / span) * 255.0).clamp(0, 255).to(torch.uint8)
        return {
            "mode": "sparse_int8",
            "indices": idx_packed,
            "values": q,
            "vmin": vmin.squeeze(1).half(),
            "span": span.squeeze(1).half(),
            "shape": (N, K),
        }
    elif quant == "fp16":
        return {
            "mode": "sparse_fp16",
            "indices": idx_packed,
            "values": vals.half(),
            "rest_mean": rest_mean.half(),
            "shape": (N, K),
        }
    else:
        raise ValueError(f"Unsupported sparse quant: {quant}")


def unpack_sparse_topk(pack: dict[str, Any], device: torch.device | str = "cpu") -> torch.Tensor:
    """Reconstruct dense (N, K) matrix from a sparse top-m pack."""
    N, K = pack["shape"]
    idx = pack["indices"].to(device=device, dtype=torch.long)
    if pack["mode"] == "sparse_int8":
        vmin = pack["vmin"].to(device=device, dtype=torch.float32).unsqueeze(1)
        span = pack["span"].to(device=device, dtype=torch.float32).unsqueeze(1)
        vals = vmin + (pack["values"].to(device=device, dtype=torch.float32) / 255.0) * span
        out = vmin.expand(N, K).clone()
        out.scatter_(1, idx, vals)
        return out
    elif pack["mode"] == "sparse_fp16":
        rest = pack["rest_mean"].to(device=device, dtype=torch.float32).unsqueeze(1)
        vals = pack["values"].to(device=device, dtype=torch.float32)
        out = rest.expand(N, K).clone()
        out.scatter_(1, idx, vals)
        return out
    else:
        raise ValueError(f"Unknown sparse pack mode: {pack['mode']}")


def pack_resid_sparse_topk(
    matrix: torch.Tensor,
    labels: torch.Tensor,
    top_m: int = 6,
    num_classes: int = 100,
    fit_indices: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Class-residual sparse top-m INT8 logit codec (fair non-strawman sparse baseline).

    Subtracts INT8-quantized class-mean logits (fit strictly on ``fit_indices``), then
    stores the top-m largest-magnitude residual entries per row in symmetric per-row INT8
    (with zero fill for omitted residual entries).
    """
    x = matrix.detach().cpu().float()
    y = labels.detach().cpu().long()
    N, K = x.shape
    src = fit_indices.detach().cpu().long() if fit_indices is not None else torch.arange(N, dtype=torch.long)
    y_src = y[src]

    cls_mean = torch.zeros(num_classes, K, dtype=torch.float32)
    for c in range(num_classes):
        m = y_src == c
        if m.any():
            cls_mean[c] = x[src[m]].mean(dim=0)
    cls_pack = quantize_fingerprints(cls_mean, mode="int8")
    cls_hat = dequantize_fingerprints(cls_pack)
    res = x - cls_hat[y]

    m_eff = min(int(top_m), K)
    _, idx = torch.topk(res.abs(), k=m_eff, dim=1)
    vals = torch.gather(res, 1, idx)
    scale = vals.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    q = torch.round((vals / scale) * 127.0).clamp(-127, 127).to(torch.int8)
    idx_dtype = torch.uint8 if K <= 256 else torch.int16
    return {
        "mode": "resid_sparse_int8",
        "class_means": cls_pack,
        "indices": idx.to(idx_dtype),
        "values": q,
        "scale": scale.squeeze(1).half(),
        "shape": (N, K),
    }


def unpack_resid_sparse_topk(
    pack: dict[str, Any],
    labels: torch.Tensor,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Reconstruct dense (N, K) logits from a class-residual sparse INT8 pack."""
    if pack["mode"] != "resid_sparse_int8":
        raise ValueError(f"Unknown resid_sparse pack mode: {pack['mode']}")
    N, K = pack["shape"]
    y = labels.to(device=device, dtype=torch.long)
    cls_hat = dequantize_fingerprints(pack["class_means"], device=device)
    out = cls_hat[y].clone()
    idx = pack["indices"].to(device=device, dtype=torch.long)
    scale = pack["scale"].to(device=device, dtype=torch.float32).unsqueeze(1)
    vals = (pack["values"].to(device=device, dtype=torch.float32) / 127.0) * scale
    out.scatter_add_(1, idx, vals)
    return out


def compute_pack_bytes(obj: Any) -> int:
    """Recursively compute exact payload bytes of a tensor or artifact dict."""
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        total = 0
        for k, v in obj.items():
            if k in ("mode", "shape"):
                continue
            if k == "seed":
                total += 4  # 32-bit PRNG seed
            else:
                total += compute_pack_bytes(v)
        return total
    if isinstance(obj, (list, tuple)):
        return sum(compute_pack_bytes(x) for x in obj)
    return 0


def charikar_cosine_matrix(signs: torch.Tensor) -> torch.Tensor:
    """Estimate pairwise cosine similarities from {-1, +1} SimHash sketches via Charikar's theorem.

    For two sign vectors s_i, s_j in {-1, +1}^r:
        agreement_fraction = 0.5 * (1 + (s_i . s_j) / r)
        d_H / r            = 0.5 * (1 - (s_i . s_j) / r)
        cos_est(i, j)      = cos(pi * d_H / r) = sin(pi/2 * (s_i . s_j) / r)
    """
    r = signs.shape[1]
    dot = (signs @ signs.T) / float(r)
    dot = dot.clamp(-1.0, 1.0)
    return torch.sin((math.pi / 2.0) * dot)


# ============================================================================
# 3. Training-Only Learnable Projection Head (Zero Inference Cost!)
# ============================================================================

class ProjectorHead(nn.Module):
    """Lightweight training-only projector mapping student features (C_S) -> target dim (r).

    Discarded completely after training -> 0 extra parameters and 0 FLOPs at test time!
    Enables cross-architecture distillation (C_S != C_T) and removes basis rigidity.
    """

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        if hidden_dim is None:
            self.net = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, out_dim, bias=False),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualRelHead(nn.Module):
    """Lightweight training-only residual MLP head for relational distillation.

    Maps centered student features f_S -> f_S + MLP(f_S) (zero-initialized output
    so it starts as identity), decoupling relational geometry supervision from
    final-layer Cross-Entropy Neural Collapse. Discarded completely after training
    (0 extra inference parameters, 0 extra offline storage bytes).
    """

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h = hidden_dim or max(dim * 2, 128)
        self.fc1 = nn.Linear(dim, h)
        self.norm = nn.LayerNorm(h)
        self.fc2 = nn.Linear(h, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + self.fc2(F.gelu(self.norm(self.fc1(x)))), p=2, dim=1)


class BussgangProjector(nn.Module):
    """Training-only orthogonal linear head for 1-to-2-bit offline subspace recovery.

    Maps student representations (C_S) -> teacher sketch space (r) with orthogonal
    initialization and configurable Stiefel constraint:
      - ``orth_param="soft"``         : unconstrained weight + Frobenius Stiefel penalty
      - ``orth_param="newton_schulz"``: differentiable Newton-Schulz polar retraction
      - ``orth_param="cayley"``       : exact PyTorch orthogonal parametrization (Cayley map, VkD-style)
      - ``orth_param="matrix_exp"``   : exact PyTorch orthogonal parametrization (matrix exponential, VkD-style)

    Discarded completely after training (0 extra inference parameters, 0 extra
    offline storage bytes, 100% cross-architecture and label-free).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        exact_orth: bool = False,
        ns_steps: int = 8,
        orth_param: str = "soft",
        use_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        if exact_orth and orth_param == "soft":
            orth_param = "newton_schulz"
        self.orth_param = orth_param
        self.exact_orth = orth_param != "soft"
        self.ns_steps = ns_steps
        self.linear = nn.Linear(in_dim, out_dim, bias=use_bias)
        nn.init.orthogonal_(self.linear.weight)
        if orth_param in ("cayley", "matrix_exp"):
            nn.utils.parametrizations.orthogonal(
                self.linear,
                name="weight",
                orthogonal_map=orth_param,
                use_trivialization=True,
            )

    def _get_weight(self) -> torch.Tensor:
        w = self.linear.weight  # (out_dim, in_dim)
        if self.orth_param != "newton_schulz":
            return w
        # Differentiable Newton-Schulz polar retraction onto the Stiefel manifold.
        with torch.no_grad():
            v = F.normalize(torch.ones(w.shape[1], device=w.device, dtype=w.dtype), dim=0)
            for _ in range(3):
                u = F.normalize(w @ v, dim=0)
                v = F.normalize(w.T @ u, dim=0)
            sigma_max = (u @ (w @ v)).abs().clamp(min=1e-6) * 1.05
        x = w / sigma_max
        if self.out_dim >= self.in_dim:
            eye = torch.eye(self.in_dim, device=w.device, dtype=w.dtype)
            for _ in range(self.ns_steps):
                x = 0.5 * x @ (3.0 * eye - x.T @ x)
        else:
            eye = torch.eye(self.out_dim, device=w.device, dtype=w.dtype)
            for _ in range(self.ns_steps):
                x = 0.5 * (3.0 * eye - x @ x.T) @ x
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.orth_param in ("cayley", "matrix_exp"):
            return self.linear(x)
        return F.linear(x, self._get_weight(), self.linear.bias)

    def orth_penalty(self) -> torch.Tensor:
        if self.exact_orth:
            p = next(self.parameters())
            return torch.zeros((), device=p.device, dtype=p.dtype)
        w = self.linear.weight  # (out_dim, in_dim)
        if self.out_dim >= self.in_dim:
            gram = w.T @ w
            eye = torch.eye(self.in_dim, device=w.device, dtype=w.dtype)
        else:
            gram = w @ w.T
            eye = torch.eye(self.out_dim, device=w.device, dtype=w.dtype)
        return (gram - eye).pow(2).mean()


class MLPProjector(nn.Module):
    """Training-only 2-layer MLP projector (SRD-style, discarded after training -> 0 inference params)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.exact_orth = True
        h = hidden_dim or max(in_dim * 4, out_dim * 2, 256)
        self.fc1 = nn.Linear(in_dim, h, bias=False)
        self.bn1 = nn.BatchNorm1d(h)
        self.fc2 = nn.Linear(h, out_dim, bias=False)
        nn.init.orthogonal_(self.fc1.weight)
        nn.init.orthogonal_(self.fc2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.bn1(self.fc1(x)), inplace=True))

    def orth_penalty(self) -> torch.Tensor:
        p = self.fc1.weight
        return torch.zeros((), device=p.device, dtype=p.dtype)


def bussgang_1bit_loss(
    projector: nn.Module,
    s_feat: torch.Tensor,
    t_sketch_batch: torch.Tensor,
    mode: str = "orth_cos",
    orth_weight: float = 1.0,
    bussgang_alpha: float | None = None,
    bce_temp: float = 1.0,
    target_norms: torch.Tensor | None = None,
    target_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Pointwise orthogonal recovery loss from 1-bit or 2-bit offline teacher sketches.

    Supported modes:
      - ``"orth_cos"``      : scale-free cosine distance + Stiefel penalty
      - ``"orth_mse"``      : alpha-calibrated unit-sphere MSE + Stiefel penalty
      - ``"orth_smooth_l1"``: Smooth-L1 matching against normalized or norm-scaled targets + Stiefel penalty
      - ``"orth_l2_raw"``   : Direct unnormalized MSE against raw/2-bit targets (VkD-style) + Stiefel penalty
      - ``"linear_mse"``    : unconstrained linear MSE onto unit-normalized targets
      - ``"linear_cos"``    : unconstrained linear cosine distance
      - ``"orth_bce"``      : Wang, Ge & Wu (TPAMI) LSH-BCE loss with temperature ``bce_temp`` + Stiefel penalty
      - ``"bn_mse"``        : Differentiable affine-free batch standardization MSE (VkD/SRD-style)
      - ``"bn_mse_global_t"``: Student differentiable BN vs. precomputed global target stats (zero batch target noise)
      - ``"bn_smooth_l1"``  : Differentiable affine-free batch standardization Smooth-L1
      - ``"bn_logsum"``     : Robust log(1 + ||d_i||_2^2) on batch-standardized features
      - ``"bn_logpower4"``  : Per-example log-mean fourth-power loss on batch-standardized features (AAAI 2024 Eq. 11)
    """
    z_s = projector(s_feat.float())
    t_f = t_sketch_batch.float()
    b_unit = F.normalize(t_f, p=2, dim=1)
    alpha = math.sqrt(2.0 / math.pi) if bussgang_alpha is None else float(bussgang_alpha)
    reg = (orth_weight * projector.orth_penalty()) if (orth_weight > 0.0 and hasattr(projector, "orth_penalty")) else 0.0

    if mode == "orth_cos":
        loss = (1.0 - F.cosine_similarity(z_s, b_unit, dim=1, eps=1e-8)).mean()
        return loss + reg
    elif mode == "orth_cos_norm":
        # Decoupled directional cosine + scale-invariant per-sample norm correlation (0 extra bytes!)
        l_dir = (1.0 - F.cosine_similarity(z_s, b_unit, dim=1, eps=1e-8)).mean()
        sn = z_s.norm(p=2, dim=1)
        tn = t_f.norm(p=2, dim=1)
        sn_c = sn - sn.mean()
        tn_c = tn - tn.mean()
        l_mag = 1.0 - F.cosine_similarity(sn_c.unsqueeze(0), tn_c.unsqueeze(0), dim=1, eps=1e-8).squeeze(0)
        return l_dir + 0.1 * l_mag + reg
    elif mode == "orth_mse":
        target = b_unit * target_norms.float().unsqueeze(1) if target_norms is not None else b_unit
        loss = (z_s * alpha - target).pow(2).sum(dim=1).mean()
        return loss + reg
    elif mode == "orth_smooth_l1":
        target = (b_unit * target_norms.float().unsqueeze(1)) if target_norms is not None else t_f
        loss = F.smooth_l1_loss(z_s, target, reduction="mean") * float(z_s.shape[1])
        return loss + reg
    elif mode == "orth_l2_raw":
        target = (b_unit * target_norms.float().unsqueeze(1)) if target_norms is not None else t_f
        loss = (z_s - target).pow(2).sum(dim=1).mean()
        return loss + reg
    elif mode == "linear_mse":
        return (z_s - b_unit).pow(2).sum(dim=1).mean()
    elif mode == "linear_cos":
        return (1.0 - F.cosine_similarity(z_s, b_unit, dim=1, eps=1e-8)).mean()
    elif mode == "orth_bce":
        r = t_f.shape[1]
        targets = (t_f > 0).float()
        scale = math.sqrt(float(r)) / max(float(bce_temp), 1e-6)
        loss = F.binary_cross_entropy_with_logits(z_s * scale, targets)
        return loss + reg
    elif mode in ("bn_mse", "bn_mse_global_t", "bn_logsum", "bn_logpower4", "bn_smooth_l1"):
        # Differentiable affine-free batch standardization (Miles & Mikolajczyk AAAI 2024 / VkD CVPR 2024):
        # Standardizes each coordinate across the mini-batch (dim=0), preserving per-sample
        # feature magnitudes encoded in 2-bit center_std sketches at zero extra bytes.
        eps = 1e-4 if mode == "bn_logpower4" else 1e-5
        zs_bn = (z_s - z_s.mean(dim=0, keepdim=True)) / z_s.var(dim=0, unbiased=False, keepdim=True).add(eps).sqrt()
        if mode == "bn_mse_global_t" and target_stats is not None:
            t_mean, t_std = target_stats
            zt_bn = (t_f - t_mean) / t_std
        else:
            zt_bn = (t_f - t_f.mean(dim=0, keepdim=True)) / t_f.var(dim=0, unbiased=False, keepdim=True).add(eps).sqrt()
        if mode in ("bn_mse", "bn_mse_global_t"):
            loss = F.mse_loss(zs_bn, zt_bn)
        elif mode == "bn_smooth_l1":
            loss = F.smooth_l1_loss(zs_bn, zt_bn)
        elif mode == "bn_logpower4":
            loss = ((zs_bn - zt_bn).abs().pow(4).mean(dim=1) + 1e-6).log().mean()
        else:
            loss = torch.log1p((zs_bn - zt_bn).pow(2).sum(dim=1)).mean()
        return loss + reg
    else:
        raise ValueError(f"Unknown bussgang_mode: {mode}")


# ============================================================================
# 4. Fast Offline Teacher Extraction & Artifact Construction
# ============================================================================

@torch.no_grad()
def extract_teacher_features(
    teacher: nn.Module,
    config: Any,
    n_augmentations: int = 8,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Single-pass vectorized offline extraction of multi-view averaged teacher representations.

    After this returns, the teacher model can be permanently discarded.
    """
    device = config.device
    teacher.eval()

    imgs, labels = _load_raw_cifar100("./data", train=True)
    mean = torch.tensor(config.cifar_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(config.cifar_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    N = len(imgs)
    l2_dim, l3_dim = teacher.feature_dims
    all_l2 = torch.zeros(N, l2_dim, dtype=torch.float32)
    all_l3 = torch.zeros(N, l3_dim, dtype=torch.float32)
    all_logits = torch.zeros(N, config.num_classes, dtype=torch.float32)

    # Include 1 clean view + (n_augmentations - 1) augmented views for low-variance targets
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        raw_x = imgs[start:end].to(device)
        B = raw_x.size(0)

        sum_l2 = torch.zeros(B, l2_dim, device=device, dtype=torch.float32)
        sum_l3 = torch.zeros(B, l3_dim, device=device, dtype=torch.float32)
        sum_logits = torch.zeros(B, config.num_classes, device=device, dtype=torch.float32)

        for v in range(n_augmentations):
            if v == 0:
                xv = raw_x
            else:
                xv = augment_cifar_batch(raw_x, pad=4, flip_prob=0.5)
            xv = (xv - mean) / std
            with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                logits, l2, l3 = teacher(xv, return_features="multi")
            p2 = F.adaptive_avg_pool2d(l2.float(), (1, 1)).flatten(1)
            p3 = F.adaptive_avg_pool2d(l3.float(), (1, 1)).flatten(1)
            sum_l2 += p2
            sum_l3 += p3
            sum_logits += logits.float()

        all_l2[start:end] = (sum_l2 / n_augmentations).cpu()
        all_l3[start:end] = (sum_l3 / n_augmentations).cpu()
        all_logits[start:end] = (sum_logits / n_augmentations).cpu()

    return {
        "l2": all_l2,
        "l3": all_l3,
        "logits": all_logits,
        "labels": labels.clone(),
        "classifier_weight": teacher.classifier_weight.detach().cpu().float(),
    }


def build_csd_artifacts(
    teacher_data: dict[str, torch.Tensor],
    num_classes: int = 100,
    r: int = 32,
    r_l2: int | None = None,
    quant: str = "int8",
    orthogonal: bool = True,
    seed: int = 42,
    top_m: int = 12,
    center: bool = True,
    use_itq: bool = False,
    use_pca_rand_orth: bool = False,
    train_indices: torch.Tensor | None = None,
    whiten_beta: float = 0.0,
    feat_norm_mode: str = "center_l2",
    save_norm_uint8: bool = False,
    class_mean_control: bool = False,
    residual_mode: str = "none",
    residual_pca_mode: str = "post_pca",
    residual_fallback: str = "none",
    save_classifier_readout: bool = False,
) -> dict[str, Any]:
    """Construct compact, offline distillation artifacts from extracted teacher representations.

    When ``train_indices`` is provided (e.g. during held-out validation splits),
    global feature means, norms, PCA subspaces, class centroids, classifier readout
    statistics, and Lloyd-Max scales are fit strictly on ``train_indices`` so there
    is zero validation leakage.
    """
    f_l2 = teacher_data["l2"].float()
    f_l3 = teacher_data["l3"].float()
    logits = teacher_data["logits"].float()
    labels = teacher_data["labels"].long()
    W_T = teacher_data["classifier_weight"].float()
    fit_idx = train_indices.cpu().long() if train_indices is not None else None
    src_idx_fit = fit_idx if fit_idx is not None else torch.arange(f_l3.shape[0])
    src_labels_fit = labels[src_idx_fit]

    # Optional class-mean-sketch control: replace each sample's teacher feature with its
    # class centroid (fit strictly on train_indices if provided) to isolate class-level
    # clustering from instance-level dark knowledge.
    if class_mean_control:
        f_l3_cm = torch.zeros_like(f_l3)
        f_l2_cm = torch.zeros_like(f_l2)
        for c in range(num_classes):
            m_src = src_labels_fit == c
            m_all = labels == c
            if m_src.any():
                f_l3_cm[m_all] = f_l3[src_idx_fit[m_src]].mean(dim=0, keepdim=True)
                f_l2_cm[m_all] = f_l2[src_idx_fit[m_src]].mean(dim=0, keepdim=True)
        f_l3 = f_l3_cm
        f_l2 = f_l2_cm

    # Feature normalization mode
    norm_l3_pack: dict[str, Any] | None = None
    rms_l3_val = 1.0
    if feat_norm_mode == "layer_norm":
        # VkD-style per-sample channel standardization (zero mean, unit std across channels)
        c_l2 = F.layer_norm(f_l2, (f_l2.shape[1],)) / math.sqrt(float(f_l2.shape[1]))
        c_l3 = F.layer_norm(f_l3, (f_l3.shape[1],)) / math.sqrt(float(f_l3.shape[1]))
        raw_norms_l3 = f_l3.norm(p=2, dim=1)
    elif feat_norm_mode == "center_std":
        # Global mean centering + global RMS normalization (preserves relative per-sample L2 norms)
        mean_l2 = f_l2[src_idx_fit].mean(dim=0, keepdim=True)
        mean_l3 = f_l3[src_idx_fit].mean(dim=0, keepdim=True)
        d_l2 = f_l2 - mean_l2
        d_l3 = f_l3 - mean_l3
        rms_l2 = d_l2[src_idx_fit].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
        rms_l3 = d_l3[src_idx_fit].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
        rms_l3_val = float(rms_l3.item())
        c_l2 = d_l2 / rms_l2
        c_l3 = d_l3 / rms_l3
        raw_norms_l3 = d_l3.norm(p=2, dim=1) / rms_l3
    elif center:
        mean_l2 = f_l2[src_idx_fit].mean(dim=0, keepdim=True)
        mean_l3 = f_l3[src_idx_fit].mean(dim=0, keepdim=True)
        d_l2 = f_l2 - mean_l2
        d_l3 = f_l3 - mean_l3
        rms_l3 = d_l3[src_idx_fit].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8)
        rms_l3_val = float(rms_l3.item())
        raw_norms_l3 = d_l3.norm(p=2, dim=1) / rms_l3
        c_l2 = F.normalize(d_l2, p=2, dim=1)
        c_l3 = F.normalize(d_l3, p=2, dim=1)
    else:
        raw_norms_l3 = f_l3.norm(p=2, dim=1) / f_l3.norm(p=2, dim=1).mean().clamp(min=1e-8)
        c_l2 = F.normalize(f_l2, p=2, dim=1)
        c_l3 = F.normalize(f_l3, p=2, dim=1)

    if save_norm_uint8:
        norm_l3_pack = quantize_norms_uint8(raw_norms_l3, fit_indices=fit_idx)

    # Projection matrices: seed-generated orthogonal JL (4B), PCA+RandOrth (0B), or PCA+ITQ (0B)
    if residual_pca_mode not in ("post_pca", "pre_pca", "mid_pca"):
        raise ValueError(f"Unknown residual_pca_mode: {residual_pca_mode}")
    r2_eff = min(r if r_l2 is None else int(r_l2), f_l2.shape[1])
    energy_l3 = min(1.0, float(r) / float(f_l3.shape[1]))
    energy_l2 = min(1.0, float(r2_eff) / float(f_l2.shape[1]))
    c_l3_fit = c_l3[src_idx_fit]
    c_l2_fit = c_l2[src_idx_fit]

    pre_pca_basis: torch.Tensor | None = None
    m_c_hat_full: torch.Tensor | None = None
    class_centroids_l3_pack: dict[str, Any] | None = None
    residual_gamma_val: torch.Tensor | None = None
    fallback_pack: dict[str, Any] | None = None

    if residual_mode == "class_residual" and residual_pca_mode in ("pre_pca", "mid_pca"):
        # Full-d INT8 class centroids subtracted before coding:
        #   - "pre_pca": residual basis R_u fit on within-class residuals u_fit (optimal)
        #   - "mid_pca": intermediate control with full-d centroids + total-feature PCA basis R_T
        m_c_full = torch.zeros(num_classes, c_l3.shape[1], dtype=torch.float32)
        for c in range(num_classes):
            mask_src = src_labels_fit == c
            if mask_src.any():
                m_c_full[c] = c_l3[src_idx_fit[mask_src]].mean(dim=0)
        class_centroids_l3_pack = quantize_fingerprints(m_c_full, mode="int8")
        m_c_hat_full = dequantize_fingerprints(class_centroids_l3_pack)
        u_full = c_l3 - m_c_hat_full[labels]
        pca_fit_src = c_l3_fit if residual_pca_mode == "mid_pca" else u_full[src_idx_fit]
        if use_pca_rand_orth or whiten_beta > 0.0:
            R3, energy_l3 = make_pca_rand_orth_matrix(pca_fit_src, r, seed=seed, whiten_beta=whiten_beta)
            R2, energy_l2 = make_pca_rand_orth_matrix(c_l2_fit, r2_eff, seed=seed + 1, whiten_beta=whiten_beta)
        elif use_itq:
            R3 = make_itq_matrix(pca_fit_src, r, seed=seed)
            R2 = make_itq_matrix(c_l2_fit, r2_eff, seed=seed + 1)
        else:
            R3 = make_random_matrix(f_l3.shape[1], r, seed=seed, orthogonal=orthogonal)
            R2 = make_random_matrix(f_l2.shape[1], r2_eff, seed=seed + 1, orthogonal=orthogonal)
        pre_pca_basis = R3.half().contiguous()
        phi_l3 = c_l3 @ R3
        phi_l2 = c_l2 @ R2
        e_l3 = u_full @ R3
    else:
        if use_pca_rand_orth or whiten_beta > 0.0:
            R3, energy_l3 = make_pca_rand_orth_matrix(c_l3_fit, r, seed=seed, whiten_beta=whiten_beta)
            R2, energy_l2 = make_pca_rand_orth_matrix(c_l2_fit, r2_eff, seed=seed + 1, whiten_beta=whiten_beta)
        elif use_itq:
            R3 = make_itq_matrix(c_l3_fit, r, seed=seed)
            R2 = make_itq_matrix(c_l2_fit, r2_eff, seed=seed + 1)
        else:
            R3 = make_random_matrix(f_l3.shape[1], r, seed=seed, orthogonal=orthogonal)
            R2 = make_random_matrix(f_l2.shape[1], r2_eff, seed=seed + 1, orthogonal=orthogonal)
        phi_l3 = c_l3 @ R3  # (N, r)
        phi_l2 = c_l2 @ R2  # (N, r2_eff)

    R3_pinv_T = R3 if (whiten_beta == 0.0 and R3.shape[1] <= f_l3.shape[1]) else torch.linalg.pinv(R3).T

    if residual_mode == "class_residual":
        is_pre_pca = residual_pca_mode in ("pre_pca", "mid_pca")
        if not is_pre_pca:
            # Post-PCA: factor out class centroids in projected space (strictly fit on src_idx_fit)
            m_c = torch.zeros(num_classes, phi_l3.shape[1], dtype=torch.float32)
            m_c_full = torch.zeros(num_classes, c_l3.shape[1], dtype=torch.float32)
            for c in range(num_classes):
                mask_src = src_labels_fit == c
                if mask_src.any():
                    rows_c = src_idx_fit[mask_src]
                    m_c[c] = phi_l3[rows_c].mean(dim=0)
                    m_c_full[c] = c_l3[rows_c].mean(dim=0)
            class_centroids_l3_pack = quantize_fingerprints(m_c, mode="int8")
            m_c_hat = dequantize_fingerprints(class_centroids_l3_pack)
            e_l3 = phi_l3 - m_c_hat[labels]
        else:
            assert m_c_hat_full is not None
            m_c_hat = m_c_hat_full @ R3  # projected centroids only used for post-PCA helpers if needed

        if residual_fallback in ("argmax", "norm", "min_mse", "min_kl"):
            if quant not in ("2bit_lloyd", "4bit_lloyd"):
                raise ValueError(
                    f"residual_fallback='{residual_fallback}' requires shared-scale Lloyd-Max quant "
                    f"('2bit_lloyd' or '4bit_lloyd'), got '{quant}'."
                )
            if residual_fallback in ("min_mse", "min_kl"):
                pk_g_cand = quantize_fingerprints(phi_l3, mode=quant, fit_indices=fit_idx)
                pk_r_cand = quantize_fingerprints(e_l3, mode=quant, fit_indices=fit_idx)
                v_g_cand = dequantize_fingerprints(pk_g_cand)
                v_r_cand = dequantize_fingerprints(pk_r_cand)
                if is_pre_pca:
                    assert m_c_hat_full is not None
                    h_g_full = v_g_cand @ R3_pinv_T.T
                    h_r_full = m_c_hat_full[labels] + v_r_cand @ R3_pinv_T.T
                else:
                    h_g_cand = v_g_cand
                    h_r_cand = m_c_hat[labels] + v_r_cand
                if residual_fallback == "min_mse":
                    if is_pre_pca:
                        err_g = (c_l3 - h_g_full).pow(2).sum(dim=1)
                        err_r = (c_l3 - h_r_full).pow(2).sum(dim=1)
                    else:
                        err_g = (phi_l3 - h_g_cand).pow(2).sum(dim=1)
                        err_r = (phi_l3 - h_r_cand).pow(2).sum(dim=1)
                    fb_mask = err_g < err_r
                else:
                    W_fb_pack = quantize_fingerprints((rms_l3_val * (W_T @ R3_pinv_T)).float(), mode="int8")
                    W_fb = dequantize_fingerprints(W_fb_pack)
                    ml_fb = logits[src_idx_fit].mean(dim=0).half().float().unsqueeze(0)
                    if is_pre_pca:
                        assert m_c_hat_full is not None
                        cl_fb_pack = quantize_fingerprints((rms_l3_val * (m_c_hat_full @ W_T.T)).float(), mode="int8")
                        cl_fb = dequantize_fingerprints(cl_fb_pack)
                        zg_cand = logit_standardize(v_g_cand @ W_fb.T + ml_fb)
                        zr_cand = logit_standardize(cl_fb[labels] + v_r_cand @ W_fb.T + ml_fb)
                    else:
                        zg_cand = logit_standardize(h_g_cand @ W_fb.T + ml_fb)
                        zr_cand = logit_standardize(h_r_cand @ W_fb.T + ml_fb)
                    zt_true = logit_standardize(logits)
                    pt_fb = F.softmax(zt_true / 2.0, dim=1)
                    kl_g = (pt_fb * (pt_fb.clamp(min=1e-12).log() - F.log_softmax(zg_cand / 2.0, dim=1))).sum(dim=1)
                    kl_r = (pt_fb * (pt_fb.clamp(min=1e-12).log() - F.log_softmax(zr_cand / 2.0, dim=1))).sum(dim=1)
                    fb_mask = kl_g < kl_r
            else:
                if residual_fallback == "argmax":
                    fb_mask = labels != logits.argmax(dim=1)
                else:
                    if is_pre_pca:
                        assert m_c_hat_full is not None
                        fb_mask = (c_l3 - m_c_hat_full[labels]).pow(2).sum(dim=1) > c_l3.pow(2).sum(dim=1)
                    else:
                        fb_mask = e_l3.pow(2).sum(dim=1) > phi_l3.pow(2).sum(dim=1)
                fit_res_idx = src_idx_fit[~fb_mask[src_idx_fit]]
                fit_fb_idx = src_idx_fit[fb_mask[src_idx_fit]]
                if len(fit_res_idx) == 0:
                    fit_res_idx = src_idx_fit
                fit_g_idx = fit_fb_idx if len(fit_fb_idx) >= 64 else src_idx_fit
                pk_r_cand = quantize_fingerprints(e_l3, mode=quant, fit_indices=fit_res_idx)
                pk_g_cand = quantize_fingerprints(phi_l3, mode=quant, fit_indices=fit_g_idx)

            sample_jl_l3 = dict(pk_r_cand)
            sample_jl_l3["data"] = torch.where(
                fb_mask.unsqueeze(1), pk_g_cand["data"], pk_r_cand["data"]
            ).contiguous()
            sigma_g = pk_g_cand["sigma"].reshape(1).to(torch.float32)
            fallback_pack = {
                "mode": "fallback_1bit",
                "bits": torch.from_numpy(np.packbits(fb_mask.numpy().astype(np.uint8))),
                "sigma_g": sigma_g,
                "shape": (int(fb_mask.numel()),),
            }
            gamma_idx = src_idx_fit[~fb_mask[src_idx_fit]]
            if len(gamma_idx) == 0:
                gamma_idx = src_idx_fit
        elif residual_fallback == "none":
            sample_jl_l3 = quantize_fingerprints(e_l3, mode=quant, fit_indices=fit_idx)
            gamma_idx = src_idx_fit
        else:
            raise ValueError(f"Unknown residual_fallback: {residual_fallback}")

        e_true_fit = c_l3[gamma_idx] - m_c_full[labels[gamma_idx]]
        e_hat_fit = dequantize_fingerprints(sample_jl_l3)[gamma_idx]
        true_energy = e_true_fit.pow(2).sum()
        quant_energy = e_hat_fit.pow(2).sum().clamp(min=1e-12)
        residual_gamma_val = (true_energy / quant_energy).sqrt().reshape(1).to(torch.float32)
    elif residual_mode == "none":
        sample_jl_l3 = quantize_fingerprints(phi_l3, mode=quant, fit_indices=fit_idx)
    else:
        raise ValueError(f"Unknown residual_mode: {residual_mode}")
    sample_jl_l2 = quantize_fingerprints(phi_l2, mode=quant, fit_indices=fit_idx)

    # Optional INT8 projected teacher classifier readout for near-exact non-target logit
    # reconstruction directly from compressed features (0.12-0.25 B/img amortized).
    readout_pack: dict[str, Any] | None = None
    if save_classifier_readout:
        W_T_proj = (rms_l3_val * (W_T @ R3_pinv_T)).float()  # (K, r)
        mean_logits_fit = logits[src_idx_fit].mean(dim=0).half()  # (K,)
        readout_pack = {
            "W_proj": quantize_fingerprints(W_T_proj, mode="int8"),
            "mean_logits": mean_logits_fit,
        }
        if residual_mode == "class_residual" and residual_pca_mode in ("pre_pca", "mid_pca"):
            assert m_c_hat_full is not None
            cls_logits_res = (rms_l3_val * (m_c_hat_full @ W_T.T)).float()  # (K, K)
            readout_pack["class_logits_res"] = quantize_fingerprints(cls_logits_res, mode="int8")

    # Teacher class prototypes A_T: (K, C_T), unit-norm (strictly fit on src_idx_fit)
    src_idx_cls = src_idx_fit
    src_labels_cls = src_labels_fit
    proto_l3 = torch.zeros(num_classes, f_l3.shape[1])
    proto_l2 = torch.zeros(num_classes, f_l2.shape[1])
    class_logits = torch.zeros(num_classes, num_classes)
    for c in range(num_classes):
        mask_src = src_labels_cls == c
        if mask_src.any():
            rows = src_idx_cls[mask_src]
            proto_l3[c] = c_l3[rows].mean(dim=0)
            proto_l2[c] = c_l2[rows].mean(dim=0)
            class_logits[c] = logits[rows].mean(dim=0)

    proto_l3_norm = F.normalize(proto_l3, p=2, dim=1)
    proto_l2_norm = F.normalize(proto_l2, p=2, dim=1)

    # Class prototype JL fingerprints
    class_fp_l3 = quantize_fingerprints(proto_l3_norm @ R3, mode=quant)
    class_fp_l2 = quantize_fingerprints(proto_l2_norm @ R2, mode=quant)

    # K x K teacher class-prototype cosine Gram matrix (symmetric, unit diag)
    class_gram = proto_l3_norm @ proto_l3_norm.T  # (K, K) in [-1, 1]

    # Sample-to-class semantic cosine similarity profile: (N, K)
    # Measures how similar each image's centered teacher feature is to every class prototype
    sample_anchor_cos = c_l3 @ proto_l3_norm.T  # (N, K) in [-1, 1]

    # Empirical class-averaged semantic cosine profile: (K, K) (fit strictly on src_idx_cls)
    class_anchor_profile = torch.zeros(num_classes, num_classes)
    for c in range(num_classes):
        mask_src = src_labels_cls == c
        if mask_src.any():
            class_anchor_profile[c] = sample_anchor_cos[src_idx_cls[mask_src]].mean(dim=0)

    # Also compute teacher classifier-weight cosine similarities (normalized W_T)
    W_T_norm = F.normalize(W_T, p=2, dim=1)
    w_gram = W_T_norm @ W_T_norm.T

    # Pack ultra-compact class artifacts
    class_artifacts = {
        "seed": seed,
        "fp_l3": class_fp_l3,
        "fp_l2": class_fp_l2,
        "class_gram": quantize_fingerprints(class_gram, mode="int8"),
        "class_anchor_profile": quantize_fingerprints(class_anchor_profile, mode="int8"),
        "w_gram": quantize_fingerprints(w_gram, mode="int8"),
    }

    # Pack compact per-sample artifacts
    sample_jl_artifacts: dict[str, Any] = {
        "seed": seed,
        "l3": sample_jl_l3,
        "l2": sample_jl_l2,
    }
    if norm_l3_pack is not None:
        sample_jl_artifacts["norm_l3"] = norm_l3_pack
    if class_centroids_l3_pack is not None:
        sample_jl_artifacts["class_centroids_l3"] = class_centroids_l3_pack
    if pre_pca_basis is not None:
        sample_jl_artifacts["residual_pca_mode"] = "pre_pca"
        sample_jl_artifacts["pre_pca_basis"] = pre_pca_basis
    if fallback_pack is not None:
        sample_jl_artifacts["residual_fallback"] = fallback_pack
    if residual_gamma_val is not None:
        sample_jl_artifacts["residual_gamma"] = residual_gamma_val
    if readout_pack is not None:
        sample_jl_artifacts["classifier_readout"] = readout_pack

    sample_anchor_artifacts = {
        "sparse_anchor": pack_sparse_topk(sample_anchor_cos, top_m=top_m, quant="int8"),
    }

    # Fair offline logit baselines
    offline_class_logits = quantize_fingerprints(class_logits, mode="fp16")
    offline_sparse_logits = pack_sparse_topk(logits, top_m=top_m, quant="int8")

    l3_pack_for_bytes: dict[str, Any] = {"seed": seed, "l3": sample_jl_l3}
    if norm_l3_pack is not None:
        l3_pack_for_bytes["norm_l3"] = norm_l3_pack
    if class_centroids_l3_pack is not None:
        l3_pack_for_bytes["class_centroids_l3"] = class_centroids_l3_pack
    if pre_pca_basis is not None:
        l3_pack_for_bytes["pre_pca_basis"] = pre_pca_basis
    if fallback_pack is not None:
        l3_pack_for_bytes["residual_fallback"] = fallback_pack
    if residual_gamma_val is not None:
        l3_pack_for_bytes["residual_gamma"] = residual_gamma_val
    if readout_pack is not None:
        l3_pack_for_bytes["classifier_readout"] = readout_pack

    # For Pre-PCA readout-only consumers, full-d centroids & basis are not required on disk
    if pre_pca_basis is not None and readout_pack is not None:
        l3_ro_bytes_pack: dict[str, Any] = {"seed": seed, "l3": sample_jl_l3, "classifier_readout": readout_pack}
        if fallback_pack is not None:
            l3_ro_bytes_pack["residual_fallback"] = fallback_pack
        csd_rel_l3_ro_bytes = compute_pack_bytes(l3_ro_bytes_pack)
    else:
        csd_rel_l3_ro_bytes = compute_pack_bytes(l3_pack_for_bytes)

    return {
        "r": r,
        "r_l2": r2_eff,
        "residual_mode": residual_mode,
        "residual_pca_mode": residual_pca_mode,
        "energy_l3": energy_l3,
        "energy_l2": energy_l2,
        "quant": quant,
        "orthogonal": orthogonal,
        "center": center,
        "seed": seed,
        "top_m": top_m,
        "class_artifacts": class_artifacts,
        "sample_jl_artifacts": sample_jl_artifacts,
        "sample_anchor_artifacts": sample_anchor_artifacts,
        "offline_class_logits": offline_class_logits,
        "offline_sparse_logits": offline_sparse_logits,
        "storage_bytes": {
            "csd_proto_l3_only": compute_pack_bytes({
                "seed": seed,
                "fp_l3": class_fp_l3,
                "class_gram": class_artifacts["class_gram"],
                "class_anchor_profile": class_artifacts["class_anchor_profile"],
            }),
            "csd_proto_full": compute_pack_bytes(class_artifacts),
            "csd_rel_l3": compute_pack_bytes(l3_pack_for_bytes),
            "csd_rel_l3_readout_only": csd_rel_l3_ro_bytes,
            "csd_rel_l3_centroids_only": compute_pack_bytes(class_centroids_l3_pack) if class_centroids_l3_pack is not None else 0,
            "csd_rel_multi": compute_pack_bytes(sample_jl_artifacts),
            "csd_anchor_sparse": compute_pack_bytes(sample_anchor_artifacts),
            "csd_pp_full": compute_pack_bytes(l3_pack_for_bytes)
            + compute_pack_bytes(sample_anchor_artifacts)
            + compute_pack_bytes(class_artifacts["class_gram"]),
            "offline_class_logits": compute_pack_bytes(offline_class_logits),
            "offline_sparse_logits": compute_pack_bytes(offline_sparse_logits),
        },
    }


def reconstruct_l3_sketches(
    sample_jl_artifacts: dict[str, Any],
    labels: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    residual_boost: float | str = 1.0,
    residual_control: str = "none",
    shuffle_seed: int = 0,
    train_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode L3 sketches (Post-PCA and Pre-PCA class-residual + 1-bit fallback + readout).

    Returns ``(fp_l3_table, readout_logits_table)``.
    For Pre-PCA artifacts (``residual_pca_mode == "pre_pca"``), ``fp_l3_table`` is decoded
    in full teacher dimension ``d`` via ``M_hat[y] + gamma * (v_hat @ R_u.T)`` while
    ``readout_logits_table`` combines full-d class logits ``C_hat[y]`` and projected
    residuals ``v_hat @ W_res.T``.
    """
    raw_l3 = dequantize_fingerprints(sample_jl_artifacts["l3"], device=device)
    is_pre_pca = sample_jl_artifacts.get("residual_pca_mode") == "pre_pca"

    fb_mask: torch.Tensor | None = None
    raw_global: torch.Tensor | None = None
    if "residual_fallback" in sample_jl_artifacts:
        fb = sample_jl_artifacts["residual_fallback"]
        n_rows = int(fb["shape"][0])
        fb_mask = torch.from_numpy(
            np.unpackbits(fb["bits"].numpy())[:n_rows].astype(bool)
        ).to(device=device)
        sigma_g = fb["sigma_g"].to(device=device, dtype=torch.float32)
        if "sigma" in sample_jl_artifacts["l3"]:
            l3_g_pack = dict(sample_jl_artifacts["l3"])
            l3_g_pack["sigma"] = sigma_g
            raw_global = dequantize_fingerprints(l3_g_pack, device=device)
        else:
            raw_global = raw_l3

    readout_logits: torch.Tensor | None = None
    if "class_centroids_l3" in sample_jl_artifacts:
        assert labels is not None, "labels required to decode class-residual sketches"
        y_dev = labels.to(device=device, dtype=torch.long)
        m_hat = dequantize_fingerprints(sample_jl_artifacts["class_centroids_l3"], device=device)
        if residual_boost == "auto":
            gamma = float(sample_jl_artifacts["residual_gamma"].item()) if "residual_gamma" in sample_jl_artifacts else 1.0
        else:
            gamma = float(residual_boost)

        def _within_class_shuffle(t: torch.Tensor) -> torch.Tensor:
            out_s = t.clone()
            y_cpu = labels.detach().cpu().long()
            idx_pool = train_indices.detach().cpu().long() if train_indices is not None else torch.arange(len(y_cpu))
            gen = torch.Generator(device="cpu").manual_seed(shuffle_seed + 777)
            for c in range(m_hat.shape[0]):
                c_rows = idx_pool[y_cpu[idx_pool] == c]
                if len(c_rows) > 1:
                    perm = c_rows[torch.randperm(len(c_rows), generator=gen)]
                    out_s[c_rows.to(device)] = t[perm.to(device)]
            return out_s

        if is_pre_pca:
            R_u = sample_jl_artifacts["pre_pca_basis"].to(device=device, dtype=torch.float32)  # (d, r)
            res_full = raw_l3 @ R_u.T  # (N, d)
            g_full = (raw_global @ R_u.T) if raw_global is not None else None

            if residual_control == "centroid_only":
                fp_feat = m_hat[y_dev]
                v_pred = torch.zeros_like(raw_l3)
                pred_use_fb = False
            elif residual_control == "centroid_feat_only":
                fp_feat = m_hat[y_dev]
                v_pred = raw_l3
                pred_use_fb = True
            elif residual_control in ("shuffle_residual", "shuffle_feat_only", "shuffle_pred_only"):
                e_shuf = _within_class_shuffle(raw_l3)
                res_full_shuf = e_shuf @ R_u.T
                if residual_control == "shuffle_residual":
                    fp_feat = m_hat[y_dev] + gamma * res_full_shuf
                    v_pred = e_shuf
                    pred_use_fb = False
                elif residual_control == "shuffle_feat_only":
                    fp_feat = m_hat[y_dev] + gamma * res_full_shuf
                    v_pred = raw_l3
                    pred_use_fb = True
                else:
                    fp_feat = m_hat[y_dev] + gamma * res_full
                    if fb_mask is not None and g_full is not None:
                        fp_feat = torch.where(fb_mask.unsqueeze(1), g_full, fp_feat)
                    v_pred = e_shuf
                    pred_use_fb = False
            elif residual_control == "none":
                fp_feat = m_hat[y_dev] + gamma * res_full
                if fb_mask is not None and g_full is not None:
                    fp_feat = torch.where(fb_mask.unsqueeze(1), g_full, fp_feat)
                v_pred = raw_l3
                pred_use_fb = True
            else:
                raise ValueError(f"Unknown residual_control: {residual_control}")

            if "classifier_readout" in sample_jl_artifacts:
                rp = sample_jl_artifacts["classifier_readout"]
                w_proj = dequantize_fingerprints(rp["W_proj"], device=device)  # (K, r)
                mean_logits = rp["mean_logits"].to(device=device, dtype=torch.float32).unsqueeze(0)
                c_logits = dequantize_fingerprints(rp["class_logits_res"], device=device)  # (K, K)
                readout_logits = mean_logits + c_logits[y_dev] + v_pred @ w_proj.T
                if pred_use_fb and fb_mask is not None and raw_global is not None:
                    g_logits = mean_logits + raw_global @ w_proj.T
                    readout_logits = torch.where(fb_mask.unsqueeze(1), g_logits, readout_logits)
            return fp_feat, readout_logits

        # Post-PCA decoding (with exact fallback isolation across all controls)
        if residual_control == "centroid_only":
            fp_base = m_hat[y_dev]
            fp_feat = fp_base
        elif residual_control == "centroid_feat_only":
            fp_base = m_hat[y_dev] + raw_l3
            if fb_mask is not None and raw_global is not None:
                fp_base = torch.where(fb_mask.unsqueeze(1), raw_global, fp_base)
            fp_feat = m_hat[y_dev]
        elif residual_control in ("shuffle_residual", "shuffle_feat_only", "shuffle_pred_only"):
            e_shuf = _within_class_shuffle(raw_l3)
            if residual_control == "shuffle_residual":
                fp_base = m_hat[y_dev] + e_shuf
                fp_feat = m_hat[y_dev] + gamma * e_shuf
            elif residual_control == "shuffle_feat_only":
                # Preserve exact predictive readout logits (including fallback rows!); shuffle ONLY features
                fp_base = m_hat[y_dev] + raw_l3
                if fb_mask is not None and raw_global is not None:
                    fp_base = torch.where(fb_mask.unsqueeze(1), raw_global, fp_base)
                fp_feat = m_hat[y_dev] + gamma * e_shuf
            else:
                # Preserve exact feature targets (including fallback rows!); shuffle ONLY predictive residuals
                fp_base = m_hat[y_dev] + e_shuf
                fp_feat = m_hat[y_dev] + gamma * raw_l3
                if fb_mask is not None and raw_global is not None:
                    fp_feat = torch.where(fb_mask.unsqueeze(1), raw_global, fp_feat)
        elif residual_control == "none":
            fp_base = m_hat[y_dev] + raw_l3
            fp_feat = m_hat[y_dev] + gamma * raw_l3
            if fb_mask is not None and raw_global is not None:
                fp_base = torch.where(fb_mask.unsqueeze(1), raw_global, fp_base)
                fp_feat = torch.where(fb_mask.unsqueeze(1), raw_global, fp_feat)
        else:
            raise ValueError(f"Unknown residual_control: {residual_control}")
    else:
        fp_base = raw_l3
        fp_feat = raw_l3

    if "classifier_readout" in sample_jl_artifacts:
        rp = sample_jl_artifacts["classifier_readout"]
        w_proj = dequantize_fingerprints(rp["W_proj"], device=device)  # (K, r)
        mean_logits = rp["mean_logits"].to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, K)
        readout_logits = fp_base @ w_proj.T + mean_logits
    return fp_feat, readout_logits


# ============================================================================
# 5. CSD++ Loss Functions
# ============================================================================

def center_and_normalize(feat: torch.Tensor, running_mean: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-center and L2-normalize features to eliminate positive-orthant anisotropy."""
    if running_mean is not None:
        centered = feat - running_mean
    else:
        centered = feat - feat.mean(dim=0, keepdim=True)
    return F.normalize(centered, p=2, dim=1)


def csd_projected_cosine_loss(
    s_proj: torch.Tensor,
    t_fp: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Centered directional cosine alignment between projected student features and teacher fingerprints."""
    cos = F.cosine_similarity(s_proj, t_fp, dim=1)
    loss = (1.0 - cos).mean()
    return loss, cos.detach().mean().item()


class SimHashRelationalQueue:
    """Zero-disk-storage FIFO memory queue for large-context relational distillation.

    Maintains a ring buffer of the most recent Q detached student centered features
    paired with their exact offline teacher sketches. Because offline teacher sketches
    are frozen, teacher keys exhibit zero drift while expanding the relational context
    from B (128) to B + Q (e.g., 2176) — ~17x more positive and hard-negative pairs
    per gradient step at zero extra disk storage and zero extra student parameters.
    """

    def __init__(self, queue_size: int, feat_dim: int, sketch_dim: int, device: torch.device) -> None:
        self.queue_size = queue_size
        self.feat_queue = torch.zeros(queue_size, feat_dim, device=device, dtype=torch.float32)
        self.sketch_queue = torch.zeros(queue_size, sketch_dim, device=device, dtype=torch.float32)
        self.ptr = 0
        self.filled = 0

    def get(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.filled == 0:
            return None, None
        return self.feat_queue[: self.filled], self.sketch_queue[: self.filled]

    @torch.no_grad()
    def enqueue(self, s_feat: torch.Tensor, t_sketch: torch.Tensor) -> None:
        B = s_feat.size(0)
        if B >= self.queue_size:
            self.feat_queue.copy_(s_feat[-self.queue_size :].detach())
            self.sketch_queue.copy_(t_sketch[-self.queue_size :].detach())
            self.ptr = 0
            self.filled = self.queue_size
            return
        end = self.ptr + B
        if end <= self.queue_size:
            self.feat_queue[self.ptr : end].copy_(s_feat.detach())
            self.sketch_queue[self.ptr : end].copy_(t_sketch.detach())
        else:
            first = self.queue_size - self.ptr
            self.feat_queue[self.ptr :].copy_(s_feat[:first].detach())
            self.sketch_queue[self.ptr :].copy_(t_sketch[:first].detach())
            rem = B - first
            self.feat_queue[:rem].copy_(s_feat[first:].detach())
            self.sketch_queue[:rem].copy_(t_sketch[first:].detach())
        self.ptr = end % self.queue_size
        self.filled = min(self.queue_size, self.filled + B)


def logit_standardize(logits: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Per-sample Z-score logit standardization (Sun et al., CVPR 2024)."""
    mean = logits.mean(dim=-1, keepdim=True)
    std = logits.std(dim=-1, keepdim=True)
    return (logits - mean) / (std + eps)


def zkd_loss_fn(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    T: float = 2.0,
) -> torch.Tensor:
    """Logit-Standardized Knowledge Distillation (Sun et al., CVPR 2024): T^2 * KL(z_t~ || z_s~)."""
    zs = logit_standardize(student_logits)
    zt = logit_standardize(teacher_logits)
    log_ps = F.log_softmax(zs / T, dim=1)
    pt = F.softmax(zt / T, dim=1)
    return F.kl_div(log_ps, pt, reduction="batchmean") * (T * T)


def nckd_loss_fn(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    T: float = 4.0,
) -> torch.Tensor:
    """Non-Target-Class Knowledge Distillation (NCKD): T^2 * KL(p_T^{\\neg y} || p_S^{\\neg y})."""
    gt_mask = torch.zeros_like(student_logits, dtype=torch.bool)
    gt_mask.scatter_(1, labels.unsqueeze(1), True)
    mask_val = 1000.0 * gt_mask.float()
    log_p_s_nc = F.log_softmax(student_logits / T - mask_val, dim=1)
    p_t_nc = F.softmax(teacher_logits / T - mask_val, dim=1)
    return F.kl_div(log_p_s_nc, p_t_nc, reduction="batchmean") * (T * T)


def dkd_loss_fn(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    T: float = 4.0,
    alpha: float = 1.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """Decoupled Knowledge Distillation (Zhao et al., CVPR 2022): TCKD + NCKD."""
    B, K = student_logits.shape
    gt_mask = torch.zeros_like(student_logits, dtype=torch.bool)
    gt_mask.scatter_(1, labels.unsqueeze(1), True)
    other_mask = ~gt_mask

    pred_s = F.softmax(student_logits / T, dim=1)
    pred_t = F.softmax(teacher_logits / T, dim=1)

    # Target-Class KD (TCKD): binary distribution [p_target, p_non_target]
    p_s_gt = (pred_s * gt_mask).sum(dim=1, keepdim=True).clamp(1e-7, 1.0 - 1e-7)
    p_t_gt = (pred_t * gt_mask).sum(dim=1, keepdim=True).clamp(1e-7, 1.0 - 1e-7)
    bin_s = torch.cat([p_s_gt, 1.0 - p_s_gt], dim=1)
    bin_t = torch.cat([p_t_gt, 1.0 - p_t_gt], dim=1)
    tckd = F.kl_div(bin_s.log(), bin_t, reduction="batchmean") * (T * T)

    # Non-Target-Class KD (NCKD): softmax over non-target classes only
    log_p_s_nc = F.log_softmax(student_logits / T - 1000.0 * gt_mask.float(), dim=1)
    p_t_nc = F.softmax(teacher_logits / T - 1000.0 * gt_mask.float(), dim=1)
    nckd = F.kl_div(log_p_s_nc, p_t_nc, reduction="batchmean") * (T * T)

    return alpha * tckd + beta * nckd


def dist_loss_fn(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    T: float = 4.0,
    beta: float = 2.0,
    gamma: float = 2.0,
    scale_by_t2: bool = True,
) -> torch.Tensor:
    """DIST: Knowledge Distillation from a Stronger Teacher (Huang et al., NeurIPS 2022).

    Replaces KL divergence with inter-class and intra-class Pearson correlation
    matching to resist teacher-student capacity-gap collapse. Follows the official
    implementation by scaling inter/intra losses by T^2.
    """
    y_s = F.softmax(student_logits / T, dim=1)
    y_t = F.softmax(teacher_logits / T, dim=1)

    def _pearson_loss(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        u_c = u - u.mean(dim=-1, keepdim=True)
        v_c = v - v.mean(dim=-1, keepdim=True)
        return (1.0 - F.cosine_similarity(u_c, v_c, dim=-1, eps=1e-8)).mean()

    scale = (T * T) if scale_by_t2 else 1.0
    inter_loss = scale * _pearson_loss(y_s, y_t)
    intra_loss = scale * _pearson_loss(y_s.T, y_t.T)
    return beta * inter_loss + gamma * intra_loss


class CRDLoss(nn.Module):
    """Contrastive Representation Distillation (Tian et al., ICLR 2020).

    Follows the official RepDistiller NCE objective with learnable 128-d L2-normalized
    projections for student and teacher features and EMA-updated memory banks.
    """

    def __init__(
        self,
        s_dim: int,
        t_dim: int,
        n_data: int,
        feat_dim: int = 128,
        nce_k: int = 16384,
        nce_t: float = 0.07,
        nce_m: float = 0.5,
    ) -> None:
        super().__init__()
        self.embed_s = nn.Linear(s_dim, feat_dim)
        self.embed_t = nn.Linear(t_dim, feat_dim)
        self.n_data = n_data
        self.nce_k = min(nce_k, max(1, n_data - 1))
        self.nce_t = nce_t
        self.nce_m = nce_m

        stdv = 1.0 / math.sqrt(feat_dim / 3.0)
        self.register_buffer("memory_s", F.normalize(torch.empty(n_data, feat_dim).uniform_(-stdv, stdv), p=2, dim=1))
        self.register_buffer("memory_t", F.normalize(torch.empty(n_data, feat_dim).uniform_(-stdv, stdv), p=2, dim=1))
        self.register_buffer("Z_s", torch.tensor(-1.0))
        self.register_buffer("Z_t", torch.tensor(-1.0))

    def _nce_loss(self, logits: torch.Tensor, Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # logits: (B, 1 + K) scaled cosine similarities
        exp_val = torch.exp(logits.clamp(max=40.0))
        if Z.item() < 0:
            Z = exp_val.mean().detach() * self.n_data
        probs = exp_val / (Z + 1e-12)
        Pn = 1.0 / float(self.n_data)
        k_pn = self.nce_k * Pn
        p_pos = probs[:, 0]
        p_neg = probs[:, 1:]
        log_d1 = torch.log((p_pos / (p_pos + k_pn + 1e-12)).clamp(min=1e-12))
        log_d0 = torch.log((k_pn / (p_neg + k_pn + 1e-12)).clamp(min=1e-12)).sum(dim=1)
        return -(log_d1 + log_d0).mean(), Z

    def forward(self, f_s: torch.Tensor, f_t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        device = f_s.device
        q_s = F.normalize(self.embed_s(f_s), p=2, dim=1)
        q_t = F.normalize(self.embed_t(f_t), p=2, dim=1)

        # Exact per-sample positive logits + K uniform negative samples via fast GEMM
        pos_t = self.memory_t[idx]
        pos_s = self.memory_s[idx]
        pos_out_s = (q_s * pos_t).sum(dim=1, keepdim=True) / self.nce_t
        pos_out_t = (q_t * pos_s).sum(dim=1, keepdim=True) / self.nce_t

        neg_idx = torch.randint(0, self.n_data, (self.nce_k,), device=device)
        neg_t = self.memory_t[neg_idx]  # (K, feat_dim)
        neg_s = self.memory_s[neg_idx]  # (K, feat_dim)
        neg_out_s = (q_s @ neg_t.T) / self.nce_t
        neg_out_t = (q_t @ neg_s.T) / self.nce_t

        out_s = torch.cat([pos_out_s, neg_out_s], dim=1)
        out_t = torch.cat([pos_out_t, neg_out_t], dim=1)

        loss_s, new_Zs = self._nce_loss(out_s, self.Z_s)
        loss_t, new_Zt = self._nce_loss(out_t, self.Z_t)
        if self.Z_s.item() < 0:
            self.Z_s.copy_(new_Zs)
            self.Z_t.copy_(new_Zt)

        # EMA memory update
        with torch.no_grad():
            upd_s = F.normalize(self.nce_m * self.memory_s[idx] + (1.0 - self.nce_m) * q_s.detach(), p=2, dim=1)
            upd_t = F.normalize(self.nce_m * self.memory_t[idx] + (1.0 - self.nce_m) * q_t.detach(), p=2, dim=1)
            self.memory_s[idx] = upd_s
            self.memory_t[idx] = upd_t

        return loss_s + loss_t


def tung_sp_loss_fn(
    s_feat: torch.Tensor,
    t_feat: torch.Tensor,
) -> torch.Tensor:
    """Similarity-Preserving Knowledge Distillation (Tung & Mori, ICCV 2019).

    Computes uncentered row-L2-normalized activation Gram matrices and returns
    squared Frobenius difference normalized by B^2 (standard RepDistiller weight: 3000.0).
    """
    bsz = s_feat.shape[0]
    f_s = s_feat.float().reshape(bsz, -1)
    f_t = t_feat.float().reshape(bsz, -1)
    g_s = F.normalize(f_s @ f_s.T, p=2, dim=1)
    g_t = F.normalize(f_t @ f_t.T, p=2, dim=1)
    return (g_s - g_t).pow(2).sum() / float(bsz * bsz)


def rkd_loss_fn(
    s_feat: torch.Tensor,
    t_feat: torch.Tensor,
    w_dist: float = 25.0,
    w_angle: float = 50.0,
) -> torch.Tensor:
    """Relational Knowledge Distillation (Park et al., CVPR 2019): Distance + Angle."""
    # Distance-wise potential
    with torch.no_grad():
        t_d = torch.cdist(t_feat, t_feat, p=2)
        t_mask = t_d > 0
        t_d = t_d / (t_d[t_mask].mean() + 1e-8)

    s_d = torch.cdist(s_feat, s_feat, p=2)
    s_mask = s_d > 0
    s_d = s_d / (s_d[s_mask].mean() + 1e-8)
    loss_d = F.smooth_l1_loss(s_d, t_d)

    # Angle-wise potential (triplet cosines)
    with torch.no_grad():
        td = t_feat.unsqueeze(0) - t_feat.unsqueeze(1)  # (B, B, C_T)
        norm_td = F.normalize(td, p=2, dim=2)
        t_angle = torch.bmm(norm_td, norm_td.transpose(1, 2)).view(-1)

    sd = s_feat.unsqueeze(0) - s_feat.unsqueeze(1)  # (B, B, C_S)
    norm_sd = F.normalize(sd, p=2, dim=2)
    s_angle = torch.bmm(norm_sd, norm_sd.transpose(1, 2)).view(-1)
    loss_a = F.smooth_l1_loss(s_angle, t_angle)

    return w_dist * loss_d + w_angle * loss_a


def csd_jl_relational_loss(
    s_feat_norm: torch.Tensor,
    t_sketch: torch.Tensor,
    is_1bit: bool = False,
    tau: float = 0.15,
    kl_weight: float = 1.0,
    mse_weight: float = 1.0,
    corr_weight: float = 0.0,
    snr_weight: bool = False,
    s_queue: torch.Tensor | None = None,
    t_queue: torch.Tensor | None = None,
) -> torch.Tensor:
    """Johnson-Lindenstrauss Relational Cosine Distillation (100% architecture-agnostic).

    Aligns the student's pairwise cosine similarity matrix G_S against the teacher's
    JL-reconstructed pairwise cosine matrix G_T directly from compact offline sketches.
    Supports optional Pearson-correlation Gram matching (``corr_weight``) and Lemma-1
    inverse-variance SNR weighting (``snr_weight``) to downweight high-variance
    orthogonal negatives.
    """
    B = s_feat_norm.size(0)
    if s_queue is not None and t_queue is not None and s_queue.size(0) > 0:
        s_keys = torch.cat([s_feat_norm, s_queue], dim=0)  # (B + Q, C_S)
        t_keys = torch.cat([t_sketch, t_queue], dim=0)     # (B + Q, r)
    else:
        s_keys = s_feat_norm
        t_keys = t_sketch

    M = s_keys.size(0)
    G_S = s_feat_norm @ s_keys.T  # (B, M) in [-1, 1]

    with torch.no_grad():
        if is_1bit:
            r = t_sketch.shape[1]
            dot = ((t_sketch @ t_keys.T) / float(r)).clamp(-1.0, 1.0)
            G_T = torch.sin((math.pi / 2.0) * dot)
        else:
            t_q = F.normalize(t_sketch, p=2, dim=1)
            t_k = F.normalize(t_keys, p=2, dim=1)
            G_T = t_q @ t_k.T

    # Mask only the B self-pairs (i, i)
    if B <= 1 or M <= 1:
        return torch.tensor(0.0, device=G_S.device, dtype=G_S.dtype)
    self_mask = torch.zeros(B, M, device=G_S.device, dtype=torch.bool)
    self_mask[:, :B] = torch.eye(B, device=G_S.device, dtype=torch.bool)
    total = torch.tensor(0.0, device=G_S.device)

    if kl_weight > 0.0:
        off_S = G_S.masked_fill(self_mask, -1e4)
        off_T = G_T.masked_fill(self_mask, -1e4)
        p_T = F.softmax(off_T / tau, dim=1)
        log_p_S = F.log_softmax(off_S / tau, dim=1)
        kl_loss = F.kl_div(log_p_S, p_T, reduction="batchmean") * tau
        total = total + kl_weight * kl_loss

    if mse_weight > 0.0:
        valid = ~self_mask
        if snr_weight:
            # Lemma-1 SNR weight: variance proportional to (1 - G_T^2), so emphasize high-|G_T| pairs
            w = (0.25 + G_T[valid].pow(2)).detach()
            w = w / (w.mean() + 1e-8)
            mse_loss = (w * (G_S[valid] - G_T[valid]).pow(2)).mean()
        else:
            mse_loss = F.mse_loss(G_S[valid], G_T[valid])
        total = total + mse_weight * mse_loss

    if corr_weight > 0.0:
        # Row-wise Pearson correlation on off-diagonal Gram entries (scale-invariant)
        valid = ~self_mask
        g_s_off = G_S[valid].view(B, M - 1)
        g_t_off = G_T[valid].view(B, M - 1)
        gs_c = g_s_off - g_s_off.mean(dim=1, keepdim=True)
        gt_c = g_t_off - g_t_off.mean(dim=1, keepdim=True)
        corr_loss = (1.0 - F.cosine_similarity(gs_c, gt_c, dim=1, eps=1e-8)).mean()
        total = total + corr_weight * corr_loss

    return total


@torch.no_grad()
def denoise_1bit_sketches(
    sketch_table: torch.Tensor,
    k: int = 64,
    tau: float = 0.10,
    chunk_size: int = 2048,
    train_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unsupervised Hamming k-NN manifold denoising of 1-bit SimHash sketches.

    Smooths each binary sketch b_i in {-1, +1}^r using softmax-weighted average
    over its top-k Hamming neighbors within the training sketch bank. Requires
    ZERO extra storage bytes and ZERO labels, runs once at student startup (~0.3s
    on MPS / ~1.6s on CPU for N=50k), and reduces pairwise Gram MAE by 25-33%.

    When ``train_indices`` is provided (e.g. during train/val splits), only
    training rows are indexed as neighbors to guarantee zero validation leakage.
    """
    device = sketch_table.device
    src = sketch_table.float()
    N, r = src.shape
    bank = src[train_indices.to(device)] if train_indices is not None else src
    k_eff = min(k, bank.shape[0])
    out = torch.empty((N, r), device=device, dtype=torch.float32)

    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        sims = (src[s:e] @ bank.T) / float(r)
        topv, topi = sims.topk(k_eff, dim=1)
        w = F.softmax(topv / tau, dim=1)
        # Gather bank[topi] -> (bs, k_eff, r) and compute weighted average
        neigh = bank[topi]
        out[s:e] = F.normalize(torch.einsum("bk,bkr->br", w, neigh), p=2, dim=1)

    return out


def build_zero_byte_sketch_prototypes(
    sketch_table: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Compute L2-normalized class-mean prototypes directly from existing 1-bit sketches.

    Requires ZERO extra offline storage bytes and ZERO teacher logits. Averaging
    N/K binary sketches per class reduces prototype sketching noise by sqrt(N/K).
    """
    device = sketch_table.device
    r = sketch_table.shape[1]
    protos = torch.zeros(num_classes, r, device=device, dtype=torch.float32)
    lbl_dev = labels.to(device)
    for c in range(num_classes):
        mask = lbl_dev == c
        if mask.any():
            protos[c] = sketch_table[mask].float().mean(dim=0)
    return F.normalize(protos, p=2, dim=1)


def simhash_prototype_dist_loss(
    s_feat_norm: torch.Tensor,
    s_prototypes: torch.Tensor | None,
    t_sketch_batch: torch.Tensor,
    t_proto_sketches: torch.Tensor,
    s_logits: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    tau_p: float = 0.20,
    t_temp: float = 4.0,
    kl_weight: float = 0.0,
    dist_weight: float = 16.0,
    gram_weight: float = 0.0,
    dkd_alpha: float = 0.0,
    dkd_beta: float = 0.0,
) -> torch.Tensor:
    """Zero-byte Global Prototype-Anchored Relational SimHash Loss (Proto-DIST / Proto-DKD).

    Reconstructs the teacher's B x K sample-to-prototype cosine profile and K x K
    inter-class Gram matrix purely from the existing 1-bit sketch table (0 extra
    bytes, 0 teacher logits, 0 extra student parameters) and aligns the student
    via calibrated temperature KL, DIST-style inter/intra-class Pearson correlation,
    optional decoupled Target/Non-Target DKD, and class-prototype Gram MSE.
    """
    with torch.no_grad():
        t_unit = F.normalize(t_sketch_batch.float(), p=2, dim=1)
        P_T = t_unit @ t_proto_sketches.T  # (B, K) in [-1, 1]
        q_T = F.softmax(P_T / tau_p, dim=1)
        C_T = t_proto_sketches @ t_proto_sketches.T  # (K, K)

    if s_logits is not None:
        # Align student logits directly to calibrated teacher geometric prototype distribution
        log_q_S = F.log_softmax(s_logits / t_temp, dim=1)
        q_S = F.softmax(s_logits / t_temp, dim=1)
    else:
        assert s_prototypes is not None
        s_proto_norm = F.normalize(s_prototypes.float(), p=2, dim=1)
        P_S = s_feat_norm @ s_proto_norm.T  # (B, K) in [-1, 1]
        log_q_S = F.log_softmax(P_S / tau_p, dim=1)
        q_S = F.softmax(P_S / tau_p, dim=1)

    total = torch.tensor(0.0, device=s_feat_norm.device)

    if kl_weight > 0.0:
        kl_scale = (t_temp * t_temp) if s_logits is not None else tau_p
        kl = F.kl_div(log_q_S, q_T, reduction="batchmean") * kl_scale
        total = total + kl_weight * kl

    if dist_weight > 0.0:
        def _pearson_loss(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            u_c = u - u.mean(dim=-1, keepdim=True)
            v_c = v - v.mean(dim=-1, keepdim=True)
            return (1.0 - F.cosine_similarity(u_c, v_c, dim=-1, eps=1e-8)).mean()

        inter_loss = _pearson_loss(q_S, q_T)
        intra_loss = _pearson_loss(q_S.T, q_T.T)
        total = total + dist_weight * (inter_loss + intra_loss)

    if (dkd_alpha > 0.0 or dkd_beta > 0.0) and s_logits is not None and labels is not None:
        B, K = s_logits.shape
        gt_mask = torch.zeros((B, K), dtype=torch.bool, device=s_logits.device)
        gt_mask.scatter_(1, labels.unsqueeze(1), True)
        scale_t2 = t_temp * t_temp

        if dkd_alpha > 0.0:
            p_t_s = q_S[gt_mask].clamp(min=1e-7, max=1.0 - 1e-7)
            p_t_t = q_T[gt_mask].clamp(min=1e-7, max=1.0 - 1e-7)
            bi_s = torch.stack([p_t_s, 1.0 - p_t_s], dim=1)
            bi_t = torch.stack([p_t_t, 1.0 - p_t_t], dim=1)
            tckd = F.kl_div(bi_s.log(), bi_t, reduction="batchmean") * scale_t2
            total = total + dkd_alpha * tckd

        if dkd_beta > 0.0:
            s_nt = (s_logits / t_temp).masked_fill(gt_mask, -1e4)
            t_nt = (P_T / tau_p).masked_fill(gt_mask, -1e4)
            nckd = F.kl_div(F.log_softmax(s_nt, dim=1), F.softmax(t_nt, dim=1), reduction="batchmean") * scale_t2
            total = total + dkd_beta * nckd

    if gram_weight > 0.0 and s_prototypes is not None:
        s_proto_norm = F.normalize(s_prototypes.float(), p=2, dim=1)
        C_S = s_proto_norm @ s_proto_norm.T
        K = C_S.size(0)
        off = ~torch.eye(K, device=C_S.device, dtype=torch.bool)
        total = total + gram_weight * F.mse_loss(C_S[off], C_T[off])

    return total


def csd_anchor_semantic_loss(
    s_feat_norm: torch.Tensor,
    s_classifier_weight: torch.Tensor,
    t_anchor_profile: torch.Tensor,
    t_class_gram: torch.Tensor | None = None,
    tau: float = 0.10,
    gram_weight: float = 0.5,
) -> torch.Tensor:
    """Prototype-Anchored Semantic Cosine Similarity Distillation (100% architecture-agnostic).

    Uses the student's own L2-normalized classifier weights W_S as semantic class anchors:
      s_S(x) = f_S_norm(x) @ W_S_norm^T  in [-1, 1]^K
    and aligns s_S(x) to the teacher's semantic cosine profile t_anchor_profile(x) via
    temperature-scaled KL divergence, plus optional classifier Gram matrix alignment!
    """
    W_S_norm = F.normalize(s_classifier_weight, p=2, dim=1)  # (K, C_S)
    s_profile = s_feat_norm @ W_S_norm.T  # (B, K) in [-1, 1]

    p_T = F.softmax(t_anchor_profile / tau, dim=1)
    log_p_S = F.log_softmax(s_profile / tau, dim=1)
    # Scaled by tau (since s_profile is unit-scale cosine in [-1, 1], grad w.r.t. s_profile is p_S - p_T)
    kl_loss = F.kl_div(log_p_S, p_T, reduction="batchmean") * tau

    if t_class_gram is not None and gram_weight > 0.0:
        G_W_S = W_S_norm @ W_S_norm.T
        gram_loss = F.mse_loss(G_W_S, t_class_gram)
        return kl_loss + gram_weight * gram_loss
    return kl_loss


# ============================================================================
# 6. Quantitative Feature-Inversion Privacy Audit
# ============================================================================

def audit_privacy_inversion(
    features: torch.Tensor,
    r_values: list[int] = [8, 16, 32, 64, 128],
    quant_modes: list[str] = ["fp32", "int8", "1bit"],
    seed: int = 42,
    orthogonal: bool = True,
) -> list[dict[str, Any]]:
    """Quantitatively measure feature-direction invertibility across (r, quantization).

    Fits an optimal Ridge regression (closed-form linear attacker) on 80% of
    (fingerprint -> centered unit feature) pairs and evaluates reconstruction
    cosine similarity and MSE on the held-out 20%.

    Proves rigorously:
    - Old CSD (r=128 >= C=64, fp32) has reconstruction cosine ~1.000 (fully invertible!).
    - True compression (r < C) + quantization (int8 / 1-bit) dramatically lowers
      reconstruction fidelity, yielding a quantitative privacy-accuracy-storage frontier.
    """
    f_centered = F.normalize(features.float() - features.float().mean(dim=0, keepdim=True), p=2, dim=1)
    N, C = f_centered.shape
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)
    n_train = int(0.8 * N)
    tr_idx = torch.from_numpy(perm[:n_train])
    te_idx = torch.from_numpy(perm[n_train:])

    Y_tr = f_centered[tr_idx]  # (N_tr, C)
    Y_te = f_centered[te_idx]  # (N_te, C)

    results: list[dict[str, Any]] = []
    for r in r_values:
        R = make_random_matrix(C, r, seed=seed, orthogonal=orthogonal)
        phi_raw = f_centered @ R
        for qmode in quant_modes:
            pack = quantize_fingerprints(phi_raw, mode=qmode)
            storage_bytes = compute_pack_bytes(pack) + 4  # + 4B PRNG seed
            phi_hat = dequantize_fingerprints(pack)

            X_tr = phi_hat[tr_idx]
            X_te = phi_hat[te_idx]

            # Optimal regularized linear inversion: W = (X^T X + eps I)^-1 X^T Y
            XtX = X_tr.T @ X_tr + 1e-4 * torch.eye(r)
            XtY = X_tr.T @ Y_tr
            W_inv = torch.linalg.solve(XtX, XtY)

            Y_pred = F.normalize(X_te @ W_inv, p=2, dim=1)
            recon_cos = F.cosine_similarity(Y_pred, Y_te, dim=1).mean().item()
            recon_mse = F.mse_loss(Y_pred, Y_te).item()

            # Non-linear 2-layer MLP inversion attacker (tests against non-linear recovery)
            torch.manual_seed(seed)
            mlp = nn.Sequential(
                nn.Linear(r, 128),
                nn.ReLU(),
                nn.Linear(128, C),
            )
            opt_mlp = torch.optim.Adam(mlp.parameters(), lr=3e-3)
            # Train quickly on mini-batches (up to 8000 samples for speed)
            n_mlp_tr = min(len(X_tr), 8000)
            Xm_tr, Ym_tr = X_tr[:n_mlp_tr], Y_tr[:n_mlp_tr]
            for _ in range(15):
                p_idx = torch.randperm(n_mlp_tr)
                for b0 in range(0, n_mlp_tr, 256):
                    bi = p_idx[b0 : b0 + 256]
                    opt_mlp.zero_grad()
                    pred = F.normalize(mlp(Xm_tr[bi]), p=2, dim=1)
                    l_att = (1.0 - F.cosine_similarity(pred, Ym_tr[bi], dim=1)).mean()
                    l_att.backward()
                    opt_mlp.step()
            with torch.no_grad():
                Y_pred_mlp = F.normalize(mlp(X_te), p=2, dim=1)
                mlp_recon_cos = F.cosine_similarity(Y_pred_mlp, Y_te, dim=1).mean().item()

            # Also measure JL pairwise cosine preservation error on up to 512 test samples
            sub_n = min(512, len(Y_te))
            sub_y = Y_te[:sub_n]
            sub_x = X_te[:sub_n]
            G_true = sub_y @ sub_y.T
            if qmode == "1bit":
                G_est = charikar_cosine_matrix(sub_x)
            else:
                sub_xn = F.normalize(sub_x, p=2, dim=1)
                G_est = sub_xn @ sub_xn.T
            eye = ~torch.eye(sub_n, dtype=torch.bool)
            jl_mae = (G_true[eye] - G_est[eye]).abs().mean().item()

            results.append({
                "r": r,
                "quant": qmode,
                "storage_bytes": storage_bytes,
                "storage_kb": storage_bytes / 1024.0,
                "recon_cosine": recon_cos,
                "mlp_recon_cosine": mlp_recon_cos,
                "recon_mse": recon_mse,
                "jl_pairwise_mae": jl_mae,
            })

    return results
