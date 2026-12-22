"""Standalone Reference Implementation of 1-to-2-Bit Offline Dual Feature Distillation.

Self-contained (~150 lines, PyTorch only) so any reader or reviewer can audit the exact
algorithm without parsing the full benchmark harness. Supports both:
  - ``mode="2bit_lloyd"`` : 2-bit Global Lloyd-Max quantization (r/4 B/sample + 4 B global sigma)
  - ``mode="1bit"``       : 1-bit SimHash sign quantization (r/8 B/sample)

After Phase 1 (offline sketching), the teacher model, feature mean, and projection matrix R
are discarded. Phase 2 trains any student architecture (C_S != C_T) from the compact uint8
sketch table alone with zero online teacher forwards and zero extra inference parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal as orth_param

# Optimal 2-bit Lloyd-Max quantizer for N(0, 1) (Max, 1960; Lloyd, 1982):
# Distortion D_2 = 0.1175 vs 1-bit D_1 = 1 - 2/pi = 0.3634 (3.09x lower MSE).
LLOYD2_THRESH = 0.98159883
LLOYD2_LEVELS = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)


@dataclass
class OfflineSketchTable:
    """Bit-packed offline teacher sketch table (all that Phase 2 student training loads)."""

    packed: torch.Tensor  # uint8: (N, ceil(r/4)) for 2-bit or (N, ceil(r/8)) for 1-bit
    r: int
    mode: str  # "2bit_lloyd" or "1bit"
    sigma: float = 1.0  # 1 global float32 scale (4 bytes total, 0 per-sample scale bytes)
    # Optional Tier-II class-conditional residual + INT8 linear readout + 1-bit fallback tables
    centroids_q: torch.Tensor | None = None      # int8 (K, r) post-PCA or (K, d) pre-PCA
    centroids_scale: torch.Tensor | None = None  # fp16 (K,)
    readout_w_q: torch.Tensor | None = None      # int8 (K, r)
    readout_w_scale: torch.Tensor | None = None  # fp16 (K,)
    mean_logits: torch.Tensor | None = None      # fp16 (K,)
    fallback_bits: torch.Tensor | None = None    # uint8 (ceil(N/8),)
    fallback_sigma_g: float = 0.0
    # Optional Pre-PCA fields (for r < min(d, K-1) full-d centroid + residual-subspace PCA)
    residual_pca_mode: str = "post_pca"          # "post_pca" or "pre_pca"
    pre_pca_basis: torch.Tensor | None = None    # fp16 (d, r)
    class_logits_q: torch.Tensor | None = None   # int8 (K, K)
    class_logits_scale: torch.Tensor | None = None  # fp16 (K,)

    @property
    def nbytes(self) -> int:
        total = int(self.packed.numel()) + (4 if self.mode == "2bit_lloyd" else 0)
        for t in (
            self.centroids_q, self.centroids_scale, self.readout_w_q, self.readout_w_scale,
            self.mean_logits, self.fallback_bits, self.pre_pca_basis,
            self.class_logits_q, self.class_logits_scale,
        ):
            if t is not None:
                total += int(t.numel() * t.element_size())
        if self.fallback_bits is not None:
            total += 4
        return total


# ============================================================================
# Phase 1: One-Time Offline Teacher Sketching (Teacher & R Discarded Afterward)
# ============================================================================

@torch.no_grad()
def build_pca_rand_orth(u_fit: torch.Tensor, r: int, seed: int = 42, max_fit: int = 15000) -> torch.Tensor:
    """Build C_T x r projection matching simhash_csd.core.make_pca_rand_orth_matrix.

    Uses covariance eigendecomposition (safe even when n_fit < r) on up to ``max_fit``
    subsampled CPU rows followed by a QR-orthogonalized random rotation.
    """
    x = u_fit.detach().cpu().float()
    n, c_t = x.shape

    def _orth_blocks(rows: int, cols: int, s: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(s)
        if cols <= rows:
            q, _ = torch.linalg.qr(torch.randn(rows, cols, generator=gen))
            return F.normalize(q, p=2, dim=0)
        blocks = []
        rem = cols
        while rem > 0:
            k = min(rows, rem)
            q, _ = torch.linalg.qr(torch.randn(rows, k, generator=gen))
            blocks.append(q)
            rem -= k
        return F.normalize(torch.cat(blocks, dim=1), p=2, dim=0)

    if r >= c_t:
        return _orth_blocks(c_t, r, seed).contiguous()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_tr = x[torch.randperm(n, generator=gen)[:max_fit]] if n > max_fit else x
    cov = (v_tr.T @ v_tr) / float(max(1, v_tr.shape[0]))
    _, evecs = torch.linalg.eigh(cov)
    p_pca = evecs[:, -r:]
    q_rand = _orth_blocks(r, r, seed)
    return F.normalize(p_pca @ q_rand, p=2, dim=0).contiguous()


@torch.no_grad()
def extract_offline_sketches(
    teacher_feats: torch.Tensor,
    r: int = 64,
    mode: str = "2bit_lloyd",
    seed: int = 42,
    fit_indices: torch.Tensor | None = None,
) -> OfflineSketchTable:
    """Compress (N, C_T) teacher penultimate features on CPU into a compact 1-bit or 2-bit table."""
    f = teacher_feats.detach().cpu().float()
    fit = fit_indices.detach().cpu().long() if fit_indices is not None else None
    f_fit = f[fit] if fit is not None else f
    mu = f_fit.mean(dim=0, keepdim=True)
    u = F.normalize(f - mu, p=2, dim=1)
    u_fit = u[fit] if fit is not None else u

    proj_mat = build_pca_rand_orth(u_fit, r=r, seed=seed)
    z = u @ proj_mat
    z_fit = z[fit] if fit is not None else z

    if mode == "2bit_lloyd":
        sigma = float(z_fit.pow(2).mean().sqrt().clamp(min=1e-8).item())
        z_std = z / sigma
        codes = torch.zeros_like(z_std, dtype=torch.uint8)
        codes = torch.where(z_std >= -LLOYD2_THRESH, torch.ones_like(codes), codes)
        codes = torch.where(z_std >= 0.0, torch.full_like(codes, 2), codes)
        codes = torch.where(z_std >= LLOYD2_THRESH, torch.full_like(codes, 3), codes)
        pad = (-r) % 4
        if pad:
            codes = F.pad(codes, (0, pad))
        g = codes.view(z.shape[0], -1, 4)
        packed = (g[:, :, 0] << 6) | (g[:, :, 1] << 4) | (g[:, :, 2] << 2) | g[:, :, 3]
        return OfflineSketchTable(packed=packed.contiguous(), r=r, mode=mode, sigma=sigma)

    if mode == "1bit":
        bits = (z >= 0).to(torch.uint8)
        pad = (-r) % 8
        if pad:
            bits = F.pad(bits, (0, pad))
        g = bits.view(z.shape[0], -1, 8)
        shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
        packed = (g << shifts).sum(dim=-1, dtype=torch.uint8)
        return OfflineSketchTable(packed=packed.contiguous(), r=r, mode=mode, sigma=1.0)

    raise ValueError(f"Unsupported mode: {mode}")


@torch.no_grad()
def _pack_2bit(z: torch.Tensor, sigma: float) -> torch.Tensor:
    z_std = z / max(float(sigma), 1e-8)
    codes = torch.zeros_like(z_std, dtype=torch.uint8)
    codes = torch.where(z_std >= -LLOYD2_THRESH, torch.ones_like(codes), codes)
    codes = torch.where(z_std >= 0.0, torch.full_like(codes, 2), codes)
    codes = torch.where(z_std >= LLOYD2_THRESH, torch.full_like(codes, 3), codes)
    r = z.shape[1]
    pad = (-r) % 4
    if pad:
        codes = F.pad(codes, (0, pad))
    g = codes.view(z.shape[0], -1, 4)
    return ((g[:, :, 0] << 6) | (g[:, :, 1] << 4) | (g[:, :, 2] << 2) | g[:, :, 3]).contiguous()


@torch.no_grad()
def _quant_int8(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = mat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(mat / scale).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.half().squeeze(1).contiguous()


@torch.no_grad()
def _unpack_2bit_raw(packed: torch.Tensor, r: int, sigma: float, device: torch.device) -> torch.Tensor:
    shifts = torch.tensor([6, 4, 2, 0], device=device, dtype=torch.uint8)
    codes = ((packed.to(device).unsqueeze(-1) >> shifts) & 3).reshape(packed.size(0), -1)[:, :r].long()
    return torch.tensor(LLOYD2_LEVELS, device=device, dtype=torch.float32)[codes] * float(sigma)


@torch.no_grad()
def extract_class_residual_sketches(
    teacher_feats: torch.Tensor,
    labels: torch.Tensor,
    classifier_weight: torch.Tensor,
    teacher_logits: torch.Tensor,
    r: int = 60,
    num_classes: int = 100,
    seed: int = 0,
    use_1bit_fallback: bool = True,
    fallback_mode: str = "min_kl",
    residual_pca_mode: str = "post_pca",
    fit_indices: torch.Tensor | None = None,
) -> OfflineSketchTable:
    """Tier II: Class-Conditional Residual 2-Bit Sketch + INT8 Readout (+ optional 1-bit fallback).

    Supports both ``post_pca`` (when ``r >= min(d, K-1)``) and ``pre_pca`` (full-d INT8 centroids +
    residual-subspace PCA+RandOrth, optimal when ``r < min(d, K-1)`` such as ImageNet-1K or low-rate
    CIFAR-100), plus exact ``min_kl`` or ``argmax`` 1-bit routing fallback (+0.125 B/sample).
    """
    if residual_pca_mode not in ("post_pca", "pre_pca"):
        raise ValueError(f"Unknown residual_pca_mode: {residual_pca_mode}")
    f = teacher_feats.detach().cpu().float()
    y = labels.detach().cpu().long()
    w_cls_cpu = classifier_weight.detach().cpu().float()
    t_logits_cpu = teacher_logits.detach().cpu().float()
    fit = fit_indices.detach().cpu().long() if fit_indices is not None else torch.arange(len(f))
    mu = f[fit].mean(dim=0, keepdim=True)
    d = f - mu
    rms = float(d[fit].norm(p=2, dim=1).pow(2).mean().sqrt().clamp(min=1e-8).item())
    x = d / rms

    pre_basis = None
    clq, cls_s = None, None
    if residual_pca_mode == "pre_pca":
        m_full = torch.zeros(num_classes, x.shape[1])
        for c in range(num_classes):
            mask = y[fit] == c
            if mask.any():
                m_full[c] = x[fit[mask]].mean(dim=0)
        cq, cs = _quant_int8(m_full)
        m_hat_full = cq.float() * cs.float().unsqueeze(1)
        u_full = x - m_hat_full[y]
        proj_mat = build_pca_rand_orth(u_full[fit], r=r, seed=seed)
        pre_basis = proj_mat.half().contiguous()
        h = x @ proj_mat
        res = u_full @ proj_mat
        clq, cls_s = _quant_int8((rms * (m_hat_full @ w_cls_cpu.T)).float())
    else:
        proj_mat = build_pca_rand_orth(x[fit], r=r, seed=seed)
        h = x @ proj_mat
        m_c = torch.zeros(num_classes, r)
        for c in range(num_classes):
            mask = y[fit] == c
            if mask.any():
                m_c[c] = h[fit[mask]].mean(dim=0)
        cq, cs = _quant_int8(m_c)
        m_hat = cq.float() * cs.float().unsqueeze(1)
        res = h - m_hat[y]

    proj_pinv_t = proj_mat if r <= x.shape[1] else torch.linalg.pinv(proj_mat).T
    wq, ws = _quant_int8((rms * (w_cls_cpu @ proj_pinv_t)).float())
    mean_lg = t_logits_cpu[fit].mean(dim=0).half()

    fb_bits, sigma_g = None, 0.0
    if use_1bit_fallback:
        if fallback_mode == "min_kl":
            sigma_r = float(res[fit].pow(2).mean().sqrt().clamp(min=1e-8).item())
            sigma_g = float(h[fit].pow(2).mean().sqrt().clamp(min=1e-8).item())
            pk_r, pk_g = _pack_2bit(res, sigma_r), _pack_2bit(h, sigma_g)
            vr = _unpack_2bit_raw(pk_r, r, sigma_r, torch.device("cpu"))
            vg = _unpack_2bit_raw(pk_g, r, sigma_g, torch.device("cpu"))
            w_hat = wq.float() * ws.float().unsqueeze(1)
            ml = mean_lg.float().unsqueeze(0)
            if residual_pca_mode == "pre_pca":
                assert clq is not None and cls_s is not None
                cl_hat = clq.float() * cls_s.float().unsqueeze(1)
                lg_r = cl_hat[y] + vr @ w_hat.T + ml
                lg_g = vg @ w_hat.T + ml
            else:
                lg_r = (m_hat[y] + vr) @ w_hat.T + ml
                lg_g = vg @ w_hat.T + ml

            def _z(v: torch.Tensor) -> torch.Tensor:
                return (v - v.mean(dim=-1, keepdim=True)) / v.std(dim=-1, keepdim=True).clamp(min=1e-7)

            pt = F.softmax(_z(t_logits_cpu) / 2.0, dim=-1)
            kl_g = (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(_z(lg_g) / 2.0, dim=-1))).sum(dim=-1)
            kl_r = (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(_z(lg_r) / 2.0, dim=-1))).sum(dim=-1)
            fb = kl_g < kl_r
            packed = torch.where(fb.unsqueeze(1), pk_g, pk_r).contiguous()
        elif fallback_mode == "argmax":
            fb = y != t_logits_cpu.argmax(dim=1)
            fit_r = fit[~fb[fit]]
            fit_fb = fit[fb[fit]]
            if len(fit_r) == 0:
                fit_r = fit
            fit_g = fit_fb if len(fit_fb) >= 64 else fit
            sigma_r = float(res[fit_r].pow(2).mean().sqrt().clamp(min=1e-8).item())
            sigma_g = float(h[fit_g].pow(2).mean().sqrt().clamp(min=1e-8).item())
            packed = torch.where(fb.unsqueeze(1), _pack_2bit(h, sigma_g), _pack_2bit(res, sigma_r)).contiguous()
        else:
            raise ValueError(f"Unknown fallback_mode: {fallback_mode}")
        pad_fb = (-len(fb)) % 8
        fb_u8 = F.pad(fb.to(torch.uint8), (0, pad_fb)).view(-1, 8)
        fb_bits = (fb_u8 << torch.arange(7, -1, -1, dtype=torch.uint8)).sum(dim=-1, dtype=torch.uint8)
    else:
        sigma_r = float(res[fit].pow(2).mean().sqrt().clamp(min=1e-8).item())
        packed = _pack_2bit(res, sigma_r)

    return OfflineSketchTable(
        packed=packed, r=r, mode="2bit_lloyd", sigma=sigma_r,
        centroids_q=cq, centroids_scale=cs, readout_w_q=wq, readout_w_scale=ws,
        mean_logits=mean_lg, fallback_bits=fb_bits, fallback_sigma_g=sigma_g,
        residual_pca_mode=residual_pca_mode, pre_pca_basis=pre_basis,
        class_logits_q=clq, class_logits_scale=cls_s,
    )


@torch.no_grad()
def unpack_sketches(
    table: OfflineSketchTable,
    idx: torch.Tensor,
    device: torch.device,
    labels: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Decode mini-batch sketches on the fly into features (and (B, K) logits if readout attached)."""
    sub = table.packed[idx.to(table.packed.device)].to(device)
    if table.mode == "2bit_lloyd":
        shifts = torch.tensor([6, 4, 2, 0], device=device, dtype=torch.uint8)
        codes = ((sub.unsqueeze(-1) >> shifts) & 3).reshape(sub.size(0), -1)[:, : table.r].long()
        q_vals = torch.tensor(LLOYD2_LEVELS, device=device, dtype=torch.float32)[codes]
        raw_r = q_vals * table.sigma
        fb = None
        if table.fallback_bits is not None:
            i_dev = idx.to(table.fallback_bits.device).long()
            fb = ((table.fallback_bits[i_dev >> 3] >> (7 - (i_dev & 7))) & 1).bool().to(device)

        if table.residual_pca_mode == "pre_pca":
            assert labels is not None and table.centroids_q is not None and table.centroids_scale is not None
            assert table.pre_pca_basis is not None
            y_dev = labels.to(device).long()
            m_hat = table.centroids_q.to(device).float() * table.centroids_scale.to(device).float().unsqueeze(1)
            r_mat = table.pre_pca_basis.to(device).float()
            h = m_hat[y_dev] + raw_r @ r_mat.T
            if fb is not None:
                h = torch.where(fb.unsqueeze(1), (q_vals * table.fallback_sigma_g) @ r_mat.T, h)
            if table.readout_w_q is not None and table.readout_w_scale is not None and table.mean_logits is not None:
                assert table.class_logits_q is not None and table.class_logits_scale is not None
                w_hat = table.readout_w_q.to(device).float() * table.readout_w_scale.to(device).float().unsqueeze(1)
                cl_hat = table.class_logits_q.to(device).float() * table.class_logits_scale.to(device).float().unsqueeze(1)
                ml = table.mean_logits.to(device).float().unsqueeze(0)
                logits = cl_hat[y_dev] + raw_r @ w_hat.T + ml
                if fb is not None:
                    logits = torch.where(fb.unsqueeze(1), (q_vals * table.fallback_sigma_g) @ w_hat.T + ml, logits)
                return h, logits
            return h

        h = raw_r
        if table.centroids_q is not None and table.centroids_scale is not None:
            assert labels is not None, "labels required for class-residual decoding"
            m_hat = table.centroids_q.to(device).float() * table.centroids_scale.to(device).float().unsqueeze(1)
            h = m_hat[labels.to(device).long()] + h
            if fb is not None:
                h = torch.where(fb.unsqueeze(1), q_vals * table.fallback_sigma_g, h)
        if table.readout_w_q is not None and table.readout_w_scale is not None and table.mean_logits is not None:
            w_hat = table.readout_w_q.to(device).float() * table.readout_w_scale.to(device).float().unsqueeze(1)
            logits = h @ w_hat.T + table.mean_logits.to(device).float().unsqueeze(0)
            return h, logits
        return h
    shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=device, dtype=torch.uint8)
    bits = ((sub.unsqueeze(-1) >> shifts) & 1).reshape(sub.size(0), -1)[:, : table.r]
    return bits.float().mul_(2.0).sub_(1.0)


# ============================================================================
# Phase 2: Offline Dual-Geometry Student Training Module (Discarded at Inference)
# ============================================================================

class OfflineDualDistillationLoss(nn.Module):
    """Dual relational Gram + exact orthogonal pointwise cosine distillation loss.

    Note: Put ``projector.parameters()`` in an optimizer param group with ``weight_decay=0.0``
    so weight decay does not fight the Stiefel orthogonality parametrization.
    """

    def __init__(
        self,
        student_dim: int,
        sketch_dim: int,
        mode: str = "2bit_lloyd",
        lam_rel: float = 5.0,
        lam_pt: float = 10.0,
        tau_rel: float = 0.15,
        ema_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.lam_rel = lam_rel
        self.lam_pt = lam_pt
        self.tau_rel = tau_rel
        self.ema_momentum = ema_momentum
        self.projector = orth_param(nn.Linear(student_dim, sketch_dim, bias=False), orthogonal_map="matrix_exp")
        self.register_buffer("ema_mean", torch.zeros(1, student_dim))
        self.register_buffer("ema_init", torch.tensor(False))

    def forward(self, student_feat: torch.Tensor, target_sketch: torch.Tensor) -> torch.Tensor:
        f_s = student_feat.float()
        with torch.no_grad():
            bm = f_s.mean(dim=0, keepdim=True)
            if not bool(self.ema_init.item()):
                self.ema_mean.copy_(bm)
                self.ema_init.fill_(True)
            else:
                self.ema_mean.mul_(self.ema_momentum).add_(bm, alpha=1.0 - self.ema_momentum)

        s_norm = F.normalize(f_s - self.ema_mean, p=2, dim=1)
        t_unit = F.normalize(target_sketch.float(), p=2, dim=1)

        # Branch A: Batch-local pairwise cosine Gram alignment (KL + off-diagonal MSE)
        g_s = s_norm @ s_norm.T
        with torch.no_grad():
            if self.mode == "1bit":
                dot = ((target_sketch.float() @ target_sketch.float().T) / target_sketch.shape[1]).clamp(-1.0, 1.0)
                g_t = torch.sin((math.pi / 2.0) * dot)
            else:
                g_t = t_unit @ t_unit.T
        eye = torch.eye(g_s.size(0), device=g_s.device, dtype=torch.bool)
        p_t = F.softmax(g_t.masked_fill(eye, -1e4) / self.tau_rel, dim=1)
        log_p_s = F.log_softmax(g_s.masked_fill(eye, -1e4) / self.tau_rel, dim=1)
        l_rel = F.kl_div(log_p_s, p_t, reduction="batchmean") * self.tau_rel + F.mse_loss(g_s[~eye], g_t[~eye])

        # Branch B: Exact orthogonal pointwise recovery (projector discarded after training)
        l_pt = (1.0 - F.cosine_similarity(self.projector(s_norm), t_unit, dim=1, eps=1e-8)).mean()
        return self.lam_rel * l_rel + self.lam_pt * l_pt


def zkd_readout_loss(student_logits: torch.Tensor, target_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """Scale-invariant Z-score standardized KL distillation loss for Tier II readout logits."""
    def _z(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True).clamp(min=1e-7)

    p_t = F.softmax(_z(target_logits) / temperature, dim=-1)
    log_p_s = F.log_softmax(_z(student_logits) / temperature, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature * temperature)
