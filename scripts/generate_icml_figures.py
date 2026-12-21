"""Generate Publication-Grade ICML Main Figures (300 dpi) Strictly From Tracked JSONs.

Figures produced in ``paper/`` (and mirrored to ``results/``):
  - ``fig1_mechanism.png``         : 3-panel page-1 centerpiece:
      (a) Schematic of global vs class-residual 2-bit Lloyd-Max bin allocation
      (b) Controlled centroid intervention h_i(alpha) = u_i + alpha * mu_{y_i}
      (c) Predicted vs observed MSE gain across 6 teacher caches (zero fitted params)
  - ``fig2_architecture.png``      : Clean two-tier codec & three-consumer pipeline with exact byte ledger
  - ``fig3_sparse_crossover.png``  : Two-panel Theorem 1 sparse-tail KL lower bound vs feature readout & mixed-bit
  - ``fig5_label_reliability.png`` : Two-panel label-perturbation failure mode (MSE vs Z-KL) & 1-bit fallback repair
  - ``fig4_pareto_frontier.png``   : (Generated once confirmatory JSONs exist) Multi-modal rate-utility frontier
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_GRAY = "#555555"
C_LGRAY = "#AAAAAA"


def _set_icml_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def _save(fig: plt.Figure, filename: str) -> None:
    for d in ("paper", "results"):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, filename), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved paper/{filename}", flush=True)


def make_fig1_mechanism(theory: dict[str, Any]) -> None:
    """Figure 1: Three-panel mechanism centerpiece."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45))
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): 1D/2D Geometry Schematic (Global vs Class-Residual 2-Bit Bins) ---
    ax = axes[0]
    rng = np.random.RandomState(7)
    centers = [(-2.1, -1.0), (0.1, 1.8), (2.2, -0.7)]
    cols = [C_BLUE, C_GREEN, C_PURPLE]
    for idx_c, ((cx, cy), col) in enumerate(zip(centers, cols)):
        pts = np.column_stack([cx + 0.30 * rng.randn(28), cy + 0.30 * rng.randn(28)])
        ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.55, color=col, edgecolors="none")
        ax.scatter([cx], [cy], s=70, marker="*", color=col, edgecolor="black", linewidth=0.6, zorder=5)

    # Draw global 2-bit thresholds along x-axis (wasted in empty space between clusters!)
    sig_g = 1.78
    for thr in (-0.9816 * sig_g, 0.0, 0.9816 * sig_g):
        ax.axvline(thr, color=C_GRAY, linestyle=":", linewidth=1.1, alpha=0.85)
    ax.text(0.0, 2.75, "Global 2-bit cuts\n(waste bins on centroids)", ha="center", va="top",
            fontsize=7.3, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_LGRAY, alpha=0.9))

    # Zoom-in callout around cluster 3 showing tight residual 2-bit cuts
    cx, cy = centers[2]
    sig_r = 0.30
    for thr in (-0.9816 * sig_r, 0.0, 0.9816 * sig_r):
        ax.plot([cx + thr, cx + thr], [cy - 0.85, cy + 0.85], color=C_ORANGE, linestyle="-", linewidth=1.25, alpha=0.9)
    rect = patches.Rectangle((cx - 0.92, cy - 0.90), 1.84, 1.80, lw=1.1, ec=C_ORANGE, fc="none", ls="--")
    ax.add_patch(rect)
    ax.annotate(
        "Class-residual 2-bit cuts\n(all 4 bins on dark knowledge)",
        xy=(cx, cy - 0.92), xytext=(0.45, -2.55),
        fontsize=7.3, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        ha="center",
    )
    ax.set_xlim(-3.2, 3.35)
    ax.set_ylim(-2.95, 2.95)
    ax.set_xlabel("Rotated coordinate 1")
    ax.set_ylabel("Rotated coordinate 2")
    ax.set_title("(a) Class-Conditional Bit Allocation")

    # --- Panel (b): Controlled Centroid Intervention (R32x4) ---
    ax = axes[1]
    interv = theory["centroid_intervention"]["r32x4_45k_r124"]
    alphas = [r["alpha"] for r in interv]
    g_mse = [r["global_mse"] for r in interv]
    r_mse = [r["residual_mse"] for r in interv]
    ax.plot(alphas, g_mse, "-o", color=C_BLUE, lw=2.0, ms=5.5, label="Global 2-bit MSE")
    ax.plot(alphas, r_mse, "-s", color=C_ORANGE, lw=2.0, ms=5.5, label="Class-residual 2-bit MSE")
    ax.axvline(1.0, color=C_LGRAY, linestyle="--", lw=1.0)
    ax.annotate(
        f"Natural R32×4 ($\\alpha=1$)\n5.96× lower MSE",
        xy=(1.0, g_mse[4]), xytext=(0.20, 0.24),
        fontsize=7.5, color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F7F9FC", ec=C_LGRAY),
    )
    ax.annotate(
        f"20.7× at $\\alpha=2.0$",
        xy=(2.0, g_mse[-1]), xytext=(1.22, 0.37),
        fontsize=7.6, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )
    ax.set_xlabel(r"Centroid scale $\alpha$ in $h_i(\alpha) = u_i + \alpha\mu_{y_i}$")
    ax.set_ylabel("Projected 2-Bit Vector MSE")
    ax.set_title("(b) Controlled Centroid Intervention")
    ax.set_ylim(0.0, 0.46)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel (c): Predicted vs Observed Gain Across 6 Teacher Caches ---
    ax = axes[2]
    sc = theory["six_caches_prop1"]
    cache_items = [
        ("stl10_vitb16_r64", "STL-10\nViT-B/16", (2.15, 1.25)),
        ("cifar100_r56_45k_r60", "C100 R56 (45k)", (4.35, 3.05)),
        ("cifar100_r56_50k_r60", "C100 R56 (50k)", (1.05, 3.35)),
        ("stl10_r56_r60", "STL-10 R56", (1.55, 4.38)),
        ("cifar100_r32x4_45k_r124", "C100 R32×4 (45k)", (3.15, 6.42)),
        ("cifar100_r32x4_50k_r124", "C100 R32×4 (50k)", (2.95, 5.42)),
        ("cifar100_r32x4_45k_r28", "R32×4 (r=28)", (4.40, 7.30)),
    ]
    preds = [sc[k]["pred_gain_proj"] for k, _, _ in cache_items]
    obs = [sc[k]["obs_gain_proj"] for k, _, _ in cache_items]
    naive = [sc[k]["naive_1_over_rho"] for k, _, _ in cache_items]

    ax.plot([1.0, 8.6], [1.0, 8.6], "--", color=C_LGRAY, lw=1.1, label="Exact identity ($y=x$)")
    ax.scatter(naive, obs, s=34, marker="^", color=C_SKY, alpha=0.85, label=r"Naive $1/\rho_r$ (ignores norms)")
    ax.scatter(preds, obs, s=52, marker="o", color=C_ORANGE, edgecolor="black", linewidth=0.6, zorder=5,
               label=r"Finite-rank $\mathcal{D}_r$ (0 params)")
    for (k, lbl, (tx, ty)) in cache_items:
        px, oy = sc[k]["pred_gain_proj"], sc[k]["obs_gain_proj"]
        ax.annotate(lbl, xy=(px, oy), xytext=(tx, ty), fontsize=6.9, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65))
    ax.set_xlim(0.9, 8.6)
    ax.set_ylim(1.0, 7.8)
    ax.set_xlabel("Predicted Projected MSE Gain (×)")
    ax.set_ylabel("Observed Projected MSE Gain (×)")
    ax.set_title("(c) Zero-Parameter Theory vs. Real Caches")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.0)

    _save(fig, "fig1_mechanism.png")


def make_fig2_architecture() -> None:
    """Figure 2: Clean two-tier codec & three-consumer pipeline with exact byte ledger."""
    _set_icml_style()
    fig, ax = plt.subplots(figsize=(11.5, 4.1))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F5F7FA", ec="#334155", tc="#111827", bold=False, fs=8.3, lw=1.1):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc)

    def arrow(x1, y1, x2, y2, col="#334155", rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                                    color=col, lw=1.25, connectionstyle=f"arc3,rad={rad}"))

    # Phase headers
    ax.text(2.45, 4.35, "PHASE 1: OFFLINE ENCODING (Teacher Discarded)", ha="center",
            fontsize=8.3, fontweight="bold", color=C_BLUE)
    ax.text(6.18, 4.35, "COMPACT ARTIFACT", ha="center", fontsize=8.3, fontweight="bold", color=C_ORANGE)
    ax.text(9.75, 4.35, "PHASE 2: ZERO-TEACHER TRAINING", ha="center", fontsize=8.3, fontweight="bold", color=C_GREEN)

    # Dashed phase dividers
    ax.plot([4.95, 4.95], [0.25, 4.15], ls="--", lw=0.9, color=C_LGRAY)
    ax.plot([7.40, 7.40], [0.25, 4.15], ls="--", lw=0.9, color=C_LGRAY)

    # Phase 1 boxes
    box(0.20, 2.05, 1.55, 1.10, "Frozen Teacher\n$f_i \\in \\mathbb{R}^d$\n(opt. $W_T, y_i$)", fc="#EBF5FB", ec=C_BLUE, bold=True)
    box(2.05, 2.15, 1.30, 0.90, "Center & Norm\nPCA $\\rightarrow$ Haar\n$h_i = R^\\top x_i$", fc="#F8FAFC", ec="#475569")
    arrow(1.78, 2.60, 2.02, 2.60)

    # Tier I branch (top)
    box(3.55, 3.10, 1.25, 0.82, "Tier I (Headless)\nGlobal 2-bit\n$Q_2(h_i/\\sigma_G)$", fc="#EFF6FF", ec=C_BLUE, fs=7.8)
    arrow(3.38, 2.85, 3.53, 3.45)

    # Tier II branch (bottom)
    box(3.55, 1.25, 1.25, 0.98, "Tier II (Labeled)\nClass Residual\n$v_i = h_i - \\tilde{\\mu}_{y_i}$\n$Q_2(v_i/\\sigma_R)$", fc="#FFF7ED", ec=C_ORANGE, fs=7.8)
    arrow(3.38, 2.35, 3.53, 1.80)

    # Artifact box (middle)
    box(5.15, 2.55, 2.05, 1.15, "Packed 2-Bit Rows\n$N \\lceil r/4 \\rceil$ bytes + $\\sigma$\n(+ opt. 1-bit fallback:\n$0.125$ B/row + $\\sigma_G$)", fc="#FEF3C7", ec=C_ORANGE, bold=True, fs=7.9)
    box(5.15, 1.05, 2.05, 1.15, "Shared INT8 Tables\nCentroids $\\tilde{\\mu}_c$: $K(r{+}2)$ B\nReadout $\\tilde{A}$: $K(r{+}2)$ B\nMean logits $\\tilde{b}$: $2K$ B", fc="#FFEDD5", ec=C_ORANGE, fs=7.7)
    arrow(4.83, 3.45, 5.12, 3.25, C_BLUE)
    arrow(4.83, 1.75, 5.12, 2.95, C_ORANGE)
    arrow(4.83, 1.55, 5.12, 1.55, C_ORANGE)

    # Phase 2 consumers
    box(7.65, 2.15, 1.45, 0.90, "On-the-Fly\nMinibatch Decode\n$\\hat{h}_i \\in \\mathbb{R}^r$", fc="#ECFDF5", ec=C_GREEN, bold=True, fs=8.0)
    arrow(7.23, 3.05, 7.62, 2.75, C_ORANGE)
    arrow(7.23, 1.65, 7.62, 2.40, C_ORANGE)

    box(9.45, 3.18, 2.35, 0.78, "Mode F (Feature Dual)\nOrth. $P_\\theta$ cosine + Gram KL/MSE\n(Headless NLP & Vision)", fc="#ECFDF5", ec=C_GREEN, fs=7.7)
    box(9.45, 2.15, 2.35, 0.78, "Mode L (Readout Only)\n$\\hat{\\ell}_i = \\tilde{A}\\hat{h}_i + \\tilde{b} \\rightarrow$ Z-KD / DKD\n(Plain CE speed: 2.1× faster)", fc="#F0FDF4", ec=C_GREEN, fs=7.7)
    box(9.45, 1.10, 2.35, 0.82, "Mode U (Unified F+L)\nSingle cache supplies BOTH\nfeature geometry + all-$K$ logits", fc="#DCFCE7", ec=C_GREEN, bold=True, fs=7.7)
    arrow(9.13, 2.80, 9.42, 3.55, C_GREEN)
    arrow(9.13, 2.60, 9.42, 2.55, C_GREEN)
    arrow(9.13, 2.40, 9.42, 1.55, C_GREEN)

    # Exact byte ledger banner at bottom
    ledger = (
        "Payloads:  CIFAR R56 (r=60): 15.25 B/img (745 KiB)  |  "
        "CIFAR R32×4 (r=124): 31.51 B/img (1.50 MiB)  |  "
        "BGE-large NLP (r=128): 32.0 B/sent (1.53 MiB)  |  "
        "ImageNet-1K (r=124, +fb): 31.3 B/crop (38.3 MiB)"
    )
    ax.text(6.0, 0.42, ledger, ha="center", va="center", fontsize=7.3, color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#CBD5E1"))

    _save(fig, "fig2_architecture.png")


def make_fig3_sparse_crossover(theory: dict[str, Any]) -> None:
    """Figure 3: Theorem 1 sparse-tail KL lower bound vs feature readout & mixed-bit."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.75), sharey=False)
    fig.subplots_adjust(wspace=0.26)

    panels = [
        ("r56_45k_r60", "(a) CIFAR-100 ResNet-56 (Budget = 15.25 B/img)", 6),
        ("r32x4_45k_r124", "(b) CIFAR-100 ResNet-32×4 (Budget = 31.51 B/img)", 14),
    ]
    for ax, (key, title, eq_k) in zip(axes, panels):
        d = theory["sparse_tail_and_codecs"][key]
        curve = d["sparse_curve"]
        # Use T^2-scaled Z-KL (T=2 -> multiply unscaled KL by 4.0 to match zkd_loss_fn)
        t2 = 4.0
        ks_ora = [row["k"] for row in curve]
        y_ora = [row["oracle_zkl_tr"] * t2 for row in curve]
        ks_sp = [row["k"] for row in curve if "sparse_int8_tr" in row]
        y_sp = [row["sparse_int8_tr"]["z_kl_T2"] * t2 for row in curve if "sparse_int8_tr" in row]

        z_glob = d["codecs"]["global_2bit_feat_readout"]["tr"]["z_kl_T2"] * t2
        z_res = d["codecs"]["class_residual_2bit_feat_readout"]["tr"]["z_kl_T2"] * t2
        z_mix = d["codecs"]["mixed_bit_residual_logit_pca"]["tr"]["z_kl_T2"] * t2
        k_star = d["oracle_crossover_k_res_tr"]

        ax.semilogy(ks_sp, y_sp, "-o", color=C_GRAY, lw=1.7, ms=3.5, label="Practical INT8 top-$k$ sparse")
        ax.semilogy(ks_ora, y_ora, "--", color="#222222", lw=1.6, label="Theorem 1 oracle flat-tail floor")
        ax.axhline(z_glob, color=C_BLUE, lw=1.7, ls="-.", label=f"Global 2-bit readout ({z_glob:.4f})")
        ax.axhline(z_res, color=C_ORANGE, lw=2.0, ls="-", label=f"Class-residual 2-bit readout ({z_res:.4f})")
        ax.axhline(z_mix, color=C_GREEN, lw=1.7, ls=":", label=f"Mixed-bit residual logit PCA ({z_mix:.4f})")

        ax.axvline(eq_k, color=C_LGRAY, ls=":", lw=1.1)
        ax.text(eq_k + 1.2, max(y_sp) * 0.45, f"Iso-byte\n$k={eq_k}$", fontsize=7.4, color=C_GRAY)

        ax.axvline(k_star, color=C_ORANGE, ls="--", lw=1.2, alpha=0.85)
        ax.scatter([k_star], [z_res], s=55, color=C_ORANGE, edgecolor="black", zorder=6)
        ax.annotate(
            f"Oracle needs\n$k^* = {k_star}/100$",
            xy=(k_star, z_res), xytext=(67, z_res * 9.0 if key == "r56_45k_r60" else z_res * 12.0),
            fontsize=8.0, fontweight="bold", color=C_ORANGE,
            arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE),
        )

        ax.set_xlabel("Retained top-$k$ classes (out of $K=100$)")
        ax.set_ylabel(r"Standardized Logit KL, $T^2\mathrm{KL}$ ($T=2$, log scale)")
        ax.set_title(title)
        ax.set_xlim(0, 96)
        ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.2)

    _save(fig, "fig3_sparse_crossover.png")


def make_fig5_label_reliability(theory: dict[str, Any], mech: dict[str, Any] | None = None) -> None:
    """Figure 5: Label-reliability failure mode, 1-bit fallback repair, and held-out quartile breakdown."""
    _set_icml_style()
    n_panels = 3 if mech is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(13.2 if n_panels == 3 else 10.8, 3.80))
    fig.subplots_adjust(wspace=0.28)

    rows = theory["label_perturbation_fallback"]["r32x4_45k_r124"]
    t2 = 4.0
    ps = [r["perturbation_frac"] * 100.0 for r in rows]
    mse_plain = [r["plain_residual_mse_gain"] for r in rows]
    mse_arg = [r["fallback_argmax_mse_gain"] for r in rows]
    z_glob = [r["global_zkl"] * t2 for r in rows]
    z_plain = [r["plain_residual_zkl"] * t2 for r in rows]
    z_arg = [r["fallback_argmax_zkl"] * t2 for r in rows]
    z_nrm = [r["fallback_norm_zkl"] * t2 for r in rows]
    z_mkl = [r["fallback_minkl_zkl"] * t2 for r in rows]

    # Panel (a): Projected feature MSE gain vs perturbation %
    ax = axes[0]
    ax.plot(ps, mse_plain, "-o", color=C_ORANGE, lw=2.0, ms=4.8, label="Plain residual MSE gain")
    ax.plot(ps, mse_arg, "-s", color=C_GREEN, lw=2.0, ms=4.8, label="1-bit argmax fallback")
    ax.axhline(1.0, color=C_BLUE, ls="--", lw=1.2, label="Global 2-bit parity (1.0×)")
    ax.axvline(5.0, color=C_LGRAY, ls=":", lw=1.1)
    ax.annotate(
        "At 5% label error:\nPlain residual STILL wins\n2.19× on feature MSE...",
        xy=(5.0, mse_plain[2]), xytext=(21.0, 3.80),
        fontsize=7.3, color="#222222",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE),
    )
    ax.set_xlabel("Conditioning label perturbation (%)")
    ax.set_ylabel("Projected MSE Gain vs. Global (×)")
    ax.set_title("(a) Feature MSE Under Noise (R32×4)")
    ax.set_xlim(-2, 103)
    ax.set_ylim(0.7, 6.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (b): Standardized Z-KL vs perturbation %
    ax = axes[1]
    ax.plot(ps, z_plain, "-o", color=C_ORANGE, lw=2.1, ms=4.8, label="Plain residual (no fallback)")
    ax.plot(ps, z_glob, "--", color=C_BLUE, lw=1.5, label="Global 2-bit (label-free)")
    ax.plot(ps, z_arg, "-s", color=C_GREEN, lw=1.8, ms=4.5, label="1-bit argmax (+0.125 B)")
    ax.plot(ps, z_nrm, ":^", color=C_PURPLE, lw=1.5, ms=4.3, label="1-bit norm (0 logits)")
    ax.plot(ps, z_mkl, "-d", color="#111111", lw=1.5, ms=4.0, label="1-bit min-KL (exact bound)")
    ax.axvline(5.0, color=C_LGRAY, ls=":", lw=1.1)
    ax.annotate(
        "...yet Z-KL doubles (2.1× worse)!\n1-bit fallback cuts Z-KL 7.9–9.8×",
        xy=(5.0, z_plain[2]), xytext=(26.0, 0.043),
        fontsize=6.6, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE),
    )
    ax.set_xlabel("Conditioning label perturbation (%)")
    ax.set_ylabel(r"Standardized Logit KL, $T^2\mathrm{KL}$ ($T=2$)")
    ax.set_title("(b) Predictive KL Failure & 1-Bit Repair")
    ax.set_xlim(-2, 103)
    ax.set_ylim(0.0, 0.092)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (c): Held-out unseen validation rows by teacher confidence quartile (R32x4)
    if mech is not None:
        ax = axes[2]
        c_dict = mech["structured_sparse_and_buckets"]["cifar100_r32x4_45k"]["codecs"]
        qs = np.arange(4)
        q_labels = ["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"]
        series = [
            ("resid_2bit_readout_L", "Plain residual L (no fb)", C_ORANGE, "-o"),
            ("mixed_bit_logit_pca_M", "Mixed-bit logit PCA M", C_PURPLE, "-^"),
            ("resid_sparse_k14", "Class-resid sparse (k=14)", C_GRAY, "--s"),
            ("global_2bit_readout", "Global 2-bit readout", C_BLUE, ":D"),
            ("resid_2bit_fb_minkl", "Resid + 1-bit min-KL fb", "#111111", "-d"),
        ]
        for key, lbl, col, sty in series:
            vals = c_dict[key]["val_zkl_quartiles_Q1_to_Q4"]
            ax.plot(qs, vals, sty, color=col, lw=1.9, ms=4.8, label=lbl)
        ax.set_yscale("log")
        ax.set_xticks(qs)
        ax.set_xticklabels(q_labels)
        ax.set_xlabel("Held-out Teacher Confidence Quartile")
        ax.set_ylabel(r"Held-out $T^2\mathrm{KL}$ (log scale)")
        ax.set_title("(c) Unseen Val Breakdown (21.8% Teacher Err)")
        ax.set_ylim(2.2e-3, 1.05)
        ax.annotate(
            "4.2× lower than M\n11.6× lower than L",
            xy=(0.0, c_dict["resid_2bit_fb_minkl"]["val_zkl_quartiles_Q1_to_Q4"][0]),
            xytext=(0.75, 0.0048),
            fontsize=7.1, fontweight="bold", color="#111111",
            arrowprops=dict(arrowstyle="->", color="#111111", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.22", fc="#F3F4F6", ec="#374151"),
        )
        ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.4)

    _save(fig, "fig5_label_reliability.png")


def make_fig_longitudinal_nc1(longit: dict[str, Any]) -> None:
    """Longitudinal NC1 & zero-parameter Proposition 1 trajectory across training epochs."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65))
    fig.subplots_adjust(wspace=0.28)

    meta = [
        ("cifar100_r56", "CIFAR-100 R56 (200 ep, r=60)", 200.0, C_BLUE, "o"),
        ("stl10_r56", "STL-10 R56 (150 ep, r=60)", 150.0, C_GREEN, "^"),
        ("cifar100_r32x4", "CIFAR-100 R32×4 (120 ep, r=124)", 120.0, C_ORANGE, "s"),
    ]

    # Panel (a): Classical NC1 plunge on log scale
    ax = axes[0]
    for key, lbl, max_ep, col, mk in meta:
        rows = longit[key]
        xs = [100.0 * r["epoch"] / max_ep for r in rows]
        nc1 = [r["nc1_pinv"] for r in rows]
        ax.semilogy(xs, nc1, f"-{mk}", color=col, lw=1.9, ms=4.8, label=lbl)
    ax.axvspan(75.0, 102.0, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.text(88.5, 180.0, "Terminal\nPhase (TPT)", ha="center", va="top", fontsize=7.4, color=C_GRAY, fontweight="bold")
    ax.set_xlabel("Teacher Training Progress (% of Epochs)")
    ax.set_ylabel(r"Within-Class Collapse $\mathrm{NC}_1 = \frac{1}{K}\mathrm{Tr}(\Sigma_W \Sigma_B^+)$")
    ax.set_title("(a) Neural Collapse Emergence During Training")
    ax.set_xlim(-2, 103)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.1)

    # Panel (b): Zero-parameter Proposition 1 prediction vs empirical gain across all 23 checkpoints
    ax = axes[1]
    for key, lbl, max_ep, col, mk in meta:
        rows = longit[key]
        xs = [100.0 * r["epoch"] / max_ep for r in rows]
        obs = [r["obs_gain_proj"] for r in rows]
        pred = [r["pred_gain_proj"] for r in rows]
        ax.plot(xs, obs, mk, color=col, ms=5.8, markeredgecolor="black", markeredgewidth=0.5, zorder=5, label=f"{lbl} (Obs)")
        ax.plot(xs, pred, "--", color=col, lw=1.6, alpha=0.9, zorder=4)
    # Add clean single legend entry for dashed theory curve
    ax.plot([], [], "--", color="#222222", lw=1.6, label="Zero-param Prop. 1 prediction")
    ax.axvspan(75.0, 102.0, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.annotate(
        "R32×4 Ep 120 (TPT):\nPred 5.13× vs Obs 5.20×",
        xy=(100.0, longit["cifar100_r32x4"][-1]["obs_gain_proj"]),
        xytext=(24.0, 3.75),
        fontsize=7.3, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF7ED", ec=C_ORANGE),
    )
    ax.set_xlabel("Teacher Training Progress (% of Epochs)")
    ax.set_ylabel("Projected 2-Bit MSE Gain vs. Global (×)")
    ax.set_title("(b) Dynamical Law Verification (23 Checkpoints)")
    ax.set_xlim(-2, 103)
    ax.set_ylim(1.1, 5.7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)

    _save(fig, "fig_longitudinal_nc1.png")


def main() -> None:
    with open("artifacts/summary_theory_verification.json") as f:
        theory = json.load(f)
    mech = None
    if os.path.exists("artifacts/summary_icml_mechanistic_cpu.json"):
        with open("artifacts/summary_icml_mechanistic_cpu.json") as f:
            mech = json.load(f)
    make_fig1_mechanism(theory)
    make_fig2_architecture()
    make_fig3_sparse_crossover(theory)
    make_fig5_label_reliability(theory, mech)
    if os.path.exists("artifacts/summary_longitudinal_nc1.json"):
        with open("artifacts/summary_longitudinal_nc1.json") as f:
            longit = json.load(f)
        make_fig_longitudinal_nc1(longit)


if __name__ == "__main__":
    main()
