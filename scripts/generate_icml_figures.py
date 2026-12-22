"""Generate Publication-Grade ICML Main & Appendix Figures (300 dpi) Strictly From Tracked JSONs.

Every numeric point is loaded strictly from tracked ``artifacts/*.json`` summaries:
  Main paper figures (in ``paper/`` and mirrored to ``results/``):
    - ``fig1_mechanism.png``             : (a) Global vs class-residual 2-bit bin schematic;
                                           (b) Controlled centroid intervention h_i(alpha) = u_i + alpha * mu_{y_i} (P1)
    - ``fig2_longitudinal_law.png``      : Same 23 longitudinal teacher checkpoints plotted twice (P2):
                                           (a) Observed gain vs classical NC1 (scattered & non-monotone);
                                           (b) Observed gain vs zero-parameter law prediction (glued to y=x)
    - ``fig3_label_reliability.png``     : (a) Feature MSE gain vs label noise (R32x4 & R56);
                                           (b) Z-KL failure window & 1-bit min-KL repair (R32x4 & R56);
                                           (c) Held-out unseen validation Z-KL by confidence quartile (P3)
    - ``fig4_sparse_and_prepca.png``     : (a) Contiguous-window k-sparse flat-tail floor & class-residual sparse;
                                           (b) Low-rate Pre-PCA 20.9-22.4x Z-KL breakaway & 7-bit label-free index
    - ``fig5_spectral_rd_and_student.png``: (a) Zero-parameter Spectral Rate-Distortion law on BGE-large & STL-10 (P4);
                                            (b) Student accuracy vs training Z-KL & instance-identity controls (P5, P6)
  Appendix figures:
    - ``fig_architecture.png``           : Clean two-tier codec & dual-consumer pipeline with exact byte ledger
    - ``fig_epoch_trajectories.png``     : Full 23-checkpoint NC1 plunge & gain vs training progress
    - ``fig_sparse_r56.png``             : R56 companion panels for Fig 4 (sparse flat-tail floor & low-rate Pre-PCA)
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
C_BLACK = "#111111"


def _set_icml_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.5,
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
    """Figure 1 (P1): Class-conditional bin schematic + controlled centroid intervention."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.55))
    fig.subplots_adjust(wspace=0.28)

    # --- Panel (a): 2D Geometry Schematic ---
    ax = axes[0]
    rng = np.random.RandomState(7)
    centers = [(-2.1, -1.0), (0.1, 1.8), (2.2, -0.7)]
    cols = [C_BLUE, C_GREEN, C_PURPLE]
    for (cx, cy), col in zip(centers, cols):
        pts = np.column_stack([cx + 0.30 * rng.randn(28), cy + 0.30 * rng.randn(28)])
        ax.scatter(pts[:, 0], pts[:, 1], s=15, alpha=0.55, color=col, edgecolors="none")
        ax.scatter([cx], [cy], s=75, marker="*", color=col, edgecolor="black", linewidth=0.6, zorder=5)

    sig_g = 1.78
    for thr in (-0.9816 * sig_g, 0.0, 0.9816 * sig_g):
        ax.axvline(thr, color=C_GRAY, linestyle=":", linewidth=1.15, alpha=0.85)
    ax.text(
        0.0, 2.78, "Global 2-bit thresholds\n(waste bins on class centroids)",
        ha="center", va="top", fontsize=7.5, color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_LGRAY, alpha=0.92),
    )

    cx, cy = centers[2]
    sig_r = 0.30
    for thr in (-0.9816 * sig_r, 0.0, 0.9816 * sig_r):
        ax.plot([cx + thr, cx + thr], [cy - 0.85, cy + 0.85], color=C_ORANGE, linestyle="-", linewidth=1.3, alpha=0.92)
    rect = patches.Rectangle((cx - 0.92, cy - 0.90), 1.84, 1.80, lw=1.15, ec=C_ORANGE, fc="none", ls="--")
    ax.add_patch(rect)
    ax.annotate(
        "Class-residual 2-bit thresholds\n(all 4 bins on within-class residuals)",
        xy=(cx, cy - 0.92), xytext=(0.15, -2.55),
        fontsize=7.5, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.15),
        ha="center",
    )
    ax.set_xlim(-3.2, 3.35)
    ax.set_ylim(-2.95, 2.95)
    ax.set_xlabel("Rotated coordinate 1")
    ax.set_ylabel("Rotated coordinate 2")
    ax.set_title("(a) Global vs. Class-Conditional Bin Allocation")

    # --- Panel (b): Controlled Centroid Intervention (R32x4) ---
    ax = axes[1]
    interv = theory["centroid_intervention"]["r32x4_45k_r124"]
    alphas = [r["alpha"] for r in interv]
    g_mse = [r["global_mse"] for r in interv]
    r_mse = [r["residual_mse"] for r in interv]
    nat_idx = next(i for i, a in enumerate(alphas) if abs(a - 1.0) < 1e-6)
    nat_gain = g_mse[nat_idx] / r_mse[nat_idx]
    max_gain = g_mse[-1] / r_mse[-1]

    ax.plot(alphas, g_mse, "-o", color=C_BLUE, lw=2.1, ms=5.5, label="Global 2-bit MSE")
    ax.plot(alphas, r_mse, "-s", color=C_ORANGE, lw=2.1, ms=5.5, label=f"Class-residual 2-bit MSE (flat at {r_mse[nat_idx]:.4f})")
    ax.axvline(1.0, color=C_LGRAY, linestyle="--", lw=1.0)
    ax.annotate(
        f"Natural R32×4 ($\\alpha=1$)\n{nat_gain:.2f}× lower MSE",
        xy=(1.0, g_mse[nat_idx]), xytext=(0.18, 0.25),
        fontsize=7.6, color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F7F9FC", ec=C_LGRAY),
    )
    ax.annotate(
        f"{max_gain:.1f}× at $\\alpha=2.0$",
        xy=(alphas[-1], g_mse[-1]), xytext=(1.22, 0.375),
        fontsize=7.8, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.05),
    )
    ax.set_xlabel(r"Centroid scale $\alpha$ in $h_i(\alpha) = u_i + \alpha\mu_{y_i}$")
    ax.set_ylabel("Projected 2-Bit Vector MSE")
    ax.set_title("(b) Controlled Centroid Intervention (P1)")
    ax.set_ylim(0.0, 0.46)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93)

    _save(fig, "fig1_mechanism.png")


def make_fig2_longitudinal_law(longit: dict[str, Any], theory: dict[str, Any]) -> None:
    """Figure 2 (P2): Same 23 longitudinal checkpoints plotted vs NC1 (left) and vs law prediction (right)."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.80))
    fig.subplots_adjust(wspace=0.27)

    series_meta = [
        ("cifar100_r56", "CIFAR-100 R56 (8 ckpts)", C_BLUE, "o"),
        ("stl10_r56", "STL-10 R56 (7 ckpts)", C_GREEN, "^"),
        ("cifar100_r32x4", "CIFAR-100 R32×4 (8 ckpts)", C_ORANGE, "s"),
    ]

    # --- Panel (a): Observed Gain vs Classical NC1 (scattered & non-monotone!) ---
    ax = axes[0]
    for key, lbl, col, mk in series_meta:
        rows = longit[key]
        nc1s = [r["nc1_pinv"] for r in rows]
        obs = [r["obs_gain_proj"] for r in rows]
        ax.plot(nc1s, obs, "-", color=col, lw=1.25, alpha=0.55)
        ax.scatter(nc1s, obs, s=46, marker=mk, color=col, edgecolor="black", linewidth=0.5, zorder=5, label=lbl)

    # Highlight non-monotone STL-10 ep 50 -> ep 75 counterexample
    stl = longit["stl10_r56"]
    r50 = next(r for r in stl if r["epoch"] == 50)
    r75 = next(r for r in stl if r["epoch"] == 75)
    ax.annotate(
        "", xy=(r75["nc1_pinv"], r75["obs_gain_proj"]), xytext=(r50["nc1_pinv"], r50["obs_gain_proj"]),
        arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.6),
        zorder=6,
    )
    ax.annotate(
        f"STL-10 ep 50→75:\nNC1 drops {r50['nc1_pinv']:.2f}→{r75['nc1_pinv']:.2f},\nyet gain drops {r50['obs_gain_proj']:.2f}×→{r75['obs_gain_proj']:.2f}×",
        xy=(r75["nc1_pinv"], r75["obs_gain_proj"]), xytext=(28.0, 3.85),
        fontsize=7.2, color="#14532D", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.05),
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_GREEN, alpha=0.95),
    )

    # Highlight R56 ep 10 -> ep 25 counterexample
    r56 = longit["cifar100_r56"]
    e10 = next(r for r in r56 if r["epoch"] == 10)
    e25 = next(r for r in r56 if r["epoch"] == 25)
    ax.annotate(
        f"R56 ep 10→25:\nNC1 {e10['nc1_pinv']:.1f}→{e25['nc1_pinv']:.1f}, gain {e10['obs_gain_proj']:.2f}→{e25['obs_gain_proj']:.2f}×",
        xy=(e25["nc1_pinv"], e25["obs_gain_proj"]), xytext=(190.0, 2.85),
        fontsize=6.9, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=C_BLUE, alpha=0.93),
    )

    ax.set_xscale("log")
    ax.invert_xaxis()  # Smaller NC1 (stronger collapse) to the right
    ax.set_xlabel(r"Within-Class Collapse $\mathrm{NC}_1$ (log scale, stronger collapse $\rightarrow$)")
    ax.set_ylabel("Observed Projected 2-Bit MSE Gain (×)")
    ax.set_title("(a) Gain vs. $\\mathrm{NC}_1$: Scattered & Non-Monotone")
    ax.set_ylim(1.15, 5.75)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1)

    # --- Panel (b): Same 23 checkpoints + static caches vs Zero-Parameter Law Prediction ---
    ax = axes[1]
    all_errs = []
    ax.plot([1.0, 7.8], [1.0, 7.8], "--", color=C_LGRAY, lw=1.2, label="Exact identity ($y=x$)")

    # Plot naive 1/rho_r for the 6 static caches as faint reference triangles
    sc = theory["six_caches_prop1"]
    static_keys = [
        "stl10_vitb16_r64", "cifar100_r56_45k_r60", "cifar100_r56_50k_r60",
        "stl10_r56_r60", "cifar100_r32x4_45k_r124", "cifar100_r32x4_50k_r124",
    ]
    ax.scatter(
        [sc[k]["naive_1_over_rho"] for k in static_keys],
        [sc[k]["obs_gain_proj"] for k in static_keys],
        s=28, marker="v", color=C_SKY, alpha=0.72, label=r"Naive $1/\rho_r$ (ignores norms)",
    )

    for key, lbl, col, mk in series_meta:
        rows = longit[key]
        preds = [r["pred_gain_proj"] for r in rows]
        obs = [r["obs_gain_proj"] for r in rows]
        all_errs.extend([r["pred_rel_err_pct"] for r in rows])
        ax.scatter(preds, obs, s=46, marker=mk, color=col, edgecolor="black", linewidth=0.5, zorder=5, label=lbl)

    # Add ViT-B/16 and 45k/50k final static caches as diamonds
    ax.scatter(
        [sc[k]["pred_gain_proj"] for k in static_keys],
        [sc[k]["obs_gain_proj"] for k in static_keys],
        s=54, marker="D", color=C_PURPLE, edgecolor="black", linewidth=0.6, zorder=6,
        label="6 static caches incl. ViT-B/16 (0.13–0.44% err)",
    )
    med_err = float(np.median(all_errs))
    max_err = float(np.max(all_errs))
    ax.text(
        0.96, 0.08,
        f"23 checkpoints (0 fitted params):\nMedian err = {med_err:.2f}%, Max = {max_err:.2f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, alpha=0.95),
    )
    ax.set_xlim(1.0, 7.6)
    ax.set_ylim(1.0, 7.35)
    ax.set_xlabel(r"Zero-Parameter Law Prediction $\hat{G}$ (×)")
    ax.set_ylabel("Observed Projected 2-Bit MSE Gain (×)")
    ax.set_title("(b) Gain vs. Prop. 1 Prediction: Exact Collapse onto $y=x$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.4)

    _save(fig, "fig2_longitudinal_law.png")


def make_fig3_label_reliability(theory: dict[str, Any], mech: dict[str, Any] | None = None) -> None:
    """Figure 3 (P3): Label-noise MSE vs KL inversion (R32x4 beside R56) + held-out quartile breakdown."""
    _set_icml_style()
    n_panels = 3 if mech is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(13.2 if n_panels == 3 else 10.6, 3.80))
    fig.subplots_adjust(wspace=0.28)

    rows_32 = theory["label_perturbation_fallback"]["r32x4_45k_r124"]
    rows_56 = theory["label_perturbation_fallback"]["r56_45k_r60"]
    t2 = 4.0
    ps = [r["perturbation_frac"] * 100.0 for r in rows_32]

    # Panel (a): Projected feature MSE gain vs perturbation % (R32x4 & R56)
    ax = axes[0]
    mse_32_plain = [r["plain_residual_mse_gain"] for r in rows_32]
    mse_32_arg = [r["fallback_argmax_mse_gain"] for r in rows_32]
    mse_56_plain = [r["plain_residual_mse_gain"] for r in rows_56]
    ax.plot(ps, mse_32_plain, "-o", color=C_ORANGE, lw=2.0, ms=4.5, label="R32×4 plain residual")
    ax.plot(ps, mse_32_arg, "-s", color=C_GREEN, lw=1.8, ms=4.2, label="R32×4 + 1-bit argmax fb")
    ax.plot(ps, mse_56_plain, "--^", color=C_BLUE, lw=1.7, ms=4.2, label="R56 plain residual")
    ax.axhline(1.0, color=C_GRAY, ls=":", lw=1.2, label="Global 2-bit parity (1.0×)")
    ax.axvline(5.0, color=C_LGRAY, ls=":", lw=1.0)
    idx5 = next(i for i, p in enumerate(ps) if abs(p - 5.0) < 1e-6)
    ax.annotate(
        f"5% noise (R32×4):\nStill {mse_32_plain[idx5]:.2f}× better MSE...",
        xy=(5.0, mse_32_plain[idx5]), xytext=(23.0, 3.95),
        fontsize=7.3, color="#222222",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE),
    )
    ax.set_xlabel("Conditioning label perturbation (%)")
    ax.set_ylabel("Projected MSE Gain vs. Global (×)")
    ax.set_title("(a) Feature MSE Stays >1× Under Noise")
    ax.set_xlim(-2, 103)
    ax.set_ylim(0.75, 6.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.8)

    # Panel (b): Standardized Z-KL vs perturbation % (R32x4 vs R56 + 1-bit min-KL repair)
    ax = axes[1]
    z32_glob = [r["global_zkl"] * t2 for r in rows_32]
    z32_plain = [r["plain_residual_zkl"] * t2 for r in rows_32]
    z32_mkl = [r["fallback_minkl_zkl"] * t2 for r in rows_32]
    z56_glob = [r["global_zkl"] * t2 for r in rows_56]
    z56_plain = [r["plain_residual_zkl"] * t2 for r in rows_56]
    z56_mkl = [r["fallback_minkl_zkl"] * t2 for r in rows_56]

    ax.plot(ps, z32_plain, "-o", color=C_ORANGE, lw=2.1, ms=4.5, label="R32×4 plain residual (inverts @ 2%!)")
    ax.plot(ps, z32_glob, "--", color=C_ORANGE, lw=1.3, alpha=0.75, label="R32×4 global 2-bit")
    ax.plot(ps, z32_mkl, "-d", color=C_BLACK, lw=1.8, ms=4.2, label="R32×4 + 1-bit min-KL fb (+0.125 B)")
    ax.plot(ps, z56_plain, "-^", color=C_BLUE, lw=1.7, ms=4.2, label="R56 plain residual (never inverts)")
    ax.plot(ps, z56_glob, ":", color=C_BLUE, lw=1.3, alpha=0.80, label="R56 global 2-bit")
    ax.plot(ps, z56_mkl, "-s", color=C_GREEN, lw=1.5, ms=3.8, label="R56 + 1-bit min-KL fb")
    ax.axvline(5.0, color=C_LGRAY, ls=":", lw=1.0)
    ratio5 = z32_plain[idx5] / z32_glob[idx5]
    ax.annotate(
        f"...yet R32×4 Z-KL is {ratio5:.1f}× WORSE!\n1-bit min-KL repairs completely",
        xy=(5.0, z32_plain[idx5]), xytext=(26.0, 0.046),
        fontsize=6.9, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE),
    )
    ax.set_xlabel("Conditioning label perturbation (%)")
    ax.set_ylabel(r"Standardized Logit KL, $T^2\mathrm{KL}$ ($T=2$)")
    ax.set_title("(b) Predictive KL Failure & 1-Bit Repair")
    ax.set_xlim(-2, 103)
    ax.set_ylim(0.0, 0.095)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.4)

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
            ("resid_2bit_fb_minkl", "Resid + 1-bit min-KL fb", C_BLACK, "-d"),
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
        ax.set_ylim(2.2e-3, 1.15)
        q1_mkl = c_dict["resid_2bit_fb_minkl"]["val_zkl_quartiles_Q1_to_Q4"][0]
        q1_l = c_dict["resid_2bit_readout_L"]["val_zkl_quartiles_Q1_to_Q4"][0]
        q1_m = c_dict["mixed_bit_logit_pca_M"]["val_zkl_quartiles_Q1_to_Q4"][0]
        ax.annotate(
            f"{q1_m / q1_mkl:.1f}× lower than M\n{q1_l / q1_mkl:.1f}× lower than L",
            xy=(0.0, q1_mkl), xytext=(0.75, 0.0048),
            fontsize=7.1, fontweight="bold", color=C_BLACK,
            arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=1.1),
            bbox=dict(boxstyle="round,pad=0.22", fc="#F3F4F6", ec="#374151"),
        )
        ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.4)

    _save(fig, "fig3_label_reliability.png")


def _plot_sparse_and_prepca_pair(
    theory: dict[str, Any],
    spec: dict[str, Any],
    theory_key: str,
    spec_key: str,
    eq_k: int,
    ranks: list[int],
    label_prefix: str,
    filename: str,
) -> None:
    """Two-panel figure: (a) Contiguous-window flat-tail floor & class-residual sparse; (b) Low-rate Pre-PCA breakaway."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.85))
    fig.subplots_adjust(wspace=0.26)

    # --- Panel (a): Contiguous-Window Flat-Tail Floor & Conditioning Across Code Families ---
    ax = axes[0]
    d = theory["sparse_tail_and_codecs"][theory_key]
    sc = spec["contiguous_window_r2_and_index"][spec_key]
    codecs = sc["codecs_zkl_and_within_r2"]
    t2 = 4.0

    curve = d["sparse_curve"]
    ks_ora = [row["k"] for row in curve]
    y_ora = [row["oracle_zkl_tr"] * t2 for row in curve]
    ks_sp = [row["k"] for row in curve if "sparse_int8_tr" in row]
    y_sp = [row["sparse_int8_tr"]["z_kl_T2"] * t2 for row in curve if "sparse_int8_tr" in row]

    res_key = f"res_r{ranks[-1]}"
    glob_key = f"glob_r{ranks[-1]}"
    mix_key = f"mixed_r{ranks[-1]}"
    rsp_key = f"resid_sparse_k{eq_k}"

    z_glob = codecs[glob_key]["tr_zkl_t2"]
    z_res = codecs[res_key]["tr_zkl_t2"]
    z_mix = codecs[mix_key]["tr_zkl_t2"]
    z_rsp = codecs[rsp_key]["tr_zkl_t2"]
    k_cw = sc["contiguous_window_k_star_tr"]

    k_topk = d["oracle_crossover_k_res_tr"]
    k_cw_val = sc["contiguous_window_k_star_val"]
    ax.semilogy(ks_sp, y_sp, "-o", color=C_GRAY, lw=1.7, ms=3.5, label="Flat INT8 top-$k$ sparse")
    ax.semilogy(ks_ora, y_ora, "--", color="#222222", lw=1.5, label="Top-$k$ flat-tail oracle")
    ax.scatter([eq_k], [z_rsp], s=78, marker="*", color=C_PURPLE, edgecolor="black", linewidth=0.6, zorder=7,
               label=f"Class-resid sparse $k={eq_k}$ ({z_rsp:.4f})")
    ax.axhline(z_glob, color=C_BLUE, lw=1.6, ls="-.", label=f"Global 2-bit readout ({z_glob:.4f})")
    ax.axhline(z_res, color=C_ORANGE, lw=2.0, ls="-", label=f"Class-resid 2-bit readout ({z_res:.4f})")
    ax.axhline(z_mix, color=C_GREEN, lw=1.6, ls=":", label=f"Mixed-bit resid logit PCA ({z_mix:.4f})")

    ax.axvline(eq_k, color=C_LGRAY, ls=":", lw=1.0)
    ax.axvline(k_cw, color=C_ORANGE, ls="--", lw=1.15, alpha=0.85)
    ax.scatter([k_cw], [z_res], s=50, color=C_ORANGE, edgecolor="black", zorder=6)
    ax.annotate(
        f"Exact CW bound:\nTrain $k^*={k_cw}$ (top-$k$: {k_topk})\nHeld-out val $k^*={k_cw_val}$",
        xy=(k_cw, z_res), xytext=(56, z_res * (9.5 if spec_key == "r56_45k" else 13.0)),
        fontsize=7.0, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE),
    )
    ax.set_xlabel("Retained top-$k$ classes (out of $K=100$)")
    ax.set_ylabel(r"Standardized Logit KL, $T^2\mathrm{KL}$ ($T=2$, log scale)")
    ax.set_title(f"(a) {label_prefix}: Flat-Tail Floor & Conditioning")
    ax.set_xlim(0, 96)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8)

    # --- Panel (b): Low-Rate Pre-PCA Breakaway vs Bytes/img ---
    ax = axes[1]
    low_ranks = ranks[:-1]  # [8, 16, 32]
    b_glob = [codecs[f"glob_r{r}"]["bytes_per_img"] for r in low_ranks] + [codecs[glob_key]["bytes_per_img"]]
    z_glob_c = [codecs[f"glob_r{r}"]["tr_zkl_t2"] for r in low_ranks] + [z_glob]
    b_post = [codecs[f"post_pca_r{r}"]["bytes_per_img"] for r in low_ranks] + [codecs[res_key]["bytes_per_img"]]
    z_post_c = [codecs[f"post_pca_r{r}"]["tr_zkl_t2"] for r in low_ranks] + [z_res]
    b_pre = [codecs[f"pre_pca_r{r}"]["bytes_per_img"] for r in low_ranks] + [codecs[res_key]["bytes_per_img"]]
    z_pre_c = [codecs[f"pre_pca_r{r}"]["tr_zkl_t2"] for r in low_ranks] + [z_res]
    b_mix = [codecs[f"mixed_at_r{r}"]["bytes_per_img"] for r in low_ranks] + [codecs[mix_key]["bytes_per_img"]]
    z_mix_c = [codecs[f"mixed_at_r{r}"]["tr_zkl_t2"] for r in low_ranks] + [z_mix]

    ax.semilogy(b_glob, z_glob_c, "-^", color=C_BLUE, lw=1.8, ms=5.0, label="Global 2-bit readout")
    ax.semilogy(b_post, z_post_c, "--s", color=C_GOLD, lw=1.8, ms=4.8, label="Post-PCA class-residual")
    ax.semilogy(b_pre[:-1], z_pre_c[:-1], "-o", color=C_ORANGE, lw=2.2, ms=5.6, label="Pre-PCA class-residual (full-$d$ centroids)")
    ax.semilogy(b_mix, z_mix_c, ":d", color=C_GREEN, lw=1.7, ms=4.5, label="Mixed-bit residual logit PCA")
    # Honest centroid-only control line (0.12-0.25 B/img) so readers see centroid vs residual split!
    z_cent_only = codecs["centroid_only"]["tr_zkl_t2"]
    b_cent_only = codecs["centroid_only"]["bytes_per_img"]
    ax.axhline(z_cent_only, color=C_GRAY, ls="--", lw=1.25, alpha=0.85,
               label=f"Centroid-only control ({b_cent_only:.2f} B, {z_cent_only:.4f})")

    # Mark 7-bit nearest-centroid index at r=16 (label-free decoding with supervised dictionary)
    nci = sc["nearest_centroid_index_r16"]
    b_nci = codecs["pre_pca_r16"]["bytes_per_img"] + nci["index_overhead_bytes_per_img"]
    ax.scatter(
        [b_nci], [nci["label_free_index_tr_zkl"]], s=85, marker="*", color=C_BLACK, zorder=8,
        label=f"7-bit nearest-centroid idx @ $r=16$ ({nci['label_free_index_tr_zkl']:.4f})",
    )

    ratio16 = codecs["glob_r16"]["tr_zkl_t2"] / codecs["pre_pca_r16"]["tr_zkl_t2"]
    ax.annotate(
        f"$r=16$ ({codecs['pre_pca_r16']['bytes_per_img']:.1f} B/img):\nPre-PCA {ratio16:.1f}× lower Z-KL\nthan Global!",
        xy=(codecs["pre_pca_r16"]["bytes_per_img"], codecs["pre_pca_r16"]["tr_zkl_t2"]),
        xytext=(10.5 if spec_key == "r32x4_45k" else 5.5, codecs["pre_pca_r16"]["tr_zkl_t2"] * (0.09 if spec_key == "r32x4_45k" else 0.19)),
        fontsize=7.3, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.15),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE),
    )

    ax.set_xlabel("Total Offline Payload Budget (Bytes / image)")
    ax.set_ylabel(r"Training Standardized Logit KL, $T^2\mathrm{KL}$ (log)")
    ax.set_title(f"(b) {label_prefix}: Low-Rate Pre-PCA Breakaway ($r < K-1$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)

    _save(fig, filename)


def make_fig5_spectral_rd_and_student(spec: dict[str, Any], unified: dict[str, Any]) -> None:
    """Figure 5: (a) Spectral RD law on BGE & STL-10; (b) Student Accuracy vs Within-Class Cosine (Spearman=1.00!)."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.85))
    fig.subplots_adjust(wspace=0.27)

    # --- Panel (a): Zero-Parameter Spectral Rate-Distortion Law on BGE-large & STL-10 ---
    ax = axes[0]
    srd = spec["spectral_rate_distortion"]
    bits = [1, 2, 4, 8]
    x_pos = np.arange(len(bits))

    bge_keys = ["1bit_r256", "2bit_r128", "4bit_r64", "int8_r32"]
    bge_pred = [srd["bge_large_32B"]["configs"][k]["pred_sqrt_gamma"] for k in bge_keys]
    bge_obs = [srd["bge_large_32B"]["configs"][k]["obs_full_cos"] for k in bge_keys]

    stl_keys = ["1bit_r128", "2bit_r64", "4bit_r32", "int8_r16"]
    stl_pred = [srd["stl10_r56_16B"]["configs"][k]["pred_sqrt_gamma"] for k in stl_keys]
    stl_obs = [srd["stl10_r56_16B"]["configs"][k]["obs_full_cos"] for k in stl_keys]

    ax.plot(x_pos, bge_pred, "--", color=C_BLUE, lw=1.7, alpha=0.85, label=r"BGE-large 32 B: Pred $\sqrt{\eta_{\beta/b}(1-D_b)}$")
    ax.plot(x_pos, bge_obs, "o-", color=C_BLUE, lw=1.9, ms=6.0, markeredgecolor="black", markeredgewidth=0.5, label="BGE-large 32 B: Observed cosine")

    ax.plot(x_pos, stl_pred, "--", color=C_GREEN, lw=1.7, alpha=0.85, label=r"STL-10 R56 16 B: Pred $\sqrt{\eta_{\beta/b}(1-D_b)}$")
    ax.plot(x_pos, stl_obs, "s-", color=C_GREEN, lw=1.9, ms=5.8, markeredgecolor="black", markeredgewidth=0.5, label="STL-10 R56 16 B: Observed cosine")

    # Add unsupervised k-means K=64 Pre-PCA point (31.06 B/sent < 32.0 B/sent!) on BGE-large
    km64 = unified["bge_kmeans_prepca"]["k64_total32_r116"]
    ax.scatter([1], [km64["mean_cos"]], s=85, marker="*", color=C_ORANGE, edgecolor="black", linewidth=0.6, zorder=7,
               label=f"BGE $k$-means Pre-PCA ({km64['bytes_per_sent']:.1f} B: {km64['mean_cos']:.4f})")

    ax.annotate(
        f"Non-monotone peak @ 2-bit\nPred {bge_pred[1]:.4f} vs Obs {bge_obs[1]:.4f}",
        xy=(1, bge_obs[1]), xytext=(1.55, 0.875),
        fontsize=7.1, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.05),
        bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=C_BLUE),
    )
    ax.annotate(
        "Collapse-bounded plateau\n($\\eta_{16}=0.964$, err $\\leq 0.002$)",
        xy=(2, stl_obs[2]), xytext=(0.15, 0.955),
        fontsize=7.1, color="#14532D",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec=C_GREEN),
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1-bit\n(max rank)", "2-bit\n(balanced)", "4-bit", "INT8\n(min rank)"])
    ax.set_ylabel("Full-Space Reconstructed Feature Cosine")
    ax.set_title("(a) Spectral RD Law & Unsupervised Conditioning")
    ax.set_ylim(0.57, 1.035)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.1)

    # --- Panel (b): Student Accuracy vs EXACT Within-Class Cosine (Zero Invented Coordinates!) ---
    ax = axes[1]
    audit = unified["r56_student_predictor_audit"]
    ac = audit["codecs"]
    corrs = audit["correlations"]

    # Prefer 3-seed 50k confirmatory JSON (fixing methods/final_mean schema!) if completed
    conf_path = "artifacts/summary_icml_resnet56_resnet20_confirm.json"
    lf_path = "artifacts/summary_leakfree45k_resnet56_crd240.json"
    use_conf = False
    c_methods: dict[str, Any] = {}
    if os.path.exists(conf_path):
        c_methods = json.load(open(conf_path)).get("methods", {})
        if all(k in c_methods and int(c_methods[k].get("n_seeds", 0)) >= 3 for k in ("ce", "res_unified", "glob_unified", "mixed_bit_logits", "glob_readout", "res_readout", "fp16_logits_oracle")):
            use_conf = True

    if use_conf:
        def _acc(k: str) -> float:
            return float(c_methods[k]["final_mean"])

        ce_acc = _acc("ce")
        ro_pts = [
            ("G_L", ac["glob_r60"]["wc_cos"], _acc("glob_readout"), C_BLUE, "o", (-26, -4)),
            ("L", ac["res_r60"]["wc_cos"], _acc("res_readout"), C_ORANGE, "o", (7, -4)),
            ("M", ac["mixed_bit"]["wc_cos"], _acc("mixed_bit_logits"), C_GREEN, "s", (7, -3)),
            ("FP16", ac["fp16_oracle"]["wc_cos"], _acc("fp16_logits_oracle"), C_BLACK, "D", (7, -3)),
        ]
        uni_pts = [
            ("G_uni", ac["glob_r60"]["wc_cos"], _acc("glob_unified"), C_BLUE, "^", (-40, 1)),
            ("U (F+L)", ac["res_r60"]["wc_cos"], _acc("res_unified"), C_ORANGE, "*", (-48, 4)),
            ("M+Rel", ac["mixed_bit"]["wc_cos"], _acc("mixed_rel"), C_GREEN, "^", (7, -3)),
        ]
        ctrl_pts = []
        if "ctrl_centroid" in c_methods:
            ctrl_pts.append(("Centroid", ac["centroid_only"]["wc_cos"], _acc("ctrl_centroid"), C_ORANGE, "o", (8, -4)))
        if "ctrl_shuf_resid" in c_methods:
            ctrl_pts.append(("Shuffled", ac["shuffled_resid"]["wc_cos"], _acc("ctrl_shuf_resid"), C_PURPLE, "s", (8, 4)))
        title_b = "(b) R56→R20 (50k, 3-Seed): Accuracy vs. Within-Class Cos"
    else:
        lf = json.load(open(lf_path))["candidates"]

        def _s42(k: str) -> float:
            return float(lf[k]["per_seed_val_last"][0])

        ce_acc = _s42("lf_r20_ce")
        ro_pts = [
            ("Flat Sparse-6", ac["flat_sparse_6"]["wc_cos"], ac["flat_sparse_6"]["val_last_s42"], C_GRAY, "s", (7, -3)),
            ("G_L", ac["glob_r60"]["wc_cos"], ac["glob_r60"]["val_last_s42"], C_BLUE, "o", (-26, -4)),
            ("L", ac["res_r60"]["wc_cos"], ac["res_r60"]["val_last_s42"], C_ORANGE, "o", (7, -4)),
            ("M", ac["mixed_bit"]["wc_cos"], ac["mixed_bit"]["val_last_s42"], C_GREEN, "s", (7, -3)),
            ("FP16", ac["fp16_oracle"]["wc_cos"], ac["fp16_oracle"]["val_last_s42"], C_BLACK, "D", (7, -3)),
        ]
        uni_pts = [
            ("G_uni", ac["glob_r60"]["wc_cos"], _s42("p0_r20_glob_r60_uni"), C_BLUE, "^", (-40, 1)),
            ("U (F+L)", ac["res_r60"]["wc_cos"], _s42("lf_r20_uni_dual_zkd"), C_ORANGE, "*", (-48, 4)),
            ("M+Rel", ac["mixed_bit"]["wc_cos"], _s42("p0_r20_mixed_rel_zkd"), C_GREEN, "^", (7, -3)),
        ]
        ctrl_pts = [
            ("Centroid", ac["centroid_only"]["wc_cos"], ac["centroid_only"]["val_last_s42"], C_ORANGE, "o", (8, -11)),
            ("Class-Mean", ac["class_mean"]["wc_cos"], ac["class_mean"]["val_last_s42"], C_GOLD, "v", (8, -3)),
            ("Shuffled", ac["shuffled_resid"]["wc_cos"], ac["shuffled_resid"]["val_last_s42"], C_PURPLE, "s", (8, 5)),
        ]
        title_b = "(b) R56→R20 (45k, s=42): Within-Class Cos Predicts Acc"

    # Linear fit through all 8 exact logit-only codecs/controls (demonstrating Spearman=1.00, r=0.976!)
    xs_fit = [ac[k]["wc_cos"] for k in ("centroid_only", "class_mean", "shuffled_resid", "flat_sparse_6", "glob_r60", "res_r60", "mixed_bit", "fp16_oracle")]
    ys_fit = [ac[k]["val_last_s42"] for k in ("centroid_only", "class_mean", "shuffled_resid", "flat_sparse_6", "glob_r60", "res_r60", "mixed_bit", "fp16_oracle")]
    if not use_conf:
        slope, intercept = np.polyfit(xs_fit, ys_fit, 1)
        xg = np.linspace(0.0, 1.0, 50)
        ax.plot(xg, slope * xg + intercept, ":", color=C_LGRAY, lw=1.3, zorder=2)

    ax.axhline(ce_acc, color=C_GRAY, ls="--", lw=1.2, label=f"Plain CE ({ce_acc:.2f}%)")
    for lbl, x, y, col, mk, (dx, dy) in ro_pts:
        ax.scatter([x], [y], s=50, marker=mk, color=col, edgecolor="black", linewidth=0.6, zorder=6)
        ax.annotate(lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color="#111111")
    for lbl, x, y, col, mk, (dx, dy) in uni_pts:
        ax.scatter([x], [y], s=90 if mk == "*" else 54, marker=mk, color=col, edgecolor="black", linewidth=0.6, zorder=7)
        ax.annotate(lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#111111")
    for lbl, x, y, col, mk, (dx, dy) in ctrl_pts:
        ax.scatter([x], [y], s=56, marker=mk, facecolor="white", edgecolor=col, linewidth=1.6, zorder=6)
        ax.annotate(lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=col)

    ax.scatter([], [], s=45, marker="o", color=C_GRAY, edgecolor="black", label="Logits-only consumer")
    ax.scatter([], [], s=48, marker="^", color=C_GRAY, edgecolor="black", label="+ Feature/rel consumer")
    if ctrl_pts:
        ax.scatter([], [], s=48, marker="o", facecolor="white", edgecolor=C_ORANGE, lw=1.5, label="Instance-destroyed control")

    ax.text(
        0.04, 0.96,
        f"Logit codecs (N=8):\nWC-Cos: $\\rho_s={corrs['wc_cos']['spearman']:.2f}, r={corrs['wc_cos']['pearson']:.3f}$\n"
        f"Total Z-KL: $\\rho_s={corrs['neg_zkl']['spearman']:.2f}, r={corrs['neg_zkl']['pearson']:.3f}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE, alpha=0.95),
    )
    ax.set_xlim(-0.05, 1.15)
    ax.set_ylim(66.5, 71.35)
    ax.set_xlabel("Within-Class Standardized Logit Cosine (WC-Cos)")
    ax.set_ylabel("Student Final-Epoch Top-1 Accuracy (%)")
    ax.set_title(title_b)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.4)

    _save(fig, "fig5_spectral_rd_and_student.png")


def make_fig_phase_and_prepca_decomp(unified: dict[str, Any]) -> None:
    """New 2-panel causal figure: (a) 2D Causal Phase Diagram (alpha x pi); (b) Pre-PCA Theorem Decomposition."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.65))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): 2D Causal Phase Diagram (fixed residuals u0, varying centroid alpha & noise pi)
    ax = axes[0]
    pd = unified["causal_2d_phase_diagram"]
    alphas = pd["alphas"]
    pis = pd["pis"]
    mat = np.array([[row["kl_ratio_res_over_glob"][str(p)] for p in pis] for row in pd["grid"]], dtype=float)
    # Diverging log2 colormap centered at 1.0x (0.0 in log2): blue = residual wins, orange/red = INVERSION!
    log_mat = np.log2(mat)
    im = ax.imshow(log_mat, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(pis)))
    ax.set_xticklabels([f"{int(p * 100)}%" for p in pis])
    ax.set_yticks(np.arange(len(alphas)))
    ax.set_yticklabels([f"{a:.2f} ($\\rho$={r['rho']:.2f})" for a, r in zip(alphas, pd["grid"])])
    for i in range(len(alphas)):
        for j in range(len(pis)):
            val = mat[i, j]
            txt_col = "white" if abs(log_mat[i, j]) > 1.05 else "#111111"
            ax.text(j, i, f"{val:.2f}×", ha="center", va="center", fontsize=7.0,
                    fontweight="bold" if val > 1.0 else "normal", color=txt_col)
    # Overlay exact 1.0x phase-inversion contour!
    ax.contour(log_mat, levels=[0.0], colors=["#111111"], linewidths=1.8, linestyles="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"$\log_2(\mathrm{Z\text{-}KL}_{\mathrm{Res}} / \mathrm{Z\text{-}KL}_{\mathrm{Glob}})$", fontsize=7.6)
    ax.set_xlabel("Conditioning Label Corruption $\\pi$")
    ax.set_ylabel(r"Centroid Scale $\alpha$ (Fixed Residuals $u_0$)")
    ax.set_title("(a) Causal Collapse $\\times$ Noise Phase Diagram")
    ax.grid(False)

    # Panel (b): Pre-PCA Advantage Theorem Decomposition (OmitCent vs SubspRe across ranks on R32x4)
    ax = axes[1]
    rows = unified["prepca_decomposition_and_two_basis"]["r32x4_45k"]["ranks"]
    rs = [r["r"] for r in rows]
    x_pos = np.arange(len(rs))
    omit_c = [r["omit_centroid_energy"] for r in rows]
    sub_re = [r["subspace_reallocation"] for r in rows]
    ax.bar(x_pos, omit_c, width=0.56, color=C_ORANGE, edgecolor="black", linewidth=0.5, label=r"Omitted centroid energy $\mathrm{tr}[(I-P_T)\Sigma_B]$")
    ax.bar(x_pos, sub_re, width=0.56, bottom=omit_c, color=C_BLUE, edgecolor="black", linewidth=0.5, label=r"Residual subspace realloc. $\mathrm{tr}[(P_W-P_T)\Sigma_W]$")
    for idx_r, (oc, sr) in enumerate(zip(omit_c, sub_re)):
        tot = oc + sr
        if tot > 0.01:
            ax.text(idx_r, tot + 0.014, f"{tot:.3f}\n({100.0 * oc / tot:.1f}% cent)", ha="center", va="bottom", fontsize=6.7, color="#111111")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"$r={r}$" for r in rs])
    ax.set_ylabel(r"Unquantized Truncation Reduction $E_{\mathrm{Post}} - E_{\mathrm{Pre}}$")
    ax.set_title("(b) Exact Pre-PCA Theorem Decomposition (R32×4)")
    ax.set_ylim(0.0, 0.72)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)

    _save(fig, "fig_phase_and_prepca_decomp.png")


def make_fig_architecture() -> None:
    """Appendix Figure: Clean two-tier codec (incl. Pre-PCA + min-KL) & dual-consumer pipeline."""
    _set_icml_style()
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F5F7FA", ec="#334155", tc="#111827", bold=False, fs=8.2, lw=1.1):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc)

    def arrow(x1, y1, x2, y2, col="#334155"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=col, lw=1.25))

    ax.text(2.45, 4.45, "PHASE 1: OFFLINE ENCODING (Teacher Discarded)", ha="center",
            fontsize=8.3, fontweight="bold", color=C_BLUE)
    ax.text(6.18, 4.45, "COMPACT ARTIFACT", ha="center", fontsize=8.3, fontweight="bold", color=C_ORANGE)
    ax.text(9.75, 4.45, "PHASE 2: ZERO-TEACHER TRAINING", ha="center", fontsize=8.3, fontweight="bold", color=C_GREEN)

    ax.plot([4.95, 4.95], [0.25, 4.25], ls="--", lw=0.9, color=C_LGRAY)
    ax.plot([7.40, 7.40], [0.25, 4.25], ls="--", lw=0.9, color=C_LGRAY)

    box(0.20, 2.15, 1.55, 1.10, "Frozen Teacher\n$f_i \\in \\mathbb{R}^d$\n(opt. $W_T, y_i$)", fc="#EBF5FB", ec=C_BLUE, bold=True)
    box(2.05, 2.25, 1.30, 0.90, "Center & Norm\nPCA $\\rightarrow$ Haar\n(or Pre-PCA)", fc="#F8FAFC", ec="#475569")
    arrow(1.78, 2.70, 2.02, 2.70)

    box(3.55, 3.20, 1.25, 0.82, "Tier I (Headless)\nGlobal 2-bit\n$Q_2(h_i/\\sigma_G)$", fc="#EFF6FF", ec=C_BLUE, fs=7.7)
    arrow(3.38, 2.95, 3.53, 3.55)

    box(3.55, 1.30, 1.25, 1.05, "Tier II (Labeled)\nClass Residual\n$v_i = h_i - \\tilde{\\mu}_{y_i}$\n+ 1-bit min-KL fb", fc="#FFF7ED", ec=C_ORANGE, fs=7.6)
    arrow(3.38, 2.45, 3.53, 1.85)

    box(5.15, 2.65, 2.05, 1.15, "Packed 2-Bit Rows\n$N \\lceil r/4 \\rceil$ bytes + $\\sigma_R$\n+ 1-bit min-KL mask:\n$0.125$ B/row + $\\sigma_G$", fc="#FEF3C7", ec=C_ORANGE, bold=True, fs=7.8)
    box(5.15, 1.10, 2.05, 1.20, "Shared INT8 Tables\nCentroids $\\tilde{\\mu}_c$ (+ Pre-PCA $R_u$)\nReadout $\\tilde{A}$ & mean $\\tilde{b}$\n(0.12–0.5 B/row amortized)", fc="#FFEDD5", ec=C_ORANGE, fs=7.5)
    arrow(4.83, 3.55, 5.12, 3.35, C_BLUE)
    arrow(4.83, 1.85, 5.12, 3.05, C_ORANGE)
    arrow(4.83, 1.65, 5.12, 1.65, C_ORANGE)

    box(7.65, 2.25, 1.45, 0.90, "On-the-Fly\nMinibatch Decode\n$\\hat{h}_i$ (and $\\hat{\\ell}_i$)", fc="#ECFDF5", ec=C_GREEN, bold=True, fs=7.9)
    arrow(7.23, 3.15, 7.62, 2.85, C_ORANGE)
    arrow(7.23, 1.75, 7.62, 2.50, C_ORANGE)

    box(9.45, 3.25, 2.35, 0.78, "Mode F (Feature Dual)\nExact orth. $P_\\theta$ cosine + Gram\n(Headless NLP & Vision)", fc="#ECFDF5", ec=C_GREEN, fs=7.6)
    box(9.45, 2.20, 2.35, 0.78, "Mode L (Readout Only)\n$\\hat{\\ell}_i = \\tilde{A}\\hat{h}_i + \\tilde{b} \\rightarrow$ Z-KD\n(Plain CE speed: 2.1× faster)", fc="#F0FDF4", ec=C_GREEN, fs=7.6)
    box(9.45, 1.15, 2.35, 0.82, "Mode U (Unified F+L)\nSingle cache supplies BOTH\nfeature geometry + all-$K$ logits", fc="#DCFCE7", ec=C_GREEN, bold=True, fs=7.6)
    arrow(9.13, 2.90, 9.42, 3.60, C_GREEN)
    arrow(9.13, 2.70, 9.42, 2.60, C_GREEN)
    arrow(9.13, 2.50, 9.42, 1.60, C_GREEN)

    ledger = (
        "Payloads:  C100 R56 (r=60): 15.25 B/img (745 KiB)  |  "
        "C100 R32×4 (r=124): 31.51 B/img (1.50 MiB)  |  "
        "BGE-large NLP (r=128): 32.0 B/sent (1.53 MiB)  |  "
        "ImageNet-1K Pre-PCA (+fb): 32.6 B/crop (39.8 MiB)"
    )
    ax.text(6.0, 0.42, ledger, ha="center", va="center", fontsize=7.2, color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#CBD5E1"))

    _save(fig, "fig_architecture.png")


def make_fig_epoch_trajectories(longit: dict[str, Any]) -> None:
    """Appendix Figure: Full 23-checkpoint NC1 plunge and dynamical Prop. 1 gain trajectories."""
    _set_icml_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65))
    fig.subplots_adjust(wspace=0.28)

    meta = [
        ("cifar100_r56", "CIFAR-100 R56 (200 ep, r=60)", 200.0, C_BLUE, "o"),
        ("stl10_r56", "STL-10 R56 (150 ep, r=60)", 150.0, C_GREEN, "^"),
        ("cifar100_r32x4", "CIFAR-100 R32×4 (120 ep, r=124)", 120.0, C_ORANGE, "s"),
    ]

    ax = axes[0]
    for key, lbl, max_ep, col, mk in meta:
        rows = longit[key]
        xs = [100.0 * r["epoch"] / max_ep for r in rows]
        nc1 = [r["nc1_pinv"] for r in rows]
        ax.semilogy(xs, nc1, f"-{mk}", color=col, lw=1.9, ms=4.8, label=lbl)
    ax.axvspan(75.0, 102.0, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.text(88.5, 180.0, "Terminal\nPhase (TPT)", ha="center", va="top", fontsize=7.4, color=C_GRAY, fontweight="bold")
    ax.set_xlabel("Teacher Training Progress (% of Epochs)")
    ax.set_ylabel(r"Within-Class Collapse $\mathrm{NC}_1$")
    ax.set_title("(a) $\\mathrm{NC}_1$ Trajectory During Teacher Training")
    ax.set_xlim(-2, 103)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.1)

    ax = axes[1]
    for key, lbl, max_ep, col, mk in meta:
        rows = longit[key]
        xs = [100.0 * r["epoch"] / max_ep for r in rows]
        obs = [r["obs_gain_proj"] for r in rows]
        pred = [r["pred_gain_proj"] for r in rows]
        ax.plot(xs, obs, mk, color=col, ms=5.6, markeredgecolor="black", markeredgewidth=0.5, zorder=5, label=f"{lbl} (Obs)")
        ax.plot(xs, pred, "--", color=col, lw=1.6, alpha=0.9, zorder=4)
    ax.plot([], [], "--", color="#222222", lw=1.6, label="Zero-param Prop. 1 prediction")
    ax.axvspan(75.0, 102.0, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.set_xlabel("Teacher Training Progress (% of Epochs)")
    ax.set_ylabel("Projected 2-Bit MSE Gain vs. Global (×)")
    ax.set_title("(b) Predicted vs. Observed Gain Across Epochs")
    ax.set_xlim(-2, 103)
    ax.set_ylim(1.1, 5.7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)

    _save(fig, "fig_epoch_trajectories.png")


def main() -> None:
    with open("artifacts/summary_theory_verification.json") as f:
        theory = json.load(f)
    with open("artifacts/summary_longitudinal_nc1.json") as f:
        longit = json.load(f)
    with open("artifacts/summary_icml_spectral_and_cert.json") as f:
        spec = json.load(f)
    with open("artifacts/summary_icml_unified_metrics.json") as f:
        unified = json.load(f)
    mech = None
    if os.path.exists("artifacts/summary_icml_mechanistic_cpu.json"):
        with open("artifacts/summary_icml_mechanistic_cpu.json") as f:
            mech = json.load(f)

    # Main figures
    make_fig1_mechanism(theory)
    make_fig2_longitudinal_law(longit, theory)
    make_fig3_label_reliability(theory, mech)
    _plot_sparse_and_prepca_pair(
        theory, spec, "r32x4_45k_r124", "r32x4_45k", eq_k=14, ranks=[8, 16, 32, 124],
        label_prefix="R32×4", filename="fig4_sparse_and_prepca.png",
    )
    make_fig5_spectral_rd_and_student(spec, unified)
    make_fig_phase_and_prepca_decomp(unified)

    # Appendix figures
    make_fig_architecture()
    make_fig_epoch_trajectories(longit)
    _plot_sparse_and_prepca_pair(
        theory, spec, "r56_45k_r60", "r56_45k", eq_k=6, ranks=[8, 16, 32, 60],
        label_prefix="R56", filename="fig_sparse_r56.png",
    )


if __name__ == "__main__":
    main()
