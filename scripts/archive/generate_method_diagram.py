"""Generate a publication-grade schematic overview figure of SimHash-CSD with Bussgang-Procrustes Recovery.

Outputs:
    results/fig_method_overview.png
    paper/fig_method_overview.png
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#EFF6FF",
    edgecolor: str = "#1D4ED8",
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    lw: float = 1.5,
    title_size: float = 8.9,
    sub_size: float = 7.3,
    radius: float = 0.08,
) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * 0.69, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.29, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=4, linespacing=1.34)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.5,
    style: str = "-|>",
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=4,
    )
    ax.add_patch(arr)


def plot_method_overview(out_paths: list[str]) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
    })

    fig, ax = plt.subplots(figsize=(11.6, 5.2), dpi=300)
    ax.set_xlim(0.0, 11.6)
    ax.set_ylim(0.0, 5.2)
    ax.axis("off")

    # ========================================================================
    # PHASE 1 CONTAINER (Top Band): One-Time Offline Sketching
    # ========================================================================
    p1_bg = FancyBboxPatch(
        (0.15, 3.22), 11.30, 1.82,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p1_bg)
    ax.text(
        0.35, 4.84,
        "PHASE 1: One-Time Offline Sketching (Executed Once; Teacher T and Projection R Discarded)",
        fontsize=9.3, fontweight="bold", color="#1E3A8A", va="center", zorder=4,
    )

    _box(ax, 0.35, 3.44, 1.95, 1.12,
         "Frozen Teacher $T$",
         "Any arch / $C_T$, no logits\n(ResNet, ViT, 335M BGE-large)",
         facecolor="#FFF7ED", edgecolor="#EA580C", title_color="#9A3412")

    _box(ax, 2.70, 3.44, 2.08, 1.12,
         "Multi-View & Centering",
         "$\\tilde{f}_T = (\\bar{f}_T - \\mu_T) / \\|\\cdot\\|_2$\nRemoves ReLU cone anisotropy",
         facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E40AF")

    _box(ax, 5.18, 3.44, 2.55, 1.12,
         "Orthogonal 1-Bit SimHash",
         "$b_i = \\mathrm{sign}(\\tilde{f}_T(x_i)\\mathbf{R}) \\in \\{-1,+1\\}^r$\nQR-Orth (or PCA+RandOrth if $r<C_T$)",
         facecolor="#ECFDF5", edgecolor="#059669", title_color="#065F46")

    _box(ax, 8.15, 3.44, 3.10, 1.12,
         "Bit-Packed Sketch Table",
         "8 B/img at $r=64$ (390.6 KB CIFAR-100)\n16-32 B/sent at $r=128$-$256$ (0.78-1.53 MB NLP)",
         facecolor="#DBEAFE", edgecolor="#1D4ED8", title_color="#1E3A8A", lw=2.0, sub_size=7.0)

    _arrow(ax, 2.32, 4.00, 2.68, 4.00, color="#475569")
    _arrow(ax, 4.80, 4.00, 5.16, 4.00, color="#475569")
    _arrow(ax, 7.75, 4.00, 8.13, 4.00, color="#059669", lw=1.8)

    # ========================================================================
    # DECOUPLING BARRIER (Middle Dashed Line)
    # ========================================================================
    ax.plot([0.15, 8.10], [2.95, 2.95], linestyle="--", linewidth=1.3, color="#DC2626", zorder=2)
    ax.text(
        4.12, 2.95,
        "  Teacher $T$ & Projection $\\mathbf{R}$ DISCARDED (0 online teacher forwards, 0 teacher VRAM)  ",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.0),
        zorder=5,
    )

    # Vertical handoff arrow from Sketch Table into Phase 2 right side
    _arrow(ax, 9.70, 3.42, 9.70, 2.42, color="#1D4ED8", lw=2.2)
    ax.text(
        9.84, 2.95,
        "Only 1-bit table\nloaded to RAM",
        ha="left", va="center", fontsize=7.6, fontweight="bold", color="#1E40AF", zorder=5,
    )

    # ========================================================================
    # PHASE 2 CONTAINER (Bottom Band): Dual-Geometry Teacher-Free Training
    # ========================================================================
    p2_bg = FancyBboxPatch(
        (0.15, 0.14), 11.30, 2.58,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p2_bg)
    ax.text(
        0.35, 2.53,
        "PHASE 2: Dual-Geometry Teacher-Free Student Training (Any $C_S \\neq C_T$, 0 Extra Inference Params, 1.8x-7.5x Faster)",
        fontsize=9.1, fontweight="bold", color="#065F46", va="center", zorder=4,
    )

    # Student backbone on left
    _box(ax, 0.35, 0.72, 1.95, 1.38,
         "Student $S(x)$",
         "Arbitrary $C_S$ (ResNet,\nVGG-8, MobileNetV2,\nBERT-mini)\nEMA-centered $\\tilde{f}_S$",
         facecolor="#F0FDF4", edgecolor="#16A34A", title_color="#166534")

    # Top branch: Relational Charikar Gram matching
    _box(ax, 2.75, 1.38, 2.45, 0.94,
         "Branch A: Relational Gram",
         "$\\mathbf{G}_S = \\tilde{\\mathbf{F}}_S\\tilde{\\mathbf{F}}_S^\\top \\leftrightarrow \\hat{\\mathbf{G}}_T$\nKL + off-diag MSE ($\\mathcal{L}_{\\mathrm{rel}}$)",
         facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E40AF")

    # Bottom branch: Bussgang-Procrustes 1-bit recovery (training-only!)
    _box(ax, 2.75, 0.28, 2.45, 0.94,
         "Branch B: Bussgang-Procrustes",
         "Training-only $\\mathbf{W} \\in \\mathbb{R}^{C_S\\times r}$ (discarded)\n$1 - \\cos(\\tilde{f}_S\\mathbf{W}, b_i)$ (or $\\alpha^*$-MSE) $+ \\gamma\\mathcal{R}_{\\mathrm{Stiefel}}(\\mathbf{W})$",
         facecolor="#F5F3FF", edgecolor="#7C3AED", title_color="#5B21B6", sub_size=6.6)

    # Joint objective box
    _box(ax, 5.65, 0.72, 2.30, 1.38,
         "Dual Objective",
         "$\\mathcal{L} = \\mathrm{CE} + \\lambda_{\\mathrm{rel}}(t)\\,\\mathcal{L}_{\\mathrm{rel}}$\n$+\\,\\lambda_{\\mathrm{BP}}(t)\\,\\mathcal{L}_{\\mathrm{BP}}$\n(0 extra bytes, 0 test params)",
         facecolor="#FEF3C7", edgecolor="#D97706", title_color="#92400E", lw=1.8, sub_size=7.4)

    # Batch 1-bit sign unpacker & Charikar estimator on right
    _box(ax, 8.38, 1.38, 2.87, 0.94,
         "Charikar Estimator $\\hat{\\mathbf{G}}_T$",
         "Unpack batch $\\mathbf{B}\\in\\{-1,+1\\}^{B\\times r}$\n$\\hat{\\mathbf{G}}_T(i,j)=\\sin(\\frac{\\pi}{2}\\frac{b_i^\\top b_j}{r})$",
         facecolor="#DBEAFE", edgecolor="#1D4ED8", title_color="#1E3A8A")

    _box(ax, 8.38, 0.28, 2.87, 0.94,
         "Normalized 1-Bit Targets",
         "$\\tilde{b}_i = b_i / \\sqrt{r}$ (exact same table)\nRecovers continuous $\\tilde{f}_T\\mathbf{R}$ ($\\cos=0.984$)",
         facecolor="#EDE9FE", edgecolor="#7C3AED", title_color="#5B21B6", sub_size=7.1)

    # Arrows connecting Phase 2
    _arrow(ax, 2.32, 1.62, 2.73, 1.82, color="#2563EB", lw=1.5)
    _arrow(ax, 2.32, 1.12, 2.73, 0.78, color="#7C3AED", lw=1.5)
    _arrow(ax, 5.22, 1.82, 5.63, 1.60, color="#D97706", lw=1.6)
    _arrow(ax, 5.22, 0.78, 5.63, 1.15, color="#D97706", lw=1.6)
    _arrow(ax, 8.36, 1.85, 7.97, 1.60, color="#1D4ED8", lw=1.6)
    _arrow(ax, 8.36, 0.75, 7.97, 1.15, color="#7C3AED", lw=1.6)
    # Connect top right box down to bottom right box (same unpacked signs)
    _arrow(ax, 9.70, 1.36, 9.70, 1.24, color="#7C3AED", lw=1.6)

    plt.tight_layout(pad=0.2)
    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    plot_method_overview([
        "results/fig_method_overview.png",
        "paper/fig_method_overview.png",
    ])
