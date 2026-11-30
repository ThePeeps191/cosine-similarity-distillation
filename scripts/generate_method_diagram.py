"""Generate a publication-grade schematic overview figure of SimHash-CSD.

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
    title_size: float = 9.2,
    sub_size: float = 7.6,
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
        ax.text(cx, y + h * 0.67, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.29, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=4, linespacing=1.38)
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

    fig, ax = plt.subplots(figsize=(11.2, 4.4), dpi=300)
    ax.set_xlim(0.0, 11.2)
    ax.set_ylim(0.0, 4.4)
    ax.axis("off")

    # ========================================================================
    # PHASE 1 CONTAINER (Top Band): One-Time Offline Sketching
    # ========================================================================
    p1_bg = FancyBboxPatch(
        (0.15, 2.38), 10.90, 1.84,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p1_bg)
    ax.text(
        0.35, 4.02,
        "PHASE 1: One-Time Offline Sketching  (Run Once — Teacher & R Permanently Discarded)",
        fontsize=9.4, fontweight="bold", color="#1E3A8A", va="center", zorder=4,
    )

    # Phase 1 boxes
    _box(ax, 0.35, 2.62, 1.85, 1.12,
         "Frozen Teacher $T$",
         "Any arch / $C_T$, no logits\n(e.g., ResNet-56, R32×4, ViT)",
         facecolor="#FFF7ED", edgecolor="#EA580C", title_color="#9A3412")

    _box(ax, 2.60, 2.62, 2.00, 1.12,
         "Multi-View & Centering",
         "$\\tilde{f}_T = (\\bar{f}_T - \\mu_T) / \\|\\cdot\\|_2$\nRemoves ReLU cone anisotropy",
         facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E40AF")

    _box(ax, 5.00, 2.62, 2.30, 1.12,
         "QR-Orthogonal 1-Bit SimHash",
         "$b_i = \\mathrm{sign}(\\tilde{f}_T(x_i)\\mathbf{R}) \\in \\{-1,+1\\}^r$\n4-byte PRNG seed; $-22.5\\%$ MAE",
         facecolor="#ECFDF5", edgecolor="#059669", title_color="#065F46")

    _box(ax, 7.75, 2.62, 3.10, 1.12,
         "Bit-Packed Sketch Table",
         "8 B/image at $r=64$  (390.6 KB CIFAR-100)\n8.6×–85.5× smaller than teacher",
         facecolor="#DBEAFE", edgecolor="#1D4ED8", title_color="#1E3A8A", lw=2.0)

    _arrow(ax, 2.22, 3.18, 2.58, 3.18, color="#475569")
    _arrow(ax, 4.62, 3.18, 4.98, 3.18, color="#475569")
    _arrow(ax, 7.32, 3.18, 7.73, 3.18, color="#059669", lw=1.8)

    # ========================================================================
    # DECOUPLING BARRIER (Middle Dashed Line)
    # ========================================================================
    ax.plot([0.15, 7.55], [2.14, 2.14], linestyle="--", linewidth=1.3, color="#DC2626", zorder=2)
    ax.text(
        3.85, 2.14,
        "  Teacher $T$ & Projection $\\mathbf{R}$ DISCARDED (0 online teacher forwards, 0 teacher VRAM)  ",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.0),
        zorder=5,
    )

    # Vertical handoff arrow from Sketch Table directly into Charikar Estimator
    _arrow(ax, 9.41, 2.60, 9.41, 1.50, color="#1D4ED8", lw=2.2)
    ax.text(
        9.56, 2.14,
        "Only 8 B/img\nloaded to RAM",
        ha="left", va="center", fontsize=7.6, fontweight="bold", color="#1E40AF", zorder=5,
    )

    # ========================================================================
    # PHASE 2 CONTAINER (Bottom Band): Teacher-Free Relational Student Training
    # ========================================================================
    p2_bg = FancyBboxPatch(
        (0.15, 0.16), 10.90, 1.76,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1,
    )
    ax.add_patch(p2_bg)
    ax.text(
        0.35, 1.73,
        "PHASE 2: Teacher-Free Relational Student Training  (Any $C_S \\neq C_T$, 0 Extra Params, 1.8×–6.6× Faster)",
        fontsize=9.4, fontweight="bold", color="#065F46", va="center", zorder=4,
    )

    # Phase 2 boxes
    _box(ax, 0.35, 0.36, 1.85, 1.12,
         "Student $S(x)$",
         "Arbitrary $C_S$ (ResNet,\nVGG-8, MobileNetV2)",
         facecolor="#F0FDF4", edgecolor="#16A34A", title_color="#166534")

    _box(ax, 2.58, 0.36, 2.02, 1.12,
         "Student Gram $\\mathbf{G}_S$",
         "EMA-centered unit feats\n$\\mathbf{G}_S = \\tilde{\\mathbf{F}}_S\\tilde{\\mathbf{F}}_S^\\top \\in [-1,1]^{B\\times B}$",
         facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E40AF")

    _box(ax, 5.02, 0.36, 2.55, 1.12,
         "Relational Loss $\\mathcal{L}_{\\mathrm{SimHash\\text{-}CSD}}$",
         "$\\mathrm{CE} + \\lambda(t)\\,(\\tau\\,\\mathrm{KL}(\\sigma(\\hat{\\mathbf{G}}_T/\\tau)\\|\\sigma(\\mathbf{G}_S/\\tau))$\n$+\\,\\mathrm{MSE}(\\mathbf{G}_S^{\\mathrm{off}}, \\hat{\\mathbf{G}}_T^{\\mathrm{off}}))$",
         facecolor="#FEF3C7", edgecolor="#D97706", title_color="#92400E", lw=1.8, sub_size=7.4)

    _box(ax, 7.98, 0.36, 2.87, 1.12,
         "Charikar Estimator $\\hat{\\mathbf{G}}_T$",
         "Unpack batch bits $\\mathbf{B}\\in\\{-1,+1\\}^{B\\times r}$\n$\\hat{\\mathbf{G}}_T(i,j)=\\sin(\\frac{\\pi}{2}\\frac{b_i^\\top b_j}{r})$",
         facecolor="#DBEAFE", edgecolor="#1D4ED8", title_color="#1E3A8A")

    _arrow(ax, 2.22, 0.92, 2.56, 0.92, color="#475569")
    _arrow(ax, 4.62, 0.92, 5.00, 0.92, color="#D97706", lw=1.8)
    _arrow(ax, 7.96, 0.92, 7.59, 0.92, color="#1D4ED8", lw=1.8)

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
