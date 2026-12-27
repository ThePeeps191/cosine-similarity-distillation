"""Generate the paper figures as vector PDFs at final print size, strictly from tracked JSON summaries.

Main:      fig1_mechanism, fig2_predictor, fig3_lowrate, fig4_state, fig5_students, fig_students, fig6_headless
Appendix:  fig_architecture, fig_epoch_trajectories, fig_sparse_floor, fig_heldout_quartiles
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
import logging
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

logging.getLogger("fontTools").setLevel(logging.ERROR)

# Okabe-Ito subset. Color follows the entity in every figure; markers repeat the encoding.
C_BLUE = "#0072B2"    # Global codec / R56
C_ORANGE = "#D55E00"  # Pre-PCA class-residual / R32x4
C_GREEN = "#009E73"   # Mixed-bit residual logits / STL-10
C_PURPLE = "#CC79A7"  # Post-PCA class-residual / third-party networks
C_GRAY = "#666666"
C_LGRAY = "#B0B0B0"
C_BLACK = "#111111"
W = 6.75  # full text width in inches
NET_NAMES = {"resnet20": "ResNet-20", "resnet32": "ResNet-32", "resnet44": "ResNet-44", "resnet56": "ResNet-56", "vgg11_bn": "VGG-11", "vgg13_bn": "VGG-13", "vgg16_bn": "VGG-16",
             "vgg19_bn": "VGG-19", "mobilenetv2_x0_5": "MobileNetV2 0.5", "mobilenetv2_x1_0": "MobileNetV2 1.0", "shufflenetv2_x0_5": "ShuffleNetV2 0.5",
             "shufflenetv2_x1_0": "ShuffleNetV2 1.0", "shufflenetv2_x2_0": "ShuffleNetV2 2.0", "repvgg_a0": "RepVGG-A0", "repvgg_a2": "RepVGG-A2"}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans", "font.size": 7.5,
        "axes.titlesize": 8.0, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.labelsize": 7.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 6.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": "#E8E8E8",
        "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.9,
        "lines.linewidth": 1.4, "lines.markersize": 4.2, "pdf.fonttype": 42, "figure.dpi": 200,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(os.path.join("paper", f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.02,
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    print(f"[FIG] paper/{stem}.pdf", flush=True)


def _load(name: str) -> Any:
    with open(f"artifacts/{name}.json") as f:
        return json.load(f)


def _maybe(name: str) -> Any | None:
    return _load(name) if os.path.exists(f"artifacts/{name}.json") else None


def fig1_mechanism(theory: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"wspace": 0.25})
    ax = axes[0]
    rng = np.random.RandomState(7)
    centers = [(-2.1, -1.0), (0.1, 1.6), (2.2, -0.7)]
    for (cx, cy), col in zip(centers, (C_BLUE, C_GREEN, C_PURPLE)):
        p = 0.30 * rng.randn(28, 2) + (cx, cy)
        ax.scatter(p[:, 0], p[:, 1], s=6, alpha=0.55, color=col, edgecolors="none")
        ax.scatter([cx], [cy], s=34, marker="*", color=col, edgecolor="black", linewidth=0.4, zorder=5)
    for t in (-0.9816, 0.0, 0.9816):
        ax.axvline(t * 1.78, color=C_GRAY, ls=":", lw=1.0)
    cx, cy = centers[2]
    for t in (-0.9816, 0.0, 0.9816):
        ax.plot([cx + 0.3 * t] * 2, [cy - 0.85, cy + 0.85], color=C_ORANGE, lw=1.0)
    ax.add_patch(patches.Rectangle((cx - 0.92, cy - 0.9), 1.84, 1.8, lw=0.8, ec=C_ORANGE, fc="none", ls="--"))
    bb = dict(fc="white", ec="none", pad=0.8)
    ax.text(0.0, 2.8, "global thresholds", ha="center", va="top", fontsize=6.8, bbox=bb)
    ax.text(cx + 0.95, cy - 1.0, "residual thresholds", ha="right", va="top", fontsize=6.8, bbox=bb)
    ax.set(xlim=(-3.2, 3.35), ylim=(-2.3, 2.9), xlabel="rotated coordinate 1", ylabel="rotated coordinate 2")
    ax.set_title("(a) Where the 2-bit thresholds go (schematic)")
    ax.grid(False)

    ax = axes[1]
    rows = theory["centroid_intervention"]["r32x4_45k_r124"]
    a = [r["alpha"] for r in rows]
    ax.plot(a, [r["global_mse"] for r in rows], "-o", color=C_BLUE)
    ax.plot(a, [r["residual_mse"] for r in rows], "-s", color=C_ORANGE)
    n = next(r for r in rows if r["alpha"] == 1.0)
    ax.axvline(1.0, color=C_LGRAY, lw=0.8, ls="--")
    ax.text(0.96, 0.25, f"trained features,\n{n['obs_gain']:.1f}$\\times$ gap", fontsize=6.8, ha="right", va="center")
    ax.text(1.62, 0.375, "global", ha="right", fontsize=7.2)
    ax.text(1.62, 0.040, "class-residual", ha="center", fontsize=7.2)
    ax.set(xlabel=r"centroid scale $\alpha$ in $h_i(\alpha)=u_i+\alpha\mu_{y_i}$", ylabel="projected 2-bit MSE", ylim=(0, 0.45))
    ax.set_title(r"(b) Scaling only the centroids (R32$\times$4, $r=124$)")
    _save(fig, "fig1_mechanism")


def fig_value(val: dict[str, Any], trans: dict[str, Any], ext: dict[str, Any] | None) -> None:
    """What the label is worth: rate-distortion curves, bits saved, and the codebook-size transition."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    cv = val["r32x4_45k"]["curves"]
    for key, col, lbl in (("alloc", C_BLUE, "scalar, best bit allocation"), ("rvq", C_GREEN, "residual VQ, 256 words")):
        ax.plot(*zip(*cv[f"{key}_blind"]), "-", color=col, lw=1.3)
        ax.plot(*zip(*cv[f"{key}_class"]), "--", color=col, lw=1.3)
    ax.set(xscale="log", yscale="log", xlim=(2, 260), ylim=(0.018, 1.1), xlabel="bits per image", ylabel="distortion (NMSE)")
    ax.set_xticks([2, 8, 32, 128], ["2", "8", "32", "128"])
    ax.set_yticks([0.03, 0.1, 0.3, 1.0], ["0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    y0 = dict(map(tuple, cv["alloc_class"]))[16]
    x1 = next(v["blind_bits"] for v in val["r32x4_45k"]["value"]["alloc"] if v["class_bits"] == 16)
    ax.annotate("", xy=(x1, y0), xytext=(16, y0), arrowprops=dict(arrowstyle="<->", color=C_BLACK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(math.sqrt(16 * x1), y0 * 1.08, f"{x1 - 16:.0f} bits", ha="center", va="bottom", fontsize=6.6)
    ax.legend(handles=[Line2D([], [], color=C_BLUE, label="scalar, allocated bits"), Line2D([], [], color=C_GREEN, label="residual VQ, 256 words"),
                       Line2D([], [], color=C_BLACK, label="without label"), Line2D([], [], color=C_BLACK, ls="--", label="with label")],
              loc="lower left", fontsize=5.9, handlelength=1.6, labelspacing=0.2)
    ax.set_title(r"(a) R32$\times$4 teacher")

    ax = axes[1]
    for name, lbl, mk in (("r32x4_45k", r"R32$\times$4", "o"), ("r56_45k", "R56", "^")):
        for q, col in (("alloc", C_BLUE), ("rvq", C_GREEN)):
            v = val[name]["value"][q]
            ax.plot([p["class_bits"] for p in v], [p["value"] for p in v], "-", marker=mk, ms=3.2, color=col, lw=0.9)
    ax.axhline(math.log2(100), color=C_BLACK, ls=":", lw=1.0)
    ax.text(32.5, math.log2(100) * 1.09, r"$\log_2 K$", ha="right", fontsize=6.6)
    ax.set(yscale="log", ylim=(2, 420), xlabel="bits per image with label", ylabel="bits the label saves")
    ax.set_yticks([5, 20, 50, 150], ["5", "20", "50", "150"])
    ax.minorticks_off()
    ax.set_xticks([8, 16, 24, 32])
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_GRAY, label=r"R32$\times$4"), Line2D([], [], marker="^", ls="", color=C_GRAY, label="R56")],
              loc="upper left", fontsize=6.2, ncol=2, columnspacing=0.8, handletextpad=0.1)
    ax.text(20, 82, "scalar", color=C_BLACK, ha="center", fontsize=6.6)
    ax.text(20, 3.0, "residual VQ", color=C_BLACK, ha="center", fontsize=6.6)
    ax.set_title("(b) Value of the label")

    ax = axes[2]
    for name, mk in (("r32x4_45k", "o"), ("r56_45k", "^")):
        for r in trans[name]["settings"]:
            col = C_ORANGE if r["K"] == 100 else C_PURPLE
            ax.plot([r["k"] / r["K"]], [r["cap"] / r["log2_K"]], "_", ms=9, color=C_BLACK, mew=1.1, zorder=2)
            if r["median_value"] is None:
                continue
            ax.plot([r["k"] / r["K"]], [r["median_value"] / r["log2_K"]], mk, ms=4, color=col, alpha=0.85, mew=0)
    ax.axhline(1, color=C_BLACK, ls=":", lw=1.0)
    ax.axvline(1, color=C_LGRAY, ls="--", lw=0.8)
    ax.set(xscale="log", xlabel=r"codewords per class, $k/K$", ylabel=r"value / $\log_2 K$", ylim=(0, 4.8), xlim=(0.13, 13))
    ax.set_xticks([0.2, 1, 3, 10], ["0.2", "1", "3", "10"])
    ax.minorticks_off()
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=C_ORANGE, label="$K=100$, vary $k$"), Line2D([], [], marker="s", ls="", color=C_PURPLE, label="$k=32$, vary $K$"),
                       Line2D([], [], marker="_", ls="", ms=8, color=C_BLACK, label=r"$V_{\max}$")],
              loc="upper right", fontsize=6.2, handletextpad=0.1)
    ax.set_title("(c) Codebook against class count")
    _save(fig, "fig_value")


def fig_total(tot: dict[str, Any]) -> None:
    """Predictive distortion against the full size of the stored table."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"wspace": 0.22})
    fam = [([f"scalar{r}_global" for r in (8, 16, 24, 32)], "scalar, class-blind, 2-bit", C_BLUE, "-o"),
           ([f"alloc{b}_global" for b in (16, 32, 48, 64)], "scalar, class-blind, allocated", C_GRAY, "-v"),
           ([f"rvq{t}_global" for t in (1, 2, 3, 4, 6)], "residual VQ, no label", C_GREEN, "-^"),
           ([f"scalar{r}_prepca" for r in (8, 16, 24, 32)], "scalar, label before PCA", C_ORANGE, "--s"),
           ([f"rvq{t}_class" for t in (1, 2, 3, 4, 6)], "residual VQ, label", C_PURPLE, "--d")]
    for ax, key, title in zip(axes, ("r32x4_45k", "r56_45k"), (r"(a) R32$\times$4", "(b) R56")):
        rows = tot[key]
        for names, lbl, col, sty in fam:
            ax.plot([rows[n]["bytes"] / 1024 for n in names], [rows[n]["zkl_t2"] for n in names], sty, color=col, label=lbl, ms=3.6, lw=1.1)
        for n, lbl, mk in (("class_mean", "class means only", "X"), ("kmeans256_r12", "cluster index + scalar", "*")):
            ax.plot([rows[n]["bytes"] / 1024], [rows[n]["zkl_t2"]], mk, color=C_BLACK, ms=6 if mk == "*" else 5, label=lbl, ls="")
        ax.set(xscale="log", yscale="log", xlabel="total table size (KiB)", ylabel=r"training $T^2$Z-KL")
        ax.set_xticks([10, 30, 100, 400], ["10", "30", "100", "400"])
        ax.minorticks_off()
        ax.set_title(title)
    axes[0].set_ylim(0.015, 25)
    axes[0].legend(loc="upper right", ncol=2, fontsize=6.0, columnspacing=0.9, labelspacing=0.25)
    _save(fig, "fig_total")


def fig2_predictor(longit: dict[str, Any], theory: dict[str, Any], ext: dict[str, Any] | None) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), gridspec_kw={"wspace": 0.36})
    meta = [("cifar100_r56", "R56, CIFAR-100", C_BLUE, "o"), ("stl10_r56", "R56, STL-10", C_GREEN, "^"),
            ("cifar100_r32x4", r"R32$\times$4, CIFAR-100", C_ORANGE, "s")]
    ax = axes[0]
    for key, lbl, col, mk in meta:
        ax.plot([r["nc1_pinv"] for r in longit[key]], [r["obs_gain_proj"] for r in longit[key]], "-", marker=mk, color=col, label=lbl, lw=1.0)
    s50, s75 = (next(r for r in longit["stl10_r56"] if r["epoch"] == e) for e in (50, 75))
    ax.annotate("collapse up,\ngain down", xy=(np.sqrt(s50["nc1_pinv"] * s75["nc1_pinv"]), 2.52), xytext=(40, 3.5), fontsize=6.6,
                ha="center", arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.6))
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set(xlabel=r"$\mathrm{NC}_1$ (more collapsed $\rightarrow$)", ylabel="measured 2-bit gain", ylim=(1, 5.6))
    ax.set_title(r"(a) Gain against $\mathrm{NC}_1$")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot([1, 40], [1, 40], color=C_LGRAY, lw=0.8)
    for key, _, col, mk in meta:
        ax.scatter([r["pred_gain_proj"] for r in longit[key]], [r["obs_gain_proj"] for r in longit[key]], s=15, marker=mk, color=col, edgecolor="white", linewidth=0.4, zorder=4)
    hi = 5.8
    if ext:
        rows = [e for n in ext["networks"].values() for e in n["ranks"].values()]
        ax.scatter([e["pred_gain_proj"] for e in rows], [e["obs_gain_proj"] for e in rows], s=15, marker="D", color=C_PURPLE, edgecolor="white", linewidth=0.4, zorder=3)
        ax.text(0.97, 0.05, f"diamonds: {ext['n_networks']} public networks", transform=ax.transAxes, ha="right", fontsize=6.6)
        hi = max(hi, 1.25 * max(e["obs_gain_proj"] for e in rows))
        ax.set(xscale="log", yscale="log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
            axis.set_major_formatter(FixedFormatter(["1", "2", "5", "10", "20"]))
            axis.set_minor_locator(NullLocator())
    ax.set(xlabel=r"predicted gain $\hat G$", ylabel="measured 2-bit gain", xlim=(1.3 if ext else 1, hi), ylim=(1.3 if ext else 1, hi))
    ax.set_title("(b) Gain against the predictor")

    ax = axes[2]
    ck = [r for k, *_ in meta for r in longit[k]]
    sets = [("23 checkpoints", [abs(r["naive_1_over_rho"] - r["obs_gain_proj"]) / r["obs_gain_proj"] * 100 for r in ck], [r["pred_rel_err_pct"] for r in ck])]
    if ext:
        sets.append((f"{ext['n_networks']} public nets", [e["naive_rel_err_pct"] for e in rows], [e["pred_rel_err_pct"] for e in rows]))
    for i, (_, naive, beta) in enumerate(sets):
        for dx, v, col, mk in ((-0.17, naive, C_GRAY, "v"), (0.17, beta, C_ORANGE, "o")):
            jit = 0.07 * np.random.RandomState(i).uniform(-1, 1, len(v))
            ax.scatter(i + dx + jit, np.maximum(v, 0.02), s=9, marker=mk, color=col, alpha=0.65, linewidth=0)
            ax.plot([i + dx - 0.13, i + dx + 0.13], [np.median(v)] * 2, color=C_BLACK, lw=1.4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(sets)), [s[0] for s in sets])
    ax.set_xlim(-0.5, len(sets) - 0.5)
    ax.set_ylabel("relative error (%)")
    ax.set_ylim(bottom=1.5e-3)
    ax.set_title("(c) Prediction error")
    ax.legend(handles=[Line2D([], [], marker="v", ls="", color=C_GRAY, label=r"naive $1/\rho_r$"),
                       Line2D([], [], marker="o", ls="", color=C_ORANGE, label="ours"),
                       Line2D([], [], color=C_BLACK, label="median")], loc="lower left", handletextpad=0.3)
    _save(fig, "fig2_predictor")


def _codec_curve(codecs: dict[str, Any], prefix: str, last: str, field: str) -> tuple[list[float], list[float]]:
    ks = [f"{prefix}_r{r}" for r in (8, 16, 32)] + [last]
    return [codecs[k]["bytes_per_img"] for k in ks], [codecs[k][field] for k in ks]


def fig3_lowrate(spec: dict[str, Any], unified: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), gridspec_kw={"wspace": 0.40})
    ax = axes[0]
    rows = unified["prepca_decomposition_and_two_basis"]["r32x4_45k"]["ranks"]
    x = np.arange(len(rows))
    oc = np.array([r["omit_centroid_energy"] for r in rows])
    sr = np.array([r["subspace_reallocation"] for r in rows])
    ax.bar(x, oc, 0.6, color=C_ORANGE, label="omitted centroid energy")
    ax.bar(x, sr, 0.6, bottom=oc + 0.004, color=C_BLUE, label="better residual basis")
    for i in range(3):
        ax.text(i, oc[i] + sr[i] + 0.015, f"{100 * oc[i] / (oc[i] + sr[i]):.0f}%", ha="center", fontsize=6.6)
    ax.set_xticks(x, [str(r["r"]) for r in rows])
    ax.set(xlabel="rank $r$", ylabel=r"$E_{\mathrm{Post}}-E_{\mathrm{Pre}}$", ylim=(0, 0.82))
    ax.set_title("(a) What Pre-PCA recovers")
    ax.legend(loc="upper right")

    c = spec["contiguous_window_r2_and_index"]["r32x4_45k"]["codecs_zkl_and_within_r2"]
    series = [("glob", "glob_r124", "Global", C_BLUE, "^"), ("post_pca", "res_r124", "Post-PCA", C_PURPLE, "s"),
              ("pre_pca", "res_r124", "Pre-PCA", C_ORANGE, "o"), ("mixed_at", "mixed_r124", "Mixed-bit logits", C_GREEN, "d")]
    for ax, field, ylab, title in ((axes[1], "tr_zkl_t2", r"total $T^2$Z-KL", "(b) Total distortion"),
                                   (axes[2], "tr_within_r2", r"within-class $R^2$", "(c) Within-class signal")):
        for pre, last, lbl, col, mk in series:
            bx, v = _codec_curve(c, pre, last, field)
            ax.plot(bx, v, "-", marker=mk, color=col, label=lbl)
        ax.set_xscale("log")
        ax.set_xticks([2, 4, 8, 32], ["2", "4", "8", "32"])
        ax.minorticks_off()
        ax.set(xlabel="bytes per image", ylabel=ylab)
        ax.set_title(title)
    axes[1].set_yscale("log")
    axes[1].axhline(c["centroid_only"]["tr_zkl_t2"], color=C_GRAY, ls="--", lw=0.9)
    axes[1].text(1.85, c["centroid_only"]["tr_zkl_t2"] * 1.15, "class means only", ha="left", fontsize=6.4, color=C_BLACK)
    axes[2].axhline(0, color=C_GRAY, ls="--", lw=0.9)
    axes[1].legend(loc="lower left", fontsize=6.2, handlelength=1.5, labelspacing=0.25)
    axes[1].set_ylim(bottom=3e-4)
    _save(fig, "fig3_lowrate")


def fig4_state(unified: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.25), gridspec_kw={"wspace": 0.42, "width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    pd = unified["causal_2d_phase_diagram"]
    mat = np.log2(np.array([[row["kl_ratio_res_over_glob"][str(p)] for p in pd["pis"]] for row in pd["grid"]], dtype=float))
    ax.imshow(mat, cmap="RdBu_r", vmin=-2.4, vmax=2.4, aspect="auto", origin="lower")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = 2 ** mat[i, j]
            ax.text(j, i, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center", va="center", fontsize=6.2, color="white" if abs(mat[i, j]) > 1.5 else C_BLACK)
    ax.set_xticks(range(len(pd["pis"])), [f"{100 * p:.0f}" for p in pd["pis"]])
    ax.set_yticks(range(len(pd["alphas"])), [f"{a:g} ({r['rho']:.2f})" for a, r in zip(pd["alphas"], pd["grid"])])
    ax.set(xlabel="wrong conditioning labels (%)", ylabel=r"centroid scale $\alpha$  ($\rho_r$)")
    ax.set_title("(a) Z-KL ratio, residual / global")
    ax.grid(False)

    rows = unified["low_rate_router_under_noise"]["r32x4_45k"]
    x = [100 * r["pi"] for r in rows]
    ax = axes[1]
    ax.plot(x, [r["pre_pca"] for r in rows], "-o", color=C_ORANGE, label="no repair")
    ax.plot(x, [r["two_basis"] for r in rows], "-s", color=C_PURPLE, label="1-bit fallback")
    ax.plot(x, [r["exception_index"] for r in rows], "-d", color=C_GREEN, label="exception index")
    ax.set(xlabel="wrong conditioning labels (%)", ylabel=r"total $T^2$Z-KL", ylim=(0, 0.88))
    ax.set_title(r"(b) Repair at $r=16$")
    ax.legend(loc="upper left")
    ax = axes[2]
    ax.plot(x, [r["exception_bits_per_row"] for r in rows], "-d", color=C_GREEN, label="exception index (stored)")
    ax.plot(x, [r["entropy_state_given_label_bits"] for r in rows], "--", color=C_BLACK, label=r"$H(S\mid Y)$")
    ax.axhline(7, color=C_GRAY, lw=0.9, ls=":")
    ax.text(40, 6.85, "full 7-bit index", ha="right", va="top", fontsize=6.4)
    ax.set(xlabel="wrong conditioning labels (%)", ylabel="bits per row", ylim=(0, 7.6))
    ax.set_title("(c) Price of the state")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.86))
    _save(fig, "fig4_state")


def _label_points(ax: Any, pts: list[tuple[str, float, float]], names: dict[str, tuple[str, int, int]], col: str) -> None:
    ax.scatter([p[1] for p in pts], [p[2] for p in pts], s=20, color=col, edgecolor="white", linewidth=0.4, zorder=4)
    for lbl, x, y in pts:
        t, dx, dy = names[lbl]
        ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right", fontsize=6.4)


def fig5_students(unified: dict[str, Any]) -> None:
    """The eight R56 -> R20 codecs against within-class cosine and against total Z-KL."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True, gridspec_kw={"wspace": 0.08})
    audit = unified["r56_student_predictor_audit"]["codecs"]
    ce = _load("summary_leakfree45k_resnet56_crd240")["candidates"]["lf_r20_ce"]["per_seed_val_last"][0]
    left = {"Centroid-Only": ("centroids only", 5, -4), "Class-Mean": ("class-mean logits", 5, -2), "Shuffled-Resid": ("shuffled residuals", 5, 0),
            "Flat Sparse-6": ("top-6 sparse", 5, -3), "Global r60 (G_L)": ("Global", -5, -2), "Resid r60 (L)": ("Residual", 4, -8),
            "Mixed-Bit (M)": ("Mixed-bit", -5, 0), "FP16 Oracle": ("FP16 logits", -5, -2)}
    right = dict(left) | {"Global r60 (G_L)": ("Global", -5, -2), "Resid r60 (L)": ("Residual", 4, -7), "Centroid-Only": ("centroids only", 5, -5),
                          "Shuffled-Resid": ("shuffled residuals", -5, -2), "Flat Sparse-6": ("top-6 sparse", 5, -2)}
    _label_points(axes[0], [(c["label"], c["wc_cos"], c["val_last_s42"]) for c in audit.values()], left, C_BLUE)
    _label_points(axes[1], [(c["label"], c["zkl_t2"], c["val_last_s42"]) for c in audit.values()], right, C_BLUE)
    for ax in axes:
        ax.axhline(ce, color=C_GRAY, ls="--", lw=0.9)
    axes[0].text(1.05, ce - 0.06, "no distillation", ha="right", va="top", fontsize=6.4)
    axes[0].set(xlabel="within-class cosine (WC-Cos)", ylabel="student top-1 (%)", xlim=(-0.05, 1.12), ylim=(66.6, 71.0))
    axes[1].set(xlabel=r"total $T^2$Z-KL (lower is better, axis reversed)", xlim=(0.68, -0.07))
    axes[0].set_title("(a) Within-class agreement")
    axes[1].set_title("(b) Total distortion")
    _save(fig, "fig5_students")


def fig7_prospective() -> None:
    """Locked low-rate arms (R32x4 -> R8x4); skipped until the training runs exist."""
    res = _maybe("summary_icml_r32x4_lowrate_45k")
    lock = _load("prereg_student_ranking")["pairs"]["r32x4_r8x4"]["arms"]
    arms = [t for t in lock if res and t in res["candidates"]]
    if len(arms) < 3:
        return
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True, gridspec_kw={"wspace": 0.08})
    lab = {"class_mean": ("class mean", 5, -2), "glob_r16_ro": ("Global", 5, -3), "post_pca_r16_ro": ("Post-PCA", -5, 0), "mid_pca_r16_ro": ("Mid-PCA", -5, -6),
           "pre_pca_r16_ro": ("Pre-PCA", 5, 2), "pre_pca_r16_idx7": ("Pre-PCA, index", 5, -6), "mixed_r16": ("Mixed-bit", 5, -2)}
    names = {t: lab[t.removeprefix("bt_r8x4_")] for t in arms}
    acc = {t: list(res["candidates"][t]["seed_map"].values()) for t in arms}
    for ax, key, sign in ((axes[0], "wc_cos", 1), (axes[1], "neg_zkl_t2", -1)):
        for t in arms:
            ax.scatter([sign * lock[t][key]] * len(acc[t]), acc[t], s=7, color=C_ORANGE, alpha=0.45, linewidth=0)
        _label_points(ax, [(t, sign * lock[t][key], float(np.mean(acc[t]))) for t in arms], names, C_ORANGE)
        if "bt_r8x4_ce" in res["candidates"]:
            ax.axhline(res["candidates"]["bt_r8x4_ce"]["val_last_mean"], color=C_GRAY, ls="--", lw=0.9)
    axes[0].set(xlabel="within-class cosine (WC-Cos)", ylabel="student top-1 (%)", xlim=(-0.05, 0.95))
    axes[1].set(xlabel=r"total $T^2$Z-KL (lower is better, axis reversed)", xlim=(1.08, -0.25))
    axes[0].set_title("(a) Within-class agreement")
    axes[1].set_title("(b) Total distortion")
    _save(fig, "fig7_prospective")


def fig_students(mat: dict[str, Any], stats: dict[str, Any]) -> None:
    """Final matrix on the CIFAR-100 test set: matched-seed gains over no teacher, and where class-blind targets hurt."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.12], "wspace": 0.12})
    rows = [("glob_r16_ro", "Scalar, class-blind", C_BLUE), ("alloc32_global", "Scalar, class-blind, allocated", C_BLUE), ("class_mean", "Class means only", C_GRAY),
            ("mid_pca_r16_ro", "Scalar + class means (Mid-PCA)", C_ORANGE), ("pre_pca_r16_ro", "Scalar, label before PCA", C_ORANGE),
            ("rvq4_global", "Residual VQ, no label", C_GREEN), ("rvq4_class", "Residual VQ, label", C_GREEN)]
    pairs = (("r32x4_r8x4", "ResNet-32$\\times$4 $\\rightarrow$ 8$\\times$4"), ("r56_r20", "ResNet-56 $\\rightarrow$ 20"))
    for ax, tag, (pair, title) in zip(axes, "ab", pairs):
        for i, (arm, _, col) in enumerate(rows):
            d = mat["test"]["minus_no_teacher"][pair][arm]
            y = len(rows) - 1 - i
            ax.plot([0, d["mean"]], [y, y], color=col, lw=1.2, alpha=0.45, solid_capstyle="butt", zorder=2)
            ax.scatter(d["per_seed"], [y] * 3, s=11, facecolor="white", edgecolor=col, linewidth=0.8, zorder=3)
            ax.scatter([d["mean"]], [y], s=26, color=col, edgecolor="white", linewidth=0.6, zorder=4)
        ax.axvline(0, color=C_BLACK, lw=0.7)
        ax.set(yticks=range(len(rows)), ylim=(-0.6, len(rows) - 0.4), xlim=(-3.1, 3.5), xlabel="top-1 minus no teacher (points)")
        ax.set_yticklabels([r[1] for r in rows][::-1] if tag == "a" else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"({tag}) {title}")
    ax = axes[2]
    for (pair, _), col, mk, lab in zip(pairs, (C_BLACK, C_PURPLE), "os", ("R32$\\times$4 $\\rightarrow$ R8$\\times$4", "R56 $\\rightarrow$ R20")):
        d = stats["pairs"][pair]["class_damage_exploratory"]["glob_r16_ro"]
        err, change = np.array(d["relative_error_by_class"]), np.array(d["minus_ce"]["change_by_class"])
        ax.scatter(err, change, s=6, color=col, marker=mk, alpha=0.28, linewidth=0)
        q = np.array_split(np.argsort(err), 4)
        ax.plot([np.median(err[i]) for i in q], [change[i].mean() for i in q], color=col, marker=mk, markeredgecolor="white", markeredgewidth=0.6, label=lab)
    ax.axhline(0, color=C_BLACK, lw=0.7)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.4, 0.8]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.2", "0.4", "0.8"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(False)
    ax.set(xlabel="error of the decoded class mean", ylabel="class accuracy minus no teacher")
    ax.set_title("(c) Class-blind scalar code, by class")
    ax.legend(loc="lower left", handletextpad=0.4, borderaxespad=0.1)
    _save(fig, "fig_students")


def fig_shared(floor: dict[str, Any], transfer: dict[str, Any]) -> None:
    """Shared error of class-blind codes against its lower bound, on 17 networks, and how much of each part students pass on."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.05, 0.95, 1.0], "wspace": 0.62})
    ax = axes[0]
    for cache, mk, name in (("r32x4_45k", "o", "R32$\\times$4"), ("r56_45k", "s", "R56")):
        c = floor["caches"][cache]["codes"]
        sc = [c[f"scalar_r{r}"] for r in (4, 8, 16, 32, 64)]
        b = [v["bits"] / 8 for v in sc]
        ax.plot(b, [v["floor"] for v in sc], "--", color=C_GRAY, lw=0.9, zorder=1)
        ax.plot(b, [v["shared"] for v in sc], mk, color=C_BLUE, zorder=3)
        ax.annotate(name, (b[1], sc[1]["shared"]), xytext=(4, 4), textcoords="offset points", fontsize=6.6, color=C_BLACK)
        vq = [c[f"rvq_{i}"] for i in (1, 2, 3, 4)]
        ax.plot([v["bits"] / 8 for v in vq], [v["shared"] for v in vq], mk, color=C_GREEN, zorder=3)
    ax.plot([], [], "o", color=C_BLUE, label="scalar code")
    ax.plot([], [], "--", color=C_GRAY, lw=0.9, label="lower bound for scalar")
    ax.plot([], [], "o", color=C_GREEN, label="residual VQ")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="bytes per image", ylabel="shared error / logit energy", ylim=(-0.04, 0.98))
    ax.set_title("(a) Shared error, class-blind codes")
    ax.legend(loc="upper right", handletextpad=0.4, borderaxespad=0.0)
    ax = axes[1]
    nets = sorted(floor["external"].items(), key=lambda kv: kv[1]["codes"]["scalar_r16"]["shared"])
    for i, (_, r) in enumerate(nets):
        c = r["codes"]
        ax.plot([c["rvq_1"]["shared"], c["scalar_r16"]["shared"]], [i, i], color="#DDDDDD", lw=1.0, zorder=1)
        ax.plot([c["scalar_r16"]["floor"]] * 2, [i - 0.34, i + 0.34], color=C_GRAY, lw=1.2, zorder=2)
        ax.scatter([c["scalar_r16"]["shared"]], [i], s=13, color=C_BLUE, zorder=3)
        ax.scatter([c["rvq_1"]["shared"]], [i], s=13, color=C_GREEN, zorder=3)
    ax.set_yticks(range(len(nets)), [NET_NAMES.get(n, n) for n, _ in nets], fontsize=5.8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="shared error / logit energy", ylim=(-0.7, len(nets) - 0.3))
    ax.set_title("(b) Scalar, 4 bytes, and VQ, 1 byte")
    ax = axes[2]
    rows = [("r32x4_r8x4", "glob_r16_ro", "equal\nbits"), ("r32x4_r8x4", "alloc32_global", "allo-\ncated"),
            ("r56_r20", "glob_r16_ro", "equal\nbits"), ("r56_r20", "alloc32_global", "allo-\ncated")]
    for i, (pair, arm, _) in enumerate(rows):
        for part, dx, col in (("shared", -0.19, C_BLACK), ("image", 0.19, C_LGRAY)):
            seeds = [s[part]["slope"] for s in transfer[pair][arm]["per_seed"]]
            ax.bar(i + dx, np.mean(seeds), 0.34, color=col, zorder=2, label={"shared": "shared", "image": "image-specific"}[part] if i == 0 else None)
            ax.annotate(f"{np.mean(seeds):.2f}", (i + dx, np.mean(seeds)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.0)
    ax.set_xticks(range(4), [r[2] for r in rows], fontsize=6.0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    for x, t in ((0.5, "ResNet-8$\\times$4"), (2.5, "ResNet-20")):
        ax.annotate(t, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -27), textcoords="offset points", ha="center", fontsize=6.8)
    ax.set(ylim=(0, 0.95), ylabel="fraction of error passed on")
    ax.set_title("(c) What students pass on")
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.0)
    _save(fig, "fig_shared")


def fig_intervention(cands: dict[str, dict[str, Any]], stem: str = "fig_intervention") -> None:
    """Held-out gain over no teacher: exact logits, the same logits with one added error, and a table before and after repair."""
    _style()
    rows = [("fp16_logits", "Exact logits", C_BLACK), ("err_same", "+ shared error", C_BLUE), ("err_flip", "+ random-sign error", C_ORANGE),
            ("alloc32_global", "Scalar table, 4 B", C_BLUE), ("alloc32_repaired", "same table, repaired", C_GREEN)]
    ys = [0, 1, 2, 3.5, 4.5]
    seeds = ("456", "789", "1000")
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.65), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, pre, title in ((axes[0], "bt_r8x4_", "(a) ResNet-8$\\times$4"), (axes[1], "bt_r20_", "(b) ResNet-20")):
        ce = cands[pre][f"{pre}ce"]["seed_map"]
        for y, (arm, _, col) in zip(ys, rows):
            d = [cands[pre][pre + arm]["seed_map"][k] - ce[k] for k in seeds]
            ax.plot([0, np.mean(d)], [y, y], "-", color=col, lw=1.2, alpha=0.5, zorder=2)
            ax.scatter(d, [y] * 3, s=11, facecolor="white", edgecolor=col, linewidth=0.8, zorder=3)
            ax.plot(np.mean(d), y, "o", color=col, ms=4.6, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax.axvline(0, color=C_BLACK, lw=0.8, zorder=1)
        ax.set_yticks(ys, [r[1] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.set(ylim=(5.1, -0.6), xlabel="gain (points)")
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    _save(fig, stem)


def fig6_headless(spec: dict[str, Any], unified: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"wspace": 0.28})
    srd = spec["spectral_rate_distortion"]
    ax = axes[0]
    for key, ks, col, mk, lbl in [
        ("bge_large_32B", ["1bit_r256", "2bit_r128", "4bit_r64", "int8_r32"], C_BLUE, "o", "BGE-large, 32 B"),
        ("stl10_r56_16B", ["1bit_r128", "2bit_r64", "4bit_r32", "int8_r16"], C_GREEN, "^", "R56 STL-10, 16 B"),
    ]:
        c = srd[key]["configs"]
        ax.plot(range(4), [c[k]["pred_sqrt_gamma"] for k in ks], "--", color=col, lw=1.0)
        ax.plot(range(4), [c[k]["obs_full_cos"] for k in ks], mk, color=col, label=lbl)
    km = unified["bge_kmeans_prepca"]["k64_total32_r116"]
    ax.plot([1], [km["mean_cos"]], "*", color=C_ORANGE, ms=8, label=f"BGE + 64 clusters, {km['bytes_per_sent']:.1f} B")
    ax.plot([], [], "--", color=C_GRAY, lw=1.0, label="predicted")
    ax.set_xticks(range(4), ["1", "2", "4", "8"])
    ax.set(xlabel="bits per coordinate (rank falls to hold bytes fixed)", ylabel="reconstruction cosine", ylim=(0.55, 1.03))
    ax.set_title("(a) Predicted and measured fidelity")
    ax.legend(loc="lower left")
    ax = axes[1]
    nlp, stl = _load("summary_icml_nlp_confirm"), _load("summary_icml_stl10_confirm")
    conf = nlp["test_results"]
    obs = srd["bge_large_32B"]["configs"]
    for k, tag, t in [("1bit_r256", "1bit_r256", "1-bit"), ("2bit_r128", "2bit_r128", "2-bit"), ("4bit_r64", "4bit_r64", "4-bit"), ("int8_r32", "int8_ang_r32", "INT8")]:
        v = conf[tag]["per_seed_test_spearman"]
        cx = obs[k]["obs_full_cos"]
        ax.scatter([cx] * 3, v, s=7, color=C_BLUE, alpha=0.45, linewidth=0)
        ax.scatter([cx], [np.mean(v)], s=22, color=C_BLUE, edgecolor="white", linewidth=0.4, zorder=4)
        ax.annotate(t, (cx, np.mean(v)), xytext=(5, -3), textcoords="offset points", fontsize=6.6)
    ax.set(xlabel="reconstruction cosine (BGE-large)", ylabel="student STS-B Spearman")
    ax.set_xlim(right=0.87)
    ax.set_title("(b) Student quality at 32 bytes per sentence")
    _save(fig, "fig6_headless")


def make_fig_architecture() -> None:
    _style()
    fig, ax = plt.subplots(figsize=(W, 1.95))
    ax.set(xlim=(0, 100), ylim=(0, 29))
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, col: str) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=col, lw=1.0))
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=7.2, fontweight="bold")
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top", fontsize=6.6, linespacing=1.35)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.9, shrinkA=0, shrinkB=0))

    box(0, 9, 14, 11, "Teacher", "features $f_i$\nlogit head", C_BLACK)
    box(20, 16.5, 25, 11.5, "Condition", "subtract the centroid of state $S_i$\n$S$ = label, corrected label,\nor cluster", C_ORANGE)
    box(20, 1, 25, 11.5, "Quantize", "top-$r$ PCA of what is left,\nrandom rotation,\n2 bits per coordinate", C_BLUE)
    box(52, 9, 21, 11, "Stored table", "$r/4$ bytes per row\nstate: $H(S\\mid Y)$ bits\nsmall shared tables", C_BLACK)
    box(80, 16.5, 20, 11.5, "Logit loss", r"$\hat\ell_i=\tilde A\hat h_i+\tilde b$" + "\nZ-score KD", C_GREEN)
    box(80, 1, 20, 11.5, "Feature loss", r"decoded features $\hat h_i$" + "\northogonal projector\nand Gram matching", C_GREEN)
    arrow(14, 16, 20, 21)
    arrow(32.5, 16.5, 32.5, 12.5)
    arrow(45, 8, 52, 13)
    arrow(73, 16, 80, 21)
    arrow(73, 13, 80, 8)
    ax.plot([76.5, 76.5], [0, 28], color=C_LGRAY, lw=0.8, ls="--")
    ax.text(75.8, 0.2, "offline, teacher discarded", ha="right", fontsize=6.4, color=C_GRAY)
    ax.text(77.2, 28.2, "student training", ha="left", va="bottom", fontsize=6.4, color=C_GRAY)
    _save(fig, "fig_architecture")


def fig_epoch_trajectories(longit: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"wspace": 0.26})
    for key, lbl, mx, col, mk in [("cifar100_r56", "R56, CIFAR-100", 200, C_BLUE, "o"), ("stl10_r56", "R56, STL-10", 150, C_GREEN, "^"),
                                  ("cifar100_r32x4", r"R32$\times$4, CIFAR-100", 120, C_ORANGE, "s")]:
        r = longit[key]
        x = [100 * q["epoch"] / mx for q in r]
        axes[0].semilogy(x, [q["nc1_pinv"] for q in r], "-", marker=mk, color=col, label=lbl)
        axes[1].plot(x, [q["obs_gain_proj"] for q in r], mk, color=col)
        axes[1].plot(x, [q["pred_gain_proj"] for q in r], "--", color=col, lw=1.0)
    axes[0].set(xlabel="training progress (%)", ylabel=r"$\mathrm{NC}_1$")
    axes[0].legend(loc="upper right")
    axes[0].set_title("(a) Collapse")
    axes[1].set(xlabel="training progress (%)", ylabel="2-bit gain")
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color=C_GRAY, label="measured"), Line2D([], [], ls="--", color=C_GRAY, label="predicted")], loc="upper left")
    axes[1].set_title("(b) Conditioning gain")
    _save(fig, "fig_epoch_trajectories")


def fig_sparse_floor(theory: dict[str, Any], spec: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": 0.24})
    for ax, tk, sk, last, k_eq, title in [(axes[0], "r56_45k_r60", "r56_45k", "r60", 6, "(a) R56, 15.3 B/img"),
                                          (axes[1], "r32x4_45k_r124", "r32x4_45k", "r124", 14, r"(b) R32$\times$4, 31.5 B/img")]:
        curve = theory["sparse_tail_and_codecs"][tk]["sparse_curve"]
        sc = spec["contiguous_window_r2_and_index"][sk]
        c = sc["codecs_zkl_and_within_r2"]
        ax.semilogy([q["k"] for q in curve], [4 * q["oracle_zkl_tr"] for q in curve], "-", color=C_BLACK, label="top-$k$ flat-tail optimum")
        s = [q for q in curve if "sparse_int8_tr" in q]
        ax.semilogy([q["k"] for q in s], [4 * q["sparse_int8_tr"]["z_kl_T2"] for q in s], "o", color=C_GRAY, ms=3, label="INT8 top-$k$")
        ax.plot([k_eq], [c[f"resid_sparse_k{k_eq}"]["tr_zkl_t2"]], "*", color=C_PURPLE, ms=8, label=f"class-residual sparse, $k={k_eq}$")
        ax.axhline(c[f"res_{last}"]["tr_zkl_t2"], color=C_ORANGE, label="class-residual 2-bit readout")
        ax.axhline(c[f"mixed_{last}"]["tr_zkl_t2"], color=C_GREEN, ls=":", label="mixed-bit residual logits")
        ks = sc["contiguous_window_k_star_tr"]
        ax.axvline(ks, color=C_LGRAY, lw=0.8, ls="--")
        ax.text(ks - 1.5, 4e-4, f"$k^*={ks}$", fontsize=7, ha="right")
        ax.set(xlabel="retained classes $k$ (of 100)", ylabel=r"$T^2$Z-KL", xlim=(0, 96))
        ax.set_title(title)
    axes[0].legend(loc="upper right", fontsize=6.2)
    _save(fig, "fig_sparse_floor")


def fig_heldout_quartiles(mech: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"wspace": 0.24})
    for ax, key, sp, title in [(axes[0], "cifar100_r56_45k", "resid_sparse_k6", "(a) R56"), (axes[1], "cifar100_r32x4_45k", "resid_sparse_k14", r"(b) R32$\times$4")]:
        c = mech["structured_sparse_and_buckets"][key]["codecs"]
        for k, lbl, col, sty in [("resid_2bit_readout_L", "class-residual", C_ORANGE, "-o"), ("global_2bit_readout", "Global", C_BLUE, "-^"),
                                 ("mixed_bit_logit_pca_M", "mixed-bit logits", C_GREEN, "-d"), (sp, "class-residual sparse", C_GRAY, "--s"),
                                 ("resid_2bit_fb_minkl", "class-residual + 1-bit fallback", C_BLACK, "-v")]:
            ax.semilogy(range(4), c[k]["val_zkl_quartiles_Q1_to_Q4"], sty, color=col, label=lbl)
        ax.set_xticks(range(4), ["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
        ax.set(xlabel="teacher confidence quartile", ylabel=r"held-out $T^2$Z-KL")
        ax.set_title(title)
    axes[0].set_ylim(top=1.6)
    axes[0].legend(loc="upper right", fontsize=6.0, ncol=2, columnspacing=0.8)
    _save(fig, "fig_heldout_quartiles")


def main() -> None:
    theory, longit = _load("summary_theory_verification"), _load("summary_longitudinal_nc1")
    spec, unified = _load("summary_icml_spectral_and_cert"), _load("summary_icml_unified_metrics")
    ext = _maybe("summary_icml_external_teachers")
    fig1_mechanism(theory)
    fig_value(_load("summary_icml_label_value"), _load("summary_icml_label_value_transition"), _maybe("summary_icml_label_value_external"))
    fig_total(_load("summary_icml_total_bytes"))
    fig2_predictor(longit, theory, ext)
    fig3_lowrate(spec, unified)
    fig4_state(unified)
    fig5_students(unified)
    fig_students(_load("summary_icml_final_matrix"), _load("summary_icml_final_matrix_stats"))
    fig_shared(_load("summary_icml_shared_floor"), _load("summary_icml_error_transfer"))
    fig_intervention({"bt_r8x4_": _load("summary_icml_r32x4_lowrate_45k")["candidates"], "bt_r20_": _load("summary_icml_r56_breakthroughs_45k")["candidates"]})
    fig6_headless(spec, unified)
    fig7_prospective()
    make_fig_architecture()
    fig_epoch_trajectories(longit)
    fig_sparse_floor(theory, spec)
    fig_heldout_quartiles(_load("summary_icml_mechanistic_cpu"))


if __name__ == "__main__":
    main()
