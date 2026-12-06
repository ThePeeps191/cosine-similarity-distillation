"""Pre-Colab Local Mac M6 Refinement Suite (A1, A2, B1, B2 — Serial MPS Execution).

Runs all four planned pre-Colab local experiments serially on Apple Silicon MPS
(never concurrently, avoiding MPS contention) with per-run skip-if-exists JSON
checkpoints:

  A1 : Matched-seed val-selected `orth_cos` Dual (r=64, 200 ep) on original seeds
       [42, 123, 456], placing headline Dual on the exact same 3 seeds as the
       FP32-Dual Oracles, DIST, DKD, FitNet, CRD, and RKD (~82 min).
  A2 : (A2a) Zero-training-cost non-strawman compression diagnostic comparing
       1-bit SimHash vs Random INT8, PCA+INT8, 2-bit/4-bit uniform scalar
       quantization, and Product Quantization (PQ) at identical byte budgets on
       ResNet-56 (8 B/img) and BGE-large (16 & 32 B/sent) (~1 min).
       (A2b) Within-class-shuffled-sketch control (Dual `orth_cos`, 200 ep,
       seeds [42, 123, 456]): permutes teacher features strictly within each
       ground-truth CIFAR-100 class before sketching, proving the 1-bit table
       transfers instance-level geometry beyond class labels (~82 min).
  B1 : Complete 3-seed [42, 123, 456] coverage on Table 6A's single-seed
       ablations (KL-only, MSE-only, Gaussian-R, 100 ep; seed 42 already on
       disk, runs 6 missing seeds ~78 min).
  B2 : STL-10 (64x64) Table 4 Final-Epoch + Best-Epoch rerun across the 5 core
       methods (baseline, kd_online, sp_online, simhash_r64, dual_cos_r64) on
       3 seeds [42, 123, 456] for 150 epochs (~2.2 hr).

Usage:
    python scripts/run_pre_colab_local_suite.py --stages A1 A2 B1 B2
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import os
import time
from typing import Any

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    charikar_cosine_matrix,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.data import FastCIFAR100TensorLoader
from simhash_csd.models import get_model
from simhash_csd.trainer import prepare_teacher_cache, train_student
from simhash_csd.utils import empty_cache, format_bytes, set_seed, sync_device
from scripts.run_imagenet_colab import _pq_reconstruct_unit
from scripts.run_stl10_bench import STL_MEAN, STL_STD, _eval_stl, _load_stl10_tensors


def _run_if_missing(
    config: Config,
    teacher_data: dict[str, Any],
    tag: str,
    seed: int,
    epochs: int,
    **kwargs: Any,
) -> dict[str, Any]:
    hist_path = os.path.join(config.results_dir, f"{tag}_resnet20_s{seed}_e{epochs}_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            h = json.load(f)
        print(
            f"[SKIP] {tag} s{seed} e{epochs} -> Final {h['last_test_acc']:.2f}% | "
            f"Best {h['best_test_acc']:.2f}% | TTA {h['tta_test_acc']:.2f}%",
            flush=True,
        )
        return h
    return train_student(
        config=config,
        student_arch="resnet20",
        teacher_arch="resnet56",
        teacher_data=teacher_data,
        epochs=epochs,
        seed=seed,
        tag=tag,
        save_ckpt=False,
        **kwargs,
    )


def _pack(runs: list[dict[str, Any]]) -> dict[str, Any]:
    lasts = [float(r["last_test_acc"]) for r in runs]
    bests = [float(r["best_test_acc"]) for r in runs]
    ttas = [float(r["tta_test_acc"]) for r in runs]
    return {
        "n": len(runs),
        "final_mean": round(float(np.mean(lasts)), 2),
        "final_std": round(float(np.std(lasts, ddof=1)), 2) if len(runs) > 1 else 0.0,
        "best_mean": round(float(np.mean(bests)), 2),
        "best_std": round(float(np.std(bests, ddof=1)), 2) if len(runs) > 1 else 0.0,
        "tta_mean": round(float(np.mean(ttas)), 2),
        "per_seed_final": [round(x, 2) for x in lasts],
        "per_seed_best": [round(x, 2) for x in bests],
        "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        "storage_str": runs[0].get("storage_str", "0 B"),
    }


def _paired_welch(a: list[float], b: list[float]) -> dict[str, float]:
    aa, bb = np.array(a, dtype=float), np.array(b, dtype=float)
    diff = float(np.mean(aa - bb))
    _, wp = stats.ttest_ind(aa, bb, equal_var=False)
    _, pp = stats.ttest_rel(aa, bb)
    return {"delta_pp": round(diff, 2), "welch_p": round(float(wp), 5), "paired_p": round(float(pp), 5)}


# ============================================================================
# Stage A1: Matched-Seed orth_cos Dual on Original Seeds [42, 123, 456] (200 ep)
# ============================================================================

def stage_a1_matched_orig3(config: Config) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("STAGE A1: MATCHED-SEED valsel_dual_r64 (orth_cos) ON ORIGINAL SEEDS [42, 123, 456] (200 ep)")
    print("=" * 96, flush=True)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    seeds = [42, 123, 456]
    dual_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0,
    )
    runs = [_run_if_missing(config, td56, tag="valsel_dual_r64", seed=s, epochs=200, **dual_kw) for s in seeds]
    dual_st = _pack(runs)

    # Compare against already-completed original-3 runs on the exact same seeds [42, 123, 456]
    comparators = {
        "baseline": "baseline",
        "rel_only_r64": "simhash_r64",
        "dual_mse_r64": "simhash_bg_r64",
        "sp_online": "sp_online",
        "kd_online": "kd_online",
        "dkd_online": "dkd_online_b2",
        "fitnet_online": "fitnet_online",
        "dist_online": "dist_online_t2",
        "fp32_dual_online": "sp_dual_online",
    }
    comps: dict[str, Any] = {}
    for label, ctag in comparators.items():
        paths = [os.path.join(config.results_dir, f"{ctag}_resnet20_s{s}_e200_history.json") for s in seeds]
        if all(os.path.exists(p) for p in paths):
            ch = [json.load(open(p)) for p in paths]
            c_last = [float(h["last_test_acc"]) for h in ch]
            c_best = [float(h["best_test_acc"]) for h in ch]
            comps[label] = {
                "final_mean": round(float(np.mean(c_last)), 2),
                "final_std": round(float(np.std(c_last, ddof=1)), 2),
                "best_mean": round(float(np.mean(c_best)), 2),
                "dual_vs_comp_final": _paired_welch(dual_st["per_seed_final"], c_last),
                "dual_vs_comp_best": _paired_welch(dual_st["per_seed_best"], c_best),
            }
        else:
            missing = [p for p in paths if not os.path.exists(p)]
            print(f"[A1 WARN] Missing comparator '{label}' ({ctag}): {missing}", flush=True)

    out = {"seeds": seeds, "valsel_dual_cos_orig3": dual_st, "matched_comparisons": comps}
    out_path = os.path.join(config.results_dir, "summary_a1_valsel_dual_orig3.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(
        f"\n[A1 DONE] valsel_dual_r64 (orig-3): Final {dual_st['final_mean']:.2f} +/- {dual_st['final_std']:.2f}% | "
        f"Best {dual_st['best_mean']:.2f} +/- {dual_st['best_std']:.2f}% | TTA {dual_st['tta_mean']:.2f}%",
        flush=True,
    )
    return out


# ============================================================================
# Stage A2a: Non-Strawman Compression Diagnostics (PCA+INT8, 2-bit/4-bit, PQ/OPQ)
# ============================================================================

def _quant_kbit_uniform(x: torch.Tensor, bits: int) -> torch.Tensor:
    """True 2^b-level symmetric mid-rise uniform scalar quantization (zero dead zone)."""
    n_levels = float(1 << bits)
    xmax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = (2.0 * xmax) / n_levels
    idx = torch.clamp(torch.floor((x + xmax) / step), 0.0, n_levels - 1.0)
    x_hat = -xmax + (idx + 0.5) * step
    return F.normalize(x_hat, p=2, dim=1)


def _opq_fit_and_reconstruct(
    x_fit: torch.Tensor,
    x_eval: torch.Tensor,
    n_subspaces: int,
    n_centroids: int = 256,
    n_pq_iters: int = 12,
    n_opq_iters: int = 3,
    seed: int = 42,
) -> torch.Tensor:
    """Real OPQ (Ge et al., CVPR 2013): eigenvalue-balanced PCA init + iterative Procrustes-PQ."""
    C = x_fit.shape[1]
    assert C % n_subspaces == 0, f"C={C} must be divisible by M={n_subspaces}"
    d_sub = C // n_subspaces

    # Step 1 (OPQ-P init): eigenvalue-balanced greedy assignment of PCA axes across M subspaces
    xc = x_fit - x_fit.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / max(1, x_fit.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.double())
    order = torch.argsort(eigvals, descending=True)
    eigvals = eigvals[order].clamp(min=1e-12)
    eigvecs = eigvecs[:, order].float()

    buckets: list[list[int]] = [[] for _ in range(n_subspaces)]
    log_prod = [0.0] * n_subspaces
    for idx in range(C):
        lv = float(torch.log(eigvals[idx]))
        best_m = min((m for m in range(n_subspaces) if len(buckets[m]) < d_sub), key=lambda m: log_prod[m])
        buckets[best_m].append(idx)
        log_prod[best_m] += lv
    perm = [i for b in buckets for i in b]
    R = eigvecs[:, perm].contiguous()

    # Step 2 (OPQ-NP): alternating PQ encoding + orthogonal Procrustes SVD rotation
    n_proc = min(x_fit.shape[0], 16384)
    gen = torch.Generator().manual_seed(seed + 777)
    proc_idx = torch.randperm(x_fit.shape[0], generator=gen)[:n_proc]
    x_proc = x_fit[proc_idx]

    for it in range(n_opq_iters):
        y_hat = _pq_reconstruct_unit(
            x_fit @ R, x_proc @ R,
            n_subspaces=n_subspaces, n_centroids=n_centroids,
            n_iters=max(6, n_pq_iters // 2), seed=seed + 31 * it,
        )
        # Keep scale matched to x_proc before Procrustes SVD
        U, _, Vt = torch.linalg.svd((x_proc.T @ y_hat).double(), full_matrices=False)
        R = (U @ Vt).float().contiguous()

    # Final PQ reconstruction in the learned OPQ basis (cosines are invariant to orthogonal R)
    return _pq_reconstruct_unit(
        x_fit @ R, x_eval @ R,
        n_subspaces=n_subspaces, n_centroids=n_centroids,
        n_iters=n_pq_iters, seed=seed + 999,
    )


def _eval_gram_methods(
    u_all: torch.Tensor,
    budget_bits: int,
    tau: float,
    batch_size: int = 128,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    N, C_T = u_all.shape
    n_sub = (min(N, 2048) // batch_size) * batch_size
    off_mask = ~torch.eye(n_sub, dtype=torch.bool)
    n_batches = n_sub // batch_size
    eye = torch.eye(batch_size, dtype=torch.bool)

    def _score(G_hat: torch.Tensor, G_true: torch.Tensor) -> dict[str, float]:
        mae = float((G_hat[off_mask] - G_true[off_mask]).abs().mean())
        mse = float(((G_hat[off_mask] - G_true[off_mask]) ** 2).mean())
        sw_mses = []
        for bi in range(n_batches):
            sl = slice(bi * batch_size, (bi + 1) * batch_size)
            gt = G_true[sl, sl]
            w = torch.softmax(gt.masked_fill(eye, -1e9) / tau, dim=1)
            sw_mses.append(float((w * (G_hat[sl, sl] - gt) ** 2).sum(dim=1).mean()))
        return {"mae": mae, "mse": mse, "sw_mse": float(np.mean(sw_mses))}

    per_method: dict[str, list[dict[str, float]]] = {}
    etas: dict[str, float] = {}

    def _rec(name: str, sc: dict[str, float]) -> None:
        per_method.setdefault(name, []).append(sc)

    n_subspaces = budget_bits // 8
    for s_idx, seed in enumerate(seeds):
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(N, generator=gen)
        eval_idx = perm[:n_sub]
        fit_idx = perm[n_sub:]  # All non-eval rows (zero overlap!)
        u_sub = u_all[eval_idx]
        u_fit = u_all[fit_idx]
        G_true = u_sub @ u_sub.T

        # 1. 1-bit SimHash (Haar RandOrth and PCA+RandOrth)
        R_1b_rand = make_random_matrix(C_T, budget_bits, seed=seed, orthogonal=True)
        s1_rand = dequantize_fingerprints(quantize_fingerprints(u_sub @ R_1b_rand, mode="1bit"))
        _rec("1bit_randorth", _score(charikar_cosine_matrix(s1_rand), G_true))

        if budget_bits < C_T:
            R_1b_pca, eta = make_pca_rand_orth_matrix(u_fit, budget_bits, seed=seed, max_fit=min(len(u_fit), 50000))
            s1_pca = dequantize_fingerprints(quantize_fingerprints(u_sub @ R_1b_pca, mode="1bit"))
            _rec("1bit_pca_randorth", _score(charikar_cosine_matrix(s1_pca), G_true))
            etas["1bit_pca_randorth"] = round(float(eta), 4)

        # 2. Multi-bit 2^b-level mid-rise uniform scalar baselines (ignoring per-row scale bytes -> generous!)
        for b, name in ((2, "2bit"), (4, "4bit"), (8, "int8")):
            r_b = max(2, budget_bits // b)
            if r_b <= C_T:
                R_rand = make_random_matrix(C_T, r_b, seed=seed, orthogonal=True)
                z_rand = _quant_kbit_uniform(u_sub @ R_rand, bits=b)
                _rec(f"{name}_rand_r{r_b}", _score(z_rand @ z_rand.T, G_true))

                R_pca, eta_b = make_pca_rand_orth_matrix(u_fit, r_b, seed=seed, max_fit=min(len(u_fit), 50000))
                z_pca = _quant_kbit_uniform(u_sub @ R_pca, bits=b)
                _rec(f"{name}_pca_r{r_b}", _score(z_pca @ z_pca.T, G_true))
                etas[f"{name}_pca_r{r_b}"] = round(float(eta_b), 4)

        # 3. PQ and Real OPQ fit on ALL non-eval rows (up to 47,952 rows, 256 centroids/subspace)
        u_pq = _pq_reconstruct_unit(u_fit, u_sub, n_subspaces=n_subspaces, n_centroids=256, n_iters=12, seed=seed)
        _rec(f"pq_{n_subspaces}x8", _score(u_pq @ u_pq.T, G_true))

        u_opq = _opq_fit_and_reconstruct(u_fit, u_sub, n_subspaces=n_subspaces, n_centroids=256, n_pq_iters=12, n_opq_iters=3, seed=seed)
        _rec(f"opq_{n_subspaces}x8", _score(u_opq @ u_opq.T, G_true))

    res: dict[str, Any] = {
        "C_T": C_T,
        "budget_bits": budget_bits,
        "budget_bytes": budget_bits // 8,
        "tau": tau,
        "n_subsets": len(seeds),
        "n_eval_per_subset": n_sub,
        "n_fit_per_subset": int(N - n_sub),
    }
    for mname, rows in per_method.items():
        entry: dict[str, Any] = {}
        for k in ("mae", "mse", "sw_mse"):
            vals = [r[k] for r in rows]
            entry[k] = round(float(np.mean(vals)), 5)
            entry[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0
        if mname in etas:
            entry["eta_r"] = etas[mname]
        res[mname] = entry
    return res


def stage_a2a_compression_diagnostics(config: Config) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("STAGE A2a: NON-STRAWMAN COMPRESSION DIAGNOSTICS (1-bit vs 2b/4b/8b Rand & PCA vs PQ/OPQ)")
    print("=" * 96, flush=True)
    out: dict[str, Any] = {}

    r56_path = os.path.join(config.results_dir, "teacher_resnet56_feats_n8.pt")
    if os.path.exists(r56_path):
        d = torch.load(r56_path, map_location="cpu", weights_only=False)
        u56 = center_and_normalize(d["l3"].float())
        out["resnet56_8B"] = _eval_gram_methods(u56, budget_bits=64, tau=0.15, batch_size=128)
        print("[ResNet-56 8 B/img]", json.dumps(out["resnet56_8B"], indent=2), flush=True)

    nlp_path = os.path.join(config.results_dir, "nlp_bge_large_cache_50000.pt")
    if os.path.exists(nlp_path):
        d = torch.load(nlp_path, map_location="cpu", weights_only=False)
        u_bge = center_and_normalize(d["teacher_feats_fp16"].float())
        out["bge_large_16B"] = _eval_gram_methods(u_bge, budget_bits=128, tau=0.07, batch_size=128)
        out["bge_large_32B"] = _eval_gram_methods(u_bge, budget_bits=256, tau=0.07, batch_size=128)
        print("[BGE-large 32 B/sent]", json.dumps(out["bge_large_32B"], indent=2), flush=True)

    out_path = os.path.join(config.results_dir, "summary_a2a_compression_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


# ============================================================================
# Stage A2b: Within-Class-Shuffled-Sketch Control (3 seeds [42,123,456], 200 ep)
# ============================================================================

def _within_class_shuffle_teacher_data(td: dict[str, torch.Tensor], seed: int = 2026) -> dict[str, torch.Tensor]:
    """Permute teacher feature rows strictly WITHIN each ground-truth class (derangement).

    Preserves 100% of class membership & class-level feature distribution while destroying
    instance-specific dark knowledge (pose, background, fine-grained inter-class proximity).
    """
    labels = td["labels"].cpu().numpy()
    perm = np.arange(len(labels))
    rng = np.random.RandomState(seed)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        shuf = idx.copy()
        rng.shuffle(shuf)
        # Ensure zero fixed points (derangement within class)
        fixed = np.where(shuf == idx)[0]
        for fi in fixed:
            swap = (fi + 1) % len(shuf)
            shuf[fi], shuf[swap] = shuf[swap], shuf[fi]
        perm[idx] = shuf
    assert np.all(labels[perm] == labels), "Class labels must remain 100% identical!"
    assert np.all(perm != np.arange(len(labels))), "Must be a true derangement!"

    out = dict(td)
    perm_t = torch.from_numpy(perm)
    out["l3"] = td["l3"][perm_t].clone()
    if "l2" in td:
        out["l2"] = td["l2"][perm_t].clone()
    return out


def stage_a2b_within_class_shuffled_control(config: Config, a1_out: dict[str, Any] | None = None) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("STAGE A2b: WITHIN-CLASS-SHUFFLED-SKETCH CONTROL (Dual orth_cos, 200 ep, seeds [42, 123, 456])")
    print("=" * 96, flush=True)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    td56_shuf = _within_class_shuffle_teacher_data(td56, seed=2026)
    seeds = [42, 123, 456]
    dual_kw = dict(
        method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
        use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20,
        bussgang_mode="orth_cos", lam_bussgang=5.0, bussgang_orth_weight=1.0,
    )
    runs = [_run_if_missing(config, td56_shuf, tag="ctrl_within_class_shuf_dual_r64", seed=s, epochs=200, **dual_kw) for s in seeds]
    shuf_st = _pack(runs)

    out: dict[str, Any] = {"seeds": seeds, "within_class_shuffled_dual": shuf_st}
    if a1_out and "valsel_dual_cos_orig3" in a1_out:
        unshuf = a1_out["valsel_dual_cos_orig3"]
        out["unshuffled_dual"] = unshuf
        out["unshuffled_minus_shuffled_final"] = _paired_welch(unshuf["per_seed_final"], shuf_st["per_seed_final"])
        out["unshuffled_minus_shuffled_best"] = _paired_welch(unshuf["per_seed_best"], shuf_st["per_seed_best"])

    out_path = os.path.join(config.results_dir, "summary_a2b_within_class_shuffled.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"\n[A2b DONE] Within-class shuffled Dual: Final {shuf_st['final_mean']:.2f} +/- {shuf_st['final_std']:.2f}% | "
        f"Best {shuf_st['best_mean']:.2f} +/- {shuf_st['best_std']:.2f}%",
        flush=True,
    )
    if "unshuffled_minus_shuffled_final" in out:
        print(f"  Instance-level gain (Unshuffled - Shuffled, Final): {out['unshuffled_minus_shuffled_final']}", flush=True)
    return out


# ============================================================================
# Stage B1: Complete 3-Seed Coverage on Table 6A Single-Seed Ablations (100 ep)
# ============================================================================

def stage_b1_table6a_3seed(config: Config) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("STAGE B1: COMPLETE 3-SEED COVERAGE FOR TABLE 6A (Gaussian-R, MSE-only, KL-only, 100 ep)")
    print("=" * 96, flush=True)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    seeds = [42, 123, 456]

    specs = [
        ("simhash_r64_gaussian", dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=False, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15, warmup_epochs=10,
        )),
        ("simhash_r64_mse_only", dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15,
            rel_kl_weight=0.0, rel_mse_weight=1.0, warmup_epochs=10,
        )),
        ("simhash_r64_kl_only", dict(
            method="csd_rel", r=64, quant="1bit", orthogonal=True, center=True,
            use_multi_layer=False, lam_rel=5.0, tau_rel=0.15,
            rel_kl_weight=1.0, rel_mse_weight=0.0, warmup_epochs=10,
        )),
    ]

    out: dict[str, Any] = {"seeds": seeds, "methods": {}}
    for tag, kw in specs:
        runs = [_run_if_missing(config, td56, tag=tag, seed=s, epochs=100, **kw) for s in seeds]
        out["methods"][tag] = _pack(runs)

    # Compare against clean 3-seed Reference 1-bit r=64 (s42=csd_rel_1bit, s123/456=simhash_r64_strong)
    ref_paths = [
        os.path.join(config.results_dir, "csd_rel_1bit_resnet20_s42_e100_history.json"),
        os.path.join(config.results_dir, "simhash_r64_strong_resnet20_s123_e100_history.json"),
        os.path.join(config.results_dir, "simhash_r64_strong_resnet20_s456_e100_history.json"),
    ]
    if all(os.path.exists(p) for p in ref_paths):
        ref_runs = [json.load(open(p)) for p in ref_paths]
        ref_st = _pack(ref_runs)
        out["ref_1bit_r64_clean"] = ref_st
        out["deltas_vs_ref_final"] = {
            tag: _paired_welch(st["per_seed_final"], ref_st["per_seed_final"])
            for tag, st in out["methods"].items()
        }

    out_path = os.path.join(config.results_dir, "summary_b1_table6a_3seed.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n[B1 DONE] Table 6A 3-seed Final-Epoch summary:", flush=True)
    for tag, st in out["methods"].items():
        print(f"  {tag:<22s} | Final {st['final_mean']:.2f} +/- {st['final_std']:.2f}% | Best {st['best_mean']:.2f} +/- {st['best_std']:.2f}%", flush=True)
    return out


# ============================================================================
# Stage B2: STL-10 Table 4 Final-Epoch + Best-Epoch Core 5 Methods (150 ep)
# ============================================================================

def stage_b2_stl10_final_epoch(config: Config, epochs: int = 150) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("STAGE B2: STL-10 TABLE 4 FINAL-EPOCH RERUN (5 core methods x 3 seeds [42, 123, 456], 150 ep)")
    print("=" * 96, flush=True)
    device = config.device
    x_tr, y_tr, x_te, y_te = _load_stl10_tensors(img_size=64)
    t_ckpt = os.path.join(config.results_dir, "stl10_teacher_resnet56.pth")
    feat_path = os.path.join(config.results_dir, "stl10_teacher_feats.pt")
    t_info = json.load(open(os.path.join(config.results_dir, "stl10_teacher_resnet56_history.json")))
    tdata = torch.load(feat_path, map_location="cpu", weights_only=False)

    f3_c = F.normalize(tdata["l3"].float() - tdata["l3"].float().mean(0, keepdim=True), dim=1)
    R64 = make_random_matrix(64, 64, seed=42, orthogonal=True)
    pack = quantize_fingerprints(f3_c @ R64, mode="1bit")
    sbytes = compute_pack_bytes(pack) + 4
    signs = dequantize_fingerprints(pack, device=device)

    methods = [
        ("baseline", 0),
        ("kd_online", t_info["size_bytes"]),
        ("sp_online", t_info["size_bytes"]),
        ("simhash_r64", sbytes),
        ("dual_cos_r64", sbytes),
    ]
    seeds = [42, 123, 456]
    out: dict[str, Any] = {"epochs": epochs, "seeds": seeds, "methods": {}}

    for mkey, sb in methods:
        lasts, bests, secs = [], [], []
        for seed in seeds:
            out_j = os.path.join(config.results_dir, f"stl10_finalep_{mkey}_s{seed}_e{epochs}.json")
            if os.path.exists(out_j):
                h = json.load(open(out_j))
                lasts.append(float(h["last_acc"]))
                bests.append(float(h["best_acc"]))
                secs.append(float(h["sec_per_epoch"]))
                print(f"[SKIP STL-10 FinalEp] {mkey} s{seed}: Final {h['last_acc']:.2f}% | Best {h['best_acc']:.2f}%", flush=True)
                continue

            set_seed(seed)
            raw_s = get_model("resnet20", num_classes=10).to(device)
            s_model = torch.compile(raw_s) if config.use_compile and device.type in ("cuda", "mps") else raw_s
            bg_proj = BussgangProjector(64, 64).to(device) if mkey == "dual_cos_r64" else None
            params = list(raw_s.parameters()) + (list(bg_proj.parameters()) if bg_proj is not None else [])
            opt = optim.SGD(params, lr=0.1, momentum=0.9, weight_decay=5e-4)
            sched = CosineAnnealingLR(opt, T_max=epochs)
            tr_loader = FastCIFAR100TensorLoader(
                x_tr, y_tr, STL_MEAN, STL_STD, batch_size=64, shuffle=True, augment=True,
                return_index=True, device=device,
            )

            online_t = None
            if mkey in ("kd_online", "sp_online"):
                online_t = get_model("resnet56", num_classes=10).to(device)
                online_t.load_state_dict(torch.load(t_ckpt, map_location=device, weights_only=True))
                online_t.eval()
                for p in online_t.parameters():
                    p.requires_grad = False

            ema_s = torch.zeros(1, 64, device=device)
            ema_t = torch.zeros(1, 64, device=device)
            ema_init = False
            ema_t_init = False
            best_acc, last_acc = 0.0, 0.0
            ep_times: list[float] = []

            for ep in range(1, epochs + 1):
                sync_device(device)
                t_ep = time.time()
                s_model.train()
                if bg_proj is not None:
                    bg_proj.train()
                warm = min(1.0, ep / 15.0)
                for bx, by, bidx in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                        logits, l3 = s_model(bx, return_features=True)
                        f3 = F.adaptive_avg_pool2d(l3.float(), (1, 1)).flatten(1)
                    logits_f = logits.float()

                    with torch.no_grad():
                        bm = f3.mean(0, keepdim=True)
                        if not ema_init:
                            ema_s.copy_(bm)
                            ema_init = True
                        else:
                            ema_s.mul_(0.9).add_(bm, alpha=0.1)

                    if mkey == "baseline":
                        loss = F.cross_entropy(logits_f, by)
                    elif mkey == "kd_online":
                        assert online_t is not None
                        with torch.no_grad():
                            with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                                t_lg = online_t(bx).float()
                        ce = F.cross_entropy(logits_f, by)
                        kd = F.kl_div(F.log_softmax(logits_f / 4.0, dim=1), F.softmax(t_lg / 4.0, dim=1), reduction="batchmean") * 16.0
                        loss = 0.1 * ce + 0.9 * kd
                    elif mkey == "sp_online":
                        assert online_t is not None
                        with torch.no_grad():
                            with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                                _, tl3 = online_t(bx, return_features=True)
                            tf3 = F.adaptive_avg_pool2d(tl3.float(), (1, 1)).flatten(1)
                            tm = tf3.mean(0, keepdim=True)
                            if not ema_t_init:
                                ema_t.copy_(tm)
                                ema_t_init = True
                            else:
                                ema_t.mul_(0.9).add_(tm, alpha=0.1)
                            tn = center_and_normalize(tf3, ema_t)
                        ce = F.cross_entropy(logits_f, by)
                        sn = center_and_normalize(f3, ema_s)
                        loss = ce + (5.0 * warm) * csd_jl_relational_loss(sn, tn, is_1bit=False, tau=0.15)
                    elif mkey == "simhash_r64":
                        ce = F.cross_entropy(logits_f, by)
                        sn = center_and_normalize(f3, ema_s)
                        loss = ce + (5.0 * warm) * csd_jl_relational_loss(sn, signs[bidx], is_1bit=True, tau=0.15)
                    else:  # dual_cos_r64
                        assert bg_proj is not None
                        ce = F.cross_entropy(logits_f, by)
                        sn = center_and_normalize(f3, ema_s)
                        t_b = signs[bidx]
                        l_rel = csd_jl_relational_loss(sn, t_b, is_1bit=True, tau=0.15, kl_weight=1.0, mse_weight=1.0)
                        l_bg = bussgang_1bit_loss(bg_proj, sn, t_b, mode="orth_cos", orth_weight=1.0)
                        loss = ce + (warm * (5.0 * l_rel + 5.0 * l_bg))

                    loss.backward()
                    opt.step()
                sched.step()
                sync_device(device)
                ep_times.append(time.time() - t_ep)
                acc = _eval_stl(raw_s, x_te, y_te, device)
                last_acc = acc
                if acc > best_acc:
                    best_acc = acc
                if ep == 1 or ep % 50 == 0 or ep == epochs:
                    print(f"[STL-10 {mkey} s{seed}] Ep {ep:3d}/{epochs} | Test {acc:.2f}% | Best {best_acc:.2f}%", flush=True)

            sec_ep = float(np.mean(ep_times[1:])) if len(ep_times) > 1 else ep_times[0]
            rec = {"method": mkey, "seed": seed, "last_acc": last_acc, "best_acc": best_acc, "sec_per_epoch": sec_ep, "storage_bytes": sb}
            with open(out_j, "w") as f:
                json.dump(rec, f, indent=2)
            lasts.append(last_acc)
            bests.append(best_acc)
            secs.append(sec_ep)
            del raw_s, s_model, bg_proj, online_t
            empty_cache(device)

        out["methods"][mkey] = {
            "final_mean": round(float(np.mean(lasts)), 2),
            "final_std": round(float(np.std(lasts, ddof=1)), 2),
            "best_mean": round(float(np.mean(bests)), 2),
            "best_std": round(float(np.std(bests, ddof=1)), 2),
            "per_seed_final": [round(x, 2) for x in lasts],
            "per_seed_best": [round(x, 2) for x in bests],
            "sec_per_epoch": round(float(np.mean(secs)), 2),
            "storage_str": format_bytes(sb),
        }

    out_path = os.path.join(config.results_dir, "summary_b2_stl10_final_epoch.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n[B2 DONE] STL-10 Final-Epoch summary:", flush=True)
    for mkey, st in out["methods"].items():
        print(f"  {mkey:<14s} | Final {st['final_mean']:.2f} +/- {st['final_std']:.2f}% | Best {st['best_mean']:.2f} +/- {st['best_std']:.2f}% | {st['sec_per_epoch']:.2f}s/ep", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-Colab Local Mac M6 Suite (A1, A2, B1, B2)")
    p.add_argument("--stages", nargs="+", default=["A1", "A2", "B1", "B2"], choices=["A1", "A2a", "A2b", "A2", "B1", "B2"])
    p.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback (disabled by default to prevent silent 4x slowdown)")
    args = p.parse_args()

    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype}) | Compile: {cfg.use_compile}", flush=True)
    if cfg.device.type not in ("mps", "cuda") and not args.allow_cpu:
        raise RuntimeError(f"Accelerator not available (got {cfg.device}). Refusing silent CPU fallback!")

    stages = []
    for s in args.stages:
        if s == "A2":
            stages.extend(["A2a", "A2b"])
        else:
            stages.append(s)

    t0 = time.time()
    summary: dict[str, Any] = {}
    a1_res = None

    if "A2a" in stages:
        summary["A2a"] = stage_a2a_compression_diagnostics(cfg)
    if "A1" in stages:
        a1_res = stage_a1_matched_orig3(cfg)
        summary["A1"] = a1_res
    if "A2b" in stages:
        summary["A2b"] = stage_a2b_within_class_shuffled_control(cfg, a1_out=a1_res)
    if "B1" in stages:
        summary["B1"] = stage_b1_table6a_3seed(cfg)
    if "B2" in stages:
        summary["B2"] = stage_b2_stl10_final_epoch(cfg)

    summary["total_wall_hours"] = round((time.time() - t0) / 3600.0, 2)
    out_path = os.path.join(cfg.results_dir, "summary_pre_colab_local_suite.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL REQUESTED STAGES COMPLETE in {summary['total_wall_hours']:.2f}h -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
