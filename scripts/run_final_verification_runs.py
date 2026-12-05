"""Final Pre-ImageNet Verification Suite:
  1. ``nlp_mps_cleanup`` : Re-run the 4 older CPU-fallback NLP seeds (s42, s123 of
     dual_pca_r256_l050 & dual_pca_r128_l100) on Apple M6 MPS so all 5/5 seeds of
     every NLP method run on one identical backend (~18s/ep), plus screen orth_cos
     on STS-B dev (2 seeds) for complete dev-grid transparency.
  2. ``fresh5_matched``  : Run Online SP (Oracle), Online KD (Hinton), and
     Student-only CE on the exact same 5 fresh unseen CIFAR-100 seeds
     [2025, 2026, 2027, 2028, 2029] (200 epochs) as Val-Selected Dual Cos and
     Rel-Only SimHash-CSD, computing exact paired & Welch tests and TOST
     equivalence on BOTH Final-Epoch Top-1 (primary, zero test peeking) and
     Best-Epoch Top-1.

Usage:
    PYTHONPATH=src:. .venv/bin/python scripts/run_final_verification_runs.py --stage nlp_mps_cleanup
    PYTHONPATH=src:. .venv/bin/python scripts/run_final_verification_runs.py --stage fresh5_matched
    PYTHONPATH=src:. .venv/bin/python scripts/run_final_verification_runs.py --stage all
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

_os.environ.setdefault("HF_HUB_OFFLINE", "1")
_os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import argparse
import json
import math
import os
from typing import Any

import numpy as np
from scipy import stats

from simhash_csd.config import Config
from simhash_csd.trainer import prepare_teacher_cache, train_student
from scripts.run_nlp_bge_bench import prepare_nlp_cache
from scripts.run_nlp_val_and_oracles import load_stsb_dev, train_nlp_dev_run


def _welch_and_paired(a: list[float], b: list[float], delta: float = 0.50) -> dict[str, Any]:
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = float(xa.mean() - xb.mean())
    va, vb = float(xa.var(ddof=1)), float(xb.var(ddof=1))
    se = math.sqrt(va / len(xa) + vb / len(xb))
    if se == 0.0:
        return {"delta_pp": diff, "ci95": [diff, diff], "welch_p": 1.0, "paired_p": 1.0, "tost_050_p": 0.0}
    df = (va / len(xa) + vb / len(xb)) ** 2 / (
        (va / len(xa)) ** 2 / (len(xa) - 1) + (vb / len(xb)) ** 2 / (len(xb) - 1)
    )
    t_crit = float(stats.t.ppf(0.975, df))
    welch_p = float(2.0 * (1.0 - stats.t.cdf(abs(diff) / se, df)))
    p_tost = float(max(1.0 - stats.t.cdf((diff + delta) / se, df), stats.t.cdf((diff - delta) / se, df)))
    paired_p = float(stats.ttest_rel(xa, xb).pvalue) if len(xa) == len(xb) else float("nan")
    return {
        "delta_pp": round(diff, 4),
        "ci95": [round(diff - t_crit * se, 4), round(diff + t_crit * se, 4)],
        "welch_p": round(welch_p, 6),
        "paired_p": round(paired_p, 6),
        "tost_050_p": round(p_tost, 6),
    }


def _pack_nlp(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_seeds": len(runs),
        "dev_spearman_mean": float(np.mean([r["dev_spearman"] for r in runs])),
        "dev_spearman_std": float(np.std([r["dev_spearman"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "dev_pearson_mean": float(np.mean([r["dev_pearson"] for r in runs])),
        "dev_pearson_std": float(np.std([r["dev_pearson"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "test_spearman_mean": float(np.mean([r["test_spearman"] for r in runs])),
        "test_spearman_std": float(np.std([r["test_spearman"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "test_pearson_mean": float(np.mean([r["test_pearson"] for r in runs])),
        "test_pearson_std": float(np.std([r["test_pearson"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        "storage_str": runs[0]["storage_str"],
        "compression_vs_teacher": float(runs[0]["compression_vs_teacher"]),
        "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
        "per_seed_sec_per_epoch": [round(float(r["sec_per_epoch"]), 2) for r in runs],
        "per_seed_test_spearman": [float(r["test_spearman"]) for r in runs],
        "per_seed_test_pearson": [float(r["test_pearson"]) for r in runs],
    }


def stage_nlp_mps_cleanup(config: Config) -> None:
    print("\n" + "=" * 96)
    print(f"STAGE A: NLP UNIFIED-MPS RE-RUN + orth_cos DEV CHECK (device={config.device})")
    print("=" * 96, flush=True)
    cache = prepare_nlp_cache(config, n_train=50000)
    dev_data = load_stsb_dev()

    # 1. Re-run the 4 older CPU-fallback seeds (42, 123) on MPS so all 5/5 seeds run on one identical backend
    rerun_specs = [
        ("dual_pca_r256_l050", dict(mode="simhash", r=256, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.5, bg_loss_mode="orth_mse")),
        ("dual_pca_r128_l100", dict(mode="simhash", r=128, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.0, bg_loss_mode="orth_mse")),
    ]
    for tag, kw in rerun_specs:
        for s in (42, 123):
            p = os.path.join(config.results_dir, f"nlp_dev_{tag}_s{s}_e5.json")
            need = True
            if os.path.exists(p):
                old = json.load(open(p))
                if old.get("sec_per_epoch", 99.0) < 30.0:
                    need = False
                    print(f"[OK-MPS] {tag} s{s} already ran on MPS ({old['sec_per_epoch']:.1f}s/ep)", flush=True)
            if need:
                print(f"[MPS-RERUN] {tag} s{s} (replacing slow CPU-fallback JSON)...", flush=True)
                train_nlp_dev_run(config, cache, dev_data, tag=tag, seed=s, epochs=5, overwrite=True, **kw)

    # Re-aggregate summary_nlp_dev_selected.json from all per-seed JSONs
    sum_path = os.path.join(config.results_dir, "summary_nlp_dev_selected.json")
    summary = json.load(open(sum_path))
    for tag in ("dual_pca_r256_l050", "dual_pca_r128_l100"):
        runs5 = [json.load(open(os.path.join(config.results_dir, f"nlp_dev_{tag}_s{s}_e5.json"))) for s in (42, 123, 456, 789, 1024)]
        summary["test_results"][tag] = _pack_nlp(runs5)
        summary["dev_selection_2seed"][tag] = _pack_nlp(runs5[:2])
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== UPDATED UNIFIED-MPS NLP 5-SEED RESULTS ===")
    for tag in ("dual_pca_r256_l050", "dual_pca_r128_l100"):
        r = summary["test_results"][tag]
        print(
            f"  {tag:<24s} | Dev Sp={r['dev_spearman_mean']:.2f}±{r['dev_spearman_std']:.2f} | "
            f"Test Sp={r['test_spearman_mean']:.2f}±{r['test_spearman_std']:.2f} | "
            f"Test Pr={r['test_pearson_mean']:.2f}±{r['test_pearson_std']:.2f} | "
            f"s/ep={r['sec_per_epoch']:.1f} {r['per_seed_sec_per_epoch']}"
        )

    # 2. Screen orth_cos on STS-B dev (2 seeds [42, 123]) to document whether orth_cos was tested in the NLP dev grid
    cos_specs = [
        ("dual_pca_r256_l050_cos", dict(mode="simhash", r=256, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.5, bg_loss_mode="orth_cos")),
        ("dual_pca_r256_l100_cos", dict(mode="simhash", r=256, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.0, bg_loss_mode="orth_cos")),
    ]
    cos_out = {}
    for tag, kw in cos_specs:
        runs = [train_nlp_dev_run(config, cache, dev_data, tag=tag, seed=s, epochs=5, **kw) for s in (42, 123)]
        cos_out[tag] = _pack_nlp(runs)
    cos_path = os.path.join(config.results_dir, "summary_nlp_cos_dev_check.json")
    with open(cos_path, "w") as f:
        json.dump(cos_out, f, indent=2)
    print("\n=== NLP orth_cos STS-B DEV CHECK (2 seeds [42, 123]) ===")
    for tag, r in cos_out.items():
        print(
            f"  {tag:<26s} | Dev Sp={r['dev_spearman_mean']:.2f}±{r['dev_spearman_std']:.2f} | "
            f"Test Sp={r['test_spearman_mean']:.2f}±{r['test_spearman_std']:.2f} | "
            f"Test Pr={r['test_pearson_mean']:.2f}±{r['test_pearson_std']:.2f} | {r['sec_per_epoch']:.1f}s/ep"
        )


def _run_cifar_if_missing(config: Config, td: dict[str, Any], tag: str, seed: int, **kw: Any) -> dict[str, Any]:
    p = os.path.join(config.results_dir, f"{tag}_resnet20_s{seed}_e200_history.json")
    if os.path.exists(p):
        h = json.load(open(p))
        print(
            f"[SKIP] {tag} s{seed} -> Final {h['val_acc'][-1]:.2f}% | Best {h['best_test_acc']:.2f}% | "
            f"TTA {h['tta_test_acc']:.2f}% ({h.get('sec_per_epoch', 0.0):.2f}s/ep)",
            flush=True,
        )
        return h
    return train_student(
        config=config,
        student_arch="resnet20",
        teacher_arch="resnet56",
        teacher_data=td,
        epochs=200,
        seed=seed,
        tag=tag,
        save_ckpt=False,
        **kw,
    )


def _pack_cifar(runs: list[dict[str, Any]]) -> dict[str, Any]:
    lasts = [float(r["val_acc"][-1]) for r in runs]
    bests = [float(r["best_test_acc"]) for r in runs]
    ttas = [float(r["tta_test_acc"]) for r in runs]
    return {
        "n_seeds": len(runs),
        "last_mean": float(np.mean(lasts)),
        "last_std": float(np.std(lasts, ddof=1)),
        "per_seed_last": lasts,
        "best_mean": float(np.mean(bests)),
        "best_std": float(np.std(bests, ddof=1)),
        "per_seed_best": bests,
        "tta_mean": float(np.mean(ttas)),
        "tta_std": float(np.std(ttas, ddof=1)),
        "per_seed_tta": ttas,
        "storage_str": runs[0]["storage_str"],
        "sec_per_epoch": float(np.mean([float(r.get("sec_per_epoch", 0.0)) for r in runs])),
    }


def stage_fresh5_matched(config: Config) -> None:
    print("\n" + "=" * 96)
    print(f"STAGE B: MATCHED FRESH 5-SEED [2025..2029] BASELINES (Online SP, Online KD, Student-only CE; device={config.device})")
    print("=" * 96, flush=True)
    td56 = prepare_teacher_cache(config, teacher_arch="resnet56")
    fresh_seeds = [2025, 2026, 2027, 2028, 2029]

    # Load already-completed fresh-5 runs (valsel_dual and rel_only)
    dual_runs = [json.load(open(os.path.join(config.results_dir, f"valsel_dual_r64_resnet20_s{s}_e200_history.json"))) for s in fresh_seeds]
    rel_runs = [json.load(open(os.path.join(config.results_dir, f"simhash_r64_resnet20_s{s}_e200_history.json"))) for s in fresh_seeds]

    out: dict[str, Any] = {
        "fresh_seeds": fresh_seeds,
        "methods": {
            "valsel_dual_r64": _pack_cifar(dual_runs),
            "rel_only_r64": _pack_cifar(rel_runs),
        },
    }
    out_path = os.path.join(config.results_dir, "summary_cifar_fresh5_matched.json")

    specs = [
        ("sp_online", dict(method="sp_online", center=True, lam_rel=5.0, tau_rel=0.15, warmup_epochs=20)),
        ("kd_online", dict(method="kd_online", kd_alpha=0.9, kd_temp=4.0)),
        ("baseline", dict(method="baseline")),
    ]
    for tag, kw in specs:
        runs = [_run_cifar_if_missing(config, td56, tag=tag, seed=s, **kw) for s in fresh_seeds]
        out["methods"][tag] = _pack_cifar(runs)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    # Compute exact matched paired, Welch, and TOST statistics on BOTH Final-Epoch (primary) and Best-Epoch
    m = out["methods"]
    comps = {}
    for target, ref in [
        ("valsel_dual_r64", "baseline"),
        ("valsel_dual_r64", "rel_only_r64"),
        ("valsel_dual_r64", "sp_online"),
        ("valsel_dual_r64", "kd_online"),
        ("rel_only_r64", "sp_online"),
        ("rel_only_r64", "kd_online"),
    ]:
        comps[f"{target}_vs_{ref}"] = {
            "final_epoch": _welch_and_paired(m[target]["per_seed_last"], m[ref]["per_seed_last"], delta=0.50),
            "best_epoch": _welch_and_paired(m[target]["per_seed_best"], m[ref]["per_seed_best"], delta=0.50),
        }
    out["comparisons"] = comps
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== MATCHED FRESH 5-SEED [2025..2029] SUMMARY (200 ep, ZERO TEST PEEKING) ===")
    for tag, st in m.items():
        print(
            f"  {tag:<18s} | Final {st['last_mean']:.2f}±{st['last_std']:.2f}% | "
            f"Best {st['best_mean']:.2f}±{st['best_std']:.2f}% | "
            f"TTA {st['tta_mean']:.2f}±{st['tta_std']:.2f}% | {st['storage_str']:>9s} | {st['sec_per_epoch']:.2f}s/ep"
        )
    print("\n=== EXACT MATCHED COMPARISONS (Final-Epoch Primary | Best-Epoch Secondary) ===")
    for k, c in comps.items():
        fe, be = c["final_epoch"], c["best_epoch"]
        print(
            f"  {k:<32s} | Final: {fe['delta_pp']:+.2f}pp (Welch p={fe['welch_p']:.4f}, Paired p={fe['paired_p']:.4f}, TOST.5={fe['tost_050_p']:.4f}) | "
            f"Best: {be['delta_pp']:+.2f}pp (Welch p={be['welch_p']:.4f}, Paired p={be['paired_p']:.4f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["nlp_mps_cleanup", "fresh5_matched", "all"])
    args = parser.parse_args()
    config = Config()
    if args.stage in ("nlp_mps_cleanup", "all"):
        stage_nlp_mps_cleanup(config)
    if args.stage in ("fresh5_matched", "all"):
        stage_fresh5_matched(config)


if __name__ == "__main__":
    main()
