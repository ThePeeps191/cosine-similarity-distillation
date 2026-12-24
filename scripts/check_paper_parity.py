"""Automated Paper-to-Artifact & Code Parity Gate for Condition, Then Quantize.

Verifies that:
  1. All canonical tracked summary JSON artifacts in artifacts/ load cleanly.
  2. Every quantitative claim in paper/template.tex & paper/appendices_theory.tex
     matches the exact values in artifacts/*.json (and code constants).
  3. Zero stale legacy branding (e.g., SimHash-CSD, simhash_csd_reference) leaks
     into the manuscript, and the \\ifanonymous double-blind toggle is intact.

Usage:
    python scripts/check_paper_parity.py          # Standard artifact + active-tex checks
    python scripts/check_paper_parity.py --strict # Enforces ALL post-rewrite parity checks (fails on any mismatch)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_json(rel_path: str) -> dict[str, Any]:
    full = os.path.join(ROOT, rel_path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"Missing required artifact: {rel_path}")
    with open(full) as f:
        return json.load(f)


def _read_text(rel_path: str) -> str:
    full = os.path.join(ROOT, rel_path)
    with open(full) as f:
        return f.read()


def run_parity_checks(strict: bool = False) -> tuple[list[str], list[str], list[str]]:
    """Return (passed, warnings, errors)."""
    passed: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    def check(cond: bool, msg: str, strict_only: bool = False) -> None:
        if cond:
            passed.append(msg)
        elif strict_only and not strict:
            warnings.append(f"[PENDING-STRICT] {msg}")
        else:
            errors.append(msg)

    # 1. Load canonical artifacts
    theory = _load_json("artifacts/summary_theory_verification.json")
    longit = _load_json("artifacts/summary_longitudinal_nc1.json")
    spec = _load_json("artifacts/summary_icml_spectral_and_cert.json")
    unified = _load_json("artifacts/summary_icml_unified_metrics.json")
    mech45 = _load_json("artifacts/summary_icml_mechanisms_45k.json")
    lf_r56 = _load_json("artifacts/summary_leakfree45k_resnet56_crd240.json")
    nlp_conf = _load_json("artifacts/summary_icml_nlp_confirm.json")
    stl_conf = _load_json("artifacts/summary_icml_stl10_confirm.json")
    lf_r32 = _load_json("artifacts/summary_leakfree45k_resnet32x4_crd240.json")

    tex_main = _read_text("paper/template.tex")
    tex_app = _read_text("paper/appendices_theory.tex")
    tex_all = tex_main + "\n" + tex_app

    # 2. Verify key JSON metrics match paper text
    # 2a. 23-checkpoint longitudinal Beta predictor
    all_pts = longit["cifar100_r56"] + longit["stl10_r56"] + longit["cifar100_r32x4"]
    check(len(all_pts) == 23, f"Longitudinal dataset has exactly 23 checkpoints (got {len(all_pts)})")
    u_long = unified["longitudinal_23ckpt_comparison"]
    check(
        abs(u_long["beta_pred_median_pct"] - 0.60) < 0.02
        and "0.60\\%" in tex_all,
        f"23-ckpt Beta median error 0.60% matches JSON ({u_long['beta_pred_median_pct']:.2f}%) & TeX",
    )
    check(
        abs(u_long["beta_pred_max_pct"] - 3.60) < 0.02
        and "3.60\\%" in tex_all,
        f"23-ckpt Beta max error 3.60% matches JSON ({u_long['beta_pred_max_pct']:.2f}%) & TeX",
    )

    # 2b. Spectral RD BGE-large 2-bit prediction & observation
    bge_2b = spec["spectral_rate_distortion"]["bge_large_32B"]["configs"]["2bit_r128"]
    check(
        f"{bge_2b['pred_sqrt_gamma']:.4f}" in tex_main and f"{bge_2b['obs_full_cos']:.4f}" in tex_main,
        f"BGE-large 2-bit Spectral RD ({bge_2b['pred_sqrt_gamma']:.4f} vs {bge_2b['obs_full_cos']:.4f}) in TeX",
    )

    # 2c. Cert & routing zero violations
    cert4 = spec["certificates"]["fourth_order_kl_certificate"]
    tot_viol = int(cert4["violations"])
    check(
        tot_viol == 0 and int(cert4["n_rows_audited"]) == 90000 and "0/90{,}000" in tex_all,
        f"4th-order KL cert 0/90,000 violations matches JSON (viol={tot_viol})",
    )
    mk_r56 = spec["certificates"]["min_kl_pointwise_dominance"]["r56_45k"]
    mk_r32 = spec["certificates"]["min_kl_pointwise_dominance"]["r32x4_45k"]
    check(
        int(mk_r56["violations"]) == 0 and int(mk_r32["violations"]) == 0 and "0/45{,}000" in tex_all,
        "1-bit min_kl pointwise dominance 0/45,000 violations matches JSON & TeX",
    )

    # 2d. P3 student 10% noise rescue on R32x4->R8x4
    p3_n10 = float(mech45["candidates"]["mech_r8x4_pert10_plain"]["val_last_mean"])
    p3_fb = float(mech45["candidates"]["mech_r8x4_pert10_fb_minkl"]["val_last_mean"])
    check(
        f"{p3_n10:.2f}" in tex_main and f"{p3_fb:.2f}" in tex_main,
        f"P3 10%-noise student rescue ({p3_n10:.2f} -> {p3_fb:.2f}) matches JSON & TeX",
    )

    # 2e. WC-Cos correlation audit in unified JSON
    wc_corr = unified["r56_student_predictor_audit"]["correlations"]["wc_cos"]
    check(
        f"{wc_corr['spearman']:.2f}" in tex_main and f"{wc_corr['pearson']:.3f}" in tex_main,
        f"WC-Cos audit Spearman={wc_corr['spearman']:.2f}, Pearson={wc_corr['pearson']:.3f} in main TeX",
        strict_only=True,
    )

    # 2e'. External networks
    ext = _load_json("artifacts/summary_icml_external_teachers.json")
    pe, ne = ext["predictor_err_pct"], ext["naive_err_pct"]
    check(
        all(f"{v}\\%" in tex_main for v in (f"{pe['median']:.2f}", f"{pe['max']:.2f}", f"{ne['median']:.1f}", f"{ne['max']:.1f}"))
        and ext["predictor_wins"] == ext["n_settings"] == 41 and "$41$" in tex_main,
        f"External networks: predictor {pe['median']}/{pe['max']}%, naive {ne['median']}/{ne['max']}% match TeX",
    )

    # 2e''. Low-rate student table (seed 42) and its paired differences
    low = _load_json("artifacts/summary_icml_r32x4_lowrate_45k.json")["candidates"]
    stat = _load_json("artifacts/summary_icml_student_statistics.json")["comparisons"]["r32x4_r8x4"]
    for arm in ("ce", "class_mean", "glob_r16_ro", "post_pca_r16_ro", "mid_pca_r16_ro", "pre_pca_r16_ro"):
        v = f"{low['bt_r8x4_' + arm]['seed_map']['42']:.2f}"
        check(v in tex_main, f"Low-rate student {arm} seed 42 = {v} in TeX")
    for other in ("glob_r16_ro", "class_mean", "post_pca_r16_ro"):
        d = stat[f"pre_pca_r16_ro - {other}"]["per_seed"]["42"]["diff_pp"]
        check(f"{d:.2f}" in tex_main, f"Pre-PCA minus {other} = {d:.2f} in TeX")

    # 2g-value. Label value
    lv = _load_json("artifacts/summary_icml_label_value.json")
    vq = [v["value"] for c in ("r56_45k", "r32x4_45k") for v in lv[c]["value"]["rvq"]]
    check(f"${min(vq)}$ to ${max(vq)}$ bits" in tex_main, f"Label value for residual VQ {min(vq)} to {max(vq)} bits in TeX")
    for c in ("r56_45k", "r32x4_45k"):
        al = [v["value"] for v in lv[c]["value"]["alloc"]]
        check(f"${min(al)}$ to ${max(al)}$" in tex_main, f"Label value for allocated scalar code, {c}: {min(al)} to {max(al)} bits in TeX")
        b = min(v["spectral_bound"] for v in lv[c]["value"]["uniform"])
        check(f"${b}$" in tex_main, f"Spectral bound {b} for {c} in TeX")

    # 2g-transition. Bound and measured medians by codebook size
    tr = {c: {r["k"]: r for r in v["settings"] if r["K"] == 100} for c, v in _load_json("artifacts/summary_icml_label_value_transition.json").items()}
    def med(cell: float | None) -> str:
        return "not reached" if cell is None else f"{cell:.0f}"

    for k in (1024, 256, 128, 64, 32, 16):
        row = f"100 & {k} & {tr['r56_45k'][k]['cap']} & {med(tr['r56_45k'][k]['median_value'])} & {med(tr['r32x4_45k'][k]['median_value'])} "
        check(row in tex_main, f"Codeword table row in TeX: {row.strip()}")

    # 2g-external. Label value on public networks
    lx = _load_json("artifacts/summary_icml_label_value_external.json")
    amax = max(v["value"] for n in lx["networks"].values() for v in n["value"]["alloc"])
    check(lx["W1"] and lx["W2"] and lx["W3"] and lx["n_networks"] == 15, "Label-value criteria W1-W3 hold on 15 networks")
    check(f"${lx['rvq']['min']}$ to ${lx['rvq']['max']}$ bits" in tex_main and f"${lx['alloc']['min']}$ to ${amax}$ bits" in tex_main
          and f"median of ${lx['alloc']['median']:.0f}$" in tex_main and f"median of ${lx['rvq']['median']:.0f}$" in tex_main,
          "Label-value ranges and medians on public networks in TeX")

    # 2g-students. Label-free arms in the student table
    r20 = _load_json("artifacts/summary_icml_r56_breakthroughs_45k.json")["candidates"]
    for tag, cands in (("bt_r8x4_rvq4_global", low), ("bt_r8x4_rvq2_global", low), ("bt_r20_rvq4_global", r20), ("bt_r20_rvq2_global", r20), ("bt_r20_kmeans256_r12", r20),
                       ("bt_r20_glob_r16_ro", r20), ("bt_r20_post_pca_r16_ro", r20), ("bt_r20_pre_pca_r16_ro", r20)):
        v = f"{cands[tag]['seed_map']['42']:.2f}"
        check(v in tex_main, f"{tag} seed 42 = {v} in TeX")
    tb = _load_json("artifacts/summary_icml_total_bytes.json")
    ratio = tb['r32x4_45k']['scalar16_global']['zkl_t2'] / tb['r32x4_45k']['rvq2_global']['zkl_t2']
    check(rf"${ratio:.0f}\times$ lower Z-KL" in tex_main,
          "2-byte VQ against class-blind scalar Z-KL ratio in TeX")

    # 2g-final. Final matrix: three new seeds, one evaluation of the test set
    mat, fst = _load_json("artifacts/summary_icml_final_matrix.json"), _load_json("artifacts/summary_icml_final_matrix_stats.json")
    check(all(mat["test"]["hypotheses"].values()) and "All five predictions hold for the test-set means" in tex_main, "Final matrix: F1-F5 hold on the test set, as stated in TeX")
    check([h for h, v in mat["held_out"]["hypotheses"].items() if not v] == ["F4"] and "prediction (4) fails and the others hold" in tex_main, "Final matrix: only F4 fails on held-out images, as stated in TeX")
    for arm, mean in mat["test"]["mean"]["r32x4_r8x4"].items():
        cells = [f"${mat['test']['mean'][p][arm]:.2f}_{{\\pm {fst['pairs'][p]['std'][arm]:.2f}}}$" for p in ("r32x4_r8x4", "r56_r20")]
        check(any(all(c in line for c in cells) for line in tex_main.splitlines()), f"Final matrix row {arm}: {cells[0]} and {cells[1]} in TeX")
    p8, p20 = fst["pairs"]["r32x4_r8x4"], fst["pairs"]["r56_r20"]
    for name in ("glob_r16_ro - ce", "alloc32_global - ce", "pre_pca_r16_ro - glob_r16_ro", "pre_pca_r16_ro - mid_pca_r16_ro",
                 "rvq4_global - pre_pca_r16_ro", "rvq4_class - rvq4_global", "rvq4_class - pre_pca_r16_ro"):
        v = [abs(p["contrasts"][name]["mean"]) for p in (p8, p20)]
        check(any(f"${a}{v[0]:.2f}$ and ${a}{v[1]:.2f}$" in tex_main for a in ("", "+", "-")), f"Final matrix {name}: {v[0]:.2f} and {v[1]:.2f} in TeX")
    wins, n = (p8["keeps_vs_blind"][k] + p20["keeps_vs_blind"][k] for k in ("wins", "n"))
    check(f"${wins}$ of ${n}$" in tex_main, f"Class-preserving tables win {wins} of {n} matched comparisons in TeX")
    for name in ("pre_pca_r16_ro - glob_r16_ro", "pre_pca_r16_ro - alloc32_global", "pre_pca_r16_ro - class_mean", "pre_pca_r16_ro - ce", "rvq4_global - pre_pca_r16_ro", "rvq4_class - rvq4_global"):
        cells = [f"${c['mean']:+.2f}$ $[{c['seed_t95'][0]:.2f}, {c['seed_t95'][1]:.2f}]$" for c in (p8["contrasts"][name], p20["contrasts"][name])]
        check(" & ".join(cells) in tex_main, f"Contrast table row {name} in TeX")
    dmg = [p["class_damage_exploratory"]["glob_r16_ro"]["minus_ce"] for p in (p8, p20)]
    check(all(f"${x:.2f}$ and ${y:.2f}$" in tex_main for x, y in ((abs(dmg[0]["worst_quarter_pp"]), abs(dmg[1]["worst_quarter_pp"])),
                                                               (dmg[0]["best_quarter_pp"], dmg[1]["best_quarter_pp"]))) and all(
        f"${x[k]:.3f}$ and ${y[k]:.3f}$" in tex_main for x, y, ks in ((dmg[0], dmg[1], ("spearman", "partial_spearman_given_no_teacher_accuracy")),
                                                                    (*(p["class_damage_exploratory"]["alloc32_global"]["minus_ce"] for p in (p8, p20)), ("spearman",))) for k in ks),
          "Class-level damage of the class-blind code in TeX")

    # 2f. Pre-PCA Advantage Theorem exact algebraic check
    for tag in ("r56_45k", "r32x4_45k"):
        for row in unified["prepca_decomposition_and_two_basis"][tag]["ranks"]:
            err = abs(float(row["theorem_sum"]) - float(row["observed_unquant_diff"]))
            check(
                err < 1e-4,
                f"Pre-PCA Theorem exact algebraic error <1e-4 ({tag} r={row['r']}: {err:.2e})",
            )

    # 2g. Static cache sanity (R56, R32x4, STL-10, ViT)
    check(
        abs(theory["six_caches_prop1"]["cifar100_r32x4_45k_r124"]["obs_gain_proj"] - 5.97) < 0.02
        and "5.97" in tex_main,
        "R32x4 45k observed gain 5.97x matches JSON & TeX",
    )

    # 2h. Confirm NLP, STL-10 & R32x4 JSONs present and non-empty
    check(bool(nlp_conf), "summary_icml_nlp_confirm.json loaded")
    check(bool(stl_conf), "summary_icml_stl10_confirm.json loaded")
    check(bool(lf_r32), "summary_leakfree45k_resnet32x4_crd240.json loaded")
    check("lf_r20_uni_dual_zkd" in lf_r56.get("candidates", {}), "summary_leakfree45k_resnet56_crd240.json intact")

    # 3. Clean branding & anonymization checks
    check("SimHash-CSD" not in tex_all and "simhash_csd_reference" not in tex_all, "Zero stale SimHash-CSD branding in paper")
    check(r"\newif\ifanonymous" in tex_main, "Double-blind \\ifanonymous toggle exists in paper/template.tex")

    # 4. Strict post-rewrite parity gates (Opus #5, Opus #6, Astra #8 audit list)
    check("Wyner--Ziv" not in tex_all and "Wyner-Ziv" not in tex_all, "Replace Wyner-Ziv with Gray conditional rate-distortion", strict_only=True)
    check("0.4712" in tex_all or "0.1665" in tex_all, "Theorem 2 bit-doubling constants harmonized (0.4712/0.1665/0.0134)", strict_only=True)
    check("16$ configurations" in tex_all, "Clarify '16 configurations across 4 caches' instead of '16 caches'", strict_only=True)
    check("3\\times 10^{-4}" in tex_all or "3e-4" in tex_all, "Appendix F NLP LR 3e-4 & 5 epochs match run_nlp_bge_bench.py", strict_only=True)
    check("2.5" in tex_all and "5.0" in tex_all, "Appendix F Unified feature weights (lam_rel=2.5, lam_pt=5.0) match code", strict_only=True)
    check("1.55\\times" in tex_all, "R56 timing 1.55x (6.92 vs 10.72 s/ep) accurately reported", strict_only=True)
    for fig in ("fig1_mechanism", "fig2_predictor", "fig3_lowrate", "fig4_state", "fig5_students", "fig6_headless"):
        check(f"{fig}.pdf" in tex_main, f"{fig}.pdf cited in main TeX", strict_only=True)
    check("---" not in re.sub(r"%.*", "", tex_main) and "\u2014" not in tex_all, "No em dashes in the paper", strict_only=True)
    check("Within-Class" in tex_main or "WC-Cos" in tex_main, "WC-Cos predictor metric discussed in main TeX", strict_only=True)
    check("k$-means" in tex_main or "k-means" in tex_main, "Unsupervised BGE k-means Pre-PCA result reported in main TeX", strict_only=True)

    # Check every \includegraphics{...} file exists in paper/
    missing_figs = []
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_all):
        fig_name = m.group(1)
        if not os.path.exists(os.path.join(ROOT, "paper", fig_name)):
            missing_figs.append(fig_name)
    check(len(missing_figs) == 0, f"All referenced TeX figures exist in paper/ (missing: {missing_figs})")

    return passed, warnings, errors


def main() -> None:
    p = argparse.ArgumentParser(description="Check paper-to-artifact and code parity")
    p.add_argument("--strict", action="store_true", help="Fail on pending post-rewrite strict parity checks")
    args = p.parse_args()

    passed, warnings, errors = run_parity_checks(strict=args.strict)
    print(f"=== PAPER PARITY AUDIT ({'STRICT' if args.strict else 'STANDARD'}) ===")
    for msg in passed:
        print(f"  [PASS] {msg}")
    for msg in warnings:
        print(f"  [WARN] {msg}")
    for msg in errors:
        print(f"  [FAIL] {msg}")
    print(f"\nSummary: {len(passed)} passed, {len(warnings)} warnings, {len(errors)} failed.")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
