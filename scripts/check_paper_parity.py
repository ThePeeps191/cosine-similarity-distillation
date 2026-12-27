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

    tex_body = _read_text("paper/template.tex")
    tex_app = _read_text("paper/appendices_theory.tex")
    tex_all = tex_body + "\n" + tex_app
    tex_main = tex_all  # most numbers may sit in the body or in the appendix file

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

    # 2c. Fallback bit: zero violations
    mk_r56 = spec["certificates"]["min_kl_pointwise_dominance"]["r56_45k"]
    mk_r32 = spec["certificates"]["min_kl_pointwise_dominance"]["r32x4_45k"]
    check(
        int(mk_r56["violations"]) == 0 and int(mk_r32["violations"]) == 0 and "0/45{,}000" in tex_all,
        "1-bit min_kl pointwise dominance 0/45,000 violations matches JSON & TeX",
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

    # 2i. Shared error: codes, bound, repair, wide first codebook, transfer to students
    fl, se = _load_json("artifacts/summary_icml_shared_floor.json"), _load_json("artifacts/summary_icml_shared_error.json")
    ca, cb = fl["caches"]["r32x4_45k"], fl["caches"]["r56_45k"]
    check(fl["floor_violations"] == 0 and len(fl["external"]) == 15, "Shared-error bound holds for every code on 17 networks")
    a, b = ca["codes"]["scalar_r16"], cb["codes"]["scalar_r16"]
    check(f"${a['shared']:.3f}$ of the energy" in tex_body and f"${b['shared']:.3f}$ on ResNet-56, against bounds of ${a['floor']:.3f}$ and ${b['floor']:.3f}$" in tex_body, "Shared error and bound of the four-byte scalar code in TeX")
    ext_c = [r["codes"] for r in fl["external"].values()]
    check(max(c["codes"]["rvq_1"]["shared"] for c in (ca, cb)) <= 1.0e-4 + 5e-5 and all(c["rvq_1"]["shared"] < c["scalar_r64"]["shared"] for c in ext_c), "One-byte VQ: at most 0.0001 on our teachers, below the 16-byte scalar code on 15 of 15 networks")
    check(sum(c["scalar_r16"]["floor"] > 0.5 * c["scalar_r16"]["shared"] for c in [*ext_c, ca["codes"], cb["codes"]]) == 15 and "On $15$ of the $17$ networks" in tex_body, "Bound exceeds half of the scalar code's shared error on 15 of 17 networks")
    fw = [ca["few_words"][f"k{k}_s1"]["shared"] for k in (16, 64, 128)]
    check(f"${fw[0]:.3f}$ with $16$ words, ${fw[1]:.3f}$ with $64$, ${fw[2]:.3f}$ with $128$" in tex_body and ca["few_words"]["k256_s1"]["shared"] < 1e-4, "Shared error against the number of words in TeX")
    for name, r in [("Our R32$\\times$4", ca), ("Our R56", cb)]:
        c = r["codes"]
        row = f"{name} & {r['between_share']:.2f} & {c['scalar_r16']['floor']:.3f} & {c['scalar_r16']['shared']:.3f} & {c['alloc_32bit']['floor']:.3f} & {c['alloc_32bit']['shared']:.3f} & {c['scalar_r64']['shared']:.3f} & {c['rvq_1']['shared']:.4f} & {c['rvq_4']['shared']:.4f}"
        check(row in tex_app, f"Shared-error table row {name} in TeX")
    for label, key in (("Scalar, 4 B", "glob_r16_ro"), ("Scalar, allocated, 4 B", "alloc32_global"), ("Top-3", "top3"), ("Top-6", "top6"), ("Residual VQ, 4 B", "rvq4_global")):
        cells = [f"{se[c]['tables'][key][k]['zkl']:.3f}" for c in ("r32x4_45k", "r56_45k") for k in ("stored", "repaired_logits")]
        check(f"{label} & " + " & ".join(cells) in tex_body, f"Repair table row {label} in TeX")
    factor = [se[c]["tables"][k]["stored"]["zkl"] / se[c]["tables"][k]["repaired_logits"]["zkl"] for c in se for k in ("glob_r16_ro", "alloc32_global", "top3", "top6")]
    check(round(min(factor)) == 2 and round(max(factor)) == 17 and "by $2$ to $17$ times" in tex_body, f"Repair lowers Z-KL by {min(factor):.1f} to {max(factor):.1f} times")
    cm = {c: se[c]["tables"]["class_mean"]["stored"]["zkl"] for c in se}
    check(all(se[c]["tables"][k]["repaired_logits"]["zkl"] < cm[c] for c in se for k in se[c]["tables"] if k != "class_mean")
          and all(se[c]["tables"][k]["stored"]["zkl"] > cm[c] for c in se for k in ("glob_r16_ro", "alloc32_global", "top3", "top6")), "Repaired tables beat class means alone, stored scalar and top-k tables do not")
    wf = [(r["wide_first"]["equal_26_26_26_26"], r["wide_first"]["wide_102_26_26_6"]) for r in (ca, cb)]
    check(all(f"${e['shared']:.3f}$ to ${w['shared']:.3f}$" in tex_body and f"${e['zkl']:.3f}$ to ${w['zkl']:.3f}$" in tex_body for e, w in wf)
          and sorted(round(e["shared"] / w["shared"]) for e, w in wf) == [6, 64] and "$64$ and $6$ times" in tex_body, "Wide first codebook: shared error and Z-KL in TeX")
    tr = _load_json("artifacts/summary_icml_error_transfer.json")
    sl = [tr[p][a][f"{k}_slope_mean"] for k in ("shared", "image") for p in tr for a in ("glob_r16_ro", "alloc32_global")]
    check(f"slopes of ${min(sl[:4]):.2f}$ to ${max(sl[:4]):.2f}$" in tex_body and f"slopes of ${min(sl[4:]):.2f}$ to ${max(sl[4:]):.2f}$" in tex_body, "Transfer slopes of shared and image-specific error in TeX")
    for arm, key in (("class_mean", "Class means only & 10"), ("glob_r16_ro", "(Global)"), ("alloc32_global", "optimized allocation"), ("mid_pca_r16_ro", "(Mid-PCA)"), ("pre_pca_r16_ro", "(Pre-PCA)"), ("rvq4_global", "Residual VQ, no label & 298"), ("rvq4_class", "Residual VQ, label & 307")):
        sh = [f"& {se[c]['tables'][arm]['stored']['zkl_shared']:.3f} & $" for c in ("r32x4_45k", "r56_45k")]
        check(any(key in line and all(x in line for x in sh) for line in tex_body.splitlines()), f"Shared part of Z-KL for {arm} in the student table")

    # 2j. Loss-weight control (locked predictions)
    lw = _load_json("artifacts/summary_icml_locked_runs.json")["loss_weight"]
    check(lw["complete"] and lw["verdicts"] == {"LW1": True, "LW2": True} and "with two predictions fixed in advance" in tex_body, "Loss-weight control: LW1 and LW2 hold, as stated in TeX")
    ga, gb = (lw["contrasts"][p] for p in ("r32x4_r8x4", "r56_r20"))
    check(f"${ga['best_blind - ce']['mean']:.2f}$ and ${gb['best_blind - ce']['mean']:.2f}$ points above no teacher" in tex_body
          and all(f"${v['mean']:.2f}$ points" in tex_body and f"${v['t95'][0]:.2f}$ to ${v['t95'][1]:.2f}$" in tex_body for v in (ga["pre_pca_w9 - best_blind"], gb["pre_pca_w9 - best_blind"])), "Loss-weight contrasts in TeX")
    for path, prefix in (("artifacts/summary_icml_r32x4_lowrate_45k.json", "bt_r8x4_"), ("artifacts/summary_icml_r56_breakthroughs_45k.json", "bt_r20_")):
        cand = _load_json(path)["candidates"]
        for arm in ("alloc32_global_w1", "alloc32_global_w3", "pre_pca_r16_ro_w1", "pre_pca_r16_ro_w3"):
            if prefix + arm in cand:
                check(" & ".join(f"{cand[prefix + arm]['seed_map'][s]:.2f}" for s in ("456", "789", "1000")) in tex_app, f"Loss-weight row {prefix}{arm} in TeX")
        for arm in ("err_same", "err_flip", "alloc32_repaired", "rvq1_global", "alloc64_global", "fp16_logits", "top3", "top3_repaired"):
            sm_ = cand.get(prefix + arm, {}).get("seed_map", {})
            if {"456", "789", "1000"} <= set(sm_):
                order = [sm_.get(s_) for s_ in ("456", "789", "1000", "1", "2", "3")]
                row = " & ".join("" if v is None else f"{v:.2f}" for v in order) + f" & {sum(sm_.values()) / len(sm_):.2f}"
                check(row in tex_app, f"Per-seed row {prefix}{arm} in TeX")

    # 2j2. Repair by other groupings
    rg = _load_json("artifacts/summary_icml_repair_groups.json")
    cols = ("stored", "one_vector", "label", "label_wrong_10", "label_wrong_30", "label_wrong_50", "stored_top1")
    for c in ("r32x4_45k", "r56_45k"):
        for rows in ("train", "held_out"):
            t_ = rg[c][rows]["tables"]
            check(all(" & ".join(f"{t_[k][n]['zkl']:.3f}" for n in cols) in tex_app for k in t_), f"Repair groupings on {c} {rows} in TeX")
            check(all(t_[k][n]["zkl"] < t_[k]["stored"]["zkl"] for k in t_ for n in cols[1:] if n != "one_vector"), f"Every grouped repair lowers Z-KL on {c} {rows}")
    h3 = [rg[c]["held_out"]["tables"]["top3"] for c in ("r32x4_45k", "r56_45k")]
    check(f"${h3[0]['stored_top1']['zkl']:.3f}$ against ${h3[0]['label']['zkl']:.3f}$ and ${h3[1]['stored_top1']['zkl']:.3f}$ against ${h3[1]['label']['zkl']:.3f}$ for top-$3$" in tex_body, "Label-free repair of top-3 caches in TeX")
    check(all(round(rg[c]["train"]["tables"][k]["label"]["zkl"], 3) == round(rg[c]["train"]["tables"][k]["stored_top1"]["zkl"], 3) for c in ("r32x4_45k", "r56_45k") for k in ("top3", "top6")), "Label-free and label repair of top-k caches agree on training rows")
    check(all(round(100 * rg[c]["train"]["tables"][k]["label_wrong_10"]["removed_vs_label"]) == 81 for c in ("r32x4_45k", "r56_45k") for k in ("glob_r16_ro", "alloc32_global")) and "keeps $81\\%$ of its effect" in tex_body, "Repair with 10% wrong labels in TeX")

    # 2j3. Students of the repaired table (SE4, SE4b)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.score_locked_runs import MAIN, load as _runs, paired
    lr, acc = _load_json("artifacts/summary_icml_locked_runs.json")["repair"], _runs()
    ob = _load_json("artifacts/summary_icml_locked_runs.json")["one_byte"]
    tk = _load_json("artifacts/summary_icml_locked_runs.json")["topk_repair"]
    src_ = {**dict.fromkeys(("class_mean", "alloc32_global", "alloc32_repaired"), lr), **dict.fromkeys(("alloc64_global", "rvq1_global"), ob), **dict.fromkeys(("top3", "top3_repaired"), tk)}
    ta, tb = (tk["contrasts"][p_]["top3_repaired - top3"] for p_ in ("r32x4_r8x4", "r56_r20"))
    check(tk["verdicts"] == {"TK1": True, "TK2": True, "TK3": False} and "We had also expected the stored cache to gain at most half a point. That is wrong on ResNet-8$\\times$4" in tex_body, "TK1 and TK2 hold and TK3 fails, as stated in TeX")
    check(f"adds ${ta['mean']:.2f}$ points on ResNet-8$\\times$4 (${ta['t95'][0]:.2f}$ to ${ta['t95'][1]:.2f}$) and ${tb['mean']:.2f}$ on ResNet-20 (${tb['t95'][0]:.2f}$ to ${tb['t95'][1]:.2f}$)" in tex_body
          and f"adds ${ta['mean']:.2f}$ and ${tb['mean']:.2f}$ points to a top-$3$ cache" in tex_body and round(9 * 50000 / 1024) == 439 and round((9 * 50000 + 10400) / 1024) == 450, "Repair of the top-3 cache in TeX")
    sf = _load_json("artifacts/summary_icml_locked_runs.json")["shared_error"]
    fa, fb = (sf["contrasts"][p_] for p_ in ("r32x4_r8x4", "r56_r20"))
    z_ = "fp16_logits - "
    check(f"gain ${fa[z_ + 'ce']['mean']:.2f}$ points over no teacher on ResNet-8$\\times$4 and ${fb[z_ + 'ce']['mean']:.2f}$ on ResNet-20" in tex_body
          and f"takes away ${fa[z_ + 'err_same']['mean']:.2f}$ of them (interval ${fa[z_ + 'err_same']['t95'][0]:.2f}$ to ${fa[z_ + 'err_same']['t95'][1]:.2f}$) and ${fb[z_ + 'err_same']['mean']:.2f}$ (${fb[z_ + 'err_same']['t95'][0]:.2f}$ to ${fb[z_ + 'err_same']['t95'][1]:.2f}$)" in tex_body, "Cost of shared error against exact logits in TeX")
    lost = [c_[z_ + "err_same"]["mean"] / c_[z_ + "ce"]["mean"] for c_ in (fa, fb)]
    kept = [lr["contrasts"][p_]["alloc32_repaired - ce"]["mean"] / c_[z_ + "ce"]["mean"] for p_, c_ in (("r32x4_r8x4", fa), ("r56_r20", fb))]
    check(all(0.88 < v < 0.93 for v in lost) and "about nine tenths" in tex_body, f"Shared error erases about nine tenths of the gain ({lost[0]:.3f}, {lost[1]:.3f})")
    check(f"keeps ${100 * kept[0]:.0f}\\%$ and ${100 * kept[1]:.0f}\\%$ of the gain" in tex_body and round(50000 * 200 / 1024) == 9766 and round(9766 / 209) == 47, "Share of the gain kept by the repaired table in TeX")
    for p_, c_ in (("r32x4_r8x4", fa), ("r56_r20", fb)):
        g_ = c_[z_ + "ce"]
        check(f"Exact logits, FP16 & 9766 & ${sf['means'][f'{p_}/fp16_logits']:.2f}_{{\\pm {sf['std'][f'{p_}/fp16_logits']:.2f}}}$ & ${g_['mean']:+.2f}$ $[{g_['t95'][0]:.2f}, {g_['t95'][1]:.2f}]$" in tex_body, f"FP16 row {p_} in TeX")
    check(ob["verdicts"] == {"OB1": False, "OB2": False, "OB3": True} and "only one holds in full" in tex_body, "OB1 and OB2 fail and OB3 holds, as stated in TeX")
    oa, o2 = (ob["contrasts"][p_] for p_ in ("r32x4_r8x4", "r56_r20"))
    y_ = "rvq1_global - "
    check(f"beats no teacher by ${oa[y_ + 'ce']['mean']:.2f}$ points and the four-byte scalar table by ${oa[y_ + 'alloc32_global']['mean']:.2f}$ (${oa[y_ + 'alloc32_global']['t95'][0]:.2f}$ to ${oa[y_ + 'alloc32_global']['t95'][1]:.2f}$)" in tex_body
          and f"(${oa[y_ + 'alloc64_global']['mean']:+.2f}$) at a fifth" in tex_body and f"(${o2[y_ + 'alloc32_global']['mean']:.2f}$ points, not resolved) and below no teacher (${o2[y_ + 'ce']['mean']:.2f}$)" in tex_body, "One-byte contrasts in TeX")
    te = _load_json("artifacts/prereg_one_byte.json")["target_errors_zkl_total_and_shared"]
    check(f"${te['r32x4']['alloc64_global'][1]:.3f}$ out of ${te['r32x4']['alloc64_global'][0]:.3f}$" in tex_body and f"(${te['r56']['rvq1_global'][1]:.3f}$ against ${te['r56']['alloc32_global'][1]:.3f}$)" in tex_body
          and f"total Z-KL is ${te['r56']['rvq1_global'][0]:.3f}$" in tex_body, "One-byte target errors in TeX")
    check(lr["complete"] and lr["verdicts"] == {"SE4": True, "SE4b": True}, "SE4 and SE4b hold")
    for p_ in ("r32x4_r8x4", "r56_r20"):
        for a_, name in (("class_mean", "Class means only & 10"), ("alloc32_global", "Scalar, 4 B & 198"), ("alloc32_repaired", "Scalar, 4 B, repaired & 209"), ("alloc64_global", "Scalar, 8 B & 396"), ("rvq1_global", "Residual VQ, 1 B & 75"), ("top3", "Top-3, 9 B & 439"), ("top3_repaired", "Top-3, 9 B, repaired & 450")):
            if (p_, a_) not in acc:
                continue
            g_ = paired(acc[p_, a_], acc[p_, "ce"], MAIN)
            check(f"{name} & ${src_[a_]['means'][f'{p_}/{a_}']:.2f}_{{\\pm {src_[a_]['std'][f'{p_}/{a_}']:.2f}}}$ & ${g_['mean']:+.2f}$ $[{g_['t95'][0]:.2f}, {g_['t95'][1]:.2f}]$" in tex_body, f"Repaired-table row {p_}/{a_} in TeX")
        check(f"No teacher & 0 & ${lr['means'][f'{p_}/ce']:.2f}_{{\\pm {lr['std'][f'{p_}/ce']:.2f}}}$" in tex_body, f"Repaired-table row {p_}/ce in TeX")
    ca, cb = (lr["contrasts"][p_] for p_ in ("r32x4_r8x4", "r56_r20"))
    x_ = "alloc32_repaired - "
    check(all(f"${c_[x_ + 'alloc32_global']['mean']:.2f}$ {w_} (${c_[x_ + 'alloc32_global']['t95'][0]:.2f}$ to ${c_[x_ + 'alloc32_global']['t95'][1]:.2f}$)" in tex_body for c_, w_ in ((ca, "points on ResNet-8$\\times$4"), (cb, "on ResNet-20")))
          and f"(${ca[x_ + 'pre_pca_r16_ro']['mean']:+.2f}$ and ${cb[x_ + 'pre_pca_r16_ro']['mean']:+.2f}$ points, not resolved)" in tex_body
          and f"by ${cb[x_ + 'class_mean']['mean']:.2f}$ points (${cb[x_ + 'class_mean']['t95'][0]:.2f}$ to ${cb[x_ + 'class_mean']['t95'][1]:.2f}$)" in tex_body and f"(${ca[x_ + 'class_mean']['mean']:+.2f}$)" in tex_body
          and f"by ${ca[x_ + 'ce']['mean']:.2f}$ and ${cb[x_ + 'ce']['mean']:.2f}$ points" in tex_body, "Contrasts of the repaired table in TeX")

    # 2j4. Bound on the allocated code, class means against scalar tables, older failed predictions
    fl = _load_json("artifacts/summary_icml_shared_floor.json")
    share = lambda v: v["codes"]["alloc_32bit"]["floor"] / v["codes"]["alloc_32bit"]["shared"]
    own = [share(fl["caches"][c]) for c in ("r32x4_45k", "r56_45k")]
    vgg = [share(v) for k, v in fl["external"].items() if isinstance(v, dict) and "codes" in v and k.startswith("vgg")]
    rest = [share(v) for k, v in fl["external"].items() if isinstance(v, dict) and "codes" in v and not k.startswith("vgg")]
    check(f"${100 * own[0]:.0f}\\%$ and ${100 * own[1]:.0f}\\%$ of it" in tex_body and len(vgg) == 4 and len(rest) == 11
          and f"${100 * min(rest):.0f}\\%$ to ${100 * max(rest):.0f}\\%$" in tex_app and f"${100 * min(vgg):.0f}\\%$ to ${100 * max(vgg):.0f}\\%$" in tex_app, "Bound on the allocated scalar code in TeX")
    check(all(v["codes"]["rvq_1"]["shared"] < 2e-4 for v in fl["caches"].values()) and "at most $0.0002$ at one byte" in tex_body, "One-byte vector code: shared error below 0.0002")
    ac = _load_json("artifacts/summary_icml_final_matrix.json")["accuracy"]
    wins = lambda arms: sum(x > y for p_ in ac for a_ in arms for b_ in ("glob_r16_ro", "alloc32_global") for x, y in zip(ac[p_][a_]["test"], ac[p_][b_]["test"]))
    check(wins(("mid_pca_r16_ro", "pre_pca_r16_ro", "rvq4_global", "rvq4_class")) == 47 and wins(("class_mean",)) == 8 and "beat them in $8$ of $12$" in tex_body, "Matched comparisons: 47 of 48, class means alone 8 of 12")
    tp = _load_json("artifacts/summary_icml_two_part.json")
    check(not (tp["TP1"] or tp["TP2"] or tp["TP3"]) and "All three predictions about them fail" in tex_app, "TP1 to TP3 fail, as stated in TeX")
    tr_ = _load_json("artifacts/summary_icml_error_transfer.json")
    check(f"slopes of ${tr_['r32x4_r8x4']['rvq4_global']['shared_slope_mean']:.2f}$ and ${tr_['r56_r20']['rvq4_global']['shared_slope_mean']:.2f}$, so on ResNet-20" in tex_body, "Shared slopes of residual VQ in TeX")

    # 2k. Equal-distortion test (locked predictions SE1 to SE3)
    pr = _load_json("artifacts/summary_icml_locked_runs.json")["shared_error_primary"]
    check(pr["verdicts"] == {"SE1": False, "SE2": True, "SE3": False} and pr["SE1_by_pair"] == {"r32x4_r8x4": False, "r56_r20": True}
          and "It holds for ResNet-20" in tex_body and "It fails for ResNet-8$\\times$4" in tex_body, "Equal-distortion test: SE1 holds on one pair only, as stated in TeX")
    pa, pb = (pr["contrasts"][p] for p in ("r32x4_r8x4", "r56_r20"))
    check(f"${pb['flip - same']['mean']:.2f}$ points better ($95\\%$ interval ${pb['flip - same']['t95'][0]:.2f}$ to ${pb['flip - same']['t95'][1]:.2f}$)" in tex_body
          and f"${-pa['flip - same']['mean']:.2f}$ points worse (${-pa['flip - same']['t95'][1]:.2f}$ to ${-pa['flip - same']['t95'][0]:.2f}$) and ${-pa['err_flip - ce']['mean']:.2f}$ points below no teacher" in tex_body
          and f"${pa['err_same - ce']['mean']:.2f}$ and ${pb['err_same - ce']['mean']:.2f}$ points above no teacher at the three matched seeds" in tex_body, "Equal-distortion contrasts in TeX")
    iv = [se[c]["intervention"] for c in ("r32x4_45k", "r56_45k")]
    check(all(f"${v['same']['zkl_shared']:.3f}$ of ${v['same']['zkl']:.3f}$ against ${v['flip']['zkl_shared']:.3f}$" in tex_body for v in iv), "Shared part of the two test targets in TeX")
    sm = _load_json("artifacts/summary_icml_sign_memory.json")
    ma, mb = sm["r32x4_r8x4"], sm["r56_r20"]
    check(f"slopes of ${ma['slope_mean']:.2f}$ for ResNet-8$\\times$4 and ${mb['slope_mean']:.2f}$ for ResNet-20" in tex_body
          and f"(Z-KL ${ma['target']['averaged']['zkl']:.3f}$ and ${mb['target']['averaged']['zkl']:.3f}$)" in tex_body
          and all(f"${100 * v['same']['top1_agreement']:.0f}\\%$ {w_} ${100 * v['flip']['top1_agreement']:.0f}\\%$" in tex_body for v, w_ in zip(iv, ("for the same sign and", "and"))), "Memory of random signs and averaged targets in TeX")

    # 3. Clean branding & anonymization checks
    check("SimHash-CSD" not in tex_all and "simhash_csd_reference" not in tex_all, "Zero stale SimHash-CSD branding in paper")
    check(r"\newif\ifanonymous" in tex_main, "Double-blind \\ifanonymous toggle exists in paper/template.tex")

    # 4. Strict post-rewrite parity gates (Opus #5, Opus #6, Astra #8 audit list)
    check("Wyner--Ziv" not in tex_all and "Wyner-Ziv" not in tex_all, "Replace Wyner-Ziv with Gray conditional rate-distortion", strict_only=True)
    check("1.55\\times" in tex_all or ("6.92" in tex_all and "10.72" in tex_all), "R56 epoch times 6.92 s and 10.72 s reported", strict_only=True)
    for fig in ("fig1_mechanism", "fig2_predictor", "fig3_lowrate", "fig4_state", "fig_value", "fig_total", "fig_students", "fig_shared"):
        check(f"{fig}.pdf" in tex_main, f"{fig}.pdf cited in TeX", strict_only=True)
    check(not any(w in tex_all for w in ("BGE", "BERT", "STS-B")), "Sentence-embedding side study is out of the paper", strict_only=True)
    check("---" not in re.sub(r"%.*", "", tex_main) and "\u2014" not in tex_all, "No em dashes in the paper", strict_only=True)
    check("Within-Class" in tex_main or "WC-Cos" in tex_main, "WC-Cos predictor metric discussed in main TeX", strict_only=True)
    check("k$-means" in tex_main or "k-means" in tex_main, "Stored cluster index discussed in main TeX", strict_only=True)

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
