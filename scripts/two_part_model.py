"""Two-part account of student accuracy: class-mean fidelity plus within-class agreement.

    acc = base_pair + w_pair * WC + c * (B - 1)          ("shared": one c for both pairs)
    acc = base_pair + w_pair * WC + c_pair * (B - 1)     ("per_pair")

B is the R^2 of class-mean standardized logits, WC the within-class cosine. ``base_pair`` (class means
kept exactly, nothing within class) and ``w_pair`` are free per teacher-student pair. Under "shared", distorted class means cost every student the same.
Under "per_pair", they cost only students that profit from class means. The two disagree about R56 -> R20.
The model was proposed after WC alone failed its locked prediction (PR1), so the fit is descriptive.
``--lock`` writes predictions for the R56 -> R20 rank-16 arms before any of them has been trained.

    .venv/bin/python scripts/two_part_model.py --lock | --score
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from scripts.predict_student_ranking import _load, _mixed, _readout  # noqa: E402
from scripts.verify_icml_theory import stratified_split_indices  # noqa: E402
from simhash_csd.core import (  # noqa: E402
    logit_standardize, pack_resid_sparse_topk, pack_sparse_topk, unpack_resid_sparse_topk, unpack_sparse_topk,
)

LOCK = "artifacts/prereg_two_part.json"
SCORE = "artifacts/summary_icml_two_part.json"
R32 = "artifacts/summary_icml_r32x4_lowrate_45k.json"
R56 = "artifacts/summary_icml_r56_breakthroughs_45k.json"
K = 100


def parts(true: torch.Tensor, dec: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    z, h = logit_standardize(true), logit_standardize(dec)
    mz = torch.stack([z[y == c].mean(0) for c in range(K)])
    mh = torch.stack([h[y == c].mean(0) for c in range(K)])
    b = 1 - float((mz - mh).pow(2).sum() / mz.pow(2).sum())
    wc = float(F.cosine_similarity(z - mz[y], h - mh[y], dim=1, eps=1e-8).mean())
    return {"B": round(b, 4), "WC": round(wc, 4)}


def features() -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for pair, path, hi in [("r32x4_r8x4", "results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt", 124),
                           ("r56_r20", "results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt", 60)]:
        td = _load(path)
        y = td["labels"].long()
        tr, _ = stratified_split_indices(y, K, 0.1, 0)
        lg: dict[str, torch.Tensor] = {
            "class_mean": _readout(td, tr, 16, "class_residual", "pre_pca", control="centroid_only")[0],
            "glob_r16": _readout(td, tr, 16, "none")[0],
            "res_hi": _readout(td, tr, hi, "class_residual")[0],
        }
        for p in ("post", "mid", "pre"):
            lg[f"{p}_r16"] = _readout(td, tr, 16, "class_residual", f"{p}_pca")[0]
        if pair == "r32x4_r8x4":
            lg["mixed_r16"] = _mixed(td, tr, 212000)
        else:
            lg["shuffled"] = _readout(td, tr, hi, "class_residual", control="shuffle_residual")[0]
            lg["glob_hi"] = _readout(td, tr, hi, "none")[0]
            lg["mixed_hi"] = _mixed(td, tr, int(741.20 * 1024))
            lg["sparse6"] = unpack_sparse_topk(pack_sparse_topk(td["logits"], top_m=6, quant="int8"))
            lg["resid_sparse_k6"] = unpack_resid_sparse_topk(
                pack_resid_sparse_topk(td["logits"], y, top_m=6, num_classes=K, fit_indices=tr), labels=y)
            lg["fp16"] = td["logits"].half().float()
        out[pair] = {k: parts(td["logits"].float()[tr], v[tr], y[tr]) for k, v in lg.items()}
    return out


def _acc42(path: str, tags: dict[str, str]) -> dict[str, float]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        c = json.load(f)["candidates"]
    return {n: float(c[t]["seed_map"]["42"]) for n, t in tags.items() if "42" in c.get(t, {}).get("seed_map", {})}


def observed() -> dict[str, dict[str, float]]:
    with open("artifacts/summary_icml_unified_metrics.json") as f:
        a = json.load(f)["r56_student_predictor_audit"]["codecs"]
    v = {k: c["val_last_s42"] for k, c in a.items()}
    return {
        "r32x4_r8x4": {"res_hi": 75.30, **_acc42(R32, {
            "class_mean": "bt_r8x4_class_mean", "glob_r16": "bt_r8x4_glob_r16_ro", "post_r16": "bt_r8x4_post_pca_r16_ro",
            "mid_r16": "bt_r8x4_mid_pca_r16_ro", "pre_r16": "bt_r8x4_pre_pca_r16_ro", "mixed_r16": "bt_r8x4_mixed_r16"})},
        "r56_r20": {"class_mean": v["class_mean"], "shuffled": v["shuffled_resid"], "sparse6": v["flat_sparse_6"], "glob_hi": v["glob_r60"],
                    "res_hi": v["res_r60"], "mixed_hi": v["mixed_bit"], "fp16": v["fp16_oracle"]},
    }


def fit(feat: dict[str, Any], obs: dict[str, dict[str, float]], shared: bool) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rows, acc, names = [], [], []
    for i, pair in enumerate(("r32x4_r8x4", "r56_r20")):
        for arm, a in obs[pair].items():
            m = feat[pair][arm]
            x = np.zeros(5 if shared else 6)
            x[2 * i], x[2 * i + 1], x[4 if shared else 4 + i] = 1.0, m["WC"], m["B"] - 1
            rows.append(x); acc.append(a); names.append((pair, arm))
    X, t = np.array(rows), np.array(acc)
    beta = np.linalg.lstsq(X, t, rcond=None)[0]
    return beta, [{"pair": p, "arm": a, "obs": float(o), "fit": round(float(q), 2)} for (p, a), o, q in zip(names, t, X @ beta)]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lock", action="store_true")
    g.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.lock:
        if os.path.exists(LOCK):
            raise SystemExit(f"{LOCK} is already locked.")
        if os.path.exists(R56):
            raise SystemExit("R56 rank-16 results already exist; nothing can be locked.")
        feat, obs = features(), observed()
        arms = ("glob_r16", "post_r16", "pre_r16", "resid_sparse_k6")
        models = {}
        for name in ("shared", "per_pair"):
            beta, table = fit(feat, obs, name == "shared")
            m = feat["r56_r20"]
            models[name] = {
                "coefficients": dict(zip(("base_r32", "w_r32", "base_r56", "w_r56") + (("c",) if name == "shared" else ("c_r32", "c_r56")),
                                         [round(float(b), 3) for b in beta])),
                "fit": table, "fit_mae_pp": round(float(np.mean([abs(r["obs"] - r["fit"]) for r in table])), 3),
                "predicted_r56_r20_seed42": {n: round(float(beta[2] + beta[3] * m[n]["WC"] + beta[-1] * (m[n]["B"] - 1)), 2) for n in arms},
            }
        out = {
            "locked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": "Model forms chosen after PR1 failed; fits use finished seed-42 runs only.",
            "features": feat, "models": models,
            "hypotheses": {
                "TP1": "per_pair has lower mean absolute error than shared on the four R56->R20 arms (glob, post, pre at r=16; class-residual sparse k=6).",
                "TP2": "The better model has mean absolute error below 0.6 pp on those arms.",
                "TP3": "Pre-PCA minus Post-PCA is below 1.0 pp on R56->R20 (shared predicts above 1.0).",
            },
        }
        with open(LOCK, "w") as f:
            json.dump(out, f, indent=2)
        print(json.dumps(models, indent=1))
        return
    with open(LOCK) as f:
        lk = json.load(f)
    got = _acc42(R56, {"glob_r16": "bt_r20_glob_r16_ro", "post_r16": "bt_r20_post_pca_r16_ro", "pre_r16": "bt_r20_pre_pca_r16_ro",
                       "resid_sparse_k6": "bt_r20_resid_sparse_k6"})
    pred = {n: m["predicted_r56_r20_seed42"] for n, m in lk["models"].items()}
    res: dict[str, Any] = {"observed": got, "predicted": pred}
    if len(got) == 4:
        mae = {n: float(np.mean([abs(got[k] - p[k]) for k in got])) for n, p in pred.items()}
        res["mae_pp"] = {n: round(v, 3) for n, v in mae.items()}
        res["TP1"] = mae["per_pair"] < mae["shared"]
        res["TP2"] = min(mae.values()) < 0.6
    if {"pre_r16", "post_r16"} <= set(got):
        res["TP3"] = got["pre_r16"] - got["post_r16"] < 1.0
    with open(SCORE, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    os.chdir(ROOT)
    torch.set_num_threads(3)
    main()
