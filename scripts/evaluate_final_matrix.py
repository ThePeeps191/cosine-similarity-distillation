"""Score the final matrix of artifacts/prereg_final_matrix.json. Written while the runs were training.

    .venv/bin/python scripts/evaluate_final_matrix.py --check     # progress; reproduces held-out accuracy from checkpoints
    .venv/bin/python scripts/evaluate_final_matrix.py --evaluate  # test set, once, when every run is finished

``--evaluate`` refuses to run while runs are missing or if a result file exists. ``--complete-seeds`` restricts
it to seeds for which all arms of both pairs are finished, as the registration allows if the matrix stops early.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from typing import Any

import numpy as np
import torch
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from scripts.verify_icml_theory import stratified_split_indices  # noqa: E402
from simhash_csd.data import _load_raw_cifar100  # noqa: E402
from simhash_csd.models import get_model  # noqa: E402

LOCK = "artifacts/prereg_final_matrix.json"
OUT = "artifacts/summary_icml_final_matrix.json"
PREDICTIONS = "artifacts/final_matrix_test_predictions.npz"  # so per-image statistics never need a second pass
PAIRS = {"r32x4_r8x4": ("bt_r8x4_", "resnet8x4"), "r56_r20": ("bt_r20_", "resnet20")}
MEAN = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
STD = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
KEEPS_CLASS = ("mid_pca_r16_ro", "pre_pca_r16_ro", "rvq4_global", "rvq4_class")
BLIND = ("glob_r16_ro", "alloc32_global")


def _base(pair: str, arm: str, seed: int) -> str:
    pre, student = PAIRS[pair]
    return f"results/{pre}{arm}_{student}_s{seed}_e240"


@torch.no_grad()
def predict(path: str, student: str, images: torch.Tensor) -> np.ndarray:
    net = get_model(student, num_classes=100)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    out = [net((images[i : i + 500].float() - MEAN) / STD).argmax(1) for i in range(0, len(images), 500)]
    return torch.cat(out).numpy()


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    d = np.array(a) - np.array(b)
    half = float(student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    return {"mean": round(float(d.mean()), 2), "seed_t95_half_width": round(half, 2), "per_seed": [round(float(x), 2) for x in d]}


def hypotheses(mean: dict[str, dict[str, float]]) -> dict[str, bool]:
    a, b = mean["r32x4_r8x4"], mean["r56_r20"]
    return {
        "F1": all(m[k] > m[g] for m in (a, b) for k in KEEPS_CLASS for g in BLIND),
        "F2": a["pre_pca_r16_ro"] - a["glob_r16_ro"] >= 2.0 and b["pre_pca_r16_ro"] - b["glob_r16_ro"] >= 1.0,
        "F3": all(abs(m["rvq4_class"] - m["rvq4_global"]) < 1.0 for m in (a, b)),
        "F4": all(m["pre_pca_r16_ro"] > m["class_mean"] for m in (a, b)),
        "F5": all(m[g] - m["ce"] <= 0.5 for m in (a, b) for g in BLIND),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--evaluate", action="store_true")
    ap.add_argument("--complete-seeds", action="store_true")
    args = ap.parse_args()
    with open(LOCK) as f:
        design = json.load(f)["design"]
    arms, seeds = design["arms"], design["seeds"]
    runs = list(itertools.product(PAIRS, arms, seeds))
    missing = [r for r in runs if not all(os.path.exists(_base(*r) + s) for s in ("_history.json", "_last.pth"))]
    print(f"{len(runs) - len(missing)}/{len(runs)} runs finished")

    images, labels = _load_raw_cifar100("./data", train=True)
    _, va = stratified_split_indices(labels.long(), 100, 0.1, 0)
    val_x, val_y = images[va], labels[va].numpy()

    def held_out(run: tuple[str, str, int]) -> float:
        """Accuracy on the 5k held-out rows, recomputed from the checkpoint and compared with the log."""
        with open(_base(*run) + "_history.json") as f:
            logged = json.load(f)["last_val_acc"]
        acc = 100 * float((predict(_base(*run) + "_last.pth", PAIRS[run[0]][1], val_x) == val_y).mean())
        if abs(acc - logged) > 0.11:  # five images: float differences between the training device and the CPU
            raise RuntimeError(f"{_base(*run)}: checkpoint gives {acc:.2f}, log says {logged:.2f}")
        return logged

    if args.check:
        for run in runs:
            if run not in missing:
                held_out(run)
        print("every finished checkpoint reproduces its logged held-out accuracy")
        return

    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists. The test set is evaluated once.")
    if missing and not args.complete_seeds:
        raise SystemExit(f"{len(missing)} runs are missing; first: {missing[0]}")
    seeds = [s for s in seeds if not any(m[2] == s for m in missing)]
    if not seeds:
        raise SystemExit("no complete seed")
    test_x, test_y = _load_raw_cifar100("./data", train=False)
    preds = {f"{p}/{a}/{s}": predict(_base(p, a, s) + "_last.pth", PAIRS[p][1], test_x).astype(np.uint8) for p in PAIRS for a in arms for s in seeds}
    np.savez_compressed(PREDICTIONS, labels=test_y.numpy().astype(np.uint8), **preds)
    res: dict[str, Any] = {"seeds": seeds, "n_test": len(test_y), "accuracy": {}}
    for pair in PAIRS:
        res["accuracy"][pair] = {
            arm: {"test": [round(100 * float((preds[f"{pair}/{arm}/{s}"] == test_y.numpy()).mean()), 2) for s in seeds],
                  "held_out": [round(held_out((pair, arm, s)), 2) for s in seeds]}
            for arm in arms}
    for split in ("test", "held_out"):
        acc = {p: {a: v[split] for a, v in d.items()} for p, d in res["accuracy"].items()}
        mean = {p: {a: float(np.mean(v)) for a, v in d.items()} for p, d in acc.items()}
        res[split] = {
            "mean": {p: {a: round(v, 2) for a, v in d.items()} for p, d in mean.items()},
            "minus_no_teacher": {p: {a: paired(v, d["ce"]) for a, v in d.items() if a != "ce"} for p, d in acc.items()},
            "minus_class_means": {p: {a: paired(v, d["class_mean"]) for a, v in d.items() if a not in ("ce", "class_mean")} for p, d in acc.items()},
            "minus_global": {p: {a: paired(v, d["glob_r16_ro"]) for a, v in d.items() if a in KEEPS_CLASS + ("alloc32_global",)} for p, d in acc.items()},
            "rvq_label_effect": {p: paired(d["rvq4_class"], d["rvq4_global"]) for p, d in acc.items()},
            "hypotheses": hypotheses(mean),
        }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["test"], indent=1))


if __name__ == "__main__":
    os.chdir(ROOT)
    torch.set_num_threads(3)
    main()
