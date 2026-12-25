#!/usr/bin/env python3
"""Which class-blind codes must have class-shared error?

If every decoded vector lies in an affine subspace of dimension m, the class means of the decoded vectors
do too, so the shared error is at least the sum of the eigenvalues of the between-class covariance beyond
the m-th. A scalar code on r directions has m = r. An additive vector code with s stages of k words has
m = s(k - 1), which is at least K - 1 for one stage when k >= K, and the floor is then zero.
Everything is measured on centered teacher logits, as a share of their total energy.

    .venv/bin/python scripts/verify_shared_floor.py                       # the two CIFAR-100 teachers
    .venv/bin/python scripts/verify_shared_floor.py --external REPO --names resnet20,vgg11_bn
    .venv/bin/python scripts/verify_shared_floor.py --summarize
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import importlib
import json
from typing import Any

import torch

from scripts.shared_error import class_means, error_split
from scripts.verify_label_value import alloc_decode, kmeans, pca, residual_vq, scalar_2bit

OUT = "artifacts/summary_icml_shared_floor.json"
RANKS = (4, 8, 16, 32, 64)
STAGES = 4


def center(logits: torch.Tensor) -> torch.Tensor:
    x = logits.float() - logits.float().mean(1, keepdim=True)
    return x - x.mean(0)


def between_eigenvalues(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    w = torch.bincount(y).double() / len(y)
    m = class_means(x, y).double()
    m = m - w @ m
    return torch.linalg.eigvalsh((m * w[:, None]).T @ m).flip(0).clamp_min(0)


def error_shares(x: torch.Tensor, dec: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Total squared error and its class-shared part, relative to the energy of ``x``."""
    e, energy = dec - x, float(x.pow(2).sum(1).mean())
    w = torch.bincount(y).float() / len(y)
    return {"total": float(e.pow(2).sum(1).mean()) / energy, "shared": float(w @ class_means(e, y).pow(2).sum(1)) / energy}


def audit(logits: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    x, energy = center(logits), 1.0
    ev = between_eigenvalues(x, y)
    energy = float(x.pow(2).sum(1).mean())
    res: dict[str, Any] = {"between_share": float(ev.sum()) / energy, "codes": {}}
    for r in RANKS:
        e = error_shares(x, scalar_2bit(x, [x], r, torch.Generator().manual_seed(0))[0], y)
        res["codes"][f"scalar_r{r}"] = {"bits": 2 * r, **e, "floor": float(ev[r:].sum()) / energy}
    dec, used = alloc_decode(x, 32)
    res["codes"]["alloc_32bit"] = {"bits": 32, "directions": used, **error_shares(x, dec, y), "floor": float(ev[used:].sum()) / energy}
    for i, d in enumerate(residual_vq(x, [x], STAGES, torch.Generator().manual_seed(0), dim=99)[0]):
        res["codes"][f"rvq_{i + 1}"] = {"bits": 8 * (i + 1), **error_shares(x, d, y), "floor": 0.0}
    return res


def few_words(logits: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    """One and two stages with fewer or more words than classes. The bound allows s(k - 1) dimensions."""
    x = center(logits)
    ev, energy = between_eigenvalues(x, y), float(x.pow(2).sum(1).mean())
    res = {}
    for k in (8, 16, 32, 64, 128, 256):
        for i, d in enumerate(residual_vq(x, [x], 2, torch.Generator().manual_seed(0), k=k, dim=99)[0]):
            res[f"k{k}_s{i + 1}"] = {"dimensions": (i + 1) * (k - 1), **error_shares(x, d, y), "floor": float(ev[(i + 1) * (k - 1) :].sum()) / energy}
    return res


def wide_first(logits: torch.Tensor, y: torch.Tensor, n_seeds: int = 3) -> dict[str, Any]:
    """Four equal codebooks against a first codebook with a word per class, at the same number of bits.

    The sizes keep ImageNet's ratio of words to classes (256 and 1024 words for 1000 classes) at 100 classes.
    """
    x = center(logits)
    offset, basis = logits.float() - x, pca(x, 99)
    res: dict[str, Any] = {}
    for name, sizes in (("equal_26_26_26_26", (26, 26, 26, 26)), ("wide_102_26_26_6", (102, 26, 26, 6))):
        runs = []
        for seed in range(n_seeds):
            gen, r, total = torch.Generator().manual_seed(seed), x @ basis, 0.0
            for k in sizes:
                c = kmeans(r, k, gen)
                q = c[torch.cdist(r, c).argmin(1)]
                r, total = r - q, total + q
            dec = total @ basis.T
            z = error_split(logits.float(), dec + offset, y)
            runs.append({**error_shares(x, dec, y), "zkl": z["zkl"], "zkl_shared": z["zkl_shared"]})
        res[name] = {"bits": sum(torch.log2(torch.tensor(float(k))).item() for k in sizes), **{m: sum(v[m] for v in runs) / n_seeds for m in runs[0]}, "per_seed": runs}
    return res


def show(name: str, r: dict[str, Any]) -> None:
    print(name, f"between {r['between_share']:.3f}", *(f"{k}: {c['total']:.3f}/{c['shared']:.4f}/{c['floor']:.4f}" for k, c in r["codes"].items()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", metavar="REPO")
    ap.add_argument("--names", default="")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.external:
        from scripts.verify_external_teachers import MODELS, _features

        _sys.path.insert(0, a.external)
        for name in a.names.split(","):
            family = next(f for f, ns in MODELS.items() if name in ns)
            mod = importlib.import_module(f"pytorch_cifar_models.{family}")
            net = getattr(mod, f"cifar100_{name}")(pretrained=False)
            net.load_state_dict(torch.hub.load_state_dict_from_url(mod.cifar100_pretrained_weight_urls[name], map_location="cpu", progress=False, weights_only=True))
            f, y, acc, head = _features(net.eval(), train=True)
            with torch.no_grad():
                rec = {"train_acc": round(acc, 2), **audit(head(f), y)}
            with open(f"results/sharedfloor_{name}.json", "w") as fh:
                json.dump(rec, fh)
            show(name, rec)
        return
    if a.summarize:
        from scripts.verify_external_teachers import MODELS

        with open(OUT) as fh:
            out = json.load(fh)
        out["external"] = {}
        for name in (n for ns in MODELS.values() for n in ns):
            with open(f"results/sharedfloor_{name}.json") as fh:
                out["external"][name] = json.load(fh)
    else:
        from scripts.shared_error import load_pair

        out = {"caches": {}}
        for cache in ("r32x4_45k", "r56_45k"):
            td, y, tr = load_pair(cache)
            out["caches"][cache] = audit(td["logits"][tr], y[tr])
            show(cache, out["caches"][cache])
            out["caches"][cache]["few_words"] = few_words(td["logits"][tr], y[tr])
            out["caches"][cache]["wide_first"] = wide_first(td["logits"][tr], y[tr])
            print("  wide first", {k: {m: round(v[m], 4) for m in ("bits", "total", "shared", "zkl")} for k, v in out["caches"][cache]["wide_first"].items()})
            print("  few words", {k: (round(v["shared"], 4), round(v["floor"], 4)) for k, v in out["caches"][cache]["few_words"].items()})
    everything = [*out["caches"].values(), *out.get("external", {}).values()]
    out["floor_violations"] = sum(c["shared"] < c["floor"] - 1e-6 for r in everything for c in [*r["codes"].values(), *r.get("few_words", {}).values()])
    print("floor violations", out["floor_violations"], "over", sum(len(r["codes"]) + len(r.get("few_words", {})) for r in everything))
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    _os.chdir(_ROOT)
    torch.set_num_threads(3)
    main()
