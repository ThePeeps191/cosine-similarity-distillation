"""How many bits is the label worth, for a scalar and for a vector quantizer?

For each quantizer we trace full-space distortion against bits per row with and without class
conditioning, and read the label's value as the horizontal gap between the two curves. An ideal
coder gains at most log2(K) bits from the label (Gray 1973). Fixed-rate scalar coding has no such cap.

    .venv/bin/python scripts/verify_label_value.py                  # two cached teachers
    .venv/bin/python scripts/verify_label_value.py --transition     # codebook size against class count
    .venv/bin/python scripts/verify_label_value.py --external REPO  # 15 public networks
    .venv/bin/python scripts/verify_label_value.py --summarize-external

Criteria for the public networks, fixed after the two cached teachers and before any public network:
  * V1: the label is worth less than log2(100) = 6.64 bits to the residual vector quantizer at every
        measured point of every network;
  * V2: it is worth more than 6.64 bits to the scalar quantizer at every measured point.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from scripts.verify_icml_theory import stratified_split_indices  # noqa: E402
from simhash_csd.core import LLOYD_2BIT_LEVELS, LLOYD_2BIT_THRESH, logit_standardize  # noqa: E402

OUT = "artifacts/summary_icml_label_value.json"
K = 100
CACHES = {
    "r32x4_45k": "results/teacher_resnet32x4_feats_n8_fp32_f21beddb75.pt",
    "r56_45k": "results/teacher_resnet56_feats_n8_fp32_f64eb814b3.pt",
}


def class_means(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.stack([x[y == c].mean(0) for c in range(K)])


def pca(x: torch.Tensor, r: int) -> torch.Tensor:
    return torch.linalg.eigh(x.double().T @ x.double())[1][:, -r:].float()


def scalar_2bit(x_fit: torch.Tensor, xs: list[torch.Tensor], r: int, gen: torch.Generator) -> list[torch.Tensor]:
    """Top-r PCA, random rotation, 2-bit Lloyd-Max at one global scale."""
    R = pca(x_fit, r) @ torch.linalg.qr(torch.randn(r, r, generator=gen))[0]
    s = (x_fit @ R).pow(2).mean().sqrt()
    lo, hi = float(LLOYD_2BIT_LEVELS[2]), float(LLOYD_2BIT_LEVELS[3])
    out = []
    for x in xs:
        z = x @ R / s
        out.append((s * z.sign() * torch.where(z.abs() < LLOYD_2BIT_THRESH, lo, hi)) @ R.T)
    return out


def kmeans(x: torch.Tensor, k: int, gen: torch.Generator, iters: int = 15) -> torch.Tensor:
    c = x[torch.randperm(len(x), generator=gen)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        n = torch.bincount(a, minlength=k)
        s = torch.zeros_like(c).index_add_(0, a, x)
        refill = x[torch.randint(len(x), (k,), generator=gen)]
        c = torch.where((n == 0)[:, None], refill, s / n.clamp(min=1)[:, None])
    return c


def residual_vq(x_fit: torch.Tensor, xs: list[torch.Tensor], stages: int, gen: torch.Generator, k: int = 256, dim: int = 64) -> list[list[torch.Tensor]]:
    """Residual quantization in the top-``dim`` PCA space. Returns reconstructions after every stage."""
    V = pca(x_fit, min(dim, x_fit.shape[1]))
    r_fit, rs = x_fit @ V, [x @ V for x in xs]
    rec = [torch.zeros_like(r) for r in rs]
    out: list[list[torch.Tensor]] = [[] for _ in xs]
    for _ in range(stages):
        c = kmeans(r_fit, k, gen)
        r_fit = r_fit - c[torch.cdist(r_fit, c).argmin(1)]
        for i, r in enumerate(rs):
            q = c[torch.cdist(r, c).argmin(1)]
            rec[i] = rec[i] + q
            rs[i] = r - q
            out[i].append(rec[i] @ V.T)
    return out


def target_metrics(true: torch.Tensor, dec: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    z, h = logit_standardize(true), logit_standardize(dec)
    p = F.softmax(z / 2, 1)
    kl = float(4 * (p * (p.clamp(min=1e-12).log() - F.log_softmax(h / 2, 1))).sum(1).mean())
    mz, mh = class_means(z, y), class_means(h, y)
    return {"zkl_t2": round(kl, 5), "B": round(1 - float((mz - mh).pow(2).sum() / mz.pow(2).sum()), 4),
            "wc_cos": round(float(F.cosine_similarity(z - mz[y], h - mh[y], dim=1, eps=1e-8).mean()), 4)}


def bits_at(curve: list[tuple[float, float]], d: float) -> float | None:
    """Bits needed for distortion ``d`` by interpolating bits against log distortion."""
    b, e = np.array([p[0] for p in curve]), np.log([p[1] for p in curve])
    if not e.min() <= math.log(d) <= e.max():
        return None
    o = np.argsort(e)
    return float(np.interp(math.log(d), e[o], b[o]))


def audit_cache(path: str) -> dict[str, Any]:
    td = torch.load(path, map_location="cpu", weights_only=False)
    y = td["labels"].long()
    tr, _ = stratified_split_indices(y, K, 0.1, 0)
    return audit(td["l3"].float()[tr], td["logits"].float()[tr], y[tr])


def audit(f: torch.Tensor, L: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    x = f - f.mean(0)
    if x.shape[1] > 256:  # keep the top 256 principal directions; the dropped energy is recorded
        V = pca(x, 256)
        kept = x @ V
        dropped = 1 - float(kept.pow(2).sum() / x.pow(2).sum())
        x = kept
    else:
        dropped = 0.0
    lb = L.mean(0)
    ridge = 1e-6 * float(x.double().pow(2).sum()) / x.shape[1] * torch.eye(x.shape[1], dtype=torch.float64)
    head = torch.linalg.solve(x.double().T @ x.double() + ridge, x.double().T @ (L - lb).double()).float()
    M = class_means(x, y)
    u, energy, d = x - M[y], float(x.pow(2).sum()), x.shape[1]
    # d is 64 or 256; stop below full rank so that the curves stay in the truncation regime
    ranks = [2, 4, 8, 12, 16, 24, 32, 48, 60] + ([80, 96, 124] if d > 64 else [])
    out: dict[str, Any] = {"n_rows": len(y), "d": d, "energy_dropped_by_pca256": round(dropped, 6), "curves": {}}
    for q in ("scalar", "residual_vq"):
        for cond in (False, True):
            src, base = (u, M[y]) if cond else (x, torch.zeros(1))
            gen = torch.Generator().manual_seed(0)
            if q == "scalar":
                recs = [(2.0 * r, scalar_2bit(src, [src], r, gen)[0]) for r in ranks]
            else:
                recs = [(8.0 * (i + 1), h) for i, h in enumerate(residual_vq(src, [src], 8, gen, dim=d)[0])]
            out["curves"][f"{q}_{'class' if cond else 'global'}"] = [
                {"bits": b, "mse": round(float((x - base - h).pow(2).sum()) / energy, 6), **target_metrics(L, (base + h) @ head + lb, y)}
                for b, h in recs]
    out["label_value_bits"] = {}
    for q in ("scalar", "residual_vq"):
        g = [(p["bits"], p["mse"]) for p in out["curves"][f"{q}_global"]]
        vals = []
        for p in out["curves"][f"{q}_class"]:
            b = bits_at(g, p["mse"])
            if b is not None:
                vals.append({"mse": p["mse"], "class_bits": p["bits"], "global_bits": round(b, 2), "value": round(b - p["bits"], 2)})
        out["label_value_bits"][q] = vals
    return out


def transition(path: str) -> dict[str, Any]:
    """Label value against codebook size k and class count Kc. Fitted on 30k rows, measured on the other 15k."""
    td = torch.load(path, map_location="cpu", weights_only=False)
    y, f = td["labels"].long(), td["l3"].float()
    tr, _ = stratified_split_indices(y, K, 0.1, 0)
    perm = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(1))]
    fit, ev = perm[:30000], perm[30000:]
    rows = []
    settings = [(K, k, st, 0) for k, st in ((32, 12), (64, 8), (128, 6), (256, 5), (512, 5), (1024, 4))]
    settings += [(kc, 32, 7, s) for kc in (10, 25, 50) for s in range(3)]
    for kc, k, stages, seed in settings:
        cls = torch.randperm(K, generator=torch.Generator().manual_seed(100 + seed))[:kc] if kc < K else torch.arange(K)
        remap = torch.full((K,), -1).scatter_(0, cls, torch.arange(kc))
        a, b = fit[remap[y[fit]] >= 0], ev[remap[y[ev]] >= 0]
        ya, yb = remap[y[a]], remap[y[b]]
        xa, xb = f[a] - f[a].mean(0), f[b] - f[a].mean(0)
        m = torch.stack([xa[ya == c].mean(0) for c in range(kc)])
        e = float(xb.pow(2).sum())
        curve = {}
        for cond in (False, True):
            sa, sb = (xa - m[ya], xb - m[yb]) if cond else (xa, xb)
            rec = residual_vq(sa, [sb], stages, torch.Generator().manual_seed(seed), k=k, dim=f.shape[1])[0]
            curve[cond] = [(math.log2(k) * (i + 1), float((sb - h).pow(2).sum()) / e) for i, h in enumerate(rec)]
        vals = [round(g - bits, 2) for bits, d in curve[True] if (g := bits_at(curve[False], d)) is not None]
        rows.append({"K": kc, "k": k, "class_subset_seed": seed, "log2_K": round(math.log2(kc), 3), "values_by_stage": vals,
                     "median_value": round(float(np.median(vals)), 2) if vals else None})
    return {"n_fit": len(fit), "n_eval": len(ev), "settings": rows}


def residual_vq_logits(td: dict[str, Any], fit_idx: torch.Tensor, class_cond: bool, stages: int = 4, dim: int = 64) -> tuple[torch.Tensor, int]:
    """Decoded teacher logits for every row from a ``stages``-byte residual-VQ code, and its total size in bytes.

    A readout-only table stores each codeword as its INT8 logit contribution (K + 2 bytes), INT8 class
    logits when conditioned, and FP16 mean logits.
    """
    from simhash_csd.core import dequantize_fingerprints, quantize_fingerprints

    f, L, y = td["l3"].float(), td["logits"].float(), td["labels"].long()
    x, lb = f - f[fit_idx].mean(0), L[fit_idx].mean(0)
    xf = x[fit_idx].double()
    ridge = 1e-6 * float(xf.pow(2).sum()) / x.shape[1] * torch.eye(x.shape[1], dtype=torch.float64)
    head = torch.linalg.solve(xf.T @ xf + ridge, xf.T @ (L[fit_idx] - lb).double()).float()

    def int8(t: torch.Tensor) -> torch.Tensor:
        return dequantize_fingerprints(quantize_fingerprints(t, mode="int8"))

    out = lb.half().float().expand(len(x), -1).clone()
    size = len(x) * stages + stages * 256 * (K + 2) + 2 * K
    if class_cond:
        M = class_means(x[fit_idx], y[fit_idx])
        x = x - M[y]
        out += int8(M @ head)[y]
        size += K * (K + 2)
    V = pca(x[fit_idx], min(dim, x.shape[1]))
    r = x @ V
    gen = torch.Generator().manual_seed(0)
    for _ in range(stages):
        c = kmeans(r[fit_idx], 256, gen)
        a = torch.cdist(r, c).argmin(1)
        out += int8(c @ V.T @ head)[a]
        r = r - c[a]
    return out, size


def cluster_scalar_logits(td: dict[str, Any], fit_idx: torch.Tensor, n_clusters: int = 256, r: int = 12) -> tuple[torch.Tensor, int]:
    """Decoded logits when an unsupervised cluster index replaces the label: 8-bit index plus 2-bit rank-r residuals."""
    from simhash_csd.core import dequantize_fingerprints, quantize_fingerprints

    f, L = td["l3"].float(), td["logits"].float()
    x, lb = f - f[fit_idx].mean(0), L[fit_idx].mean(0)
    xf = x[fit_idx].double()
    ridge = 1e-6 * float(xf.pow(2).sum()) / x.shape[1] * torch.eye(x.shape[1], dtype=torch.float64)
    head = torch.linalg.solve(xf.T @ xf + ridge, xf.T @ (L[fit_idx] - lb).double()).float()
    gen = torch.Generator().manual_seed(0)
    c = kmeans(x[fit_idx], n_clusters, gen)
    a = torch.cdist(x, c).argmin(1)
    u = x - c[a]
    rec = scalar_2bit(u[fit_idx], [u], r, gen)[0]
    cl = dequantize_fingerprints(quantize_fingerprints(c @ head, mode="int8"))
    size = len(x) * (1 + r // 4) + n_clusters * (K + 2) + K * (r + 2) + 2 * K + 4
    return lb.half().float() + cl[a] + rec @ head, size


def external(repo: str) -> None:
    from scripts.verify_external_teachers import _features, _part_path

    sys.path.insert(0, repo)
    with open("artifacts/summary_icml_external_teachers.json") as fh:
        nets = json.load(fh)["networks"]
    for name, meta in nets.items():
        out = _part_path(name).replace("external_", "labelvalue_")
        if os.path.exists(out):
            continue
        mod = importlib.import_module(f"pytorch_cifar_models.{meta['family']}")
        net = getattr(mod, f"cifar100_{name}")(pretrained=False)
        net.load_state_dict(torch.hub.load_state_dict_from_url(mod.cifar100_pretrained_weight_urls[name], map_location="cpu", progress=False, weights_only=True))
        net.eval()
        f, y, _, head = _features(net, train=True)
        with torch.no_grad():
            res = audit(f, head(f), y)
        with open(out, "w") as fh:
            json.dump(res, fh)
        print(name, {q: (min(v["value"] for v in vs), max(v["value"] for v in vs)) for q, vs in res["label_value_bits"].items() if vs}, flush=True)
        del f, net
        gc.collect()


def summarize_external() -> None:
    with open("artifacts/summary_icml_external_teachers.json") as fh:
        names = list(json.load(fh)["networks"])
    nets = {}
    for n in names:
        with open(f"results/labelvalue_{n}.json") as fh:
            nets[n] = json.load(fh)
    val = {q: [v["value"] for r in nets.values() for v in r["label_value_bits"][q]] for q in ("scalar", "residual_vq")}
    out = {
        "log2_K": round(math.log2(K), 3), "n_networks": len(nets),
        **{q: {"n_points": len(v), "min": min(v), "median": round(float(np.median(v)), 2), "max": max(v)} for q, v in val.items()},
        "V1_vq_below_log2K": max(val["residual_vq"]) < math.log2(K), "V2_scalar_above_log2K": min(val["scalar"]) > math.log2(K),
        "networks": nets,
    }
    with open(OUT.replace(".json", "_external.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "networks"}, indent=1))


def main() -> None:
    out: dict[str, Any] = {"log2_K": round(math.log2(K), 3), "caches": {k: audit_cache(p) for k, p in CACHES.items()}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for k, c in out["caches"].items():
        for q, v in c["label_value_bits"].items():
            print(k, q, [(r["class_bits"], r["value"]) for r in v])
        for q, pts in c["curves"].items():
            print("  ", q, [(p["bits"], p["mse"], p["zkl_t2"], p["wc_cos"]) for p in pts if p["bits"] in (8, 16, 24, 32, 64)])


if __name__ == "__main__":
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", metavar="REPO")
    ap.add_argument("--summarize-external", action="store_true")
    ap.add_argument("--transition", choices=[*CACHES, "merge"])
    a = ap.parse_args()
    torch.set_num_threads(3)
    if a.transition == "merge":
        merged = {}
        for t in CACHES:
            with open(f"results/labeltransition_{t}.json") as fh:
                merged[t] = json.load(fh)
        with open(OUT.replace(".json", "_transition.json"), "w") as fh:
            json.dump(merged, fh, indent=1)
    elif a.transition:
        res = transition(CACHES[a.transition])
        with open(f"results/labeltransition_{a.transition}.json", "w") as fh:
            json.dump(res, fh)
        for r in res["settings"]:
            print(a.transition, r["K"], r["k"], r["median_value"], r["values_by_stage"], flush=True)
    elif a.external:
        external(a.external)
    elif a.summarize_external:
        summarize_external()
    else:
        main()
