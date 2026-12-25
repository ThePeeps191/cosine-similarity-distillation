"""How many bits is the label worth to a scalar code and to a vector quantizer?

For a code family with an operating point at every integer bit budget, the label's value at a
conditioned point (b bits, distortion D) is the smallest budget at which the class-blind code reaches
distortion D, minus b. No interpolation is involved. Families:
  * rvq      residual VQ with k-word stages; the last stage may use fewer words;
  * alloc    PCA coordinates with greedy integer bit allocation, Lloyd-Max quantizers of 1 to 6 bits;
  * uniform  the paper's code: top-r PCA, random rotation, 2 bits per coordinate.
An ideal coder gains at most log2(K) bits (Gray 1973). ``spectral_bound`` is a proven lower bound for
``uniform``: a class-blind rank-q code cannot reach D unless its q leading components hold 1 - D of
the energy, so the value is at least 2 (q - r).

    .venv/bin/python scripts/verify_label_value.py CACHE            # r32x4_45k or r56_45k
    .venv/bin/python scripts/verify_label_value.py --merge
    .venv/bin/python scripts/verify_label_value.py --transition CACHE | merge
    .venv/bin/python scripts/verify_label_value.py --external REPO [--shard i/n]
    .venv/bin/python scripts/verify_label_value.py --summarize-external

Criteria for the 15 public networks. They replace an earlier version (V1, V2) that relied on
interpolating between 8-bit stages; two networks had been seen under that version. Fixed before any
network was measured at one-bit resolution, with conditioned points at 8, 12, ..., 32 bits:
  * W1: the value for residual VQ (k = 256) is at most log2(k) = 8 bits at every point, and its median
        over all points is below log2(100) = 6.64;
  * W2: the value for the bit-allocated scalar code exceeds 8 bits at every point;
  * W3: the spectral bound never exceeds the measured value of the uniform code.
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
from simhash_csd.core import LLOYD_2BIT_LEVELS, LLOYD_2BIT_THRESH, _gaussian_lloyd_max_codebook, logit_standardize  # noqa: E402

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
    R = pca(x_fit, r) @ torch.linalg.qr(torch.randn(r, r, generator=gen))[0].to(x_fit.device)
    s = (x_fit @ R).pow(2).mean().sqrt()
    lo, hi = float(LLOYD_2BIT_LEVELS[2]), float(LLOYD_2BIT_LEVELS[3])
    out = []
    for x in xs:
        z = x @ R / s
        out.append((s * z.sign() * torch.where(z.abs() < LLOYD_2BIT_THRESH, lo, hi)) @ R.T)
    return out


def kmeans(x: torch.Tensor, k: int, gen: torch.Generator, iters: int = 15) -> torch.Tensor:
    c = x[torch.randperm(len(x), generator=gen, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        n = torch.bincount(a, minlength=k)
        s = torch.zeros_like(c).index_add_(0, a, x)
        refill = x[torch.randint(len(x), (k,), generator=gen, device=x.device)]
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


def rvq_curve(x: torch.Tensor, max_bits: int, gen: torch.Generator, k: int = 256, x_eval: torch.Tensor | None = None) -> list[tuple[int, float]]:
    """(bits, squared error) at every integer budget: full k-word stages plus one smaller final stage."""
    b = int(math.log2(k))
    rf, re = x.clone(), (x if x_eval is None else x_eval).clone()
    pts: list[tuple[int, float]] = []
    done = 0
    while done < max_bits:
        q = re
        for j in range(1, b + 1):
            if done + j > max_bits:
                break
            c = kmeans(rf, 2**j, gen, iters=12)
            q = re - c[torch.cdist(re, c).argmin(1)]
            pts.append((done + j, float(q.pow(2).sum())))
        if done + b <= max_bits:
            rf = rf - c[torch.cdist(rf, c).argmin(1)]
            re = q
        done += b
    return pts


def alloc_curve(x: torch.Tensor, max_bits: int) -> list[tuple[int, float]]:
    """Greedy bit allocation over PCA coordinates (largest predicted Gaussian gain first), measured error."""
    books = {b: _gaussian_lloyd_max_codebook(b) for b in range(1, 7)}
    dist = [1.0] + [float(books[b][2]) for b in range(1, 7)]
    lam, V = torch.linalg.eigh(x.double().T @ x.double() / len(x))
    lam = lam.clamp(min=1e-15).numpy()
    z = x @ V.float()
    bits = np.zeros(len(lam), dtype=int)
    err = z.pow(2).sum(0).double().numpy()
    pts = []
    for t in range(1, max_bits + 1):
        gain = np.array([v * (dist[b] - dist[b + 1]) if b < 6 else -1.0 for v, b in zip(lam, bits)])
        j = int(gain.argmax())
        bits[j] += 1
        lv, th, _ = books[int(bits[j])]
        s = math.sqrt(lam[j])
        idx = torch.bucketize(z[:, j] / s, torch.tensor(th, dtype=torch.float32))
        err[j] = float((z[:, j] - s * torch.tensor(lv, dtype=torch.float32)[idx]).pow(2).sum())
        pts.append((t, float(err.sum())))
    return pts


def label_value(blind: list[tuple[int, float]], cond: list[tuple[int, float]], at: list[int]) -> list[dict[str, Any]]:
    out = []
    for b, e in cond:
        if b in at:
            ok = [g for g, eg in blind if eg <= e]
            out.append({"class_bits": b, "blind_bits": min(ok) if ok else None, "value": min(ok) - b if ok else None})
    return out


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
    u, energy, d = x - class_means(x, y)[y], float(x.pow(2).sum()), x.shape[1]
    lam = torch.linalg.eigvalsh(x.double().T @ x.double()).flip(0)
    eta = lam.cumsum(0) / lam.sum()
    grid = list(range(8, 33, 4))
    out: dict[str, Any] = {"n_rows": len(y), "d": d, "energy_dropped_by_pca256": round(dropped, 6), "rho_full": round(float(u.pow(2).sum()) / energy, 5)}
    curves = {
        "rvq_blind": rvq_curve(x, 48, torch.Generator().manual_seed(0)), "rvq_class": rvq_curve(u, 32, torch.Generator().manual_seed(0)),
        "alloc_blind": alloc_curve(x, min(6 * d, 600)), "alloc_class": alloc_curve(u, 32),
    }
    out["value"] = {q: label_value(curves[f"{q}_blind"], curves[f"{q}_class"], grid) for q in ("rvq", "alloc")}
    gen = torch.Generator().manual_seed(0)
    blind = [(2 * r, float((x - scalar_2bit(x, [x], r, gen)[0]).pow(2).sum())) for r in range(2, d + 1)]
    uni = []
    for r in (2, 4, 8, 16):
        e = float((u - scalar_2bit(u, [u], r, gen)[0]).pow(2).sum())
        q = int((eta >= 1 - e / energy).nonzero()[0]) + 1
        ok = [b for b, eb in blind if eb <= e]
        uni.append({"class_bits": 2 * r, "nmse": round(e / energy, 5), "value": min(ok) - 2 * r if ok else None, "spectral_bound": 2 * (q - r),
                    "blind_best_nmse": round(min(eb for _, eb in blind) / energy, 5)})
    out["value"]["uniform"] = uni
    out["curves"] = {k: [[b, round(e / energy, 6)] for b, e in v if b <= 64 or b % 8 == 0] for k, v in curves.items()}
    out["curves"]["uniform_blind"] = [[b, round(e / energy, 6)] for b, e in blind]
    return out


def additive_cap(k: int, kc: int) -> int:
    """Most bits the label can save an optimized additive code with k-word codebooks (Theorem 1, part 2)."""
    m = math.ceil((kc - 1) / (k - 1))
    return (m - 1) * int(round(math.log2(k))) + math.ceil(math.log2(kc - (m - 1) * (k - 1)))


def transition(path: str) -> dict[str, Any]:
    """Label value against codebook size k and class count Kc. Fitted on 30k rows, measured on the other 15k."""
    td = torch.load(path, map_location="cpu", weights_only=False)
    y, f = td["labels"].long(), td["l3"].float()
    tr, _ = stratified_split_indices(y, K, 0.1, 0)
    perm = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(1))]
    fit, ev = perm[:30000], perm[30000:]
    rows = []
    settings = [(K, k, st, 0) for k, st in ((16, 13), (32, 10), (64, 6), (128, 5), (256, 5), (512, 4), (1024, 4))]
    settings += [(kc, 32, 6, s) for kc in (10, 25, 50) for s in range(3)]
    for kc, k, stages, seed in settings:
        cls = torch.randperm(K, generator=torch.Generator().manual_seed(100 + seed))[:kc] if kc < K else torch.arange(K)
        remap = torch.full((K,), -1).scatter_(0, cls, torch.arange(kc))
        a, b = fit[remap[y[fit]] >= 0], ev[remap[y[ev]] >= 0]
        ya, yb = remap[y[a]], remap[y[b]]
        xa, xb = f[a] - f[a].mean(0), f[b] - f[a].mean(0)
        m = torch.stack([xa[ya == c].mean(0) for c in range(kc)])
        b = int(math.log2(k))
        g = [torch.Generator().manual_seed(seed) for _ in range(2)]
        cond = rvq_curve(xa - m[ya], 3 * b, g[1], k=k, x_eval=xb - m[yb])
        blind = rvq_curve(xa, stages * b, g[0], k=k, x_eval=xb)
        vals = [v["value"] for v in label_value(blind, cond, list(range(b, 3 * b + 1)))]
        got = [v for v in vals if v is not None]
        rows.append({"K": kc, "k": k, "class_subset_seed": seed, "log2_K": round(math.log2(kc), 3), "cap": additive_cap(k, kc), "values": vals,
                     "median_value": float(np.median(got)) if len(got) == len(vals) else None})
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
    rot = pca(u[fit_idx], r) @ torch.linalg.qr(torch.randn(r, r, generator=gen))[0]
    s = (u[fit_idx] @ rot).pow(2).mean().sqrt()
    z = u @ rot / s
    coef = s * z.sign() * torch.where(z.abs() < LLOYD_2BIT_THRESH, float(LLOYD_2BIT_LEVELS[2]), float(LLOYD_2BIT_LEVELS[3]))
    cl = dequantize_fingerprints(quantize_fingerprints(c @ head, mode="int8"))
    size = len(x) * (1 + r // 4) + n_clusters * (K + 2) + K * (r + 2) + 2 * K + 4
    w = dequantize_fingerprints(quantize_fingerprints(rot.T @ head, mode="int8"))  # projected head, INT8 as charged
    return lb.half().float() + cl[a] + coef @ w, size


def allocated_scalar_logits(td: dict[str, Any], fit_idx: torch.Tensor, bits: int = 32) -> tuple[torch.Tensor, int]:
    """Class-blind scalar code with greedy bit allocation over principal components, decoded to logits."""
    from simhash_csd.core import dequantize_fingerprints, quantize_fingerprints

    f, L = td["l3"].float(), td["logits"].float()
    x, lb = f - f[fit_idx].mean(0), L[fit_idx].mean(0)
    xf = x[fit_idx].double()
    ridge = 1e-6 * float(xf.pow(2).sum()) / x.shape[1] * torch.eye(x.shape[1], dtype=torch.float64)
    head = torch.linalg.solve(xf.T @ xf + ridge, xf.T @ (L[fit_idx] - lb).double()).float()
    books = {b: _gaussian_lloyd_max_codebook(b) for b in range(1, 7)}
    dist = [1.0] + [float(books[b][2]) for b in range(1, 7)]
    lam, V = torch.linalg.eigh(xf.T @ xf / len(xf))
    lam = lam.clamp(min=1e-15).numpy()
    alloc = np.zeros(len(lam), dtype=int)
    for _ in range(bits):
        alloc[int(np.argmax([v * (dist[b] - dist[b + 1]) if b < 6 else -1.0 for v, b in zip(lam, alloc)]))] += 1
    used = np.flatnonzero(alloc)
    z = x @ V[:, used.tolist()].float()
    q = torch.empty_like(z)
    for i, j in enumerate(used):
        lv, th, _ = books[int(alloc[j])]
        s = math.sqrt(lam[j])
        q[:, i] = s * torch.tensor(lv, dtype=torch.float32)[torch.bucketize(z[:, i] / s, torch.tensor(th, dtype=torch.float32))]
    w = dequantize_fingerprints(quantize_fingerprints(V[:, used.tolist()].float().T @ head, mode="int8"))
    size = (len(x) * bits + 7) // 8 + len(used) * (K + 2 + 2 + 1) + 2 * K
    return lb.half().float() + q @ w, size


def alloc_decode(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    """Greedy bit allocation over the principal components of centered ``x``. Returns the decoded rows and the directions used."""
    books = {b: _gaussian_lloyd_max_codebook(b) for b in range(1, 7)}
    dist = [1.0] + [float(books[b][2]) for b in range(1, 7)]
    lam, V = torch.linalg.eigh(x.double().T @ x.double() / len(x))
    lam = lam.clamp(min=1e-15).cpu().numpy()
    alloc = np.zeros(len(lam), dtype=int)
    for _ in range(bits):
        alloc[int(np.argmax([v * (dist[b] - dist[b + 1]) if b < 6 else -1.0 for v, b in zip(lam, alloc)]))] += 1
    used = np.flatnonzero(alloc)
    z = x @ V[:, used.tolist()].float()
    q = torch.empty_like(z)
    for i, j in enumerate(used):
        lv, th, _ = books[int(alloc[j])]
        s = math.sqrt(lam[j])
        levels, cuts = (torch.tensor(v, dtype=torch.float32, device=x.device) for v in (lv, th))
        q[:, i] = s * levels[torch.bucketize((z[:, i] / s).contiguous(), cuts)]
    return q @ V[:, used.tolist()].float().T, len(used)


def total_bytes() -> None:
    """Predictive distortion against the size of the whole table (Figure 3)."""
    from scripts.predict_student_ranking import _readout

    out: dict[str, Any] = {}
    for name, path in CACHES.items():
        td = torch.load(path, map_location="cpu", weights_only=False)
        y = td["labels"].long()
        tr, _ = stratified_split_indices(y, K, 0.1, 0)
        rows: dict[str, tuple[torch.Tensor, int]] = {}
        for st in (1, 2, 3, 4, 6):
            for cond in (False, True):
                rows[f"rvq{st}_{'class' if cond else 'global'}"] = residual_vq_logits(td, tr, cond, stages=st)
        for r in (8, 16, 24, 32):
            rows[f"scalar{r}_global"] = _readout(td, tr, r, "none")
            rows[f"scalar{r}_prepca"] = _readout(td, tr, r, "class_residual", "pre_pca")
        for b in (16, 32, 48, 64):
            rows[f"alloc{b}_global"] = allocated_scalar_logits(td, tr, b)
        rows["kmeans256_r12"] = cluster_scalar_logits(td, tr)
        cm = _readout(td, tr, 16, "class_residual", "pre_pca", control="centroid_only")[0]
        rows["class_mean"] = (cm, K * (K + 2) + 2 * K)  # INT8 class logits and FP16 mean logits are all a decoder needs
        out[name] = {k: {"bytes": b, **target_metrics(td["logits"].float()[tr], d[tr], y[tr])} for k, (d, b) in rows.items()}
        for k, v in out[name].items():
            print(name, k, v)
    with open("artifacts/summary_icml_total_bytes.json", "w") as fh:
        json.dump(out, fh, indent=1)


def external(repo: str, shard: str) -> None:
    from scripts.verify_external_teachers import _features, _part_path

    sys.path.insert(0, repo)
    with open("artifacts/summary_icml_external_teachers.json") as fh:
        nets = json.load(fh)["networks"]
    i, n = map(int, shard.split("/"))
    for name, meta in list(nets.items())[i::n]:
        out = _part_path(name).replace("external_", "labelvalue1b_")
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
        print(name, {q: [v["value"] for v in vs] for q, vs in res["value"].items()}, [v["spectral_bound"] for v in res["value"]["uniform"]], flush=True)
        del f, net
        gc.collect()


def summarize_external() -> None:
    with open("artifacts/summary_icml_external_teachers.json") as fh:
        names = list(json.load(fh)["networks"])
    nets = {}
    for n in names:
        with open(f"results/labelvalue1b_{n}.json") as fh:
            nets[n] = json.load(fh)
    val = {q: [v["value"] for r in nets.values() for v in r["value"][q]] for q in ("rvq", "alloc")}
    uni = [v for r in nets.values() for v in r["value"]["uniform"]]
    big = [math.inf if v is None else v for v in val["alloc"]]
    out = {
        "log2_K": round(math.log2(K), 3), "n_networks": len(nets),
        "rvq": {"n": len(val["rvq"]), "min": min(val["rvq"]), "median": float(np.median(val["rvq"])), "max": max(val["rvq"])},
        "alloc": {"n": len(big), "min": min(big), "median": float(np.median(big)), "n_not_reached": sum(v is None for v in val["alloc"])},
        "spectral_bound": {"min": min(v["spectral_bound"] for v in uni), "median": float(np.median([v["spectral_bound"] for v in uni])), "max": max(v["spectral_bound"] for v in uni)},
        "W1": max(val["rvq"]) <= 8 and float(np.median(val["rvq"])) < math.log2(K), "W2": min(big) > 8,
        "W3": all(v["value"] is None or v["spectral_bound"] <= v["value"] for v in uni),
        "networks": nets,
    }
    with open(OUT.replace(".json", "_external.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "networks"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", nargs="?", choices=list(CACHES))
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--transition", choices=[*CACHES, "merge"])
    ap.add_argument("--external", metavar="REPO")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--summarize-external", action="store_true")
    ap.add_argument("--total-bytes", action="store_true")
    a = ap.parse_args()

    def merge(stem: str, out: str, extra: dict[str, Any]) -> None:
        merged = dict(extra)
        for t in CACHES:
            with open(f"results/{stem}_{t}.json") as fh:
                merged[t] = json.load(fh)
        with open(out, "w") as fh:
            json.dump(merged, fh, indent=1)

    if a.total_bytes:
        total_bytes()
    elif a.merge:
        merge("labelvalue1b", OUT, {"log2_K": round(math.log2(K), 3)})
    elif a.transition == "merge":
        merge("labeltransition", OUT.replace(".json", "_transition.json"), {})
    elif a.transition:
        res = transition(CACHES[a.transition])
        with open(f"results/labeltransition_{a.transition}.json", "w") as fh:
            json.dump(res, fh)
        for r in res["settings"]:
            print(a.transition, r["K"], r["k"], "cap", r["cap"], "median", r["median_value"], r["values"], flush=True)
    elif a.external:
        external(a.external, a.shard)
    elif a.summarize_external:
        summarize_external()
    elif a.cache:
        res = audit_cache(CACHES[a.cache])
        with open(f"results/labelvalue1b_{a.cache}.json", "w") as fh:
            json.dump(res, fh)
        print(a.cache, json.dumps(res["value"]))


if __name__ == "__main__":
    os.chdir(ROOT)
    torch.set_num_threads(3)
    main()
