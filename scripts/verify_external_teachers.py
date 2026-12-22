"""Out-of-sample test of the conditional-distortion predictor on third-party CIFAR-100 classifiers.

The 23 longitudinal checkpoints come from three teacher runs trained for this project. This script
evaluates the same zero-parameter predictor on 15 independently trained public networks from five
families (ResNet, VGG-BN, MobileNetV2, ShuffleNetV2, RepVGG; penultimate width 64 to 2048), with no
change to the predictor code (``verify_icml_theory.eval_cache_distortion``).

Protocol, fixed before any network was evaluated:
  * features: single clean view of all 50,000 CIFAR-100 training images, input of the last Linear;
  * ranks: every r in {16, 60, 124} with r <= d;
  * E1 (accuracy): median relative error of the predicted projected gain below 1.0%;
  * E2 (value over the naive rule): lower error than 1/rho_r on at least two thirds of settings;
  * E3 (Pre-PCA decomposition): E_Post - E_Pre equals the two-trace sum to 1e-4 on every setting.

Weights and model code: github.com/chenyaofo/pytorch-cifar-models at the pinned commit (BSD-3).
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
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from scripts.verify_icml_theory import eval_cache_distortion
from simhash_csd.data import _load_raw_cifar100

PIN = "786c16252c0fc58ee9adac063f8337cc4a7a497a"
MODELS = {
    "resnet": ["resnet20", "resnet32", "resnet44", "resnet56"],
    "vgg": ["vgg11_bn", "vgg13_bn", "vgg16_bn", "vgg19_bn"],
    "mobilenetv2": ["mobilenetv2_x0_5", "mobilenetv2_x1_0"],
    "shufflenetv2": ["shufflenetv2_x0_5", "shufflenetv2_x1_0", "shufflenetv2_x2_0"],
    "repvgg": ["repvgg_a0", "repvgg_a2"],
}
RANKS = (16, 60, 124)
MEAN, STD = (0.5070, 0.4865, 0.4409), (0.2673, 0.2564, 0.2761)
OUT = "artifacts/summary_icml_external_teachers.json"


def _part_path(name: str) -> str:
    return f"results/external_{name}.json"


@torch.no_grad()
def _features(net: nn.Module, train: bool, limit: int | None = None) -> tuple[torch.Tensor, torch.Tensor, float, nn.Linear]:
    head = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
    buf: list[torch.Tensor] = []
    hook = head.register_forward_pre_hook(lambda _m, inp: buf.append(inp[0].detach().flatten(1).clone()))
    imgs, y = _load_raw_cifar100("./data", train=train)
    imgs, y = imgs[:limit], y[:limit]
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    hit = 0
    for s in range(0, len(imgs), 500):
        lg = net((imgs[s : s + 500].float() - mean) / std)
        hit += int((lg.argmax(1) == y[s : s + 500]).sum())
    hook.remove()
    return torch.cat(buf), y.long(), 100.0 * hit / len(imgs), head


def _decomposition(f: torch.Tensor, y: torch.Tensor, r: int, K: int = 100) -> dict[str, float]:
    x = (f - f.mean(0)).double()
    x = x / x.pow(2).sum(1).mean().sqrt()
    mu = torch.stack([x[y == c].mean(0) for c in range(K)])
    u = x - mu[y]
    S_t, S_w = x.T @ x / len(x), u.T @ u / len(x)
    V_t, V_w = torch.linalg.eigh(S_t)[1][:, -r:], torch.linalg.eigh(S_w)[1][:, -r:]
    P_t, P_w = V_t @ V_t.T, V_w @ V_w.T
    omit = float(torch.trace(S_t - S_w) - torch.trace(P_t @ (S_t - S_w)))
    realloc = float(torch.trace((P_w - P_t) @ S_w))
    e_post = float((x - x @ P_t).pow(2).sum(1).mean())
    e_pre = float((u - u @ P_w).pow(2).sum(1).mean())
    return {"omitted_centroid": round(omit, 6), "reallocation": round(realloc, 6), "observed_diff": round(e_post - e_pre, 6)}


def evaluate(family: str, name: str, repo: str) -> None:
    _sys.path.insert(0, repo)
    net = getattr(importlib.import_module(f"pytorch_cifar_models.{family}"), f"cifar100_{name}")(pretrained=False)
    urls = importlib.import_module(f"pytorch_cifar_models.{family}").cifar100_pretrained_weight_urls
    sd = torch.hub.load_state_dict_from_url(urls[name], map_location="cpu", progress=False, weights_only=True)
    net.load_state_dict(sd)
    net.eval()
    _, _, te, _ = _features(net, train=False)
    f, y, tr, _ = _features(net, train=True)
    rec: dict[str, Any] = {"family": family, "weights": urls[name].rsplit("/", 1)[1], "d": f.shape[1],
                           "train_acc": round(tr, 2), "test_acc": round(te, 2), "ranks": {}}
    for r in RANKS:
        if r <= f.shape[1]:
            e = eval_cache_distortion(f, y, 100, r)
            e["naive_rel_err_pct"] = round(100.0 * abs(e["naive_1_over_rho"] - e["obs_gain_proj"]) / e["obs_gain_proj"], 2)
            rec["ranks"][str(r)] = {**e, "decomposition": _decomposition(f, y, r)}
    with open(_part_path(name), "w") as fh:
        json.dump(rec, fh, indent=2)
    print(name, {k: v for k, v in rec.items() if k != "ranks"},
          {r: (e["rho_r"], e["obs_gain_proj"], e["pred_rel_err_pct"], e["naive_rel_err_pct"]) for r, e in rec["ranks"].items()}, flush=True)


def summarize() -> None:
    names = [n for ns in MODELS.values() for n in ns]
    recs = {n: json.load(open(_part_path(n))) for n in names}
    rows = [e for rec in recs.values() for e in rec["ranks"].values()]
    pe = np.array([e["pred_rel_err_pct"] for e in rows])
    ne = np.array([e["naive_rel_err_pct"] for e in rows])
    dec = [abs(sum((e["decomposition"]["omitted_centroid"], e["decomposition"]["reallocation"])) - e["decomposition"]["observed_diff"]) for e in rows]
    out = {
        "source": "github.com/chenyaofo/pytorch-cifar-models", "commit": PIN, "n_networks": len(recs), "n_settings": len(rows),
        "predictor_err_pct": {"median": round(float(np.median(pe)), 2), "mean": round(float(pe.mean()), 2), "max": round(float(pe.max()), 2)},
        "naive_err_pct": {"median": round(float(np.median(ne)), 2), "mean": round(float(ne.mean()), 2), "max": round(float(ne.max()), 2)},
        "predictor_wins": int((pe < ne).sum()),
        "E1_median_below_1pct": bool(np.median(pe) < 1.0),
        "E2_wins_two_thirds": bool((pe < ne).mean() >= 2 / 3),
        "E3_decomposition_exact": bool(max(dec) < 1e-4),
        "networks": recs,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "networks"}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", help="checkout of pytorch-cifar-models at PIN")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.summarize:
        summarize()
        return
    i, n = map(int, a.shard.split("/"))
    todo = [(f, m) for f, ms in MODELS.items() for m in ms][i::n]
    for f, m in todo:
        if not os.path.exists(_part_path(m)):
            evaluate(f, m, a.repo)


if __name__ == "__main__":
    main()
