"""5-seed Headless NLP validation of Bussgang-Procrustes SimHash-CSD (BGE-large -> BERT-mini).

Tests the EXACT same zero-byte Bussgang-Procrustes 1-bit hyperplane alignment
(BussgangProjector + sqrt(2/pi)-calibrated orth_mse, 0 extra storage bytes,
0 extra inference parameters, 0 labels) on headless 335M BGE-large -> 11M BERT-mini.

Existing 5-seed references (results/summary_nlp_bge_large_stsb.json):
- Pretrained BERT-mini (no KD):          54.46
- Learned-Projector MSE (Reimers 2020):  61.03 +- 0.79  (195.3 MB)
- Learned-Projector Cosine-MSE:          64.15 +- 0.53  (195.3 MB)
- Iso-Storage INT8 JL (r=32):            67.07 +- 1.47  (1.62 MB)
- Live Online BGE-large SP (3 seeds):    68.63 +- 0.53  (1.25 GB, 149.7 s/ep)
- SimHash-CSD (r=256, 1-bit, rel only):  68.90 +- 1.01  (1.53 MB, 22.6 s/ep)
- Offline FP32 Relational Oracle:        68.99 +- 0.60  (195.3 MB)

Usage:
    python scripts/run_nlp_bussgang.py
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

from scripts.run_nlp_bge_bench import (
    STUDENT_ID,
    _mean_pool,
    eval_stsb,
    prepare_nlp_cache,
)
from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.utils import empty_cache, format_bytes, set_seed, sync_device


def train_nlp_bussgang(
    config: Config,
    cache: dict[str, Any],
    r: int = 256,
    lam_rel: float = 1.0,
    lam_bg: float = 1.0,
    orth_weight: float = 1.0,
    epochs: int = 5,
    seed: int = 42,
    lr: float = 3e-4,
    tau: float = 0.07,
    batch_size: int = 128,
    tag_prefix: str = "nlp_simhash_bussgang",
) -> dict[str, Any]:
    tag = f"{tag_prefix}_r{r}_1bit"
    out_json = os.path.join(config.results_dir, f"{tag}_s{seed}_e{epochs}.json")
    if os.path.exists(out_json):
        with open(out_json) as f:
            res = json.load(f)
        print(f"[SKIP] {tag} s{seed}: STS-B Spearman={res['best_spearman']:.2f} ({res['storage_str']})", flush=True)
        return res

    set_seed(seed)
    device = config.device
    feats_raw = cache["teacher_feats_fp16"].float()
    N, C_T = feats_raw.shape
    f_centered = center_and_normalize(feats_raw)

    R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
    pack = quantize_fingerprints(f_centered @ R, mode="1bit")
    storage_bytes = compute_pack_bytes(pack) + 4
    sketch_table = dequantize_fingerprints(pack, device=device)

    input_ids = cache["train_input_ids"]
    attn_mask = cache["train_attention_mask"]

    student = AutoModel.from_pretrained(STUDENT_ID).to(device)
    bg_proj = BussgangProjector(student.config.hidden_size, r).to(device)
    params = list(student.parameters()) + list(bg_proj.parameters())

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = epochs * ((N + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    ema_s = torch.zeros(1, student.config.hidden_size, device=device)
    ema_init = False
    best_sp = -100.0
    best_pr = -100.0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        bg_proj.train()
        perm = torch.randperm(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            ids = input_ids[idx].to(device)
            msk = attn_mask[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                h = student(input_ids=ids, attention_mask=msk).last_hidden_state
                f_s = _mean_pool(h.float(), msk)

            with torch.no_grad():
                bm = f_s.mean(0, keepdim=True)
                if not ema_init:
                    ema_s.copy_(bm)
                    ema_init = True
                else:
                    ema_s.mul_(0.9).add_(bm, alpha=0.1)
            s_norm = center_and_normalize(f_s, ema_s)
            t_batch = sketch_table[idx.to(device)]

            loss = torch.tensor(0.0, device=device)
            if lam_rel > 0.0:
                loss = loss + lam_rel * csd_jl_relational_loss(
                    s_norm, t_batch, is_1bit=True, tau=tau, kl_weight=1.0, mse_weight=1.0,
                )
            if lam_bg > 0.0:
                loss = loss + lam_bg * bussgang_1bit_loss(
                    bg_proj, s_norm, t_batch, mode="orth_mse", orth_weight=orth_weight,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        sp, pr = eval_stsb(student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"], device, config.use_amp, config.amp_dtype, pool="mean")
        if sp > best_sp:
            best_sp, best_pr = sp, pr
        print(f"  [{tag} s{seed}] Ep {ep}/{epochs} | STS-B Spearman={sp:.2f} (Best {best_sp:.2f}) | {time.time()-t0:.1f}s", flush=True)

    sync_device(device)
    sec_ep = (time.time() - t0) / epochs
    res = {
        "tag": tag, "r": r, "quant": "1bit", "seed": seed, "epochs": epochs,
        "lam_rel": lam_rel, "lam_bg": lam_bg,
        "best_spearman": best_sp, "best_pearson": best_pr,
        "storage_bytes": storage_bytes, "storage_str": format_bytes(storage_bytes),
        "compression_vs_teacher": cache["teacher_bytes"] / storage_bytes,
        "compression_vs_fp32_cache": (N * C_T * 4) / storage_bytes,
        "sec_per_epoch": sec_ep,
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    del student, bg_proj, sketch_table
    empty_cache(device)
    return res


def main() -> None:
    cfg = Config()
    print(f"Device: {cfg.device} | AMP: {cfg.use_amp} ({cfg.amp_dtype})", flush=True)
    cache = prepare_nlp_cache(cfg, n_train=50000)

    seeds = [42, 123, 456, 789, 1024]
    runs_dual = [train_nlp_bussgang(cfg, cache, r=256, lam_rel=1.0, lam_bg=1.0, seed=s) for s in seeds]
    runs_r128 = [train_nlp_bussgang(cfg, cache, r=128, lam_rel=1.0, lam_bg=1.0, seed=s) for s in seeds]

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        sp = [x["best_spearman"] for x in runs]
        pr = [x["best_pearson"] for x in runs]
        return {
            "n_seeds": len(runs),
            "spearman_mean": float(np.mean(sp)),
            "spearman_std": float(np.std(sp, ddof=1)) if len(sp) > 1 else 0.0,
            "pearson_mean": float(np.mean(pr)),
            "pearson_std": float(np.std(pr, ddof=1)) if len(pr) > 1 else 0.0,
            "storage_str": runs[0]["storage_str"],
            "compression_vs_teacher": runs[0]["compression_vs_teacher"],
            "sec_per_epoch": float(np.mean([x["sec_per_epoch"] for x in runs])),
            "runs": runs,
        }

    summary = {
        "simhash_bussgang_r256": _agg(runs_dual),
        "simhash_bussgang_r128": _agg(runs_r128),
    }
    out_path = os.path.join(cfg.results_dir, "summary_nlp_bussgang_stsb.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 96)
    print("HEADLESS NLP BUSSGANG-PROCRUSTES VALIDATION (BGE-large 335M -> BERT-mini 11M, STS-B)")
    print("Refs: SimHash-CSD Rel-only=68.90+-1.01 | Online SP=68.63+-0.53 | FP32 Oracle=68.99+-0.60")
    print("=" * 96)
    for k, v in summary.items():
        print(
            f"  {k:<26s} | Spearman {v['spearman_mean']:.2f} +- {v['spearman_std']:.2f} | "
            f"Pearson {v['pearson_mean']:.2f} +- {v['pearson_std']:.2f} | "
            f"{v['storage_str']} ({v['compression_vs_teacher']:.0f}x) | {v['sec_per_epoch']:.1f}s/ep"
        )


if __name__ == "__main__":
    main()
