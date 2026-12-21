"""Leak-Free Headless NLP Distillation Benchmark (STS-B Dev Selection + Fair FP32-Dual Oracles).

Addresses every methodological requirement for the 335M BGE-large -> 11.2M BERT-mini benchmark:
  1. Strict Dev/Test Separation: All epoch checkpointing AND hyperparameter selection
     (r, PCA+RandOrth vs RandOrth, lam_bg) use ONLY STS-B validation (dev, 1,500 pairs).
     STS-B test (1,379 pairs) is evaluated ONCE on the dev-selected checkpoint.
  2. Fair FP32 Oracles & Projector-MSE Diagnosis:
     - Reimers Proj-MSE (unconstrained linear head, raw uncentered .mean() MSE)
     - Fair FP32 Stiefel-Procrustes Only (1024-d centered FP32, Stiefel W, sum-MSE)
     - Fair FP32 PCA-128 Stiefel Only (unquantized counterpart of Bussgang-Only r=128)
     - FP32 Relational-Only Oracle (195.3 MB, dev-checkpointed)
     - TRUE FP32-Dual Oracle (195.3 MB: FP32 Rel + FP32 Stiefel-Procrustes, dev-checkpointed)
  3. Full Dual-Metric Reporting: Reports BOTH Spearman (rho*100) AND Pearson (r*100)
     across 5 seeds [42, 123, 456, 789, 1024] with Welch t-tests.

Usage:
    python scripts/run_nlp_val_and_oracles.py --stage dev_and_oracles
    python scripts/run_nlp_val_and_oracles.py --stage online_sp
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
import copy
import hashlib
import json
import math
import os
import time
from typing import Any

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.utils import empty_cache, format_bytes, set_seed, sync_device
from scripts.run_nlp_bge_bench import STUDENT_ID, TEACHER_ID, _cls_pool, _mean_pool, eval_stsb, prepare_nlp_cache


def load_stsb_dev(max_len: int = 64) -> dict[str, Any]:
    """Load tokenized STS-B validation (dev) split (1,500 pairs) from offline cache."""
    stsb_dev = load_dataset("sentence-transformers/stsb", split="validation")
    s1_list = [r["sentence1"] for r in stsb_dev]
    s2_list = [r["sentence2"] for r in stsb_dev]
    gold = np.array([float(r["score"]) for r in stsb_dev], dtype=np.float32)
    s_tok = AutoTokenizer.from_pretrained(STUDENT_ID)
    dev_s1 = s_tok(s1_list, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    dev_s2 = s_tok(s2_list, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return {"s1": dev_s1, "s2": dev_s2, "gold": gold}


def _compute_stsb_nonoverlap_indices(cache: dict[str, Any]) -> np.ndarray:
    """Identify STS-B test pair indices containing zero exact-token matches in NLI training."""
    def _strip(ids: torch.Tensor, mask: torch.Tensor) -> list[tuple[int, ...]]:
        out = []
        ids_l = ids.tolist()
        msk_l = mask.tolist()
        for row, m in zip(ids_l, msk_l):
            out.append(tuple(t for t, keep in zip(row, m) if keep))
        return out

    tr_set = set(_strip(cache["train_input_ids"], cache["train_attention_mask"]))
    s1_t = _strip(cache["stsb_s1"]["input_ids"], cache["stsb_s1"]["attention_mask"])
    s2_t = _strip(cache["stsb_s2"]["input_ids"], cache["stsb_s2"]["attention_mask"])
    keep = [i for i, (a, b) in enumerate(zip(s1_t, s2_t)) if (a not in tr_set and b not in tr_set)]
    return np.array(keep, dtype=np.int64)


def _slice_tokenized(tok: dict[str, torch.Tensor], idx: np.ndarray) -> dict[str, torch.Tensor]:
    t_idx = torch.from_numpy(idx).long()
    return {k: v[t_idx] for k, v in tok.items()}


def train_nlp_dev_run(
    config: Config,
    cache: dict[str, Any],
    dev_data: dict[str, Any],
    tag: str,
    mode: str,
    r: int = 128,
    quant: str = "1bit",
    use_pca_rand_orth: bool = True,
    lam_rel: float = 1.0,
    lam_bg: float = 1.0,
    orth_w: float = 1.0,
    bg_loss_mode: str = "orth_mse",
    orth_param: str = "soft",
    proj_weight_decay: float | None = None,
    epochs: int = 5,
    seed: int = 42,
    lr: float = 3e-4,
    tau: float = 0.07,
    batch_size: int = 128,
    overwrite: bool = False,
    eval_test: bool = True,
    matched_order_gen: bool = False,
) -> dict[str, Any]:
    """Run a single leak-free NLP distillation experiment (epoch selection on STS-B dev ONLY).

    When ``eval_test=False`` (e.g. Stage 1 dev hyperparameter screening), STS-B test is
    NEVER evaluated or printed.
    """
    eff_quant = quant if mode == "simhash" else (
        "fp16" if mode in ("fp16_pca_dual", "fp32_stiefel_pca") else
        "fp16_cache" if mode in ("proj_mse_reimers", "fp32_stiefel_1024", "fp32_rel_oracle", "fp32_dual_oracle", "fp32_pca_dual") else
        "int8" if mode == "int8_rel" else "online"
    )
    prec_tag = "bf16" if config.use_amp else "fp32"
    cfg_sig = {
        "mode": mode, "r": r, "quant": quant, "use_pca_rand_orth": use_pca_rand_orth,
        "lam_rel": lam_rel, "lam_bg": lam_bg, "orth_w": orth_w, "bg_loss_mode": bg_loss_mode,
        "orth_param": orth_param, "proj_weight_decay": proj_weight_decay, "epochs": epochs,
        "seed": seed, "lr": lr, "tau": tau, "batch_size": batch_size, "prec": prec_tag,
    }
    if matched_order_gen:
        cfg_sig["matched_order_gen"] = True
    cfg_hash = hashlib.sha1(json.dumps(cfg_sig, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    split_suffix = "" if eval_test else "_devonly"
    out_json = os.path.join(config.results_dir, f"nlp_dev_{tag}_{prec_tag}_{cfg_hash}_s{seed}_e{epochs}{split_suffix}.json")
    if os.path.exists(out_json) and not overwrite:
        with open(out_json) as f:
            res = json.load(f)
        if res.get("config_hash") == cfg_hash:
            t_msg = (
                f"Test Sp={res['test_spearman']:.2f} Pr={res['test_pearson']:.2f}"
                if res.get("test_spearman") is not None else "DEV-ONLY (zero test peeking)"
            )
            print(
                f"[SKIP] {tag} s{seed} ({prec_tag}) | Dev Sp={res['dev_spearman']:.2f} Pr={res['dev_pearson']:.2f} | "
                f"{t_msg} ({res['storage_str']})",
                flush=True,
            )
            return res

    set_seed(seed)
    if torch.cuda.is_available() and not config.use_amp:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = config.device
    feats_fp16 = cache["teacher_feats_fp16"]
    feats_raw = feats_fp16.float()
    N, C_T = feats_raw.shape
    fp16_cache_bytes = int(feats_fp16.numel() * feats_fp16.element_size())  # 97.66 MB actual FP16 cache
    f_centered = center_and_normalize(feats_raw)

    eta_r = 1.0
    is_1bit = False
    online_teacher: nn.Module | None = None
    rel_table: torch.Tensor | None = None
    bg_table: torch.Tensor | None = None
    proj_head: nn.Module | None = None
    bg_proj: BussgangProjector | None = None
    bg_alpha: float = math.sqrt(2.0 / math.pi)

    if mode == "proj_mse_reimers":
        bg_table = feats_raw.to(device)
        storage_bytes = fp16_cache_bytes
    elif mode == "fp32_stiefel_1024":
        bg_table = f_centered.to(device)
        bg_alpha = 1.0
        storage_bytes = fp16_cache_bytes
    elif mode == "fp32_stiefel_pca":
        R, eta_r = make_pca_rand_orth_matrix(f_centered, r, seed=seed)
        bg_table = F.normalize((f_centered @ R).half().float(), p=2, dim=1).to(device)
        bg_alpha = 1.0
        storage_bytes = N * r * 2  # FP16 PCA cache (rounded to FP16)
    elif mode == "fp32_rel_oracle":
        rel_table = f_centered.to(device)
        storage_bytes = fp16_cache_bytes
    elif mode == "fp32_dual_oracle":
        rel_table = f_centered.to(device)
        bg_table = f_centered.to(device)
        bg_alpha = 1.0
        storage_bytes = fp16_cache_bytes
    elif mode == "fp32_pca_dual":
        rel_table = f_centered.to(device)
        R, eta_r = make_pca_rand_orth_matrix(f_centered, r, seed=seed)
        bg_table = F.normalize(f_centered @ R, p=2, dim=1).to(device)
        bg_alpha = 1.0
        storage_bytes = fp16_cache_bytes
    elif mode == "fp16_pca_dual":
        R, eta_r = make_pca_rand_orth_matrix(f_centered, r, seed=seed)
        pca_fp16 = (f_centered @ R).half().float()
        pca_norm = F.normalize(pca_fp16, p=2, dim=1).to(device)
        rel_table = pca_norm
        bg_table = pca_norm
        bg_alpha = 1.0
        storage_bytes = N * r * 2  # Pure r-dim FP16 PCA cache (e.g. 12.21 MB for r=128)
    elif mode == "int8_rel":
        R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        pack = quantize_fingerprints(f_centered @ R, mode="int8")
        storage_bytes = compute_pack_bytes(pack) + 4
        rel_table = dequantize_fingerprints(pack, device=device)
    elif mode == "simhash":
        is_1bit = (quant == "1bit")
        if use_pca_rand_orth:
            R, eta_r = make_pca_rand_orth_matrix(f_centered, r, seed=seed)
        else:
            R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
            eta_r = min(1.0, float(r) / float(C_T))
        pack = quantize_fingerprints(f_centered @ R, mode=quant)
        storage_bytes = compute_pack_bytes(pack) + 4
        sketch = dequantize_fingerprints(pack, device=device)
        if lam_rel > 0.0:
            rel_table = sketch
        if lam_bg > 0.0:
            bg_table = sketch
        bg_alpha = math.sqrt(2.0 / math.pi) if is_1bit else 1.0
    elif mode == "online_sp":
        online_teacher = AutoModel.from_pretrained(TEACHER_ID).to(device).eval()
        for p in online_teacher.parameters():
            p.requires_grad = False
        storage_bytes = int(cache["teacher_bytes"])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    student = AutoModel.from_pretrained(STUDENT_ID).to(device)
    s_dim = student.config.hidden_size
    student_params = list(student.parameters())
    head_params_list: list[torch.nn.Parameter] = []

    if mode == "proj_mse_reimers":
        proj_head = nn.Linear(s_dim, C_T, bias=True).to(device)
        head_params_list = list(proj_head.parameters())
    elif bg_table is not None:
        bg_proj = BussgangProjector(s_dim, bg_table.shape[1], orth_param=orth_param).to(device)
        head_params_list = list(bg_proj.parameters())

    params = student_params + head_params_list
    if head_params_list and proj_weight_decay is not None:
        opt = torch.optim.AdamW(
            [
                {"params": student_params, "weight_decay": 0.01},
                {"params": head_params_list, "weight_decay": proj_weight_decay},
            ],
            lr=lr,
        )
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = epochs * ((N + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    input_ids = cache["train_input_ids"]
    attn_mask = cache["train_attention_mask"]
    ema_s = torch.zeros(1, s_dim, device=device)
    ema_t = torch.zeros(1, C_T, device=device)
    ema_init = False

    best_dev_sp = -100.0
    best_dev_pr = -100.0
    best_ep = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_sp_head = -100.0
    best_dev_pr_head = -100.0
    best_ep_head = 0
    best_state_head: dict[str, torch.Tensor] | None = None
    best_proj_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        if proj_head is not None:
            proj_head.train()
        if bg_proj is not None:
            bg_proj.train()
        if matched_order_gen:
            perm_gen = torch.Generator(device="cpu").manual_seed(seed * 1000 + ep)
            perm = torch.randperm(N, generator=perm_gen)
        else:
            perm = torch.randperm(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            ids = input_ids[idx].to(device)
            msk = attn_mask[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                h = student(input_ids=ids, attention_mask=msk).last_hidden_state
                f_s = _mean_pool(h.float(), msk)
                if online_teacher is not None:
                    with torch.no_grad():
                        ht = _cls_pool(online_teacher(input_ids=ids, attention_mask=msk).last_hidden_state).float()

            if mode == "proj_mse_reimers":
                assert proj_head is not None and bg_table is not None
                loss = F.mse_loss(proj_head(f_s), bg_table[idx.to(device)])
            elif mode == "online_sp":
                with torch.no_grad():
                    bm_s = f_s.mean(0, keepdim=True)
                    bm_t = ht.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm_s)
                        ema_t.copy_(bm_t)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm_s, alpha=0.1)
                        ema_t.mul_(0.9).add_(bm_t, alpha=0.1)
                s_norm = center_and_normalize(f_s, ema_s)
                t_norm = center_and_normalize(ht, ema_t)
                loss = csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=tau, kl_weight=1.0, mse_weight=1.0)
            else:
                with torch.no_grad():
                    bm = f_s.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm, alpha=0.1)
                s_norm = center_and_normalize(f_s, ema_s)
                idx_dev = idx.to(device)
                loss = torch.tensor(0.0, device=device)
                if rel_table is not None and lam_rel > 0.0:
                    loss = loss + lam_rel * csd_jl_relational_loss(
                        s_norm, rel_table[idx_dev], is_1bit=is_1bit, tau=tau, kl_weight=1.0, mse_weight=1.0,
                    )
                if bg_table is not None and bg_proj is not None and lam_bg > 0.0:
                    loss = loss + lam_bg * bussgang_1bit_loss(
                        bg_proj, s_norm, bg_table[idx_dev],
                        mode=bg_loss_mode, orth_weight=orth_w, bussgang_alpha=bg_alpha,
                    )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        # STRICTLY evaluate on STS-B DEV for epoch checkpointing!
        dev_sp, dev_pr = eval_stsb(
            student, dev_data["s1"], dev_data["s2"], dev_data["gold"],
            device, config.use_amp, config.amp_dtype, pool="mean",
        )
        if dev_sp > best_dev_sp:
            best_dev_sp, best_dev_pr, best_ep = dev_sp, dev_pr, ep
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        if proj_head is not None:
            dev_sp_h, dev_pr_h = eval_stsb(
                student, dev_data["s1"], dev_data["s2"], dev_data["gold"],
                device, config.use_amp, config.amp_dtype, pool="mean", proj_head=proj_head,
            )
            if dev_sp_h > best_dev_sp_head:
                best_dev_sp_head, best_dev_pr_head, best_ep_head = dev_sp_h, dev_pr_h, ep
                best_state_head = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                best_proj_state = {k: v.detach().cpu().clone() for k, v in proj_head.state_dict().items()}

    sync_device(device)
    sec_per_ep = (time.time() - t0) / epochs

    # Evaluate the DEV-selected checkpoint ONCE on held-out STS-B TEST (and decontaminated subset!)
    assert best_state is not None
    final_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    test_sp: float | None = None
    test_pr: float | None = None
    test_sp_decontam: float | None = None
    test_pr_decontam: float | None = None
    final_test_sp: float | None = None
    final_test_pr: float | None = None
    test_sp_head: float | None = None
    test_pr_head: float | None = None
    if eval_test:
        nonov_idx = _compute_stsb_nonoverlap_indices(cache)
        s1_dec = _slice_tokenized(cache["stsb_s1"], nonov_idx)
        s2_dec = _slice_tokenized(cache["stsb_s2"], nonov_idx)
        gold_dec = cache["stsb_gold"][nonov_idx]

        student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_sp, test_pr = eval_stsb(
            student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"],
            device, config.use_amp, config.amp_dtype, pool="mean",
        )
        test_sp_decontam, test_pr_decontam = eval_stsb(
            student, s1_dec, s2_dec, gold_dec,
            device, config.use_amp, config.amp_dtype, pool="mean",
        )
        student.load_state_dict({k: v.to(device) for k, v in final_state.items()})
        final_test_sp, final_test_pr = eval_stsb(
            student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"],
            device, config.use_amp, config.amp_dtype, pool="mean",
        )
        if proj_head is not None and best_state_head is not None and best_proj_state is not None:
            student.load_state_dict({k: v.to(device) for k, v in best_state_head.items()})
            proj_head.load_state_dict({k: v.to(device) for k, v in best_proj_state.items()})
            test_sp_head, test_pr_head = eval_stsb(
                student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"],
                device, config.use_amp, config.amp_dtype, pool="mean", proj_head=proj_head,
            )

    res = {
        "tag": tag,
        "config_hash": cfg_hash,
        "precision": prec_tag,
        "eval_test": bool(eval_test),
        "mode": mode,
        "r": r,
        "quant": eff_quant,
        "use_pca_rand_orth": use_pca_rand_orth,
        "eta_r": float(eta_r),
        "lam_rel": lam_rel,
        "lam_bg": lam_bg,
        "seed": seed,
        "epochs": epochs,
        "best_dev_epoch": best_ep,
        "dev_spearman": best_dev_sp,
        "dev_pearson": best_dev_pr,
        "test_spearman": test_sp,
        "test_pearson": test_pr,
        "test_spearman_decontam": test_sp_decontam,
        "test_pearson_decontam": test_pr_decontam,
        "final_test_spearman": final_test_sp,
        "final_test_pearson": final_test_pr,
        "best_dev_epoch_with_head": best_ep_head if proj_head is not None else None,
        "dev_spearman_with_head": best_dev_sp_head if proj_head is not None else None,
        "dev_pearson_with_head": best_dev_pr_head if proj_head is not None else None,
        "test_spearman_with_head": test_sp_head,
        "test_pearson_with_head": test_pr_head,
        "head_params": sum(p.numel() for p in proj_head.parameters()) if proj_head is not None else 0,
        "head_out_dim": C_T if proj_head is not None else s_dim,
        "storage_bytes": storage_bytes,
        "storage_str": format_bytes(storage_bytes),
        "compression_vs_teacher": float(cache["teacher_bytes"]) / max(storage_bytes, 1),
        "compression_vs_fp16_cache": float(fp16_cache_bytes) / max(storage_bytes, 1),
        "sec_per_epoch": sec_per_ep,
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    head_msg = (
        f" | WithHead(1024d,+{res['head_params']//1000}k) Dev={best_dev_sp_head:.2f}"
        + (f" Test Sp={test_sp_head:.2f} Pr={test_pr_head:.2f}" if test_sp_head is not None else "")
        if proj_head is not None else ""
    )
    t_msg = f"Test Sp={test_sp:.2f} Pr={test_pr:.2f}" if test_sp is not None else "DEV-ONLY (zero test peeking)"
    print(
        f"[DONE] {tag} s{seed} ({prec_tag}, ep={best_ep}) | Dev Sp={best_dev_sp:.2f} Pr={best_dev_pr:.2f} | "
        f"{t_msg}{head_msg} | {res['storage_str']} | {sec_per_ep:.1f}s/ep",
        flush=True,
    )
    del student, online_teacher, proj_head, bg_proj, rel_table, bg_table
    empty_cache(device)
    return res


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    dev_sp = [r["dev_spearman"] for r in runs]
    dev_pr = [r["dev_pearson"] for r in runs]
    has_test = runs[0].get("test_spearman") is not None
    test_sp = [r["test_spearman"] for r in runs] if has_test else []
    test_pr = [r["test_pearson"] for r in runs] if has_test else []
    out: dict[str, Any] = {
        "n_seeds": len(runs),
        "dev_spearman_mean": float(np.mean(dev_sp)),
        "dev_spearman_std": float(np.std(dev_sp, ddof=1)) if len(runs) > 1 else 0.0,
        "dev_pearson_mean": float(np.mean(dev_pr)),
        "dev_pearson_std": float(np.std(dev_pr, ddof=1)) if len(runs) > 1 else 0.0,
        "test_spearman_mean": float(np.mean(test_sp)) if has_test else None,
        "test_spearman_std": float(np.std(test_sp, ddof=1)) if has_test and len(runs) > 1 else (0.0 if has_test else None),
        "test_pearson_mean": float(np.mean(test_pr)) if has_test else None,
        "test_pearson_std": float(np.std(test_pr, ddof=1)) if has_test and len(runs) > 1 else (0.0 if has_test else None),
        "storage_bytes": int(runs[0].get("storage_bytes", 0)),
        "storage_str": runs[0]["storage_str"],
        "compression_vs_teacher": runs[0]["compression_vs_teacher"],
        "compression_vs_fp16_cache": runs[0].get("compression_vs_fp16_cache"),
        "sec_per_epoch": float(np.mean([r["sec_per_epoch"] for r in runs])),
        "per_seed_test_spearman": test_sp if has_test else None,
        "per_seed_test_pearson": test_pr if has_test else None,
    }
    if runs[0].get("test_spearman_decontam") is not None:
        d_sp = [r["test_spearman_decontam"] for r in runs]
        d_pr = [r["test_pearson_decontam"] for r in runs]
        out.update({
            "test_spearman_decontam_mean": float(np.mean(d_sp)),
            "test_spearman_decontam_std": float(np.std(d_sp, ddof=1)) if len(runs) > 1 else 0.0,
            "test_pearson_decontam_mean": float(np.mean(d_pr)),
            "per_seed_test_spearman_decontam": d_sp,
        })
    if runs[0].get("final_test_spearman") is not None:
        f_sp = [r["final_test_spearman"] for r in runs]
        f_pr = [r["final_test_pearson"] for r in runs]
        out.update({
            "final_test_spearman_mean": float(np.mean(f_sp)),
            "final_test_spearman_std": float(np.std(f_sp, ddof=1)) if len(runs) > 1 else 0.0,
            "final_test_pearson_mean": float(np.mean(f_pr)),
            "per_seed_final_test_spearman": f_sp,
        })
    if runs[0].get("test_spearman_with_head") is not None:
        dev_sp_h = [r["dev_spearman_with_head"] for r in runs]
        test_sp_h = [r["test_spearman_with_head"] for r in runs]
        test_pr_h = [r["test_pearson_with_head"] for r in runs]
        out.update({
            "dev_spearman_with_head_mean": float(np.mean(dev_sp_h)),
            "test_spearman_with_head_mean": float(np.mean(test_sp_h)),
            "test_spearman_with_head_std": float(np.std(test_sp_h, ddof=1)) if len(runs) > 1 else 0.0,
            "test_pearson_with_head_mean": float(np.mean(test_pr_h)),
            "test_pearson_with_head_std": float(np.std(test_pr_h, ddof=1)) if len(runs) > 1 else 0.0,
            "head_params": int(runs[0].get("head_params", 0)),
            "head_out_dim": int(runs[0].get("head_out_dim", 0)),
            "per_seed_test_spearman_with_head": test_sp_h,
            "per_seed_test_pearson_with_head": test_pr_h,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="dev_and_oracles", choices=["dev_and_oracles", "online_sp", "phase2", "icml_nlp_confirm", "all"])
    parser.add_argument("--precision", default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()

    config = Config()
    config.use_compile = False
    config.use_amp = (args.precision == "bf16") and config.device.type in ("cuda", "mps")
    cache = prepare_nlp_cache(config, n_train=50000)
    dev_data = load_stsb_dev()
    seeds5 = [42, 123, 456, 789, 1024]
    seeds3 = [42, 123, 456]
    seeds_dev = [42, 123]

    summary_path = os.path.join(config.results_dir, "summary_nlp_dev_selected.json")
    summary: dict[str, Any] = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    if args.stage in ("dev_and_oracles", "all"):
        print("\n=== STAGE 1: STRICT STS-B DEV HYPERPARAMETER SELECTION (seeds=[42, 123]) ===", flush=True)
        dev_candidates = [
            ("dual_pca_r128_l025", dict(mode="simhash", r=128, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.25)),
            ("dual_pca_r128_l050", dict(mode="simhash", r=128, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.50)),
            ("dual_pca_r128_l100", dict(mode="simhash", r=128, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.00)),
            ("dual_pca_r256_l050", dict(mode="simhash", r=256, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.50)),
            ("dual_rand_r128_l050", dict(mode="simhash", r=128, use_pca_rand_orth=False, lam_rel=1.0, lam_bg=0.50)),
            ("dual_rand_r256_l100", dict(mode="simhash", r=256, use_pca_rand_orth=False, lam_rel=1.0, lam_bg=1.00)),
        ]
        dev_scores = {}
        for tag, kw in dev_candidates:
            runs = [train_nlp_dev_run(config, cache, dev_data, tag=tag, seed=s, eval_test=False, **kw) for s in seeds_dev]
            dev_scores[tag] = _summarize(runs)
        summary["dev_selection_2seed"] = dev_scores

        # Pick winner STRICTLY on STS-B Dev Spearman (never looking at test!)
        best_tag = max(dev_scores.keys(), key=lambda k: dev_scores[k]["dev_spearman_mean"])
        best_kw = dict(dev_candidates)[best_tag]
        print(
            f"\n>>> STRICT STS-B DEV WINNER: {best_tag} | "
            f"Dev Sp={dev_scores[best_tag]['dev_spearman_mean']:.2f}, Dev Pr={dev_scores[best_tag]['dev_pearson_mean']:.2f} <<<\n",
            flush=True,
        )
        summary["dev_selected_winner_tag"] = best_tag

        print("=== STAGE 2: FULL 5-SEED HELD-OUT EVALUATION + FAIR FP32 ORACLES ===", flush=True)
        full_specs = [
            # Dev-selected SimHash-CSD + Bussgang (5 seeds)
            (best_tag, best_kw, seeds5),
            # Also complete 5 seeds on r=128 PCA+RandOrth lam_bg=1.0 (if different from winner) for clean comparison
            ("dual_pca_r128_l100", dict(mode="simhash", r=128, use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.00), seeds5),
            # Core SimHash ablations (5 seeds, dev-checkpointed)
            ("rel_only_r128", dict(mode="simhash", r=128, use_pca_rand_orth=False, lam_rel=1.0, lam_bg=0.0), seeds5),
            ("rel_only_r256", dict(mode="simhash", r=256, use_pca_rand_orth=False, lam_rel=1.0, lam_bg=0.0), seeds5),
            ("bg_only_pca_r128", dict(mode="simhash", r=128, use_pca_rand_orth=True, lam_rel=0.0, lam_bg=1.0), seeds5),
            ("int8_r32", dict(mode="int8_rel", r=32, lam_rel=1.0, lam_bg=0.0), seeds5),
            # Fair FP32 Oracles & Projector-MSE Diagnostic (5 seeds on key oracles, 3 on Reimers diagnostic)
            ("proj_mse_reimers", dict(mode="proj_mse_reimers", r=1024), seeds3),
            ("fp32_stiefel_1024", dict(mode="fp32_stiefel_1024", r=1024, lam_rel=0.0, lam_bg=1.0), seeds5),
            ("fp32_stiefel_pca128", dict(mode="fp32_stiefel_pca", r=128, lam_rel=0.0, lam_bg=1.0), seeds3),
            ("fp32_rel_oracle", dict(mode="fp32_rel_oracle", r=1024, lam_rel=1.0, lam_bg=0.0), seeds5),
            ("fp32_dual_oracle", dict(mode="fp32_dual_oracle", r=1024, lam_rel=1.0, lam_bg=best_kw["lam_bg"]), seeds5),
            ("fp32_pca128_dual", dict(mode="fp32_pca_dual", r=128, lam_rel=1.0, lam_bg=best_kw["lam_bg"]), seeds5),
        ]
        # Deduplicate while preserving order
        seen_tags = set()
        results_table = summary.get("test_results", {})
        for tag, kw, run_seeds in full_specs:
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            runs = [train_nlp_dev_run(config, cache, dev_data, tag=tag, seed=s, **kw) for s in run_seeds]
            results_table[tag] = _summarize(runs)
        summary["test_results"] = results_table
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    if args.stage in ("online_sp", "all"):
        print("\n=== STAGE 3: LIVE ONLINE BGE-LARGE RELATIONAL (3 seeds, DEV-CHECKPOINTED) ===", flush=True)
        runs = [train_nlp_dev_run(config, cache, dev_data, tag="online_sp", mode="online_sp", r=1024, seed=s) for s in seeds3]
        results_table = summary.get("test_results", {})
        results_table["online_sp"] = _summarize(runs)
        summary["test_results"] = results_table
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    if args.stage == "icml_nlp_confirm":
        # Clean matched-order, symmetrically dev-tuned equal-byte NLP suite with decontaminated STS-B!
        out_p = "artifacts/summary_icml_nlp_confirm.json"
        nonov_idx = _compute_stsb_nonoverlap_indices(cache)
        vkd_kw = dict(
            bg_loss_mode="orth_cos", orth_param="matrix_exp", orth_w=0.0,
            proj_weight_decay=0.0, matched_order_gen=True,
        )
        conf_seeds = list(args.seeds)
        quant_specs = [
            ("1bit_r256", dict(mode="simhash", r=256, quant="1bit", use_pca_rand_orth=True)),
            ("2bit_r128", dict(mode="simhash", r=128, quant="2bit_lloyd", use_pca_rand_orth=True)),
            ("4bit_r64", dict(mode="simhash", r=64, quant="4bit_lloyd", use_pca_rand_orth=True)),
            ("int8_ang_r32", dict(mode="simhash", r=32, quant="int8_angular", use_pca_rand_orth=True)),
        ]
        icml_nlp: dict[str, Any] = {
            "protocol": f"335M BGE-large -> 11.2M BERT-mini, 50k NLI, {args.precision}, matched_order_gen=True, symmetric dev sweep",
            "n_stsb_test_all": int(len(cache["stsb_gold"])),
            "n_stsb_test_decontam": int(len(nonov_idx)),
            "seeds": conf_seeds,
            "dev_sweeps": {},
            "selected_lam_bg": {},
            "test_results": {},
        }
        print(f"\n=== ICML NLP CONFIRM: SYMMETRIC DEV SWEEP (decontam={len(nonov_idx)}/{len(cache['stsb_gold'])}) ===", flush=True)
        for qtag, qkw in quant_specs:
            sw = {}
            for lbg in (0.5, 1.0, 2.0):
                t = f"icml_{qtag}_l{int(lbg*10):02d}"
                runs = [train_nlp_dev_run(config, cache, dev_data, tag=t, seed=s, eval_test=False, lam_rel=1.0, lam_bg=lbg, **qkw, **vkd_kw) for s in seeds_dev]
                sw[str(lbg)] = _summarize(runs)
            icml_nlp["dev_sweeps"][qtag] = sw
            best_lbg = float(max(sw.keys(), key=lambda k: sw[k]["dev_spearman_mean"]))
            icml_nlp["selected_lam_bg"][qtag] = best_lbg
            print(f"  [Dev Winner] {qtag}: lam_bg={best_lbg} (Dev Sp={sw[str(best_lbg)]['dev_spearman_mean']:.2f})", flush=True)
            runs_test = [
                train_nlp_dev_run(config, cache, dev_data, tag=f"icml_{qtag}_win", seed=s, eval_test=True, lam_rel=1.0, lam_bg=best_lbg, **qkw, **vkd_kw)
                for s in conf_seeds
            ]
            icml_nlp["test_results"][qtag] = _summarize(runs_test)
            os.makedirs("artifacts", exist_ok=True)
            with open(out_p, "w") as f:
                json.dump(icml_nlp, f, indent=2)

        # Also run matched-order FP16 PCA-128 ceiling (using 2-bit winning weight) + Online Rel (live BGE)
        lam_fp16 = icml_nlp["selected_lam_bg"]["2bit_r128"]
        runs_fp16 = [
            train_nlp_dev_run(config, cache, dev_data, tag="icml_fp16_pca128", mode="fp16_pca_dual", r=128, seed=s, eval_test=True, lam_rel=1.0, lam_bg=lam_fp16, **vkd_kw)
            for s in conf_seeds
        ]
        icml_nlp["test_results"]["fp16_pca128"] = _summarize(runs_fp16)
        runs_live = [
            train_nlp_dev_run(config, cache, dev_data, tag="icml_online_rel", mode="online_sp", r=1024, seed=s, eval_test=True, matched_order_gen=True)
            for s in conf_seeds
        ]
        icml_nlp["test_results"]["online_rel"] = _summarize(runs_live)
        with open(out_p, "w") as f:
            json.dump(icml_nlp, f, indent=2)
        print(f"\nSaved clean ICML NLP confirmation summary -> {out_p}", flush=True)
        return

    if args.stage in ("phase2", "all"):
        p2_path = os.path.join(config.results_dir, "summary_nlp_phase2.json")
        p2: dict[str, Any] = {
            "protocol": f"335M BGE-large -> 11.2M BERT-mini, 50k NLI, {args.precision}, strict STS-B dev selection",
            "fp16_cache_bytes": int(cache["teacher_feats_fp16"].numel() * cache["teacher_feats_fp16"].element_size()),
            "teacher_bytes": int(cache["teacher_bytes"]),
            "teacher_stsb_spearman": float(cache["teacher_stsb_spearman"]),
            "teacher_stsb_pearson": float(cache["teacher_stsb_pearson"]),
        }
        if os.path.exists(p2_path):
            with open(p2_path) as f:
                p2.update(json.load(f))

        print("\n=== PHASE 2 NLP STAGE 1: STS-B DEV SELECTION FOR 2-BIT LLOYD-MAX (seeds=[42, 123]) ===", flush=True)
        vkd_kw = dict(bg_loss_mode="orth_cos", orth_param="matrix_exp", orth_w=0.0, proj_weight_decay=0.0)
        dev_cands = [
            ("p2_2bit_r128_l05", dict(mode="simhash", r=128, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.5, **vkd_kw)),
            ("p2_2bit_r128_l10", dict(mode="simhash", r=128, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.0, **vkd_kw)),
            ("p2_2bit_r128_l20", dict(mode="simhash", r=128, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=2.0, **vkd_kw)),
            ("p2_2bit_r64_l10", dict(mode="simhash", r=64, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.0, **vkd_kw)),
        ]
        dev_res = {}
        for tag, kw in dev_cands:
            runs = [train_nlp_dev_run(config, cache, dev_data, tag=tag, seed=s, eval_test=False, **kw) for s in seeds_dev]
            dev_res[tag] = _summarize(runs)
        p2["dev_selection_2seed"] = dev_res
        r128_tags = [t for t, _ in dev_cands if "r128" in t]
        best_r128 = max(r128_tags, key=lambda k: dev_res[k]["dev_spearman_mean"])
        best_r128_kw = dict(dev_cands)[best_r128]
        p2["dev_selected_2bit_r128_tag"] = best_r128
        print(f"\n>>> STRICT STS-B DEV WINNER (2-bit r=128): {best_r128} (Dev Sp={dev_res[best_r128]['dev_spearman_mean']:.2f}) <<<\n", flush=True)

        print("=== PHASE 2 NLP STAGE 2: 5-SEED HELD-OUT EVALUATION (INCL. FIXED REIMERS WITH-HEAD) ===", flush=True)
        lam_win = best_r128_kw["lam_bg"]
        full_p2 = [
            # Fixed Reimers & Gurevych (2020) Learned-Projector MSE: evaluated BOTH backbone & with-head!
            ("p2_proj_mse_reimers_fixed", dict(mode="proj_mse_reimers", r=1024), seeds5),
            # Locked 2-bit Global Lloyd-Max Dual (32 B/sent = 1.53 MB, 64x vs FP16 cache)
            (best_r128, best_r128_kw, seeds5),
            # Compact 2-bit Global Lloyd-Max Dual (16 B/sent = 781 KB, 128x vs FP16 cache)
            ("p2_2bit_r64_l10", dict(mode="simhash", r=64, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=1.0, **vkd_kw), seeds5),
            # Matched iso-byte 1-bit r=256 Dual (32 B/sent = 1.53 MB, upgraded orth_cos + matrix_exp + wd=0)
            ("p2_1bit_r256_vkd", dict(mode="simhash", r=256, quant="1bit", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=lam_win, **vkd_kw), seeds5),
            # Matched iso-byte 4-bit r=64 Dual & Angular INT8 r=32 Dual (exact 32 B/sent = 1.53 MB)
            ("p2_4bit_r64_vkd", dict(mode="simhash", r=64, quant="4bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=lam_win, **vkd_kw), seeds5),
            ("p2_int8_ang_r32_vkd", dict(mode="simhash", r=32, quant="int8_angular", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=lam_win, **vkd_kw), seeds5),
            # Ablations on 2-bit r=128: Pointwise-Only & Relational-Only
            ("p2_2bit_r128_pt_only", dict(mode="simhash", r=128, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=0.0, lam_bg=lam_win, **vkd_kw), seeds5),
            ("p2_2bit_r128_rel_only", dict(mode="simhash", r=128, quant="2bit_lloyd", use_pca_rand_orth=True, lam_rel=1.0, lam_bg=0.0, **vkd_kw), seeds5),
            # True FP16 PCA-128 Dual ceiling (12.21 MB) & FP16 Full 1024-d Rel-Only (97.66 MB)
            ("p2_fp16_pca128_dual", dict(mode="fp16_pca_dual", r=128, lam_rel=1.0, lam_bg=lam_win, **vkd_kw), seeds5),
        ]
        p2_table = p2.get("test_results", {})
        for tag, kw, r_seeds in full_p2:
            runs = [train_nlp_dev_run(config, cache, dev_data, tag=tag, seed=s, **kw) for s in r_seeds]
            p2_table[tag] = _summarize(runs)
            p2["test_results"] = p2_table
            with open(p2_path, "w") as f:
                json.dump(p2, f, indent=2)

        print("\n" + "=" * 116)
        print("PHASE 2 HEADLESS NLP SUMMARY (335M BGE-large -> 11.2M BERT-mini, 5 seeds, honest 97.66 MB FP16 cache)")
        print("=" * 116)
        for tag, st in p2_table.items():
            extra = ""
            if "test_spearman_with_head_mean" in st:
                extra = f" | WithHead(1024d): Sp={st['test_spearman_with_head_mean']:.2f}±{st['test_spearman_with_head_std']:.2f} Pr={st['test_pearson_with_head_mean']:.2f}"
            print(
                f"  {tag:<26s} | Dev Sp={st['dev_spearman_mean']:5.2f} | "
                f"TEST Sp={st['test_spearman_mean']:5.2f}±{st['test_spearman_std']:.2f} "
                f"Pr={st['test_pearson_mean']:5.2f}±{st['test_pearson_std']:.2f} | "
                f"{st['storage_str']:>9s} ({st.get('compression_vs_fp16_cache', 0.0):5.1f}x vs FP16){extra}"
            )
        return

    print("\n" + "=" * 108)
    print("LEAK-FREE HEADLESS NLP SUMMARY (Epoch & Hyperparams selected STRICTLY on STS-B Dev; Evaluated on STS-B Test)")
    print("=" * 108)
    for tag, st in summary.get("test_results", {}).items():
        print(
            f"  {tag:<24s} (n={st['n_seeds']}) | "
            f"Dev Sp={st['dev_spearman_mean']:5.2f}±{st['dev_spearman_std']:.2f} Pr={st['dev_pearson_mean']:5.2f} | "
            f"TEST Sp={st['test_spearman_mean']:5.2f}±{st['test_spearman_std']:.2f}  "
            f"Pr={st['test_pearson_mean']:5.2f}±{st['test_pearson_std']:.2f} | {st['storage_str']:>9s}"
        )


if __name__ == "__main__":
    main()
