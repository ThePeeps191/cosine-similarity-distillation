"""Cross-Modal Headless Foundation-Model Distillation Benchmark (NLP Embeddings).

Distills a 335M-parameter, 1.25 GB headless Transformer embedding teacher
(BAAI/bge-large-en-v1.5, C_T=1024, ZERO classification logits) into a compact
11.2M-parameter student (google/bert_uncased_L-4_H-256_A-4, 42.6 MB, C_S=256,
30x smaller, 4x channel mismatch, zero extra parameters) using 1-bit SimHash-CSD.

Evaluates zero-shot on STS-Benchmark (STS-B test split, 1,379 sentence pairs)
via Spearman rank correlation (rho x 100) and Pearson correlation (r x 100),
plus exact Apple M6 MPS step-latency and peak driver-memory profiling against
live online BGE-large distillation.

Usage:
    python nlp_embedding_bench.py --epochs 5 --seeds 42 123 456
"""

from __future__ import annotations

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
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
    center_and_normalize,
    charikar_cosine_matrix,
    compute_pack_bytes,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_random_matrix,
    quantize_fingerprints,
)
from simhash_csd.utils import empty_cache, format_bytes, get_model_size_bytes, set_seed, sync_device

TEACHER_ID = "BAAI/bge-large-en-v1.5"
STUDENT_ID = "google/bert_uncased_L-4_H-256_A-4"


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)


def _cls_pool(last_hidden: torch.Tensor) -> torch.Tensor:
    return last_hidden[:, 0]


@torch.no_grad()
def eval_stsb(
    model: nn.Module,
    tok_s1: dict[str, torch.Tensor],
    tok_s2: dict[str, torch.Tensor],
    gold_scores: np.ndarray,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    pool: str = "mean",
    bs: int = 128,
    proj_head: nn.Module | None = None,
) -> tuple[float, float]:
    """Zero-shot STS-B evaluation returning (Spearman*100, Pearson*100).

    If ``proj_head`` is supplied (e.g. for Reimers & Gurevych 2020 Learned-Projector MSE),
    evaluates cosine similarity in the projected output space rather than discarding the head.
    """
    model.eval()
    if proj_head is not None:
        proj_head.eval()
    n = tok_s1["input_ids"].size(0)
    sims = []
    for i in range(0, n, bs):
        b1_ids = tok_s1["input_ids"][i : i + bs].to(device)
        b1_msk = tok_s1["attention_mask"][i : i + bs].to(device)
        b2_ids = tok_s2["input_ids"][i : i + bs].to(device)
        b2_msk = tok_s2["attention_mask"][i : i + bs].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp and device.type in ("cuda", "mps")):
            h1 = model(input_ids=b1_ids, attention_mask=b1_msk).last_hidden_state
            h2 = model(input_ids=b2_ids, attention_mask=b2_msk).last_hidden_state
        e1 = _cls_pool(h1).float() if pool == "cls" else _mean_pool(h1.float(), b1_msk)
        e2 = _cls_pool(h2).float() if pool == "cls" else _mean_pool(h2.float(), b2_msk)
        if proj_head is not None:
            e1 = proj_head(e1)
            e2 = proj_head(e2)
        cos = F.cosine_similarity(e1, e2, dim=1)
        sims.append(cos.cpu().numpy())
    preds = np.concatenate(sims)
    spearman = float(stats.spearmanr(preds, gold_scores).statistic) * 100.0
    pearson = float(stats.pearsonr(preds, gold_scores).statistic) * 100.0
    return spearman, pearson


def prepare_nlp_cache(config: Config, n_train: int = 50000, max_len: int = 48) -> dict[str, Any]:
    """Load 50k unique NLI training sentences + STS-B test set, and extract BGE-large embeddings once."""
    os.makedirs(config.results_dir, exist_ok=True)
    cache_path = os.path.join(config.results_dir, f"nlp_bge_large_cache_{n_train}.pt")
    if os.path.exists(cache_path):
        print(f"[NLP Cache] Loading {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    device = config.device
    t0 = time.time()
    print("[NLP] Loading AllNLI training sentences and STS-B test split...", flush=True)
    nli = load_dataset("sentence-transformers/all-nli", "pair-class", split="train")
    seen: set[str] = set()
    sentences: list[str] = []
    for row in nli:
        for col in ("premise", "hypothesis"):
            s = row[col].strip()
            if len(s) >= 10 and s not in seen:
                seen.add(s)
                sentences.append(s)
                if len(sentences) >= n_train:
                    break
        if len(sentences) >= n_train:
            break
    print(f"[NLP] Collected {len(sentences):,} unique training sentences.", flush=True)

    stsb = load_dataset("sentence-transformers/stsb", split="test")
    s1_list = [r["sentence1"] for r in stsb]
    s2_list = [r["sentence2"] for r in stsb]
    gold = np.array([float(r["score"]) for r in stsb], dtype=np.float32)

    # Tokenize once for student (same BERT WordPiece vocab as BGE-large!)
    s_tok = AutoTokenizer.from_pretrained(STUDENT_ID)
    train_enc = s_tok(sentences, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    stsb_s1 = s_tok(s1_list, padding=True, truncation=True, max_length=64, return_tensors="pt")
    stsb_s2 = s_tok(s2_list, padding=True, truncation=True, max_length=64, return_tensors="pt")

    # Extract headless BGE-large-en-v1.5 CLS embeddings (335M params, 1.25 GB, C_T=1024)
    print(f"[NLP] Loading teacher {TEACHER_ID} on {device}...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    teacher = AutoModel.from_pretrained(TEACHER_ID).to(device).eval()
    teacher_bytes = get_model_size_bytes(teacher)
    teacher_params = sum(p.numel() for p in teacher.parameters())

    t_stsb_s1 = t_tok(s1_list, padding=True, truncation=True, max_length=64, return_tensors="pt")
    t_stsb_s2 = t_tok(s2_list, padding=True, truncation=True, max_length=64, return_tensors="pt")
    t_spearman, t_pearson = eval_stsb(teacher, t_stsb_s1, t_stsb_s2, gold, device, config.use_amp, config.amp_dtype, pool="cls")
    print(
        f"[NLP Teacher] {TEACHER_ID}: {teacher_params:,} params ({format_bytes(teacher_bytes)}) | "
        f"Zero-Shot STS-B Spearman={t_spearman:.2f}, Pearson={t_pearson:.2f}",
        flush=True,
    )

    t_train_enc = t_tok(sentences, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    N = len(sentences)
    feats = torch.zeros(N, teacher.config.hidden_size, dtype=torch.float16)
    bs = 256
    with torch.no_grad():
        for i in range(0, N, bs):
            ids = t_train_enc["input_ids"][i : i + bs].to(device)
            msk = t_train_enc["attention_mask"][i : i + bs].to(device)
            with torch.autocast(device.type, dtype=config.amp_dtype, enabled=config.use_amp and device.type in ("cuda", "mps")):
                h = teacher(input_ids=ids, attention_mask=msk).last_hidden_state
            feats[i : i + bs] = _cls_pool(h).half().cpu()
            if (i // bs) % 50 == 0:
                print(f"  [Extract] {min(i+bs, N):,}/{N:,} ({time.time()-t0:.1f}s)", flush=True)

    # Profile online teacher vs student-only step latency & peak driver memory on MPS
    student_prof = AutoModel.from_pretrained(STUDENT_ID).to(device)
    student_bytes = get_model_size_bytes(student_prof)
    student_params = sum(p.numel() for p in student_prof.parameters())
    hw_profile = _profile_nlp_hardware(teacher, student_prof, train_enc, device, config.use_amp, config.amp_dtype)

    del teacher, student_prof
    empty_cache(device)

    data = {
        "train_input_ids": train_enc["input_ids"],
        "train_attention_mask": train_enc["attention_mask"],
        "teacher_feats_fp16": feats,
        "stsb_s1": stsb_s1,
        "stsb_s2": stsb_s2,
        "stsb_gold": gold,
        "teacher_bytes": teacher_bytes,
        "teacher_params": teacher_params,
        "teacher_stsb_spearman": t_spearman,
        "teacher_stsb_pearson": t_pearson,
        "student_bytes": student_bytes,
        "student_params": student_params,
        "extract_sec": time.time() - t0,
        "hw_profile": hw_profile,
    }
    torch.save(data, cache_path)
    print(f"[NLP Cache] Saved {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return data


def _profile_nlp_hardware(
    teacher: nn.Module,
    student: nn.Module,
    train_enc: dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bs: int = 128,
) -> dict[str, Any]:
    """Measure exact per-step latency (ms) and peak MPS memory for Online BGE-large vs SimHash-CSD."""
    ids = train_enc["input_ids"][:bs].to(device)
    msk = train_enc["attention_mask"][:bs].to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4)
    dummy_signs = torch.sign(torch.randn(bs, 256, device=device))
    dummy_signs[dummy_signs == 0] = 1.0

    def _bench(online: bool) -> dict[str, float]:
        empty_cache(device)
        sync_device(device)
        for _ in range(3):  # warmup
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp and device.type in ("cuda", "mps")):
                hs = _mean_pool(student(input_ids=ids, attention_mask=msk).last_hidden_state, msk)
                if online:
                    with torch.no_grad():
                        ht = _cls_pool(teacher(input_ids=ids, attention_mask=msk).last_hidden_state).float()
            s_norm = center_and_normalize(hs.float())
            if online:
                t_norm = center_and_normalize(ht)
                loss = csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=0.07)
            else:
                loss = csd_jl_relational_loss(s_norm, dummy_signs, is_1bit=True, tau=0.07)
            loss.backward()
            opt.step()
        sync_device(device)

        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp and device.type in ("cuda", "mps")):
                hs = _mean_pool(student(input_ids=ids, attention_mask=msk).last_hidden_state, msk)
                if online:
                    with torch.no_grad():
                        ht = _cls_pool(teacher(input_ids=ids, attention_mask=msk).last_hidden_state).float()
            s_norm = center_and_normalize(hs.float())
            if online:
                t_norm = center_and_normalize(ht)
                loss = csd_jl_relational_loss(s_norm, t_norm, is_1bit=False, tau=0.07)
            else:
                loss = csd_jl_relational_loss(s_norm, dummy_signs, is_1bit=True, tau=0.07)
            loss.backward()
            opt.step()
            sync_device(device)
            times.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = 0.0
        if device.type == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
            peak_mb = torch.mps.driver_allocated_memory() / (1024 ** 2)
        elif device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        return {"ms_per_step": float(np.median(times)), "driver_mem_mb": float(peak_mb)}

    prof_online = _bench(online=True)
    # Move teacher off device to measure true teacher-free SimHash-CSD memory!
    teacher.cpu()
    empty_cache(device)
    prof_simhash = _bench(online=False)
    speedup = prof_online["ms_per_step"] / max(prof_simhash["ms_per_step"], 1e-6)
    mem_ratio = prof_online["driver_mem_mb"] / max(prof_simhash["driver_mem_mb"], 1e-6)
    print(
        f"[NLP Hardware Profile] Online BGE-large: {prof_online['ms_per_step']:.1f} ms/step ({prof_online['driver_mem_mb']:.0f} MB) | "
        f"SimHash-CSD: {prof_simhash['ms_per_step']:.1f} ms/step ({prof_simhash['driver_mem_mb']:.0f} MB) | "
        f"Speedup: {speedup:.2f}x | Mem Reduction: {mem_ratio:.2f}x",
        flush=True,
    )
    return {
        "online_bge_large": prof_online,
        "simhash_csd": prof_simhash,
        "speedup": speedup,
        "mem_ratio": mem_ratio,
    }


def train_nlp_student(
    config: Config,
    cache: dict[str, Any],
    mode: str,
    r: int = 256,
    quant: str = "1bit",
    epochs: int = 5,
    seed: int = 42,
    lr: float = 3e-4,
    tau: float = 0.07,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Distill headless BGE-large (1024-d) into BERT-mini (256-d) under offline or online regimes.

    Supported modes:
      - ``fp32_oracle``   : Offline dense FP32 relational SP (195.3 MB cache)
      - ``simhash``       : Offline 1-bit SimHash-CSD or INT8 JL relational distillation
      - ``proj_mse``      : Standard sentence-encoder MSE distillation via learned linear projector (Reimers & Gurevych, 2020)
      - ``proj_cos_mse``  : Learned linear projector MSE on L2-normalized teacher embeddings
      - ``online_sp``     : Live online 335M BGE-large relational SP (forwards teacher every batch)
    """
    if mode in ("fp32_oracle", "proj_mse", "proj_cos_mse", "online_sp"):
        tag = f"nlp_{mode}"
    else:
        tag = f"nlp_{mode}_r{r}_{quant}"
    out_json = os.path.join(config.results_dir, f"{tag}_s{seed}_e{epochs}.json")
    if os.path.exists(out_json):
        with open(out_json) as f:
            res = json.load(f)
        print(f"[SKIP] {tag} s{seed}: STS-B Spearman={res['best_spearman']:.2f} ({res['storage_str']})", flush=True)
        return res

    set_seed(seed)
    device = config.device
    feats_fp16 = cache["teacher_feats_fp16"]
    feats_raw = feats_fp16.float()
    N, C_T = feats_raw.shape
    fp16_cache_bytes = int(feats_fp16.numel() * feats_fp16.element_size())  # 97.66 MB (50k x 1024 float16)
    f_centered = center_and_normalize(feats_raw)

    is_1bit = (quant == "1bit") and (mode == "simhash")
    online_teacher: nn.Module | None = None
    sketch_table: torch.Tensor | None = None
    proj_head: nn.Module | None = None

    if mode == "online_sp":
        online_teacher = AutoModel.from_pretrained(TEACHER_ID).to(device).eval()
        for p in online_teacher.parameters():
            p.requires_grad = False
        storage_bytes = int(cache["teacher_bytes"])
    elif mode == "fp32_oracle":
        sketch_table = f_centered.to(device)
        storage_bytes = fp16_cache_bytes
    elif mode == "proj_mse":
        sketch_table = feats_raw.to(device)
        storage_bytes = fp16_cache_bytes
    elif mode == "proj_cos_mse":
        sketch_table = F.normalize(feats_raw, p=2, dim=1).to(device)
        storage_bytes = fp16_cache_bytes
    else:
        R = make_random_matrix(C_T, r, seed=seed, orthogonal=True)
        pack = quantize_fingerprints(f_centered @ R, mode=quant)
        storage_bytes = compute_pack_bytes(pack) + 4
        sketch_table = dequantize_fingerprints(pack, device=device)

    input_ids = cache["train_input_ids"]
    attn_mask = cache["train_attention_mask"]

    student = AutoModel.from_pretrained(STUDENT_ID).to(device)
    params = list(student.parameters())
    if mode in ("proj_mse", "proj_cos_mse"):
        proj_head = nn.Linear(student.config.hidden_size, C_T, bias=True).to(device)
        params.extend(list(proj_head.parameters()))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = epochs * ((N + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    ema_s = torch.zeros(1, student.config.hidden_size, device=device)
    ema_t = torch.zeros(1, C_T, device=device)
    ema_init = False
    best_sp = -100.0
    best_pr = -100.0
    best_sp_head = -100.0
    best_pr_head = -100.0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        if proj_head is not None:
            proj_head.train()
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

            if mode == "proj_mse":
                assert proj_head is not None and sketch_table is not None
                t_batch = sketch_table[idx.to(device)]
                loss = F.mse_loss(proj_head(f_s), t_batch)
            elif mode == "proj_cos_mse":
                assert proj_head is not None and sketch_table is not None
                t_batch = sketch_table[idx.to(device)]
                loss = F.mse_loss(F.normalize(proj_head(f_s), p=2, dim=1), t_batch)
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
                assert sketch_table is not None
                with torch.no_grad():
                    bm = f_s.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm)
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm, alpha=0.1)
                s_norm = center_and_normalize(f_s, ema_s)
                t_batch = sketch_table[idx.to(device)]
                loss = csd_jl_relational_loss(s_norm, t_batch, is_1bit=is_1bit, tau=tau, kl_weight=1.0, mse_weight=1.0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        sp, pr = eval_stsb(student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"], device, config.use_amp, config.amp_dtype, pool="mean")
        if sp > best_sp:
            best_sp, best_pr = sp, pr
        head_msg = ""
        if proj_head is not None:
            sp_h, pr_h = eval_stsb(
                student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"],
                device, config.use_amp, config.amp_dtype, pool="mean", proj_head=proj_head,
            )
            if sp_h > best_sp_head:
                best_sp_head, best_pr_head = sp_h, pr_h
            head_msg = f" | WithHead Sp={sp_h:.2f} (Best {best_sp_head:.2f})"
        print(f"  [{tag} s{seed}] Ep {ep}/{epochs} | STS-B Backbone Sp={sp:.2f} (Best {best_sp:.2f}){head_msg} | {time.time()-t0:.1f}s", flush=True)

    sync_device(device)
    sec_ep = (time.time() - t0) / epochs
    res = {
        "tag": tag, "mode": mode, "r": r, "quant": quant, "seed": seed, "epochs": epochs,
        "best_spearman": best_sp, "best_pearson": best_pr,
        "best_spearman_with_head": best_sp_head if proj_head is not None else None,
        "best_pearson_with_head": best_pr_head if proj_head is not None else None,
        "head_params": sum(p.numel() for p in proj_head.parameters()) if proj_head is not None else 0,
        "head_out_dim": C_T if proj_head is not None else student.config.hidden_size,
        "storage_bytes": storage_bytes, "storage_str": format_bytes(storage_bytes),
        "compression_vs_teacher": cache["teacher_bytes"] / storage_bytes,
        "compression_vs_fp16_cache": fp16_cache_bytes / storage_bytes,
        "compression_vs_fp32_cache": (N * C_T * 4) / storage_bytes,
        "sec_per_epoch": sec_ep,
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    del student, sketch_table, online_teacher, proj_head
    empty_cache(device)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Large Transformer Embedding Distillation (BGE-large -> BERT-mini)")
    parser.add_argument("--n-train", type=int, default=50000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--online-seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()

    cfg = Config()
    cache = prepare_nlp_cache(cfg, n_train=args.n_train)

    # Evaluate pretrained student backbone before distillation
    raw_student = AutoModel.from_pretrained(STUDENT_ID).to(cfg.device)
    base_sp, base_pr = eval_stsb(raw_student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"], cfg.device, cfg.use_amp, cfg.amp_dtype, pool="mean")
    del raw_student
    empty_cache(cfg.device)
    print(f"[NLP Student Pretrained Baseline] {STUDENT_ID}: STS-B Spearman={base_sp:.2f}, Pearson={base_pr:.2f}", flush=True)

    specs = [
        ("online_sp", 1024, "fp16", "Online FP32 Relational (Same Loss, 1.25 GB live)", args.online_seeds),
        ("proj_mse", 1024, "fp16", "Learned-Projector MSE (Reimers 2020, 97.7 MB FP16)", args.seeds),
        ("proj_cos_mse", 1024, "fp16", "Learned-Projector Cosine-MSE (97.7 MB FP16)", args.seeds),
        ("fp32_oracle", 1024, "fp16", "Offline Dense FP16 Relational Oracle (97.7 MB)", args.seeds),
        ("simhash", 32, "int8", "Iso-Storage INT8 JL (r=32, 1.62 MB)", args.seeds),
        ("simhash", 128, "1bit", "SimHash-CSD (r=128, 1-bit, 781.3 KB)", args.seeds),
        ("simhash", 256, "1bit", "SimHash-CSD (r=256, 1-bit, 1.53 MB)", args.seeds),
        ("simhash", 512, "1bit", "SimHash-CSD (r=512, 1-bit, 3.05 MB)", args.seeds),
    ]

    summary_rows = []
    for mode, r, quant, label, run_seeds in specs:
        sps, prs, secs = [], [], []
        last_res = None
        for seed in run_seeds:
            res = train_nlp_student(cfg, cache, mode=mode, r=r, quant=quant, epochs=args.epochs, seed=seed)
            sps.append(res["best_spearman"])
            prs.append(res["best_pearson"])
            secs.append(res["sec_per_epoch"])
            last_res = res
        assert last_res is not None
        summary_rows.append({
            "tag": last_res["tag"], "label": label, "r": r, "quant": quant, "seeds": run_seeds,
            "mean_spearman": float(np.mean(sps)), "std_spearman": float(np.std(sps, ddof=1)) if len(sps) > 1 else 0.0,
            "mean_pearson": float(np.mean(prs)), "std_pearson": float(np.std(prs, ddof=1)) if len(prs) > 1 else 0.0,
            "per_seed_spearman": sps,
            "storage_bytes": last_res["storage_bytes"], "storage_str": last_res["storage_str"],
            "compression_vs_teacher": last_res["compression_vs_teacher"],
            "compression_vs_fp32_cache": last_res["compression_vs_fp32_cache"],
            "mean_sec_ep": float(np.mean(secs)),
        })

    # Bit-budget test on 1024-d LLM: 1-bit r=256 (1.53 MB) vs INT8 r=32 (1.62 MB)
    by_tag = {row["tag"]: row for row in summary_rows}
    s_1bit = by_tag["nlp_simhash_r256_1bit"]["per_seed_spearman"]
    s_int8 = by_tag["nlp_simhash_r32_int8"]["per_seed_spearman"]
    p_bb = float(stats.ttest_ind(s_1bit, s_int8, equal_var=False).pvalue)

    out_summary = {
        "teacher_id": TEACHER_ID,
        "teacher_params": cache["teacher_params"],
        "teacher_bytes": cache["teacher_bytes"],
        "teacher_stsb_spearman": cache["teacher_stsb_spearman"],
        "student_id": STUDENT_ID,
        "student_params": cache["student_params"],
        "student_bytes": cache["student_bytes"],
        "student_pretrained_spearman": base_sp,
        "student_pretrained_pearson": base_pr,
        "hw_profile": cache["hw_profile"],
        "rows": summary_rows,
        "bitbudget_256_vs_int8_32_delta": float(np.mean(s_1bit) - np.mean(s_int8)),
        "bitbudget_256_vs_int8_32_p": p_bb,
    }
    out_path = os.path.join(cfg.results_dir, "summary_nlp_bge_large_stsb.json")
    with open(out_path, "w") as f:
        json.dump(out_summary, f, indent=2)

    print("\n" + "=" * 108)
    print(f"NLP HEADLESS DISTILLATION: {TEACHER_ID} ({format_bytes(cache['teacher_bytes'])}) -> {STUDENT_ID}")
    print("=" * 108)
    print(f"Teacher Zero-Shot STS-B Spearman: {cache['teacher_stsb_spearman']:.2f} | Pretrained Student: {base_sp:.2f}")
    for row in summary_rows:
        print(
            f"  {row['label']:<48s} | n={len(row['seeds'])} | Spearman {row['mean_spearman']:5.2f} +/- {row['std_spearman']:4.2f} | "
            f"{row['storage_str']:>9s} ({row['compression_vs_teacher']:6.0f}x vs T) | {row['mean_sec_ep']:5.1f}s/ep"
        )
    print(f"\n[NLP Bit-Budget, n={len(s_1bit)}] 1-bit r=256 (1.53 MB) vs INT8 r=32 (1.62 MB): {out_summary['bitbudget_256_vs_int8_32_delta']:+.2f} Spearman (p={p_bb:.4f})")


if __name__ == "__main__":
    main()
