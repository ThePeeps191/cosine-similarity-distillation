"""ICML Spotlight Causal Breakthrough Probes (Zero Test Peeking on Dev Splits).

Three surgical, falsifiable causal experiments synthesized from our 6 frontier reviews:
  1. ``--stage bge_noise_vs_trunc`` (~15 min on MPS, 3 seeds [42, 123, 456]):
       Directly tests "Bits Are Cheap, Rank Is Expensive" (E_eff = (1-eta_r) + kappa*eta_r*D(b),
       kappa < 1) at EXACTLY MATCHED full-space MSE (~0.281, matching 2-bit r=128):
         (a) ``pca_trunc_only``    : pure PCA truncation to exact target MSE (pure structural bias)
         (b) ``fixed_iso_noise``   : full r=256 PCA + fixed per-sample isotropic Gaussian noise
         (c) ``epoch_fresh_noise`` : full r=256 PCA + Gaussian noise redrawn every epoch
       Also tests extended lam_bg in {4.0, 8.0} on 1-bit r=256 and 2-bit r=128 (dev-only)
       and a fair Online Dual BGE-large baseline (relational + orthogonal pointwise head).
  2. ``--stage r56_breakthroughs`` (leak-free 45k R56 -> R20, crd240, zero test peeking):
       - "One Message, Decoded Twice": U_from_M (rebuilding feature targets from M via INT8
         ridge pseudoinverse at exact 744.7 KB iso-byte) + non-contradictory centroid_feat_only
         control + fair Class-Residual Sparse Top-6 INT8.
       - Ultra-low-rate Pre-PCA sweep at r=8 (2.2 B/img) and r=16 (4.2 B/img) vs Global & Post-PCA.
  3. ``--stage r32x4_lowrate_prepca`` (leak-free 45k R32x4 -> R8x4, crd240, Z-KD T=2 w=9):
       - 20.9x Z-KL Pre-PCA showdown at r=16 (4.2 B/img, r < min(d, K-1)):
         Global r=16 vs Post-PCA r=16 vs Pre-PCA r=16 (direct CIFAR analogue of ImageNet-1K!).
"""

from __future__ import annotations

import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(_ROOT, "src"), _ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, get_cosine_schedule_with_warmup

from ctq_kd.config import Config
from ctq_kd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    make_pca_rand_orth_matrix,
    quantize_fingerprints,
)
from ctq_kd.trainer import prepare_teacher_cache, train_student
from ctq_kd.utils import empty_cache, format_bytes, set_seed, sync_device
from scripts.run_nlp_bge_bench import STUDENT_ID, TEACHER_ID, _cls_pool, _mean_pool, eval_stsb, prepare_nlp_cache
from scripts.run_nlp_val_and_oracles import (
    _compute_stsb_nonoverlap_indices,
    _slice_tokenized,
    load_stsb_dev,
    train_nlp_dev_run,
)


def _cfg_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def run_bge_noise_vs_trunc_stage(seeds: list[int] = [42, 123, 456], epochs: int = 5) -> None:
    """Equal-MSE causal probe on 50k BGE-large -> BERT-mini + extended lam_bg & online_dual."""
    cfg = Config()
    cfg.use_amp = True
    cfg.amp_dtype = torch.bfloat16
    cfg.results_dir = "results"
    device = cfg.device

    cache = prepare_nlp_cache(cfg, n_train=50000)
    dev_data = load_stsb_dev()
    decontam_idx = _compute_stsb_nonoverlap_indices(cache)
    s1_dec = _slice_tokenized(cache["stsb_s1"], decontam_idx)
    s2_dec = _slice_tokenized(cache["stsb_s2"], decontam_idx)
    sc_dec = cache["stsb_gold"][decontam_idx]

    feats_raw = cache["teacher_feats_fp16"].float()
    N, d = feats_raw.shape
    c_all = center_and_normalize(feats_raw)  # (N, 1024), unit norm!

    # Compute exact PCA spectrum on c_all
    cov = (c_all.T @ c_all) / float(N)
    evals, evecs = torch.linalg.eigh(cov.double())
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=0.0)
    V_all = evecs[:, order].float()
    cum_eta = (torch.cumsum(evals, dim=0) / evals.sum().clamp(min=1e-12)).numpy()

    # Exact target MSE matching 2-bit r=128 full-space reconstruction error:
    # 1 - eta_128 * (1 - D_2) = 1 - 0.8125 * 0.88252 = 0.28295
    target_mse = float(1.0 - cum_eta[127] * (1.0 - 0.11748185))
    # Find rank r_trunc whose pure PCA truncation error 1 - eta_r best matches target_mse
    r_trunc = int(np.argmin(np.abs((1.0 - cum_eta) - target_mse)) + 1)
    actual_trunc_mse = float(1.0 - cum_eta[r_trunc - 1])

    # For noise conditions, use rank r_full=256 (eta_256 = 0.9239, trunc_mse = 0.0761)
    # and add isotropic Gaussian noise inside the r_full=256 subspace so total full-space MSE
    # E[||c - c_hat||^2] == actual_trunc_mse IDENTICALLY (matching both cosine & MSE!).
    r_full = 256
    eta_full = float(cum_eta[r_full - 1])
    # In r_full space, z = c @ V_full has E[||z||^2] = eta_full.
    # Adding noise eps ~ N(0, sigma_n^2 I) with r_full * sigma_n^2 = delta_var gives
    # E[||c - (z + eps) V_full^T||^2] = (1 - eta_full) + r_full * sigma_n^2 = actual_trunc_mse!
    delta_var = max(actual_trunc_mse - (1.0 - eta_full), 1e-6)
    noise_std = math.sqrt(delta_var / float(r_full))
    V_trunc = V_all[:, :r_trunc]
    V_full = V_all[:, :r_full]
    z_trunc_cpu = c_all @ V_trunc  # (N, r_trunc)
    z_full_cpu = c_all @ V_full    # (N, r_full)

    # Verify exact empirical MSE parity before training a single step!
    gen_chk = torch.Generator(device="cpu").manual_seed(0)
    eps_chk = torch.randn(z_full_cpu.shape, generator=gen_chk) * noise_std
    mse_trunc_emp = float((c_all - z_trunc_cpu @ V_trunc.T).pow(2).sum(1).mean().item())
    mse_noise_emp = float((c_all - (z_full_cpu + eps_chk) @ V_full.T).pow(2).sum(1).mean().item())
    print(
        f"[Equal-MSE Calibration] target={target_mse:.4f} | r_trunc={r_trunc} (emp MSE={mse_trunc_emp:.5f}) | "
        f"r_full={r_full} + iso_noise std={noise_std:.5f} (emp MSE={mse_noise_emp:.5f})",
        flush=True,
    )

    tr_ids = cache["train_input_ids"]
    tr_mask = cache["train_attention_mask"]
    n_train = len(tr_ids)
    batch_size = 128

    def _run_probe_cond(cond: str, seed: int) -> dict[str, Any]:
        out_j = os.path.join(cfg.results_dir, f"bt_bge_{cond}_s{seed}_e{epochs}.json")
        if os.path.exists(out_j):
            return json.load(open(out_j))
        set_seed(seed)
        student = AutoModel.from_pretrained(STUDENT_ID).to(device)
        s_dim = student.config.hidden_size

        if cond == "pca_trunc_only":
            tgt_cpu = z_trunc_cpu
            r_dim = r_trunc
        elif cond == "fixed_iso_noise":
            g_fix = torch.Generator(device="cpu").manual_seed(seed + 1000)
            tgt_cpu = z_full_cpu + torch.randn(z_full_cpu.shape, generator=g_fix) * noise_std
            r_dim = r_full
        elif cond == "epoch_fresh_noise":
            tgt_cpu = z_full_cpu
            r_dim = r_full
        elif cond == "online_dual":
            tgt_cpu = None
            r_dim = d
        else:
            raise ValueError(cond)

        online_t = None
        if cond == "online_dual":
            online_t = AutoModel.from_pretrained(TEACHER_ID).to(device).eval()
            for p in online_t.parameters():
                p.requires_grad = False
        tgt_dev = tgt_cpu.to(device) if (tgt_cpu is not None and cond != "epoch_fresh_noise") else None
        bg_proj = BussgangProjector(s_dim, r_dim, orth_param="matrix_exp").to(device)

        opt = torch.optim.AdamW(
            [
                {"params": list(student.parameters()), "weight_decay": 0.01},
                {"params": list(bg_proj.parameters()), "weight_decay": 0.0},
            ],
            lr=3e-4,
        )
        steps_per_ep = n_train // batch_size
        sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps_per_ep * epochs), steps_per_ep * epochs)

        best_dev_sp = -1.0
        best_state = None
        ep_times = []
        ema_s = torch.zeros(1, s_dim, device=device)
        ema_t = torch.zeros(1, d, device=device)
        ema_init = False

        for ep in range(1, epochs + 1):
            sync_device(device)
            t0 = time.time()
            student.train()
            bg_proj.train()
            ord_gen = torch.Generator(device="cpu").manual_seed(seed * 1000 + ep)
            perm = torch.randperm(n_train, generator=ord_gen)
            if cond == "epoch_fresh_noise":
                g_ep = torch.Generator(device="cpu").manual_seed(seed * 10000 + ep + 77)
                ep_tgt = (z_full_cpu + torch.randn(z_full_cpu.shape, generator=g_ep) * noise_std).to(device)
            else:
                ep_tgt = tgt_dev

            for i in range(0, n_train, batch_size):
                bidx = perm[i : i + batch_size]
                ids_b = tr_ids[bidx].to(device)
                msk_b = tr_mask[bidx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=cfg.amp_dtype, enabled=True):
                    out_s = student(input_ids=ids_b, attention_mask=msk_b)
                    s_emb = _mean_pool(out_s.last_hidden_state.float(), msk_b)
                    ht_online = None
                    if cond == "online_dual":
                        assert online_t is not None
                        with torch.no_grad():
                            ht_online = _cls_pool(online_t(input_ids=ids_b, attention_mask=msk_b).last_hidden_state).float()
                with torch.no_grad():
                    bm_s = s_emb.mean(0, keepdim=True)
                    if not ema_init:
                        ema_s.copy_(bm_s)
                        if ht_online is not None:
                            ema_t.copy_(ht_online.mean(0, keepdim=True))
                        ema_init = True
                    else:
                        ema_s.mul_(0.9).add_(bm_s, alpha=0.1)
                        if ht_online is not None:
                            ema_t.mul_(0.9).add_(ht_online.mean(0, keepdim=True), alpha=0.1)
                s_norm = center_and_normalize(s_emb, ema_s)
                if cond == "online_dual":
                    assert ht_online is not None
                    tb = center_and_normalize(ht_online, ema_t)
                else:
                    assert ep_tgt is not None
                    tb = ep_tgt[bidx.to(device)]
                l_rel = csd_jl_relational_loss(s_norm, tb, is_1bit=False, tau=0.07)
                l_bg = bussgang_1bit_loss(bg_proj, s_norm, tb, mode="orth_cos", orth_weight=0.0)
                loss = l_rel + 2.0 * l_bg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(bg_proj.parameters()), 1.0)
                opt.step()
                sched.step()

            sync_device(device)
            ep_times.append(time.time() - t0)
            dev_sp, _ = eval_stsb(
                student, dev_data["s1"], dev_data["s2"], dev_data["gold"],
                device, cfg.use_amp, cfg.amp_dtype, pool="mean",
            )
            if dev_sp > best_dev_sp:
                best_dev_sp = dev_sp
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        assert best_state is not None
        final_sp, _ = eval_stsb(
            student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"],
            device, cfg.use_amp, cfg.amp_dtype, pool="mean",
        )
        student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        te_sp, te_pr = eval_stsb(
            student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"],
            device, cfg.use_amp, cfg.amp_dtype, pool="mean",
        )
        dec_sp, dec_pr = eval_stsb(
            student, s1_dec, s2_dec, sc_dec,
            device, cfg.use_amp, cfg.amp_dtype, pool="mean",
        )
        rec = {
            "cond": cond, "seed": seed, "dev_spearman": round(best_dev_sp, 4),
            "test_spearman": round(te_sp, 4), "test_pearson": round(te_pr, 4),
            "decontam_spearman": round(dec_sp, 4), "decontam_pearson": round(dec_pr, 4),
            "final_test_spearman": round(final_sp, 4),
            "sec_per_epoch": round(float(np.mean(ep_times)), 2),
        }
        with open(out_j, "w") as f:
            json.dump(rec, f, indent=2)
        print(
            f"[BGE Probe] {cond:<18s} s{seed} | Dev={best_dev_sp:.2f} | "
            f"Test Sp={te_sp:.2f} Pr={te_pr:.2f} | "
            f"Decontam={dec_sp:.2f} ({rec['sec_per_epoch']:.1f}s/ep)",
            flush=True,
        )
        del student, bg_proj, online_t, tgt_dev
        empty_cache(device)
        return rec

    out_summary: dict[str, Any] = {
        "calibration": {
            "target_mse_2bit_r128": round(target_mse, 6),
            "r_trunc": r_trunc,
            "r_full": r_full,
            "noise_std": round(noise_std, 6),
            "emp_mse_trunc": round(mse_trunc_emp, 6),
            "emp_mse_noise": round(mse_noise_emp, 6),
        },
        "equal_mse_probe": {},
        "extended_lam_dev_sweep": {},
    }

    for cond in ("pca_trunc_only", "fixed_iso_noise", "epoch_fresh_noise", "online_dual"):
        runs = [_run_probe_cond(cond, s) for s in seeds]
        sp = [r["test_spearman"] for r in runs]
        pr = [r["test_pearson"] for r in runs]
        dc = [r["decontam_spearman"] for r in runs]
        dv = [r["dev_spearman"] for r in runs]
        out_summary["equal_mse_probe"][cond] = {
            "n_seeds": len(runs),
            "dev_spearman_mean": round(float(np.mean(dv)), 2),
            "test_spearman_mean": round(float(np.mean(sp)), 2),
            "test_spearman_std": round(float(np.std(sp, ddof=1)), 2),
            "test_pearson_mean": round(float(np.mean(pr)), 2),
            "decontam_spearman_mean": round(float(np.mean(dc)), 2),
            "decontam_spearman_std": round(float(np.std(dc, ddof=1)), 2),
            "per_seed_test_spearman": [round(x, 2) for x in sp],
            "per_seed_decontam_spearman": [round(x, 2) for x in dc],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        }

    # Extended lam_bg in {4.0, 8.0} DEV-ONLY check on 1-bit r=256 and 2-bit r=128 (zero test peeking!)
    for cname, r_c, q_c in [("1bit_r256", 256, "1bit"), ("2bit_r128", 128, "2bit_lloyd")]:
        out_summary["extended_lam_dev_sweep"][cname] = {}
        for lbg in (4.0, 8.0):
            dev_sps = []
            for s in seeds[:2]:
                r_dev = train_nlp_dev_run(
                    cfg, cache, dev_data, tag=f"icml_ext_{cname}_lbg{lbg}",
                    mode="simhash", r=r_c, quant=q_c, use_pca_rand_orth=True,
                    lam_rel=1.0, lam_bg=lbg, orth_w=0.0, bg_loss_mode="orth_cos",
                    orth_param="matrix_exp", proj_weight_decay=0.0,
                    epochs=epochs, seed=s, eval_test=False, matched_order_gen=True,
                )
                dev_sps.append(float(r_dev["dev_spearman"]))
            out_summary["extended_lam_dev_sweep"][cname][str(lbg)] = {
                "dev_spearman_mean": round(float(np.mean(dev_sps)), 2),
                "per_seed_dev": [round(x, 2) for x in dev_sps],
            }

    out_path = "artifacts/summary_icml_bge_noise_vs_trunc.json"
    with open(out_path, "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


def run_bge_exact_cos_and_kmeans_stage(seeds: list[int] = [42, 123, 456], epochs: int = 5) -> None:
    """Shared-256d exact-cosine-matched noise-vs-truncation probe + unsupervised k-means Pre-PCA BGE."""
    from sklearn.cluster import MiniBatchKMeans

    cfg = Config()
    cfg.use_amp = True
    cfg.amp_dtype = torch.bfloat16
    cfg.results_dir = "results"
    device = cfg.device

    cache = prepare_nlp_cache(cfg, n_train=50000)
    dev_data = load_stsb_dev()
    decontam_idx = _compute_stsb_nonoverlap_indices(cache)
    s1_dec = _slice_tokenized(cache["stsb_s1"], decontam_idx)
    s2_dec = _slice_tokenized(cache["stsb_s2"], decontam_idx)
    sc_dec = cache["stsb_gold"][decontam_idx]

    feats_raw = cache["teacher_feats_fp16"].float()
    N, d = feats_raw.shape
    c_all = center_and_normalize(feats_raw)

    # Exact PCA basis up to r=256 (shared 256-d target coordinate system for identical student projector!)
    cov = (c_all.T @ c_all) / float(N)
    evals, evecs = torch.linalg.eigh(cov.double())
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=0.0)
    V_all = evecs[:, order].float()
    cum_eta = (torch.cumsum(evals, dim=0) / evals.sum().clamp(min=1e-12)).numpy()

    # 1. Actual 2-bit r=128 projected back into the shared 256-d PCA basis
    R_128, _ = make_pca_rand_orth_matrix(c_all, 128, seed=42)
    pk_2b = quantize_fingerprints(c_all @ R_128, mode="2bit_lloyd")
    x_2b = dequantize_fingerprints(pk_2b) @ R_128.T
    target_cos = float(F.cosine_similarity(c_all, x_2b, dim=1).mean().item())
    V_256 = V_all[:, :256]
    z_2b_256 = x_2b @ V_256  # (N, 256)

    # 2. Pure PCA truncation matched to EXACT target_cos (zero-filled to 256-d!)
    r_trunc = int(np.argmin(np.abs(np.sqrt(cum_eta) - target_cos)) + 1)
    z_trunc_256 = torch.zeros(N, 256)
    z_trunc_256[:, :r_trunc] = c_all @ V_all[:, :r_trunc]
    cos_trunc = float(F.cosine_similarity(c_all, z_trunc_256 @ V_256.T, dim=1).mean().item())

    # 3. Fixed isotropic noise in 256-d matched to EXACT cos_trunc (solves cosine-loss confound!)
    z_256 = c_all @ V_256
    eta_256 = float(cum_eta[255])
    # Exact analytical noise variance for expected cosine == cos_trunc:
    # cos(c, z + eps) ~ sqrt(eta_256^2 / (eta_256 + delta_var)) = cos_trunc
    # => delta_var = eta_256^2 / cos_trunc^2 - eta_256
    delta_var_cos = max((eta_256 * eta_256) / (cos_trunc * cos_trunc) - eta_256, 1e-6)
    noise_std_cos = math.sqrt(delta_var_cos / 256.0)
    g_chk = torch.Generator(device="cpu").manual_seed(0)
    z_noise_chk = z_256 + torch.randn(z_256.shape, generator=g_chk) * noise_std_cos
    cos_noise = float(F.cosine_similarity(c_all, z_noise_chk @ V_256.T, dim=1).mean().item())

    # 4. Unsupervised k-means (K_c=64) Pre-PCA 2-bit r=116 (exact 31.06 B/sent < 32.0 B/sent!)
    km = MiniBatchKMeans(n_clusters=64, random_state=42, batch_size=2048, n_init=3, max_iter=100)
    cid = torch.from_numpy(km.fit_predict(c_all.numpy())).long()
    cent_hat = dequantize_fingerprints(quantize_fingerprints(torch.from_numpy(km.cluster_centers_).float(), mode="int8"))
    u_km = c_all - cent_hat[cid]
    R_km, _ = make_pca_rand_orth_matrix(u_km, 116, seed=42)
    x_km = cent_hat[cid] + dequantize_fingerprints(quantize_fingerprints(u_km @ R_km, mode="2bit_lloyd")) @ R_km.T
    cos_km = float(F.cosine_similarity(c_all, x_km, dim=1).mean().item())
    z_km_256 = x_km @ V_256

    print(
        f"[BGE Exact-Cos & KMeans] 2bit_r128 cos={target_cos:.4f} | trunc(r={r_trunc}) cos={cos_trunc:.4f} | "
        f"fixed_noise_cos(std={noise_std_cos:.5f}) cos={cos_noise:.4f} | kmeans_k64_r116(31.06B) cos={cos_km:.4f}",
        flush=True,
    )

    tr_ids = cache["train_input_ids"]
    tr_mask = cache["train_attention_mask"]
    n_train = len(tr_ids)
    batch_size = 128

    cond_targets = {
        "actual_2bit_r128": z_2b_256,
        "trunc_cos_match": z_trunc_256,
        "kmeans_k64_prepca": z_km_256,
    }

    out_path = "artifacts/summary_icml_bge_exact_cos_and_kmeans.json"
    out_summary: dict[str, Any] = {
        "calibration": {
            "shared_dim": 256, "r_trunc": r_trunc,
            "actual_2bit_r128_cos": round(target_cos, 5),
            "trunc_cos_match_cos": round(cos_trunc, 5),
            "fixed_noise_cos_match_cos": round(cos_noise, 5),
            "kmeans_k64_r116_cos": round(cos_km, 5),
            "kmeans_k64_total_bytes_per_sent": round(116 / 4.0 + 0.75 + 64 * (d + 2) / float(N), 3),
        },
        "seeds": seeds,
        "results": {},
    }

    for cond in ("actual_2bit_r128", "trunc_cos_match", "fixed_noise_cos_match", "kmeans_k64_prepca"):
        runs = []
        for seed in seeds:
            out_j = os.path.join(cfg.results_dir, f"bt_bge_v2_{cond}_s{seed}_e{epochs}.json")
            if os.path.exists(out_j):
                runs.append(json.load(open(out_j)))
                continue
            set_seed(seed)
            student = AutoModel.from_pretrained(STUDENT_ID).to(device)
            s_dim = student.config.hidden_size
            if cond == "fixed_noise_cos_match":
                g_fix = torch.Generator(device="cpu").manual_seed(seed + 2000)
                tgt_dev = (z_256 + torch.randn(z_256.shape, generator=g_fix) * noise_std_cos).to(device)
            else:
                tgt_dev = cond_targets[cond].to(device)
            bg_proj = BussgangProjector(s_dim, 256, orth_param="matrix_exp").to(device)
            opt = torch.optim.AdamW(
                [{"params": list(student.parameters()), "weight_decay": 0.01},
                 {"params": list(bg_proj.parameters()), "weight_decay": 0.0}],
                lr=3e-4,
            )
            steps_per_ep = n_train // batch_size
            sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps_per_ep * epochs), steps_per_ep * epochs)
            best_dev_sp, best_state, ep_times = -1.0, None, []
            ema_s = torch.zeros(1, s_dim, device=device)
            ema_init = False
            for ep in range(1, epochs + 1):
                sync_device(device)
                t0 = time.time()
                student.train(); bg_proj.train()
                perm = torch.randperm(n_train, generator=torch.Generator(device="cpu").manual_seed(seed * 1000 + ep))
                for i in range(0, n_train, batch_size):
                    bidx = perm[i : i + batch_size]
                    ids_b, msk_b = tr_ids[bidx].to(device), tr_mask[bidx].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=cfg.amp_dtype, enabled=True):
                        s_emb = _mean_pool(student(input_ids=ids_b, attention_mask=msk_b).last_hidden_state.float(), msk_b)
                    with torch.no_grad():
                        bm_s = s_emb.mean(0, keepdim=True)
                        if not ema_init:
                            ema_s.copy_(bm_s); ema_init = True
                        else:
                            ema_s.mul_(0.9).add_(bm_s, alpha=0.1)
                    s_norm = center_and_normalize(s_emb, ema_s)
                    tb = tgt_dev[bidx.to(device)]
                    loss = csd_jl_relational_loss(s_norm, tb, is_1bit=False, tau=0.07) + 2.0 * bussgang_1bit_loss(
                        bg_proj, s_norm, tb, mode="orth_cos", orth_weight=0.0
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(bg_proj.parameters()), 1.0)
                    opt.step(); sched.step()
                sync_device(device)
                ep_times.append(time.time() - t0)
                dev_sp, _ = eval_stsb(student, dev_data["s1"], dev_data["s2"], dev_data["gold"], device, cfg.use_amp, cfg.amp_dtype, pool="mean")
                if dev_sp > best_dev_sp:
                    best_dev_sp = dev_sp
                    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            assert best_state is not None
            student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            te_sp, te_pr = eval_stsb(student, cache["stsb_s1"], cache["stsb_s2"], cache["stsb_gold"], device, cfg.use_amp, cfg.amp_dtype, pool="mean")
            dec_sp, dec_pr = eval_stsb(student, s1_dec, s2_dec, sc_dec, device, cfg.use_amp, cfg.amp_dtype, pool="mean")
            rec = {
                "cond": cond, "seed": seed, "dev_spearman": round(best_dev_sp, 4),
                "test_spearman": round(te_sp, 4), "test_pearson": round(te_pr, 4),
                "decontam_spearman": round(dec_sp, 4), "decontam_pearson": round(dec_pr, 4),
                "sec_per_epoch": round(float(np.mean(ep_times)), 2),
            }
            with open(out_j, "w") as f:
                json.dump(rec, f, indent=2)
            print(f"[BGE v2] {cond:<22s} s{seed} | Dev={best_dev_sp:.2f} | Test Sp={te_sp:.2f} Pr={te_pr:.2f} | DecSp={dec_sp:.2f}", flush=True)
            del student, bg_proj, tgt_dev; empty_cache(device)
            runs.append(rec)
        sp = [r["test_spearman"] for r in runs]
        pr = [r["test_pearson"] for r in runs]
        dc = [r["decontam_spearman"] for r in runs]
        out_summary["results"][cond] = {
            "n_seeds": len(runs),
            "test_spearman_mean": round(float(np.mean(sp)), 2),
            "test_spearman_std": round(float(np.std(sp, ddof=1)), 2) if len(sp) > 1 else 0.0,
            "test_pearson_mean": round(float(np.mean(pr)), 2),
            "decontam_spearman_mean": round(float(np.mean(dc)), 2),
            "per_seed_test_spearman": [round(x, 2) for x in sp],
            "per_seed_decontam_spearman": [round(x, 2) for x in dc],
        }
        with open(out_path, "w") as f:
            json.dump(out_summary, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


def _wait_out_denied_opens(max_wait_s: float = 3600.0) -> None:
    """macOS can briefly revoke folder access (EPERM). Retry opens instead of losing a finished run."""
    import builtins
    import errno
    import time

    real_open = builtins.open

    def patient_open(*args: Any, **kwargs: Any) -> Any:
        t_end = time.time() + max_wait_s
        while True:
            try:
                return real_open(*args, **kwargs)
            except PermissionError as e:
                if e.errno != errno.EPERM or time.time() > t_end:
                    raise
                print(f"[WAIT] access denied to {args[0]}; retrying", flush=True)
                time.sleep(15)

    builtins.open = patient_open

    real_save = torch.save

    def patient_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        t_end = time.time() + max_wait_s
        while True:
            try:
                return real_save(obj, f, *args, **kwargs)
            except (RuntimeError, OSError) as e:  # the zip writer reports a denied open as RuntimeError
                if not isinstance(f, str) or time.time() > t_end or not any(t in str(e) for t in ("cannot be opened", "not permitted", "does not exist", "open file")):
                    raise
                print(f"[WAIT] cannot write {f}; retrying", flush=True)
                time.sleep(15)

    torch.save = patient_save


def scrambled_class_mean_logits(logits: torch.Tensor, y: torch.Tensor, fit_idx: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Class-mean logits with the non-target entries of each class randomly permuted.

    Keeps each class's target logit and the multiset of its other logits, so entropy and Z-score
    statistics are unchanged. Removes which classes the teacher finds similar.
    """
    K = logits.shape[1]
    rng = np.random.RandomState(seed)
    m = torch.stack([logits[fit_idx[y[fit_idx] == c]].float().mean(0) for c in range(K)])
    out = m.clone()
    for c in range(K):
        rest = np.array([j for j in range(K) if j != c])
        out[c, rest] = m[c, rng.permutation(rest)]
    return out[y]


def _file_sha1_prefix(path: str, n: int = 10) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def noisy_and_exception_states(
    l3: torch.Tensor, y: torch.Tensor, fit_idx: torch.Tensor, pi: float = 0.20, num_classes: int = 100, seed: int = 777,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Corrupt conditioning labels on ``pi`` of the fit rows, then derive exception-coded states.

    States come from the corrupted labels only: noisy class centroids, one nearest-centroid
    reassignment, one refit. Returns ``(noisy_labels, states, exception_payload_bytes)`` where the
    payload is one flag per row plus a ``ceil(log2 K)``-bit state on flagged rows.
    """
    rng = np.random.RandomState(seed)
    y_n = y.clone().long()
    pick = fit_idx[torch.from_numpy(rng.choice(len(fit_idx), size=int(round(pi * len(fit_idx))), replace=False))]
    y_n[pick] = (y_n[pick] + torch.from_numpy(rng.randint(1, num_classes, size=len(pick)))) % num_classes
    x = l3.float() - l3[fit_idx].float().mean(0, keepdim=True)
    state = y_n
    for _ in range(2):
        cent = torch.stack([x[fit_idx[state[fit_idx] == c]].mean(0) for c in range(num_classes)])
        state = torch.cdist(x, cent).argmin(1).long()
    n_exc = int((state != y_n).sum())
    bits = len(y) + n_exc * int(np.ceil(np.log2(num_classes)))
    return y_n, state, (bits + 7) // 8


def run_cifar_breakthrough_stage(stage: str, seeds: list[int] = [42], only: list[str] | None = None) -> None:
    """Leak-free 45k CIFAR-100 causal breakthrough probes (strict zero test peeking!)."""
    cfg = Config()
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.results_dir = "results"

    def add_vector_targets(prefix: str, data: dict[str, Any], fit_idx: torch.Tensor) -> None:
        """Vector-quantized and cluster-conditioned logit targets, built only for requested arms."""
        from scripts.balanced_signs import ARMS, balanced_targets
        from scripts.shared_error import global_scalar_logits, repair, shared_error_logits, topk_logits
        from scripts.verify_label_value import allocated_scalar_logits, cluster_scalar_logits, residual_vq_logits
        from scripts.verify_repair_groups import repair_topk

        labels = data["labels"].long()
        balanced_cache: dict[str, torch.Tensor] = {}

        def intervention(name: str) -> tuple[torch.Tensor, int]:
            if len(seeds) != 1:
                raise ValueError("Intervention arms draw their signs from the training seed. Run one seed at a time.")
            return shared_error_logits(data["logits"], global_scalar_logits(data, fit_idx), labels, fit_idx, seeds[0])[0][name], 0

        def balanced(name: str) -> tuple[torch.Tensor, int]:
            if len(seeds) != 1:
                raise ValueError("Balanced arms draw their signs from the training seed. Run one seed at a time.")
            if not balanced_cache:
                targets, stats = balanced_targets(data["logits"], global_scalar_logits(data, fit_idx), labels, fit_idx, seeds[0])
                balanced_cache.update(targets)
                print(f"[BALANCED] block {seeds[0]}", json.dumps(stats), flush=True)
            return balanced_cache[name], 0

        def with_repair(dec: torch.Tensor, size: int) -> tuple[torch.Tensor, int]:
            return repair(data["logits"], dec, labels, fit_idx), size + 100 * 100 + 100 * 4  # INT8 rows and one scale per class

        makers = {
            "rvq4_global": lambda: residual_vq_logits(data, fit_idx, False),
            "rvq4_class": lambda: residual_vq_logits(data, fit_idx, True),
            "rvq2_global": lambda: residual_vq_logits(data, fit_idx, False, stages=2),
            # One-byte vector table against larger class-blind scalar tables (artifacts/prereg_one_byte.json)
            "rvq1_global": lambda: residual_vq_logits(data, fit_idx, False, stages=1),
            "alloc64_global": lambda: allocated_scalar_logits(data, fit_idx, 64),
            "kmeans256_r12": lambda: cluster_scalar_logits(data, fit_idx),
            # Shared-error intervention and class-mean repair (artifacts/prereg_shared_error.json)
            "err_same": lambda: intervention("same"),
            "err_flip": lambda: intervention("flip"),
            "err_half": lambda: intervention("half"),
            # Balanced sign test (artifacts/prereg_balanced_signs.json)
            **{a: (lambda a=a: balanced(a)) for a in ARMS},
            # Top-3 cache (one-byte class index and FP16 value each) as stored and repaired by its own top class (artifacts/prereg_topk_repair.json)
            "top3": lambda: (topk_logits(data["logits"], 3), 9 * len(labels)),
            "top3_repaired": lambda: (repair_topk(data["logits"], 3, fit_idx), 9 * len(labels) + 100 * 100 + 100 * 4),
            "alloc32_repaired": lambda: with_repair(*allocated_scalar_logits(data, fit_idx, 32)),
            **{f"alloc32_global{w}": lambda: allocated_scalar_logits(data, fit_idx, 32) for w in ("", "_w1", "_w3")},
        }
        for name, make in makers.items():
            tag = f"{prefix}_{name}"
            if only is None or tag in only:
                dec, bytes_override[tag] = make()
                td_override[tag] = {**data, "logits": dec}

    is_r56 = (stage == "r56_breakthroughs")
    extra_bytes: dict[str, int] = {}
    td_override: dict[str, dict[str, Any]] = {}
    bytes_override: dict[str, int] = {}
    override_ids = {"bt_r8x4_pre_pca_r16_idx7": "idx7_tr45k"}
    teacher_arch = "resnet56" if is_r56 else "resnet32x4"
    student_arch = "resnet20" if is_r56 else "resnet8x4"
    t_ckpt = os.path.join(cfg.results_dir, f"teacher45k_{teacher_arch}_final_s42.pth")
    if not os.path.exists(t_ckpt):
        raise FileNotFoundError(f"Missing leak-free 45k teacher: {t_ckpt}")
    set_seed(42)
    td = prepare_teacher_cache(cfg, teacher_arch=teacher_arch, teacher_ckpt=t_ckpt, cache_key_by_ckpt=True)

    sched_kw = dict(epochs=240, batch_size_override=64, lr_override=0.05, lr_schedule="crd_multistep", warmup_epochs=20)
    base = dict(method="csd_rel", orthogonal=True, center=True, use_multi_layer=False, use_pca_rand_orth=True, tau_rel=0.15)
    orth = dict(bussgang_orth_weight=0.0, bussgang_orth_param="matrix_exp", proj_weight_decay=0.0)
    zkd_ro = {"lam_rel": 0.0, "lam_bussgang": 0.0, "bussgang_mode": "none", "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}
    zkd_uni = {"lam_rel": 2.5, "lam_bussgang": 5.0, "lam_sem_nckd": 9.0, "sem_loss_mode": "zkd", "sem_nckd_temp": 2.0}
    off_zkd = dict(offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)

    if is_r56:
        res_base = {**base, **orth, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        from scripts.verify_icml_theory import stratified_split_indices
        tr_45k, _ = stratified_split_indices(td["labels"].long(), 100, 0.1, 0)
        add_vector_targets("bt_r20", td, tr_45k)
        zkd_ro_w3 = {**zkd_ro, "lam_sem_nckd": 3.0}
        pre16 = {**res_base, "r": 16, "residual_pca_mode": "pre_pca"}
        cands: list[tuple[str, dict[str, Any]]] = [
            ("bt_r20_rvq4_global", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r20_rvq4_class", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r20_rvq2_global", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r20_kmeans256_r12", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r20_alloc32_global", dict(method="offline_zkd_oracle", **off_zkd)),
            *[(f"bt_r20_{a}", dict(method="offline_zkd_oracle", **off_zkd)) for a in ("err_same", "err_flip", "err_half", "alloc32_repaired", "rvq1_global", "alloc64_global", "top3", "top3_repaired", "bal_class_p", "bal_class_m", "bal_image_p", "bal_image_m")],
            # Loss-weight control and uncompressed ceiling (artifacts/prereg_loss_weight.json)
            ("bt_r20_alloc32_global_w1", dict(method="offline_zkd_oracle", **{**off_zkd, "kd_alpha": 1.0})),
            ("bt_r20_alloc32_global_w3", dict(method="offline_zkd_oracle", **{**off_zkd, "kd_alpha": 3.0})),
            ("bt_r20_pre_pca_r16_ro_w1", {**pre16, **zkd_ro, "lam_sem_nckd": 1.0}),
            ("bt_r20_pre_pca_r16_ro_w3", {**pre16, **zkd_ro_w3}),
            ("bt_r20_fp16_logits", dict(method="offline_zkd_oracle", quant="fp16", **off_zkd)),
            ("bt_r20_ce", dict(method="baseline")),
            ("bt_r20_class_mean", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "residual_control": "centroid_only", **zkd_ro}),
            ("bt_r20_mid_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "mid_pca", **zkd_ro}),
            # Post hoc (added after the R8x4 class-mean result): is the null R20 class-mean result specific to w=9?
            ("bt_r20_class_mean_w3", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "residual_control": "centroid_only", **zkd_ro_w3}),
            # 1. "One Message, Decoded Twice" (U_from_M) + non-contradictory centroid_feat_only + Resid-Sparse
            ("bt_r20_u_from_m", dict(
                method="offline_mixed_logit", r=60, quant="2bit_lloyd", residual_mode="class_residual",
                lam_rel=2.5, tau_rel=0.15, lam_bussgang=5.0, bussgang_mode="orth_cos",
                bussgang_orth_param="matrix_exp", bussgang_orth_weight=0.0, proj_weight_decay=0.0,
                student_bg_norm="center_raw", mixed_rebuild_features=True, **off_zkd,
            )),
            ("bt_r20_uni_cent_feat", {**res_base, "r": 60, **zkd_uni, "residual_control": "centroid_feat_only"}),
            ("bt_r20_resid_sparse_k6", dict(method="offline_resid_sparse_kd", top_m=6, **off_zkd)),
            # 2. Low-rate rate-distortion cliff (r=8 -> 2.2 B/img, r=16 -> 4.2 B/img)
            ("bt_r20_glob_r8_ro", {**base, **orth, "r": 8, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **zkd_ro}),
            ("bt_r20_pre_pca_r8_ro", {**res_base, "r": 8, "residual_pca_mode": "pre_pca", **zkd_ro}),
            ("bt_r20_glob_r16_ro", {**base, **orth, "r": 16, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **zkd_ro}),
            ("bt_r20_post_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "post_pca", **zkd_ro}),
            ("bt_r20_pre_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", **zkd_ro}),
        ]
        out_path = "artifacts/summary_icml_r56_breakthroughs_45k.json"
    else:
        res_base = {**base, **orth, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "student_bg_norm": "center_raw", "residual_mode": "class_residual", "residual_boost": 1.0, "bussgang_mode": "orth_cos"}
        # Build 7-bit nearest-centroid conditioning indices strictly from 45k training split centroids
        from scripts.verify_icml_theory import stratified_split_indices
        f_l3 = td["l3"].float()
        y_all = td["labels"].long()
        tr_45k, _ = stratified_split_indices(y_all, 100, 0.1, 0)  # val_split_seed=0 matches train_student!
        mu_g = f_l3[tr_45k].mean(0, keepdim=True)
        x_l3 = f_l3 - mu_g
        cent_tr = torch.zeros(100, x_l3.shape[1])
        for c in range(100):
            cent_tr[c] = x_l3[tr_45k[y_all[tr_45k] == c]].mean(0)
        # Nearest centroid index per row (label-free at decode time; +0.875 B/img = +43,750 B for 50k rows)
        idx7_labels = torch.cdist(x_l3, cent_tr).argmin(dim=1).long()
        idx7_extra_bytes = (len(y_all) * 7 + 7) // 8
        y_n20, state_n20, exc_bytes = noisy_and_exception_states(f_l3, y_all, tr_45k)

        td_scr = {**td, "logits": scrambled_class_mean_logits(td["logits"], y_all, tr_45k)}
        td_override["bt_r8x4_class_mean_scrambled"] = td_scr
        bytes_override["bt_r8x4_class_mean_scrambled"] = 2 * 100 * 100
        add_vector_targets("bt_r8x4", td, tr_45k)
        cands = [
            # Residual vector quantizer at 4 bytes per row, without and with the label (predictions: prereg_residual_vq.json)
            ("bt_r8x4_rvq4_global", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r8x4_rvq4_class", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r8x4_rvq2_global", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r8x4_kmeans256_r12", dict(method="offline_zkd_oracle", **off_zkd)),
            ("bt_r8x4_alloc32_global", dict(method="offline_zkd_oracle", **off_zkd)),
            *[(f"bt_r8x4_{a}", dict(method="offline_zkd_oracle", **off_zkd)) for a in ("err_same", "err_flip", "err_half", "alloc32_repaired", "rvq1_global", "alloc64_global", "top3", "top3_repaired", "bal_class_p", "bal_class_m", "bal_image_p", "bal_image_m")],
            # Post hoc control for the class-mean gain: same targets with class similarity destroyed
            ("bt_r8x4_class_mean_scrambled", dict(method="offline_zkd_oracle", quant="fp16", **off_zkd)),
            # Decisive low-rate r=16 (4.2 B/img) Go/No-Go showdown + exact Pre-PCA theorem intermediate + controls!
            ("bt_r8x4_alloc32_global_w3", dict(method="offline_zkd_oracle", **{**off_zkd, "kd_alpha": 3.0})),
            ("bt_r8x4_fp16_logits", dict(method="offline_zkd_oracle", quant="fp16", **off_zkd)),
            ("bt_r8x4_ce", dict(method="baseline")),
            ("bt_r8x4_class_mean", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "residual_control": "centroid_only", **zkd_ro}),
            ("bt_r8x4_glob_r16_ro", {**base, **orth, "r": 16, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **zkd_ro}),
            ("bt_r8x4_post_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "post_pca", **zkd_ro}),
            ("bt_r8x4_mid_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "mid_pca", **zkd_ro}),
            ("bt_r8x4_pre_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", **zkd_ro}),
            ("bt_r8x4_pre_pca_r16_idx7", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "cond_labels_override": idx7_labels, **zkd_ro}),
            ("bt_r8x4_mixed_r16", dict(method="offline_mixed_logit", r=16, quant="2bit_lloyd", residual_mode="class_residual", target_total_bytes=212000, lam_rel=0.0, **off_zkd)),
            # Conditioning-label noise (20% of rows; CE labels stay clean): plain vs 1-bit fallback vs exception index
            ("bt_r8x4_pre_pca_r16_noise20", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "cond_labels_override": y_n20, **zkd_ro}),
            ("bt_r8x4_pre_pca_r16_noise20_fb", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "cond_labels_override": y_n20, "residual_fallback": "min_kl", **zkd_ro}),
            ("bt_r8x4_pre_pca_r16_noise20_exc", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", "cond_labels_override": state_n20, **zkd_ro}),
        ]
        extra_bytes = {"bt_r8x4_pre_pca_r16_idx7": idx7_extra_bytes, "bt_r8x4_pre_pca_r16_noise20_exc": exc_bytes}
        out_path = "artifacts/summary_icml_r32x4_lowrate_45k.json"

    if only:
        valid = {t for t, _ in cands}
        bad = [t for t in only if t not in valid]
        if bad:
            raise ValueError(f"Unknown --only tags: {bad}; valid: {sorted(valid)}")
        cands = [(t, kw) for t, kw in cands if t in set(only)]
        if all("_bal_" in t for t in only):
            out_path = f"artifacts/summary_icml_balanced_signs_{'r20' if is_r56 else 'r8x4'}.json"

    t_sha = _file_sha1_prefix(t_ckpt, 10)
    summary: dict[str, Any] = {
        "stage": stage, "teacher_arch": teacher_arch, "student_arch": student_arch,
        "teacher_ckpt": t_ckpt, "teacher_sha1": t_sha, "candidates": {},
    }
    if os.path.exists(out_path):
        old_s = json.load(open(out_path))
        if old_s.get("teacher_sha1", t_sha) == t_sha:
            summary["candidates"].update(old_s.get("candidates", {}))

    for tag, kw in cands:
        kw_hashable = {k: (override_ids.get(tag, tag) if k == "cond_labels_override" else v) for k, v in kw.items()}
        chash = _cfg_hash({"teacher_sha1": t_sha, "sched": sched_kw, "kw": kw_hashable})
        # Preserve already completed seeds in summary when adding more seeds later!
        prev_entry = summary["candidates"].get(tag, {})
        seed_map: dict[str, float] = {}
        sec_map: dict[str, float] = {}
        if prev_entry.get("cfg_hash") == chash and isinstance(prev_entry.get("seed_map"), dict):
            seed_map.update({str(k): float(v) for k, v in prev_entry["seed_map"].items()})
            sec_map.update({str(k): float(v) for k, v in prev_entry.get("sec_map", {}).items()})
        sbytes = int(prev_entry.get("storage_bytes", 0))
        sstr = str(prev_entry.get("storage_str", "0 B"))

        for s in seeds:
            hp = os.path.join(cfg.results_dir, f"{tag}_{student_arch}_s{s}_e240_history.json")
            if os.path.exists(hp):
                h = json.load(open(hp))
                if h.get("val_only") and h.get("best_test_acc") is None and h.get("bt_cfg_hash") == chash:
                    print(f"[SKIP] {tag} s{s} | Val Last={h['last_val_acc']:.2f}%", flush=True)
                    seed_map[str(s)] = float(h["last_val_acc"])
                    sec_map[str(s)] = float(h["sec_per_epoch"])
                    sbytes = bytes_override.get(tag, int(h["storage_bytes"]) + extra_bytes.get(tag, 0))
                    sstr = format_bytes(sbytes)
                    continue
            h = train_student(
                config=cfg, student_arch=student_arch, teacher_arch=teacher_arch, teacher_ckpt=t_ckpt,
                teacher_data=td_override.get(tag, td), seed=s, sketch_seed=0, val_fraction=0.1, val_split_seed=0,
                tag=tag, save_ckpt=False, save_last_ckpt=True, save_eval_preds=True, **sched_kw, **kw,
            )
            if tag in td_override:
                h["target_logits_sha1"] = hashlib.sha1(td_override[tag]["logits"].float().numpy().tobytes()).hexdigest()
            h["bt_cfg_hash"] = chash
            with open(hp, "w") as f:
                json.dump(h, f, indent=2)
            seed_map[str(s)] = float(h["last_val_acc"])
            sec_map[str(s)] = float(h["sec_per_epoch"])
            sbytes = bytes_override.get(tag, int(h["storage_bytes"]) + extra_bytes.get(tag, 0))
            sstr = format_bytes(sbytes)

        ordered_keys = sorted(seed_map.keys(), key=lambda x: int(x))
        lasts = [seed_map[k] for k in ordered_keys]
        secs = [sec_map.get(k, 0.0) for k in ordered_keys]
        summary["candidates"][tag] = {
            "cfg_hash": chash, "n_seeds": len(lasts),
            "seeds": [int(k) for k in ordered_keys],
            "seed_map": {k: round(seed_map[k], 2) for k in ordered_keys},
            "sec_map": {k: round(sec_map.get(k, 0.0), 2) for k in ordered_keys},
            "val_last_mean": round(float(np.mean(lasts)), 2),
            "val_last_std": round(float(np.std(lasts, ddof=1)), 2) if len(lasts) > 1 else 0.0,
            "per_seed_val_last": [round(x, 2) for x in lasts],
            "storage_bytes": sbytes,
            "storage_str": sstr,
            "sec_per_epoch": round(float(np.mean(secs)), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


def main() -> None:
    _wait_out_denied_opens()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage", required=True,
        choices=["bge_noise_vs_trunc", "bge_exact_cos_and_kmeans", "r56_breakthroughs", "r32x4_lowrate_prepca", "all"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--only", nargs="+", default=None)
    args = p.parse_args()
    if args.stage == "all":
        run_bge_exact_cos_and_kmeans_stage(seeds=args.seeds if len(args.seeds) > 1 else [42, 123, 456])
        run_cifar_breakthrough_stage("r32x4_lowrate_prepca", seeds=args.seeds, only=args.only)
        run_cifar_breakthrough_stage("r56_breakthroughs", seeds=args.seeds, only=args.only)
    elif args.stage == "bge_noise_vs_trunc":
        run_bge_noise_vs_trunc_stage(seeds=args.seeds)
    elif args.stage == "bge_exact_cos_and_kmeans":
        run_bge_exact_cos_and_kmeans_stage(seeds=args.seeds)
    else:
        run_cifar_breakthrough_stage(args.stage, seeds=args.seeds, only=args.only)


if __name__ == "__main__":
    main()
