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

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    bussgang_1bit_loss,
    center_and_normalize,
    csd_jl_relational_loss,
    make_pca_rand_orth_matrix,
)
from simhash_csd.trainer import prepare_teacher_cache, train_student
from simhash_csd.utils import empty_cache, set_seed, sync_device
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

    cache = prepare_nlp_cache(cfg, n_samples=50000)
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


def run_cifar_breakthrough_stage(stage: str, seeds: list[int] = [42], only: list[str] | None = None) -> None:
    """Leak-free 45k CIFAR-100 causal breakthrough probes (strict zero test peeking!)."""
    cfg = Config()
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.results_dir = "results"

    is_r56 = (stage == "r56_breakthroughs")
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
        cands: list[tuple[str, dict[str, Any]]] = [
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
        cands = [
            # 20.9x Z-KL Pre-PCA showdown at r=16 (4.2 B/img, exact analogue of ImageNet-1K r < min(d, K-1)!)
            ("bt_r8x4_glob_r16_ro", {**base, **orth, "r": 16, "quant": "2bit_lloyd", "feat_norm_mode": "center_std", "residual_mode": "none", **zkd_ro}),
            ("bt_r8x4_post_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "post_pca", **zkd_ro}),
            ("bt_r8x4_pre_pca_r16_ro", {**res_base, "r": 16, "residual_pca_mode": "pre_pca", **zkd_ro}),
            ("bt_r8x4_mixed_r16", dict(method="offline_mixed_logit", r=16, quant="2bit_lloyd", residual_mode="class_residual", target_total_bytes=212000, lam_rel=0.0, **off_zkd)),
        ]
        out_path = "artifacts/summary_icml_r32x4_lowrate_45k.json"

    if only:
        valid = {t for t, _ in cands}
        bad = [t for t in only if t not in valid]
        if bad:
            raise ValueError(f"Unknown --only tags: {bad}; valid: {sorted(valid)}")
        cands = [(t, kw) for t, kw in cands if t in set(only)]

    summary: dict[str, Any] = {
        "stage": stage, "teacher_arch": teacher_arch, "student_arch": student_arch,
        "teacher_ckpt": t_ckpt, "candidates": {},
    }
    if os.path.exists(out_path):
        summary["candidates"].update(json.load(open(out_path)).get("candidates", {}))

    for tag, kw in cands:
        chash = _cfg_hash({"teacher_ckpt": t_ckpt, "sched": sched_kw, "kw": kw})
        runs = []
        for s in seeds:
            hp = os.path.join(cfg.results_dir, f"{tag}_{student_arch}_s{s}_e240_history.json")
            if os.path.exists(hp):
                h = json.load(open(hp))
                if h.get("val_only") and h.get("best_test_acc") is None and h.get("bt_cfg_hash") == chash:
                    print(f"[SKIP] {tag} s{s} | Val Last={h['last_val_acc']:.2f}%", flush=True)
                    runs.append(h)
                    continue
            h = train_student(
                config=cfg, student_arch=student_arch, teacher_arch=teacher_arch, teacher_ckpt=t_ckpt,
                teacher_data=td, seed=s, sketch_seed=0, val_fraction=0.1, val_split_seed=0,
                tag=tag, save_ckpt=False, save_eval_preds=True, **sched_kw, **kw,
            )
            h["bt_cfg_hash"] = chash
            with open(hp, "w") as f:
                json.dump(h, f, indent=2)
            runs.append(h)
        lasts = [float(r["last_val_acc"]) for r in runs]
        summary["candidates"][tag] = {
            "cfg_hash": chash, "n_seeds": len(runs),
            "val_last_mean": round(float(np.mean(lasts)), 2),
            "val_last_std": round(float(np.std(lasts, ddof=1)), 2) if len(lasts) > 1 else 0.0,
            "per_seed_val_last": [round(x, 2) for x in lasts],
            "storage_bytes": int(runs[0]["storage_bytes"]),
            "storage_str": runs[0]["storage_str"],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in runs])), 2),
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["bge_noise_vs_trunc", "r56_breakthroughs", "r32x4_lowrate_prepca"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--only", nargs="+", default=None)
    args = p.parse_args()
    if args.stage == "bge_noise_vs_trunc":
        run_bge_noise_vs_trunc_stage(seeds=args.seeds)
    else:
        run_cifar_breakthrough_stage(args.stage, seeds=args.seeds, only=args.only)


if __name__ == "__main__":
    main()
