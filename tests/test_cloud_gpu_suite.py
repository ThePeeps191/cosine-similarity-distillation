"""Unit tests verifying all cloud-GPU ImageNet-1K & CIFAR port-check code paths locally on CPU.

Uses tiny synthetic ImageFolder datasets (32x32 PNGs) and unpretrained ResNet-34/18
models so every single stage (crop parity, bit-packing, offline diagnostics incl.
PCA+INT8 & PQ, all 3 extraction modes + SHA-1 dataset alignment check, all 5 training
methods + safe config-verified atomic resume, real-loader benchmark, held-out pilot
with baseline_fkd control, priority suite orchestrator, and CIFAR port-check guards)
runs in seconds with zero network access before spending cloud GPU credits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F
import torchvision

from scripts.run_cifar_cuda_port_check import (
    MAC_MPS_TABLE2_REF,
    PRESETS,
    _configure_precision,
    get_table2_specs,
    run_port_check,
)
from scripts.run_imagenet_colab import (
    MultiViewExtractImageFolder,
    PRIORITY_SUITE_ORDER,
    _pack_1bit_signs,
    _unpack_batch_signs,
    apply_deterministic_rrc,
    build_heldout_pilot_split,
    compute_teacher_diagnostics_from_features,
    extract_imagenet_sketches,
    profile_gpu_efficiency,
    profile_real_loader,
    run_heldout_pilot,
    run_priority_suite,
    train_imagenet_student,
)
from ctq_kd.config import Config
from ctq_kd.core import dequantize_fingerprints


@pytest.fixture(scope="module")
def synthetic_imagenet_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("synth_imagenet")
    rng = np.random.RandomState(123)
    for split, n_per_cls in (("train", 6), ("val", 2)):
        for c in range(4):
            cdir = root / split / f"n000{c}"
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_cls):
                h = 40 + (i % 3) * 12
                w = 44 + ((i + c) % 3) * 10
                arr = rng.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(arr).save(cdir / f"img_{i:02d}.png")
    return root


def test_deterministic_rrc_exact_crop_parity(synthetic_imagenet_dir: Path) -> None:
    train_root = str(synthetic_imagenet_dir / "train")
    ext_ds = MultiViewExtractImageFolder(
        train_root, crop_mode="fkd_kcrop", num_crops=4, crop_seed=2026, size=32,
    )
    raw_ds = torchvision.datasets.ImageFolder(train_root)

    for idx in (0, 5, 11, 17):
        views, _, _ = ext_ds[idx]
        assert views.shape == (4, 3, 32, 32)
        pil_img, _ = raw_ds[idx]
        for k in range(4):
            train_view = apply_deterministic_rrc(
                pil_img, sample_idx=idx, crop_k=k, crop_seed=2026, size=32, scale=(0.08, 1.0),
            )
            assert torch.equal(views[k], train_view), f"Crop mismatch at idx={idx}, k={k}"


def test_pack_and_unpack_2d_and_3d_exact() -> None:
    torch.manual_seed(0)
    proj_2d = torch.randn(16, 128)
    expected_2d = torch.where(proj_2d >= 0, 1.0, -1.0)
    packed_2d = _pack_1bit_signs(proj_2d)
    assert packed_2d.shape == (16, 16)
    idx = torch.tensor([0, 3, 7, 15])
    assert torch.equal(_unpack_batch_signs(packed_2d, idx, r=128, device=torch.device("cpu")), expected_2d[idx])

    proj_3d = torch.randn(10, 4, 64)
    expected_3d = torch.where(proj_3d >= 0, 1.0, -1.0)
    packed_3d = _pack_1bit_signs(proj_3d)
    assert packed_3d.shape == (10, 4, 8)
    idx3 = torch.tensor([1, 4, 9])
    k3 = torch.tensor([0, 2, 3])
    assert torch.equal(_unpack_batch_signs(packed_3d, idx3, r=64, device=torch.device("cpu"), crop_k=k3), expected_3d[idx3, k3])


def test_offline_diagnostics_math_with_pca_int8_and_pq() -> None:
    torch.manual_seed(42)
    n_cls, per_cls, dim = 8, 40, 512
    centers = torch.randn(n_cls, dim)
    feats = torch.cat([centers[c].unsqueeze(0) + 0.4 * torch.randn(per_cls, dim) for c in range(n_cls)], dim=0)
    labels = torch.cat([torch.full((per_cls,), c, dtype=torch.long) for c in range(n_cls)], dim=0)

    diag = compute_teacher_diagnostics_from_features(
        feats, labels, r_values=[64, 128], tau_values=[0.10, 0.15], batch_size=64, seed=42, eval_pairs_n=256,
    )
    assert diag["n_samples"] == n_cls * per_cls
    assert diag["geometry"]["nc1_trw_over_trb"] > 0.0
    assert diag["recommended_r"] in (64, 128)
    for rk in ("r64", "r128"):
        st = diag["per_r"][rk]
        assert 0.0 < st["pca_eta_r"] <= 1.01
        assert st["gram_mae_int8_pca"] >= 0.0
        assert st["gram_mae_pq_isostorage"] is not None and st["gram_mae_pq_isostorage"] >= 0.0
        assert 0.0 <= st["softmax_weighted"]["tau_0.15"]["softmax_weight_in_prop2_zone"] <= 1.0


def test_extract_train_all_five_methods_and_safe_resume(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    work_dir = str(tmp_path / "work")
    local_dir = str(tmp_path / "local_ckpts")
    data_dir = str(synthetic_imagenet_dir)
    dummy_teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()

    sk_center = extract_imagenet_sketches(
        data_dir, work_dir, r=64, crop_mode="center_1view", batch_size=8, num_workers=0,
        img_size=32, teacher_model=dummy_teacher,
    )
    sk_mv5 = extract_imagenet_sketches(
        data_dir, work_dir, r=64, crop_mode="multiview_5avg", batch_size=16, num_workers=0,
        img_size=32, teacher_model=dummy_teacher,
    )
    sk_fkd = extract_imagenet_sketches(
        data_dir, work_dir, r=64, crop_mode="fkd_kcrop", num_crops=3, batch_size=12, num_workers=0,
        img_size=32, teacher_model=dummy_teacher,
    )

    d_center = torch.load(sk_center, map_location="cpu", weights_only=False)
    d_mv5 = torch.load(sk_mv5, map_location="cpu", weights_only=False)
    d_fkd = torch.load(sk_fkd, map_location="cpu", weights_only=False)
    assert d_center["packed_bits"].shape == (24, 8)
    assert d_mv5["packed_bits"].shape == (24, 8)
    assert d_fkd["packed_bits"].shape == (24, 3, 8)
    assert d_center["samples_sha1"] == d_mv5["samples_sha1"] == d_fkd["samples_sha1"]

    common = dict(
        data_dir=data_dir, work_dir=work_dir, epochs=1, batch_size=8, num_workers=0,
        num_classes=4, img_size=32, seed=42,
    )
    s_base = train_imagenet_student(method="baseline", run_tag="t_base", **common)
    s_base_fkd = train_imagenet_student(method="baseline", train_aug="fkd", num_crops=3, run_tag="t_base_fkd", **common)
    s_dual = train_imagenet_student(method="simhash_bussgang", sketch_path=sk_fkd, run_tag="t_dual_fkd", local_ckpt_dir=local_dir, drive_sync_every=1, **common)
    s_rel = train_imagenet_student(method="simhash", sketch_path=sk_mv5, run_tag="t_rel_mv5", **common)
    s_sp = train_imagenet_student(method="sp_online", teacher_model=dummy_teacher, run_tag="t_sp", **common)
    s_kd = train_imagenet_student(method="kd_online", teacher_model=dummy_teacher, run_tag="t_kd", **common)

    for s in (s_base, s_base_fkd, s_dual, s_rel, s_sp, s_kd):
        assert s["completed"] is True
        assert s["epochs_completed"] == 1
    assert s_base_fkd["train_aug"] == "fkd"
    assert os.path.exists(os.path.join(work_dir, "ckpt_t_dual_fkd.pt"))
    assert os.path.exists(os.path.join(local_dir, "ckpt_t_dual_fkd.pt"))

    # Mismatched config on resume MUST raise RuntimeError!
    with pytest.raises(RuntimeError, match="Checkpoint config mismatch"):
        train_imagenet_student(
            data_dir=data_dir, work_dir=work_dir, sketch_path=sk_fkd,
            method="simhash_bussgang", epochs=2, batch_size=8, num_workers=0,
            num_classes=4, img_size=32, seed=42, run_tag="t_dual_fkd",
        )


def test_sketch_alignment_mismatch_raises(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Loading a sketch table extracted from a different subset MUST fail loudly."""
    work_dir = str(tmp_path / "align_work")
    data_dir = str(synthetic_imagenet_dir)
    dummy_teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    sk = extract_imagenet_sketches(
        data_dir, work_dir, r=64, crop_mode="center_1view", batch_size=8, num_workers=0,
        subset_indices=list(range(16)), img_size=32, teacher_model=dummy_teacher,
    )
    with pytest.raises(RuntimeError, match="Sketch alignment mismatch"):
        train_imagenet_student(
            data_dir=data_dir, work_dir=work_dir, sketch_path=sk, method="simhash",
            epochs=1, batch_size=8, num_workers=0, num_classes=4, img_size=32,
        )


def test_heldout_pilot_split_zero_val_peeking(synthetic_imagenet_dir: Path) -> None:
    tr_idx, va_idx, remap = build_heldout_pilot_split(
        str(synthetic_imagenet_dir / "train"), n_classes=4, max_per_class=6, val_frac=0.25, split_seed=0,
    )
    assert len(remap) == 4
    assert set(tr_idx).isdisjoint(set(va_idx))
    assert len(tr_idx) > 0 and len(va_idx) > 0


def test_run_heldout_pilot_end_to_end_smoke(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Pilot runs baseline_std, baseline_fkd, crop modes, respects max_sketch_mb, and writes lock file."""
    dummy_teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    locked = run_heldout_pilot(
        data_dir=str(synthetic_imagenet_dir),
        work_dir=str(tmp_path / "pilot_w"),
        pilot_classes=4,
        pilot_max_per_class=6,
        pilot_epochs=1,
        batch_size=8,
        num_workers=0,
        num_crops=2,
        max_sketch_mb=80.0,
        seed=42,
        local_ckpt_dir=str(tmp_path / "pilot_local"),
        drive_sync_every=1,
        img_size=32,
        teacher_model=dummy_teacher,
    )
    assert locked["locked_from_pilot"] is True
    assert "baseline_standard" in locked["pilot_crop_ablation"]
    assert "baseline_fkd" in locked["pilot_crop_ablation"]
    assert locked["crop_mode"] in ("multiview_5avg", "center_1view", "fkd_kcrop")
    assert os.path.exists(tmp_path / "pilot_w" / "locked_imagenet_config.json")


def test_run_priority_suite_end_to_end_smoke(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Suite orchestrator runs priority order, merges follow-up calls, and saves summary JSON."""
    dummy_teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    suite_w = str(tmp_path / "suite_w")
    res = run_priority_suite(
        data_dir=str(synthetic_imagenet_dir),
        work_dir=suite_w,
        methods=["baseline", "simhash_bussgang"],
        config_override={"epochs": 1, "batch_size": 8, "r": 64, "crop_mode": "multiview_5avg"},
        num_workers=0,
        seed=42,
        img_size=32,
        num_classes=4,
        teacher_model=dummy_teacher,
    )
    assert list(res["methods"].keys()) == ["baseline", "simhash_bussgang"]
    assert res["methods"]["baseline"]["tag"] == "baseline_s42"
    assert res["methods"]["simhash_bussgang"]["completed"] is True
    # Follow-up Tier-3 invocation must MERGE rather than overwrite Tier-2 methods!
    res2 = run_priority_suite(
        data_dir=str(synthetic_imagenet_dir),
        work_dir=suite_w,
        methods=["simhash"],
        config_override={"epochs": 1, "batch_size": 8, "r": 64, "crop_mode": "multiview_5avg"},
        num_workers=0,
        seed=42,
        img_size=32,
        num_classes=4,
        teacher_model=dummy_teacher,
    )
    assert set(res2["methods"].keys()) == {"baseline", "simhash_bussgang", "simhash"}
    assert os.path.exists(tmp_path / "suite_w" / "summary_imagenet_suite.json")


def test_gpu_and_real_loader_profilers_smoke(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    out_gpu = profile_gpu_efficiency(
        work_dir=str(tmp_path), r=64, batch_size=4, warmup_steps=1, bench_steps=2,
        use_bf16=False, allow_tf32=False, img_size=32, num_classes=4, pretrained_teacher=False,
    )
    assert set(out_gpu["methods"].keys()) == set(PRIORITY_SUITE_ORDER)
    assert out_gpu["precision"] == "fp32_strict"

    out_ldr = profile_real_loader(
        data_dir=str(synthetic_imagenet_dir), work_dir=str(tmp_path),
        batch_size=4, num_workers=0, bench_steps=2, warmup_steps=1,
        img_size=32, num_classes=4, pretrained_teacher=False,
    )
    assert set(out_ldr["methods"].keys()) == {"baseline", "kd_online"}
    assert out_ldr["real_speedup_offline_vs_kd_online"] > 0.0
    assert os.path.exists(tmp_path / "imagenet_real_loader_profile.json")


def test_cifar_cuda_port_check_specs_precision_and_teacher_guard(tmp_path: Path) -> None:
    specs = get_table2_specs()
    assert set(PRESETS["full"]) == set(specs.keys())
    assert set(MAC_MPS_TABLE2_REF.keys()) == set(specs.keys())
    for v in MAC_MPS_TABLE2_REF.values():
        assert "s42_final" in v and "s42_best" in v

    cfg = Config()
    m_fp32 = _configure_precision(cfg, "fp32", allow_tf32=False, use_compile=False)
    assert cfg.use_amp is False and m_fp32["tf32_enabled"] is False
    m_bf16 = _configure_precision(cfg, "bf16", allow_tf32=True, use_compile=False)
    assert cfg.amp_dtype == torch.bfloat16 and m_bf16["tf32_enabled"] is True

    # Must refuse to silently train a new teacher unless --train-teacher is passed
    with pytest.raises(FileNotFoundError, match="Teacher checkpoint not found"):
        run_port_check(
            work_dir=str(tmp_path / "port_missing_t"),
            methods=["crd_baseline"],
            precisions=["fp32"],
            seeds=[42],
            epochs=1,
            teacher_ckpt=str(tmp_path / "nonexistent.pth"),
            train_teacher=False,
        )


def test_imagenet_2bit_residual_fallback_and_mixed_bit_packed_minibatch_parity(
    synthetic_imagenet_dir: Path, tmp_path: Path,
) -> None:
    """Verify exact packed-vs-dense parity for 2-bit residual+fallback (2D/3D/odd rank) & mixed-bit byte-crossing rows."""
    from scripts.run_imagenet_colab import (
        _estimated_full_imagenet_sketch_mb,
        IndexedImageFolder,
        _eval_transform,
        _prepare_mixed_bit_runtime,
        _unpack_batch_2bit_and_readout,
        _unpack_batch_mixed_bit_logits,
        _unpack_batch_sparse_logits,
        extract_imagenet_logit_baseline,
        extract_imagenet_sketches,
        train_imagenet_student,
    )
    from ctq_kd.core import (
        LLOYD_2BIT_LEVELS,
        compute_pack_bytes,
        dequantize_fingerprints,
        pack_mixed_bit_residual,
        unpack_mixed_bit_residual,
        unpack_sparse_topk,
    )

    # 1. Mixed-bit packed minibatch decoder exact parity across byte-crossing bit-widths (odd total_bits!)
    torch.manual_seed(33)
    N, K = 37, 8
    y = torch.arange(N, dtype=torch.long) % K
    logits = torch.randn(N, K) * 2.0
    # Budget tight enough to produce non-multiple-of-8 total_bits_per_sample
    pk = pack_mixed_bit_residual(logits, y, target_total_bytes=600, num_classes=K)
    dense = unpack_mixed_bit_residual(pk, labels=y)
    rt = _prepare_mixed_bit_runtime(pk, device=torch.device("cpu"))
    perm = torch.tensor([0, 1, 5, 13, 22, 31, 36], dtype=torch.long)
    batch_rec = _unpack_batch_mixed_bit_logits(rt, perm, y[perm], device=torch.device("cpu"))
    assert torch.allclose(batch_rec, dense[perm], atol=1e-5), "Mixed-bit minibatch decoder mismatch!"

    # 2. End-to-end 3D fkd_kcrop 2-bit residual + 1-bit argmax fallback + INT8 readout (odd rank r=31!)
    work_dir = str(tmp_path / "im_2bit")
    data_dir = str(synthetic_imagenet_dir)
    dummy_t = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    sk_res = extract_imagenet_sketches(
        data_dir, work_dir, r=31, crop_mode="fkd_kcrop", num_crops=3, batch_size=8, num_workers=0,
        img_size=32, teacher_model=dummy_t, quant_mode="2bit_lloyd", residual_mode="class_residual",
        residual_fallback="argmax", save_classifier_readout=True, num_classes=4,
    )
    sk_blob = torch.load(sk_res, map_location="cpu", weights_only=False)
    assert sk_blob["packed_bits"].shape == (24, 3, 8)  # ceil(31/4) = 8 bytes
    assert "class_centroids" in sk_blob and "fallback_bits" in sk_blob and "classifier_readout" in sk_blob

    # Verify packed minibatch decoder produces finite (B, 31) features and (B, 4) logits
    rt2 = {
        "packed_bits": sk_blob["packed_bits"], "r": 31, "sigma": float(sk_blob["sigma"].item()),
        "lloyd_lut": torch.tensor(LLOYD_2BIT_LEVELS, dtype=torch.float32),
        "centroids": dequantize_fingerprints(sk_blob["class_centroids"]),
        "fallback_bits": sk_blob["fallback_bits"], "fallback_sigma_g": float(sk_blob["fallback_sigma_g"].item()),
        "W_proj": dequantize_fingerprints(sk_blob["classifier_readout"]["W_proj"]),
        "mean_logits": sk_blob["classifier_readout"]["mean_logits"].float().unsqueeze(0),
    }
    b_idx = torch.tensor([2, 7, 15, 23])
    b_k = torch.tensor([0, 2, 1, 2])
    b_y = torch.tensor([0, 1, 2, 3])
    bh, bz = _unpack_batch_2bit_and_readout(rt2, b_idx, b_y, device=torch.device("cpu"), crop_k=b_k)
    assert bh.shape == (4, 31) and bz is not None and bz.shape == (4, 4)
    assert torch.isfinite(bh).all() and torch.isfinite(bz).all()

    # 3. Extract mixed-bit & sparse baselines and train all new ImageNet methods end-to-end
    sk_glob = extract_imagenet_sketches(
        data_dir, work_dir, r=32, crop_mode="center_1view", batch_size=8, num_workers=0,
        img_size=32, teacher_model=dummy_t, quant_mode="2bit_lloyd", residual_mode="none", num_classes=4,
    )
    sk_mix = extract_imagenet_logit_baseline(
        data_dir, work_dir, codec="mixed_bit", target_total_bytes=1200, crop_mode="center_1view",
        batch_size=8, num_workers=0, img_size=32, num_classes=4, teacher_model=dummy_t,
    )
    sk_sp = extract_imagenet_logit_baseline(
        data_dir, work_dir, codec="sparse_topk", top_m=2, crop_mode="center_1view",
        batch_size=8, num_workers=0, img_size=32, num_classes=4, teacher_model=dummy_t,
    )
    sp_blob = torch.load(sk_sp, map_location="cpu", weights_only=False)
    assert torch.allclose(
        _unpack_batch_sparse_logits(sp_blob["pack"], b_idx, device=torch.device("cpu")),
        unpack_sparse_topk(sp_blob["pack"])[b_idx],
        atol=1e-5,
    )

    # The repaired cache adds the mean error of the images with the same stored top class, to INT8 precision
    sk_fix = extract_imagenet_logit_baseline(
        data_dir, work_dir, codec="sparse_topk", top_m=2, crop_mode="center_1view",
        batch_size=8, num_workers=0, img_size=32, num_classes=4, teacher_model=dummy_t, repaired=True,
    )
    fix_blob = torch.load(sk_fix, map_location="cpu", weights_only=False)
    assert sk_fix != sk_sp and torch.equal(fix_blob["pack"]["indices"], sp_blob["pack"]["indices"])
    assert fix_blob["payload_bytes"] - sp_blob["payload_bytes"] == compute_pack_bytes(fix_blob["pack"]["class_logits"])
    ds_all = IndexedImageFolder(str(synthetic_imagenet_dir / "train"), transform=_eval_transform(32))
    every = torch.arange(len(ds_all))
    with torch.no_grad():
        exact = dummy_t(torch.stack([ds_all[i][0] for i in range(len(ds_all))]))
    stored = _unpack_batch_sparse_logits(sp_blob["pack"], every, device=torch.device("cpu"))
    fixed = _unpack_batch_sparse_logits(fix_blob["pack"], every, device=torch.device("cpu"))
    top = sp_blob["pack"]["indices"][:, 0].long()
    want = stored + torch.stack([(exact - stored)[top == c].mean(0) if (top == c).any() else torch.zeros(4) for c in range(4)])[top]
    assert torch.allclose(fixed, want, atol=float((want - stored).abs().max()) / 127 + 1e-2)  # features are cached in FP16
    assert (fixed - exact).pow(2).mean() < (stored - exact).pow(2).mean()

    common = dict(data_dir=data_dir, work_dir=work_dir, epochs=1, batch_size=8, num_workers=0, num_classes=4, img_size=32, seed=42)
    for m, skp in (
        ("dual_2bit_global", sk_glob),
        ("residual_readout_zkd", sk_res),
        ("residual_unified_zkd", sk_res),
        ("mixed_bit_logits", sk_mix),
        ("sparse_topk_logits", sk_sp),
        ("sparse_topk_repaired_logits", sk_fix),
    ):
        s = train_imagenet_student(method=m, sketch_path=skp, run_tag=f"t_{m}", **common)
        assert s["completed"] is True and s["payload_bytes"] > 0

    # 4. Exact full-ImageNet byte estimate check (Astra #5 Sec. C7 exact formula!)
    est_mb = _estimated_full_imagenet_sketch_mb(124, "multiview_5avg", 1, quant_mode="2bit_lloyd", residual_mode="class_residual", residual_fallback="argmax")
    assert 38.0 < est_mb < 38.6, f"Unexpected ImageNet 2-bit residual+fallback MiB: {est_mb}"
    est_fkd4_r60 = _estimated_full_imagenet_sketch_mb(60, "fkd_kcrop", 4, quant_mode="2bit_lloyd", residual_mode="class_residual", residual_fallback="argmax")
    assert 73.5 < est_fkd4_r60 < 74.5, f"Unexpected ImageNet 4-crop r=60 MiB: {est_fkd4_r60}"
    est_fkd2_r124 = _estimated_full_imagenet_sketch_mb(124, "fkd_kcrop", 2, quant_mode="2bit_lloyd", residual_mode="class_residual", residual_fallback="argmax")
    assert 76.0 < est_fkd2_r124 < 76.6, f"Unexpected ImageNet 2-crop r=124 MiB: {est_fkd2_r124}"
    est_glob_ro = _estimated_full_imagenet_sketch_mb(124, "multiview_5avg", 1, quant_mode="2bit_lloyd", residual_mode="none", save_classifier_readout=True)
    est_glob_noro = _estimated_full_imagenet_sketch_mb(124, "multiview_5avg", 1, quant_mode="2bit_lloyd", residual_mode="none", save_classifier_readout=False)
    assert est_glob_ro > est_glob_noro

    # 5. Multi-worker persistent FKD crop rotation & exact resume parity (fixes C4!)
    from scripts.run_imagenet_colab import (
        FKDCropTrainImageFolder,
        _EpochFKDSampler,
        _make_loader,
        _resolve_or_extract_artifact,
        run_heldout_pilot,
    )

    fkd_ds = FKDCropTrainImageFolder(os.path.join(data_dir, "train"), num_crops=4, crop_seed=2026, size=32)
    # Test frozen-dataset-epoch (exact persistent-worker invariant!): NEVER call fkd_ds.set_epoch()!
    gen1 = torch.Generator()
    samp1 = _EpochFKDSampler(len(fkd_ds), num_crops=4, crop_seed=2026, shuffle=True, generator=gen1)
    loader_mw = _make_loader(fkd_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=False, sampler=samp1)
    ep_crops: dict[int, dict[int, int]] = {}
    for ep in (1, 2, 3):
        gen1.manual_seed(42 * 100003 + ep)
        samp1.set_epoch(ep)
        ep_crops[ep] = {}
        for _, _, b_i, b_k in loader_mw:
            for ii, kk in zip(b_i.tolist(), b_k.tolist()):
                ep_crops[ep][ii] = kk
    # Crops MUST rotate across epochs even when dataset.epoch remains frozen at 0!
    assert ep_crops[1] != ep_crops[2] and ep_crops[2] != ep_crops[3]
    # Fresh resumed loader starting directly at epoch 3 MUST match uninterrupted epoch 3 bit-for-bit!
    gen2 = torch.Generator().manual_seed(42 * 100003 + 3)
    samp2 = _EpochFKDSampler(len(fkd_ds), num_crops=4, crop_seed=2026, shuffle=True, generator=gen2)
    samp2.set_epoch(3)
    loader_resumed = _make_loader(fkd_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=False, sampler=samp2)
    ep3_resumed = {}
    for _, _, b_i, b_k in loader_resumed:
        for ii, kk in zip(b_i.tolist(), b_k.tolist()):
            ep3_resumed[ii] = kk
    assert ep3_resumed == ep_crops[3], "Resumed FKD crop assignments drifted!"

    # 6. Unified artifact resolver + 4-phase ICML pilot smoke test (fixes C2 & C3!)
    for m_res in ("dual_2bit_global", "residual_readout_zkd", "residual_unified_dkd", "mixed_bit_logits", "sparse_topk_logits"):
        p_art = _resolve_or_extract_artifact(
            method=m_res, data_dir=data_dir, work_dir=work_dir, r=16, crop_mode="center_1view",
            num_crops=1, residual_mode="class_residual", residual_fallback="argmax", top_m=2,
            target_total_bytes=1200, batch_size=8, num_workers=0, seed=42, img_size=32,
            num_classes=4, teacher_model=dummy_t,
        )
        assert p_art is not None and os.path.exists(p_art)

    locked4 = run_heldout_pilot(
        data_dir=data_dir, work_dir=os.path.join(work_dir, "pilot4"), pilot_classes=4,
        pilot_max_per_class=6, pilot_epochs=1, batch_size=4, num_workers=0, num_crops=2,
        max_sketch_mb=80.0, seed=42, img_size=32, teacher_model=dummy_t, pilot_mode="icml_4phase", r_2bit=16,
    )
    assert locked4["locked_from_pilot"] is True and locked4["pilot_mode"] == "icml_4phase"
    assert set(locked4["results"].keys()) >= {
        "ce_std", "codec_glob_ro", "codec_post_ro", "codec_pre_ro", "codec_pre_fb_minkl",
        "cons_unified", "comp_mixed", "comp_sparse",
    }
    assert locked4["residual_pca_mode"] in ("post_pca", "pre_pca")


def test_imagenet_prepca_streaming_mixed_bit_and_incomplete_pilot_no_lock(synthetic_imagenet_dir, tmp_path):
    """Regression tests for Astra #7 P0s: Pre-PCA + min_kl, streaming mixed-bit parity, and incomplete pilot locking."""
    import torchvision
    from ctq_kd.core import compute_pack_bytes, pack_mixed_bit_residual, unpack_mixed_bit_residual
    from scripts.run_imagenet_colab import (
        _estimated_full_imagenet_sketch_mb,
        _pack_mixed_bit_residual_streaming,
        _prepare_mixed_bit_runtime,
        _unpack_batch_mixed_bit_logits,
        extract_imagenet_sketches,
        run_heldout_pilot,
        train_imagenet_student,
    )

    # 1. Exact Pre-PCA ImageNet-1K byte estimates stay under 40 MiB (1-view) and 80 MiB (2-4 crops)
    est_pre_1v = _estimated_full_imagenet_sketch_mb(
        124, "multiview_5avg", 1, quant_mode="2bit_lloyd", residual_mode="class_residual",
        residual_fallback="min_kl", save_classifier_readout=True, residual_pca_mode="pre_pca",
    )
    est_pre_4c = _estimated_full_imagenet_sketch_mb(
        60, "fkd_kcrop", 4, quant_mode="2bit_lloyd", residual_mode="class_residual",
        residual_fallback="min_kl", save_classifier_readout=True, residual_pca_mode="pre_pca",
    )
    assert 39.2 < est_pre_1v < 40.5, f"Unexpected Pre-PCA 1-view MiB: {est_pre_1v}"
    assert 75.0 < est_pre_4c < 76.5, f"Unexpected Pre-PCA 4-crop r=60 MiB: {est_pre_4c}"

    # 2. Streaming mixed-bit residual encoder parity vs dense core encoder across non-byte-aligned bit widths
    torch.manual_seed(17)
    n_rows, k_cls = 257, 16
    y = torch.arange(n_rows) % k_cls
    centers = torch.randn(k_cls, k_cls) * 3.0
    logits_fp16 = (centers[y] + 0.4 * torch.randn(n_rows, k_cls)).half()
    budget = 2800
    pk_stream = _pack_mixed_bit_residual_streaming(logits_fp16, y, target_total_bytes=budget, num_classes=k_cls, chunk_n=64)
    pk_dense = pack_mixed_bit_residual(logits_fp16.float(), y, target_total_bytes=budget, num_classes=k_cls)
    assert compute_pack_bytes(pk_stream) <= budget
    rt = _prepare_mixed_bit_runtime(pk_stream, device=torch.device("cpu"))
    idx_all = torch.arange(n_rows)
    dec_batch = _unpack_batch_mixed_bit_logits(rt, idx_all, y, device=torch.device("cpu"))
    dec_full_stream = unpack_mixed_bit_residual(pk_stream, labels=y)
    dec_full_dense = unpack_mixed_bit_residual(pk_dense, labels=y)
    assert torch.allclose(dec_batch, dec_full_stream, atol=1e-5)
    # Streaming vs dense should have nearly identical MSE (within floating-point tie tolerance)
    mse_s = (logits_fp16.float() - logits_fp16.float().mean(1, keepdim=True) - dec_full_stream).pow(2).mean().item()
    mse_d = (logits_fp16.float() - logits_fp16.float().mean(1, keepdim=True) - dec_full_dense).pow(2).mean().item()
    assert abs(mse_s - mse_d) < 0.05

    # 3. Pre-PCA + min_kl end-to-end extraction & unified/readout training on tiny dataset
    data_dir = str(synthetic_imagenet_dir)
    work_dir = str(tmp_path / "work")
    dummy_t = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    sk_pre = extract_imagenet_sketches(
        data_dir, work_dir, r=12, crop_mode="fkd_kcrop", num_crops=2, batch_size=8, num_workers=0,
        seed=42, tag="pre_test", img_size=32, teacher_model=dummy_t, quant_mode="2bit_lloyd",
        residual_mode="class_residual", residual_pca_mode="pre_pca", residual_fallback="min_kl",
        save_classifier_readout=True, num_classes=4,
    )
    res_u = train_imagenet_student(
        data_dir, work_dir, sketch_path=sk_pre, method="residual_unified_zkd",
        crop_mode="fkd_kcrop", num_crops=2, epochs=1, batch_size=8, num_workers=0,
        seed=42, img_size=32, num_classes=4, run_tag="pre_uni_smoke",
    )
    assert res_u["completed"] is True and res_u["epochs_completed"] == 1

    # 4. Incomplete 4-phase pilot (max_hours=0.0) MUST NOT write locked_imagenet_config.json!
    pilot_inc_dir = str(tmp_path / "pilot_inc")
    out_inc = run_heldout_pilot(
        data_dir=data_dir, work_dir=pilot_inc_dir, pilot_classes=4, pilot_max_per_class=6,
        pilot_epochs=2, batch_size=4, num_workers=0, num_crops=2, max_sketch_mb=80.0,
        seed=42, max_hours=0.0, img_size=32, teacher_model=dummy_t, pilot_mode="icml_4phase", r_2bit=12,
    )
    assert out_inc["locked_from_pilot"] is False
    assert not os.path.exists(os.path.join(pilot_inc_dir, "locked_imagenet_config.json"))


def test_reference_implementation_prepca_and_minkl_parity():
    """Verify standalone ctq_reference.py matches core for Post-PCA & Pre-PCA + min_kl."""
    from ctq_kd.core import build_csd_artifacts, reconstruct_l3_sketches
    from ctq_reference import extract_class_residual_sketches, unpack_sketches

    torch.manual_seed(7)
    n, d, k, r = 96, 32, 12, 8
    y = torch.arange(n) % k
    centers = torch.randn(k, d) * 2.5
    feats = centers[y] + 0.4 * torch.randn(n, d)
    w_cls = torch.randn(k, d)
    logits = feats @ w_cls.T + 0.1 * torch.randn(1, k)
    fit_idx = torch.arange(n)

    for pca_mode in ("post_pca", "pre_pca"):
        ref_tbl = extract_class_residual_sketches(
            feats, y, w_cls, logits, r=r, num_classes=k, seed=0,
            use_1bit_fallback=True, fallback_mode="min_kl",
            residual_pca_mode=pca_mode, fit_indices=fit_idx,
        )
        h_ref, lg_ref = unpack_sketches(ref_tbl, fit_idx, torch.device("cpu"), labels=y)

        art = build_csd_artifacts(
            {"l2": feats, "l3": feats, "logits": logits, "labels": y, "classifier_weight": w_cls},
            r=r, num_classes=k, quant="2bit_lloyd", orthogonal=True, center=True, seed=0,
            use_pca_rand_orth=True, train_indices=fit_idx, feat_norm_mode="center_std",
            residual_mode="class_residual", residual_pca_mode=pca_mode,
            residual_fallback="min_kl", save_classifier_readout=True,
        )
        h_core, lg_core = reconstruct_l3_sketches(art["sample_jl_artifacts"], labels=y, device="cpu")
        assert h_ref.shape == h_core.shape
        assert lg_ref.shape == lg_core.shape
        assert torch.allclose(h_ref, h_core, atol=1e-4), f"Feature mismatch in {pca_mode}"
        assert torch.allclose(lg_ref, lg_core, atol=1e-4), f"Logit mismatch in {pca_mode}"
        assert ref_tbl.nbytes > 0


def test_two_basis_router_ctq_diagnostics_and_equal_budget_arms(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Verify Two-Basis 1-Bit Router, CTQ prospective IN1-IN6 diagnostics, and equal-budget 75 MiB arms."""
    from scripts.run_imagenet_colab import (
        EQUAL_BUDGET_75MB_ARMS,
        _estimated_full_imagenet_sketch_mb,
        compute_ctq_imagenet_diagnostics,
    )

    # 1. All 3 equal-budget ~75 MiB arms must fit strictly under the 80 MiB cap (below 83.15 MB R34 weights)
    for arm_name, arm in EQUAL_BUDGET_75MB_ARMS.items():
        mb = _estimated_full_imagenet_sketch_mb(
            r=arm["r"], crop_mode=arm["crop_mode"], num_crops=arm["num_crops"],
            quant_mode="2bit_lloyd", residual_mode="class_residual",
            residual_pca_mode="pre_pca", residual_fallback="min_kl",
            save_classifier_readout=True,
        )
        assert 74.0 <= mb <= 79.0, f"Equal-budget arm {arm_name} has unexpected size {mb:.2f} MiB"

    # 2. Two-Basis 1-bit router artifacts present & exact byte parity in Pre-PCA + min_kl
    dummy_t = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    sk_path = extract_imagenet_sketches(
        str(synthetic_imagenet_dir), str(tmp_path / "tb_work"), r=12, crop_mode="center_1view",
        num_crops=1, batch_size=8, num_workers=0, seed=42, tag="tb", img_size=32,
        teacher_model=dummy_t, quant_mode="2bit_lloyd", residual_mode="class_residual",
        residual_pca_mode="pre_pca", residual_fallback="min_kl",
        save_classifier_readout=True, num_classes=4,
    )
    sk = torch.load(sk_path, map_location="cpu", weights_only=False)
    assert "pre_pca_global_basis" in sk
    assert "W_proj_global" in sk["classifier_readout"]
    assert sk["pre_pca_global_basis"].shape == (512, 12)

    # 3. Prospective IN1-IN6 diagnostics (exact Pre-PCA theorem + 0 routing violations)
    torch.manual_seed(11)
    n_tr, n_va, d, k = 160, 48, 32, 8
    y_tr = torch.arange(n_tr) % k
    y_va = torch.arange(n_va) % k
    centers = torch.randn(k, d) * 3.0
    f_tr = centers[y_tr] + 0.5 * torch.randn(n_tr, d)
    f_va = centers[y_va] + 0.8 * torch.randn(n_va, d)
    w_t = torch.randn(k, d)
    b_t = torch.randn(k)
    diag = compute_ctq_imagenet_diagnostics(
        f_tr, y_tr, w_t, b_t, feats_va=f_va, labels_va=y_va, r_values=(4, 8, 16), seed=42, n_rotations=2,
    )
    assert diag["in3_two_basis_routing"]["eval_split"] == "val"
    assert diag["in3_two_basis_routing"]["violations_vs_global"] == 0
    assert diag["in3_two_basis_routing"]["violations_vs_pre_pca"] == 0
    for rk in ("r4", "r8", "r16"):
        row = diag["in1_in2_in6_per_r"][rk]
        assert row["prepca_thm_abs_err"] < 1e-6
        assert row["zkl_pre_pca"] <= row["zkl_global"]
    assert len(diag["in5_spectral_rd_32B"]) >= 3


def test_exception_index_roundtrip_and_repair(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Exception-coded states survive packing, repair corrupted labels, and decode in 2D and 3D tables."""
    from scripts.run_imagenet_colab import (
        _estimated_full_imagenet_sketch_mb,
        _nearest_centroid_states,
        _pack_exception_index,
        _unpack_batch_2bit_and_readout,
        _unpack_exception_index,
        compute_ctq_imagenet_diagnostics,
    )

    torch.manual_seed(3)
    k, d, n = 13, 24, 1300
    y = torch.arange(n) % k
    x = 4.0 * F.normalize(torch.randn(k, d), dim=1)[y] + 0.2 * torch.randn(n, d)
    y_bad = y.clone()
    y_bad[:260] = (y_bad[:260] + torch.randint(1, k, (260,))) % k
    state = _nearest_centroid_states(lambda a, b: x[a:b], y_bad, k, d, chunk_n=200)
    assert torch.equal(state, y)
    ov = _unpack_exception_index(_pack_exception_index(state, y_bad, k), n, k).long()
    assert torch.equal(torch.where(ov >= 0, ov, y_bad), state)
    assert torch.equal(ov >= 0, y_bad != y)

    diag = compute_ctq_imagenet_diagnostics(x, y_bad, torch.randn(k, d), torch.randn(k), r_values=(4, 8), seed=0, n_rotations=1)
    row = diag["training_rows_state_comparison"]
    assert row["exception_rate"] == 0.2
    assert row["zkl"]["exception"] < 0.5 * row["zkl"]["two_basis_min_kl"] < row["zkl"]["label"]

    teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    for crop_mode, crops in (("center_1view", 1), ("fkd_kcrop", 2)):
        path = extract_imagenet_sketches(
            str(synthetic_imagenet_dir), str(tmp_path / crop_mode), r=12, crop_mode=crop_mode, num_crops=crops,
            batch_size=8, num_workers=0, seed=42, tag="exc", img_size=32, teacher_model=teacher, quant_mode="2bit_lloyd",
            residual_mode="class_residual", residual_pca_mode="pre_pca", residual_fallback="exception",
            save_classifier_readout=True, num_classes=4,
        )
        sk = torch.load(path, map_location="cpu", weights_only=False)
        assert "fallback_bits" not in sk and "pre_pca_global_basis" not in sk
        n_rows = sk["packed_bits"][..., 0].numel()
        n_exc = int((_unpack_exception_index(sk, n_rows, 4) >= 0).sum())
        assert sk["exception_flags"].numel() == (n_rows + 7) // 8
        assert sk["exception_states"].numel() == (2 * n_exc + 7) // 8

        # A flagged row must decode with the stored state, whatever label the loader supplies.
        ro = sk["classifier_readout"]
        rt = {
            "packed_bits": sk["packed_bits"], "r": 12, "sigma": float(sk["sigma"]), "lloyd_lut": torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104]),
            "centroids": dequantize_fingerprints(sk["class_centroids"]), "pre_pca_basis": sk["pre_pca_basis"].float(),
            "W_proj": dequantize_fingerprints(ro["W_proj"]), "class_logits_res": dequantize_fingerprints(ro["class_logits_res"]),
            "mean_logits": ro["mean_logits"].float().unsqueeze(0), "state_override": torch.full((n_rows,), 2, dtype=torch.int16),
        }
        crop_k = torch.tensor([0, crops - 1]) if crops > 1 else None
        idx = torch.tensor([0, 1])
        h_a, z_a = _unpack_batch_2bit_and_readout(rt, idx, torch.tensor([0, 1]), torch.device("cpu"), crop_k=crop_k)
        rt["state_override"] = None
        h_b, z_b = _unpack_batch_2bit_and_readout(rt, idx, torch.tensor([2, 2]), torch.device("cpu"), crop_k=crop_k)
        assert torch.equal(h_a, h_b) and torch.equal(z_a, z_b)

    mb = _estimated_full_imagenet_sketch_mb(
        124, "multiview_5avg", 1, "2bit_lloyd", "class_residual", "exception", True, residual_pca_mode="pre_pca", exception_rate=0.3,
    )
    assert 39.5 < mb < 41.0


def test_label_value_rises_when_codebook_is_smaller_than_class_count() -> None:
    """On clustered data the label is worth about one codeword when k >= K and more when k < K."""
    from scripts.run_imagenet_colab import compute_label_value_by_codebook

    torch.manual_seed(0)
    n, k, d = 9000, 64, 24
    y = torch.arange(n) % k
    x = 3.0 * F.normalize(torch.randn(k, d), dim=1)[y] + 0.15 * torch.randn(n, d)
    out = compute_label_value_by_codebook(x, y, k, codebook_sizes=(16, 256))
    val = {r["k"]: r["median_value"] for r in out["by_codebook"]}
    assert out["n_fit"] == 6000 and out["n_eval"] == 3000
    assert val[256] <= 8
    assert val[16] is None or val[16] > val[256]


def test_vq_logit_targets_extract_decode_and_train(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Residual-VQ and class-mean targets: exact row bytes, useful reconstruction, all crop modes, one epoch."""
    from scripts.run_imagenet_colab import (
        IndexedImageFolder, _eval_transform, _prepare_vq_logit_runtime, _resolve_or_extract_artifact, _unpack_batch_vq_logits,
    )

    cpu = torch.device("cpu")
    teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    ds = IndexedImageFolder(str(synthetic_imagenet_dir / "train"), transform=_eval_transform(32))
    imgs = torch.stack([ds[i][0] for i in range(len(ds))])
    y = torch.tensor([ds[i][1] for i in range(len(ds))])
    with torch.no_grad():
        true = teacher(imgs)
    idx = torch.arange(len(ds))
    err = {}
    for method in ("class_mean_logits", "rvq_logits", "rvq_class_logits", "rvq_wide_logits", "alloc_logits", "alloc_repaired_logits"):
        common = dict(method=method, data_dir=str(synthetic_imagenet_dir), work_dir=str(tmp_path), r=16, num_crops=2,
                      batch_size=8, num_workers=0, img_size=32, num_classes=4, teacher_model=teacher)
        path = _resolve_or_extract_artifact(crop_mode="center_1view", **common)
        sk = torch.load(path, map_location="cpu", weights_only=False)
        dec = _unpack_batch_vq_logits(_prepare_vq_logit_runtime(sk["pack"], cpu), idx, y, cpu)
        assert dec.shape == true.shape and not dec.requires_grad
        err[method] = float((dec - true).pow(2).mean())
        if method == "class_mean_logits":
            assert "codes" not in sk["pack"]
        else:
            assert sk["pack"]["codes"].shape == (len(ds), 4) and sk["pack"]["codes"].dtype == torch.uint8
        fkd = _resolve_or_extract_artifact(crop_mode="fkd_kcrop", **common)
        s = train_imagenet_student(
            data_dir=str(synthetic_imagenet_dir), work_dir=str(tmp_path), sketch_path=fkd, method=method, epochs=1, batch_size=8,
            num_workers=0, num_classes=4, img_size=32, seed=42, run_tag=f"t_{method}",
        )
        assert s["completed"] is True
    assert err["rvq_logits"] < 0.2 * err["class_mean_logits"]
    assert err["rvq_class_logits"] < 0.2 * err["class_mean_logits"]


def test_stage_indices_pack_into_whole_bytes() -> None:
    from scripts.run_imagenet_colab import _pack_stage_indices, _unpack_stage_indices, _wide_stage_bits

    assert _wide_stage_bits(4, 1000) == [10, 8, 8, 6] and _wide_stage_bits(4, 100) == [8, 8, 8, 8]
    bits = _wide_stage_bits(4, 1000)
    g = torch.Generator().manual_seed(0)
    idx = torch.stack([torch.randint(1 << b, (500,), generator=g) for b in bits], 1)
    idx[0], idx[1] = 0, torch.tensor([(1 << b) - 1 for b in bits])
    packed = _pack_stage_indices(idx, bits)
    assert packed.shape == (500, 4) and packed.dtype == torch.uint8
    assert torch.equal(_unpack_stage_indices(packed, bits), idx)


def test_allocated_byte_code_holds_whole_coordinates() -> None:
    from scripts.run_imagenet_colab import _allocated_byte_code

    for decay in (0.5, 0.9, 0.99):
        groups = _allocated_byte_code(decay ** torch.arange(60.0), 4)
        assert len(groups) == 4 and all(sum(b for _, b, _, _ in g) == 8 for g in groups)
        coords = [i for g in groups for i, *_ in g]
        assert len(coords) == len(set(coords))


def test_shared_error_diagnostic_on_clustered_features() -> None:
    """The bound holds, a codebook with a word per class has little shared error, and the repair removes it."""
    from scripts.run_imagenet_colab import compute_shared_error_by_code

    g = torch.Generator().manual_seed(0)
    n, k, d = 12000, 300, 64
    y = torch.arange(n) % k
    f = 3.0 * F.normalize(torch.randn(k, d, generator=g), dim=1)[y] + 0.1 * torch.randn(n, d, generator=g)
    out = compute_shared_error_by_code(f, y, torch.randn(k, d, generator=g), torch.zeros(k))
    c = out["codes"]
    assert out["bound_violations"] == 0 and out["num_classes_present"] == k
    assert c["vq_wide_s1"]["bits"] == 9 and c["vq_wide_s1"]["shared"] < 0.7 * c["vq256_s1"]["shared"]
    assert c["scalar_r16"]["shared"] > 5 * c["vq_wide_s4"]["shared"]
    for z in ("scalar_r16", "alloc_32bit"):
        assert out["zkl"][z]["repaired"]["zkl_shared"] < 0.1 * out["zkl"][z]["stored"]["zkl_shared"]
    top = {k: v["zkl"] for k, v in out["zkl"]["top5"].items()}
    assert set(out["zkl"]["top10"]) == set(top) == {"stored", "repaired", "repaired_by_stored_top1", "one_correction"}
    # Random output weights almost never name the label, so here the label is the better group.
    assert top["repaired"] < top["repaired_by_stored_top1"] < 0.7 * top["one_correction"]
    trained = compute_shared_error_by_code(f[:4000], y[:4000], 8 * F.normalize(f[:k], dim=1), torch.zeros(k))["zkl"]["top5"]
    assert trained["repaired_by_stored_top1"]["zkl"] < 1.01 * trained["repaired"]["zkl"] < 0.1 * trained["one_correction"]["zkl"]


def test_wide_first_codebook_decodes_with_the_right_word_offsets() -> None:
    from scripts.run_imagenet_colab import _pack_stage_indices, _prepare_vq_logit_runtime, _unpack_batch_vq_logits
    from ctq_kd.core import quantize_fingerprints

    bits, g, cpu = [10, 8, 8, 6], torch.Generator().manual_seed(0), torch.device("cpu")
    words = torch.randn(sum(1 << b for b in bits), 7, generator=g)
    idx = torch.stack([torch.randint(1 << b, (40,), generator=g) for b in bits], 1)
    pack = {"codes": _pack_stage_indices(idx, bits), "word_logits": quantize_fingerprints(words, mode="int8"), "mean_logits": torch.zeros(7),
            "stage_bits": torch.tensor(bits, dtype=torch.uint8), "num_crops": 1}
    dec = _unpack_batch_vq_logits(_prepare_vq_logit_runtime(pack, cpu), torch.arange(40), torch.zeros(40), cpu)
    first = torch.tensor([0, 1024, 1280, 1536])
    assert torch.allclose(dec, words[idx + first].sum(1), atol=0.1)


def test_exact_and_added_error_targets_share_one_teacher_pass(synthetic_imagenet_dir: Path, tmp_path: Path, monkeypatch) -> None:
    """Exact logits decode to the teacher's, the two added errors match in Z-KL, and the teacher runs once for all tables."""
    import scripts.run_imagenet_colab as im
    from ctq_kd.core import logit_standardize

    torch.manual_seed(5)
    cpu, teacher = torch.device("cpu"), torchvision.models.resnet34(weights=None, num_classes=4).eval()
    ds = im.IndexedImageFolder(str(synthetic_imagenet_dir / "train"), transform=im._eval_transform(32))
    with torch.no_grad():
        true = teacher(torch.stack([ds[i][0] for i in range(len(ds))]))
    y, idx = torch.tensor([ds[i][1] for i in range(len(ds))]), torch.arange(len(ds))
    calls = []
    monkeypatch.setattr(im, "_extract_penultimate", lambda m, x, f=im._extract_penultimate: (calls.append(m is teacher), f(m, x))[1])
    common = dict(data_dir=str(synthetic_imagenet_dir), work_dir=str(tmp_path), r=16, crop_mode="center_1view", num_crops=2, batch_size=8, num_workers=0, img_size=32, num_classes=4, teacher_model=teacher)
    path = {m: im._resolve_or_extract_artifact(method=m, **common) for m in ("exact_logits", "alloc_logits", "shared_error_logits", "random_sign_logits")}
    path |= {m: im._resolve_or_extract_artifact(method=m, top_m=2, **common) for m in ("sparse_topk_logits", "sparse_topk_repaired_logits")}
    assert sum(calls) == -(-len(ds) // 8)
    sk = {m: torch.load(p, map_location="cpu", weights_only=False) for m, p in path.items()}
    dec = {m: im._unpack_batch_exact_logits(im._prepare_exact_logit_runtime(sk[m], cpu), idx, y, cpu) for m in im.EXACT_LOGIT_METHODS}
    assert torch.allclose(dec["exact_logits"], true, atol=2e-2)
    z = logit_standardize(true)
    stored = logit_standardize(im._unpack_batch_vq_logits(im._prepare_vq_logit_runtime(sk["alloc_logits"]["pack"], cpu), idx, y, cpu))
    mean = torch.stack([(stored - z)[y == c].mean(0) for c in range(4)])
    assert torch.allclose(dec["shared_error_logits"], z + mean[y], atol=5e-2)
    signs = sk["random_sign_logits"]["signs"]
    assert all(abs(int(signs[y == c].sum())) <= 1 for c in range(4)) and set(signs.tolist()) == {-1, 1}
    st = sk["random_sign_logits"]["stats"]
    assert abs(st["zkl"] / st["zkl_same_sign"] - 1) < 0.02
    errors = im.check_stored_tables(str(tmp_path))
    assert len(errors) == 5 and errors[os.path.basename(path["sparse_topk_repaired_logits"])]["zkl"] < errors[os.path.basename(path["sparse_topk_logits"])]["zkl"]
    for m in im.EXACT_LOGIT_METHODS:
        s = im.train_imagenet_student(
            data_dir=str(synthetic_imagenet_dir), work_dir=str(tmp_path), sketch_path=path[m], method=m, epochs=1, batch_size=8,
            num_workers=0, num_classes=4, img_size=32, seed=42, run_tag=f"t_{m}",
        )
        assert s["completed"] is True
    multi = {**common, "crop_mode": "fkd_kcrop"}
    fc = torch.load(im._resolve_or_extract_artifact(method="exact_logits", **multi), map_location="cpu", weights_only=False)
    p = im._resolve_or_extract_artifact(method="shared_error_logits", **multi)
    rt = im._prepare_exact_logit_runtime(torch.load(p, map_location="cpu", weights_only=False), cpu)
    for k in range(2):
        gap = im._unpack_batch_exact_logits(rt, idx, y, cpu, torch.full_like(idx, k)) - logit_standardize(fc["feats"][idx * 2 + k].float() @ fc["W"].T + fc["bias"])
        assert torch.allclose(gap, rt["class_error"][y], atol=1e-4)
    s = im.train_imagenet_student(
        data_dir=str(synthetic_imagenet_dir), work_dir=str(tmp_path), sketch_path=p, method="shared_error_logits", epochs=1, batch_size=8,
        num_workers=0, num_classes=4, img_size=32, seed=42, run_tag="t_shared_fkd",
    )
    assert s["completed"] is True and s["num_crops"] == 2
    other = torchvision.models.resnet34(weights=None, num_classes=4).eval()
    with pytest.raises(RuntimeError, match="another teacher"):
        im._resolve_or_extract_artifact(method="exact_logits", **{**common, "teacher_model": other})
    with pytest.raises(ValueError, match="at most 7 bytes"):
        im._resolve_or_extract_artifact(method="rvq_wide_logits", **{**common, "r": 124, "num_classes": 1000})


def test_command_line_names_runs_and_stops_at_the_session_deadline(tmp_path: Path, monkeypatch) -> None:
    import sys
    import time

    import scripts.run_imagenet_colab as im

    seen: list[dict] = []
    monkeypatch.setattr(im, "_preflight_check", lambda *a: None)
    monkeypatch.setattr(im, "_resolve_or_extract_artifact", lambda method, **k: None if method == "baseline" else (time.sleep(0.2), "table.pt")[1])
    monkeypatch.setattr(im, "train_imagenet_student", lambda *a, **k: (seen.append(k), {"completed": k["max_hours"] is None or k["max_hours"] > 0.5})[1])

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["x", "--data-dir", "d", "--work-dir", str(tmp_path), *args])
        try:
            im.main()
        except SystemExit as e:
            return int(e.code) if isinstance(e.code, int) else -1
        return 0

    monkeypatch.delenv("CTQ_DEADLINE", raising=False)
    assert run("--stage", "both", "--method", "baseline", "--crop-mode", "center_1view", "--epochs", "1") == 0
    assert run("--stage", "both", "--method", "baseline", "--crop-mode", "center_1view") == 0
    assert run("--stage", "both", "--method", "sparse_topk_logits", "--sparse-top-m", "5", "--crop-mode", "center_1view", "--max-hours", "11") == 0
    tags = [k["run_tag"] for k in seen]
    assert tags == ["baseline_center_1view_ep1_s42", "baseline_center_1view_ep100_s42", "sparse_topk_logits_center_1view_k5_ep100_s42"]
    assert seen[-1]["max_hours"] < 11 - 0.2 / 3600  # extraction counts against the budget
    monkeypatch.setenv("CTQ_DEADLINE", str(time.time() + 900))
    assert run("--stage", "both", "--method", "baseline", "--max-hours", "11") == 3 and seen[-1]["max_hours"] < 0.26
    n = len(seen)
    monkeypatch.setenv("CTQ_DEADLINE", str(time.time() - 1))
    assert run("--stage", "both", "--method", "baseline") == 3 and len(seen) == n
    monkeypatch.delenv("CTQ_DEADLINE")
    assert run("--stage", "both", "--method", "alloc_logits", "--kd-temp", "4") == -1
