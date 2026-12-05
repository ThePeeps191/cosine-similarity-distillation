"""Unit tests verifying all cloud-GPU ImageNet-1K & CIFAR port-check code paths locally on CPU.

Uses tiny synthetic ImageFolder datasets (32x32 PNGs) and unpretrained ResNet-34/18
models so every single stage (crop parity, bit-packing, offline diagnostics, all 3
extraction modes, all 5 training methods including sp_online, atomic resume, held-out
pilot splitting, GPU profiler, and CIFAR CUDA port-check specs) runs in seconds with
zero network access before spending cloud GPU credits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torchvision

from scripts.run_cifar_cuda_port_check import (
    MAC_MPS_TABLE2_REF,
    PRESETS,
    _configure_precision,
    get_table2_specs,
)
from scripts.run_imagenet_colab import (
    FKDCropTrainImageFolder,
    MultiViewExtractImageFolder,
    PRIORITY_SUITE_ORDER,
    _pack_1bit_signs,
    _unpack_batch_signs,
    apply_deterministic_rrc,
    build_heldout_pilot_split,
    compute_teacher_diagnostics_from_features,
    extract_imagenet_sketches,
    profile_gpu_efficiency,
    train_imagenet_student,
)
from simhash_csd.config import Config


@pytest.fixture(scope="module")
def synthetic_imagenet_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("synth_imagenet")
    rng = np.random.RandomState(123)
    for split, n_per_cls in (("train", 6), ("val", 2)):
        for c in range(4):
            cdir = root / split / f"n000{c}"
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_cls):
                # Vary aspect ratios to exercise RandomResizedCrop edge cases
                h = 40 + (i % 3) * 12
                w = 44 + ((i + c) % 3) * 10
                arr = rng.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(arr).save(cdir / f"img_{i:02d}.png")
    return root


def test_deterministic_rrc_exact_crop_parity(synthetic_imagenet_dir: Path) -> None:
    """FKD K-crop extraction and training must see pixel-identical crops with zero coord bytes."""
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
    """Bit-packing round-trips exact {-1, +1} signs for both 2D and 3D FKD sketch tables."""
    torch.manual_seed(0)
    # 2D (N, r)
    proj_2d = torch.randn(16, 128)
    expected_2d = torch.where(proj_2d >= 0, 1.0, -1.0)
    packed_2d = _pack_1bit_signs(proj_2d)
    assert packed_2d.shape == (16, 16)
    idx = torch.tensor([0, 3, 7, 15])
    unpacked_2d = _unpack_batch_signs(packed_2d, idx, r=128, device=torch.device("cpu"))
    assert torch.equal(unpacked_2d, expected_2d[idx])

    # 3D (N, K, r)
    proj_3d = torch.randn(10, 4, 64)
    expected_3d = torch.where(proj_3d >= 0, 1.0, -1.0)
    packed_3d = _pack_1bit_signs(proj_3d)
    assert packed_3d.shape == (10, 4, 8)
    idx3 = torch.tensor([1, 4, 9])
    k3 = torch.tensor([0, 2, 3])
    unpacked_3d = _unpack_batch_signs(packed_3d, idx3, r=64, device=torch.device("cpu"), crop_k=k3)
    assert torch.equal(unpacked_3d, expected_3d[idx3, k3])


def test_offline_diagnostics_math() -> None:
    """Zero-training-cost offline teacher diagnostics compute valid Prop. 2 & NC_1 stats."""
    torch.manual_seed(42)
    n_cls, per_cls, dim = 8, 40, 512
    centers = torch.randn(n_cls, dim)
    feats = []
    labels = []
    for c in range(n_cls):
        feats.append(centers[c].unsqueeze(0) + 0.4 * torch.randn(per_cls, dim))
        labels.append(torch.full((per_cls,), c, dtype=torch.long))
    feats_t = torch.cat(feats, dim=0)
    labels_t = torch.cat(labels, dim=0)

    diag = compute_teacher_diagnostics_from_features(
        feats_t, labels_t, r_values=[64, 128], tau_values=[0.10, 0.15], batch_size=64, seed=42, eval_pairs_n=256,
    )
    assert diag["n_samples"] == n_cls * per_cls
    assert diag["feature_dim_C_T"] == 512
    assert diag["geometry"]["nc1_trw_over_trb"] > 0.0
    assert -1.0 <= diag["geometry"]["mu_intra_cos"] <= 1.0
    assert diag["recommended_r"] in (64, 128)
    for rk in ("r64", "r128"):
        st = diag["per_r"][rk]
        assert 0.0 < st["pca_eta_r"] <= 1.01
        assert 0.0 <= st["softmax_weighted"]["tau_0.15"]["softmax_weight_in_prop2_zone"] <= 1.0
        assert st["softmax_weighted"]["tau_0.15"]["ratio_int8_over_1bit_pca"] > 0.0
        assert 0.0 < st["bussgang_subspace_recovery_cos"] <= 1.0


def test_extract_and_train_all_five_methods_with_resume(synthetic_imagenet_dir: Path, tmp_path: Path) -> None:
    """Exercise all 3 crop extraction modes, all 5 training methods, and atomic checkpoint resume."""
    work_dir = str(tmp_path / "work")
    data_dir = str(synthetic_imagenet_dir)
    dummy_teacher = torchvision.models.resnet34(weights=None, num_classes=4).eval()

    # 1. Extract all 3 crop modes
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
    assert d_center["payload_bytes"] == d_mv5["payload_bytes"]
    assert d_fkd["payload_bytes"] > d_center["payload_bytes"]

    # 2. Train 1 epoch of ALL 5 priority methods
    common = dict(
        data_dir=data_dir, work_dir=work_dir, epochs=1, batch_size=8, num_workers=0,
        num_classes=4, img_size=32, seed=42,
    )
    s_base = train_imagenet_student(method="baseline", run_tag="t_base", **common)
    s_dual = train_imagenet_student(method="simhash_bussgang", sketch_path=sk_fkd, run_tag="t_dual_fkd", **common)
    s_rel = train_imagenet_student(method="simhash", sketch_path=sk_mv5, run_tag="t_rel_mv5", **common)
    s_sp = train_imagenet_student(method="sp_online", teacher_model=dummy_teacher, run_tag="t_sp", **common)
    s_kd = train_imagenet_student(method="kd_online", teacher_model=dummy_teacher, run_tag="t_kd", **common)

    for s in (s_base, s_dual, s_rel, s_sp, s_kd):
        assert s["completed"] is True
        assert s["epochs_completed"] == 1
        assert 0.0 <= s["final_top1"] <= 100.0
    assert s_dual["crop_mode"] == "fkd_kcrop" and s_dual["num_crops"] == 3
    assert s_rel["crop_mode"] == "multiview_5avg" and s_rel["num_crops"] == 1

    # 3. Verify atomic checkpoint resume from epoch 1 -> epoch 2
    s_dual_ep2 = train_imagenet_student(
        data_dir=data_dir, work_dir=work_dir, sketch_path=sk_fkd,
        method="simhash_bussgang", epochs=2, batch_size=8, num_workers=0,
        num_classes=4, img_size=32, seed=42, run_tag="t_dual_fkd",
    )
    assert s_dual_ep2["completed"] is True
    assert s_dual_ep2["epochs_completed"] == 2


def test_heldout_pilot_split_zero_val_peeking(synthetic_imagenet_dir: Path) -> None:
    """Held-out pilot split draws strictly disjoint indices from train/ ONLY."""
    tr_idx, va_idx, remap = build_heldout_pilot_split(
        str(synthetic_imagenet_dir / "train"), n_classes=2, max_per_class=6, val_frac=0.25, split_seed=0,
    )
    assert len(remap) == 2
    assert set(remap.values()) == {0, 1}
    assert set(tr_idx).isdisjoint(set(va_idx))
    assert len(tr_idx) > 0 and len(va_idx) > 0


def test_gpu_efficiency_profiler_smoke(tmp_path: Path) -> None:
    """GPU efficiency profiler runs all 5 methods and writes valid JSON summary."""
    out = profile_gpu_efficiency(
        work_dir=str(tmp_path), r=64, batch_size=4, warmup_steps=1, bench_steps=2,
        use_bf16=False, img_size=32, num_classes=10, pretrained_teacher=False,
    )
    assert set(out["methods"].keys()) == set(PRIORITY_SUITE_ORDER)
    assert out["speedup_dual_vs_sp_online"] > 0.0
    assert os.path.exists(tmp_path / "imagenet_gpu_efficiency_profile.json")
    loaded = json.loads((tmp_path / "imagenet_gpu_efficiency_profile.json").read_text())
    assert loaded["r"] == 64


def test_cifar_cuda_port_check_specs_and_precision() -> None:
    """Verify CIFAR-100 Table 2 port-check specs, presets, Mac refs, and FP32/BF16 toggle."""
    specs = get_table2_specs()
    assert set(PRESETS["full"]) == set(specs.keys())
    assert set(MAC_MPS_TABLE2_REF.keys()) == set(specs.keys())
    assert specs["crd_simhash_dual_r64"]["bussgang_mode"] == "orth_cos"

    cfg = Config()
    _configure_precision(cfg, "fp32", strict_fp32=True, use_compile=False)
    assert cfg.use_amp is False
    assert cfg.use_compile is False

    _configure_precision(cfg, "bf16", strict_fp32=False, use_compile=False)
    assert cfg.amp_dtype == torch.bfloat16
