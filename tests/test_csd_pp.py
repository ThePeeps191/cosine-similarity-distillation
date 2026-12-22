"""Unit tests for CSD++ core mathematics, quantization, SimHash, losses, cross-arch models, and privacy audit."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from simhash_csd.core import (
    ProjectorHead,
    SimHashRelationalQueue,
    audit_privacy_inversion,
    center_and_normalize,
    charikar_cosine_matrix,
    compute_pack_bytes,
    csd_anchor_semantic_loss,
    csd_jl_relational_loss,
    csd_projected_cosine_loss,
    dequantize_fingerprints,
    dist_loss_fn,
    dkd_loss_fn,
    make_random_matrix,
    pack_sparse_topk,
    quantize_fingerprints,
    rkd_loss_fn,
    unpack_sparse_topk,
)
from simhash_csd.data import augment_cifar_batch
from simhash_csd.models import get_model, mobilenetv2_cifar, resnet8x4, resnet20, resnet56


def test_orthogonal_random_matrix_seed_reproducibility():
    R1 = make_random_matrix(64, 32, seed=123, orthogonal=True)
    R2 = make_random_matrix(64, 32, seed=123, orthogonal=True)
    assert torch.allclose(R1, R2)
    # Columns must be orthonormal when r <= in_dim
    gram = R1.T @ R1
    assert torch.allclose(gram, torch.eye(32), atol=1e-5)


def test_quantization_roundtrip_and_byte_savings():
    x = torch.randn(500, 32)
    p_fp32 = quantize_fingerprints(x, "fp32")
    p_fp16 = quantize_fingerprints(x, "fp16")
    p_int8 = quantize_fingerprints(x, "int8")
    p_1bit = quantize_fingerprints(x, "1bit")

    assert compute_pack_bytes(p_fp32) == 500 * 32 * 4
    assert compute_pack_bytes(p_fp16) == 500 * 32 * 2
    assert compute_pack_bytes(p_int8) == 500 * 32 * 1 + 500 * 2
    assert compute_pack_bytes(p_1bit) == 500 * (32 // 8)

    # int8 reconstruction accuracy should be very high (cos > 0.999)
    x_hat = dequantize_fingerprints(p_int8)
    cos = F.cosine_similarity(x, x_hat, dim=1).mean().item()
    assert cos > 0.999, f"Unexpected int8 cosine fidelity: {cos}"


def test_simhash_charikar_cosine_estimator():
    torch.manual_seed(0)
    # Two vectors with known cosine similarity ~0.5
    u = F.normalize(torch.randn(1, 64), dim=1)
    v_orth = F.normalize(torch.randn(1, 64), dim=1)
    v_orth = F.normalize(v_orth - (v_orth @ u.T) * u, dim=1)
    v = 0.5 * u + (0.75 ** 0.5) * v_orth
    X = torch.cat([u, v], dim=0)

    R = make_random_matrix(64, 2048, seed=42, orthogonal=True)
    pack = quantize_fingerprints(X @ R, mode="1bit")
    signs = dequantize_fingerprints(pack)
    G_est = charikar_cosine_matrix(signs)
    assert abs(G_est[0, 1].item() - 0.5) < 0.06


def test_sparse_topk_pack_unpack():
    torch.manual_seed(1)
    mat = torch.randn(64, 100)
    pack = pack_sparse_topk(mat, top_m=12, quant="int8")
    rec = unpack_sparse_topk(pack)
    assert rec.shape == (64, 100)
    # Top-1 argmax must be preserved
    assert (mat.argmax(dim=1) == rec.argmax(dim=1)).all()


def test_cross_architecture_models_and_losses():
    m_mob = mobilenetv2_cifar(num_classes=100)
    m_r8 = resnet8x4(num_classes=100)
    x = torch.randn(8, 3, 32, 32)

    for m in (m_mob, m_r8, resnet20(), resnet56()):
        logits, l2, l3 = m(x, return_features="multi")
        assert logits.shape == (8, 100)
        assert l2.shape[1] == m.feature_dims[0]
        assert l3.shape[1] == m.feature_dims[1]
        assert m.classifier_weight.shape == (100, m.feature_dims[1])

    # Verify gradients flow through all CSD++ loss components for cross-arch (160 != 64)
    logits, l3 = m_mob(x, return_features=True)
    f_s = F.adaptive_avg_pool2d(l3, (1, 1)).flatten(1)
    s_norm = center_and_normalize(f_s)

    proj = ProjectorHead(m_mob.feature_dims[1], 32, hidden_dim=160)
    t_sketch = torch.randn(8, 32)
    t_anchor = torch.randn(8, 100)
    t_gram = torch.eye(100)

    l_proj, sim = csd_projected_cosine_loss(proj(s_norm), t_sketch)
    l_rel = csd_jl_relational_loss(s_norm, t_sketch, is_1bit=False)
    l_anc = csd_anchor_semantic_loss(s_norm, m_mob.classifier_weight, t_anchor, t_class_gram=t_gram)

    total = l_proj + l_rel + l_anc
    total.backward()
    assert m_mob.fc.weight.grad is not None
    assert not torch.isnan(total)


def test_vectorized_augment_shape_and_bounds():
    imgs = torch.rand(16, 3, 32, 32)
    aug = augment_cifar_batch(imgs, pad=4, flip_prob=0.5)
    assert aug.shape == imgs.shape
    assert aug.min() >= 0.0 and aug.max() <= 1.0


def test_privacy_inversion_audit_monotonicity():
    torch.manual_seed(7)
    feats = F.relu(torch.randn(400, 64))
    res = audit_privacy_inversion(feats, r_values=[8, 32, 128], quant_modes=["fp32", "1bit"], seed=42)
    by_key = {(d["r"], d["quant"]): d for d in res}
    # r=128 fp32 (overcomplete, like old CSD) must be nearly 100% invertible
    assert by_key[(128, "fp32")]["recon_cosine"] > 0.99
    # r=8 1bit must be much harder to invert than r=128 fp32
    assert by_key[(8, "1bit")]["recon_cosine"] < by_key[(128, "fp32")]["recon_cosine"] - 0.3


def test_fifo_relational_queue_and_1bit_loss():
    torch.manual_seed(11)
    q = SimHashRelationalQueue(queue_size=40, feat_dim=16, sketch_dim=64, device=torch.device("cpu"))
    assert q.get() == (None, None)

    for step in range(4):
        s = F.normalize(torch.randn(16, 16, requires_grad=True), dim=1)
        t = torch.sign(torch.randn(16, 64))
        t[t == 0] = 1.0
        sq, tq = q.get()
        loss = csd_jl_relational_loss(s, t, is_1bit=True, tau=0.15, s_queue=sq, t_queue=tq)
        loss.backward()
        assert not torch.isnan(loss)
        q.enqueue(s, t)
    assert q.filled == 40


def test_dkd_loss_gradients():
    torch.manual_seed(12)
    s = torch.randn(16, 100, requires_grad=True)
    t = torch.randn(16, 100)
    y = torch.randint(0, 100, (16,))
    loss = dkd_loss_fn(s, t, y, T=4.0, alpha=1.0, beta=4.0)
    loss.backward()
    assert s.grad is not None and not torch.isnan(loss) and loss.item() >= 0.0


def test_dist_loss_gradients():
    torch.manual_seed(13)
    s = torch.randn(32, 100, requires_grad=True)
    t = torch.randn(32, 100)
    loss = dist_loss_fn(s, t, T=4.0, beta=2.0, gamma=2.0)
    loss.backward()
    assert s.grad is not None and torch.isfinite(loss) and loss.item() > 0.0
    loss_same = dist_loss_fn(t, t, T=4.0, beta=2.0, gamma=2.0)
    assert loss_same.item() < 1e-5


def test_rkd_and_snr_corr_losses():
    torch.manual_seed(14)
    s = torch.randn(16, 64, requires_grad=True)
    t = torch.randn(16, 256)  # cross-arch RKD
    l_rkd = rkd_loss_fn(s, t)
    l_rkd.backward()
    assert s.grad is not None and torch.isfinite(l_rkd) and l_rkd.item() > 0.0

    s2 = F.normalize(torch.randn(16, 64), dim=1).requires_grad_(True)
    t_signs = torch.sign(torch.randn(16, 64))
    t_signs[t_signs == 0] = 1.0
    l_snr = csd_jl_relational_loss(s2, t_signs, is_1bit=True, mse_weight=1.0, snr_weight=True, corr_weight=0.5)
    l_snr.backward()
    assert s2.grad is not None and torch.isfinite(l_snr) and l_snr.item() > 0.0


def test_crd_loss_and_dist_t2_scaling():
    from simhash_csd.core import CRDLoss

    torch.manual_seed(15)
    crd = CRDLoss(s_dim=64, t_dim=64, n_data=200, feat_dim=32, nce_k=64)
    s_f = torch.randn(16, 64, requires_grad=True)
    t_f = torch.randn(16, 64)
    idx = torch.arange(16)
    mem_before = crd.memory_s[idx].clone()
    l_crd = crd(s_f, t_f, idx)
    l_crd.backward()
    assert s_f.grad is not None and torch.isfinite(l_crd) and l_crd.item() > 0.0
    assert not torch.allclose(mem_before, crd.memory_s[idx])

    s_log = torch.randn(16, 100)
    t_log = torch.randn(16, 100)
    l_t2 = dist_loss_fn(s_log, t_log, T=4.0, beta=2.0, gamma=2.0, scale_by_t2=True)
    l_raw = dist_loss_fn(s_log, t_log, T=4.0, beta=2.0, gamma=2.0, scale_by_t2=False)
    assert torch.allclose(l_t2, l_raw * 16.0, atol=1e-5)


def test_zero_byte_prototype_dist_loss():
    from simhash_csd.core import build_zero_byte_sketch_prototypes, simhash_prototype_dist_loss

    torch.manual_seed(16)
    sketches = torch.sign(torch.randn(200, 64))
    sketches[sketches == 0] = 1.0
    labels = torch.arange(200) % 10
    t_protos = build_zero_byte_sketch_prototypes(sketches, labels, num_classes=10)
    assert t_protos.shape == (10, 64)
    assert torch.allclose(t_protos.norm(dim=1), torch.ones(10), atol=1e-5)

    s_feat = F.normalize(torch.randn(16, 32), dim=1).requires_grad_(True)
    s_w = torch.randn(10, 32, requires_grad=True)
    loss_cls = simhash_prototype_dist_loss(s_feat, s_w, sketches[:16], t_protos)
    loss_cls.backward()
    assert s_feat.grad is not None and s_w.grad is not None and torch.isfinite(loss_cls)

    s_log = torch.randn(16, 10, requires_grad=True)
    loss_log = simhash_prototype_dist_loss(
        s_feat.detach(), s_w.detach(), sketches[:16], t_protos,
        s_logits=s_log, labels=labels[:16], tau_p=0.20,
        kl_weight=0.0, dist_weight=16.0, gram_weight=0.0,
        dkd_alpha=1.0, dkd_beta=2.0,
    )
    loss_log.backward()
    assert s_log.grad is not None and torch.isfinite(loss_log)


def test_itq_knn_denoising_and_rel_head():
    from simhash_csd.core import ResidualRelHead, denoise_1bit_sketches, make_itq_matrix

    torch.manual_seed(17)
    # Anisotropic low-rank features (3 clusters in R^32)
    centers = F.normalize(torch.randn(5, 32), dim=1)
    y = torch.arange(300) % 5
    u = F.normalize(centers[y] + 0.25 * torch.randn(300, 32), dim=1)

    for r in (16, 32, 48):
        R_itq = make_itq_matrix(u, r=r, seed=42, n_iter=10)
        assert R_itq.shape == (32, r)
        assert torch.allclose(R_itq.norm(dim=0), torch.ones(r), atol=1e-4)
        if r <= 32:
            gram = R_itq.T @ R_itq
            assert torch.allclose(gram, torch.eye(r), atol=1e-4)

    R = make_itq_matrix(u, r=32, seed=42, n_iter=10)
    B_bin = torch.where(u @ R >= 0, 1.0, -1.0)
    train_idx = torch.arange(250)
    B_den = denoise_1bit_sketches(B_bin, k=16, tau=0.10, chunk_size=64, train_indices=train_idx)
    assert B_den.shape == B_bin.shape
    assert torch.allclose(B_den.norm(dim=1), torch.ones(300), atol=1e-5)

    head = ResidualRelHead(64)
    x = F.normalize(torch.randn(16, 64), dim=1).requires_grad_(True)
    y_out = head(x)
    assert torch.allclose(y_out, x, atol=1e-5)  # zero-init starts at exact identity
    y_out.pow(2).sum().backward()
    assert x.grad is not None and head.fc2.weight.grad is not None


def test_bussgang_projector_and_losses():
    from simhash_csd.core import BussgangProjector, bussgang_1bit_loss

    torch.manual_seed(18)
    for in_dim, out_dim in ((64, 64), (64, 128), (512, 64)):
        proj = BussgangProjector(in_dim, out_dim)
        assert proj.orth_penalty().item() < 1e-10
        x = F.normalize(torch.randn(16, in_dim), dim=1).requires_grad_(True)
        b = torch.sign(torch.randn(16, out_dim))
        b[b == 0] = 1.0
        for mode in ("orth_cos", "orth_mse", "linear_mse", "linear_cos", "orth_bce"):
            x.grad = None
            proj.zero_grad()
            loss = bussgang_1bit_loss(proj, x, b, mode=mode, orth_weight=1.0)
            loss.backward()
            assert torch.isfinite(loss) and x.grad is not None and proj.linear.weight.grad is not None


def test_pca_rand_orth_energy_and_bussgang_alpha():
    from simhash_csd.core import BussgangProjector, bussgang_1bit_loss, make_pca_rand_orth_matrix

    torch.manual_seed(19)
    # Create low-rank features in R^64 (energy concentrated in top-8 dims)
    base = torch.randn(400, 8)
    basis, _ = torch.linalg.qr(torch.randn(64, 8))
    u = F.normalize(base @ basis.T + 0.05 * torch.randn(400, 64), dim=1)

    R_sub, eta_sub = make_pca_rand_orth_matrix(u, r=16, seed=42)
    assert R_sub.shape == (64, 16)
    assert torch.allclose(R_sub.T @ R_sub, torch.eye(16), atol=1e-4)
    assert eta_sub > 0.90  # captures almost all low-rank energy vs 16/64=0.25 random

    R_full, eta_full = make_pca_rand_orth_matrix(u, r=64, seed=42)
    assert R_full.shape == (64, 64) and abs(eta_full - 1.0) < 1e-6

    proj = BussgangProjector(32, 16)
    x = F.normalize(torch.randn(16, 32), dim=1).requires_grad_(True)
    b = torch.where(u[:16] @ R_sub >= 0, 1.0, -1.0)
    loss = bussgang_1bit_loss(proj, x, b, mode="orth_mse", bussgang_alpha=(2.0 / 3.14159265 * eta_sub) ** 0.5)
    loss.backward()
    assert torch.isfinite(loss) and x.grad is not None


def test_2bit_lloyd_max_quantization_and_distortion():
    torch.manual_seed(20)
    N, r = 4000, 64
    x = torch.randn(N, r) * 0.25
    fit_idx = torch.arange(3000)
    pack = quantize_fingerprints(x, mode="2bit_lloyd", fit_indices=fit_idx)
    # Exact storage: N * (r / 4) bytes for packed 2-bit codes + 4 bytes global float32 sigma!
    assert compute_pack_bytes(pack) == N * (r // 4) + 4
    x_hat = dequantize_fingerprints(pack)
    assert x_hat.shape == (N, r)
    # Relative MSE distortion on Gaussian coordinates should be close to theoretical 0.1175
    rel_mse = ((x - x_hat).pow(2).mean() / x.pow(2).mean()).item()
    assert 0.10 < rel_mse < 0.135, f"Unexpected 2-bit Lloyd-Max distortion: {rel_mse}"
    cos = F.cosine_similarity(x, x_hat, dim=1).mean().item()
    assert cos > 0.93, f"Unexpected 2-bit Lloyd-Max cosine: {cos}"


def test_norm_uint8_and_vkd_orthogonal_parametrization_and_tung_sp():
    from simhash_csd.core import (
        BussgangProjector,
        bussgang_1bit_loss,
        dequantize_norms_uint8,
        make_pca_rand_orth_matrix,
        quantize_norms_uint8,
        tung_sp_loss_fn,
    )

    torch.manual_seed(21)
    norms = torch.rand(200) * 5.0 + 1.0
    npack = quantize_norms_uint8(norms, fit_indices=torch.arange(150))
    assert compute_pack_bytes(npack) == 200 + 8
    nrec = dequantize_norms_uint8(npack)
    assert (norms - nrec).abs().mean().item() < 0.05

    # Exact VkD orthogonal parametrizations (cayley & matrix_exp)
    for param in ("cayley", "matrix_exp", "newton_schulz"):
        proj = BussgangProjector(32, 64, orth_param=param)
        w = proj._get_weight()
        assert torch.allclose(w.T @ w, torch.eye(32), atol=1e-4)
        assert proj.orth_penalty().item() == 0.0
        x = F.normalize(torch.randn(16, 32), dim=1).requires_grad_(True)
        t = torch.randn(16, 64)
        for mode in ("orth_cos", "orth_smooth_l1", "orth_l2_raw", "orth_bce", "bn_mse", "bn_logsum", "bn_smooth_l1"):
            x.grad = None
            proj.zero_grad()
            loss = bussgang_1bit_loss(proj, x, t, mode=mode, bce_temp=0.5)
            loss.backward()
            assert torch.isfinite(loss) and x.grad is not None

    # Soft spectral whitening
    u = F.normalize(torch.randn(300, 32), dim=1)
    R_w, eta = make_pca_rand_orth_matrix(u, r=32, seed=42, whiten_beta=0.5)
    assert R_w.shape == (32, 32) and abs(eta - 1.0) < 1e-5

    # True Tung & Mori SP loss
    fs = torch.randn(16, 32, 4, 4, requires_grad=True)
    ft = torch.randn(16, 64, 4, 4)
    l_sp = tung_sp_loss_fn(fs, ft)
    l_sp.backward()
    assert fs.grad is not None and torch.isfinite(l_sp) and l_sp.item() > 0.0
    assert tung_sp_loss_fn(ft, ft).item() < 1e-10


def test_trainer_strict_zero_test_peeking_when_val_fraction_positive(tmp_path, monkeypatch):
    """When val_fraction > 0, train_student must NEVER evaluate test_loader."""
    import simhash_csd.trainer as tr
    from simhash_csd.config import Config

    class DummyLoader:
        def __init__(self, n: int, name: str):
            self.n = n
            self.name = name
            self.original_indices = torch.arange(n, dtype=torch.long)
            self.labels = torch.arange(n, dtype=torch.long) % 10

        def __len__(self):
            return 1

        def __iter__(self):
            x = torch.randn(8, 3, 32, 32)
            y = torch.arange(8, dtype=torch.long) % 10
            yield x, y

    class PoisonTestLoader:
        def __iter__(self):
            raise AssertionError("STRICT ZERO-TEST-PEEKING VIOLATED: test_loader was iterated!")

    def fake_loaders(config, return_index=False, val_fraction=0.0, split_seed=0, batch_size=None):
        assert val_fraction > 0.0
        return DummyLoader(8, "train"), DummyLoader(8, "val"), PoisonTestLoader()

    monkeypatch.setattr(tr, "get_fast_cifar100_loaders", fake_loaders)
    cfg = Config()
    cfg.device = torch.device("cpu")
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.num_classes = 10
    cfg.results_dir = str(tmp_path)

    hist = tr.train_student(
        cfg, method="baseline", student_arch="resnet20", epochs=1, seed=42,
        val_fraction=0.1, val_split_seed=0, save_ckpt=False, tag="test_val_noleak",
    )
    assert hist["val_only"] is True
    assert hist["best_test_acc"] is None
    assert hist["last_test_acc"] is None
    assert hist["tta_test_acc"] is None
    assert isinstance(hist["last_val_acc"], float)
    assert isinstance(hist["best_val_acc"], float)


def test_build_csd_artifacts_zero_validation_leakage():
    """Perturbing held-out validation rows must not alter ANY training artifact (incl. legacy class branches)."""
    from simhash_csd.core import build_csd_artifacts, dequantize_fingerprints

    torch.manual_seed(99)
    N, K = 200, 10
    td1 = {
        "l2": torch.randn(N, 32),
        "l3": torch.randn(N, 64),
        "logits": torch.randn(N, K),
        "labels": torch.arange(N, dtype=torch.long) % K,
        "classifier_weight": torch.randn(K, 64),
    }
    td2 = {k: v.clone() for k, v in td1.items()}
    # Massively perturb held-out validation rows [160:200]
    td2["l2"][160:] += 50.0
    td2["l3"][160:] -= 50.0
    td2["logits"][160:] += 100.0

    tr_idx = torch.arange(160, dtype=torch.long)
    a1 = build_csd_artifacts(td1, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True, seed=42, train_indices=tr_idx)
    a2 = build_csd_artifacts(td2, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True, seed=42, train_indices=tr_idx)

    s1 = dequantize_fingerprints(a1["sample_jl_artifacts"]["l3"])[tr_idx]
    s2 = dequantize_fingerprints(a2["sample_jl_artifacts"]["l3"])[tr_idx]
    assert torch.equal(s1, s2), "Training sketches leaked validation rows!"
    assert torch.equal(
        dequantize_fingerprints(a1["class_artifacts"]["class_gram"]),
        dequantize_fingerprints(a2["class_artifacts"]["class_gram"]),
    ), "Legacy class_gram leaked validation rows!"
    assert torch.equal(
        dequantize_fingerprints(a1["class_artifacts"]["class_anchor_profile"]),
        dequantize_fingerprints(a2["class_artifacts"]["class_anchor_profile"]),
    ), "Legacy class_anchor_profile leaked validation rows!"
    assert torch.equal(
        dequantize_fingerprints(a1["offline_class_logits"]),
        dequantize_fingerprints(a2["offline_class_logits"]),
    ), "Legacy offline_class_logits leaked validation rows!"


def test_standalone_reference_implementation_matches_core():
    """Verify simhash_csd_reference.py runs cleanly and matches core quantization & dual loss."""
    import simhash_csd_reference as ref

    torch.manual_seed(7)
    feats_t = torch.randn(128, 64)
    feats_s = torch.randn(32, 48, requires_grad=True)
    idx = torch.arange(32)

    for mode, exp_bytes in (("2bit_lloyd", 128 * 8 + 4), ("1bit", 128 * 4)):
        tbl = ref.extract_offline_sketches(feats_t, r=32, mode=mode, seed=42)
        assert tbl.nbytes == exp_bytes
        batch_t = ref.unpack_sketches(tbl, idx, device=torch.device("cpu"))
        assert batch_t.shape == (32, 32)
        crit = ref.OfflineDualDistillationLoss(student_dim=48, sketch_dim=32, mode=mode)
        # Verify exact matrix_exp orthogonality on rectangular 48 -> 32 projector
        w = crit.projector.weight  # (32, 48)
        assert torch.allclose(w @ w.T, torch.eye(32), atol=1e-5)
        feats_s.grad = None
        loss = crit(feats_s, batch_t)
        loss.backward()
        assert torch.isfinite(loss) and feats_s.grad is not None


def test_class_residual_readout_bn_modes_and_zero_leakage():
    """Verify class-conditional residual coding, INT8 readout, BN modes, MLP projector, and zero val leakage."""
    from simhash_csd.core import (
        BussgangProjector,
        MLPProjector,
        build_csd_artifacts,
        bussgang_1bit_loss,
        nckd_loss_fn,
        reconstruct_l3_sketches,
    )

    torch.manual_seed(101)
    N, K, C = 200, 10, 64
    labels = torch.arange(N, dtype=torch.long) % K
    class_centers = torch.randn(K, C) * 2.0
    f_l3 = class_centers[labels] + 0.4 * torch.randn(N, C)
    W_T = torch.randn(K, C)
    b_T = torch.randn(K)
    logits = f_l3 @ W_T.T + b_T
    td1 = {
        "l2": torch.randn(N, 32),
        "l3": f_l3,
        "logits": logits,
        "labels": labels,
        "classifier_weight": W_T,
    }
    td2 = {k: v.clone() for k, v in td1.items()}
    td2["l2"][160:] += 75.0
    td2["l3"][160:] -= 75.0
    td2["logits"][160:] += 150.0
    tr_idx = torch.arange(160, dtype=torch.long)

    a1 = build_csd_artifacts(
        td1, num_classes=K, r=60, r_l2=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        save_classifier_readout=True, seed=42, train_indices=tr_idx,
    )
    a2 = build_csd_artifacts(
        td2, num_classes=K, r=60, r_l2=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        save_classifier_readout=True, seed=42, train_indices=tr_idx,
    )
    fp1, z1 = reconstruct_l3_sketches(a1["sample_jl_artifacts"], labels=labels, residual_boost="auto", train_indices=tr_idx)
    fp2, z2 = reconstruct_l3_sketches(a2["sample_jl_artifacts"], labels=labels, residual_boost="auto", train_indices=tr_idx)
    assert z1 is not None and z2 is not None
    assert "residual_gamma" in a1["sample_jl_artifacts"]
    assert torch.equal(a1["sample_jl_artifacts"]["residual_gamma"], a2["sample_jl_artifacts"]["residual_gamma"]), "residual_gamma leaked val rows!"
    assert a1["sample_jl_artifacts"]["residual_gamma"].item() > 1.0, "Lloyd-Max shrinkage should yield gamma* > 1.0"
    assert torch.equal(fp1[tr_idx], fp2[tr_idx]), "Class-residual sketches leaked validation rows!"
    assert torch.equal(z1[tr_idx], z2[tr_idx]), "Classifier readout logits leaked validation rows!"

    # Controls: centroid_only has zero within-class variance; shuffle_residual preserves norms/centroids
    fp_c, _ = reconstruct_l3_sketches(a1["sample_jl_artifacts"], labels=labels, residual_control="centroid_only")
    fp_s, _ = reconstruct_l3_sketches(a1["sample_jl_artifacts"], labels=labels, residual_control="shuffle_residual", train_indices=tr_idx)
    c0_rows = tr_idx[labels[tr_idx] == 0]
    assert fp_c[c0_rows].std(dim=0).max().item() < 1e-6
    assert fp_s[c0_rows].std(dim=0).mean().item() > 1e-3

    # NCKD & Z-score standardized KD loss gradients + BN modes + MLP projector
    from simhash_csd.core import zkd_loss_fn
    s_logits = torch.randn(16, K, requires_grad=True)
    l_nckd = nckd_loss_fn(s_logits, z1[:16], labels[:16], T=4.0)
    l_nckd.backward()
    assert torch.isfinite(l_nckd) and s_logits.grad is not None
    s_logits.grad = None
    l_zkd = zkd_loss_fn(s_logits, z1[:16], T=2.0)
    l_zkd.backward()
    assert torch.isfinite(l_zkd) and s_logits.grad is not None
    # Verify scale invariance of Z-KD to teacher logit rescaling
    assert torch.allclose(zkd_loss_fn(s_logits.detach(), z1[:16], T=2.0), zkd_loss_fn(s_logits.detach(), z1[:16] * 3.5 + 2.0, T=2.0), atol=1e-5)

    t_stats = (fp1[tr_idx].mean(0, keepdim=True), fp1[tr_idx].var(0, unbiased=False, keepdim=True).add(1e-5).sqrt())
    for proj in (BussgangProjector(64, 60, orth_param="matrix_exp"), MLPProjector(64, 60, hidden_dim=128)):
        for mode in ("orth_cos_norm", "bn_mse", "bn_mse_global_t", "bn_logpower4", "bn_logsum"):
            x = torch.randn(16, 64, requires_grad=True)
            loss = bussgang_1bit_loss(proj, x, fp1[:16], mode=mode, orth_weight=0.0, target_stats=t_stats)
            loss.backward()
            assert torch.isfinite(loss) and x.grad is not None


def test_trainer_resume_branching_and_distill_decay(tmp_path, monkeypatch):
    """Verify exact mid-training resume checkpointing and distillation relaxation run cleanly."""
    import simhash_csd.trainer as tr
    from simhash_csd.config import Config

    class DummyIndexedLoader:
        def __init__(self, n: int, return_index: bool):
            self.n = n
            self.return_index = return_index
            self.original_indices = torch.arange(n, dtype=torch.long)
            self.labels = torch.arange(n, dtype=torch.long) % 10

        def __len__(self):
            return 1

        def __iter__(self):
            g = torch.Generator().manual_seed(0)
            x = torch.randn(8, 3, 32, 32, generator=g)
            y = torch.arange(8, dtype=torch.long) % 10
            if self.return_index:
                yield x, y, torch.arange(8, dtype=torch.long)
            else:
                yield x, y

    def fake_loaders(config, return_index=False, val_fraction=0.0, split_seed=0, batch_size=None):
        return DummyIndexedLoader(8, return_index), DummyIndexedLoader(8, False), DummyIndexedLoader(8, False)

    monkeypatch.setattr(tr, "get_fast_cifar100_loaders", fake_loaders)
    cfg = Config()
    cfg.device = torch.device("cpu")
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.num_classes = 10
    cfg.results_dir = str(tmp_path)

    torch.manual_seed(5)
    td = {
        "l2": torch.randn(16, 32),
        "l3": torch.randn(16, 64),
        "logits": torch.randn(16, 10),
        "labels": torch.arange(16, dtype=torch.long) % 10,
        "classifier_weight": torch.randn(10, 64),
    }
    resume_p = str(tmp_path / "ep1_branch.pt")
    h1 = tr.train_student(
        cfg, method="csd_rel", student_arch="resnet20", teacher_data=td,
        epochs=2, seed=42, sketch_seed=0, r=60, r_l2=16, quant="2bit_lloyd",
        use_pca_rand_orth=True, use_multi_layer=True, bussgang_multi_layer=True,
        l2_rel_weight=0.0, l2_weight=0.25, feat_norm_mode="center_std", student_bg_norm="raw",
        residual_mode="class_residual", lam_sem_nckd=0.5,
        bussgang_mode="bn_mse", bussgang_orth_param="matrix_exp", bussgang_orth_weight=0.0,
        proj_weight_decay=0.0, lam_rel=2.0, lam_bussgang=4.0,
        val_fraction=0.1, val_split_seed=0, save_ckpt=False, save_eval_preds=True,
        save_resume_at_epoch=1, save_resume_path=resume_p, tag="branch_base",
    )
    assert os.path.exists(resume_p)
    assert len(h1["ce_loss"]) == 2 and len(h1["sem_loss"]) == 2 and len(h1["last_eval_preds"]) == 8

    h2 = tr.train_student(
        cfg, method="csd_rel", student_arch="resnet20", teacher_data=td,
        epochs=2, seed=42, sketch_seed=0, r=60, r_l2=16, quant="2bit_lloyd",
        use_pca_rand_orth=True, use_multi_layer=True, bussgang_multi_layer=True,
        l2_rel_weight=0.0, l2_weight=0.25, feat_norm_mode="center_std", student_bg_norm="raw",
        residual_mode="class_residual", lam_sem_nckd=0.5,
        bussgang_mode="bn_mse", bussgang_orth_param="matrix_exp", bussgang_orth_weight=0.0,
        proj_weight_decay=0.0, lam_rel=2.0, lam_bussgang=4.0,
        distill_decay_start=1, distill_decay_end=2, distill_pt_min=0.125, distill_rel_min=0.2,
        val_fraction=0.1, val_split_seed=0, save_ckpt=False,
        resume_from_path=resume_p, tag="branch_decay",
    )
    assert len(h2["val_acc"]) == 2 and h2["val_only"] is True


def test_4bit_lloyd_mixed_bit_codec_and_1bit_fallback_zero_leakage():
    """Verify 4-bit Lloyd-Max, mixed-bit class-residual codec budget & zero-leakage, and 1-bit fallback."""
    from simhash_csd.core import (
        build_csd_artifacts,
        compute_pack_bytes,
        dequantize_fingerprints,
        pack_mixed_bit_residual,
        quantize_fingerprints,
        reconstruct_l3_sketches,
        unpack_mixed_bit_residual,
        zkd_loss_fn,
    )

    torch.manual_seed(202)
    N, K, C = 250, 10, 48
    tr_idx = torch.arange(200, dtype=torch.long)

    # 1. 4-bit Lloyd-Max quantization & distortion (< 0.012 theoretical ~0.0095)
    x = torch.randn(2000, 32) * 0.5
    p4 = quantize_fingerprints(x, mode="4bit_lloyd", fit_indices=torch.arange(1500))
    assert compute_pack_bytes(p4) == 2000 * 16 + 4
    x4 = dequantize_fingerprints(p4)
    rel_mse4 = ((x - x4).pow(2).mean() / x.pow(2).mean()).item()
    assert 0.006 < rel_mse4 < 0.015, f"Unexpected 4-bit Lloyd-Max distortion: {rel_mse4}"

    # 2. Mixed-bit class-residual codec: exact budget + zero validation leakage
    labels = torch.arange(N, dtype=torch.long) % K
    class_mu = torch.randn(K, K) * 3.0
    logits1 = class_mu[labels] + 0.5 * torch.randn(N, K)
    logits2 = logits1.clone()
    logits2[200:] += 200.0  # massively perturb held-out val rows
    budget = 250 * 4 + 500
    pk1 = pack_mixed_bit_residual(logits1, labels, target_total_bytes=budget, num_classes=K, fit_indices=tr_idx)
    pk2 = pack_mixed_bit_residual(logits2, labels, target_total_bytes=budget, num_classes=K, fit_indices=tr_idx)
    assert compute_pack_bytes(pk1) <= budget
    rec1 = unpack_mixed_bit_residual(pk1, labels=labels)
    rec2 = unpack_mixed_bit_residual(pk2, labels=labels)
    assert torch.equal(rec1[tr_idx], rec2[tr_idx]), "Mixed-bit residual codec leaked validation rows!"
    zkl = zkd_loss_fn(rec1[tr_idx], logits1[tr_idx], T=2.0).item()
    assert zkl < 0.05, f"Mixed-bit codec reconstruction Z-KL too high: {zkl}"

    # 3. 1-bit fallback on mis-conditioned rows + zero validation leakage
    f_centers = torch.randn(K, C) * 3.0
    f_l3 = f_centers[labels] + 0.3 * torch.randn(N, C)
    W_T = f_centers.clone()
    logits_f = f_l3 @ W_T.T
    # Corrupt 10% of conditioning labels while keeping teacher features & logits fixed
    noisy_labels = labels.clone()
    noisy_labels[:25] = (noisy_labels[:25] + 1) % K
    td_a = {
        "l2": torch.randn(N, 16), "l3": f_l3, "logits": logits_f,
        "labels": noisy_labels, "classifier_weight": W_T,
    }
    td_b = {k: v.clone() for k, v in td_a.items()}
    td_b["l3"][200:] -= 80.0
    td_b["logits"][200:] += 80.0

    a_plain = build_csd_artifacts(
        td_a, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_fallback="none", save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    a_fb1 = build_csd_artifacts(
        td_a, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_fallback="argmax", save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    a_fb2 = build_csd_artifacts(
        td_b, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_fallback="argmax", save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    _, z_plain = reconstruct_l3_sketches(a_plain["sample_jl_artifacts"], labels=noisy_labels)
    fp_fb1, z_fb1 = reconstruct_l3_sketches(a_fb1["sample_jl_artifacts"], labels=noisy_labels)
    fp_fb2, z_fb2 = reconstruct_l3_sketches(a_fb2["sample_jl_artifacts"], labels=noisy_labels)
    assert z_plain is not None and z_fb1 is not None and z_fb2 is not None
    assert torch.equal(fp_fb1[tr_idx], fp_fb2[tr_idx]), "1-bit fallback leaked validation rows!"
    assert torch.equal(z_fb1[tr_idx], z_fb2[tr_idx]), "1-bit fallback readout leaked validation rows!"
    # Fallback must sharply lower Z-KL under 10% label perturbation!
    zkl_plain = zkd_loss_fn(z_plain[tr_idx], logits_f[tr_idx], T=2.0).item()
    zkl_fb = zkd_loss_fn(z_fb1[tr_idx], logits_f[tr_idx], T=2.0).item()
    assert zkl_fb < 0.5 * zkl_plain, f"1-bit fallback failed to repair Z-KL: fb={zkl_fb:.4f} vs plain={zkl_plain:.4f}"
    # Exact fallback overhead: ceil(N/8) + 4 bytes
    diff_bytes = a_fb1["storage_bytes"]["csd_rel_l3"] - a_plain["storage_bytes"]["csd_rel_l3"]
    assert diff_bytes == (N + 7) // 8 + 4

    # 4. Regression tests for Astra #3 audit fixes:
    # (a) Exact Lloyd-Max convergence & MSE integral at 5 bits (~0.002499, NOT 0.002025)
    from simhash_csd.core import _gaussian_lloyd_max_codebook, pack_sparse_topk, unpack_sparse_topk
    _, _, nmse5 = _gaussian_lloyd_max_codebook(5)
    assert 0.00245 < nmse5 < 0.00255, f"5-bit Lloyd-Max MSE not converged: {nmse5}"
    # (b) Infeasible mixed-bit budget raises ValueError
    import pytest
    with pytest.raises(ValueError, match="Infeasible"):
        pack_mixed_bit_residual(torch.randn(8, 10), torch.arange(8) % 10, target_total_bytes=5, num_classes=10)
    # (c) pack_sparse_topk handles all-negative rows when top_m == K without zero collapse
    neg_logits = torch.tensor([[-10.0, -8.0, -4.0], [-5.0, -2.0, -1.0]])
    rec_neg = unpack_sparse_topk(pack_sparse_topk(neg_logits, top_m=3, quant="int8"))
    assert torch.allclose(rec_neg, neg_logits, atol=0.1), f"Sparse top_m==K collapsed: {rec_neg}"
    # (d) int8_angular drops row scales (exact 1 B/coord) and preserves cosine > 0.999
    ang_x = torch.randn(64, 32)
    p_ang = quantize_fingerprints(ang_x, mode="int8_angular")
    assert compute_pack_bytes(p_ang) == 64 * 32
    assert F.cosine_similarity(ang_x, dequantize_fingerprints(p_ang), dim=1).mean().item() > 0.999
    # (e) Encoder-optimal min_kl & min_mse fallbacks provably satisfy POINTWISE dominance on EVERY row!
    a_g0 = build_csd_artifacts(
        td_a, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="none", save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    a_mkl = build_csd_artifacts(
        td_a, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual", residual_fallback="min_kl",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    a_mmse = build_csd_artifacts(
        td_a, num_classes=K, r=32, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual", residual_fallback="min_mse",
        save_classifier_readout=True, seed=0, train_indices=tr_idx,
    )
    h_g0, z_g0 = reconstruct_l3_sketches(a_g0["sample_jl_artifacts"], labels=noisy_labels)
    h_r0, z_r0 = reconstruct_l3_sketches(a_plain["sample_jl_artifacts"], labels=noisy_labels)
    h_mkl, z_mkl = reconstruct_l3_sketches(a_mkl["sample_jl_artifacts"], labels=noisy_labels)
    h_mmse, _ = reconstruct_l3_sketches(a_mmse["sample_jl_artifacts"], labels=noisy_labels)
    assert z_g0 is not None and z_r0 is not None and z_mkl is not None
    # Per-row exact Z-KL dominance check (fixes scale re-estimation bug caught in audit!)
    from simhash_csd.core import logit_standardize
    pt = F.softmax(logit_standardize(logits_f) / 2.0, dim=1)
    row_kl_g = (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(logit_standardize(z_g0) / 2.0, dim=1))).sum(dim=1)
    row_kl_r = (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(logit_standardize(z_r0) / 2.0, dim=1))).sum(dim=1)
    row_kl_mkl = (pt * (pt.clamp(min=1e-12).log() - F.log_softmax(logit_standardize(z_mkl) / 2.0, dim=1))).sum(dim=1)
    max_excess = (row_kl_mkl - torch.minimum(row_kl_g, row_kl_r)).max().item()
    assert max_excess <= 1e-5, f"Per-row min_kl dominance violated: max_excess={max_excess}"
    assert torch.allclose(a_mkl["sample_jl_artifacts"]["l3"]["sigma"], a_plain["sample_jl_artifacts"]["l3"]["sigma"], atol=1e-7)
    assert torch.allclose(a_mkl["sample_jl_artifacts"]["residual_fallback"]["sigma_g"], a_g0["sample_jl_artifacts"]["l3"]["sigma"], atol=1e-7)
    # Every decoded row in min_mse must equal either global candidate or residual candidate exactly!
    eq_g = (h_mmse - h_g0).abs().amax(dim=1) < 1e-5
    eq_r = (h_mmse - h_r0).abs().amax(dim=1) < 1e-5
    assert bool((eq_g | eq_r).all().item()), "min_mse decoded row does not match either fixed candidate"

    # (e2) Independent branch shuffles (shuffle_feat_only / shuffle_pred_only) isolate each branch cleanly
    h_sf, z_sf = reconstruct_l3_sketches(a_plain["sample_jl_artifacts"], labels=noisy_labels, residual_control="shuffle_feat_only")
    h_sp, z_sp = reconstruct_l3_sketches(a_plain["sample_jl_artifacts"], labels=noisy_labels, residual_control="shuffle_pred_only")
    assert z_sf is not None and z_sp is not None
    assert torch.allclose(z_sf, z_r0, atol=1e-6) and not torch.allclose(h_sf, h_r0)
    assert torch.allclose(h_sp, h_r0, atol=1e-6) and not torch.allclose(z_sp, z_r0)

    # (f) prepare_teacher_cache raises FileNotFoundError when cache_key_by_ckpt=True and ckpt missing
    import pytest as _pt
    from simhash_csd.config import Config
    from simhash_csd.trainer import prepare_teacher_cache
    with _pt.raises(FileNotFoundError):
        prepare_teacher_cache(Config(), teacher_arch="resnet56", teacher_ckpt="/nonexistent/ckpt.pth", cache_key_by_ckpt=True)


def test_trainer_offline_mixed_logit_and_matched_consumers(tmp_path, monkeypatch):
    """Verify offline_mixed_logit, offline_class_kd (DKD/Z-KD), and offline_zkd_oracle train cleanly."""
    import simhash_csd.trainer as tr
    from simhash_csd.config import Config

    class DummyLoader:
        def __init__(self, n: int, return_index: bool):
            self.n = n
            self.return_index = return_index
            self.original_indices = torch.arange(n, dtype=torch.long)
            self.labels = torch.arange(n, dtype=torch.long) % 10

        def __len__(self):
            return 1

        def __iter__(self):
            x = torch.randn(8, 3, 32, 32)
            y = torch.arange(8, dtype=torch.long) % 10
            if self.return_index:
                yield x, y, torch.arange(8, dtype=torch.long)
            else:
                yield x, y

    monkeypatch.setattr(
        tr, "get_fast_cifar100_loaders",
        lambda config, return_index=False, val_fraction=0.0, split_seed=0, batch_size=None: (
            DummyLoader(8, return_index), DummyLoader(8, False), DummyLoader(8, False)
        ),
    )
    cfg = Config()
    cfg.device = torch.device("cpu")
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.num_classes = 10
    cfg.results_dir = str(tmp_path)

    torch.manual_seed(7)
    td = {
        "l2": torch.randn(16, 32),
        "l3": torch.randn(16, 64),
        "logits": torch.randn(16, 10),
        "labels": torch.arange(16, dtype=torch.long) % 10,
        "classifier_weight": torch.randn(10, 64),
    }
    for method, kw in (
        ("offline_mixed_logit", dict(r=32, quant="2bit_lloyd", residual_mode="class_residual", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)),
        ("offline_class_kd", dict(offline_logit_loss="dkd", kd_temp=4.0, dkd_alpha=1.0, dkd_beta=8.0)),
        ("offline_sparse_kd", dict(top_m=4, offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)),
        ("offline_zkd_oracle", dict(quant="fp16", kd_temp=2.0, kd_alpha=9.0)),
    ):
        h = tr.train_student(
            cfg, method=method, student_arch="resnet20", teacher_data=td,
            epochs=1, seed=42, val_fraction=0.1, val_split_seed=0, save_ckpt=False,
            tag=f"t_{method}", **kw,
        )
        assert h["val_only"] is True and h["best_test_acc"] is None
        assert h["storage_bytes"] > 0

    # Verify independent cond_labels_override & nullspace_control leave teacher softmax intact
    noisy_y = (td["labels"] + 1) % 10
    h_ns = tr.train_student(
        cfg, method="csd_rel", student_arch="resnet20", teacher_data=td,
        epochs=1, seed=42, sketch_seed=0, r=16, quant="2bit_lloyd",
        use_pca_rand_orth=True, use_multi_layer=False, feat_norm_mode="center_std",
        residual_mode="class_residual", residual_fallback="argmax",
        cond_labels_override=noisy_y, nullspace_control="shuffle",
        lam_rel=1.0, lam_bussgang=1.0, bussgang_mode="orth_cos",
        lam_sem_nckd=1.0, sem_loss_mode="zkd", sem_nckd_temp=2.0,
        val_fraction=0.1, val_split_seed=0, save_ckpt=False, tag="t_cond_null",
    )
    assert h_ns["val_only"] is True and h_ns["storage_bytes"] > 0


def test_standalone_reference_tier2_class_residual_and_fallback():
    """Verify simhash_csd_reference Tier II class-residual + INT8 readout + 1-bit fallback."""
    from simhash_csd_reference import extract_class_residual_sketches, unpack_sketches

    torch.manual_seed(99)
    n, d, k, r = 120, 64, 10, 32
    y = torch.arange(n) % k
    centers = torch.randn(k, d) * 2.5
    feats = centers[y] + 0.35 * torch.randn(n, d)
    w_cls = centers.clone()
    logits = feats @ w_cls.T
    # Perturb 10% of conditioning labels to trigger 1-bit fallback rows
    y_noisy = y.clone()
    y_noisy[:12] = (y_noisy[:12] + 1) % k
    fit_idx = torch.arange(100)

    tbl_plain = extract_class_residual_sketches(
        feats, y_noisy, w_cls, logits, r=r, num_classes=k, seed=0,
        use_1bit_fallback=False, fit_indices=fit_idx,
    )
    tbl_fb = extract_class_residual_sketches(
        feats, y_noisy, w_cls, logits, r=r, num_classes=k, seed=0,
        use_1bit_fallback=True, fit_indices=fit_idx,
    )
    # Exact byte overhead of 1-bit fallback: ceil(N/8) + 4 bytes for fallback_sigma_g
    assert tbl_fb.nbytes == tbl_plain.nbytes + ((n + 7) // 8) + 4

    idx = torch.arange(n)
    h_plain, lg_plain = unpack_sketches(tbl_plain, idx, device=torch.device("cpu"), labels=y_noisy)
    h_fb, lg_fb = unpack_sketches(tbl_fb, idx, device=torch.device("cpu"), labels=y_noisy)
    assert h_plain.shape == (n, r) and lg_plain.shape == (n, k)
    assert h_fb.shape == (n, r) and lg_fb.shape == (n, k)

    # Fallback repairs top-1 agreement on the mis-conditioned rows
    t_top1 = logits.argmax(dim=1)
    agree_plain = (lg_plain[:12].argmax(dim=1) == t_top1[:12]).float().mean().item()
    agree_fb = (lg_fb[:12].argmax(dim=1) == t_top1[:12]).float().mean().item()
    assert agree_fb > agree_plain, f"Expected fallback repair on noisy rows: {agree_fb} vs {agree_plain}"
    assert (lg_fb.argmax(dim=1) == t_top1).float().mean().item() > 0.90


def test_pre_pca_residual_dominates_low_rank_and_minkl_fallback():
    """Verify Pre-PCA residual coding beats Post-PCA when r < min(d, K-1) and obeys exact min_kl dominance."""
    from simhash_csd.core import build_csd_artifacts, logit_standardize, reconstruct_l3_sketches

    torch.manual_seed(123)
    n, d, k, r = 600, 64, 30, 8  # r=8 < min(64, 29)
    y = torch.arange(n) % k
    centers = torch.randn(k, d) * 3.0
    feats = centers[y] + 0.30 * torch.randn(n, d)
    w_cls = centers.clone()
    logits = feats @ w_cls.T
    td = {"l2": feats[:, :32], "l3": feats, "logits": logits, "labels": y, "classifier_weight": w_cls}

    art_post = build_csd_artifacts(
        td, num_classes=k, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_pca_mode="post_pca", save_classifier_readout=True, seed=0,
    )
    art_pre = build_csd_artifacts(
        td, num_classes=k, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_pca_mode="pre_pca", save_classifier_readout=True, seed=0,
    )
    fp_pre, lg_pre = reconstruct_l3_sketches(art_pre["sample_jl_artifacts"], labels=y)
    _, lg_post = reconstruct_l3_sketches(art_post["sample_jl_artifacts"], labels=y)
    assert fp_pre.shape == (n, d) and lg_pre is not None and lg_post is not None
    assert art_pre["storage_bytes"]["csd_rel_l3_readout_only"] < art_pre["storage_bytes"]["csd_rel_l3"]

    zt = logit_standardize(logits)
    pt = torch.softmax(zt / 2.0, dim=1)
    kl_post = (pt * (pt.clamp(min=1e-12).log() - torch.log_softmax(logit_standardize(lg_post) / 2.0, dim=1))).sum(1).mean().item()
    kl_pre = (pt * (pt.clamp(min=1e-12).log() - torch.log_softmax(logit_standardize(lg_pre) / 2.0, dim=1))).sum(1).mean().item()
    assert kl_pre < 0.25 * kl_post, f"Expected Pre-PCA Z-KL << Post-PCA at r={r}: {kl_pre:.4f} vs {kl_post:.4f}"

    # Verify Pre-PCA 1-bit min_kl fallback obeys exact pointwise dominance under 10% label perturbation
    y_noisy = y.clone()
    y_noisy[:60] = (y_noisy[:60] + 1) % k
    td_n = {**td, "labels": y_noisy}
    art_pre_plain = build_csd_artifacts(
        td_n, num_classes=k, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_pca_mode="pre_pca", residual_fallback="none", save_classifier_readout=True, seed=0,
    )
    art_pre_fb = build_csd_artifacts(
        td_n, num_classes=k, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
        feat_norm_mode="center_std", residual_mode="class_residual",
        residual_pca_mode="pre_pca", residual_fallback="min_kl", save_classifier_readout=True, seed=0,
    )
    _, lg_plain = reconstruct_l3_sketches(art_pre_plain["sample_jl_artifacts"], labels=y_noisy)
    _, lg_fb = reconstruct_l3_sketches(art_pre_fb["sample_jl_artifacts"], labels=y_noisy)
    assert lg_plain is not None and lg_fb is not None
    kl_row_plain = (pt * (pt.clamp(min=1e-12).log() - torch.log_softmax(logit_standardize(lg_plain) / 2.0, dim=1))).sum(1)
    kl_row_fb = (pt * (pt.clamp(min=1e-12).log() - torch.log_softmax(logit_standardize(lg_fb) / 2.0, dim=1))).sum(1)
    assert (kl_row_fb <= kl_row_plain + 1e-5).all(), "Pre-PCA min_kl fallback must never worsen any row!"
    assert kl_row_fb.mean().item() < 0.6 * kl_row_plain.mean().item()


def test_fallback_shuffle_isolation_and_centroid_feat_only():
    """Verify shuffle_feat_only/shuffle_pred_only/centroid_feat_only preserve exact fallback isolation."""
    from simhash_csd.core import build_csd_artifacts, reconstruct_l3_sketches

    torch.manual_seed(7)
    n, d, k, r = 200, 32, 10, 16
    y = torch.arange(n) % k
    centers = torch.randn(k, d) * 2.5
    feats = centers[y] + 0.4 * torch.randn(n, d)
    w_cls = centers.clone()
    logits = feats @ w_cls.T
    y_noisy = y.clone()
    y_noisy[:30] = (y_noisy[:30] + 1) % k
    td = {"l2": feats[:, :16], "l3": feats, "logits": logits, "labels": y_noisy, "classifier_weight": w_cls}

    for pca_mode in ("post_pca", "pre_pca"):
        art = build_csd_artifacts(
            td, num_classes=k, r=r, quant="2bit_lloyd", use_pca_rand_orth=True,
            feat_norm_mode="center_std", residual_mode="class_residual",
            residual_pca_mode=pca_mode, residual_fallback="min_kl",
            save_classifier_readout=True, seed=0,
        )
        sja = art["sample_jl_artifacts"]
        fp_none, lg_none = reconstruct_l3_sketches(sja, labels=y_noisy, residual_control="none")
        fp_sf, lg_sf = reconstruct_l3_sketches(sja, labels=y_noisy, residual_control="shuffle_feat_only")
        fp_sp, lg_sp = reconstruct_l3_sketches(sja, labels=y_noisy, residual_control="shuffle_pred_only")
        fp_cf, lg_cf = reconstruct_l3_sketches(sja, labels=y_noisy, residual_control="centroid_feat_only")
        assert lg_none is not None and lg_sf is not None and lg_sp is not None and lg_cf is not None
        assert torch.allclose(lg_sf, lg_none, atol=1e-6), f"{pca_mode}: shuffle_feat_only altered readout!"
        assert torch.allclose(lg_cf, lg_none, atol=1e-6), f"{pca_mode}: centroid_feat_only altered readout!"
        assert torch.allclose(fp_sp, fp_none, atol=1e-6), f"{pca_mode}: shuffle_pred_only altered features!"
        assert not torch.allclose(fp_sf, fp_none) and not torch.allclose(lg_sp, lg_none)


def test_resid_sparse_topk_and_singleton_overcomplete_guards():
    """Verify resid_sparse_topk, singleton relational guard, and overcomplete readout guard."""
    from simhash_csd.core import (
        build_csd_artifacts,
        csd_jl_relational_loss,
        pack_resid_sparse_topk,
        pack_sparse_topk,
        reconstruct_l3_sketches,
        unpack_resid_sparse_topk,
        unpack_sparse_topk,
    )

    torch.manual_seed(11)
    n, d, k = 300, 32, 20
    y = torch.arange(n) % k
    centers = torch.randn(k, d) * 2.0
    feats = centers[y] + 0.3 * torch.randn(n, d)
    w_cls = centers.clone()
    logits = feats @ w_cls.T

    flat_rec = unpack_sparse_topk(pack_sparse_topk(logits, top_m=4, quant="int8"))
    res_rec = unpack_resid_sparse_topk(pack_resid_sparse_topk(logits, y, top_m=4, num_classes=k), labels=y)
    assert (logits - res_rec).pow(2).mean().item() < (logits - flat_rec).pow(2).mean().item()

    # Singleton batch must return finite 0.0, never NaN
    loss_1 = csd_jl_relational_loss(torch.randn(1, 16), torch.randn(1, 16), is_1bit=False)
    assert torch.isfinite(loss_1) and loss_1.item() == 0.0

    # Overcomplete r > d readout must use pinv(R).T and preserve logit scale accurately
    td = {"l2": feats[:, :16], "l3": feats, "logits": logits, "labels": y, "classifier_weight": w_cls}
    art_ov = build_csd_artifacts(
        td, num_classes=k, r=64, quant="fp16", use_pca_rand_orth=False, orthogonal=True,
        feat_norm_mode="center_std", residual_mode="none", save_classifier_readout=True, seed=0,
    )
    _, lg_ov = reconstruct_l3_sketches(art_ov["sample_jl_artifacts"], labels=y)
    assert lg_ov is not None
    # Without pinv(R).T, r=2d gives 2x logits and huge error; with pinv(R).T it matches closely
    rel_err = (logits - lg_ov).norm() / logits.norm()
    assert rel_err.item() < 0.05, f"Overcomplete readout error too high: {rel_err.item():.4f}"


def test_trainer_mixed_default_lam_rel_zero_and_new_methods(monkeypatch, tmp_path):
    """Verify offline_mixed_logit defaults to lam_rel=0 (pure M), plus U_from_M, resid_sparse, and Pre-PCA."""
    import simhash_csd.trainer as tr
    from simhash_csd.config import Config
    from simhash_csd.data import FastCIFAR100TensorLoader

    torch.manual_seed(5)
    n, k = 128, 10
    imgs = torch.rand(n, 3, 32, 32)
    labels = torch.arange(n) % k
    mean, std = (0.5, 0.5, 0.5), (0.2, 0.2, 0.2)

    def _fake_loaders(config, return_index=False, val_fraction=0.0, split_seed=42, batch_size=None):
        bs = batch_size or 32
        tr_l = FastCIFAR100TensorLoader(imgs[:100], labels[:100], mean, std, batch_size=bs, shuffle=True, augment=False, return_index=return_index, device=config.device, original_indices=torch.arange(100))
        va_l = FastCIFAR100TensorLoader(imgs[100:], labels[100:], mean, std, batch_size=bs, shuffle=False, augment=False, return_index=False, device=config.device, original_indices=torch.arange(100, n))
        return tr_l, va_l, None

    monkeypatch.setattr(tr, "get_fast_cifar100_loaders", _fake_loaders)
    cfg = Config()
    cfg.device = torch.device("cpu")
    cfg.use_amp = False
    cfg.use_compile = False
    cfg.num_classes = k
    cfg.results_dir = str(tmp_path)
    td = {
        "l2": torch.randn(n, 32), "l3": torch.randn(n, 64),
        "logits": torch.randn(n, k), "labels": labels,
        "classifier_weight": torch.randn(k, 64),
    }

    # Pure M (omitting lam_rel) must have ZERO rel_loss!
    h_m = tr.train_student(
        cfg, method="offline_mixed_logit", student_arch="resnet20", teacher_data=td,
        epochs=1, seed=42, sketch_seed=0, r=16, quant="2bit_lloyd",
        residual_mode="class_residual", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0,
        val_fraction=0.2, val_split_seed=0, save_ckpt=False, tag="t_m_pure",
    )
    assert h_m["rel_loss"][0] == 0.0, f"Pure M leaked relational loss: {h_m['rel_loss']}"

    # M+Rel (explicit lam_rel=2.5) must log >0 rel_loss!
    h_mr = tr.train_student(
        cfg, method="offline_mixed_logit", student_arch="resnet20", teacher_data=td,
        epochs=1, seed=42, sketch_seed=0, r=16, quant="2bit_lloyd",
        residual_mode="class_residual", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0,
        lam_rel=2.5, val_fraction=0.2, val_split_seed=0, save_ckpt=False, tag="t_m_rel",
    )
    assert h_mr["rel_loss"][0] > 0.0

    # U_from_M (mixed_rebuild_features=True) + offline_resid_sparse_kd + Pre-PCA csd_rel
    for tag, kw in [
        ("t_u_from_m", dict(method="offline_mixed_logit", r=16, quant="2bit_lloyd", residual_mode="class_residual", offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0, lam_rel=2.5, lam_bussgang=5.0, bussgang_mode="orth_cos", bussgang_orth_param="matrix_exp", mixed_rebuild_features=True)),
        ("t_resid_sp", dict(method="offline_resid_sparse_kd", top_m=4, offline_logit_loss="zkd", kd_temp=2.0, kd_alpha=9.0)),
        ("t_pre_pca", dict(method="csd_rel", r=8, quant="2bit_lloyd", use_pca_rand_orth=True, use_multi_layer=False, feat_norm_mode="center_std", residual_mode="class_residual", residual_pca_mode="pre_pca", residual_fallback="min_kl", lam_rel=2.5, lam_bussgang=5.0, bussgang_mode="orth_cos", bussgang_orth_param="matrix_exp", lam_sem_nckd=9.0, sem_loss_mode="zkd", sem_nckd_temp=2.0)),
    ]:
        h = tr.train_student(
            cfg, student_arch="resnet20", teacher_data=td, epochs=1, seed=42, sketch_seed=0,
            val_fraction=0.2, val_split_seed=0, save_ckpt=False, tag=tag, **kw,
        )
        assert h["val_only"] is True and h["storage_bytes"] > 0









