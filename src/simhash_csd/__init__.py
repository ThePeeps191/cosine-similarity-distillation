"""Condition, Then Quantize: Geometric Laws of Bit Allocation in Offline Distillation.

Core library (package name retained as ``simhash_csd`` for backward compatibility)
implementing global & class-conditional 1-to-2-bit offline teacher codecs (Post-PCA
and Pre-PCA residual coding, exact 1-bit ``min_kl`` routing, INT8 affine logit readout,
streaming mixed-bit residual logit PCA, exact orthogonal projectors, and Z-KD).
"""

from simhash_csd.config import Config
from simhash_csd.core import (
    BussgangProjector,
    CRDLoss,
    ProjectorHead,
    SimHashRelationalQueue,
    build_csd_artifacts,
    center_and_normalize,
    charikar_cosine_matrix,
    csd_jl_relational_loss,
    dequantize_fingerprints,
    dist_loss_fn,
    dkd_loss_fn,
    make_pca_rand_orth_matrix,
    make_random_matrix,
    pack_mixed_bit_residual,
    pack_resid_sparse_topk,
    quantize_fingerprints,
    reconstruct_l3_sketches,
    rkd_loss_fn,
    unpack_mixed_bit_residual,
    unpack_resid_sparse_topk,
    zkd_loss_fn,
)
from simhash_csd.models import get_model

__all__ = [
    "BussgangProjector",
    "Config",
    "CRDLoss",
    "ProjectorHead",
    "SimHashRelationalQueue",
    "build_csd_artifacts",
    "center_and_normalize",
    "charikar_cosine_matrix",
    "csd_jl_relational_loss",
    "dequantize_fingerprints",
    "dist_loss_fn",
    "dkd_loss_fn",
    "get_model",
    "make_pca_rand_orth_matrix",
    "make_random_matrix",
    "pack_mixed_bit_residual",
    "pack_resid_sparse_topk",
    "quantize_fingerprints",
    "reconstruct_l3_sketches",
    "rkd_loss_fn",
    "unpack_mixed_bit_residual",
    "unpack_resid_sparse_topk",
    "zkd_loss_fn",
]
