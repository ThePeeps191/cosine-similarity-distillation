# Shared Error in Low-Rate Distillation Targets

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)

Offline knowledge distillation runs the teacher once, stores its outputs, and trains students from the stored table. Codes for that table are usually judged by their average error. This repository studies one part of the error, the part that all images of a class share: where it comes from, what it costs a student, and how to remove it from a finished table.

**What we find** (numbers are generated from [`artifacts/`](artifacts/) and checked by `scripts/check_paper_parity.py`):

- **Shared error alone removes most of the benefit of distillation.** Exact teacher logits gain 3.62 and 1.93 points over training without a teacher (ResNet-32×4→ResNet-8×4 and ResNet-56→ResNet-20). Adding only the shared error of a four-byte scalar code takes away 3.31 and 1.78 of them.
- **A small table repairs a finished one.** One INT8 row of corrections per class, 10 KiB for 100 classes, removes the shared error of any table. Top-k caches can be repaired from the top class they already store, so they need no labels.

  | Stored target | Size (KiB) | R32×4→R8×4 | R56→R20 |
  | :--- | ---: | ---: | ---: |
  | No teacher | 0 | 71.79 ± 0.25 | 68.07 ± 0.11 |
  | Exact logits, FP16 | 9766 | 75.41 ± 0.18 | 70.00 ± 0.05 |
  | Class means only | 10 | 74.42 ± 0.14 | 67.25 ± 0.45 |
  | Scalar, class-blind, 4 B | 198 | 71.93 ± 0.31 | 67.99 ± 0.39 |
  | Same table, repaired | 208 | **74.46 ± 0.38** | **69.46 ± 0.21** |
  | Top-3 cache, 9 B | 439 | 73.47 ± 0.20 | 66.35 ± 0.83 |
  | Same cache, repaired without labels | 450 | **74.64 ± 0.26** | **68.80 ± 0.19** |
  | Residual VQ, 1 B | 75 | 73.95 ± 0.22 | 67.53 ± 0.14 |

  Held-out top-1, mean and standard deviation over three seeds.
- **Class-blind codes of low dimension must have shared error.** We prove the least amount for a code of given dimension. On 15 of 17 CIFAR-100 networks it accounts for more than half of the shared error of a four-byte scalar code. A vector codebook with at least as many words as classes has almost none.
- **On the CIFAR-100 test set, tables that keep the class means beat class-blind four-byte scalar tables in 47 of 48 matched comparisons.** Eight targets, three seeds and five predictions were fixed in [`artifacts/prereg_final_matrix.json`](artifacts/prereg_final_matrix.json), and the test set was evaluated once. (An early phase of the project had used that test set for other methods.)

**What did not hold.** Predictions are locked in `artifacts/prereg_*.json` before the runs they concern, and `scripts/score_locked_runs.py` scores them.

- At equal divergence, error of random sign costs less than shared error on ResNet-20 and more on ResNet-8×4. Shared error is not the more harmful kind in general.
- Little shared error is not enough. A one-byte vector table helps ResNet-8×4 and harms ResNet-20.
- On ResNet-8×4 the repaired table is no better than its 10 KiB of class means, and an unrepaired top-3 cache already gains 1.68 points.
- A within-class logit cosine that ordered eight early runs almost perfectly failed on later ones ([`artifacts/prereg_student_ranking.json`](artifacts/prereg_student_ranking.json)).
- Some locked runs were dropped before they were trained. [`artifacts/prereg_deviations.json`](artifacts/prereg_deviations.json) lists them and the predictions left untested.

Limits: all student results are on CIFAR-100, with one teacher per pair and three seeds. ImageNet-1K has not been run. Its predictions are locked and its code is ready (see [`docs/CLOUD_GPU_RUNBOOK.md`](docs/CLOUD_GPU_RUNBOOK.md)).

---

## Standalone Reference Implementation

See [`ctq_reference.py`](ctq_reference.py) for a self-contained PyTorch reference implementation covering global 1/2-bit coding, Post-PCA and Pre-PCA class-residual coding, exact 1-bit `min_kl` routing, exact orthogonal dual feature loss (`matrix_exp`, zero inference parameters), and Z-KD readout, unit-tested for numerical parity with [`src/ctq_kd/core.py`](src/ctq_kd/core.py).

```python
from ctq_reference import (
    extract_class_residual_sketches,
    unpack_sketches,
    OfflineDualDistillationLoss,
    zkd_readout_loss,
)

# Phase 1 (one-time offline; teacher discarded afterward)
table = extract_class_residual_sketches(
    teacher_feats, labels, classifier_weight, teacher_logits,
    r=60, num_classes=100, use_1bit_fallback=True,
    fallback_mode="min_kl", residual_pca_mode="pre_pca",
)

# Phase 2 (zero teacher forwards, zero extra student inference parameters)
h_hat, logits_hat = unpack_sketches(table, batch_idx, device, labels=batch_labels)
loss = ce(s_logits, batch_labels) + 9.0 * zkd_readout_loss(s_logits, logits_hat, temperature=2.0) + dual_loss(s_feat, h_hat)
```

---

## Quick Start (Apple Silicon MPS / CUDA / CPU)

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation

uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 1. Verify the unit tests and active module imports (CPU, ~25s)
pytest tests/ -v
python scripts/check_imports.py

# 2. Verify zero-parameter theory, certificates, and regenerate the paper figures (CPU)
python main.py

# 3. Shared error, its lower bound and its repair on stored teacher outputs, then the locked predictions on students
python scripts/shared_error.py
python scripts/verify_shared_floor.py
python scripts/verify_repair_groups.py
python scripts/score_locked_runs.py

# One seed of the added-error, repair and top-3 students (the added-error arms take one seed per call)
python scripts/run_breakthrough_probes.py --stage r56_breakthroughs --seeds 456 --only bt_r20_{fp16_logits,err_same,err_flip,alloc32_global,alloc32_repaired,top3,top3_repaired}

# Final matrix: 8 targets x 3 seeds x 2 pairs, then one evaluation of the test set and its statistics
python scripts/run_breakthrough_probes.py --stage r32x4_lowrate_prepca --seeds 456 789 1000 --only bt_r8x4_{ce,class_mean,glob_r16_ro,alloc32_global,mid_pca_r16_ro,pre_pca_r16_ro,rvq4_global,rvq4_class}
python scripts/run_breakthrough_probes.py --stage r56_breakthroughs --seeds 456 789 1000 --only bt_r20_{ce,class_mean,glob_r16_ro,alloc32_global,mid_pca_r16_ro,pre_pca_r16_ro,rvq4_global,rvq4_class}
python scripts/evaluate_final_matrix.py --evaluate   # refuses to run if its result file exists
python scripts/analyze_final_matrix.py

# 4. Run confirmatory 3-seed unified Z-KD matrices (leak-free FINAL-epoch teachers)
python scripts/run_icml_confirmatory.py --stage teachers
python scripts/run_icml_confirmatory.py --stage stl10_confirm
python scripts/run_icml_confirmatory.py --stage cifar_r56_confirm
python scripts/run_icml_confirmatory.py --stage cifar_r32x4_confirm

# 5. Cloud GPU Pre-Flight & Preregistered ImageNet-1K Suite (see docs/CLOUD_GPU_RUNBOOK.md)
python scripts/run_cifar_cuda_port_check.py --work-dir /tmp/cuda_port_check --preset fast --compare-bf16
python scripts/run_imagenet_colab.py --stage diagnose --data-dir /data/imagenet --work-dir /out/imagenet
python scripts/run_imagenet_colab.py --stage pilot --data-dir /data/imagenet --work-dir /out/imagenet --pilot-mode icml_4phase
python scripts/run_imagenet_colab.py --stage suite --data-dir /data/imagenet --work-dir /out/imagenet

# 6. Compile the LaTeX paper
tectonic paper/template.tex
```

---

## Repository Structure

```text
cosine-similarity-distillation/
├── pyproject.toml                        # Package metadata and pytest configuration
├── requirements.txt                      # Python dependencies
├── ctq_reference.py                      # Standalone reference codec & losses (unit-tested parity)
├── main.py                               # Turnkey CPU theory + figure (+ optional student) runner
├── src/ctq_kd/
│   ├── core.py                           # Global/Residual (Post- & Pre-PCA) codecs, 1-bit min_kl, Z-KD, exact orth
│   ├── trainer.py                        # Zero-test-peeking teacher & student trainer (CUDA / MPS / CPU)
│   ├── models.py                         # CIFARResNet (20/56/110/8x4/32x4), VGG-8-BN, MobileNetV2-CIFAR
│   ├── data.py                           # Vectorized GPU/MPS CIFAR-100 & STL-10 loaders
│   └── config.py, utils.py, plotting.py  # Hardware config, exact byte accounting, plotting helpers
├── scripts/
│   ├── verify_icml_theory.py             # Prop. 1–3, centroid intervention, sparse flat-tail & noise curves
│   ├── verify_icml_breakthrough_theory.py# Spectral RD law, contiguous-window k*, Pre-PCA R², 0-violation certs
│   ├── run_breakthrough_probes.py        # BGE equal-MSE causal probe, R32x4/R56 low-rate Pre-PCA & U_from_M
│   ├── run_icml_confirmatory.py          # Fresh FINAL teachers, longitudinal NC1, 3-seed unified Z-KD matrices
│   ├── eval_student_linear_probe.py      # Held-out student->teacher linear, Procrustes, Gram & norm probes
│   ├── generate_icml_figures.py          # Generates the vector figures from artifacts/*.json
│   ├── run_cifar_cuda_port_check.py      # Cloud-GPU pre-flight FP32/BF16 port check
│   ├── run_imagenet_colab.py             # Memory-safe streaming ImageNet-1K suite (Pre-PCA + min_kl + mixed-bit)
│   ├── shared_error.py                   # Shared and image-specific error, class-mean repair, added-error targets
│   ├── verify_shared_floor.py            # Lower bound on shared error on 17 networks
│   ├── verify_repair_groups.py           # Repair by labels, wrong labels or the stored top class
│   ├── analyze_error_transfer.py         # How much of each error finished students pass on
│   ├── score_locked_runs.py              # Scores the locked predictions on held-out accuracy
│   ├── evaluate_final_matrix.py          # Single test-set evaluation of the final matrix and its locked predictions
│   ├── analyze_final_matrix.py           # Paired statistics and per-class damage from the saved predictions
│   ├── predict_student_ranking.py        # Locks and scores predictions of student accuracy
│   ├── verify_external_teachers.py       # Predictor test on third-party CIFAR-100 networks
│   ├── verify_icml_unified_metrics.py    # WC-Cos, Pre-PCA terms, label-noise repairs, phase diagram
│   ├── check_paper_parity.py             # Compares paper numbers with artifacts/*.json
│   ├── check_imports.py                  # Verifies all active library and script imports
│   └── archive/                          # Archived Phase-1/2 exploration scripts
├── artifacts/                            # Tracked summary JSONs & auditable 74.5 KiB STL-10 sketch
├── docs/CLOUD_GPU_RUNBOOK.md             # Preregistered cloud GPU runbook (CIFAR port check + ImageNet-1K)
├── paper/
│   ├── template.tex                      # Main manuscript in ICML format (\ifanonymous toggle)
│   ├── appendices_theory.tex             # Proofs, further experiments and protocols
│   ├── references.bib                    # Bibliography
│   ├── template.pdf                      # Compiled PDF
│   └── fig*.pdf                          # Generated vector figures
└── tests/                                # Unit tests covering codecs, Pre-PCA, min_kl, streaming mixed-bit & parity
```

## License

MIT License. See [LICENSE](LICENSE) for details.
