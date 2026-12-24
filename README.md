# What Is a Label Worth? Class Identity in Low-Rate Codes for Offline Distillation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)
[![Tests](https://img.shields.io/badge/pytest-70%20passed-brightgreen.svg)](tests/)

Offline knowledge distillation runs the teacher once, stores its outputs, and trains students from the stored table. This repository studies where a quantizer should spend the bits of that table, and which part of the stored signal a student uses.

The codec subtracts the centroid of a conditioning state (the class label, a corrected label, or a cluster), projects the residual with PCA, rotates it at random, and stores 2 bits per coordinate.

**What we find** (numbers are generated from [`artifacts/`](artifacts/) and checked by `scripts/check_paper_parity.py`):

- **What a label is worth.** An ideal code gains at most $\log_2 K$ = 6.6 bits per image from knowing one of 100 classes. On 15 public networks, a residual vector quantizer with 256 words gains 3 to 7 bits, and a scalar code with optimized bit allocation gains 28 to 246. With fewer codewords than classes the value jumps, close to a sharp bound that we prove for optimized codebooks.
- **The gain from conditioning is predictable.** It depends on the within-class energy fraction and the distribution of feature norms. On 15 public CIFAR-100 networks from five families, evaluated with criteria fixed in advance, the median error is 0.34% (maximum 1.71%), against 12.6% (90.6%) for the simple estimate $1/\rho_r$. Nothing is fitted. Over 23 checkpoints of our own training runs it is 0.60% (3.60%). The gain can shrink while neural collapse deepens, and the predictor follows that too.
- **At low rates, condition before PCA.** On ResNet-32×4 at ranks 8 to 32 this lowers training KL by 17 to 22× relative to a global code. At least 97% of the reduction in truncation error over post-PCA conditioning is class-centroid energy that PCA would have dropped.
- **A conditioning state has a value and a price.** It pays when the scalar bits it saves, $\frac{r}{2}\log_2 G$, exceed $H(S\mid Y)$. For corrupted labels this leads to an exception index that keeps clean-label fidelity at up to 40% corruption (1.7 bits per row at 10%).
- **Class-blind scalar tables show no gain for students. Tables that keep the class means do better.** We fixed eight targets, three new seeds and five predictions in [`artifacts/prereg_final_matrix.json`](artifacts/prereg_final_matrix.json), trained 48 students, and evaluated them on the CIFAR-100 test set once. (An early phase of the project had used that test set for other methods.) All five predictions hold on the test set; one of them (Pre-PCA above class means on ResNet-8×4) fails on the held-out images. Tables that keep the class means beat class-blind scalar tables in 47 of 48 comparisons at matched seeds. Against the class-blind code with optimized bit allocation, the lead of the label-conditioned scalar code is 2.47 points on ResNet-8×4 and 0.93 on ResNet-20, and three seeds do not resolve the second. In an exploratory analysis, classes whose means the class-blind code distorts more lose more accuracy.

  | Stored target | Size (KiB) | R32×4→R8×4 | R56→R20 |
  | :--- | ---: | ---: | ---: |
  | No teacher | 0 | 71.96 ± 0.46 | 67.99 ± 0.61 |
  | Class means only | 10 | 73.95 ± 0.33 | 67.03 ± 0.56 |
  | Scalar, class-blind | 197 | 70.54 ± 0.30 | 66.32 ± 0.45 |
  | Scalar, class-blind, optimized allocation | 198 | 71.74 ± 0.24 | 67.83 ± 0.63 |
  | Scalar, class means kept, blind basis | 207 | 74.18 ± 0.23 | 68.56 ± 0.21 |
  | Scalar, label before PCA | 207 | 74.22 ± 0.08 | 68.76 ± 0.15 |
  | Residual VQ, no label | 298 | 74.48 ± 0.33 | 68.91 ± 0.39 |
  | Residual VQ, label | 307 | 74.75 ± 0.18 | 69.39 ± 0.21 |

  Test top-1, mean and standard deviation over three seeds. On ResNet-56→ResNet-20 the gain over no teacher is not resolved by three seeds. On ResNet-32×4→ResNet-8×4 the 10 KiB table of class means already gives most of the gain.
- **The label is not the only way to keep the class.** A residual vector quantizer without labels and the label-conditioned scalar code reach similar mean accuracy on both pairs. Three seeds do not resolve a difference.
- **A metric that failed its test.** A within-class logit cosine ordered eight ResNet-20 runs almost perfectly, so we locked its predictions for later runs in [`artifacts/prereg_student_ranking.json`](artifacts/prereg_student_ranking.json). Two hypotheses failed (PR1, PR5) and the one about Pre-PCA beating the class-blind code held (PR4). The other two (PR2, PR3) need two arms that are still to be trained; on the five finished arms they fail too. The metric ignores damage to the class means.
- **Without labels, bit width trades against rank.** For BGE-large at 32 bytes per sentence the theory selects 2 bits at rank 128. The students match those trained on an 8× larger FP16 cache.

Limits: the main student comparison has three seeds and one teacher per pair, other student comparisons use one seed, the largest KL ratios come from teachers that nearly interpolate their training set, and ImageNet-1K has not been run.

---

## Standalone Reference Implementation

See [`ctq_reference.py`](ctq_reference.py) for a self-contained PyTorch reference implementation covering global 1/2-bit coding, Post-PCA and Pre-PCA class-residual coding, exact 1-bit `min_kl` routing, exact orthogonal dual feature loss (`matrix_exp`, zero inference parameters), and Z-KD readout, unit-tested for numerical parity with [`src/simhash_csd/core.py`](src/simhash_csd/core.py).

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

# 3. Low-rate student arms, then score the locked predictions (predict_student_ranking.py --score)
python scripts/run_breakthrough_probes.py --stage r32x4_lowrate_prepca --seeds 42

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
├── src/simhash_csd/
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
│   ├── template.tex                      # Main manuscript and Appendices F–H (\ifanonymous toggle)
│   ├── appendices_theory.tex             # Complete proofs & byte ledger (Appendices A–E)
│   ├── references.bib                    # Bibliography
│   ├── template.pdf                      # Compiled PDF
│   └── fig*.pdf                          # Generated vector figures
└── tests/                                # Unit tests covering codecs, Pre-PCA, min_kl, streaming mixed-bit & parity
```

## License

MIT License. See [LICENSE](LICENSE) for details.
