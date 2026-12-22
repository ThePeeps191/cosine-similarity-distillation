# Condition, Then Quantize: Geometric Laws of Bit Allocation in Offline Distillation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)
[![Tests](https://img.shields.io/badge/pytest-69%20passed-brightgreen.svg)](tests/)

Offline knowledge distillation replaces a live teacher with a stored target table, turning distillation into a rate-distortion problem: **where do standard quantizers spend their bits, and what does the student actually use?**

We establish one unifying geometric law covering both supervised classifiers and headless foundation models:

$$\mathcal{E} = \underbrace{(1 - \eta_r)}_{\text{PCA truncation}} + \underbrace{\eta_r (\rho_r + \varepsilon_\mu) D_b}_{\text{conditioned quantization}}, \qquad \Gamma(b) = \eta_{\beta/b}(1 - D_b)$$

- **Class-Conditional Bit & Subspace Allocation (P1–P2):** Trained classifiers concentrate $65\%$--$86\%$ of penultimate feature energy in between-class centroids already identified by the training label. Subtracting INT8 centroids before 2-bit Lloyd--Max quantization scales MSE by the within-class energy fraction $\rho_r$ and finite-rank Haar norm geometry—predicting measured 2-bit gains within **$0.13\%$--$0.44\%$** across 6 teacher caches (including ViT-B/16) and **$0.60\%$ median ($3.60\%$ max)** across **23 longitudinal training checkpoints** with **zero fitted parameters** (including non-monotone drops where classical $\mathrm{NC}_1$ falls while compression gain shrinks).
- **Low-Rate Pre-PCA Breakaway ($r < \min(d, K-1)$):** Subtracting full-$d$ INT8 centroids *before* fitting the residual PCA basis scales down both truncation and quantization by $\rho_{\mathrm{full}}$, cutting CIFAR-100 ResNet-32$\times$4 standardized readout KL by **$20.9\times$--$22.4\times$** over global 2-bit coding at $2.2$--$4.2$\,B/img ($r \in \{8, 16\}$) and scaling ImageNet-1K ($K=1000$) to **$39.8$\,MiB (1-view)** / **$75.5$\,MiB (4-crop)** vs.\ $2.44$--$9.77$\,GiB for FP16 logits.
- **Label-Reliability Failure & Exact 1-Bit Routing (P3):** Stronger collapse raises both clean gain and sensitivity to conditioning label error—on ResNet-32$\times$4, $5\%$ label noise still gives $2.19\times$ lower feature MSE while making predictive Z-KL $2.1\times$ *worse*. Appending a single `min_kl` routing bit per row ($+0.125$\,B/row) guarantees pointwise dominance ($0/45{,}000$ violations), cutting noisy Z-KL $9.8\times$ and dominating every held-out teacher-confidence quartile.
- **Headless Spectral Rate-Distortion Law (P4):** For label-free teachers ($\rho_r = 1$), $\sqrt{\Gamma(b)} = \sqrt{\eta_{\beta/b}(1 - D_b)}$ predicts full-space cosine within **$0.0001$--$0.0090$** across 16 equal-byte configs with zero fitted parameters—explaining both BGE-large's sharp 2-bit optimum ($70.52$ STS-B Test Spearman at $1.53$\,MiB, matching $8\times$ larger FP16 PCA-128 at $7.0\times$ live speed) and STL-10's collapse-bounded plateau ($81.80\%$--$82.45\%$ across all codecs).
- **What Students Actually Use (P5–P6):** Instance-level within-class residuals are essential (destroying them via centroids, class means, or within-class shuffling drops accuracy $2.0$--$3.8$\,pp below intact caches). Above the fidelity threshold, consumer geometry (unified feature + readout decoding from one sketch) drives larger student gains than further reducing training KL.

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

# 1. Verify all 69 unit tests and 23 active module imports (CPU, ~25s)
pytest tests/ -v
python scripts/check_imports.py

# 2. Verify zero-parameter theory, certificates, and regenerate all 8 paper figures (CPU)
python main.py

# 3. Run breakthrough causal probes (BGE equal-MSE, R32x4 low-rate Pre-PCA, R56 breakthroughs)
python scripts/run_breakthrough_probes.py --stage all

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

# 6. Compile the LaTeX paper (9 main pages + Appendices A–H, zero warnings)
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
│   ├── generate_icml_figures.py          # Generates all 8 300-dpi paper & appendix figures from artifacts/*.json
│   ├── run_cifar_cuda_port_check.py      # Cloud-GPU pre-flight FP32/BF16 port check
│   ├── run_imagenet_colab.py             # Memory-safe streaming ImageNet-1K suite (Pre-PCA + min_kl + mixed-bit)
│   ├── check_imports.py                  # Verifies all 23 active library and script imports
│   └── archive/                          # Archived Phase-1/2 exploration scripts
├── artifacts/                            # Tracked summary JSONs & auditable 74.5 KiB STL-10 sketch
├── docs/CLOUD_GPU_RUNBOOK.md             # Preregistered cloud GPU runbook (CIFAR port check + ImageNet-1K)
├── paper/
│   ├── template.tex                      # Main manuscript (9 main pages + Appendices F–H; \ifanonymous toggle)
│   ├── appendices_theory.tex             # Complete proofs & byte ledger (Appendices A–E)
│   ├── references.bib                    # Bibliography (55 references)
│   ├── template.pdf                      # Compiled 18-page PDF (0 errors, 0 warnings)
│   └── fig*.png                          # 8 generated 300-dpi publication figures
└── tests/                                # 69 unit tests covering codecs, Pre-PCA, min_kl, streaming mixed-bit & parity
```

## License

MIT License. See [LICENSE](LICENSE) for details.
