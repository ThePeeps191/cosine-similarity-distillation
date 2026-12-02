# SimHash-CSD: Teacher-Free Knowledge Distillation via 1-Bit Relational Sketches and Bussgang-Procrustes Recovery

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)
[![Tests](https://img.shields.io/badge/pytest-42%20passed-brightgreen.svg)](tests/)

**SimHash-CSD** eliminates the teacher model from the student training loop by compressing centered teacher intermediate representations into compact **1-bit orthonormal SimHash sketches** (8 bytes/image at `r=64`, or 16 bytes/sentence at `r=128`) in a single offline pass using QR-orthogonal blocks (or variance-preserving `PCA+RandOrth` when `r < C_T`). During student training, the **exact same 1-bit sketch table** drives a **dual-geometry objective**: (1) **Charikar relational Gram alignment** shaping batch-local pairwise angles, and (2) a training-only **Stiefel-regularized Bussgang-Procrustes linear head** (discarded at inference) minimizing `sqrt(2/pi)`-calibrated squared error against `b_i / sqrt(r)` to recover the continuous teacher subspace across samples. This requires **zero online teacher forwards**, **zero teacher GPU memory**, **zero extra inference parameters**, and **zero teacher logits**.

---

## Key Highlights (3 to 5 Seeds, Mean ± Std)

| Benchmark | Student-only | Online Logit / Feature KD | Online Relational SP / CRD / RKD | **SimHash-CSD + Bussgang (Ours, 1-bit)** | Storage Compression | Speedup |
|---|---|---|---|---|---|---|
| **CIFAR-100 (5 seeds)** (`ResNet-56 -> ResNet-20`, 200 ep) | 69.04 ± 0.46% | 70.56% *(KD)* / 70.91% *(DKD)* / 71.03% *(FitNet)* / 71.39% *(DIST)* | 70.56% *(SP)* / 70.11% *(CRD)* / 69.33% *(RKD)* | **71.08 ± 0.20%** *(beats SP `+0.52pp p=0.0055`, KD `+0.52pp p=0.0132`, CRD `+0.97pp p=0.0001`, Rel-Only `+0.53pp p=0.0050`, BG-Only `+0.61pp p=0.0013`; TOST equiv. to FitNet/DKD)* | **390.6 KB** (**8.6×** smaller) | **1.78–2.21×** |
| **Headless NLP (5 seeds)** (`335M BGE-large [1.25 GB] -> 11.2M BERT-mini`) | 54.46 *(STS-B ρ)* | 61.03 *(Proj-MSE)* / 64.15 *(Cos-MSE)* | 68.63 *(Online SP)* / 68.99 *(FP32 Oracle)* | **69.87 ± 0.69** *(PCA+RandOrth Dual; beats Online SP `+1.24 p=0.033`, INT8 `+2.80 p=0.0093`, BG-Only `+2.75 p=0.0004`, FP32 Oracle `+0.88`)* | **781.3 KB** (**1,676×** vs teacher; **256×** vs FP32) | **8.4×** (`>1 GB` mem saved) |
| **Cross-Arch 1** (`ResNet-56 [C=64] -> VGG-8 [C=512]`, 100 ep) | 70.95 ± 0.13% | 74.18 ± 0.30% *(KD)* | - | **73.27 ± 0.22%** *(TTA **73.60%**, +2.32pp, surpasses teacher at half `r=128` storage)* | **390.6 KB** (**8.6×** smaller) | **1.64×** |
| **Cross-Arch 2** (`ResNet-32x4 [28.4 MB] -> MobileNetV2`, 100 ep) | 71.15 ± 0.30% | 72.74% *(KD)* / 72.39% *(DIST)* | - | **72.38 ± 0.11%** *(TTA **72.19%** leads DIST/KD, 3× lower std vs Rel-Only)* | **390.6 KB** (**74.5×** smaller) | **2.20×** |
| **27× Capacity Gap** (`ResNet-32x4 [28.4 MB] -> ResNet-20`, 100 ep) | 68.38 ± 0.53% | 68.78% *(tuned KD)* / 69.34% *(DIST)* | 68.69 ± 0.26% *(DKD)* | **69.08 ± 0.25%** *(PCA+RandOrth Rel-Only, TTA **69.51%**, beats Sparse-12 `+1.77pp p=0.0034`)* | **390.6 KB** (**74.5×** smaller) | **3.06–3.20×** |
| **STL-10 64×64** (`ResNet-56 [81.30%] -> ResNet-20`, 150 ep) | 81.05 ± 0.20% | 82.48 ± 0.29% *(KD)* | 82.63 ± 0.30% *(SP)* | **82.63 ± 0.19%** *(+1.58pp `p=0.0006`, beats KD & teacher `+1.33pp`, ties SP)* | **39.1 KB** (**85.5×** smaller) | **1.49–2.27×** |
| **Transfer Probe** (`CIFAR-100 -> STL-10` linear probe) | 62.15% | 63.01% *(KD)* | 63.15% *(SP)* | **62.92%** *(+2.96pp over Sparse-12 Logits)* | **390.6 KB** | - |

### Core Theoretical & Empirical Findings
- **Uniform Non-Asymptotic Bit-Budget Dominance (Theorem 1):** For any `b`-bit continuous orthogonal sketch (`b >= 3`), the exact non-asymptotic pairwise MSE of 1-bit SimHash is strictly lower than that of noiseless `b`-bit continuous projection uniformly across all pairs of unit vectors whenever `B <= [b - (pi^2/4)(1 + 2/C_T)] C_T`. Empirically, 1-bit SimHash outperforms iso-storage INT8 sketches across both vision (`+1.62pp` over 3 seeds on CIFAR-100, `p = 0.0073`, at 20% less storage) and language (`+2.80` STS-B Spearman across 5 seeds on 1024-d `BGE-large` embeddings, `p = 0.0093`, at half the storage).
- **Bussgang-Procrustes 1-Bit Subspace Recovery (Theorem 2):** Under an isotropic Gaussian margin model, the normalized 1-bit sketch decomposes orthogonally as `b / sqrt(r) = sqrt(2 / (pi * eta_r)) z + xi`, giving the closed-form Bayes-optimal scale `alpha* = sqrt(2/pi) ~= 0.7979`, exact Stiefel Procrustes equivalence to the unquantized teacher projection `u^T R`, and `O(sqrt(C_S / N))` multi-sample denoising (verified empirically: `cos = 0.9835` and `4.5×` lower Gram MAE on ResNet-56; `cos = 0.9802` on BGE-large). Maximizing recoverable teacher variance `2/pi * eta_r` while equalizing per-bit variances is achieved by `PCA+RandOrth` (`R = P_PCA Q_rand`).
- **Dual-Geometry Synergy Across Vision and Language:** On CIFAR-100 (`390.6 KB`), combining Charikar relational alignment with Stiefel-regularized Bussgang-Procrustes jumps `+0.53pp` above Rel-Only (`p = 0.0050`) and `+0.61pp` above Bussgang-Only (`p = 0.0013`) to `71.08 ± 0.20%`, significantly surpassing both live Online SP (`70.56%`, `p = 0.0055`) and Online Hinton KD (`70.56%`, `p = 0.0132`). On 335M headless `BGE-large` (`781.3 KB`, `1,676×` compression), the same synergy reaches `69.87 ± 0.69` STS-B Spearman, significantly surpassing live Online `BGE-large` SP (`68.63 ± 0.53`, `p = 0.033`, `8.4×` faster), Rel-Only (`68.32`, `p = 0.041`), and Bussgang-Only (`67.13`, `p = 0.0004`).
- **Capacity-Gap Regime Boundary & Privacy Audits:** Controlled ablations confirm soft Stiefel regularization (`gamma = 1.0`) outperforms both unconstrained projection (`-0.81pp`) and exact Newton-Schulz projection (`-1.14pp`). Under a `27×` capacity gap with a heavily neural-collapsed teacher (`ResNet-32x4`, `mu_intra = 0.868`), pure relational `PCA+RandOrth` (`69.08% / 69.51% TTA`) avoids coordinate-matching rigidity. Linear Ridge and 2-layer MLP inversion audits cover 18 `(r, quantization)` settings.

---

## How Dual-Geometry SimHash-CSD Works

```python
# Phase 1: One-Time Offline Sketching (Teacher, mu_T, and R permanently discarded afterward)
f_T_centered = F.normalize(f_T - f_T.mean(dim=0, keepdim=True), p=2, dim=1)
R            = make_pca_rand_orth_matrix(f_T_centered, r)[0] if r < C_T else make_random_matrix(C_T, r, orthogonal=True)
sketches     = packbits(f_T_centered @ R >= 0)                            # 8 B/image (r=64) or 16 B/sentence (r=128)

# Phase 2: Teacher-Free Dual-Geometry Student Training (0 teacher forwards, 0 extra test params, any C_S != C_T)
f_S_centered = F.normalize(f_S - ema_mean_S, p=2, dim=1)
G_S          = f_S_centered @ f_S_centered.T                              # (B, B) student cosine Gram
G_T_hat      = torch.sin((math.pi / 2.0) * (B_signs @ B_signs.T) / r)     # Branch A: Charikar angular estimator
L_rel        = tau * KL(softmax(G_T_hat_off / tau) || softmax(G_S_off / tau)) + MSE(G_S_off, G_T_hat_off)
L_bp         = ((math.sqrt(2.0 / math.pi) * (f_S_centered @ W) - B_signs / math.sqrt(r)) ** 2).sum(dim=1).mean()
L_bp        += gamma * stiefel_orth_penalty(W)                            # Branch B: W (C_S x r) discarded at test time
loss         = CE(logits, labels) + lam_rel * L_rel + lam_bp * L_bp
```

---

## Quick Start (Apple Silicon MPS / CUDA / CPU)

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation

uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 1. Verify all 42 unit tests and module imports (CPU, ~4s)
pytest tests/ -v
python scripts/check_imports.py

# 2. Verify exact byte-level storage calculations (no GPU needed)
python scripts/storage_audit.py

# 3. Train ResNet-56 teacher and run quantitative Linear + MLP privacy audit
python -m simhash_csd.trainer --mode teacher --teacher resnet56 --epochs 200 --seed 42
python -m simhash_csd.trainer --mode privacy --teacher resnet56

# 4. Run Dual SimHash-CSD + Bussgang-Procrustes multi-seed benchmarks (CIFAR-100, VGG-8, MobileNetV2, STL-10, NLP)
python scripts/run_bussgang_multiseed.py --stage all
python scripts/run_frontier_experiments.py --stage all
python scripts/run_nlp_bussgang.py
python scripts/run_stiefel_sweep.py

# 5. Run full baseline suite (Online KD/SP/CRD/RKD/DKD/DIST/FitNet, Bit-Budget proof, ViT-B/16)
python scripts/run_cifar_benchmarks.py --stage main --epochs 200 --seeds 42 123 456
python scripts/run_tier_b.py --stage all
python scripts/run_tier_c.py --stage all
python scripts/run_nlp_bge_bench.py

# 6. Single-shot ImageNet-1K (ResNet-34 -> ResNet-18, r=128 PCA+RandOrth Dual Bussgang) on Colab Pro A100
python scripts/run_imagenet_colab.py --stage preflight --data-dir /content/imagenet
python scripts/run_imagenet_colab.py --stage all --data-dir /content/imagenet --epochs 100

# 7. Regenerate all 7 publication-grade 300-dpi figures directly from results/*.json
python scripts/generate_method_diagram.py
python scripts/generate_figures.py

# 8. Compile the LaTeX paper to PDF (requires tectonic or pdflatex + bibtex)
tectonic paper/template.tex
```

---

## Repository Structure

```text
cosine-similarity-distillation/
├── pyproject.toml                       # Package metadata and pytest configuration
├── requirements.txt                     # Python dependencies
├── main.py                              # Turnkey end-to-end SimHash-CSD entry point
├── src/
│   └── simhash_csd/
│       ├── __init__.py                  # Public package exports
│       ├── config.py                    # Hardware-adaptive Config (CUDA > Apple MPS > CPU)
│       ├── core.py                      # QR-orth, PCA+RandOrth, 1-bit SimHash, Charikar, BussgangProjector, RKD/DIST/DKD/CRD, privacy audit
│       ├── models.py                    # CIFARResNet (20/56/110/8x4/32x4), VGG-8-BN, MobileNetV2-CIFAR
│       ├── data.py                      # Vectorized GPU/MPS CIFAR-100 loader + SimHash-LSH micro-cluster batching
│       ├── trainer.py                   # Unified teacher/student trainer for all online and offline methods
│       ├── plotting.py                  # Core publication plotting primitives
│       └── utils.py                     # Multi-backend seeding, memory cleanup, exact byte accounting
├── scripts/
│   ├── run_bussgang_multiseed.py        # 5-seed Table 1 Dual Bussgang, 3-seed Bussgang-Only, VGG-8, MobileNetV2, Cap-Gap
│   ├── run_frontier_experiments.py      # PCA+RandOrth Cap-Gap, STL-10 Dual Bussgang, Headless NLP PCA+RandOrth Dual & BG-Only
│   ├── run_nlp_bussgang.py              # 5-seed Dual Bussgang on 335M BGE-large -> 11.2M BERT-mini
│   ├── run_stiefel_sweep.py             # Controlled Stiefel penalty, exact Newton-Schulz, and lambda_BP sweeps
│   ├── run_bussgang_ablation.py         # 100-epoch Bussgang loss / scale / orthogonality ablations
│   ├── run_imagenet_colab.py            # Production Colab Pro A100 ImageNet-1K runner (ResNet-34 -> ResNet-18, atomic checkpoints)
│   ├── run_cifar_benchmarks.py          # Resumable multi-stage CIFAR-100 benchmark orchestrator
│   ├── run_nlp_bge_bench.py             # Baseline headless NLP distillation benchmark (Online SP, FP32 Oracle, INT8, Reimers MSE)
│   ├── run_stl10_bench.py               # STL-10 (64x64) benchmark and CIFAR-100 -> STL-10 transfer probing
│   ├── run_vit_and_ensemble.py          # Headless ViT-B/16 diagnostic, multi-teacher ensembles, MPS profiler
│   ├── run_tier_b.py                    # 3-seed Bit-Budget proof, adapted ViT-B/16, Online DIST/DKD, MobileNetV2
│   ├── run_tier_c.py                    # Table 1 RKD/DIST/DKD, 5-seed TOST equivalence, tuned KD audit
│   ├── generate_figures.py              # Generates all 7 paper figures directly from results/*.json
│   ├── generate_method_diagram.py       # Generates Figure 1 two-phase architecture overview diagram
│   ├── storage_audit.py                 # Exact byte-accurate storage audit across all methods
│   └── check_imports.py                 # Verifies all library and script imports
├── paper/
│   ├── template.pdf                     # Compiled 22-page preprint PDF (Algorithm 1 and Appendix proofs of Theorems 1 & 2)
│   ├── template.tex                     # Full LaTeX paper (Prop. 1, Lemma 1, Theorems 1 & 2, 7 figures, 7 tables)
│   ├── references.bib                   # Complete bibliography (26 references)
│   └── fig_*.png                        # 7 generated 300-dpi publication figures
└── tests/                               # 42 unit tests covering math, bit-packing, PCA+RandOrth, Bussgang-Procrustes, privacy
```

## License

MIT License. See [LICENSE](LICENSE) for details.
