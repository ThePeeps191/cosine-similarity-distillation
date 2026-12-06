# SimHash-CSD: Teacher-Free Knowledge Distillation via 1-Bit Relational Sketches and Bussgang-Procrustes Recovery

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)
[![Tests](https://img.shields.io/badge/pytest-52%20passed-brightgreen.svg)](tests/)

**SimHash-CSD** eliminates the teacher model from the student training loop by compressing centered teacher intermediate representations into compact **1-bit orthonormal SimHash sketches** (8 bytes/image at `r=64`, or 16 to 32 bytes/sentence at `r=128` to `256`) in a single offline pass using QR-orthogonal blocks (or variance-preserving `PCA+RandOrth` when `r < C_T`). During student training, the **exact same 1-bit sketch table** drives a **dual-geometry objective**: (1) **Charikar relational Gram alignment** shaping batch-local pairwise angles, and (2) a training-only **Stiefel-regularized Bussgang-Procrustes linear head** (discarded at inference) using scale-free cosine alignment (`orth_cos`, selected on 5k CIFAR-100 validation with zero `alpha*` constant) or `sqrt(2/pi)`-calibrated MSE (`orth_mse`) against `b_i` to recover the continuous teacher subspace across samples. This requires **zero online teacher forwards**, **zero teacher GPU memory**, **zero extra inference parameters**, and **zero teacher logits**.

---

## Key Highlights (3 to 5 Seeds, Mean ± Std)

| Benchmark | Student-only | Online Logit / Feature KD | Online Relational / FP32 Oracles | **SimHash-CSD + Bussgang (Ours, 1-bit)** | Storage Compression | Speedup |
|---|---|---|---|---|---|---|
| **CIFAR-100 Matched Fresh-5 (Final-Ep Top-1)** (`ResNet-56 -> ResNet-20`, 200 ep, seeds `2025--2029`) | 68.83 ± 0.25% | 70.39% *(KD)* / 70.74% *(DKD)* / 70.87% *(FitNet)* / 71.14% *(DIST)* | 70.20% *(SP)* / 71.12% *(Off. FP32-Dual)* / 71.04% *(Onl. FP32-Dual)* | **70.91 ± 0.18%** *(Best **71.00%**; beats matched Rel-Only `69.94% p=0.0012`, SP `70.20% p=0.0052`, KD `70.39% p=0.0063`)* | **390.6 KB** (**8.6×** vs teacher; **32×** vs FP32) | **1.73–2.19×** |
| **CIFAR-100 Standard 240-ep CRD Protocol (3 seeds, Final-Ep)** (`BS=64, lr=0.05, MultiStep [150,180,210]`) | 68.84 ± 0.54% | 69.82% *(KD)* / 70.88% *(DIST)* / 70.87% *(DKD β=2)* | 69.86% *(CRD)* / 70.02% *(SP)* | **70.61 ± 0.26%** *(Best **70.98%**, TTA **70.65%**; beats Rel-Only `69.60% p=0.0068`, KD `p=0.025`, CRD `p=0.041`, edges SP `p=0.0505`)* | **390.6 KB** (**8.6×** smaller) | **1.76–1.93×** (`2.22×` vs steady-state CRD) |
| **Headless NLP (5 unified-MPS seeds, STS-B dev-selected)** (`335M BGE-large [1.25 GB] -> 11.2M BERT-mini`) | 54.46 *(Sp)* / 56.55 *(Pr)* | 60.82 *(Proj-MSE)* / 60.44 *(FP32-Stiefel-1024)* | 68.43 / 70.17 *(Online SP)* / 71.84 / 71.78 *(FP32 PCA-Dual)* | **70.51 ± 0.59 Sp / 70.62 ± 0.56 Pr** *(beats Online SP `+2.08 Sp p=0.0015`, INT8 `+2.95 Sp p=0.011 / +2.40 Pr p=0.015`, 92.3% of FP32 PCA-Dual)* | **1.53 MB** (**838×** vs teacher; **128×** vs FP32) | **7.47×** (`>1 GB` mem saved) |
| **Cross-Arch 1** (`ResNet-56 [C=64] -> VGG-8 [C=512]`, 100 ep) | 70.95 ± 0.13% | 74.18 ± 0.30% *(KD)* | - | **73.63 ± 0.09%** *(Final `73.48%`, TTA **73.69%**, leads all logit-free methods; beats Rel-Only `+0.49pp p=0.013`)* | **390.6 KB** (**8.6×** smaller) | **1.66×** |
| **Cross-Arch 2** (`ResNet-32x4 [28.4 MB] -> MobileNetV2`, 100 ep) | 71.15 ± 0.30% | 72.74% *(KD)* / 72.39% *(DIST)* | - | **72.75 ± 0.15%** *(Final `72.70%`, TTA **72.42%**, beats Online DIST `+0.36pp p=0.036` & matches KD)* | **390.6 KB** (**74.5×** smaller) | **2.23×** |
| **27× Capacity Gap** (`ResNet-32x4 [28.4 MB] -> ResNet-20`, 100 ep) | 68.38 ± 0.53% | 68.78% *(tuned KD)* / 69.34% *(DIST)* | 68.69 ± 0.26% *(DKD)* | **68.79 ± 0.29%** *(val-selected Dual `orth_cos`, TTA **69.15%**; Rel-Only PCA+RandOrth **69.08% / 69.51% TTA**)* | **390.6 KB** (**74.5×** smaller) | **3.06–3.65×** |
| **STL-10 64×64** (`ResNet-56 [81.30%] -> ResNet-20`, 150 ep) | 81.05 ± 0.20% | 82.48 ± 0.29% *(KD)* | 82.63 ± 0.30% *(SP)* | **82.68 ± 0.27%** *(val-selected `orth_cos`, +1.63pp `p=0.0015`, beats KD & teacher `+1.38pp`, ties SP `p=0.84`)* | **39.1 KB** (**85.5×** smaller) | **1.43–2.27×** |
| **Transfer Probe** (`CIFAR-100 -> STL-10` linear probe) | 62.15% | 63.01% *(KD)* | 63.15% *(SP)* | **62.92%** *(+2.96pp over Sparse-12 Logits)* | **390.6 KB** | - |

### Core Theoretical & Empirical Findings
- **Pairwise Bit-Budget Dominance Against Normalized Continuous Sketches (Proposition 2 & Theorem 1):** Against the practical *normalized* continuous orthogonal cosine estimator `c_norm`, 1-bit SimHash lowers first-order variance whenever `theta*(pi - theta) / sin^2(theta) < kappa(C_T) * (b - B / C_T)` with exact `kappa(C_T) = C_T^2 / ((C_T - 1)(C_T + 2))`, covering **99.43%** of mini-batch KL softmax weight on CIFAR-100 ResNet-56 (`4.91x` lower softmax-weighted MSE than normalized INT8 `r=8`) and **96.91%** of KL softmax weight on BGE-large (`3.21x` lower softmax-weighted MSE for `1.53 MB` `PCA+RandOrth r=256` vs larger `1.62 MB` INT8 `r=32`), paired with a non-asymptotic uniform MSE sufficient condition against unnormalized projections (Theorem 1).
- **Bussgang-Procrustes Subspace Recovery (Proposition 3):** Combining Bussgang's theorem and soft Stiefel regularization motivates recovering continuous teacher subspaces (`cos = 0.9835`, `4.5x` lower Gram MAE on ResNet-56; `cos = 0.9802` on BGE-large) from the exact same 1-bit table at zero extra storage bytes. On strict 45k/5k CIFAR-100 validation selection, the top three variants tie within validation noise (`71.85–71.87%`); choosing the simplest compact option (`orth_cos`, `r=64, lam=5`, zero `alpha*`) reaches **`70.91 ± 0.18%` Final-Epoch** across 5 matched fresh unseen seeds (`2025--2029`), beating matched Rel-Only (`+0.98pp, p=0.0012`), Online SP (`+0.71pp, p=0.0052`), and Online KD (`+0.52pp, p=0.0063`), and replicates at `70.61 ± 0.26%` Final-Epoch (`70.98%` Best) under the standard 240-epoch CRD protocol.
- **Leak-Free Cross-Modal Headless NLP + Fair FP32 Oracles:** With all epoch checkpointing and hyperparameter selection performed strictly on STS-B dev across 5 unified Apple M6 MPS seeds (`17.9 s/ep`), `PCA+RandOrth Dual` (`r=256, 1.53 MB, 838x` smaller) reaches `70.51 ± 0.59` Test Spearman and `70.62 ± 0.56` Test Pearson, beating live Online `BGE-large` SP (`68.43 / 70.17`, `+2.08 Sp p=0.0015`, `7.47x` faster) and larger iso-storage INT8 (`67.56 / 68.22`, `p <= 0.015` on both metrics), recovering 92.3–92.4% of the `195.3 MB` FP32 PCA-Dual ceiling (`71.84 / 71.78`), and diagnosing why 1024-d Projector-MSE fails (`C_S=256 < C_T=1024` rank bottleneck).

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
L_bp         = (1.0 - F.cosine_similarity(f_S_centered @ W, B_signs, dim=1)).mean()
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

# 1. Verify all 52 unit tests and module imports (CPU, ~18s)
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

# 6. Cloud GPU Pre-Flight (CIFAR-100 CUDA FP32/BF16 port check) & ImageNet-1K Suite (see docs/CLOUD_GPU_RUNBOOK.md)
python scripts/run_cifar_cuda_port_check.py --work-dir /tmp/cuda_port_check --preset fast --compare-bf16
python scripts/run_imagenet_colab.py --stage diagnose --data-dir /data/imagenet --work-dir /out/imagenet
python scripts/run_imagenet_colab.py --stage profile_gpu --work-dir /out/imagenet --r 128 --batch-size 256
python scripts/run_imagenet_colab.py --stage pilot --data-dir /data/imagenet --work-dir /out/imagenet
python scripts/run_imagenet_colab.py --stage suite --data-dir /data/imagenet --work-dir /out/imagenet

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
│   ├── extract_final_epoch_tables.py    # Zero-cost Final-Epoch aggregator for Tables 3 & 6A from existing history JSONs
│   ├── run_cifar_cuda_port_check.py     # Cloud-GPU pre-flight: Table 2 CIFAR-100 strict FP32 vs BF16 port verification
│   ├── run_imagenet_colab.py            # Complete ImageNet-1K cloud-GPU suite (diagnostics, GPU profiler, crop-mismatch pilot, priority suite)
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
├── docs/
│   └── CLOUD_GPU_RUNBOOK.md             # Step-by-step cloud NVIDIA GPU runbook (CIFAR port check + ImageNet-1K suite)
├── paper/
│   ├── template.pdf                     # Compiled 25-page preprint PDF (Algorithm 1 and Appendix proofs of Propositions 1--3 and Theorem 1)
│   ├── template.tex                     # Full LaTeX paper (Prop. 1--3, Lemma 1, Theorem 1, 7 figures, 8 tables)
│   ├── references.bib                   # Complete bibliography (27 references)
│   └── fig_*.png                        # 7 generated 300-dpi publication figures
└── tests/                               # 52 unit tests covering math, bit-packing, PCA+RandOrth, Bussgang-Procrustes, privacy, cloud GPU suite
```

## License

MIT License. See [LICENSE](LICENSE) for details.
