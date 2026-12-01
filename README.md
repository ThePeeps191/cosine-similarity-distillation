# SimHash-CSD: Teacher-Free Relational Knowledge Distillation via 1-Bit Orthogonal Hyperplane Sketches

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)
[![Tests](https://img.shields.io/badge/pytest-38%20passed-brightgreen.svg)](tests/)

**SimHash-CSD** eliminates the teacher model from the student training loop by compressing centered teacher intermediate representations into compact **1-bit QR-orthogonal SimHash sketches** (8 bytes/image at `r=64`, or 32 bytes/sentence at `r=256`) in a single offline pass. During student training, mini-batch teacher pairwise cosine similarities are reconstructed directly from these binary sketches via **Charikar's angular estimator** and aligned with the student's centered cosine Gram matrix, requiring **zero online teacher forwards**, **zero teacher GPU memory**, **zero extra student parameters**, and **zero teacher logits**.

---

## Key Highlights (3 to 5 Seeds, Mean ± Std)

| Benchmark | Student-only | Online KD / DIST | Online SP / DKD / RKD | **SimHash-CSD (Ours, 1-bit)** | Storage Compression | Speedup |
|---|---|---|---|---|---|---|
| **CIFAR-100 (5 seeds)** (`ResNet-56 -> ResNet-20`, 200 ep) | 69.04 ± 0.46% | 70.56% *(KD)* / 70.91% *(DKD)* / 71.39% *(DIST)* | 70.56% *(SP)* / 70.11% *(CRD)* / 69.33% *(RKD)* | **70.55 ± 0.23%** *(TOST equiv. to SP `p=0.0051` & KD `p=0.0100`; beats CRD `+0.43pp`, `p=0.012`)* | **390.6 KB** (**8.6×** smaller) | **1.84–2.29×** |
| **Headless NLP (5 seeds)** (`335M BGE-large [1.25 GB] -> 11.2M BERT-mini`) | 54.46 *(STS-B ρ)* | 61.03 *(Proj-MSE)* / 64.15 *(Cos-MSE)* | 68.63 *(Online SP)* / 68.99 *(FP32 Oracle)* | **68.90 ± 1.01** *(99.4% of FP32 gain; +1.82 vs INT8, paired `p=0.023`)* | **1.53 MB** (**838×** vs teacher; **128×** vs FP32) | **6.63×** (`>1 GB` mem saved) |
| **Cross-Arch 1** (`ResNet-56 [C=64] -> VGG-8 [C=512]`, 100 ep) | 70.95 ± 0.13% | 74.18 ± 0.30% *(KD)* | - | **73.29 ± 0.08%** *(+2.34pp, surpasses teacher)* | **781.3 KB** (**4.3×** smaller) | **1.70×** |
| **Cross-Arch 2** (`ResNet-32x4 [28.4 MB] -> MobileNetV2`, 100 ep) | 71.15 ± 0.30% | 72.74% *(KD)* / 72.39% *(DIST)* | - | **72.39 ± 0.29%** *(+1.24pp, matches DIST)* | **390.6 KB** (**74.5×** smaller) | **2.28×** |
| **Large-Teacher Gap** (`ResNet-32x4 [28.4 MB] -> ResNet-20`, 100 ep) | 68.38 ± 0.53% | 68.78% *(tuned KD)* / 69.34% *(DIST)* | 68.69 ± 0.26% *(DKD)* | **69.05 ± 0.06%** *(+0.27pp over tuned KD, `p=0.032`)* | **781.3 KB** (**37.2×**; `r=64`: **74.5×**) | **3.54–3.70×** |
| **STL-10 64×64** (`ResNet-56 [81.30%] -> ResNet-20`, 150 ep) | 81.05 ± 0.20% | 82.48 ± 0.29% *(KD)* | 82.63 ± 0.30% *(SP)* | **82.43 ± 0.38%** *(+1.38pp, surpasses teacher)* | **39.1 KB** (**85.5×** smaller) | **2.27×** |
| **Transfer Probe** (`CIFAR-100 -> STL-10` linear probe) | 62.15% | 63.01% *(KD)* | 63.15% *(SP)* | **62.92%** *(+2.96pp over Sparse-12 Logits)* | **390.6 KB** | - |

### Core Findings
- **Uniform Non-Asymptotic Bit-Budget Dominance (Theorem 1):** For any `b`-bit continuous orthogonal sketch (`b >= 3`), the exact non-asymptotic pairwise MSE of 1-bit SimHash is strictly lower than that of noiseless `b`-bit continuous projection uniformly across all pairs of unit vectors whenever `B <= [b - (pi^2/4)(1 + 2/C_T)] C_T`. Empirically, 1-bit SimHash outperforms iso-storage INT8 sketches across both vision (`+1.62pp` over 3 seeds on CIFAR-100, `p = 0.0073`, at 20% less storage) and language (`+1.82` STS-B Spearman across 5 matched seeds on 1024-d `BGE-large` embeddings, paired `p = 0.023`).
- **Cross-Modal Headless Foundation-Model Distillation:** On 335M `BAAI/bge-large-en-v1.5` (`1.25 GB`, `C_T=1024`, zero classification head) distilled into 11.2M `BERT-mini` (`C_S=256`), `1.53 MB` of 1-bit sketches recovers **99.4%** of the `195.3 MB` FP32 oracle's gain (`54.46 -> 68.90 ± 1.01` STS-B Spearman), matches live Online `BGE-large` Relational SP (`68.63 ± 0.53`) at **6.63× faster epoch speed** and **>1 GB lower memory**, and beats learned-projector sentence-encoder MSE baselines (`61.03` / `64.15`) by **+4.74 to +7.87 Spearman** (`p < 1e-4`).
- **Formal 5-Seed Statistical Equivalence to Online SP & Online KD:** Across 5 seeds (`42, 123, 456, 789, 1024`), `r=64` SimHash-CSD (`70.55 ± 0.23%`, `+1.51pp` over baseline, `p = 0.0006`) passes Two One-Sided Tests (TOST, pre-specified margin `±0.50pp`) for equivalence to both full-precision Online SP (`70.56 ± 0.23%`, 95% CI `[-0.35, +0.33]pp`, **TOST `p = 0.0051`**, `2.07×` faster) and Online Hinton KD (`70.56 ± 0.29%`, 95% CI `[-0.40, +0.38]pp`, **TOST `p = 0.0100`**, `1.84×` faster), while outperforming Online RKD (`69.33%`, `+1.22pp`) and Online CRD (`70.11%`, `+0.43pp`, `p = 0.012`, `2.29×` faster).
- **Architecture-Agnostic & Logit-Free:** Requires zero learnable projectors (`0` extra params) and handles arbitrary channel mismatches (`C=64 -> C=512`, `C=256 -> C=64`, `C=768 -> C=64`, `C=1024 -> C=256`).
- **Quantitative Feature-Inversion & Embedding-Collapse Audits:** Benchmarks both closed-form Ridge and non-linear 2-layer MLP attackers across 18 `(r, quantization)` configurations, and reports measured `NC1` collapse metrics (`Tr(Sigma_W)/Tr(Sigma_B)`) on zero-shot vs. task-adapted ViT-B/16.

---

## How SimHash-CSD Works

```python
# Phase 1: One-Time Offline Sketching (Teacher permanently discarded afterward)
f_T_centered = F.normalize(f_T - f_T.mean(dim=0, keepdim=True), p=2, dim=1)
R            = make_random_matrix(C_T, r=64, seed=42, orthogonal=True)   # 4-byte seed
sketches     = packbits(f_T_centered @ R >= 0)                            # 8 bytes/image (390.6 KB on CIFAR-100)

# Phase 2: Teacher-Free Student Training (0 teacher forwards, 0 extra params, any C_S != C_T)
f_S_centered = F.normalize(f_S - ema_mean_S, p=2, dim=1)
G_S          = f_S_centered @ f_S_centered.T                              # (B, B) student cosine Gram
G_T_hat      = torch.sin((math.pi / 2.0) * (B_signs @ B_signs.T) / r)     # Charikar angular estimator
L_rel        = tau * KL(softmax(G_T_hat_off / tau) || softmax(G_S_off / tau)) + MSE(G_S_off, G_T_hat_off)
loss         = CE(logits, labels) + lambda_t * L_rel
```

---

## Quick Start (Apple Silicon MPS / CUDA / CPU)

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation

uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 1. Verify all 38 unit tests and module imports (CPU, ~4s)
pytest tests/ -v
python scripts/check_imports.py

# 2. Verify exact byte-level storage calculations (no GPU needed)
python scripts/storage_audit.py

# 3. Train ResNet-56 teacher and run quantitative Linear + MLP privacy audit
python -m simhash_csd.trainer --mode teacher --teacher resnet56 --epochs 200 --seed 42
python -m simhash_csd.trainer --mode privacy --teacher resnet56

# 4. Run full resumable multi-seed benchmarks (auto-selects CUDA > Apple MPS > CPU)
python scripts/run_cifar_benchmarks.py --stage ablations --epochs 100
python scripts/run_cifar_benchmarks.py --stage main --epochs 200 --seeds 42 123 456
python scripts/run_cifar_benchmarks.py --stage nextgen --epochs 200 --seeds 42 123 456
python scripts/run_cifar_benchmarks.py --stage cross_arch --epochs 100 --seeds 42 123 456
python scripts/run_cifar_benchmarks.py --stage large_teacher --epochs 100 --seeds 42 123 456

# 5. Standard CRD-protocol Table 1, STL-10, ViT-B/16, DIST/DKD/RKD/CRD, and Headless NLP
python scripts/run_crd_protocol.py --stage full
python scripts/run_stl10_bench.py --mode stl10 --epochs 150
python scripts/run_stl10_bench.py --mode transfer
python scripts/run_vit_and_ensemble.py --mode all
python scripts/run_tier_b.py --stage all
python scripts/run_tier_c.py --stage all
python scripts/run_nlp_bge_bench.py

# 6. Regenerate all 7 publication-grade 300-dpi figures directly from results/*.json
python scripts/generate_figures.py

# 7. Compile the LaTeX paper to PDF (requires tectonic or pdflatex + bibtex)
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
│       ├── core.py                      # QR-orthogonal R, 1-bit SimHash, Charikar, RKD/DIST/DKD/CRD, privacy audit
│       ├── models.py                    # CIFARResNet (20/56/110/8x4/32x4), VGG-8-BN, MobileNetV2-CIFAR
│       ├── data.py                      # Vectorized GPU/MPS CIFAR-100 loader + SimHash-LSH micro-cluster batching
│       ├── trainer.py                   # Unified teacher/student trainer for all online and offline methods
│       ├── plotting.py                  # Core publication plotting primitives
│       └── utils.py                     # Multi-backend seeding, memory cleanup, exact byte accounting
├── scripts/
│   ├── run_cifar_benchmarks.py          # Resumable multi-stage CIFAR-100 benchmark orchestrator
│   ├── run_crd_protocol.py              # Standard CRD-protocol pilot benchmark (240 ep, BS=64, lr=0.05 step decay)
│   ├── run_table1_upgrades.py           # Calibrated Table 1 Online DKD (beta=2), DIST (T^2), CRD (K=16k) & SimHash-Corr
│   ├── run_nlp_bge_bench.py             # Headless NLP distillation: 335M BGE-large (1.25 GB) -> 11.2M BERT-mini
│   ├── run_stl10_bench.py               # STL-10 (64x64) benchmark and CIFAR-100 -> STL-10 transfer probing
│   ├── run_vit_and_ensemble.py          # Headless ViT-B/16 diagnostic, multi-teacher ensembles, MPS profiler
│   ├── run_tier_b.py                    # 3-seed Bit-Budget proof, adapted ViT-B/16, Online DIST/DKD, MobileNetV2
│   ├── run_tier_c.py                    # Table 1 RKD/DIST/DKD, 5-seed TOST equivalence, tuned KD audit
│   ├── generate_figures.py              # Generates all 7 paper figures directly from results/*.json
│   ├── generate_method_diagram.py       # Generates Figure 1 two-phase architecture overview diagram
│   ├── storage_audit.py                 # Exact byte-accurate storage audit across all methods
│   └── check_imports.py                 # Verifies all library and script imports
├── paper/
│   ├── template.pdf                     # Compiled 18-page preprint PDF (Algorithm 1 and Appendix proofs)
│   ├── template.tex                     # Full LaTeX paper (Prop. 1, Lemma 1, Theorem 1, 7 figures, 7 tables)
│   ├── references.bib                   # Complete bibliography (24 references)
│   └── fig_*.png                        # 7 generated 300-dpi publication figures
└── tests/                               # 38 unit tests covering math, bit-packing, Charikar, CRD/RKD/DIST/DKD, privacy
```

## License

MIT License. See [LICENSE](LICENSE) for details.
