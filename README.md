# SimHash-CSD: Teacher-Free Relational Knowledge Distillation via 1-Bit Orthogonal Hyperplane Sketches

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/template.pdf)
[![Tests](https://img.shields.io/badge/pytest-37%20passed-brightgreen.svg)](tests/)

**SimHash-CSD** eliminates the teacher model completely from the student training loop by compressing centered teacher intermediate representations into compact **1-bit QR-orthogonal SimHash sketches** (just **8 bytes/image** at `r=64` or **32 bytes/sentence** at `r=256`) in a single offline pass. During student training, mini-batch teacher pairwise cosine similarities are reconstructed directly from these binary sketches via **Charikar's angular estimator** and aligned with the student's centered cosine Gram matrix — requiring **zero online teacher forwards**, **zero teacher GPU memory**, **zero extra student parameters**, and **zero teacher logits**.

---

## Key Highlights (3–5 Seed Mean ± Std)

| Benchmark | Student-only | Online KD / DIST | Online SP / DKD / RKD | **SimHash-CSD (Ours, 1-bit)** | Storage Compression | Speedup |
|---|---|---|---|---|---|---|
| **CIFAR-100 (5 seeds)** (`ResNet-56 -> ResNet-20`, 200 ep) | 69.04 ± 0.46% | 70.56 ± 0.29% *(KD)* / 70.37% *(DIST)* | 70.56% *(SP)* / 70.50% *(DKD)* / 69.33% *(RKD)* | **70.55 ± 0.23%** *(TOST equiv. to SP `p=0.0051` & KD `p=0.0100`)* | **390.6 KB** (**8.6×** smaller) | **1.84–2.07×** |
| **Headless NLP (3 seeds)** (`335M BGE-large [1.25 GB] -> 11.2M BERT-mini`) | 54.46 *(STS-B ρ)* | *(N/A — no logits)* | 68.60 ± 0.36 *(195 MB FP32)* | **68.18 ± 0.32** *(97.0% of FP32 gain; +1.88 vs INT8)* | **1.53 MB** (**838×** vs teacher; **128×** vs FP32) | **5.18×** (`>1 GB` mem saved) |
| **Cross-Arch 1** (`ResNet-56 [C=64] -> VGG-8 [C=512]`, 100 ep) | 70.95 ± 0.13% | 74.18 ± 0.30% *(KD)* | — | **73.29 ± 0.08%** *(+2.34pp, surpasses teacher)* | **781.3 KB** (**4.3×** smaller) | **1.70×** |
| **Cross-Arch 2** (`ResNet-32x4 [28.4 MB] -> MobileNetV2`, 100 ep) | 71.15 ± 0.30% | 72.74% *(KD)* / 72.39% *(DIST)* | — | **72.39 ± 0.29%** *(+1.24pp, matches DIST)* | **390.6 KB** (**74.5×** smaller) | **2.28×** |
| **Large-Teacher Gap** (`ResNet-32x4 [28.4 MB] -> ResNet-20`, 100 ep) | 68.38 ± 0.53% | 68.78% *(tuned KD)* / 69.34% *(DIST)* | 68.69 ± 0.26% *(DKD)* | **69.05 ± 0.06%** *(+0.27pp over tuned KD, `p=0.032`)* | **781.3 KB** (**37.2×**; `r=64`: **74.5×**) | **3.54–3.70×** |
| **STL-10 64×64** (`ResNet-56 [81.30%] -> ResNet-20`, 150 ep) | 81.05 ± 0.20% | 82.48 ± 0.29% *(KD)* | 82.63 ± 0.30% *(SP)* | **82.43 ± 0.38%** *(+1.38pp, surpasses teacher)* | **39.1 KB** (**85.5×** smaller) | **2.27×** |
| **Transfer Probe** (`CIFAR-100 -> STL-10` linear probe) | 62.15% | 63.01% *(KD)* | 63.15% *(SP)* | **62.92%** *(+2.96pp over Sparse-12 Logits)* | **390.6 KB** | — |

### Core Findings
- **Formal 5-Seed Statistical Equivalence to Online SP & Online KD:** Across 5 seeds (`42, 123, 456, 789, 1024`), `r=64` SimHash-CSD (`70.55 ± 0.23%`, `+1.51pp` over baseline, `p = 0.0006`) passes Two One-Sided Tests (TOST, margin `±0.50pp`) for equivalence to both full-precision Online SP (`70.56 ± 0.23%`, 95% CI `[-0.35, +0.33]pp`, **TOST `p = 0.0051`**, `2.07×` faster) and Online Hinton KD (`70.56 ± 0.29%`, 95% CI `[-0.40, +0.38]pp`, **TOST `p = 0.0100`**, `1.84×` faster), while outperforming Online RKD (`69.33%`) and Online DIST (`70.37%`) and matching Online DKD (`70.50%`) under the same training schedule.
- **General Bit-Budget Dominance Theorem (Theorem 1):** Analytically, for any `b`-bit continuous orthogonal sketch (`b >= 3`), 1-bit SimHash yields strictly lower worst-case pairwise variance whenever `B < [b - (pi^2/4)(1 + 2/C_T)] C_T`. Empirically, 1-bit SimHash outperforms iso-storage INT8 sketches across both vision (`+1.62pp` over 3 seeds on CIFAR-100, `p = 0.0073`, at 20% less storage) and language (`+1.88` STS-B Spearman on 1024-d `BGE-large` embeddings).
- **Cross-Modal Headless Foundation-Model Distillation:** On 335M `BAAI/bge-large-en-v1.5` (`1.25 GB`, `C_T=1024`, zero classification head) distilled into 11.2M `BERT-mini` (`C_S=256`), `1.53 MB` of 1-bit sketches recovers **97.0%** of the `195.3 MB` FP32 oracle's gain (`54.46 -> 68.18 ± 0.32` STS-B Spearman) at **5.18× lower step latency** and **>1 GB lower accelerator memory**.
- **Architecture-Agnostic & Logit-Free:** Requires zero learnable projectors (`0` extra params) and handles arbitrary channel mismatches (`C=64 -> C=512`, `C=256 -> C=64`, `C=768 -> C=64`, `C=1024 -> C=256`).
- **Quantitative Feature-Inversion & Embedding-Collapse Audits:** Benchmarks both closed-form Ridge and non-linear 2-layer MLP attackers across 18 `(r, quantization)` configurations, and reports measured `NC1` collapse metrics (`Tr(Sigma_W)/Tr(Sigma_B)`) on zero-shot vs. task-adapted ViT-B/16.

---

## How SimHash-CSD Works

```python
# Phase 1: One-Time Offline Sketching (Teacher permanently discarded afterward!)
f_T_centered = F.normalize(f_T - f_T.mean(dim=0, keepdim=True), p=2, dim=1)
R            = make_random_matrix(C_T, r=64, seed=42, orthogonal=True)   # 4-byte seed!
sketches     = packbits(f_T_centered @ R >= 0)                            # 8 bytes/image (390.6 KB on CIFAR-100)

# Phase 2: Teacher-Free Student Training (0 teacher forwards, 0 extra params, any C_S != C_T!)
f_S_centered = F.normalize(f_S - ema_mean_S, p=2, dim=1)
G_S          = f_S_centered @ f_S_centered.T                              # (B, B) student cosine Gram
G_T_hat      = torch.sin((math.pi / 2.0) * (B_signs @ B_signs.T) / r)     # Charikar exact angular estimator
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

# 1. Verify all 37 unit tests & module imports (CPU, ~3s)
pytest tests/ -v
python import_checks.py

# 2. Verify exact byte-level storage calculations (no GPU needed)
python storage_calcs.py

# 3. Train ResNet-56 teacher + run quantitative Linear & MLP privacy audit
python experiments.py --mode teacher --teacher resnet56 --epochs 200 --seed 42
python experiments.py --mode privacy --teacher resnet56

# 4. Run full resumable multi-seed benchmarks (auto-selects CUDA > Apple MPS > CPU)
python run_benchmark.py --stage ablations --epochs 100
python run_benchmark.py --stage main --epochs 200 --seeds 42 123 456
python run_benchmark.py --stage nextgen --epochs 200 --seeds 42 123 456
python run_benchmark.py --stage cross_arch --epochs 100 --seeds 42 123 456
python run_benchmark.py --stage large_teacher --epochs 100 --seeds 42 123 456

# 5. STL-10, ViT-B/16, DIST/DKD/RKD, 5-seed TOST, Tuned KD audit & Headless NLP (BGE-large -> BERT-mini)
python stl10_bench.py --mode stl10 --epochs 150
python stl10_bench.py --mode transfer
python vit_and_ensemble_bench.py --mode all
python tier_b_bench.py --stage all
python tier_c_local_bench.py --stage all
python nlp_embedding_bench.py

# 6. Regenerate all 7 publication-grade 300-dpi figures directly from results/*.json
python generate_all_figures.py

# 7. Compile the LaTeX paper to PDF (requires tectonic or pdflatex + bibtex)
tectonic paper/template.tex
```

---

## Repository Structure

```
cosine-similarity-distillation/
├── csd_core.py                  # Core math: QR-orthogonal R, 1-bit SimHash, Charikar Gram, RKD/DIST/DKD, Linear+MLP privacy audit
├── models.py                    # CIFARResNet (20/56/110/8x4/32x4), VGG-8-BN, MobileNetV2-CIFAR
├── data.py                      # Standard DataLoaders + zero-overhead vectorized GPU CIFAR-100 loader + LSH micro-cluster batching
├── config.py                    # Unified Config with CUDA > Apple MPS > CPU auto-detection & AMP/compile
├── utils.py                     # Multi-backend seeding, cache cleanup, exact byte-level accounting
├── experiments.py               # Unified trainer for all online/offline baselines & SimHash-CSD variants
├── run_benchmark.py             # Resumable multi-stage orchestrator (ablations, main, cross-arch, large-teacher)
├── stl10_bench.py               # STL-10 (64x64) second-dataset benchmark & CIFAR-100 -> STL-10 transfer probe
├── vit_and_ensemble_bench.py    # Headless ViT-B/16 diagnostic, multi-teacher ensembles & MPS hardware profiler
├── tier_b_bench.py              # 3-seed Bit-Budget proof, Task-Adapted ViT-B/16, Online DIST/DKD & MobileNetV2
├── tier_c_local_bench.py        # Table 1 Online RKD/DIST/DKD, 5-seed TOST equivalence, Tuned KD audit & algorithmic ablations
├── nlp_embedding_bench.py       # Headless NLP distillation: 335M BGE-large-en-v1.5 (1.25 GB) -> 11.2M BERT-mini on AllNLI/STS-B
├── plot_csd_pp.py               # Publication plotting primitives
├── generate_method_diagram.py   # Generates Figure 1 two-phase architecture overview diagram
├── generate_all_figures.py      # Generates all 7 paper figures directly from results/*.json
├── storage_calcs.py             # Exact byte-accurate storage audit across all methods
├── main.py                      # Turnkey end-to-end SimHash-CSD entry point
├── paper/
│   ├── template.pdf             # Compiled 18-page preprint PDF (with Algorithm 1 & formal proofs Appendix)
│   ├── template.tex             # Full LaTeX paper (Prop. 1, Lemma 1, Theorem 1, Algorithm 1, 7 figures, 7 tables)
│   ├── references.bib           # Complete bibliography (23 references)
│   └── fig_*.png                # 7 generated 300-dpi publication figures
└── tests/                       # 37 unit tests covering math, bit-packing, Charikar, RKD, DIST, DKD, privacy audit
```

## License

MIT License — see [LICENSE](LICENSE) for details.
