# Cloud GPU Runbook: CUDA Port Verification & ImageNet-1K Suite

This runbook documents the exact, budget-safe execution plan for cloud NVIDIA GPUs (e.g., 1x A100 80GB via Google Colab Pro+, Lambda, RunPod, or Vast.ai). Every script below is preemption-safe with config-verified atomic resume, non-replaying epoch RNG, persistent-worker-safe `_EpochFKDSampler` crop rotation, streaming FP64 PCA covariance (2 MiB covariance buffer; FP16 feature staging is ~1.22 GiB per view), streaming multipass mixed-bit logit packing (<128 MiB working RAM), true $O(B(r+K))$ per-minibatch packed decoding, and dataset SHA-1 alignment verification.

## Current Plan (read this first)

The paper splits the error of a stored target table into a part that every image of a class shares and a part specific to the image. Class-blind codes with few dimensions must have shared error, and one table of class corrections removes it. ImageNet tests this at $K = 1000$, where the usual 256-word codebook has fewer words than classes. Run the steps in this order and stop when the budget runs out. Each step is useful without the next one. Steps marked *older plan* further down are kept for reference and are not needed for the paper.

1. **Diagnosis (no student training).** Extracts ResNet-34 features for 100,000 training images in one pass and measures everything below.

   ```bash
   python scripts/run_imagenet_colab.py --stage diagnose --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet" --diag-samples 100000 --batch-size 256 --num-workers 4
   ```

   Results are in `imagenet_ctq_diagnostics.json`:

   | Key | What it holds | Locked predictions (do not edit) |
   | :--- | :--- | :--- |
   | `shared_error_by_code` | Total and shared error of scalar and vector codes, the lower bound, and Z-KL before and after class-mean repair | `IS1`-`IS6` in `artifacts/prereg_imagenet_shared_error.json` |
   | `shared_error_by_code`, under `zkl`: `top5`, `top10` | Z-KL of top-k tables repaired by label, by the top class they store (no label), and with one correction for all images | `RG1`-`RG3` in `artifacts/prereg_imagenet_repair_groups.json` |
   | `label_value_by_codebook` | Bits the label saves for codebooks of 64 to 4096 words | `LV1`-`LV4` in `artifacts/prereg_imagenet_label_value.json` |

   `bound_violations` must be 0. The bound is a theorem, so any violation is a bug.

2. **Time one epoch before committing to students.** Run the first command of step 3 with `--epochs 1` and a separate `--work-dir`, then multiply.

3. **Students at 4 bytes per image, one view, one seed**, most informative first:

   ```bash
   for M in baseline alloc_logits rvq_wide_logits class_mean_logits alloc_repaired_logits rvq_logits residual_readout_zkd; do
     python scripts/run_imagenet_colab.py --stage both --method "$M" --r 16 --crop-mode center_1view \
         --residual-mode $([ "$M" = residual_readout_zkd ] && echo class_residual || echo none) --residual-pca-mode pre_pca --residual-fallback none \
         --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet_4B" --local-ckpt-dir "$LOCAL_CKPT" \
         --num-workers 4 --max-hours 11.0 --tf32 --seed 42
   done
   ```

   | Method | Table | Shared error |
   | :--- | :--- | :--- |
   | `baseline` | none, training without a teacher | |
   | `alloc_logits` | class-blind scalar code with optimized bit allocation, the tuned reference | high |
   | `rvq_wide_logits` | label-free vector code, first codebook of 1024 words (10+8+8+6 bits) | low |
   | `class_mean_logits` | class means only, no row codes | none |
   | `alloc_repaired_logits` | `alloc_logits` plus one INT8 row of mean logit error per class | none |
   | `rvq_logits` | label-free vector code, four codebooks of 256 words | in between |
   | `residual_readout_zkd` | scalar code that uses the label before PCA (Pre-PCA) | none |

   `alloc_logits` and `rvq_logits` have exactly the same size, 4 bytes per row and four tables of 256 INT8 rows. `rvq_wide_logits` adds 576 rows and `alloc_repaired_logits` adds 1000. Lock the student predictions before this step. Runs resume from their last checkpoint if the session ends. The official validation set is evaluated only after the last epoch.

   Then the most common stored target, a top-5 cache (19 bytes per image), as stored and repaired by its own top class without labels:

   ```bash
   for M in sparse_topk_logits sparse_topk_repaired_logits; do
     python scripts/run_imagenet_colab.py --stage both --method "$M" --sparse-top-m 5 --crop-mode center_1view \
         --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet_topk" --local-ckpt-dir "$LOCAL_CKPT" \
         --num-workers 4 --max-hours 11.0 --tf32 --seed 42
   done
   ```

   On CIFAR-100 the repair added 1.17 and 2.45 points to a top-3 cache (`artifacts/prereg_topk_repair.json`).

4. **More seeds** only if a gap that matters is below about one point.

## Exact Full-ImageNet-1K Storage Budgets ($N = 1{,}281{,}167$, $K = 1{,}000$, $d = 512$)

Because ImageNet-1K operates in the $r < \min(d, K-1)$ regime ($r \in \{60, 124\} < 512$), the runner supports both **Post-PCA** and **Pre-PCA** residual coding (full-$d$ INT8 class centroids subtracted *before* residual-subspace PCA, plus INT8 full-$d$ class logits and `min_kl` 1-bit fallback):

| Configuration | Stored Rows $M$ | Post-PCA Payload (MiB) | Two-Basis Pre-PCA Unified (MiB) | Under 80 MiB Cap? |
| :--- | :---: | :---: | :---: | :---: |
| 2-bit Residual + Readout + Two-Basis `min_kl` ($r=124$) | 1 (`multiview_5avg` / `center_1view`) | **38.27 MiB** | **40.08 MiB** | Yes |
| Equal-Budget Arm A: `1v_r240` ($r=240$, 1 view) | 1 (`multiview_5avg`) | **74.02 MiB** | **76.19 MiB** | Yes |
| Equal-Budget Arm B: `2c_r120` ($r=120$, 2 crops) | 2 (`fkd_kcrop`, $K_{\text{crop}}=2$) | **73.86 MiB** | **75.66 MiB** | Yes |
| Equal-Budget Arm C: `4c_r60` ($r=60$, 4 crops) | 4 (`fkd_kcrop`, $K_{\text{crop}}=4$) | **74.04 MiB** | **75.66 MiB** | Yes |
| 2-bit Residual + Readout + `min_kl` ($r=124$, 2 crops) | 2 (`fkd_kcrop`, $K_{\text{crop}}=2$) | **76.30 MiB** | **78.10 MiB** | Yes |
| 2-bit Residual + Readout + `min_kl` ($r=124$, 4 crops) | 4 (`fkd_kcrop`, $K_{\text{crop}}=4$) | 152.36 MiB | 154.17 MiB | No (exceeds 83.15 MB ResNet-34 weights) |

Recommended primary comparison: `r=124` (1 averaged view, `40.08 MiB` Two-Basis Pre-PCA) plus the preregistered equal-budget **`~75.7 MiB` multi-crop tradeoff** (`--equal-budget-arm 1v_r240` vs. `2c_r120` vs. `4c_r60`), automatically matched to exact full-dataset bytes against Streaming Mixed-Bit Class-Residual Logit PCA and Streaming Sparse Top-$k$ INT8 Logits.

## Preregistered ImageNet-1K Hypotheses (`IN1–IN9`)

- **IN1–IN6 (Zero-GPU Prospective Diagnostics in `--stage diagnose`, ~2 min):**
  - `IN1`: Zero-parameter Finite-Rank Beta predictor matches rotation-averaged ImageNet 2-bit gain within `< 1.5%` (beating naive $1/\rho_r$).
  - `IN2`: Exact Pre-PCA Advantage Theorem (`OmitCent` vs `SubspRe`) holds to $<10^{-4}$ (float32 accumulation over 50k rows) and Pre-PCA cuts Z-KL & boosts `WC-Cos` over Global/Post-PCA for $r < \min(d, K-1)$.
  - `IN3`: Held-out 10k `val/` Q1–Q4 quartile stress test: Two-Basis 1-Bit `min_kl` Router (`+0.24 MiB` total for `pre_pca_global_basis` + `W_proj_global`) achieves **0 dominance violations** against BOTH Global and Pre-PCA simultaneously.
  - `IN3b`: On the stored training rows at $r=124$, the exception index (`--residual-fallback exception`: one flag per row, 10 bits of nearest-centroid state on flagged rows) has lower mean Z-KL than the two-basis bit, and its cost $1 + 10\hat\pi$ bits is below $\frac{r}{2}\log_2 G$. Reported in `training_rows_state_comparison`. Refuted if either comparison fails.
  - `LV1`-`LV4`: Value of the label to a residual vector quantizer as a function of codebook size (`label_value_by_codebook`, use `--diag-samples 100000`). Predictions are locked in `artifacts/prereg_imagenet_label_value.json`: above $\log_2 1000$ bits at 256 codewords, below it at 4096. Derived after the lock: the counting bound for optimized codebooks ($V_{\max}$ in the label-value theorem) is 32 bits at 256 codewords and 10 at 1024 or more.
  - `IN4`: Exact Contiguous-Window $k$-Sparse flat-tail lower bound $k^*$ far exceeds iso-byte sparse $k$.
  - `IN5`: Spectral RD Law $\sqrt{\Gamma(b)}$ matches $b \in \{1, 2, 4, 8\}$ at equal 32 B/img within `< 0.01` cosine.
  - `IN6`: Label-worth scalar bit amplification $\frac{r}{2}\log_2(G) \gg \log_2(1000) = 9.97$ bits.
  - `IS1`-`IS6`: Shared error of low-rate codes, its bound and its repair (`shared_error_by_code`). Predictions are locked in `artifacts/prereg_imagenet_shared_error.json`.
- **IN7–IN9 (Full 100-ep Student Training in `--stage suite`):**
  - `IN7`: Pre-PCA Readout (`L`) beats Global Readout (`G_L`) & Flat Sparse (`P`) at equal bytes while training at plain-CE throughput (`1.5–2.0×` faster than Live Online Z-KD).
  - `IN8`: Unified `U` (Feature + Logit from one cache) adds feature-geometry gain over pure logit readout `L`.
  - `IN9`: Equal-budget `~75.7 MiB` comparison (`1v_r240` vs `2c_r120` vs `4c_r60`) cleanly separates per-crop diversity from per-crop fidelity at fixed total storage.

---

## Step 0: Environment & Local NVMe ImageNet Setup (Colab 235 GB Disk Safe)

Never read 1.28M JPEGs from Google Drive FUSE. Stream-extract directly onto local NVMe `/content/imagenet`:

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation
pip install -q torch torchvision numpy scipy pytest
python scripts/check_imports.py
pytest tests/test_cloud_gpu_suite.py -v

export WORK_DIR=/content/drive/MyDrive/ctq_cloud_runs
export LOCAL_CKPT=/content/ckpts
export IMAGENET_DIR=/content/imagenet

mkdir -p "$IMAGENET_DIR/train" "$IMAGENET_DIR/val" "$LOCAL_CKPT"
cd "$IMAGENET_DIR/train"
cat /path/to/ILSVRC2012_img_train.tar | tar -x --to-command='d="${TAR_FILENAME%.tar}"; mkdir -p "$d" && tar -xf - -C "$d"'
cd -

tar -xf /path/to/ILSVRC2012_img_val.tar -C "$IMAGENET_DIR/val"
wget -qO /tmp/valprep.sh https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh
(cd "$IMAGENET_DIR/val" && bash /tmp/valprep.sh)
```

> **Host-RAM safety on Colab:** Keep `--num-workers 4` (with built-in `prefetch_factor=2`) rather than 12 workers to avoid multi-GB JPEG worker queues.

---

## Step 1: CIFAR-100 CUDA FP32 Port Check (~1.5–2 hr on 1x A100)

Upload your Mac fresh FINAL-epoch `results/teacher50k_resnet56_final_s42.pth` to `$WORK_DIR/teacher50k_resnet56_final_s42.pth`, then verify strict IEEE FP32 (`allow_tf32=False`) parity across our ICML methods:

```bash
python scripts/run_cifar_cuda_port_check.py \
    --work-dir "$WORK_DIR/cifar_port_check" \
    --teacher-ckpt "$WORK_DIR/teacher50k_resnet56_final_s42.pth" \
    --preset icml \
    --seeds 42 123 456
```

- Output: `$WORK_DIR/cifar_port_check/summary_cifar_cuda_port_check.json`.

---

## Step 2: ImageNet Preflight, Diagnostics, VRAM & Real-Loader Benchmark (~5 min)

```bash
python scripts/run_imagenet_colab.py --stage preflight --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet"

python scripts/run_imagenet_colab.py \
    --stage diagnose \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --diag-samples 50000 --batch-size 256 --num-workers 4

python scripts/run_imagenet_colab.py \
    --stage profile_gpu \
    --work-dir "$WORK_DIR/imagenet" \
    --r 124 --batch-size 256 --tf32

python scripts/run_imagenet_colab.py \
    --stage profile_loader \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --batch-size 256 --num-workers 4 --tf32
```

---

## Step 3: *(older plan)* 4-Phase Student-Held-Out 90k/10k ImageNet Pilot (Zero Official `val/` Peeking)

Draws 1,000 classes $\times$ 100 images/class strictly from `imagenet/train/` (90k train / 10k pilot-val; note that pretrained `torchvision` ResNet-34 has seen ImageNet train images, so this is a student-level holdout). Executes the 4-phase selection ladder:
1. **Phase 1 (Crop Control):** `baseline_std`, `baseline_fkd`, and `dual_2bit_global` across `multiview_5avg`, `center_1view`, and budget-feasible `fkd_kcrop` (selecting by gain over matched CE control with 1.0 pp tie-break favoring 1x storage).
2. **Phase 2 (Codec Control):** Global readout vs. Post-PCA Class-Residual readout vs. **Pre-PCA Class-Residual readout** vs. **Pre-PCA + 1-bit `min_kl` fallback** vs. **Pre-PCA + exception index** (any of the five can legitimately win; pilot never writes `locked_imagenet_config.json` unless all 4 phases finish cleanly).
3. **Phase 3 (Consumer Control):** Readout-only (`L`) vs. Unified (`U`).
4. **Phase 4 (Competitive Controls):** Exact-budget Mixed-Bit Class-Residual Logit PCA (`M`) and Streaming Sparse Top-$k$ INT8 Logits (`P`).

```bash
python scripts/run_imagenet_colab.py \
    --stage pilot \
    --pilot-mode icml_4phase \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --local-ckpt-dir "$LOCAL_CKPT" \
    --drive-sync-every 5 \
    --max-hours 11.0 \
    --pilot-classes 1000 \
    --pilot-max-per-class 100 \
    --pilot-epochs 30 \
    --r 124 \
    --num-crops 2 \
    --max-sketch-mb 80.0 \
    --batch-size 256 \
    --num-workers 4 \
    --tf32
```

Inspect `$WORK_DIR/imagenet/locked_imagenet_config.json` before launching Step 4.

---

## Step 4: *(older plan)* Full 100-Epoch ImageNet-1K Suite (Strict Final-Only Official `val/`)

Pass `--final-val-only` so official ImageNet 50k `val/` is evaluated strictly once at epoch 100. The unified artifact resolver automatically extracts/verifies the matching packed table per method:

```bash
python scripts/run_imagenet_colab.py \
    --stage suite \
    --suite-methods baseline_fkd residual_readout_zkd global_readout_zkd mixed_bit_logits residual_unified_zkd sparse_topk_logits zkd_online \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --local-ckpt-dir "$LOCAL_CKPT" \
    --drive-sync-every 5 \
    --num-workers 4 \
    --max-hours 11.0 \
    --tf32 \
    --seed 42

# Equal-budget ~75.7 MiB multi-crop tradeoff (IN9):
for ARM in 1v_r240 2c_r120 4c_r60; do
  python scripts/run_imagenet_colab.py \
      --stage both --method residual_readout_zkd --equal-budget-arm "$ARM" \
      --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet_eq75" \
      --local-ckpt-dir "$LOCAL_CKPT" --num-workers 4 --max-hours 11.0 --tf32 --seed 42
done
```

---

## Step 5: Published FP32 ImageNet-1K Reference Anchors (`ResNet-34 -> ResNet-18`)

| Method | Source | Top-1 (%) | Top-5 (%) | Teacher Online? | Storage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Student-only (CE) | Published / Run 1 | ~69.75 | ~89.08 | No | 0 B |
| Online KD | Published (`mdistiller`) | 70.66 - 71.03 | ~89.88 | Yes | 83.15 MB |
| Online CRD | Tian et al. (ICLR 2020) | 71.17 | 90.13 | Yes | 83.15 MB |
| Online DKD | Zhao et al. (CVPR 2022) | 71.70 | 90.41 | Yes | 83.15 MB |
| Online DIST | Huang et al. (NeurIPS 2022) | 72.07 | 90.42 | Yes | 83.15 MB |
| Global 2-Bit Dual (`r=124`) | Suite Run 2 | TBD | TBD | No | 37.9 MiB (`1x`) |
| Residual Readout `L` (`r=124`, +fb) | Suite Run 3 | TBD | TBD | No | 38.3 MiB (`1x`) / 76.3 MiB (`FKD-2`) |
| **Unified `U` (`r=124`, +fb)** | **Suite Run 4** | **TBD** | **TBD** | **No** | **38.3 MiB (`1x`) / 76.3 MiB (`FKD-2`)** |
| Mixed-Bit Logits `M` (matched cap) | Suite Run 5 | TBD | TBD | No | Matched |
| Sparse Top-$k$ INT8 (`k=9`) | Suite Run 6 | TBD | TBD | No | ~37.9 MiB |
