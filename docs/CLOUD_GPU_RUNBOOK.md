# Cloud GPU Runbook: CUDA Port Verification & ImageNet-1K Suite

This runbook documents the exact, budget-safe execution plan for renting cloud NVIDIA GPUs (e.g., 1x A100 40/80 GB or H100 via Colab Pro, Lambda, RunPod, or Vast.ai). Every script below is resumable via atomic per-epoch checkpoints and tested locally on synthetic ImageFolder data before deployment.

## What the Cloud GPUs Are For

There are **two distinct cloud GPU jobs**, executed in strict order so numerical issues, crop-mismatch risks, and GPU efficiency numbers are resolved before spending hours on full 100-epoch ImageNet-1K runs:

1. **Job 1: CIFAR-100 Table 2 CUDA FP32 vs BF16 Port Check (~15-30 min on 1x A100)**
   - Runs our exact Table 2 240-epoch CRD-protocol configuration (`ResNet-56 -> ResNet-20`, `BS=64`, `lr=0.05`, `MultiStepLR [150, 180, 210]`, `wd=5e-4`, seed 42) in strict IEEE FP32 (and optionally head-to-head CUDA `bfloat16`).
   - Confirms CUDA parity against our Apple M6 MPS results before committing ImageNet hours.
   - Directly tests our manuscript's `bfloat16` explanation for why our MPS `bfloat16` online logit-KD / DIST / DKD / CRD baselines sit ~0.4-1.1 pp below published FP32 CUDA numbers.
   - Records exact NVIDIA CUDA `sec/ep` and peak VRAM (MB).

2. **Job 2: ImageNet-1K (`ResNet-34 -> ResNet-18`, 100 ep, strict FP32)**
   - **Step 2a (Offline Diagnostics, ~2 min):** Zero-training-cost ResNet-34 feature diagnostics on 50k stratified training images at `r = 64, 128, 256` (PCA explained variance `eta_r`, Gram MAE/MSE, exact Proposition 2 mini-batch `B=256` KL softmax-weighted share and MSE ratio vs iso-storage INT8, held-out linear Bussgang subspace recovery cosine, and teacher `NC_1`).
   - **Step 2b (GPU Efficiency Profile, ~1 min):** Exact NVIDIA CUDA latency (`ms/step`, `img/s`), projected 100-epoch GPU-hours, and peak allocated/reserved VRAM (MB) across all 5 methods (`baseline`, `simhash`, `simhash_bussgang`, `sp_online`, `kd_online`).
   - **Step 2c (Held-Out ImageNet-100 Crop-Mismatch & Hyperparameter Pilot, ~30-60 min):** Runs strictly on a deterministic 90/10 train/val split of 100 classes drawn from `imagenet/train` (**zero peeking at ImageNet's 50k `val` split**). Directly tests the `RandomResizedCrop` mismatch risk across three extraction modes:
     - `center_1view`: 1 center crop per image (`19.6 MB` at `r=128` for 1.28M images)
     - `multiview_5avg`: 1 center + 4 `RandomResizedCrop(scale=(0.25, 1.0))` views averaged before sketching (`0` extra storage bytes vs `center_1view`)
     - `fkd_kcrop` (`K=4`): 4 deterministic `RandomResizedCrop + HFlip` views per image using a stateless deterministic RNG (`0` extra bytes for crop coordinates; `78.2 MB` at `r=128` vs `83.3 MB` ResNet-34 weights; **exact zero crop mismatch** during student training)
     Locks `(crop_mode, r, tau_rel, lam_rel, lam_bg)` to `work_dir/locked_imagenet_config.json`.
   - **Step 2d (Full 100-Epoch ImageNet-1K Suite, budget-ordered):** Runs the standard ImageNet recipe (`100 ep`, `BS=256`, SGD `lr=0.1`, `momentum=0.9`, `wd=1e-4`, `MultiStepLR [30, 60, 90] x0.1`, FP32) in exact priority order, stopping cleanly whenever your GPU budget ends:
     1. `baseline` (Student-only CE sanity check vs published `~69.75%`)
     2. `simhash_bussgang` (Dual SimHash-CSD, `orth_cos` headline method)
     3. `simhash` (Rel-Only ablation)
     4. `sp_online` (Our own live ResNet-34 Online SP Oracle using identical Eq. (4) KL+MSE loss)
     5. `kd_online` (Live ResNet-34 Online KD sanity check vs published `70.66-71.03%`)

---

## Step 0: Environment Setup on Cloud VM

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation
pip install -q torch torchvision numpy scipy pytest

# Verify all modules and local unit tests pass on the cloud VM
python scripts/check_imports.py
pytest tests/test_cloud_gpu_suite.py -v
```

Set persistent output and dataset paths (e.g., mounted Google Drive or persistent NVMe volume):

```bash
export WORK_DIR=/mnt/persistent/simhash_cloud_runs
export IMAGENET_DIR=/data/imagenet   # Must contain train/ (1000 folders) and val/ (1000 folders)
```

---

## Step 1: CIFAR-100 Table 2 CUDA FP32 vs BF16 Port Check

Run the fast port check first (~15-25 min on 1x A100). Pass `--compare-bf16` to directly measure FP32 vs BF16 on CUDA for `baseline`, `simhash_dual_r64`, `kd_online`, and `dkd_b2_online`:

```bash
python scripts/run_cifar_cuda_port_check.py \
    --work-dir "$WORK_DIR/cifar_port_check" \
    --preset fast \
    --compare-bf16 \
    --seed 42
```

- Output: `$WORK_DIR/cifar_port_check/summary_cifar_cuda_port_check.json`
- Optional full 8-method Table 2 FP32 check: replace `--preset fast` with `--preset full`.
- If you uploaded your exact Mac `results/teacher_resnet56_s42.pth`, pass `--teacher-ckpt /path/to/teacher_resnet56_s42.pth` for bit-identical teacher parity; otherwise the script trains ResNet-56 automatically (~2 min on A100).

---

## Step 2: ImageNet Preflight, Offline Diagnostics, and GPU Efficiency Profile

Zero student training time (~3 min total on 1x A100):

```bash
# 2a. Verify 1000/1000 train/val class directories and writable checkpoint disk
python scripts/run_imagenet_colab.py \
    --stage preflight \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet"

# 2b. Zero-training-cost ResNet-34 diagnostics at r = 64, 128, 256 (50k stratified train images)
python scripts/run_imagenet_colab.py \
    --stage diagnose \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --diag-samples 50000 \
    --batch-size 256 \
    --num-workers 8

# 2c. Exact NVIDIA CUDA throughput, peak VRAM, and projected 100-epoch GPU-hours
python scripts/run_imagenet_colab.py \
    --stage profile_gpu \
    --work-dir "$WORK_DIR/imagenet" \
    --r 128 \
    --batch-size 256
```

Outputs:
- `$WORK_DIR/imagenet/imagenet_teacher_diagnostics.json` (inspect `pca_eta_r`, `softmax_weighted.tau_0.15`, `bussgang_subspace_recovery_cos`, and `recommended_r`)
- `$WORK_DIR/imagenet/imagenet_gpu_efficiency_profile.json` (real NVIDIA CUDA speedups and peak VRAM for the paper's efficiency table)

---

## Step 3: Held-Out ImageNet-100 Crop-Mismatch & Hyperparameter Pilot

Runs exclusively on `train/` (90% pilot-train / 10% pilot-val across 100 classes; **never reads `val/`**), tests `center_1view` vs `multiview_5avg` vs `fkd_kcrop` (`K=4`), sweeps `(r, tau_rel, lam_rel, lam_bg)` on the winning crop mode, and locks the final config to `$WORK_DIR/imagenet/locked_imagenet_config.json`:

```bash
python scripts/run_imagenet_colab.py \
    --stage pilot \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --pilot-classes 100 \
    --pilot-max-per-class 600 \
    --pilot-epochs 30 \
    --num-crops 4 \
    --batch-size 256 \
    --num-workers 8
```

- Expected runtime on 1x A100: ~35-55 min total (8 short 30-epoch ImageNet-100 runs + extraction).
- Inspect `$WORK_DIR/imagenet/locked_imagenet_config.json` before starting Step 4.

---

## Step 4: Full 100-Epoch ImageNet-1K Suite (Priority-Ordered & Preemption-Safe)

Automatically loads `$WORK_DIR/imagenet/locked_imagenet_config.json`, extracts the full 1.28M ResNet-34 sketch table once (~10-25 min depending on `crop_mode`), discards the teacher permanently, and trains in exact priority order (`baseline -> simhash_bussgang -> simhash -> sp_online -> kd_online`):

```bash
python scripts/run_imagenet_colab.py \
    --stage suite \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --num-workers 8 \
    --seed 42
```

### Budget & Preemption Controls
- **Soft time cap:** Add `--max-hours 11.5` (e.g., for 12-hour Colab sessions). The script finishes the current epoch, atomically saves the checkpoint, writes `summary_imagenet_suite.json`, and exits cleanly. Re-running the exact same command resumes seamlessly from the next epoch.
- **Run a subset of methods:** Pass `--suite-methods baseline simhash_bussgang simhash` to stop after the core 3 runs.
- **Expected 1x A100 80GB wall-clock times (FP32, 100 epochs, `BS=256`, fast local NVMe):**
  - Phase 1 extraction: ~8 min (`center_1view`) or ~25 min (`fkd_kcrop K=4`)
  - `baseline` / `simhash` / `simhash_bussgang`: ~4.0-5.0 GPU-hours each
  - `sp_online` / `kd_online`: ~6.5-8.0 GPU-hours each

---

## Step 5: Published FP32 ImageNet-1K Reference Anchors (`ResNet-34 -> ResNet-18`)

Compare `$WORK_DIR/imagenet/summary_imagenet_suite.json` directly against our own runs (`baseline`, `simhash_bussgang`, `simhash`, `sp_online`, `kd_online`) and published `mdistiller` FP32 100-epoch anchors under the identical `ResNet-34 (73.31%) -> ResNet-18` protocol:

| Method | Source | Top-1 (%) | Top-5 (%) | Teacher Online? | Storage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Student-only (CE) | Published / Our Run 1 | ~69.75 | ~89.08 | No | 0 B |
| Online KD | Published / Our Run 5 | 70.66 - 71.03 | ~89.88 | Yes | 83.3 MB |
| Online CRD | Tian et al. (ICLR 2020) | 71.17 | 90.13 | Yes | 83.3 MB |
| Online DKD | Zhao et al. (CVPR 2022) | 71.70 | 90.41 | Yes | 83.3 MB |
| Online DIST | Huang et al. (NeurIPS 2022) | 72.07 | 90.42 | Yes | 83.3 MB |
| Online SP (Our Eq. 4) | Our Run 4 | TBD | TBD | Yes | 83.3 MB |
| SimHash-CSD Rel-Only | Our Run 3 | TBD | TBD | No | 19.6 MB (1-view) / 78.2 MB (FKD-4) |
| **Dual SimHash-CSD** | **Our Run 2** | **TBD** | **TBD** | **No** | **19.6 MB (1-view) / 78.2 MB (FKD-4)** |

> **Reporting Reminder:** Report both Final-Epoch Top-1 and Best-Epoch Top-1, exact sketch storage bytes, actual NVIDIA GPU-hours, and peak allocated VRAM (MB) from `summary_imagenet_suite.json` and `imagenet_gpu_efficiency_profile.json`.
