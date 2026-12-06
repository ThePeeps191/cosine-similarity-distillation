# Cloud GPU Runbook: CUDA Port Verification & ImageNet-1K Suite

This runbook documents the exact, budget-safe execution plan for renting cloud NVIDIA GPUs (e.g., 1x A100 80GB via Google Colab Pro/Pro+, Lambda, RunPod, or Vast.ai). Every script below is preemption-safe with config-verified atomic resume, per-epoch RNG non-replay, and dataset SHA-1 sketch alignment checks.

## What the Cloud GPUs Are For

There are **two distinct cloud GPU jobs**, executed in strict order so precision behavior, real JPEG decoding speed, and crop-mismatch risks are verified before committing to 100-epoch ImageNet-1K runs:

1. **Job 1: CIFAR-100 Table 2 CUDA FP32 vs BF16 Port Check** ([run_cifar_cuda_port_check.py](../scripts/run_cifar_cuda_port_check.py))
   - Runs our exact Table 2 240-epoch CRD-protocol config (`ResNet-56 -> ResNet-20`, `BS=64`, `lr=0.05`, `MultiStepLR [150, 180, 210]`, `wd=5e-4`) in strict IEEE FP32 (`allow_tf32=False`) vs CUDA `bfloat16` across 3 matched seeds (`42, 123, 456`).
   - Requires uploading your Mac `results/teacher_resnet56_s42.pth` via `--teacher-ckpt` (so teacher identity is identical; pass `--train-teacher` only if intentionally training a fresh teacher).
   - Directly tests the paper's `bfloat16` explanation for why our Apple MPS `bfloat16` online KD/DIST/DKD baselines sit ~0.4-1.1 pp below published FP32 CUDA numbers (note: our CRD uses shared batch negatives rather than per-anchor RepDistiller negatives, so its gap is algorithmic rather than precision-only).

2. **Job 2: ImageNet-1K (`ResNet-34 [83.15 MB params] -> ResNet-18`, 100 ep)** ([run_imagenet_colab.py](../scripts/run_imagenet_colab.py))
   - **Step 2a (`preflight` + `diagnose`, ~3 min):** Verifies 1,000/1,000 train/val folders and runs zero-training-cost ResNet-34 diagnostics at `r = 64, 128, 256` on 50k stratified training images: PCA `eta_r`, Gram MAE/MSE across 1-bit `PCA+RandOrth`, 1-bit Haar, iso-storage Random INT8, PCA+INT8, and Product Quantization (PQ), exact Proposition 2 mini-batch (`B=256`) KL softmax-weighted share, held-out Bussgang recovery cosine, and teacher `NC_1`.
   - **Step 2b (`profile_gpu` + `profile_loader`, ~3 min):** Measures BOTH synthetic GPU compute/peak VRAM AND **200 real `ImageFolder` JPEG-decoding batches** for `baseline` and `kd_online`. Use `profile_loader`'s real `img/s` to set realistic expectations and `--max-hours` BEFORE starting any full run!
   - **Step 2c (`pilot`, held-out 1,000-class train slice, ZERO val peeking):** Uses 1,000 classes x 100 images/class (90k train / 10k pilot-val drawn strictly from `imagenet/train/` so mini-batch relational sparsity ~0.25 same-class partners/anchor matches real ImageNet-1K 100%). Compares `multiview_5avg` (19.6 MB), `center_1view` (19.6 MB), and `fkd_kcrop` (`K=4`, 78.2 MB, with a CE-on-FKD-crops augmentation control `baseline_fkd` and a 1.0 pp tie-break favoring 1x-storage modes, strictly gated by `--max-sketch-mb 80.0` < 83.15 MB ResNet-34 weights). Uses proportional `MultiStepLR([30%, 60%, 90%])` and locks the winner to `work_dir/locked_imagenet_config.json`.
   - **Step 2d (`suite`, full 100-epoch ImageNet-1K in priority order):**
     1. `baseline` (Student-only CE sanity check vs published ~69.75%)
     2. `simhash_bussgang` (Dual SimHash-CSD, `orth_cos`)
     3. `simhash` (Rel-Only ablation)
     4. `sp_online` (Live ResNet-34 Online SP ablation with identical Eq. 4 loss)
     5. `kd_online` (Optional live ResNet-34 Online KD sanity check vs published 70.66-71.03%)

---

## Step 0: Environment & Local NVMe ImageNet Setup (Colab 235 GB Disk Safe!)

Never read 1.28M JPEGs from Google Drive FUSE. On Colab's ~235 GB `/content` SSD, unpacked ImageNet-1K (~155 GB) plus the train tar (~138 GB) cannot coexist, so stream-extract directly:

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation
pip install -q torch torchvision numpy scipy pytest
python scripts/check_imports.py
pytest tests/test_cloud_gpu_suite.py -v

export WORK_DIR=/content/drive/MyDrive/simhash_cloud_runs
export LOCAL_CKPT=/content/ckpts
export IMAGENET_DIR=/content/imagenet

# Stream-extract train tar directly onto /content/imagenet/train without keeping both tar + extracted files:
mkdir -p "$IMAGENET_DIR/train" "$IMAGENET_DIR/val" "$LOCAL_CKPT"
cd "$IMAGENET_DIR/train"
cat /path/to/ILSVRC2012_img_train.tar | tar -x --to-command='d="${TAR_FILENAME%.tar}"; mkdir -p "$d" && tar -xf - -C "$d"'
cd -

# Extract 50k val images and organize into 1,000 synset subfolders (required by preflight & ImageFolder):
tar -xf /path/to/ILSVRC2012_img_val.tar -C "$IMAGENET_DIR/val"
wget -qO /tmp/valprep.sh https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh
(cd "$IMAGENET_DIR/val" && bash /tmp/valprep.sh)
```

---

## Step 1: CIFAR-100 Table 2 CUDA FP32 vs BF16 Port Check

Upload your Mac `results/teacher_resnet56_s42.pth` to `$WORK_DIR/teacher_resnet56_s42.pth`, then run the focused 2-method, 3-seed FP32 vs BF16 check (~1.5-2.5 hr on 1x A100 with `--compile`):

```bash
python scripts/run_cifar_cuda_port_check.py \
    --work-dir "$WORK_DIR/cifar_port_check" \
    --teacher-ckpt "$WORK_DIR/teacher_resnet56_s42.pth" \
    --methods crd_simhash_dual_r64 crd_dkd_b2_online \
    --seeds 42 123 456 \
    --compare-bf16 \
    --compile
```

- Output: `$WORK_DIR/cifar_port_check/summary_cifar_cuda_port_check.json`
- Full 8-method Table 2 FP32 check: pass `--preset full --seeds 42 123 456`.

---

## Step 2: ImageNet Preflight, Diagnostics, Synthetic VRAM & Real-Loader Benchmark

Run all four (~5 min total) BEFORE paying for full epochs:

```bash
python scripts/run_imagenet_colab.py --stage preflight --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet"

python scripts/run_imagenet_colab.py \
    --stage diagnose \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --diag-samples 50000 --batch-size 256 --num-workers 12

python scripts/run_imagenet_colab.py \
    --stage profile_gpu \
    --work-dir "$WORK_DIR/imagenet" \
    --r 128 --batch-size 256 --tf32

# CRITICAL: measures real PIL JPEG decode + GPU throughput on your actual VM!
python scripts/run_imagenet_colab.py \
    --stage profile_loader \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --batch-size 256 --num-workers 12 --tf32
```

Check `imagenet_real_loader_profile.json`: if real PIL decoding on Colab's ~12 vCPUs caps throughput around 1,500-3,500 img/s, a 100-epoch run takes ~10-24 hours (use `--max-hours 11.0` to safely split across Colab sessions, or rent a high-vCPU A100/H100 / pre-resize JPEGs to 256px short side).

---

## Step 3: Held-Out 1,000-Class Crop-Mismatch & Hyperparameter Pilot

Runs 8 short 30-epoch runs on 90k train / 10k pilot-val drawn strictly from `train/` (`baseline_std`, `baseline_fkd`, `multiview_5avg`, `center_1view`, `fkd_kcrop`, plus 3 HP sweeps on the winning crop mode, gated by `--max-sketch-mb 80.0`):

```bash
python scripts/run_imagenet_colab.py \
    --stage pilot \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --local-ckpt-dir "$LOCAL_CKPT" \
    --drive-sync-every 5 \
    --max-hours 11.0 \
    --pilot-classes 1000 \
    --pilot-max-per-class 100 \
    --pilot-epochs 30 \
    --num-crops 4 \
    --max-sketch-mb 80.0 \
    --batch-size 256 \
    --num-workers 12 \
    --tf32
```

Inspect `$WORK_DIR/imagenet/locked_imagenet_config.json` before starting Step 4.

---

## Step 4: Full 100-Epoch ImageNet-1K Suite (Tier 2 First, Optional Tier 3 Add-On)

Use `--local-ckpt-dir "$LOCAL_CKPT" --drive-sync-every 5` so per-epoch 90 MB checkpoints write to fast local SSD and only sync to Drive every 5 epochs (preventing Google Drive Trash quota bloat!). Pass `--max-hours 11.0` so the clock (which starts BEFORE extraction and reserves 1.15x recent full epoch wall time) exits cleanly before Colab's 12h disconnect; re-running the identical command resumes safely with non-replaying per-epoch RNG and config verification:

```bash
# Tier 2 Core (baseline + Dual + Rel-Only):
python scripts/run_imagenet_colab.py \
    --stage suite \
    --suite-methods baseline simhash_bussgang simhash \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --local-ckpt-dir "$LOCAL_CKPT" \
    --drive-sync-every 5 \
    --num-workers 12 \
    --max-hours 11.0 \
    --tf32 \
    --seed 42
```

Once Tier 2 finishes and Dual clearly beats `baseline` and `simhash`, add `sp_online` (Tier 3) so you have your own in-codebase live relational oracle under the exact same hardware/precision pipeline:

```bash
python scripts/run_imagenet_colab.py \
    --stage suite \
    --suite-methods sp_online \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --local-ckpt-dir "$LOCAL_CKPT" \
    --drive-sync-every 5 \
    --num-workers 12 \
    --max-hours 11.0 \
    --tf32 \
    --seed 42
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
| Online SP (Our Eq. 4) | Optional Run 4 | TBD | TBD | Yes | 83.15 MB |
| SimHash-CSD Rel-Only | Run 3 | TBD | TBD | No | 19.6 MB (`1x`) / 78.2 MB (`FKD-4`) |
| **Dual SimHash-CSD** | **Run 2** | **TBD** | **TBD** | **No** | **19.6 MB (`1x`) / 78.2 MB (`FKD-4`)** |
