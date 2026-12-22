# Cloud GPU Runbook: CUDA Port Verification & ImageNet-1K Suite

This runbook documents the exact, budget-safe execution plan for cloud NVIDIA GPUs (e.g., 1x A100 80GB via Google Colab Pro+, Lambda, RunPod, or Vast.ai). Every script below is preemption-safe with config-verified atomic resume, non-replaying epoch RNG, persistent-worker-safe `_EpochFKDSampler` crop rotation, streaming FP64 PCA covariance (2 MiB covariance buffer; FP16 feature staging is ~1.22 GiB per view), streaming multipass mixed-bit logit packing (<128 MiB working RAM), true $O(B(r+K))$ per-minibatch packed decoding, and dataset SHA-1 alignment verification.

## Exact Full-ImageNet-1K Storage Budgets ($N = 1{,}281{,}167$, $K = 1{,}000$, $d = 512$)

Because ImageNet-1K operates in the $r < \min(d, K-1)$ regime ($r \in \{60, 124\} < 512$), the runner supports both **Post-PCA** and **Pre-PCA** residual coding (full-$d$ INT8 class centroids subtracted *before* residual-subspace PCA, plus INT8 full-$d$ class logits and `min_kl` 1-bit fallback):

| Configuration | Stored Rows $M$ | Post-PCA Payload (MiB) | Pre-PCA Unified Payload (MiB) | Under 80 MiB Cap? |
| :--- | :---: | :---: | :---: | :---: |
| 2-bit Residual + Readout + 1-bit `min_kl` Fallback ($r=124$) | 1 (`multiview_5avg` / `center_1view`) | **38.27 MiB** | **39.84 MiB** | Yes |
| 2-bit Residual + Readout + 1-bit `min_kl` Fallback ($r=124$) | 2 (`fkd_kcrop`, $K_{\text{crop}}=2$) | **76.30 MiB** | **77.87 MiB** | Yes |
| 2-bit Residual + Readout + 1-bit `min_kl` Fallback ($r=60$) | 4 (`fkd_kcrop`, $K_{\text{crop}}=4$) | **74.04 MiB** | **75.54 MiB** | Yes |
| 2-bit Residual + Readout + 1-bit `min_kl` Fallback ($r=124$) | 4 (`fkd_kcrop`, $K_{\text{crop}}=4$) | 152.36 MiB | 153.93 MiB | No (exceeds 83.15 MB ResNet-34 weights) |

Recommended primary comparison: `r=124` (1 averaged view, `39.84 MiB` Pre-PCA) vs. `r=124` (2 deterministic FKD crops, `77.87 MiB`) or `r=60` (4 crops, `75.54 MiB`), automatically matched to exact full-dataset bytes against Streaming Mixed-Bit Class-Residual Logit PCA and Streaming Sparse Top-$k$ INT8 Logits.

---

## Step 0: Environment & Local NVMe ImageNet Setup (Colab 235 GB Disk Safe)

Never read 1.28M JPEGs from Google Drive FUSE. Stream-extract directly onto local NVMe `/content/imagenet`:

```bash
git clone https://github.com/ThePeeps191/cosine-similarity-distillation.git
cd cosine-similarity-distillation
pip install -q torch torchvision numpy scipy pytest
python scripts/check_imports.py
pytest tests/test_cloud_gpu_suite.py -v

export WORK_DIR=/content/drive/MyDrive/simhash_cloud_runs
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

## Step 3: 4-Phase Student-Held-Out 90k/10k ImageNet Pilot (Zero Official `val/` Peeking)

Draws 1,000 classes $\times$ 100 images/class strictly from `imagenet/train/` (90k train / 10k pilot-val; note that pretrained `torchvision` ResNet-34 has seen ImageNet train images, so this is a student-level holdout). Executes the 4-phase selection ladder:
1. **Phase 1 (Crop Control):** `baseline_std`, `baseline_fkd`, and `dual_2bit_global` across `multiview_5avg`, `center_1view`, and budget-feasible `fkd_kcrop` (selecting by gain over matched CE control with 1.0 pp tie-break favoring 1x storage).
2. **Phase 2 (Codec Control):** Global readout vs. Post-PCA Class-Residual readout vs. **Pre-PCA Class-Residual readout** vs. **Pre-PCA + 1-bit `min_kl` fallback** (any of the four can legitimately win; pilot never writes `locked_imagenet_config.json` unless all 4 phases finish cleanly).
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

## Step 4: Full 100-Epoch ImageNet-1K Suite (Strict Final-Only Official `val/`)

Pass `--final-val-only` so official ImageNet 50k `val/` is evaluated strictly once at epoch 100. The unified artifact resolver automatically extracts/verifies the matching packed table per method:

```bash
python scripts/run_imagenet_colab.py \
    --stage suite \
    --suite-methods baseline dual_2bit_global residual_readout_zkd residual_unified_zkd mixed_bit_logits sparse_topk_logits kd_online \
    --data-dir "$IMAGENET_DIR" \
    --work-dir "$WORK_DIR/imagenet" \
    --local-ckpt-dir "$LOCAL_CKPT" \
    --drive-sync-every 5 \
    --num-workers 4 \
    --max-hours 11.0 \
    --final-val-only \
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
| Global 2-Bit Dual (`r=124`) | Suite Run 2 | TBD | TBD | No | 37.9 MiB (`1x`) |
| Residual Readout `L` (`r=124`, +fb) | Suite Run 3 | TBD | TBD | No | 38.3 MiB (`1x`) / 76.3 MiB (`FKD-2`) |
| **Unified `U` (`r=124`, +fb)** | **Suite Run 4** | **TBD** | **TBD** | **No** | **38.3 MiB (`1x`) / 76.3 MiB (`FKD-2`)** |
| Mixed-Bit Logits `M` (matched cap) | Suite Run 5 | TBD | TBD | No | Matched |
| Sparse Top-$k$ INT8 (`k=9`) | Suite Run 6 | TBD | TBD | No | ~37.9 MiB |
