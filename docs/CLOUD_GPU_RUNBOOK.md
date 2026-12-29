# Cloud GPU Runbook: ImageNet-1K, ResNet-34 to ResNet-18

> **Superseded on Dec 29, 2026.** This 27-run plan was not run. Use [LABEL_PILOT_RUNBOOK.md](LABEL_PILOT_RUNBOOK.md).

One sequence, in order. Every step can be stopped and resumed. The question is whether the three CIFAR-100 results hold with 1000 classes and a teacher that misclassifies about a fifth of its training images: shared error is costly, a small table of class corrections repairs a finished table, and top-k caches can be repaired without labels.

Locked predictions, all dated before any ImageNet image was processed (do not edit):

| File | About |
| :--- | :--- |
| `artifacts/prereg_imagenet_shared_error.json` (`IS1`-`IS6`) | shared error of codes, its bound, repair |
| `artifacts/prereg_imagenet_repair_groups.json` (`RG1`-`RG3`) | repair of top-k tables without labels |
| `artifacts/prereg_imagenet_label_value.json` (`LV1`-`LV4`) | bits the label saves |
| `artifacts/prereg_imagenet_students.json` (`IT1`-`IT5`) | student accuracy, seeds, and the rule for the training view |

## How long will it take?

One 100-epoch run reads 128 million images, so its length depends on how fast images can be loaded and decoded, usually on the CPU and not on the GPU.

| Images per second | 100 epochs | 30 epochs |
| ---: | ---: | ---: |
| 1,000 | 35.6 h | 10.7 h |
| 2,500 | 14.2 h | 4.3 h |
| 5,000 | 7.1 h | 2.1 h |

Measure this first (step 1). The full plan is 8 arms with 3 seeds and 3 arms with 1 seed, 27 runs. **Rule, fixed now:** if a 100-epoch run would take more than 12 hours, use `--epochs 30` for every arm. Do not mix epoch counts, and do not choose them by accuracy.

## 0. Environment and data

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

## 1. Throughput (minutes)

```bash
python scripts/run_imagenet_colab.py --stage preflight --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet"
python scripts/run_imagenet_colab.py --stage profile_loader --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet" --batch-size 256 --num-workers 4 --tf32
```

Set the number of epochs from the table above. If loading is the limit, try more workers before renting a larger GPU.

## 2. Diagnosis (no student training)

```bash
python scripts/run_imagenet_colab.py --stage diagnose --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet" --diag-samples 100000 --batch-size 256 --num-workers 4
```

It reads 100,000 training images and no validation images, and it refuses to overwrite an earlier result. Results are in `imagenet_ctq_diagnostics.json`:

| Key | What it holds | Scores |
| :--- | :--- | :--- |
| `shared_error_by_code` | total and shared error of scalar and vector codes, the lower bound, Z-KL before and after repair | `IS1`-`IS6` |
| the same, under `zkl`: `top5`, `top10` | top-k tables repaired by label, by their stored top class, and with one correction for all images | `RG1`-`RG3` |
| `label_value_by_codebook` | bits the label saves for codebooks of 64 to 4096 words | `LV1`-`LV4` |

`bound_violations` must be 0. The bound is a theorem, so any violation is a bug. Commit this file before training students.

The diagnosis measures codes in their ideal form, because its predictions were locked that way. Students read packed tables with INT8 entries. Step 4 measures those.

## 3. Students

Set one deadline for the session. Every command below counts teacher extraction against it, saves a checkpoint, and exits with an error when time is up, which ends the loop. Run the same block again in the next session to continue.

```bash
export CTQ_DEADLINE=$(( $(date +%s) + 11*3600 ))
EPOCHS=100   # or 30, by the rule above
run() {  # run METHOD SEED
  python scripts/run_imagenet_colab.py --stage both --method "$1" --seed "$2" --epochs "$EPOCHS" --crop-mode center_1view --r 16 --sparse-top-m 5 \
      --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet_students" --local-ckpt-dir "$LOCAL_CKPT" --num-workers 4 --tf32
}
```

**3a. References and the choice of view.**

```bash
for M in baseline exact_logits; do run $M 42 || break; done
```

Stored targets come from one center crop, while students see random crops. **Rule, fixed now:** if `exact_logits` is less than 0.5 points above `baseline`, the single stored view is too weak to compare codes. Then use four stored crops for every stored table (`--crop-mode fkd_kcrop --num-crops 4`, and `baseline_fkd` as the reference). This decision uses validation accuracy of the two references only, and the paper must say so.

**3b. The main comparisons**, most informative first:

```bash
for S in 42 43 44; do
  for M in baseline exact_logits sparse_topk_logits sparse_topk_repaired_logits class_mean_logits alloc_logits alloc_repaired_logits shared_error_logits; do
    run $M $S || break 2
  done
done
```

Three seeds are fixed in advance, whatever the first seed shows. Finished runs are skipped after loading their checkpoint. The teacher runs over the training set once. All tables are then built from its stored features.

**3c. One seed each**, if time is left:

```bash
for M in random_sign_logits rvq_wide_logits rvq_logits; do run $M 42 || break; done
```

| Method | Target | Bytes per image |
| :--- | :--- | ---: |
| `baseline` | no teacher | 0 |
| `exact_logits` | teacher logits, from FP16 features | 1024 |
| `sparse_topk_logits` | top-5 cache, INT8 values, flat tail | 19 |
| `sparse_topk_repaired_logits` | the same plus one INT8 row per stored top class, no label | 19 |
| `class_mean_logits` | class means only | 0 |
| `alloc_logits` | class-blind scalar code, optimized allocation | 4 |
| `alloc_repaired_logits` | the same plus one INT8 row per class | 4 |
| `shared_error_logits` | exact logits plus the class-mean error of `alloc_logits` | |
| `random_sign_logits` | the same error with random signs at equal Z-KL. Its top-1 agreement is printed and saved | |
| `rvq_wide_logits` | vector code, first codebook of 1024 words (10+8+8+6 bits) | 4 |
| `rvq_logits` | vector code, four codebooks of 256 words | 4 |

Tables shared by all images: 1000 rows of 1004 bytes for class means or corrections (0.96 MiB), 1024 rows for `alloc_logits` and `rvq_logits`, 1600 for `rvq_wide_logits`. The official validation set is evaluated once per run, after the last epoch.

## 4. Check the tables that students read

```bash
python scripts/run_imagenet_colab.py --stage check_tables --data-dir "$IMAGENET_DIR" --work-dir "$WORK_DIR/imagenet_students"
```

Decodes every stored table as training does, on 50,000 training rows, and writes Z-KL, shared Z-KL and top-1 agreement to `stored_table_errors.json`. Report these numbers beside the student accuracies.

## 5. Bring back

`imagenet_ctq_diagnostics.json`, `stored_table_errors.json` and every `summary_*.json`. Never commit checkpoints or tables.

## Optional: CIFAR-100 port check

This repeats known CIFAR-100 runs on CUDA to confirm that the training code gives the same accuracy there. Skip it if GPU time is short.

Upload your Mac fresh FINAL-epoch `results/teacher50k_resnet56_final_s42.pth` to `$WORK_DIR/teacher50k_resnet56_final_s42.pth`, then verify strict IEEE FP32 (`allow_tf32=False`) parity across our ICML methods:

```bash
python scripts/run_cifar_cuda_port_check.py \
    --work-dir "$WORK_DIR/cifar_port_check" \
    --teacher-ckpt "$WORK_DIR/teacher50k_resnet56_final_s42.pth" \
    --preset icml \
    --seeds 42 123 456
```

- Output: `$WORK_DIR/cifar_port_check/summary_cifar_cuda_port_check.json`.

## Published references, ResNet-34 to ResNet-18

| Method | Source | Top-1 (%) | Top-5 (%) |
| :--- | :--- | :---: | :---: |
| No teacher | published | ~69.75 | ~89.08 |
| Online KD | `mdistiller` | 70.66 to 71.03 | ~89.88 |
| Online CRD | Tian et al. (ICLR 2020) | 71.17 | 90.13 |
| Online DKD | Zhao et al. (CVPR 2022) | 71.70 | 90.41 |
| Online DIST | Huang et al. (NeurIPS 2022) | 72.07 | 90.42 |

The whole gain of distillation is about one to two points here, so differences between codes will be a few tenths. That is why three seeds are fixed in advance.

## Not planned

The stages `pilot` and `suite`, the equal-budget multi-crop arms and the predictions `IN1` to `IN9` belong to an earlier version of the project. The code still runs. They do not test the claims of this paper and are not scheduled.
