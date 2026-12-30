# Label storage pilot on ImageNet-1K (one GPU: A100 for at most 4 hours or L4 for at most 8 hours of script time)

**Question.** Does a 4-byte code on top of one averaged label per image train a better student than the averages alone, and than top-5 labels?

**Setting.** 10,000 public distilled images (LPLD, 10 per class), ResNet-18 teacher, ResNet-18 student from scratch, 300 epochs, T=20. The published result with full labels is 34.6%. Rules are locked in `artifacts/prereg_label_pilot_v4.json`. The script refuses to run if the code, the images, the crops or the label files differ from what was locked or built.

## The nine kinds of labels

2,995,200 crops. Bytes are the exact sizes of the files the student reads. Each total includes 58 bytes for the crop seed.

| Arm | What is stored | Total bytes | Smaller than full |
| :--- | :--- | ---: | ---: |
| `full` | teacher logits, FP16 | 5,990,400,058 | 1x |
| `top5_flat`, `top5_renorm` | 5 class indices and FP16 probabilities at T=20, 17 bytes per crop | 50,918,458 | 118x |
| `top5_flat_T1`, `top5_renorm_T1` | the same at T=1, student loss at T=1 | 50,918,458 | 118x |
| `class_mean` | one INT8 row per class | 1,004,058 | 5,967x |
| `image_mean` | one INT8 row per source image | 10,040,058 | 597x |
| `class_mean_vq` | class rows, codebooks, 4 bytes per crop | 16,184,858 | 370x |
| `image_mean_vq` (ours) | image rows, codebooks, 4 bytes per crop | 25,220,858 | 238x |

Crops, flips and CutMix boxes are rebuilt from the seed in every arm. Storing them instead would add the same amount to every arm: 20,311,200 bytes packed, or 99,777,600 in the published format. `tables.json` holds all three totals.

## Before you start

1. Accept the ImageNet terms at `huggingface.co/datasets/ILSVRC/imagenet-1k` and wait for approval. Only the validation files are needed (6.7 GB).
2. In Colab choose **A100**, or **L4** if none is free (measured: 33.5 minutes per student, about 7.2 hours and 20 units for all 12). Other GPUs are refused. The run uses about 30 GB of local disk.
3. Have **5 GB free on Google Drive**. The files kept there take under 1 GB, but deleted checkpoints stay in the Drive trash and count too.

## Cell 1. Code, Drive and login

```bash
%%bash
set -euo pipefail
nvidia-smi -L
rm -rf /content/repo
git clone -q --depth 1 --branch label-pilot-v4 https://github.com/ThePeeps191/cosine-similarity-distillation.git /content/repo
cd /content/repo
pip install -q pytest pyarrow "huggingface_hub>=0.34"
python -m pytest -q tests/test_label_storage_pilot.py
```

All tests must pass. Then:

```python
from google.colab import drive; drive.mount('/content/drive')
from huggingface_hub import login; login()
```

## Cell 2. GPU self-test (about 2 minutes)

A tiny version of every stage on the real GPU and the real Drive folder, with one interruption and restart.

```bash
%%bash
set -euo pipefail
mkdir -p /content/img
curl -fsSL "https://drive.usercontent.google.com/download?id=1lXN_zi8LRq1pvrVZZgQA6W_ZU83BwvUf&export=download&confirm=t" | tar xz -C /content/img
cd /content/repo
T="--work /content/drive/MyDrive/label_pilot_selftest --local /content/selftest --smoke"
rm -rf /content/drive/MyDrive/label_pilot_selftest
python scripts/run_label_storage_pilot.py images $T --image-dir /content/img/LPLD_in1k_rn18_4k_ipc10
python scripts/run_label_storage_pilot.py labels $T
python scripts/run_label_storage_pilot.py tables $T
python scripts/run_label_storage_pilot.py bench  $T
python scripts/run_label_storage_pilot.py train  $T --arm image_mean_vq --stop-after 1
python scripts/run_label_storage_pilot.py train  $T --arm image_mean_vq
python scripts/run_label_storage_pilot.py train  $T --arm full
python scripts/run_label_storage_pilot.py train  $T --arm top5_flat_T1
echo SELF-TEST PASSED
```

It must print `resumed at epoch 1` and end with `SELF-TEST PASSED`. Its accuracies and its speed mean nothing. If anything fails, disconnect and send the output.

## Cell 3. Data

```bash
%%bash
set -euo pipefail
hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation*" --local-dir /content/val
```

```python
A = "--work /content/drive/MyDrive/label_pilot --local /content/pilot"
P = "cd /content/repo && python -u scripts/run_label_storage_pilot.py"
!{P} images {A} --image-dir /content/img/LPLD_in1k_rn18_4k_ipc10
!{P} val {A} --val-source /content/val/data
```

`val` must print a teacher accuracy of about 69.76. Otherwise it stops.

## Cell 4. Labels, tables and plan

```python
!{P} labels {A}
!{P} tables {A}
!{P} bench {A}
```

`tables` stops if the error of any table is outside the range of the CPU check. `bench` measures the speed, counts the time already used, and fixes the plan once. On an A100, with 0.4 hours used before it:

| Minutes per student | Plan |
| :--- | :--- |
| up to about 17 | all 12 runs |
| about 17 to 23 | drops, in this order, the second seed of `full`, then `class_mean_vq`, then `class_mean` |
| more than about 23 | `"fits": false`. Stop here and ask |

## Cell 5. Students

```python
!{P} students {A}
```

It trains the planned runs in order and prints the verdict. It stops by itself if full labels score below 31.6%, if image means land within 1 point of full labels, or if the next run would pass the time limit (4 hours on an A100, 8 on an L4). After a stop of the last kind, ask before going on.

When it has printed the verdict, run this and then disconnect the runtime:

```python
drive.flush_and_unmount()
```

**Hard stop: 4.5 hours of runtime on an A100, 8.5 on an L4.** The script counts its own time over all sessions and stops at 4 or 8 hours. Cells 1 to 3 add about 15 minutes that it cannot see.

## If Colab disconnects

A new session has an empty local disk. Always run cells 1 and 3 again (skip cell 2, but run its `mkdir` and `curl` lines). Then look in `MyDrive/label_pilot`:

| What is there | Next step |
| :--- | :--- |
| no `tables.json` | all of cell 4, then cell 5 |
| `tables.json`, no `plan.json` | the `bench` line of cell 4, then cell 5 |
| `plan.json`, and both `full_s1.json` and `full_s2.json` in `students` (or only `full_s1.json` if the plan dropped seed 2) | cell 5 |
| `plan.json`, and a `full` run is missing | the `labels` line of cell 4, then cell 5 |

Finished runs are skipped. A run continues from its last checkpoint (epoch 100 or 200), so at most about 6 minutes of training are lost. Rebuilt full labels are compared with a sample of the first ones and refused if they differ. Tables and plan are never built twice.

## Rules (all six must hold)

1. Full labels reach at least 31.6% (within 3 points of the published 34.6%).
2. `image_mean_vq` beats `image_mean` by at least 1 point.
3. It closes at least 25% of the gap between `image_mean` and `full`.
4. **It beats renormalized top-5 by at least 1 point**, against the better of the T=20 and T=1 versions.
5. It beats flat top-5 by at least 1 point, again against the better version.
6. It uses fewer total bytes than top-5.

The verdict is `PASS`, `FAIL`, `NOT FINISHED`, or `NOT VALID`. The last one means that all rules hold but renormalized top-5 is more than 3 points below its published 12.6%, so beating it proves nothing yet.

## Bring back

`summary_label_storage_pilot.json` from the Drive folder. It holds every accuracy, byte count, hash and the verdict. Nothing else is needed.
