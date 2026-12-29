# Label storage pilot on ImageNet-1K (one A100, at most 4 GPU hours)

**Question.** Does a 4-byte code on top of one averaged label per image train a better student than the averages alone, and than top-5 labels?

**Setting.** 10,000 public distilled images (LPLD, 10 per class), ResNet-18 teacher, ResNet-18 student from scratch, 300 epochs, T=20. The published result with full labels is 34.6%. Rules are locked in `artifacts/prereg_label_pilot.json`, and the script refuses to run if the code, the images or the crops differ from the lock.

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

1. Accept the ImageNet terms at `huggingface.co/datasets/ILSVRC/imagenet-1k`. Only the validation files are needed (6.7 GB).
2. In Colab choose **A100** with high RAM. About 30 GB of local disk is used, and under 1 GB on Drive.

## Cell 1. Setup

```bash
%%bash
git clone -q https://github.com/ThePeeps191/cosine-similarity-distillation.git /content/repo
cd /content/repo && nvidia-smi -L && pip install -q pytest pyarrow "huggingface_hub>=0.34"
python -m pytest -q tests/test_label_storage_pilot.py
```

All tests must pass. Then mount Drive and log in to Hugging Face:

```python
from google.colab import drive; drive.mount('/content/drive')
from huggingface_hub import login; login()
```

## Cell 2. Data (no training)

```bash
%%bash
set -e
mkdir -p /content/img /content/val
curl -sL "https://drive.usercontent.google.com/download?id=1lXN_zi8LRq1pvrVZZgQA6W_ZU83BwvUf&export=download&confirm=t" | tar xz -C /content/img
hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation*" --local-dir /content/val
cd /content/repo; A="--work /content/drive/MyDrive/label_pilot --local /content/pilot"
python scripts/run_label_storage_pilot.py images $A --image-dir /content/img/LPLD_in1k_rn18_4k_ipc10
python scripts/run_label_storage_pilot.py val $A --val-source /content/val/data
```

`val` must print a teacher accuracy of about 69.76. Otherwise it stops.

## Cell 3. Labels, tables and speed

```bash
%%bash
set -e
cd /content/repo; A="--work /content/drive/MyDrive/label_pilot --local /content/pilot"
python scripts/run_label_storage_pilot.py labels $A
python scripts/run_label_storage_pilot.py tables $A
python scripts/run_label_storage_pilot.py bench $A
```

`tables` stops if the error of any table is outside the range of the CPU check. `bench` measures speed and writes the plan once:

| Speed | Plan |
| :--- | :--- |
| at least about 2,800 images/s | all 12 runs |
| about 2,100 to 2,800 | drops, in this order, the second seed of `full`, then `class_mean_vq`, then `class_mean` |
| below about 2,100 | `"fits": false`. Stop here and ask |

## Cell 4. Students

```python
!cd /content/repo && python -u scripts/run_label_storage_pilot.py students --work /content/drive/MyDrive/label_pilot --local /content/pilot
```

It trains the planned runs in order, saves a checkpoint every 25 epochs, and prints the verdict. It stops by itself if full labels score below 31.6%, or if image means land within 1 point of full labels.

**If Colab disconnects:** run cells 1 and 2 again, then cell 4. Finished runs are skipped. Only if a `full` run is still open, run the `labels` line of cell 3 first. Do not run `tables` again, because checkpoints belong to the tables on Drive.

**Hard stop:** disconnect the runtime when the verdict is printed, or at 4.5 hours of GPU time, whichever comes first.

## Rules (all six must hold)

1. Full labels reach at least 31.6% (within 3 points of the published 34.6%).
2. `image_mean_vq` beats `image_mean` by at least 1 point.
3. It closes at least 25% of the gap between `image_mean` and `full`.
4. **It beats renormalized top-5 by at least 1 point**, against the better of the T=20 and T=1 versions.
5. It beats flat top-5 by at least 1 point, again against the better version.
6. It uses fewer total bytes than top-5.

## Bring back

`summary_label_storage_pilot.json` from the Drive folder. It holds every accuracy, byte count, hash and the verdict. Nothing else is needed.
