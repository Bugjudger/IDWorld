# IDWorld: Recognizing People in an Imagined Latent World

[Dingqiang Ye](https://bugjudger.github.io/), [Kartik Narayan](https://kartik-3004.github.io/portfolio/), [Vishal M. Patel](https://engineering.jhu.edu/faculty/vishal-patel/)

**Official Implementation**

[Checkpoint](https://huggingface.co/Bugjudger/IDWorld)

## Overview

IDWorld recognizes a person from RGB alone, as if it also saw the person as a silhouette, in a plain gray outfit, from
the side, from the back, and in a head close-up. It imagines these conditions in feature space, in a single forward
pass, without generating any image.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Traditional recognition, explicit imagination with an image generator, and latent imagination with IDWorld.">
</p>

- **(a) Traditional recognition** compares the two observations directly. When the view and the pose differ, the true
  match ranks 148th.
- **(b) Explicit imagination** renders both people under the same view and pose with an image generator. This helps,
  but it costs 67.1 ms per frame.
- **(c) IDWorld** imagines the same conditions as feature maps. The true match ranks 1st, at 5.9 ms per frame.

## Results

Rank-1 / mAP (%) under the official protocols. "RGB recognizer" is the same model without imagination.

| Table | Test set | Metric | RGB recognizer | **IDWorld** |
|---|---|---|---|---|
| 1 | CCPG | CL / UP / DN / BG / Mean | 89.7 / 92.4 / 93.9 / 97.5 / 93.3 | **92.3 / 94.9 / 94.0 / 97.9 / 94.8** |
| 1 | CCGR-MINI | Rank-1 / mAP | 87.2 / 84.2 | **89.2 / 85.5** |
| 2 | CCGR-MINI → CCPG | CL / UP / DN / BG | 22.6 / 45.3 / 31.2 / 85.8 | **39.4 / 65.2 / 41.2 / 95.8** |
| 2 | CCGR-MINI → CASIA-B\* | NM / BG / CL | 97.0 / 96.3 / 66.0 | **98.6 / 98.1 / 79.2** |
| 2 | CCGR-MINI → SUSTech1K | CL / Overall | 81.5 / 93.7 | 80.5 / **95.0** |
| 3 | CCGR-MINI → CCVID | General Rank-1 / mAP | 85.3 / 83.3 | **87.4 / 86.1** |
| 3 | CCGR-MINI → CCVID | Cloth-changing Rank-1 / mAP | 84.7 / 82.6 | **86.9 / 85.5** |
| 4 | MEVID | mAP / Rank-1 | 31.4 / 54.1 | **41.7 / 64.6** |

"CCGR-MINI → X" is cross-domain: the model trained on CCGR-MINI is tested on X without any change.

## How It Works

<p align="center">
  <img src="assets/method.png" width="100%" alt="IDWorld: explicit imagination for supervision, latent imagination training, adaptive fusion.">
</p>

1. **Explicit imagination (offline, training only).** An image editor renders every training frame under five
   conditions. One *condition expert* per condition is trained to recognize people in these renders. The feature maps
   of its early blocks are the imagination targets.
2. **Latent imagination.** A frozen *RGB recognizer* reads the input. A small *imagination head* (a DiT with 8 blocks)
   predicts the target feature maps of all five conditions from its tokens. The late blocks of each expert turn the
   imagined feature maps into identity features.
3. **Adaptive fusion.** Three linear *condition heads* estimate the camera elevation, the walking direction, and the
   outfit. A small *condition table* turns how a probe and a gallery sequence differ into a weight for each imagined
   condition. For example, a large viewpoint gap raises the weights of the side and back views.

At test time only steps 2 and 3 run. No image is rendered.

The code uses shorter names: the RGB recognizer is the `student`, a condition expert is a `teacher`, and the imagination
head is the `imaginer`. The five conditions are `sil`, `head`, `view_side`, `view_back`, and `cloth_grey_bg`.

## Evaluate the Released Models

Four steps, in this order.

### 1. Install

```sh
git clone https://github.com/Bugjudger/IDWorld.git
cd IDWorld
pip install -r requirements.txt      # Python 3.11; install PyTorch for your CUDA first
pip install -e .
```

The recognizers run on [OpenGait](https://github.com/ShiqiYu/OpenGait) with a small patch:

```sh
git clone https://github.com/ShiqiYu/OpenGait third_party/OpenGait
git -C third_party/OpenGait checkout $(cat third_party/OPENGAIT_COMMIT)
git -C third_party/OpenGait apply ../opengait_idworld.patch
```

### 2. Download the checkpoints

```sh
# IDWorld: imagination heads, condition heads, condition experts, MEVID RGB recognizer (5.1 GB)
hf download Bugjudger/IDWorld --local-dir checkpoints

# what IDWorld builds on: the official BiggerGait and FoundationGait checkpoints (2.4 GB) and DINOv2-S
hf download opengait/OpenGait --local-dir models/OpenGait \
  CCPG/BiggerGait__DINOv2/BiggerGait__Dinov2/BiggerGait__SmallDINOv2_Gaitbase_84Frame30_448224_6432HPP32_NoAlign_Sep12B_WiMask-30000.pt \
  CCGR/BiggerGait__Dinov2/BiggerGait__Dinov2_Group/BiggerGait__SmallDINOv2_Gaitbase_84Frame30_448224_6432HPP32_NoAlign_Sep12B_WiMask_Share_2B_6G-30000.pt \
  FoundationGait/CCPG/0.03B/FoundationGait_Scaling_L1484_C4821_B1632_wd0-03000.pt \
  FoundationGait/CCGR-MINI/0.03B/1_FoundationGait_Scaling_L1484_C4821_B3216_Stage1of1_6k_wd0-06000.pt
hf download facebook/dinov2-small --local-dir models/dinov2-small
```

| File | Content |
|---|---|
| `checkpoints/idworld/{ccpg,ccgr,mevid}.pt` | imagination head + condition heads, one file per training set (Tables 1-4) |
| `checkpoints/teachers/<dataset>_<condition>.pt` | the condition experts trained here |
| `checkpoints/students/mevid.pt` | the RGB recognizer of MEVID (CCPG and CCGR-MINI use the official BiggerGait) |
| `configs/condition_tables.json` | the two condition tables (in this repository) |

### 3. Prepare the data

Put the datasets into `datasets/` (or point `IDWORLD_DATASETS` to another folder):

```
datasets/
  CCPG/                     CCPG-ratio-pkl/ (aligned RGB), CCPG-sils-64_64/ (official silhouettes)
  CCGR-MINI/                CCGR-MINI-RGB-V1/ (AVI), CCGR-MINI_64_64/ (official silhouettes)
  MEVID/                    bbox_train/, bbox_test/, annotation-data/mevid-v1-annotation-data/
  casiab-128-end2end/       CASIA-B* (test only)
  SUSTech1K-Released-pkl/   SUSTech1K (test only)
  CCVID/                    ccvid.h5, query.txt, gallery.txt (test only)
```

Evaluation needs only the test parts. Everything the code writes goes to `work/` (or `IDWORLD_WORK`).

### 4. Extract the features, then evaluate

```sh
# 4.1  CCPG only: cache the test frames once (86 GB in work/cache)
python stages/1_data/ccpg_cache.py test

# 4.2  one forward pass per sequence: the original feature and the five imagined ones -> work/feats
python extract.py --model ccpg  --set ccpg_test         # Table 1
python extract.py --model ccgr  --set ccgr_test         # Table 1
python extract.py --model ccgr  --set ccpg_test         # Table 2
python extract.py --model ccgr  --set casiab_test       # Table 2
python extract.py --model ccgr  --set sustech_test      # Table 2
python extract.py --model ccgr  --set ccvid_test        # Table 3
python extract.py --model mevid --set mevid_test        # Table 4

# 4.3  fuse the features with the condition table and print Tables 1-4
python evaluate.py
```

- With the released weights, 4.3 prints exactly the numbers of the table in [Results](#results).
- The seven commands of 4.2 are independent. They can run at the same time; each needs 7 to 13 GB of GPU memory, and
  together they take about 4 hours on one GPU. To split one set over several GPUs, add `--shard 0 --nshards 4` ...
  `--shard 3 --nshards 4`.
- `evaluate.py` skips a test set that has no features yet.

## Train IDWorld from Scratch

Training has five steps, followed by the evaluation. **Each step needs the outputs of the steps before it**, so run
them in this order:

| Step | What it produces | Needs | Script folder |
|---|---|---|---|
| 1 | training frames, rendered under the five conditions | the datasets | `stages/1_data` |
| 2 | the RGB recognizer | step 1 | `stages/2_student` |
| 3 | one condition expert per condition | steps 1 and 2 | `stages/3_teachers` |
| 4 | the imagination head | steps 1, 2 and 3 | `stages/4_imagination_head` |
| 5 | the condition heads and the condition tables | steps 1 to 4 | `stages/5_condition_table` |
| 6 | Tables 1-4 with your own models | steps 2 to 5 | `extract.py`, `evaluate.py` |

```
1 data ──► 2 RGB recognizer ──► 3 condition experts ──► 4 imagination head ──► 5 condition heads + tables ──► 6 evaluation
```

The same code and hyper-parameters are used for the three training sets. Below, `<dataset>` is `ccpg`, `ccgr` or
`mevid`; run a command with `<dataset>` once for each of them. One GPU with 80 GB is enough for every step.

Before you start: a file in `checkpoints/` is always preferred over one you train, so move the downloaded `idworld/`,
`teachers/` and `students/` folders away (keep `MaskBranch_vits14.pt`).

### Step 1. Generate the data

An image editor ([Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) with the
[Viggle turbo LoRA](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo)) renders 8 frames of every training
sequence under the conditions. This step also needs `pip install -r requirements-render.txt`, `models/Qwen-Image-2.1`,
`models/Viggle-Qwen-Image-2.1-turbo`, `models/BiRefNet_lite`
([ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite)) and `models/yolo11x-pose.pt`
([Ultralytics](https://docs.ultralytics.com/tasks/pose/)).

**1.1 Pick 8 frames of every training sequence.** Writes the editor inputs to `work/items/`.

```sh
# CCPG: cache the training frames (about 85 GB), keep the frames where the person is visible, pick 8 of them
python stages/1_data/ccpg_cache.py train
python stages/1_data/ccpg_visible.py && python stages/1_data/ccpg_visible.py --merge
python stages/1_data/ccpg_items.py
# CCGR-MINI: cache 30 frames of every tracklet, pick 8 of them
python stages/1_data/ccgr_cache.py
python stages/1_data/ccgr_items.py
# MEVID: pick 8 frames of every tracklet
python stages/1_data/mevid_items.py
```

**1.2 Render the picked frames** as a silhouette, from the side, from the back, and in a plain gray outfit. Reads
`work/items/`, writes `work/renders/`. About 3 frames/s per GPU; `--rank r --nworkers n` splits the work over n GPUs.

```sh
python stages/1_data/render.py --name ccpg
python stages/1_data/render.py --name ccgrtrain
python stages/1_data/render.py --name mevidtrain
```

**1.3 Build the training sets.** Reads `work/renders/`, writes one folder per condition to `work/data/<dataset>/`.

```sh
python stages/1_data/build_train.py --dataset <dataset>     # rgb, sil, view_side, view_back, cloth_grey_bg
```

**1.4 Crop the heads** around the face keypoints (after 1.3). Writes `work/data/<dataset>/head`.

```sh
python stages/1_data/head_crops.py --dataset <dataset>
```

**1.5 Make silhouettes for MEVID** (after 1.3). CCPG and CCGR-MINI come with official silhouettes; MEVID has none.

```sh
python stages/1_data/silhouettes.py --dataset mevid
```

### Step 2. Train the RGB recognizer

Needs step 1. CCPG and CCGR-MINI use the official BiggerGait checkpoints, so only MEVID is trained: BiggerGait from
DINOv2-S, 30k iterations. Writes the checkpoint to `work/opengait/output/`.

```sh
bash stages/2_student/train.sh mevid [gpu]
```

This step comes before the condition experts because three of them are fine-tuned from the RGB recognizer.

### Step 3. Train the condition experts

Needs steps 1 and 2. One expert per condition and dataset; they are independent and can train at the same time, one GPU
each. Writes the checkpoints to `work/opengait/output/`.

**3.1 Side view, back view, gray outfit:** the RGB recognizer of step 2, fine-tuned on the renders. 8k iterations,
1 to 2 hours each.

```sh
bash stages/3_teachers/train.sh <dataset> view_side [gpu]
bash stages/3_teachers/train.sh <dataset> view_back [gpu]
bash stages/3_teachers/train.sh <dataset> cloth_grey_bg [gpu]
```

**3.2 Head close-up:** BiggerGait from DINOv2-S on the head crops. 20k iterations, about 3 hours.

```sh
bash stages/3_teachers/train.sh <dataset> head [gpu]
```

**3.3 Silhouette:** FoundationGait. CCPG and CCGR-MINI use the official checkpoints; MEVID is fine-tuned here from the
official pre-training checkpoint (`FoundationGait/pretraining/0.03B/` of `opengait/OpenGait`). 3k iterations, about
4.5 hours.

```sh
bash stages/3_teachers/train.sh mevid sil [gpu]
```

### Step 4. Train the imagination head

Needs steps 1 to 3. The RGB recognizer and the five experts are frozen; the imagination head learns to predict the
experts' early feature maps from the RGB tokens. 10k steps, 1.5 to 3 hours. Writes `work/imaginer/<dataset>/10000.pt`.

```sh
python stages/4_imagination_head/train.py --dataset <dataset>
```

### Step 5. Train the condition heads and fit the condition tables

Needs steps 1 to 4.

**5.1 Condition heads** (camera elevation, walking direction, outfit): three linear heads on the features of the RGB
recognizer. Minutes. Writes `work/condition_heads_<dataset>.pt`.

```sh
python stages/5_condition_table/features.py
python stages/5_condition_table/heads.py
```

**5.2 Features of the training identities**, from the CCGR-MINI model of step 4. Writes `work/feats/`.

```sh
python extract.py --model ccgr --set ccgr_train  --ckpt work/imaginer/ccgr/10000.pt
python extract.py --model ccgr --set ccpg_train  --ckpt work/imaginer/ccgr/10000.pt
python extract.py --model ccgr --set mevid_train --ckpt work/imaginer/ccgr/10000.pt
```

**5.3 Fit the two condition tables** (one for gait, one for video) on these features and the heads of 5.1: coordinate
ascent from the predefined table `configs/condition_table_init.json`. About 5 minutes. Writes
`work/condition_tables.json`.

```sh
python stages/5_condition_table/fit.py
```

### Step 6. Evaluate your models

Needs steps 2 to 5.

```sh
python stages/export_checkpoints.py                         # 6.1  collect your weights into checkpoints/
# 6.2  the commands 4.1 and 4.2 of "Evaluate the Released Models"
python evaluate.py --tables work/condition_tables.json      # 6.3  Tables 1-4 with your condition tables
```

Every recipe (frames, losses, schedules, protocols) is described in [docs/METHOD.md](docs/METHOD.md).

## Use in Your Own Code

```python
import json
from idworld.infer import IDWorld, average_by_camera, fused_distance

model = IDWorld('ccgr', 'checkpoints/idworld/ccgr.pt')              # or 'ccpg', 'mevid'
table = json.load(open('configs/condition_tables.json'))['gait']    # 'video' for the MEVID model

out = model.embed(frames)     # frames: (T, 3, 256, 128) uint8 RGB
# out['rgb'], out['sil'], out['head'], out['view_side'], out['view_back'], out['cloth_grey_bg']: identity features
# out['cond']: {'elevation': (5,), 'direction': (5,), 'outfit': (128,)}

# probes, gallery: lists of such outputs. The elevation is a property of the camera, so it is averaged per camera.
D = fused_distance(average_by_camera(probes, probe_cams), average_by_camera(gallery, gallery_cams), table, model.ab)
```

## Code

```
extract.py                    features of a split: the original and the five imagined ones
evaluate.py                   Tables 1-4
idworld/
  imaginer.py                 the imagination head
  models.py                   RGB recognizer and condition experts (OpenGait models)
  infer.py                    the model at test time: one forward pass, fused distance
  fusion.py                   the condition table and its fit
  stores.py, protocols.py     distances and the official protocols
  testsets.py, config.py, paths.py
stages/
  1_data/                     step 1: frames, renders, training sets
  2_student/                  step 2: RGB recognizer
  3_teachers/                 step 3: condition experts
  4_imagination_head/         step 4: imagination head
  5_condition_table/          step 5: condition heads, condition table
configs/                      model configs, editor prompts, condition tables
third_party/                  the OpenGait commit and patch
```

## Citation

```bibtex
@article{ye2026idworld,
  title  = {IDWorld: Recognizing People in an Imagined Latent World},
  author = {Ye, Dingqiang and Narayan, Kartik and Patel, Vishal M.},
  year   = {2026}
}
```

## Acknowledgements

This code builds on [OpenGait](https://github.com/ShiqiYu/OpenGait), BiggerGait, FoundationGait,
[DINOv2](https://github.com/facebookresearch/dinov2) and [Qwen-Image](https://github.com/QwenLM/Qwen-Image).

## License

MIT, see `LICENSE`. The datasets and the third-party models keep their own licenses.
