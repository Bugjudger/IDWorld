# IDWorld: Recognizing People in an Imagined Latent World

Dingqiang Ye, Kartik Narayan, Vishal M. Patel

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

## Installation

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

## Checkpoints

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

## Data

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

## Evaluation

```sh
python stages/1_data/ccpg_cache.py test                 # CCPG only: cache the test frames once (86 GB in work/cache)

python extract.py --model ccpg  --set ccpg_test         # Table 1
python extract.py --model ccgr  --set ccgr_test         # Table 1
python extract.py --model ccgr  --set ccpg_test         # Table 2
python extract.py --model ccgr  --set casiab_test       # Table 2
python extract.py --model ccgr  --set sustech_test      # Table 2
python extract.py --model ccgr  --set ccvid_test        # Table 3
python extract.py --model mevid --set mevid_test        # Table 4

python evaluate.py                                      # prints Tables 1-4
```

`extract.py` runs the model once per sequence and saves the original and the five imagined features.
`evaluate.py` fuses them with the condition table and prints the numbers; a test set without features is skipped.
To split one set over several GPUs, add `--shard 0 --nshards 4` ... `--shard 3 --nshards 4`.

With the released weights this prints exactly the numbers of the table above. The seven extractions together take about
4 hours on one GPU; they can run at the same time, each needs 7 to 13 GB of GPU memory.

## Training

Training has five steps. The same code and hyper-parameters are used for CCPG, CCGR-MINI and MEVID; `<dataset>` is
`ccpg`, `ccgr` or `mevid`. One GPU with 80 GB is enough for every step.

**Step 1. Generate the data.** An image editor ([Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) with the
[Viggle turbo LoRA](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo)) renders 8 frames of every training
sequence as a silhouette, from the side, from the back, and in a plain gray outfit. The head close-up is a crop around
the face keypoints.

```sh
pip install -r requirements-render.txt
# 1) pick the frames
python stages/1_data/ccpg_cache.py train && python stages/1_data/ccpg_visible.py && python stages/1_data/ccpg_visible.py --merge
python stages/1_data/ccpg_items.py
python stages/1_data/ccgr_cache.py && python stages/1_data/ccgr_items.py
python stages/1_data/mevid_items.py
# 2) render them (about 3 frames/s per GPU; --rank r --nworkers n splits the work)
python stages/1_data/render.py --name ccpg              # also: ccgrtrain, mevidtrain
# 3) build the training sets
python stages/1_data/build_train.py --dataset <dataset>
python stages/1_data/head_crops.py  --dataset <dataset>
python stages/1_data/silhouettes.py --dataset mevid     # MEVID has no official silhouettes
```

This step also needs `models/Qwen-Image-2.1`, `models/Viggle-Qwen-Image-2.1-turbo`,
`models/BiRefNet_lite` ([ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite)) and
`models/yolo11x-pose.pt` ([Ultralytics](https://docs.ultralytics.com/tasks/pose/)).

**Step 2. Train the RGB recognizer.** CCPG and CCGR-MINI use the official BiggerGait checkpoints, so only MEVID is
trained (30k iterations). This comes before the condition experts because three of them start from it.

```sh
bash stages/2_student/train.sh mevid
```

**Step 3. Train the condition experts.** One expert per condition and dataset. The side-view, back-view and gray-outfit
experts are the RGB recognizer fine-tuned on the renders (8k iterations). The head expert is trained from DINOv2-S on
the head crops (20k iterations). The silhouette expert is FoundationGait: the official checkpoints for CCPG and
CCGR-MINI, fine-tuned here for MEVID (3k iterations).

```sh
for c in view_side view_back cloth_grey_bg head; do bash stages/3_teachers/train.sh <dataset> $c; done
bash stages/3_teachers/train.sh mevid sil
```

**Step 4. Train the imagination head.** The RGB recognizer and the experts are frozen. 10k steps, 2 to 3 hours.

```sh
python stages/4_imagination_head/train.py --dataset <dataset>      # -> work/imaginer/<dataset>/10000.pt
```

**Step 5. Train the condition heads and fit the condition table.** The heads are linear and train in minutes. The two
tables (one for gait, one for video) are fit on training identities by coordinate ascent, starting from the predefined
table `configs/condition_table_init.json`; this takes about 5 minutes.

```sh
python stages/5_condition_table/features.py && python stages/5_condition_table/heads.py
for s in ccgr_train ccpg_train mevid_train; do python extract.py --model ccgr --set $s --ckpt work/imaginer/ccgr/10000.pt; done
python stages/5_condition_table/fit.py                             # -> work/condition_tables.json
```

**Evaluate your models.** `python stages/export_checkpoints.py` collects the new weights into `checkpoints/`. Then run
the commands of [Evaluation](#evaluation) with `python evaluate.py --tables work/condition_tables.json`. A file in
`checkpoints/` is always preferred over one in `work/`, so move the downloaded `idworld/`, `teachers/` and `students/`
folders away before you train.

More details on every step are in [docs/METHOD.md](docs/METHOD.md).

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
