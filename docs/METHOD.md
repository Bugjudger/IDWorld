# IDWorld: implementation details

This file gives the implementation details behind the paper. The README gives the commands and the results.
File references are relative to the repository root.

**Names.** The paper and the code name some parts differently. This file gives the paper term first and the code name in brackets.

| paper | code |
|---|---|
| RGB recognizer | student |
| condition expert | teacher |
| imagination head | imaginer (`class Imaginer`) |
| imagined condition | channel: `sil` (silhouette), `head` (head close-up), `view_side` (side view), `view_back` (back view), `cloth_grey_bg` (same outfit in plain gray) |

**Where each step is.**

| step | code | what | section |
|---|---|---|---|
| 1 | `stages/1_data/` | data: frame caches, renders, training sets, head crops, MEVID silhouettes | 3 |
| 2 | `stages/2_student/train.sh` | the RGB recognizer (trained for MEVID only) | 2 |
| 3 | `stages/3_teachers/` | the condition experts | 2 |
| 4 | `stages/4_imagination_head/train.py` | the imagination head | 4 |
| 5 | `stages/5_condition_table/` | the condition heads and the condition tables | 6, 7 |
| evaluation | `extract.py`, `evaluate.py` | embeddings, then Tables 1-4 | 5, 8 |

## 0. The idea in one paragraph
- **Problem.** A recognizer sees a person under one condition: one view, one outfit, one camera height. Matching across conditions fails when the evidence it needs is not in the observation, e.g. clothes changes or large viewpoint changes.
- **Earlier remedy.** Render the person under canonical conditions (a silhouette, other views, a plain outfit, a head close-up) with an image generator, and read each render with a matching expert. This is slow, because a generator runs for every frame and every condition at test time. Rendered pixels also lose identity detail.
- **What IDWorld does instead.** It imagines in the experts' latent space, not in pixels:
  - A frozen RGB recognizer (the student) runs once. A small DiT, the imagination head (the imaginer), predicts, for every imagined condition, the intermediate feature map that the frozen condition expert (the teacher) of that condition would compute on the rendered or cropped input.
  - The expert's own deep layers turn that imagined latent into an identity embedding.
  - The generator is used only to make training targets. It never runs at test time.
- **Fusion.** Different imagined conditions help under different changes, so they are fused per probe-gallery pair. A small condition table weights each imagined condition. It is driven by what IDWorld predicts itself about the two sequences: camera elevation, walking direction, same outfit or not.
- **One forward pass** gives the rgb embedding, five imagined embeddings and the predicted conditions.

## 1. Components
| part | what | trained? |
|---|---|---|
| RGB recognizer (student) | BiggerGait (frozen DINOv2-S + gait head) on RGB. CCPG / CCGR-MINI: the official checkpoints. MEVID: trained here (step 2) | frozen during imagination |
| condition experts (teachers) | one frozen expert per imagined condition (section 2) | trained once (step 3), then frozen |
| imagination head (imaginer) | one DiT, 8 blocks, d = 512, ≈ 60 M parameters | yes (step 4, section 4) |
| condition heads | 3 linear heads on the RGB recognizer's own DINOv2 features | yes (step 5, section 6) |
| condition tables | gait table, video table | fit on training identities (step 5, section 7) |

**Weights.**
- Released weights: `$IDWORLD_CHECKPOINTS` (default `checkpoints/`), downloaded from Hugging Face `Bugjudger/IDWorld`.
  - `idworld/<ds>.pt`: ONE model file per dataset, which holds the imagination head and the condition heads.
  - `teachers/<ds>_<condition>.pt`: the condition experts trained here. `students/mevid.pt`: the MEVID RGB recognizer.
  - `MaskBranch_vits14.pt`: the BigGait mask branch that every BiggerGait model loads.
- Third-party weights: `$IDWORLD_MODELS` (default `models/`).
  - `OpenGait/`: a partial download of the Hugging Face repo `opengait/OpenGait`. The official BiggerGait checkpoints are under `OpenGait/CCPG/BiggerGait__DINOv2/` and `OpenGait/CCGR/BiggerGait__Dinov2/`. The official FoundationGait checkpoints are under `OpenGait/FoundationGait/{CCPG,CCGR-MINI,pretraining}/0.03B/`.
  - `dinov2-small/`, `BiRefNet_lite/`, `yolo11x-pose.pt`, `Qwen-Image-2.1/`, `Viggle-Qwen-Image-2.1-turbo/`.
- `idworld/config.py` lists which RGB recognizer and which condition experts each dataset uses. A weight file is taken from `$IDWORLD_CHECKPOINTS` when it is there, otherwise from the training run under `$IDWORLD_WORK`.
- The released condition tables are in `configs/condition_tables.json`.

## 2. Imagined conditions and condition experts (teachers)
| imagined condition (code name) | expert input during training | expert | latent = imagination target | read out by |
|---|---|---|---|---|
| silhouette (`sil`) | 64 × 64 gait silhouette: the official one (CCPG, CCGR-MINI); MEVID (which has none): a BiRefNet_lite segmentation of the frame through OpenGait's silhouette pretreatment | FoundationGait 0.03B | layer-2 map, 128 × 32 × 22 | its layers 3-4 + temporal max + head |
| head close-up (`head`) | 64 × 64 head-neck crop | head expert | human-space map, 192 × 32 × 32 | its Gait_Net |
| side view (`view_side`) / back view (`view_back`) | generated side / back view | render expert | human-space map, C × 64 × 32 | its Gait_Net |
| same outfit in plain gray (`cloth_grey_bg`) | generated gray outfit inside the generated silhouette, the RGB frame outside | render expert | human-space map, C × 64 × 32 | its Gait_Net |

C = 192 for CCPG and 96 for CCGR-MINI / MEVID (the official BiggerGait configurations).

**Expert recipes, the same for every dataset** (step 3: `stages/3_teachers/make_configs.py` writes the configs, `stages/3_teachers/train.sh` trains one expert):
- **Silhouette expert.** FoundationGait 0.03B.
  - CCPG and CCGR-MINI: the official finetuned checkpoints.
  - MEVID (no official checkpoint): the official 0.03B pretraining checkpoint finetuned with the official recipe of the 100-identity CCPG (MEVID has 104 training identities):
    - batch of 16 × 32 sequences × 30 frames;
    - SGD lr 0.1, ×0.1 at 2k; the first three backbone stages frozen (backbone lr 0 / 0 / 0 / 0.001 / 0.005), projector lr 0.01;
    - 3k iterations; random perspective / flip / rotate augmentation.
- **Render expert** (side view, back view, gray outfit). The dataset's RGB recognizer, finetuned on the renders of its training set:
  - 8 frames per sequence, P × K = 8 × 4;
  - SGD lr 0.01, ×0.1 at 6k, 8k iterations;
  - triplet (margin 0.2) + cross-entropy (scale 16); optimizer reset.
- **Head expert.** BiggerGait (DINOv2-S) trained from the DINOv2 weights on the head-neck crops:
  - 224 × 224 square input, no mask gating, HPP with 4 parts, ResNet9 strides 1-2-2-1;
  - 8 frames, P × K = 8 × 4;
  - SGD lr 0.1, ×0.1 at 15k, 20k iterations.

**RGB recognizers (students).**
- CCPG and CCGR-MINI: the official BiggerGait checkpoints.
- MEVID (step 2, `stages/2_student/train.sh`): BiggerGait trained from DINOv2-S on the MEVID training tracklets, 8 frames each (`configs/students/mevid.yaml`):
  - P × K = 8 × 4;
  - SGD lr 0.1, ×0.1 at 15k / 25k;
  - 30k iterations.

**Expert accuracy on its real training inputs** (4 frames per sequence, 32 sequences; the first batch of the imagination-head training):

| | silhouette | head | side | back | gray |
|---|---|---|---|---|---|
| CCPG | 0.719 | 0.995 | 1.000 | 0.997 | 1.000 |
| CCGR-MINI | 0.438 | 0.771 | 0.833 | 0.760 | 0.885 |
| MEVID | 0.344 | 0.922 | 0.958 | 0.984 | 0.984 |

## 3. Training data (step 1, `stages/1_data/`)
- **Frames** (`idworld/frames.py`, one rule for every dataset). For each training sequence:
  - F30 = 30 evenly spaced frames where the person is visible.
    - CCPG (`ccpg_cache.py`, `ccpg_visible.py`): BiRefNet_lite mask area in (0.03, 0.6) and the middle 80 % of the sequence.
    - CCGR-MINI (`ccgr_cache.py`) and MEVID (`mevid_items.py`): every tracklet frame.
  - F8 = 8 evenly spaced frames of F30.
  - Every imagined condition of the imagination head, the head expert and the render experts use F8.
- **Renders** (`stages/1_data/render.py`; inputs from `ccpg_items.py`, `ccgr_items.py`, `mevid_items.py`). A frozen image editor renders each F8 frame:
  - Qwen-Image-2.1 + the Viggle Qwen-Image-2.1 turbo v0.3 LoRA (fused, scale 1);
  - 4 Euler steps (σ = 1, 0.75, 0.5, 0.25 with the resolution shift), no classifier-free guidance;
  - condition 256 × 128 → each target 256 × 128.
  - All targets share one sequence with a block attention mask: each target sees the prompt prefix, the condition image, its own prompt and its own tokens. The targets are therefore independent of each other.
  - The prompts are in `configs/imagine_prompts.json` (silhouette, side view, back view, gray outfit).
  - The generated silhouette = mean over RGB > 0. The gray outfit is masked by it and composited onto the RGB frame.
  - Renders are used for training only.
- **Training sets** (`stages/1_data/build_train.py`). One layout for every dataset: `$IDWORLD_WORK/data/<ds>/<channel>/<key>/00-data.npy`, the same 8 frames in every channel.
- **Head-neck crops** (`stages/1_data/head_crops.py`).
  - YOLO11x-pose on the frame with its background removed (frame × the generated silhouette); keep the largest person.
  - Box from the face keypoints (≥ 2 with confidence ≥ 0.5): centre = their mean, side = max(2.2 × their spread, 0.55 × shoulder width, 12 px). Otherwise from the shoulders: side 0.75 × shoulder width, centre 0.75 × shoulder width above them.
  - The box reaches down to the shoulders.
  - Square crop of the masked frame → 256 × 256 → 64 × 64 (bicubic). No keypoints: a gray image (about 26 % of MEVID frames).
- **MEVID silhouettes** (`stages/1_data/silhouettes.py`).
  - BiRefNet_lite (1024 × 512, > 0.5) on F30 ∪ F8.
  - Then OpenGait's silhouette pretreatment: crop to the person's rows, resize to height 64 keeping the aspect ratio, centre on the median column, 64 × 64.
- **Training-set sizes.**

  | | training sequences | identities |
  |---|---|---|
  | CCPG | 8,187 | 100 |
  | CCGR-MINI | 27,507 | 571 |
  | MEVID | 6,339 | 104 |

## 4. Imagination head (imaginer) (`idworld/imaginer.py`, step 4: `stages/4_imagination_head/train.py`)
- **Context.** Linear(4,608 + 1 → 512) on the RGB recognizer's token grid: 32 × 16 tokens, 12 DINOv2 layers × 384, plus the human mask. A learned position embedding is added. It is computed once and shared by every imagined condition.
- **Queries.**
  - One learned query per target patch: 1 × 1 patches for the 32 × 22 silhouette map, 2 × 2 for the 64 × 32 and 32 × 32 maps.
  - For pose-preserving targets (silhouette, gray outfit), the RGB token at the same body position is added to the query:
    - silhouette: the token grid is sampled through the person box of the RGB recognizer's mask (gait silhouettes are height-normalised);
    - gray outfit: 1:1 with the token grid.
  - View changes and the head use cross-attention only.
- **Trunk.** 8 DiT blocks, d = 512, 8 heads: self-attention, cross-attention to the context, then an MLP. adaLN-Zero conditioning on an embedding of the imagined condition.
- **Output.** Linear → un-patchify → residual 3 × 3 conv refinement (zero-initialised). The output is the target, normalised by the per-condition mean / std of the training targets.
- **Loss per imagined condition:**
  - MSE on the normalised latent;
  - + 1.0 × (1 − cos) between the expert's embedding of the imagined latent and that of the real latent;
  - + 0.1 × cross-entropy through the expert's classifier (logit scale 16, label smoothing 0.1).
- **Schedule.**
  - Each step: P × K = 8 × 4 sequences, 4 sorted frames drawn from F8, and 3 imagined conditions (the silhouette every step, 2 of the other 4 at random).
  - AdamW, lr 2 × 10⁻⁴ (300-step warm-up, cosine), weight decay 0.05, gradient clip 1, bf16.
  - 10k steps from random initialisation. The RGB recognizer and the condition experts are frozen.
- **Checkpoints.** `$IDWORLD_WORK/imaginer/<ds>/<step>.pt`.

## 5. Test time (`idworld/infer.py`, `extract.py`, `idworld/stores.py`)
- **Frames.** All frames of a sequence, uniformly subsampled to at most 250 (the same rule for every test set).
- **Pre-processing** (`idworld/testsets.py`). As each benchmark's BiggerGait / CAL loader:
  - CCPG: the aligned 256 × 128 RGB;
  - CCGR-MINI: black-border removal + 256 × 128 letterbox of the AVI;
  - CASIA-B\*, SUSTech1K: the released RGB;
  - CCVID: every crop resized to 256 × 128;
  - MEVID: every crop padded to 1:2 and resized to 128 × 256 (as its training frames).
- **One forward** (`IDWorld.embed` in `idworld/infer.py`; `extract.py` runs it on every sequence of a split). The RGB recognizer runs once per chunk of 64 frames. The imagination head predicts the 5 latents of every frame. Each condition expert's deep layers read the latents of all frames out, with temporal max pooling inside. The condition heads read the same pass (section 6). The output holds the rgb embedding, the 5 imagined embeddings and `'cond': {'elevation', 'direction', 'outfit'}`.
- **Distances** (`idworld.stores.build`; `evaluate.py` and `stages/5_condition_table/fit.py` call it when a store is missing). Per imagined condition, the euclidean distance averaged over parts. Each probe row is z-scored over its candidates:
  - CCGR-MINI, CCVID, MEVID: the official gallery;
  - CCPG, CASIA-B\*, SUSTech1K: every sequence of the split, because these protocols rank against one gallery subset per view.

## 6. Condition heads (step 5: `stages/5_condition_table/features.py`, `stages/5_condition_table/heads.py`)
The condition heads predict three things about a sequence: the camera elevation, the walking direction and the outfit. The condition table (section 7) reads them.
- **Input.** Three linear heads on the RGB recognizer's own frozen DINOv2-S features from the SAME pass as the embeddings: [CLS ; mean patch token] of the last layer, averaged over 8 evenly spaced frames, 768-d.
- **Training.** Training labels only; 10 % of the training identities are held out for early stopping. Each model carries its own heads. The three RGB recognizers share the same frozen DINOv2-S, so the heads come out the same.
- **Camera elevation** (output `'elevation'`).
  - 5 levels: about 5°, 30°, 55°, 75°, and overhead.
  - CCGR-MINI training labels. Every training sequence is also seen down-sampled by 2 / 3 / 4, so that blur is not read as elevation.
  - Held-out accuracy 0.958.
  - At use, the probabilities are averaged over the sequences of each camera in the split. Elevation is a camera property; only the camera id is used.
- **Walking direction** (output `'direction'`; the key in the checkpoint is still `orientation`). 5 classes (front, front-diagonal, side, back-diagonal, back), from CCGR-MINI training labels, with the same down-sampled copies. Held-out accuracy 0.972.
- **Same outfit** (output `'outfit'`, an embedding). A pair head:
  - a 128-d projection, P(same) = σ(a · cos + b);
  - trained on same-person pairs of CCPG training identities (outfit code) and MEVID training identities (clothes id);
  - held-out AUC 0.790.
- **Output.** `$IDWORLD_WORK/condition_heads_<model>.pt`. `stages/export_checkpoints.py` puts the heads into the model file `idworld/<ds>.pt`.

## 7. Condition tables (`idworld/fusion.py`, step 5: `stages/5_condition_table/fit.py`)
A condition table has one column per imagined condition (silhouette, head, side view, back view, gray outfit), a base row, and one row per state of each of four relations between the probe and the gallery sequence.

- **Fused distance.** For a probe q and a gallery sequence g,

  D(q, g) = z_rgb + Σ_c w_c(q, g) · z_c,  with  w(q, g) = max(0, base + Σ_r E[row of the state of relation r]).

  - c runs over the five imagined conditions; z are the z-scored distances of section 5; r runs over the four relations.
  - No condition is decided hard. Every row is weighted by the probability of its state:
    - elevation, overhead, direction: E[row] = Σ_i Σ_j P_q(i) · P_g(j) · row[state(i, j)], where i and j are the levels of q and g, and P comes from the condition heads;
    - outfit: E[row] = P_same · row_same + (1 − P_same) · row_changed, with P_same = σ(a · cos + b) of the two outfit embeddings.
  - A weight below 0 is set to 0.

- **Relations and states.**

  | relation | read from | states |
  |---|---|---|
  | elevation | the camera elevation levels of q and g (5 levels) | same / 1 level apart / ≥ 2 levels apart |
  | overhead | how many of q and g are seen from overhead (the top elevation level) | neither / one / both |
  | direction | the walking direction classes of q and g (5 classes, 45° apart) | same / 45° / 90° / ≥ 135° |
  | outfit | P(same outfit) of q and g | same / changed |

  - All four relations are symmetric in probe and gallery: swapping q and g gives the same weights.
  - The first state of every relation means "no gap", and its row is zero. A pair with no gap at all gets the base weights.

- **Common-sense constraints** (constants in `idworld/fusion.py`). The fit cannot break them.
  - `SIGN`: which relation may raise or lower which imagined condition. An empty cell means no effect (the entry stays 0).

    | relation | silhouette | head | side view | back view | gray outfit |
    |---|---|---|---|---|---|
    | elevation gap | lower | lower | raise | raise | |
    | overhead | lower | lower | raise | raise | |
    | direction gap | | lower | raise | raise | |
    | outfit changed | raise | raise | | | raise |

    A viewpoint gap raises the canonical views (side, back) and lowers what is tied to the camera view (silhouette, head). An outfit change raises the imagined conditions that do not depend on clothing (silhouette, head, gray outfit).
  - `MONOTONE` (elevation, direction): the effect grows with the gap. Each state adds a non-negative step to the state before it. Overhead is not monotone: "one" and "both" each have their own magnitude.
  - `FLOOR`: the smallest allowed magnitude of some cells, so that every imagined condition acts where it helps.

    | cells | gait table | video table |
    |---|---|---|
    | outfit changed → silhouette, head, gray outfit | ≥ 0.1 | ≥ 0.1 |
    | overhead (one, both) → side view, back view | ≥ 0.1 | ≥ 0.1 |
    | elevation 1 level apart, direction 45° → side view, back view | no floor | ≥ 0.1 |

  - `BASE_FLOOR`: the smallest allowed base weight. Gait table: silhouette ≥ 0.25. Video table: silhouette ≥ 0.25, head ≥ 0.1.
  - The side view and the back view are 0 in the base and are not fit there: with no gap there is nothing to re-view. So the two views count only where a viewpoint gap is inferred.

- **Fit** (`fusion.fit`, `fusion.fit_table`).
  - **Data.** Training identities only. Test sets are used only for reporting.
  - **Free numbers.** The base weights of the silhouette, the head and the gray outfit, and one non-negative magnitude for every (relation, imagined condition, non-zero state) that `SIGN` allows: 3 + 28 numbers. For the monotone relations the magnitude is the step from the state before.
  - **Objective.** For each probe, score = 1 / rank of the first true match + 0.5 · hit@1, with the pairs that the protocol excludes removed. The gain of a source is the mean over its probes of (score under the fused distance − score under rgb alone). Each source's gain is divided by its scale, so every source counts the same. The scale is the largest absolute gain of one imagined condition alone (rgb + 0.5 × that condition). The objective is the mean over the sources of gain / scale, minus the L1 penalty below.
  - **Start and L1 penalty.** The fit starts from the predefined table `configs/condition_table_init.json`. It is pulled toward that table by the penalty λ · |table − init|₁, summed over the free numbers.
  - **Coordinate ascent, 2 passes.** In each pass, first the three base weights, then every cell, one at a time: every value of its grid is tried and the best is kept (the current value stays unless another one improves the objective).
    - base grid: {0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2};
    - grid of a magnitude that raises: {0, 0.1, 0.25, 0.5, 0.75, 1, 1.5};
    - grid of a magnitude that lowers: {0, 0.1, 0.2, 0.3, 0.5};
    - values below a floor are left out. For the monotone relations the grid is for one step, so a row can be larger than the grid maximum.
  - **Choice of λ.** λ is taken from {0, 0.002, 0.005, 0.01}. For each value, the table is fit on 90 % of the training identities of each source and the gain is measured on the other 10 %. The λ with the largest held-out gain is kept (the smallest one if equal). The final table is then fit with that λ on every training identity.
  - **Output.** `$IDWORLD_WORK/condition_tables.json`. The released tables are in `configs/condition_tables.json`; `evaluate.py` reads them unless `--tables` is given.

- **The two tables.** Both are fit on embeddings of the CCGR-MINI model (`extract.py --model ccgr` on `ccgr_train`, `ccpg_train`, `mevid_train`). This model never saw the identities it is fit on, except CCGR-MINI's own. The MEVID model itself is almost perfect on its own training identities, so they show no benefit of imagination.
  - **Gait table:** fit on the CCGR-MINI and the CCPG training identities. It is used by the CCPG and CCGR-MINI models and by every cross-domain test.
    - CCGR-MINI source: every 4th training tracklet; 2 random tracklets per identity form the gallery, the others are probes.
    - CCPG source: every 2nd training sequence; the probes are ranked against every sequence of the split, identical views excluded.
  - **Video table:** fit on the MEVID training identities and used by the MEVID model.
    - MEVID source: every training tracklet (its 8 training frames) against every other one; same identity under the same camera excluded.

- **Fitted values** (`configs/condition_tables.json`). Rows that are all zero are not shown.

  Gait table (λ = 0):

  | row | silhouette | head | side view | back view | gray outfit |
  |---|---|---|---|---|---|
  | base | 0.5 | 0 | 0 | 0 | 0 |
  | elevation: 1 level apart | 0 | −0.5 | 0.1 | 0 | 0 |
  | elevation: ≥ 2 levels apart | −0.1 | −1.0 | 0.2 | 0 | 0 |
  | overhead: one | −0.3 | 0 | 0.1 | 0.1 | 0 |
  | overhead: both | −0.5 | −0.1 | 0.1 | 0.1 | 0 |
  | outfit: changed | 0.1 | 0.1 | 0 | 0 | 0.1 |

  Video table (λ = 0.01):

  | row | silhouette | head | side view | back view | gray outfit |
  |---|---|---|---|---|---|
  | base | 1.5 | 0.75 | 0 | 0 | 0 |
  | elevation: 1 level apart | 0 | −0.2 | 1.5 | 1.5 | 0 |
  | elevation: ≥ 2 levels apart | −0.1 | −0.2 | 2.25 | 3.0 | 0 |
  | overhead: one | 0 | 0 | 0.1 | 0.1 | 0 |
  | overhead: both | −0.2 | 0 | 0.1 | 0.1 | 0 |
  | direction: 45° | 0 | 0 | 0.25 | 0.1 | 0 |
  | direction: 90° | 0 | −0.1 | 0.25 | 0.1 | 0 |
  | direction: ≥ 135° | 0 | −0.1 | 0.25 | 0.1 | 0 |
  | outfit: changed | 0.1 | 0.1 | 0 | 0 | 0.1 |

## 8. Protocols (`idworld/protocols.py`, `evaluate.py`)
- **CCPG:** Rank-1 under CL / UP / DN / BG and their mean; identical views excluded (OpenGait).
- **CCGR-MINI:** Rank-1 / mAP over the official gallery.
- **CASIA-B\*:** NM / BG / CL. **SUSTech1K:** CL / Overall. Single-view gallery, identical views excluded.
- **CCVID** (CAL protocol): General and cloth-changing (CC) Rank-1 / mAP.
- **MEVID:** overall Rank-1 / mAP; same identity under the same camera excluded.
- **Which model on which test set** (`TEST_SETS` in `idworld/evaluation.py`). CCPG model: CCPG. CCGR-MINI model: CCGR-MINI, and cross-domain CCPG, CASIA-B\*, SUSTech1K, CCVID. MEVID model: MEVID. The MEVID test uses the video table; all the others use the gait table.
- `evaluate.py` prints Tables 1-4 and writes every number to `$IDWORLD_WORK/results.json`.

## 9. What uses which data (fairness)
- **Test sets.** Used only for reporting. No test identity, frame or label is used for training, fitting or selection.
- **In-domain models.** The CCPG, CCGR-MINI and MEVID models (RGB recognizer, condition experts, imagination head) each train on their own training split only.
- **Shared across models**, all from training splits only:
  - the condition heads use CCGR-MINI training labels (elevation, walking direction) and CCPG + MEVID training pairs (outfit);
  - the gait table uses the CCGR-MINI and CCPG training identities;
  - the video table uses the MEVID training identities.
- **Consequence for the cross-domain tests** (CCGR-MINI model on CCPG, CASIA-B\*, SUSTech1K, CCVID):
  - the network weights are trained on CCGR-MINI only;
  - the condition table and the outfit head also saw CCPG training identities (never CCPG test identities);
  - the outfit head also saw MEVID training identities;
  - CASIA-B\*, SUSTech1K and CCVID contribute nothing at all.

## 10. Compute (one GPU)
| job | time |
|---|---|
| render (`stages/1_data/render.py`) | about 3 frames / s per generator worker; F8 of CCGR-MINI is 218,564 frames |
| render expert (`stages/3_teachers/train.sh`) | 8k iterations, about 1-2 h |
| head expert | 20k iterations, about 3 h (0.6 s / iteration) |
| MEVID silhouette expert | 3k iterations, about 4.5 h (5.2 s / iteration) |
| imagination head (`stages/4_imagination_head/train.py`) | 10k steps, 0.5-1.1 s / step (1.5-3 h) |
| condition heads (`stages/5_condition_table/heads.py`) | minutes |
| condition tables (`stages/5_condition_table/fit.py`) | about 5 minutes |
