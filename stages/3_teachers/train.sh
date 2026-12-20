#!/usr/bin/env bash
# Step 3: the condition experts (teachers). Trains one teacher with OpenGait (patched, see third_party/), on one GPU. With channel rgb it
# trains the MEVID student instead (step 2: stages/2_student/train.sh calls this script).
#   bash stages/3_teachers/train.sh <dataset> <channel> [gpu]   channel: view_side | view_back | cloth_grey_bg | head | sil (MEVID) | rgb (the MEVID student)
#   e.g. bash stages/3_teachers/train.sh ccpg view_side 0
# Config: configs/teachers/<dataset>_<channel>.yaml (configs/students/<dataset>.yaml for rgb), with ${IDWORLD_*} expanded into
# $IDWORLD_WORK/configs/. Output: $IDWORLD_WORK/opengait/output/IDWorld_<dataset>_<data>/<model>/<save_name>/checkpoints/.
set -e
REL=$(cd "$(dirname "$0")/../.." && pwd); PY=${IDWORLD_PYTHON:-python}
export IDWORLD_WORK=${IDWORLD_WORK:-$REL/work} IDWORLD_MODELS=${IDWORLD_MODELS:-$REL/models} IDWORLD_DATASETS=${IDWORLD_DATASETS:-$REL/datasets}
export IDWORLD_OPENGAIT=${IDWORLD_OPENGAIT:-$REL/third_party/OpenGait} IDWORLD_CHECKPOINTS=${IDWORLD_CHECKPOINTS:-$REL/checkpoints}
if [ "$2" = rgb ]; then SRC=$REL/configs/students/$1.yaml; else SRC=$REL/configs/teachers/$1_$2.yaml; fi
CFG=$IDWORLD_WORK/configs/train_$1_$2.yaml; mkdir -p "$IDWORLD_WORK/configs" "$IDWORLD_WORK/opengait"
$PY -c "import os, sys; open(sys.argv[2], 'w').write(os.path.expandvars(open(sys.argv[1]).read()))" "$SRC" "$CFG"
cd "$IDWORLD_WORK/opengait"   # OpenGait writes ./output/... and reads ./configs/default.yaml
[ -e configs ] || ln -s "$IDWORLD_OPENGAIT/configs" configs
NOMASK=0; [ "$2" = head ] && NOMASK=1   # head crops: no mask gating (the mask branch was trained on whole bodies)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${3:-0} IDWORLD_NO_MASK=$NOMASK IDWORLD_GPU_RGB_TRF=1 \
  $PY -m torch.distributed.run --nproc_per_node=1 --master_port $((20000 + RANDOM % 20000)) "$IDWORLD_OPENGAIT/opengait/main.py" \
  --cfgs "$CFG" --phase train
