#!/usr/bin/env bash
# Step 2: train the RGB recognizer (student) of a dataset that has no official BiggerGait model. In the paper this is MEVID only;
# CCPG and CCGR-MINI use the official BiggerGait checkpoints.
#   bash stages/2_student/train.sh mevid [gpu]
# Config: configs/students/<dataset>.yaml. BiggerGait from DINOv2-S on the training tracklets of step 1: 8 frames per tracklet,
# P x K = 8 x 4, SGD lr 0.1 (x 0.1 at 15k and 25k), 30k iterations.
exec bash "$(dirname "$0")/../3_teachers/train.sh" "$1" rgb "${2:-0}"
