"""Everything that differs between datasets is listed here: where the student and the teachers are. The method, the channels and every
hyper-parameter are shared. A weight file is taken from $IDWORLD_CHECKPOINTS (the released weights, default checkpoints/) when present,
otherwise from the run that trains it (step 2, stages/2_student/train.sh, for the MEVID student; step 3, stages/3_teachers/train.sh, for
the teachers). The official BiggerGait / FoundationGait checkpoints are read from $IDWORLD_MODELS/OpenGait."""

import os, json
from .paths import REPO as REL, CHECKPOINTS as CKPT, MODELS, DATA, TEACHER_RUNS, PARTITIONS

CHANNELS = ['sil', 'head', 'view_side', 'view_back', 'cloth_grey_bg']  # imagined channels, in this order everywhere
ALIGNED = ['sil', 'cloth_grey_bg']  # pose-preserving targets: aligned query path


def released(name, run):
    """$IDWORLD_CHECKPOINTS/<name>.pt if released, else the output of the training run (steps 2-3)"""
    rel = f'{CKPT}/{name}.pt'
    return rel if os.path.exists(rel) else run


def teacher_ckpt(ds, ch, it):
    """A teacher trained here (step 3, stages/3_teachers/train.sh: render teachers 8k, head teachers 20k)"""
    return released(
        f'teachers/{ds}_{ch}',
        f'{TEACHER_RUNS}/IDWorld_{ds}_{ch}/BiggerGait__DINOv2/{ds}_{ch}/checkpoints/{ds}_{ch}-{it:05d}.pt',
    )


def fg_ckpt(ds):
    """FoundationGait 0.03B finetuned here (step 3, datasets without an official checkpoint)"""
    return released(
        f'teachers/{ds}_sil',
        f'{TEACHER_RUNS}/IDWorld_{ds}_sil30/FoundationGait_Scaling_Finetune/{ds}_sil/checkpoints/{ds}_sil-03000.pt',
    )


T = lambda ds, ch: f'{REL}/configs/teachers/{ds}_{ch}.yaml'
BG = f'{MODELS}/OpenGait'  # the official BiggerGait checkpoints (Hugging Face opengait/OpenGait: CCPG/..., CCGR/...)
FG = f'{MODELS}/OpenGait/FoundationGait'  # the official FoundationGait checkpoints (same repo: {CCPG,CCGR-MINI,pretraining}/0.03B/...)
DATASETS = {
    'ccpg': {
        'student': (
            f'{REL}/configs/students/ccpg.yaml',  # the official BiggerGait CCPG model
            f'{BG}/CCPG/BiggerGait__DINOv2/BiggerGait__Dinov2/BiggerGait__SmallDINOv2_Gaitbase_84Frame30_448224_6432HPP32_NoAlign_Sep12B_WiMask-30000.pt',
        ),
        'teachers': {
            'sil': (
                'foundationgait',
                f'{REL}/configs/silhouette/ccpg.yaml',
                f'{FG}/CCPG/0.03B/FoundationGait_Scaling_L1484_C4821_B1632_wd0-03000.pt',
            ),
            'head': ('biggergait', T('ccpg', 'head'), teacher_ckpt('ccpg', 'head', 20000)),
            **{
                m: ('biggergait', T('ccpg', m), teacher_ckpt('ccpg', m, 8000))
                for m in ('view_side', 'view_back', 'cloth_grey_bg')
            },
        },
        'official_train': f'{PARTITIONS}/CCPG/CCPG.json',
    },
    'ccgr': {
        'student': (
            f'{REL}/configs/students/ccgr.yaml',  # the official BiggerGait CCGR-MINI model
            f'{BG}/CCGR/BiggerGait__Dinov2/BiggerGait__Dinov2_Group/BiggerGait__SmallDINOv2_Gaitbase_84Frame30_448224_6432HPP32_NoAlign_Sep12B_WiMask_Share_2B_6G-30000.pt',
        ),
        'teachers': {
            'sil': (
                'foundationgait',
                f'{REL}/configs/silhouette/ccgr.yaml',
                f'{FG}/CCGR-MINI/0.03B/1_FoundationGait_Scaling_L1484_C4821_B3216_Stage1of1_6k_wd0-06000.pt',
            ),
            'head': ('biggergait', T('ccgr', 'head'), teacher_ckpt('ccgr', 'head', 20000)),
            **{
                m: ('biggergait', T('ccgr', m), teacher_ckpt('ccgr', m, 8000))
                for m in ('view_side', 'view_back', 'cloth_grey_bg')
            },
        },
        'official_train': f'{PARTITIONS}/CCGR-MINI/CCGR-MINI.json',
    },
    'mevid': {  # no official BiggerGait / FoundationGait model for MEVID: the student (step 2) and the silhouette teacher (step 3) are trained here too
        'student': (
            f'{REL}/configs/students/mevid.yaml',
            released(
                'students/mevid',
                f'{TEACHER_RUNS}/IDWorld_mevid_rgb/BiggerGait__DINOv2/mevid_rgb/checkpoints/mevid_rgb-30000.pt',
            ),
        ),
        'teachers': {
            'sil': ('foundationgait', T('mevid', 'sil'), fg_ckpt('mevid')),
            'head': ('biggergait', T('mevid', 'head'), teacher_ckpt('mevid', 'head', 20000)),
            **{
                m: ('biggergait', T('mevid', m), teacher_ckpt('mevid', m, 8000))
                for m in ('view_side', 'view_back', 'cloth_grey_bg')
            },
        },
        'official_train': None,
    },
}


def labels(ds, kind):
    """Class index of each training identity as the teacher was trained (OpenGait: sorted id strings of its partition)."""
    if kind == 'foundationgait' and DATASETS[ds]['official_train']:
        ids = json.load(open(DATASETS[ds]['official_train']))['TRAIN_SET']
    else:
        ids = json.load(open(f'{DATA}/{ds}/train.json'))['TRAIN_SET']
    return {str(p): i for i, p in enumerate(sorted(str(p) for p in ids))}
