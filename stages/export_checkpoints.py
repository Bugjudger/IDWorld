"""Collect the weights trained by steps 2-5 into checkpoints/ (weights only, optimiser state dropped), in the layout of the release:
  idworld/<dataset>.pt             the imagination head (step 4, 10k steps) + the condition heads (step 5) of one dataset
  teachers/<dataset>_<condition>.pt   every condition expert trained here (step 3)
  students/mevid.pt                the MEVID RGB recognizer (step 2)
The official BiggerGait / FoundationGait checkpoints stay in models/.

  python stages/export_checkpoints.py [--datasets ccpg,ccgr,mevid]
"""

import argparse
import os

import torch

from idworld import config as C
from idworld.paths import CHECKPOINTS, IMAGINERS, OUT

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', default=','.join(C.DATASETS))
args = ap.parse_args()


def save(obj, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(obj, dst + '.tmp')
    os.replace(dst + '.tmp', dst)
    print(f'{dst}  {os.path.getsize(dst) / 2**20:.0f} MB')


def export_opengait(src, dst):
    """OpenGait checkpoint {'model', 'optimizer', 'scheduler', 'iteration'} -> {'model', 'iteration'}"""
    if os.path.realpath(src) != os.path.realpath(dst):
        ck = torch.load(src, map_location='cpu', weights_only=False)
        save({'model': ck['model'], 'iteration': ck.get('iteration')}, dst)


for ds in args.datasets.split(','):
    ck = torch.load(f'{IMAGINERS}/{ds}/10000.pt', map_location='cpu', weights_only=False)
    ck['args'].pop('out', None)  # a local path
    ck['condition_heads'] = torch.load(f'{OUT}/condition_heads_{ds}.pt', map_location='cpu', weights_only=False)
    save(ck, f'{CHECKPOINTS}/idworld/{ds}.pt')
    for condition, (_, _, weights) in C.DATASETS[ds]['teachers'].items():
        if not weights.startswith(C.MODELS):  # an official checkpoint is not copied
            export_opengait(weights, f'{CHECKPOINTS}/teachers/{ds}_{condition}.pt')
    if not C.DATASETS[ds]['student'][1].startswith(C.MODELS):
        export_opengait(C.DATASETS[ds]['student'][1], f'{CHECKPOINTS}/students/{ds}.pt')
