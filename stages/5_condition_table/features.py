"""Step 5: condition features of the labelled training sets, through each model's own student pass (the frozen DINOv2-S of BiggerGait):
[CLS ; mean patch token] of the last layer, averaged over 8 evenly spaced frames (infer.cond_frames), exactly as IDWorld.embed computes
them at test time. Sets: CCGR-MINI training tracklets (every 4th, as testsets.ccgr('train')) at full resolution and down-sampled by
2 / 3 / 4 (augmentation of the elevation and orientation heads, so blur is not read as elevation); CCPG training sequences (ids 000-099,
every 2nd); MEVID training tracklets (the 8 frames of the training set of step 1, stages/1_data/build_train.py).
-> <OUT>/cond_feats.pt {model: {set: {'keys', 'F' (n, 768)}}}, read by heads.py.
Usage: python stages/5_condition_table/features.py [--out <WORK>]"""

import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

from idworld import config as C, testsets as TS
from idworld.models import load_opengait, student_front
from idworld.infer import cond_frames
from idworld.paths import OUT as OUT_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=OUT_DIR)
ap.add_argument('--models', default=','.join(C.DATASETS))
args = ap.parse_args()
MODELS = args.models.split(',')
BG = {m: load_opengait(*C.DATASETS[m]['student'], tag=f'cond_{m}') for m in MODELS}


def mevid_train():
    FR = json.load(open(f'{C.DATA}/mevid/frames.json'))
    return [dict(key=k) for k in sorted(FR)], lambda k: np.load(f'{C.DATA}/mevid/rgb/{k}/00-data.npy')


SETS = {'ccgr_train': lambda: TS.ccgr('train')[:2], 'ccpg_train': lambda: TS.ccpg('train'), 'mevid_train': mevid_train}
DOWN = {'ccgr_train': (1, 2, 3, 4), 'ccpg_train': (1,), 'mevid_train': (1,)}


@torch.no_grad()
def feats(x, d):
    """(8, 3, 256, 128) uint8 -> {model: (768,)}; d > 1: the frames at 1/d of the resolution (bilinear down, then up)"""
    x = torch.as_tensor(x).cuda()
    if d > 1:
        x = (
            F.interpolate(
                F.interpolate(x.float(), scale_factor=1 / d, mode='bilinear', antialias=True),
                size=x.shape[-2:],
                mode='bilinear',
            )
            .round()
            .clamp(0, 255)
            .byte()
        )
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return {m: student_front(BG[m], x[None], cond=True)[3].float().mean(0).cpu() for m in MODELS}


OUT = {m: {} for m in MODELS}
for name, mk in SETS.items():
    seqs, load = mk()
    keys = [s['key'] for s in seqs]
    acc = {(m, d): [] for m in MODELS for d in DOWN[name]}
    take = lambda k: (lambda v: v[cond_frames(len(v))])(load(k))
    with ThreadPoolExecutor(16) as ex:
        for j, x in enumerate(ex.map(take, keys)):
            for d in DOWN[name]:
                for m, f in feats(x, d).items():
                    acc[(m, d)].append(f)
            if j % 1000 == 0:
                print(name, j, len(keys), flush=True)
    for (m, d), v in acc.items():
        OUT[m][name if d == 1 else f'{name}_x{d}'] = {'keys': keys, 'F': torch.stack(v)}
torch.save(OUT, f'{args.out}/cond_feats.pt')
print(
    'saved',
    f'{args.out}/cond_feats.pt',
    {m: {s: tuple(v['F'].shape) for s, v in o.items()} for m, o in OUT.items()},
    flush=True,
)
os._exit(0)
