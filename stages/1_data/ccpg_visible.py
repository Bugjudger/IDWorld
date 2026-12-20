"""Step 1: data, CCPG: the frames of every training sequence where the person is visible (render.py renders 8 of them per sequence).
BiRefNet_lite on each aligned RGB frame: bicubic x2 to 512 x 256 -> 1024 x 512 (fp16) -> sigmoid -> 512 x 256 -> > 0.5. A frame is visible
if the mask covers 3-60 % of the cell and the frame lies in the middle 80 % of the sequence.
  -> <CACHE>/ccpg_train/area/<key>.npy (mask fraction per frame), then (--merge) <CACHE>/ccpg_train/visible.json {key: [frame, ...]}
Usage: python stages/1_data/ccpg_visible.py [--worker k --nworkers n]; python stages/1_data/ccpg_visible.py --merge"""

import os, sys, json, argparse, numpy as np

from idworld.paths import MODELS, CACHE

ap = argparse.ArgumentParser()
ap.add_argument('--worker', type=int, default=0)
ap.add_argument('--nworkers', type=int, default=1)
ap.add_argument('--merge', action='store_true')
args = ap.parse_args()
C = f'{CACHE}/ccpg_train'
ix = np.load(f'{C}/index.npz')
KEYS, ST, LN = [str(k) for k in ix['seq_key']], ix['seq_start'], ix['seq_len']

if args.merge:
    out = {}
    for k, T in zip(KEYS, LN):
        area = np.load(f'{C}/area/{k}.npy')
        t = np.arange(T)
        out[k] = np.nonzero((area > 0.03) & (area < 0.6) & (t >= int(0.1 * T)) & (t < int(0.9 * T) + 1))[0].tolist()
    json.dump(out, open(f'{C}/visible.json', 'w'))
    print(len(out), 'sequences,', sum(map(len, out.values())), 'visible frames')
    sys.exit()

import torch, torch.nn.functional as F
from transformers import AutoModelForImageSegmentation

seg = (
    AutoModelForImageSegmentation.from_pretrained(f'{MODELS}/BiRefNet_lite', trust_remote_code=True)
    .cuda()
    .eval()
    .half()
)
MEAN = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)
rgb = np.load(f'{C}/rgb.npy', mmap_mode='r')
for i in range(args.worker, len(KEYS), args.nworkers):
    o = f'{C}/area/{KEYS[i]}.npy'
    if os.path.exists(o):
        continue
    x = torch.from_numpy(np.ascontiguousarray(rgb[ST[i] : ST[i] + LN[i]])).cuda().permute(0, 3, 1, 2).float() / 255
    ms = []
    with torch.no_grad():
        for j in range(0, len(x), 32):
            c = F.interpolate(x[j : j + 32], (512, 256), mode='bicubic', align_corners=False).clamp(0, 1)
            p = (
                seg(F.interpolate((c - MEAN) / STD, (1024, 512), mode='bilinear', align_corners=False).half())[-1]
                .sigmoid()
                .float()
            )
            ms.append(F.interpolate(p, (512, 256), mode='bilinear', align_corners=False)[:, 0] > 0.5)
    os.makedirs(os.path.dirname(o), exist_ok=True)
    np.save(o + '.tmp.npy', torch.cat(ms).float().mean((1, 2)).cpu().numpy().astype(np.float32))
    os.replace(o + '.tmp.npy', o)
    if i % 500 == args.worker:
        print(f'worker {args.worker}: {i}/{len(KEYS)}', flush=True)
