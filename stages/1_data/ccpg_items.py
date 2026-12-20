"""Step 1: data, CCPG: generator inputs, one per rendered frame: F8 of the visible frames of every training sequence (idworld/frames.py).
Condition = the aligned 256 x 128 RGB frame (JPEG q95).  -> <ITEMS>/ccpg_items.pkl: list of {key '<pid>/<type>_<view>_<frame>', seq, frame, cond}
Usage: python stages/1_data/ccpg_items.py"""

import os, sys, io, json, pickle, numpy as np
from PIL import Image

from idworld.paths import CACHE, ITEMS
from idworld.frames import pick

C = f'{CACHE}/ccpg_train'
ix = np.load(f'{C}/index.npz')
ST = {str(k): int(s) for k, s in zip(ix['seq_key'], ix['seq_start'])}
VIS = json.load(open(f'{C}/visible.json'))
rgb = np.load(f'{C}/rgb.npy', mmap_mode='r')
items = []
for key in sorted(VIS):
    if not VIS[key]:
        continue
    pid, typ, view = key.split('/')
    for f in pick(pick(sorted(VIS[key]), 30), 8):
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb[ST[key] + f])).save(b, 'JPEG', quality=95)
        items.append(dict(key=f'{pid}/{typ}_{view}_{f}', seq=key, frame=int(f), cond=b.getvalue()))
os.makedirs(ITEMS, exist_ok=True)
pickle.dump(items, open(f'{ITEMS}/ccpg_items.pkl', 'wb'))
print(len(items), 'items from', len(VIS), 'sequences')
