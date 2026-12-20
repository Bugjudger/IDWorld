"""Step 1: data, MEVID: generator inputs and the training frames. Per training tracklet (track_train_info.txt: start, end, pid, outfit,
camera), F8 = 8 frames evenly spaced over the tracklet. Every crop is padded to 1:2 (W:H) with replicated borders, centred and resized to
128 x 256 (JPEG q95): the condition of the generator and the RGB frame of the training set (build_train.py).
  -> <ITEMS>/mevidtrain_items.pkl: list of {key '<tracklet>_<j>', seq, frame, cond, meta: pid, clothes, cam, track}
Usage: python stages/1_data/mevid_items.py"""

import os, sys, io, pickle, numpy as np, cv2
from PIL import Image

from idworld.paths import MEVID_RAW as D, ITEMS

A = f'{D}/annotation-data/mevid-v1-annotation-data'


def jpg(args, q=95):
    b = io.BytesIO()
    Image.fromarray(args).save(b, 'JPEG', quality=q)
    return b.getvalue()


def pad_1x2(rgb):
    """Pad to 1:2 (W:H) with replicated borders, then 128 x 256"""
    h, w = rgb.shape[:2]
    if h > 2 * w:
        d = h // 2 - w
        rgb = cv2.copyMakeBorder(rgb, 0, 0, d // 2, d - d // 2, cv2.BORDER_REPLICATE)
    elif h < 2 * w:
        d = 2 * w - h
        rgb = cv2.copyMakeBorder(rgb, d // 2, d - d // 2, 0, 0, cv2.BORDER_REPLICATE)
    return cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_AREA if rgb.shape[0] > 256 else cv2.INTER_CUBIC)


names = [l.strip() for l in open(f'{A}/train_name.txt')]
info = np.loadtxt(f'{A}/track_train_info.txt').astype(int)
items = []
for t, (s_, e, pid, outfit, cam) in enumerate(info):
    for j, i in enumerate(np.unique(np.linspace(s_, e, 8).round().astype(int))):
        args = np.asarray(Image.open(f'{D}/bbox_train/{names[i][:4]}/{names[i]}').convert('RGB'))
        items.append(
            dict(
                key=f'{t:04d}_{j:02d}',
                seq=f'{t:04d}',
                frame=j,
                cond=jpg(pad_1x2(args)),
                meta=dict(pid=int(pid), clothes=f'{pid}_{outfit}', cam=int(cam), track=t),
            )
        )
    if t % 1000 == 0:
        print(t, len(items), flush=True)
os.makedirs(ITEMS, exist_ok=True)
pickle.dump(items, open(f'{ITEMS}/mevidtrain_items.pkl', 'wb'))
print(len(items), 'items,', len(info), 'tracklets')
