"""Step 1: data, CCGR-MINI: generator inputs. Per training tracklet, F8 = 8 evenly spaced frames of its F30 cache frames. Condition = the
letterbox content (non-black box) padded to 1:2 with replicated borders and resized to 128 x 256 (the same centring as the letterbox, so the
renders stay aligned with the cached RGB), JPEG q95. Items are ordered frame-slot-major, so a partial run covers every tracklet.
  -> <ITEMS>/ccgrtrain_items.pkl: list of {key 'train/<pid>/<type>/<view>/p<pos>', seq, frame (position in F30), cond, meta}
Usage: python stages/1_data/ccgr_items.py"""

import os, sys, io, pickle, numpy as np, cv2
from PIL import Image
from multiprocessing import Pool

from idworld.paths import CACHE, ITEMS

C = f'{CACHE}/ccgr_train'
NF = 8
IX = np.load(f'{C}/index.npz')
KEYS, ST, LN, LB = IX['seq_key'], IX['seq_start'], IX['seq_len'], IX['seq_label']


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


def one(job):
    q, slot, pos = job
    rgb = np.load(f'{C}/rgb.npy', mmap_mode='r')[ST[q] + pos]  # (256, 128, 3) letterboxed, zero padding
    nz = rgb.max(2) > 0
    ys, xs = np.where(nz.any(1))[0], np.where(nz.any(0))[0]
    crop = rgb[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] if len(ys) and len(xs) else rgb
    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pad_1x2(crop))).save(b, 'JPEG', quality=95)
    k = str(KEYS[q])
    return dict(
        key=f'train/{k}/p{pos:02d}',
        seq=f'train/{k}',
        frame=int(pos),
        cond=b.getvalue(),
        meta=dict(pid=str(LB[q]), slot=slot, pos=int(pos)),
    )


if __name__ == '__main__':
    jobs = sorted(
        (slot, q, int(pos))
        for q in range(len(KEYS))
        for slot, pos in enumerate(np.unique(np.linspace(0, LN[q] - 1, NF).round().astype(int)))
    )
    with Pool(32) as pool:
        items = pool.map(one, [(q, s, p) for s, q, p in jobs], chunksize=256)
    os.makedirs(ITEMS, exist_ok=True)
    pickle.dump(items, open(f'{ITEMS}/ccgrtrain_items.pkl', 'wb'))
    print(len(items), 'items from', len(KEYS), 'tracklets')
