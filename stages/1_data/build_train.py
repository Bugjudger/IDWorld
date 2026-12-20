"""Step 1: data, the training set of every dataset in ONE layout (OpenGait style, one folder per channel, the same frames in every channel).

  <DATA>/<ds>/<channel>/<pid>/<type>/<view>/00-data.npy   uint8
      rgb            (8, 3, 256, 128)  student input
      sil            (8, 64, 64)       official dataset silhouette (CCPG, CCGR-MINI). MEVID has none: a placeholder (the generated
                                       silhouette) is written here and replaced by the BiRefNet silhouette of silhouettes.py
      head           (8, 3, 64, 64)    head-neck crop (written by head_crops.py)
      view_side      (8, 3, 256, 128)  generated side view
      view_back      (8, 3, 256, 128)  generated back view
      cloth_grey_bg  (8, 3, 256, 128)  generated grey outfit inside the generated silhouette, the RGB frame outside
  <DATA>/<ds>/frames.json   {key: {"label": pid, "f8": [...], "f30": [...]}} frame numbers of each sequence
  <DATA>/<ds>/train.json    OpenGait partition (TRAIN_SET = the training identities)

Frames (one rule for every dataset, idworld/frames.py): F30 = 30 evenly spaced frames of the sequence where the person is visible;
F8 = 8 evenly spaced frames of F30, the frames that are rendered (render.py).
The generator outputs are read from the records of render.py (one pickle per frame: {'jpg': {modality: JPEG}, 'sil': PNG}).

Usage: python stages/1_data/build_train.py --dataset ccpg|ccgr|mevid [--workers 32]"""

import os, io, sys, json, pickle, argparse, numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from idworld.paths import CACHE, ITEMS, RENDERS as REC, MEVID_RAW, DATA
from idworld.frames import pick as even

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['ccpg', 'ccgr', 'mevid'])
ap.add_argument('--workers', type=int, default=32)
args = ap.parse_args()
OUT = f'{DATA}/{args.dataset}'
RENDERS = ('view_side', 'view_back', 'cloth_grey_bg')
dec = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert('RGB'))


def from_record(rec, cond):
    """Record of render.py + the condition frame (H, W, 3) -> {channel: (3, 256, 128)}"""
    J = rec['jpg']
    m = (
        np.asarray(
            Image.open(io.BytesIO(rec['sil'])).convert('L').resize((cond.shape[1], cond.shape[0]), Image.NEAREST)
        )
        > 127
    )
    o = {
        'view_side': dec(J['view_side']),
        'view_back': dec(J['view_back']),
        'cloth_grey_bg': np.where(m[..., None], dec(J['cloth_grey']), cond),
        'sil_gen': np.repeat(m[..., None].astype(np.uint8) * 255, 3, -1),
    }
    return {k: v.transpose(2, 0, 1) for k, v in o.items()}


def write(key, arrays):
    for ch, v in arrays.items():
        d = f'{OUT}/{ch}/{key}'
        os.makedirs(d, exist_ok=True)
        np.save(f'{d}/00-data.npy.tmp.npy', v)
        os.replace(f'{d}/00-data.npy.tmp.npy', f'{d}/00-data.npy')


if args.dataset == 'ccpg':
    # RGB = CCPG-ratio-pkl frames (frame cache of ccpg_cache.py), official 64 x 64 silhouettes frame-aligned with it, the visible frames of
    # ccpg_visible.py; records of render.py: <pid>/<type>_<view>_<frame>.pkl
    C = f'{CACHE}/ccpg_train'
    R = f'{REC}/ccpg'
    ix = np.load(f'{C}/index.npz')
    ST = {str(k): int(s) for k, s in zip(ix['seq_key'], ix['seq_start'])}
    rgb = np.load(f'{C}/rgb.npy', mmap_mode='r')
    sil = np.load(f'{C}/sil.npy', mmap_mode='r')
    vis = json.load(open(f'{C}/visible.json'))

    def one(key):
        f30 = even(sorted(vis[key]), 30)
        f8 = even(f30, 8)
        s0 = ST[key]
        pid, typ, view = key.split('/')
        rows = [from_record(pickle.load(open(f'{R}/{pid}/{typ}_{view}_{f}.pkl', 'rb')), rgb[s0 + f]) for f in f8]
        out = {
            'rgb': np.stack([rgb[s0 + f].transpose(2, 0, 1) for f in f8]),
            'sil': np.stack([sil[s0 + f] for f in f8]),
        }
        out.update({ch: np.stack([r[ch] for r in rows]) for ch in RENDERS})
        write(key, out)
        return key, pid, f8, f30  # label = the id string ('080')

    keys = sorted(k for k in vis if vis[k] and k in ST and int(k.split('/')[0]) < 100)

elif args.dataset == 'ccgr':
    # RGB = the letterboxed AVI frames of the BiggerGait CCGR-MINI loader; F30 = the 30 evenly spaced frames of every train tracklet
    # (frame cache of ccgr_cache.py: rgb / official silhouette per frame); the generator rendered F8 (items of ccgr_items.py, 'frame' = position in F30)
    C = f'{CACHE}/ccgr_train'
    R = f'{REC}/ccgrtrain'
    ix = np.load(f'{C}/index.npz')
    KEYS, ST, LN = [str(k) for k in ix['seq_key']], ix['seq_start'], ix['seq_len']
    Q = {k: q for q, k in enumerate(KEYS)}
    rgb = np.load(f'{C}/rgb.npy', mmap_mode='r')
    sil = np.load(f'{C}/sil.npy', mmap_mode='r')
    items = pickle.load(open(f'{ITEMS}/ccgrtrain_items.pkl', 'rb'))
    POS = {}
    for it in items:
        POS.setdefault(it['seq'].split('/', 1)[1], []).append((it['frame'], it['key'], it['cond']))
    del items

    def one(key):
        q = Q[key]
        f30 = list(range(int(LN[q])))
        its = sorted(POS[key])
        if not all(os.path.exists(f'{R}/{k}.pkl') for _, k, _ in its):
            return None  # a render is missing: skip the tracklet
        f8 = [p for p, _, _ in its]
        rows = [from_record(pickle.load(open(f'{R}/{k}.pkl', 'rb')), dec(c)) for _, k, c in its]
        out = {
            'rgb': np.stack([rgb[ST[q] + p].transpose(2, 0, 1) for p in f8]),
            'sil': np.stack([sil[ST[q] + p] for p in f8]),
        }
        out.update({ch: np.stack([r[ch] for r in rows]) for ch in RENDERS})
        write(key, out)
        return key, key.split('/')[0], f8, f30

    keys = sorted(k for k in POS if k in Q)

else:
    # MEVID (public Kitware release): train tracklets of track_train_info.txt; every crop padded to 1:2 and resized to 128 x 256
    # (mevid_items.py); F8 = the 8 rendered frames. Records of render.py: mevidtrain/<track>_<j>.pkl; the condition images are in the items
    R = f'{REC}/mevidtrain'
    items = pickle.load(open(f'{ITEMS}/mevidtrain_items.pkl', 'rb'))
    SEQ = {}
    D = f'{MEVID_RAW}/annotation-data/mevid-v1-annotation-data'
    info = np.loadtxt(f'{D}/track_train_info.txt').astype(int)
    for it in items:
        SEQ.setdefault(int(it['seq']), []).append(it)
    del items

    def keyof(t):
        s, e, pid, outfit, cam = info[t]
        return f'{pid}/{pid}_{outfit}/{cam}_{t:04d}'  # <pid>/<clothes>/<camera>_<tracklet>

    def one(t):
        its = sorted(SEQ[t], key=lambda i: i['frame'])
        s, e = info[t][:2]
        if not all(os.path.exists(f'{R}/{i["key"]}.pkl') for i in its):
            return None
        conds = [dec(i['cond']) for i in its]
        rows = [from_record(pickle.load(open(f'{R}/{i["key"]}.pkl', 'rb')), c) for i, c in zip(its, conds)]
        out = {'rgb': np.stack([c.transpose(2, 0, 1) for c in conds]), 'sil': np.stack([r['sil_gen'] for r in rows])}
        out.update({ch: np.stack([r[ch] for r in rows]) for ch in RENDERS})
        k = keyof(t)
        write(k, out)
        f8 = np.unique(np.linspace(s, e, 8).round().astype(int)).tolist()
        f30 = np.unique(np.linspace(s, e, 30).round().astype(int)).tolist()
        return k, int(info[t][2]), [int(x) for x in f8], [int(x) for x in f30]

    keys = sorted(SEQ)

os.makedirs(OUT, exist_ok=True)
with ThreadPoolExecutor(args.workers) as ex:
    res = [r for r in ex.map(one, keys) if r]
json.dump(
    {k: {'label': str(l), 'f8': [int(x) for x in f8], 'f30': [int(x) for x in f30]} for k, l, f8, f30 in res},
    open(f'{OUT}/frames.json', 'w'),
)
ids = sorted({k.split('/')[0] for k, *_ in res})
json.dump({'TRAIN_SET': ids, 'TEST_SET': ids[:2]}, open(f'{OUT}/train.json', 'w'))
print(f'{args.dataset}: {len(res)} of {len(keys)} training sequences, {len(ids)} identities -> {OUT}', flush=True)
