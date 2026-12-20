"""Step 1: data, head-neck crops of every training sequence, one rule for every dataset (the rule of the generator records of render.py).

Per rendered frame (F8): YOLO11x-pose on the frame with the background removed (frame x the generated silhouette of the record), the
largest person. Head-neck box: the face keypoints (>= 2 with confidence >= 0.5) give the centre and the side max(2.2 x their spread,
0.55 x shoulder width, 12 px); otherwise the shoulders (side 0.75 x shoulder width, centre 0.75 x shoulder width above them); the box
reaches down to the shoulders. Square crop of the masked frame -> 256 x 256 -> 64 x 64 (bicubic). No keypoints: a grey image.
A record of render.py that already holds this crop ('neck') is used as it is; a record without it gets it here with the same code.
Run after build_train.py (it reads <DATA>/<ds>/frames.json).
  <DATA>/<ds>/head/<key>/00-data.npy    (8, 3, 64, 64)   at F8: training data of the head teacher and the imaginer's head target
Usage: python stages/1_data/head_crops.py --dataset ccpg|ccgr|mevid [--workers 32]"""

import os, io, sys, json, pickle, argparse, collections, numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from idworld.paths import MODELS, CACHE, ITEMS, RENDERS, DATA

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['ccpg', 'ccgr', 'mevid'])
ap.add_argument('--workers', type=int, default=32)
args = ap.parse_args()
OUT = f'{DATA}/{args.dataset}'
FR = json.load(open(f'{OUT}/frames.json'))
dec = lambda b: Image.open(io.BytesIO(b)).convert('RGB')


def kp_boxes(k):
    """(17, 3) COCO keypoints -> head-neck box (cx, cy, side) or None (the generator's rule)"""
    c = lambda i, th=0.5: k[i, 2] >= th
    fp = k[:5][k[:5, 2] >= 0.5]
    sh = c(5) and c(6)
    shw = np.linalg.norm(k[5, :2] - k[6, :2]) if sh else 0.0
    shy = k[5:7, 1].mean() if sh else None
    if len(fp) >= 2:
        spread = np.ptp(fp[:, :2], axis=0).max()
        cx, cy = fp[:, :2].mean(0)
        hs = max(2.2 * spread, 0.55 * shw, 12.0)
    elif sh:
        hs = max(0.75 * shw, 12.0)
        cx, cy = k[5:7, :2].mean(0) - np.array([0, 0.75 * shw])
    else:
        return None
    top = cy - 0.15 * hs - hs / 2
    bot = shy if shy is not None and shy > cy else cy + 0.9 * hs
    return cx, (top + bot) / 2, max(bot - top, hs)


def crop_sq(img, b, S=256):
    if b is None:
        return Image.new('RGB', (S, S), (128, 128, 128))
    cx, cy, side = b
    return img.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))).resize(
        (S, S), Image.BICUBIC
    )


YP, LOCK = None, __import__('threading').Lock()


def neck_of(rec, cond):
    """The record's head-neck crop, or the same crop computed here (the detector runs one call at a time)"""
    global YP
    if 'neck' in rec['jpg']:
        return dec(rec['jpg']['neck'])
    m = np.asarray(Image.open(io.BytesIO(rec['sil'])).convert('L').resize(cond.size, Image.NEAREST)) > 127
    om = Image.fromarray(np.asarray(cond) * m[..., None].astype(np.uint8))
    with LOCK:
        if YP is None:
            from ultralytics import YOLO

            YP = YOLO(f'{MODELS}/yolo11x-pose.pt')
        r = YP.predict(om, imgsz=512, conf=0.25, verbose=False, device=0)[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return crop_sq(om, None)
    j = int((r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).argmax())
    return crop_sq(om, kp_boxes(r.keypoints.data[j].cpu().numpy().astype(np.float32)))


def save(key, frames):
    """List of 8 (rec, cond PIL) -> <DATA>/<ds>/head/<key>/00-data.npy"""
    v = np.stack([np.asarray(neck_of(r, c).resize((64, 64), Image.BICUBIC)).transpose(2, 0, 1) for r, c in frames])
    d = f'{OUT}/head/{key}'
    os.makedirs(d, exist_ok=True)
    np.save(f'{d}/00-data.npy.tmp.npy', v)
    os.replace(f'{d}/00-data.npy.tmp.npy', f'{d}/00-data.npy')


if args.dataset == 'ccpg':  # records of render.py: <pid>/<type>_<view>_<frame>.pkl; the frames of the frame cache (ccpg_cache.py)
    R = f'{RENDERS}/ccpg'
    ix = np.load(f'{CACHE}/ccpg_train/index.npz')
    ST = {str(k): int(s) for k, s in zip(ix['seq_key'], ix['seq_start'])}
    rgb = np.load(f'{CACHE}/ccpg_train/rgb.npy', mmap_mode='r')

    def one(key):
        pid, typ, view = key.split('/')
        save(
            key,
            [
                (
                    pickle.load(open(f'{R}/{pid}/{typ}_{view}_{f}.pkl', 'rb')),
                    Image.fromarray(np.ascontiguousarray(rgb[ST[key] + f])),
                )
                for f in FR[key]['f8']
            ],
        )

elif args.dataset == 'ccgr':  # items of ccgr_items.py: 'frame' = position in F30, 'cond' = the condition image
    R = f'{RENDERS}/ccgrtrain'
    POS = collections.defaultdict(list)
    for it in pickle.load(open(f'{ITEMS}/ccgrtrain_items.pkl', 'rb')):
        POS[it['seq'].split('/', 1)[1]].append((it['frame'], it['key'], it['cond']))

    def one(key):
        save(key, [(pickle.load(open(f'{R}/{k}.pkl', 'rb')), dec(c)) for _, k, c in sorted(POS[key])])

else:  # MEVID: <pid>/<pid>_<outfit>/<cam>_<tracklet>
    R = f'{RENDERS}/mevidtrain'
    SEQ = collections.defaultdict(list)
    for it in pickle.load(open(f'{ITEMS}/mevidtrain_items.pkl', 'rb')):
        SEQ[int(it['seq'])].append(it)

    def one(key):
        its = sorted(SEQ[int(key.split('/')[2].split('_')[1])], key=lambda i: i['frame'])
        save(key, [(pickle.load(open(f'{R}/{i["key"]}.pkl', 'rb')), dec(i['cond'])) for i in its])


keys = sorted(FR)
with ThreadPoolExecutor(args.workers) as ex:
    for j, _ in enumerate(ex.map(one, keys)):
        if j % 2000 == 0:
            print(f'{args.dataset}: {j}/{len(keys)}', flush=True)
print(f'{args.dataset}: head-neck crops of {len(keys)} sequences -> {OUT}/head', flush=True)
