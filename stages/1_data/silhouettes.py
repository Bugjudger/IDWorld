"""Step 1: data, gait silhouettes for a dataset that has none (MEVID), made the way gait datasets make theirs: a person segmentation of each RGB
frame (BiRefNet_lite at 1024 x 512, > 0.5), then OpenGait's silhouette pretreatment (crop to the person's rows, resize to height 64 keeping the
aspect ratio, centre on the median column, 64 x 64). Frames: F30 + F8 of build_train.py.
  <DATA>/<ds>/sil/<key>/00-data.npy    (8, 64, 64)  at F8 (empty mask -> zeros): the imaginer's silhouette target
  <DATA>/<ds>/sil30/<key>/00-data.npy  (n, 64, 64)  at sorted(F30 + F8), empty masks dropped (as OpenGait): training data of the silhouette teacher
Usage: python stages/1_data/silhouettes.py --dataset mevid [--worker k --nworkers n]"""

import os, sys, json, argparse, numpy as np, cv2, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

from idworld.testsets import mevid_cond, MEVID

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='mevid', choices=['mevid'])
ap.add_argument('--worker', type=int, default=0)
ap.add_argument('--nworkers', type=int, default=1)
args = ap.parse_args()
from idworld.paths import MODELS, DATA

OUT = f'{DATA}/{args.dataset}'
FR = json.load(open(f'{OUT}/frames.json'))
KEYS = sorted(FR)[args.worker :: args.nworkers]


def gait_silhouette(m, size=64):
    """OpenGait datasets/pretreatment.py (imgs2pickle) on one binary mask; None if (almost) empty"""
    img = m.astype(np.uint8) * 255
    if img.sum() <= 10000:
        return None
    y = img.sum(axis=1)
    top = (y != 0).argmax(axis=0)
    btm = (y != 0).cumsum(axis=0).argmax(axis=0)
    img = img[top : btm + 1, :]
    img = cv2.resize(img, (int(size * img.shape[1] / img.shape[0]), size), interpolation=cv2.INTER_CUBIC)
    xc = np.argmax(img.sum(axis=0).cumsum() > img.sum() / 2)
    if not xc:
        return None
    h = size // 2
    l, r = xc - h, xc + h
    if l <= 0 or r >= img.shape[1]:
        l += h
        r += h
        z = np.zeros((img.shape[0], h))
        img = np.concatenate([z, img, z], axis=1)
    return img[:, l:r].astype(np.uint8)


def save(key, ch, v):
    d = f'{OUT}/{ch}/{key}'
    os.makedirs(d, exist_ok=True)
    np.save(f'{d}/00-data.npy.tmp.npy', v)
    os.replace(f'{d}/00-data.npy.tmp.npy', f'{d}/00-data.npy')


from PIL import Image
from transformers import AutoModelForImageSegmentation

seg = (
    AutoModelForImageSegmentation.from_pretrained(f'{MODELS}/BiRefNet_lite', trust_remote_code=True)
    .cuda()
    .eval()
    .half()
)
MEAN = torch.tensor([0.485, 0.456, 0.406], device='cuda')[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device='cuda')[:, None, None]
names = [l.strip() for l in open(f'{MEVID}/annotation-data/mevid-v1-annotation-data/train_name.txt')]


def load(key):
    """The RGB frames exactly as the imaginer sees them (the pre-processing of mevid_items.py)"""
    fr = sorted(set(FR[key]['f30']) | set(FR[key]['f8']))
    return (
        key,
        fr,
        np.stack(
            [
                mevid_cond(
                    np.asarray(Image.open(f'{MEVID}/bbox_train/{names[f][:4]}/{names[f]}').convert('RGB'))
                ).transpose(2, 0, 1)
                for f in fr
            ]
        ),
    )


@torch.no_grad()
def masks(x):
    x = torch.from_numpy(x).cuda().float() / 255
    out = []
    for i in range(0, len(x), 32):
        p = (
            seg(F.interpolate((x[i : i + 32] - MEAN) / STD, (1024, 512), mode='bilinear', align_corners=False).half())[
                -1
            ]
            .sigmoid()
            .float()
        )
        out.append(F.interpolate(p, x.shape[-2:], mode='bilinear', align_corners=False)[:, 0] > 0.5)
    return torch.cat(out).cpu().numpy()


with ThreadPoolExecutor(16) as ex:
    for j, (key, fr, img) in enumerate(ex.map(load, KEYS)):
        sil = [gait_silhouette(m) for m in masks(img)]
        pos = {f: i for i, f in enumerate(fr)}
        save(
            key,
            'sil',
            np.stack([sil[pos[f]] if sil[pos[f]] is not None else np.zeros((64, 64), np.uint8) for f in FR[key]['f8']]),
        )
        keep = [s for s in sil if s is not None]
        save(key, 'sil30', np.stack(keep) if keep else np.zeros((1, 64, 64), np.uint8))
        if j % 500 == 0:
            print(f'[w{args.worker}] {j + 1}/{len(KEYS)}', flush=True)
print(f'{args.dataset} silhouettes: {len(KEYS)} sequences (worker {args.worker}/{args.nworkers})', flush=True)
