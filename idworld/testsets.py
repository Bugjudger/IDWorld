"""Sequences of every evaluation split: (key, metadata) lists and a loader key -> frames (T, 3, H, W) uint8.
One rule for every set: all frames of a sequence, uniformly subsampled to at most 250. Pre-processing = each benchmark's standard one for
BiggerGait (CCPG: the aligned 256 x 128 RGB; CCGR-MINI: black-border removal + 256 x 128 letterbox of the AVI; CASIA-B*, SUSTech1K: the
released RGB; CCVID: every crop resized to 256 x 128 (the CAL loader); MEVID: every crop padded to 1:2 and resized to 128 x 256).
"""

import os, io, sys, json, pickle, numpy as np

FMAX = 250
from .paths import PARTITIONS as OG, CCGR_RAW, CASIAB_RAW, SUSTECH_RAW, CCVID_RAW as CCVID, MEVID_RAW as MEVID, CACHE

CCPG_TEST, CCPG_TRAIN = f'{CACHE}/ccpg_test', f'{CACHE}/ccpg_train'  # frame caches of the CCPG RGB pickles (step 1, stages/1_data/ccpg_cache.py)


def even(n, k=FMAX):
    return np.arange(n) if n <= k else np.linspace(0, n - 1, k).round().astype(int)


def ccpg(split):
    """Split 'test' (ids 100-199, all) or 'train' (ids 000-099, every 2nd sequence)"""
    d = CCPG_TEST if split == 'test' else CCPG_TRAIN
    ix = np.load(f'{d}/index.npz')
    rgb = np.load(f'{d}/rgb.npy', mmap_mode='r')
    rows = [(str(k), int(s), int(l)) for k, s, l in zip(ix['seq_key'], ix['seq_start'], ix['seq_len'])]
    if split == 'train':
        rows = [r for r in rows if int(r[0][:3]) < 100][::2]
    seqs = [
        dict(key=k, pid=k.split('/')[0], type=k.split('/')[1], view=k.split('/')[2].split('_')[0]) for k, _, _ in rows
    ]
    S = {k: (s, l) for k, s, l in rows}

    def load(key):
        s, l = S[key]
        return np.ascontiguousarray(rgb[s + even(l)].transpose(0, 3, 1, 2))

    return seqs, load


def ccgr(split):
    """Split 'test' (official TEST_SET) or 'train' (TRAIN_SET, every 4th tracklet)"""
    from .avi_loader import read_avi, remove_black_border_batch

    J = json.load(open(f'{OG}/CCGR-MINI/CCGR-MINI.json'))
    R = f'{CCGR_RAW}/CCGR-MINI-RGB-V1'
    S = [
        (p, t, v)
        for p in J['TEST_SET' if split == 'test' else 'TRAIN_SET']
        if os.path.isdir(f'{R}/{p}')
        for t in sorted(os.listdir(f'{R}/{p}'))
        for v in sorted(os.listdir(f'{R}/{p}/{t}'))
    ]
    if split == 'train':
        S = S[::4]
    seqs = [dict(key='-'.join(s), pid=s[0], type=s[1], view=s[2]) for s in S]
    P = {'-'.join(s): '/'.join(s) for s in S}

    def load(key):
        d = f'{R}/{P[key]}'
        v = read_avi(os.path.join(d, [f for f in sorted(os.listdir(d)) if f.endswith('.avi')][0]))
        return remove_black_border_batch(v[even(len(v))]).clamp(0, 255).byte().numpy()

    return seqs, load, J['GALLERY_SET']


def indoor(ds):
    """CASIA-B* (casiab-128-end2end, RGB at pickle index 2) / SUSTech1K (SUSTech1K-Released-pkl, Camera-RGB_raw at index 5)"""
    root, part, idx = {
        'casiab': (CASIAB_RAW, f'{OG}/CASIA-B/CASIA-B.json', 2),
        'sustech': (SUSTECH_RAW, f'{OG}/SUSTech1K/SUSTech1K.json', 5),
    }[ds]
    S = [
        (p, t, v)
        for p in sorted(json.load(open(part))['TEST_SET'])
        if os.path.isdir(f'{root}/{p}')
        for t in sorted(os.listdir(f'{root}/{p}'))
        for v in sorted(os.listdir(f'{root}/{p}/{t}'))
    ]
    seqs = [dict(key='-'.join(s), pid=s[0], type=s[1], view=s[2]) for s in S]
    P = {'-'.join(s): '/'.join(s) for s in S}

    def load(key):
        d = f'{root}/{P[key]}'
        a = np.asarray(pickle.load(open(f'{d}/{sorted(os.listdir(d))[idx]}', 'rb')))
        if a.shape[-1] == 3:
            a = a.transpose(0, 3, 1, 2)  # SUSTech1K RGB is (T, H, W, 3)
        return np.ascontiguousarray(a[even(len(a))])

    return seqs, load


def ccvid():
    """Official query.txt / gallery.txt; camera = clip index (+12 for session3); clothes = pid + clothes label (CAL protocol)"""
    import h5py
    from PIL import Image

    sp = lambda f: [l.split() for l in open(f'{CCVID}/{f}') if l.strip()]
    Q, G = sp('query.txt'), sp('gallery.txt')
    H = {}
    seqs = [
        dict(
            key=k,
            pid=p,
            clothes=f'{p}_{c}',
            cam=int(k.split('_')[1]) + (12 if k.split('/')[0] == 'session3' else 0),
            role=r,
        )
        for r, L in (('query', Q), ('gallery', G))
        for k, p, c in L
    ]

    def load(key):
        if 'h' not in H:
            H['h'] = h5py.File(f'{CCVID}/ccvid.h5', 'r')
        g = H['h'][key]
        fs = sorted(g.keys())
        fs = [fs[i] for i in even(len(fs))]
        rs = lambda a: (
            a if a.shape[:2] == (256, 128) else np.asarray(Image.fromarray(a).resize((128, 256), Image.BILINEAR))
        )
        return np.stack([rs(g[f][:]) for f in fs]).transpose(0, 3, 1, 2)

    return seqs, load


def mevid_cond(x):
    """MEVID crop -> 1:2 with replicated borders -> 128 x 256 -> JPEG q95 round trip (exactly the training frames)"""
    import cv2
    from PIL import Image

    h, w = x.shape[:2]
    if h > 2 * w:
        d = h // 2 - w
        x = cv2.copyMakeBorder(x, 0, 0, d // 2, d - d // 2, cv2.BORDER_REPLICATE)
    elif h < 2 * w:
        d = 2 * w - h
        x = cv2.copyMakeBorder(x, d // 2, d - d // 2, 0, 0, cv2.BORDER_REPLICATE)
    x = cv2.resize(x, (128, 256), interpolation=cv2.INTER_AREA if x.shape[0] > 256 else cv2.INTER_CUBIC)
    b = io.BytesIO()
    Image.fromarray(x).save(b, 'JPEG', quality=95)
    return np.asarray(Image.open(b).convert('RGB'))


def mevid():
    """Official test tracklets (track_test_info.txt), queries = query_IDX.txt, gallery = the other test tracklets"""
    from PIL import Image

    A = f'{MEVID}/annotation-data/mevid-v1-annotation-data'
    names = [l.strip() for l in open(f'{A}/test_name.txt')]
    info = np.loadtxt(f'{A}/track_test_info.txt').astype(int)
    q = set(np.loadtxt(f'{A}/query_IDX.txt').astype(int).tolist())
    seqs = [
        dict(key=f'{t:04d}', pid=int(p), clothes=f'{p}_{o}', cam=int(c), role='query' if t in q else 'gallery')
        for t, (s, e, p, o, c) in enumerate(info)
    ]

    def load(key):
        s, e = info[int(key)][:2]
        fr = s + even(e - s + 1)
        return np.stack(
            [
                mevid_cond(np.asarray(Image.open(f'{MEVID}/bbox_test/{names[i][:4]}/{names[i]}').convert('RGB')))
                for i in fr
            ]
        ).transpose(0, 3, 1, 2)

    return seqs, load
