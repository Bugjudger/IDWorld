"""Step 1: data, CCPG: memory-mapped uint8 frame caches, read by every later script.
  train (ids 000-099): every aligned RGB frame of CCPG-ratio-pkl and its official 64 x 64 silhouette (CCPG-sils-64_64), frame-aligned
        -> <CACHE>/ccpg_train/{rgb.npy (N, 256, 128, 3), sil.npy (N, 64, 64), index.npz: seq_pid, seq_key 'pid/type/view', seq_start, seq_len}
  test (ids 100-199): at most 250 frames per sequence (uniform subsample, as OpenGait's frames_all_limit), RGB + silhouette
        -> <CACHE>/ccpg_test/{rgb.npy, sil.npy, index.npz}
Usage: python stages/1_data/ccpg_cache.py train|test"""

import os, sys, glob, pickle, numpy as np
from concurrent.futures import ThreadPoolExecutor

from idworld.paths import CCPG_RAW, CACHE

R = f'{CCPG_RAW}/CCPG-ratio-pkl'
split = sys.argv[1]
O = f'{CACHE}/ccpg_{split}'
os.makedirs(O, exist_ok=True)
sil_of = lambda k: np.asarray(pickle.load(open(glob.glob(f'{CCPG_RAW}/CCPG-sils-64_64/{k}/*.pkl')[0], 'rb')))
n_frames = lambda f: len(
    pickle.load(open(f.replace('-aligned-rgbs.pkl', '-ratios.pkl'), 'rb'))
)  # one float per frame: cheap
fs = sorted(
    f for f in glob.glob(f'{R}/*/*/*/*-aligned-rgbs.pkl') if (int(f.split('/')[-4]) < 100) == (split == 'train')
)
keys = ['/'.join(f.split('/')[-4:-1]) for f in fs]
lens = [n_frames(f) for f in fs]
idx = [np.arange(L) if split == 'train' or L <= 250 else np.linspace(0, L - 1, 250).round().astype(int) for L in lens]
ln = np.array([len(i) for i in idx])
st = np.concatenate([[0], np.cumsum(ln)[:-1]])
N = int(ln.sum())
print(f'CCPG {split}: {len(fs)} sequences, {N} frames', flush=True)
rg = np.lib.format.open_memmap(f'{O}/rgb.tmp.npy', mode='w+', dtype=np.uint8, shape=(N, 256, 128, 3))
sl = np.lib.format.open_memmap(f'{O}/sil.tmp.npy', mode='w+', dtype=np.uint8, shape=(N, 64, 64))


def put(i):
    x = pickle.load(open(fs[i], 'rb'))
    s = sil_of(keys[i])
    assert len(x) == len(s) == lens[i], (keys[i], len(x), len(s), lens[i])
    rg[st[i] : st[i] + ln[i]] = x[idx[i]].transpose(0, 2, 3, 1)
    sl[st[i] : st[i] + ln[i]] = s[idx[i]]


with ThreadPoolExecutor(32) as ex:
    for j, _ in enumerate(ex.map(put, range(len(fs)))):
        if j % 1000 == 0:
            print(split, j, len(fs), flush=True)
rg.flush()
sl.flush()
del rg, sl
os.replace(f'{O}/rgb.tmp.npy', f'{O}/rgb.npy')
os.replace(f'{O}/sil.tmp.npy', f'{O}/sil.npy')
np.savez(
    f'{O}/index.npz',
    seq_pid=np.array([int(k.split('/')[0]) for k in keys]),
    seq_key=np.array(keys),
    seq_start=st,
    seq_len=ln,
)
print('done', O, flush=True)
