"""Step 1: data, CCGR-MINI: memory-mapped uint8 cache of the training tracklets (official TRAIN_SET). Per tracklet, F30 = 30 evenly spaced
frames of the AVI (linspace(0, T-1, 30).astype(int); every frame if T <= 30), and at those frames:
  rgb : black-border removal + 256 x 128 letterbox of the AVI frame (idworld/avi_loader.py, as the BiggerGait CCGR-MINI loader)
  sil : the official CCGR-MINI 64 x 64 silhouette (CCGR-MINI_64_64/<key>-sil.pkl, same frame count as the AVI)
  -> <CACHE>/ccgr_train/{rgb.npy (N, 256, 128, 3), sil.npy (N, 64, 64), index.npz: seq_key 'pid/type/view', seq_start, seq_len, seq_label}
Usage: python stages/1_data/ccgr_cache.py [nproc]"""

import os, sys, json, pickle, time, numpy as np
from multiprocessing import Pool

from idworld.paths import CCGR_RAW, PARTITIONS, CACHE
from idworld.avi_loader import read_avi, remove_black_border_batch

DR, DS = f'{CCGR_RAW}/CCGR-MINI-RGB-V1', f'{CCGR_RAW}/CCGR-MINI_64_64'
O = f'{CACHE}/ccgr_train'
NF = 30
J = json.load(open(f'{PARTITIONS}/CCGR-MINI/CCGR-MINI.json'))


def tracklets():
    return [
        (lab, typ, v)
        for lab in J['TRAIN_SET']
        if os.path.isdir(f'{DR}/{lab}')
        for typ in sorted(os.listdir(f'{DR}/{lab}'))
        for v in sorted(os.listdir(f'{DR}/{lab}/{typ}'))
        if os.path.exists(f'{DS}/{lab}/{typ}/{v}/{lab}-{typ}-{v}-sil.pkl')
    ]


def one(it):
    lab, typ, v = it
    d = f'{DR}/{lab}/{typ}/{v}'
    try:
        vid = read_avi(os.path.join(d, [f for f in sorted(os.listdir(d)) if f.endswith('.avi')][0]))
        T = len(vid)
        idx = np.linspace(0, T - 1, NF).astype(int) if T > NF else np.arange(T)
        rgb = remove_black_border_batch(vid[idx]).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        sil = np.asarray(pickle.load(open(f'{DS}/{lab}/{typ}/{v}/{lab}-{typ}-{v}-sil.pkl', 'rb')))
        if len(sil) != T:
            return it, None, f'len avi {T} sil {len(sil)}'
        return it, (rgb, sil[idx].astype(np.uint8)), ''
    except Exception as e:
        return it, None, repr(e)


if __name__ == '__main__':
    import torch

    torch.set_num_threads(1)
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    os.makedirs(O, exist_ok=True)
    t0 = time.time()
    IT = tracklets()
    N = len(IT) * NF
    print(f'{len(IT)} training tracklets ({len(set(i[0] for i in IT))} ids), <= {N} frames', flush=True)
    rgb = np.lib.format.open_memmap(f'{O}/rgb.npy.tmp', 'w+', np.uint8, (N, 256, 128, 3))
    sil = np.lib.format.open_memmap(f'{O}/sil.npy.tmp', 'w+', np.uint8, (N, 64, 64))
    K, S, L, Y = [], [], [], []
    p = 0
    bad = 0
    with Pool(nproc) as pool:
        for j, (it, r, err) in enumerate(pool.imap(one, IT, chunksize=4)):
            if r is None:
                bad += 1
                print('skip', '/'.join(it), err, flush=True)
                continue
            n = len(r[0])
            rgb[p : p + n] = r[0]
            sil[p : p + n] = r[1]
            K.append('/'.join(it))
            S.append(p)
            L.append(n)
            Y.append(it[0])
            p += n
            if j % 2000 == 0:
                print(time.strftime('%H:%M:%S'), j, len(IT), p, f'{time.time() - t0:.0f}s', flush=True)
    rgb.flush()
    sil.flush()
    del rgb, sil
    for k in ('rgb', 'sil'):
        os.replace(f'{O}/{k}.npy.tmp', f'{O}/{k}.npy')
    np.savez(
        f'{O}/index.npz',
        seq_key=np.array(K),
        seq_start=np.array(S),
        seq_len=np.array(L),
        seq_label=np.array(Y),
        n_rows=p,
    )
    print(f'done {len(K)} tracklets, {p} frames ({bad} skipped), {time.time() - t0:.0f}s', flush=True)
