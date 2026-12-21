"""Evaluation stores: for one model on one split, the z-scored distances of rgb and of every imagined condition between each probe and its
candidates, with the protocol metadata and the condition feature of every sequence. Built from the embeddings of extract.py.

Distances: per condition, the euclidean distance averaged over parts (OpenGait). Each probe row is z-scored over its candidates:
  CCGR-MINI, CCVID, MEVID      the official gallery;
  CCPG, CASIA-B*, SUSTech1K    every sequence of the split (these protocols rank against one gallery subset per view).
The training stores (ccgr_train, ccpg_train, mevid_train) are used only to fit the condition tables."""

import glob
import json
import os

import numpy as np
import torch

from . import config as C
from . import protocols as PR
from . import testsets as TS
from .infer import part_distance
from .paths import FEATS, STORES

CH = PR.CH


def load_embeddings(model, set_name, feats_dir=FEATS):
    """Every shard of extract.py -> ({sequence key: row}, {condition: (n, 256, parts)})"""
    keys, E = [], {}
    for f in sorted(glob.glob(f'{feats_dir}/{model}_{set_name}_s*.pt')):
        d = torch.load(f, weights_only=False)
        keys += d['keys']
        for m, v in d['E'].items():
            E.setdefault(m, []).append(v)
    assert keys, f'no embeddings of {model} on {set_name}: run extract.py --model {model} --set {set_name}'
    return {k: i for i, k in enumerate(keys)}, {m: torch.cat(v) for m, v in E.items()}


def sequences(set_name):
    """The sequences of a split, with their protocol metadata"""
    ds, split = set_name.rsplit('_', 1)
    if set_name == 'mevid_train':  # the training tracklets of stages/1_data
        frames = json.load(open(f'{C.DATA}/mevid/frames.json'))
        return [dict(key=k, pid=v['label']) for k, v in sorted(frames.items())]
    if ds in ('ccpg', 'ccgr'):
        return getattr(TS, ds)(split)[0]
    if ds in ('casiab', 'sustech'):
        return TS.indoor(ds)[0]
    return getattr(TS, ds)()[0]  # ccvid, mevid


def build(model, set_name, feats_dir=FEATS, out_dir=STORES):
    """-> <out_dir>/<model>_<set_name>.pt"""
    pos, E = load_embeddings(model, set_name, feats_dir)
    ds, split = set_name.rsplit('_', 1)
    seqs = sequences(set_name)
    missing = sum(s['key'] not in pos for s in seqs)
    assert not missing, f'{model} on {set_name}: {missing} of {len(seqs)} sequences have no embeddings yet (run every shard of extract.py)'
    ix = torch.tensor([pos[s['key']] for s in seqs])
    E = {m: v[ix] for m, v in E.items()}
    if ds in ('ccpg', 'casiab', 'sustech'):  # gait protocols
        typ = np.array([s['type'] for s in seqs])
        if ds == 'ccpg':
            probes = [i for i in range(len(seqs)) if any(typ[i] in ps for ps in PR.CCPG_PROBES)]
        elif ds == 'sustech':
            probes = list(np.where(np.any([np.char.find(typ.astype(str), p) >= 0 for p in ('01', '02', '03', '04')], 0))[0])
        else:
            probes = list(np.where(np.isin(typ, ['nm-05', 'nm-06', 'bg-01', 'bg-02', 'cl-01', 'cl-02']))[0])
        D = {m: part_distance(E[m][probes], E[m]) for m in CH}
        S = PR.gait_store(set_name, seqs, D, probes)
    elif set_name == 'mevid_train':  # every training tracklet against every other one: the source of the video table
        D = {m: part_distance(E[m], E[m]) for m in CH}
        n = len(seqs)
        off = ~torch.eye(n, dtype=torch.bool, device='cuda')

        def zscore_without_self(d):
            mu = (d * off).sum(1, keepdim=True) / (n - 1)
            sd = (((d - mu) ** 2) * off).sum(1, keepdim=True).div(n - 1).sqrt()
            return ((d - mu) / (sd + 1e-6)).masked_fill(~off, 0.0)

        S = dict(name=set_name, Z=PR.stack({m: zscore_without_self(D[m]) for m in CH}), plab=PR.labels([s['pid'] for s in seqs]),
                 keys=[s['key'] for s in seqs])
        S['ulab'], S['ukeys'] = S['plab'], S['keys']
        S['pcam'] = S['ucam'] = np.array([int(s['key'].split('/')[2].split('_')[0]) for s in seqs])
    else:  # gallery protocols
        if set_name == 'ccgr_test':
            official = set(TS.ccgr('test')[2])
            gallery = np.array([s['key'] in official for s in seqs])
        elif ds == 'ccgr':  # training identities: an official-like gallery of 2 random tracklets per identity
            lab = np.array([s['pid'] for s in seqs])
            rng = np.random.RandomState(0)
            gallery = np.zeros(len(seqs), bool)
            for l in np.unique(lab):
                w = np.where(lab == l)[0]
                gallery[rng.choice(w, min(2, len(w)), replace=False)] = True
        else:
            gallery = np.array([s['role'] == 'gallery' for s in seqs])
        P, G = np.where(~gallery)[0], np.where(gallery)[0]
        D = {m: part_distance(E[m][P], E[m][G]) for m in CH}
        S = PR.gallery_store(set_name, seqs, D, gallery)
    S['model'] = model
    S['Fkeys'] = [s['key'] for s in seqs]
    S['F'] = E['cond_feat'].float()  # the condition feature of every sequence, read by the condition heads
    os.makedirs(out_dir, exist_ok=True)
    torch.save(S, f'{out_dir}/{model}_{set_name}.pt')
    print('store', f'{out_dir}/{model}_{set_name}.pt', tuple(S['Z'].shape), flush=True)
