"""Embeddings of every sequence of a split: the original rgb feature and the 5 imagined ones, in one forward pass per chunk of frames.

  python extract.py --model ccgr --set ccpg_test [--shard 0 --nshards 2] [--ckpt work/imaginer/ccgr/10000.pt]
  -> $IDWORLD_WORK/feats/<model>_<set>_s<shard>.pt {'keys', 'E': {condition: (n, 256, parts) fp16}}

Which model on which set (the paper's protocol):
  ccpg   ccpg_test
  ccgr   ccgr_test, and cross-domain: ccpg_test, casiab_test, sustech_test, ccvid_test
  mevid  mevid_test
Training sets, only to fit the condition tables (stages/5_condition_table/fit.py): --model ccgr --set ccgr_train / ccpg_train / mevid_train.
--shard k --nshards n splits a set over n processes (one per GPU)."""

import os, sys, json, time, argparse, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor

from idworld import testsets as TS, config as C
from idworld.infer import IDWorld
from idworld.paths import FEATS

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=list(C.DATASETS))
ap.add_argument('--ckpt', default=None, help='default: the released checkpoints/idworld/<model>.pt')
ap.add_argument('--set', required=True)
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--out', default=None)
args = ap.parse_args()
args.out = args.out or FEATS
args.ckpt = args.ckpt or f'{C.CKPT}/idworld/{args.model}.pt'


def split(name):
    """-> (sequence dicts, loader)"""
    ds, sp = name.rsplit('_', 1)
    if ds == 'ccpg':
        return TS.ccpg(sp)
    if ds == 'ccgr':
        return TS.ccgr(sp)[:2]
    if ds in ('casiab', 'sustech'):
        return TS.indoor(ds)
    if ds == 'ccvid':
        return TS.ccvid()
    if name == 'mevid_test':
        return TS.mevid()
    if name == 'mevid_train':  # the 8 training frames of every training tracklet (stages/1_data)
        FR = json.load(open(f'{C.DATA}/mevid/frames.json'))
        return [dict(key=k, pid=v['label']) for k, v in sorted(FR.items())], lambda k: np.load(
            f'{C.DATA}/mevid/rgb/{k}/00-data.npy'
        )
    raise ValueError(name)


if __name__ == '__main__':
    seqs, load = split(args.set)
    keys = [s['key'] for s in seqs][args.shard :: args.nshards]
    os.makedirs(args.out, exist_ok=True)
    out = f'{args.out}/{args.model}_{args.set}_s{args.shard}.pt'
    model = IDWorld(args.model, args.ckpt)
    E = {}
    t0 = time.time()

    def prefetch(n=8):
        """Bounded read-ahead: at most n sequences in memory"""
        with ThreadPoolExecutor(4) as ex:
            fut = [ex.submit(load, k) for k in keys[:n]]
            for j, k in enumerate(keys):
                x = fut[j].result()
                fut[j] = None
                if j + n < len(keys):
                    fut.append(ex.submit(load, keys[j + n]))
                yield k, x

    for j, (k, x) in enumerate(prefetch()):
        for m, v in model.embed(
            x
        ).items():  # every channel embedding + 'cond_feat' (the condition feature of the same pass)
            if torch.is_tensor(v):
                E.setdefault(m, []).append(v.half().cpu())
        if j % 200 == 0:
            print(
                time.strftime('%H:%M:%S'),
                args.model,
                args.set,
                f'{j}/{len(keys)}',
                x.shape,
                f'{time.time() - t0:.0f}s',
                flush=True,
            )
    torch.save({'keys': keys, 'E': {m: torch.stack(v) for m, v in E.items()}}, out + '.tmp')
    os.replace(out + '.tmp', out)
    print('saved', out, flush=True)
    os._exit(0)  # OpenGait's process group otherwise keeps the process alive
