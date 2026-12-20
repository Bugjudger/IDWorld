"""Step 4: train the imagination head (imaginer) of one dataset. Same code and same hyper-parameters for CCPG, CCGR-MINI and MEVID.

Per step: P identities x K sequences x `frames` frames (sorted, drawn from the 8 rendered frames; the same frames for every channel).
  one frozen student pass -> context -> the imaginer predicts the normalised teacher latent of `mods_per_step` channels (the silhouette
  every step, the others at random); targets = the frozen teachers' latents of the real inputs (silhouette / head crop / render).
  loss per channel = MSE(latent) + w_emb (1 - cos)(teacher embedding of the imagined vs the real latent) + w_ce CE(teacher classifier).
AdamW, lr 2e-4 (300-step warm-up, cosine), weight decay 0.05, gradient clip 1, bf16; 10k steps; random initialisation.
Usage: python stages/4_imagination_head/train.py --dataset ccpg|ccgr|mevid [--out <IMAGINERS>/<ds>]"""

import argparse
import collections
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from idworld import config as C
from idworld.imaginer import Imaginer
from idworld.models import load_opengait, load_teacher, student_front
from idworld.paths import IMAGINERS


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(C.DATASETS))
    ap.add_argument('--out', default=None, help='default <IMAGINERS>/<dataset>')
    # schedule
    ap.add_argument('--iters', type=int, default=10000)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--warmup', type=int, default=300, help='linear warm-up steps, then cosine decay')
    ap.add_argument('--weight_decay', type=float, default=0.05)
    ap.add_argument('--grad_clip', type=float, default=1.0)
    # batch
    ap.add_argument('--P', type=int, default=8, help='identities per step')
    ap.add_argument('--K', type=int, default=4, help='sequences per identity')
    ap.add_argument('--frames', type=int, default=4, help='frames per sequence')
    ap.add_argument('--mods_per_step', type=int, default=3, help='channels trained per step')
    ap.add_argument('--always', default='sil', help='channels trained at every step (comma separated)')
    # loss
    ap.add_argument('--w_emb', type=float, default=1.0, help='weight of the embedding cosine loss')
    ap.add_argument('--w_ce', type=float, default=0.1, help='weight of the classification loss')
    ap.add_argument('--logit_scale', type=float, default=16.0)
    ap.add_argument('--label_smoothing', type=float, default=0.1)
    # imaginer
    ap.add_argument('--d', type=int, default=512)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--heads', type=int, default=8)
    # misc
    ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    args.out = args.out or f'{IMAGINERS}/{args.dataset}'
    return args


def log(*s):
    print(time.strftime('%m-%d %H:%M:%S'), *s, flush=True)


class TrainingSet(torch.utils.data.IterableDataset):
    """Endless P x K batches of one dataset's training set (step 1, stages/1_data/build_train.py): rgb and every channel's teacher
    input, the same frames for all."""

    def __init__(self, dataset, channels, P, K, frames, seed):
        self.dir = f'{C.DATA}/{dataset}'
        self.streams = ['rgb'] + channels
        self.P, self.K, self.frames, self.seed = P, K, frames, seed
        info = json.load(open(f'{self.dir}/frames.json'))
        self.keys = sorted(k for k in info if all(os.path.exists(self.path(c, k)) for c in self.streams))
        self.by_id = collections.defaultdict(list)
        for i, k in enumerate(self.keys):
            self.by_id[info[k]['label']].append(i)
        self.ids = sorted(self.by_id)

    def path(self, stream, key):
        return f'{self.dir}/{stream}/{key}/00-data.npy'

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            X = {c: [] for c in self.streams}
            identities = []
            for pid in rng.choice(self.ids, self.P, replace=False):
                seqs = self.by_id[pid]
                for i in rng.choice(seqs, self.K, replace=len(seqs) < self.K):
                    arrays = {c: np.load(self.path(c, self.keys[i]), mmap_mode='r') for c in X}
                    n = min(len(v) for v in arrays.values())
                    frames = np.sort(rng.choice(n, self.frames, replace=n < self.frames))
                    for c in X:
                        X[c].append(np.ascontiguousarray(arrays[c][frames]))
                    identities.append(pid)
            yield {c: torch.from_numpy(np.stack(v)) for c, v in X.items()}, identities


def teacher_accuracy(teacher, x, labels, n):
    """Accuracy of a teacher's classifier on its real inputs (a sanity check of the labels)."""
    logits = teacher.readout(teacher.target(x).float(), n)[1]
    return float(sum((l.float().mean(-1).argmax(1) == labels).float().mean() for l in logits) / len(logits))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f'{args.out}/args.json', 'w'))

    spec = C.DATASETS[args.dataset]
    channels = C.CHANNELS
    data = TrainingSet(args.dataset, channels, args.P, args.K, args.frames, args.seed)
    labels_of = {
        m: C.labels(args.dataset, spec['teachers'][m][0]) for m in channels
    }  # identity -> each teacher's class index

    student = load_opengait(*spec['student'], tag=f'{args.dataset}_student')
    teachers = {m: load_teacher(*spec['teachers'][m], tag=f'{args.dataset}_{m}') for m in channels}
    log(f'{args.dataset}: {len(data.keys)} training sequences, {len(data.ids)} identities; channels {channels}')
    loader = iter(
        torch.utils.data.DataLoader(
            data, batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4
        )
    )

    def next_batch():
        X, identities = next(loader)
        X = {c: v.cuda(non_blocking=True) for c, v in X.items()}
        Y = {m: torch.tensor([labels_of[m][p] for p in identities]).cuda() for m in channels}
        return X, Y

    # per-channel normalisation of the targets (3 batches) + a check of the teachers' labels
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        batches = [next_batch() for _ in range(3)]
        mu, sd, shapes = {}, {}, {}
        for m in channels:
            x = torch.cat([teachers[m].target(X[m]).float() for X, _ in batches])
            shapes[m] = tuple(x.shape[1:])
            mu[m] = x.mean((0, 2, 3)).view(1, -1, 1, 1)
            sd[m] = x.std((0, 2, 3)).view(1, -1, 1, 1) + 1e-3
            X0, Y0 = batches[0]
            acc = teacher_accuracy(teachers[m], X0[m], Y0[m], args.P * args.K)
            log(f'{m}: target {shapes[m]}, teacher accuracy on the real inputs {acc:.3f}')
        del batches

    aligned = [m for m in C.ALIGNED if m in channels]
    net = Imaginer(shapes, aligned=aligned, d=args.d, depth=args.depth, heads=args.heads).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log(f'Imaginer {sum(q.numel() for q in net.parameters()) / 1e6:.1f}M parameters; shapes {shapes}')
    always = [m for m in args.always.split(',') if m]
    others = [m for m in channels if m not in always]
    t0, history = time.time(), []
    for it in range(1, args.iters + 1):
        lr = args.lr * min(1, it / args.warmup) * 0.5 * (1 + np.cos(np.pi * it / args.iters))
        for g in opt.param_groups:
            g['lr'] = lr
        X, Y = next_batch()
        n = X['rgb'].shape[0]
        picked = always + list(np.random.choice(others, max(0, args.mods_per_step - len(always)), replace=False))
        L = {}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, mask, _ = student_front(student, X['rgb'])
            context = net.context(tokens, mask)  # ONE backbone pass, shared by every channel
            for m in picked:
                teacher = teachers[m]
                with torch.no_grad():
                    target = teacher.target(X[m]).float()
                    target_emb = teacher.readout(target, n)[0]
                z = net(context, m, mask).float()  # the imagined, normalised latent
                L[f'{m}_lat'] = F.mse_loss(z, (target - mu[m]) / sd[m])
                emb, logits = teacher.readout(z * sd[m] + mu[m], n)
                L[f'{m}_emb'] = (
                    1 - F.cosine_similarity(emb.flatten(1).float(), target_emb.flatten(1).float(), dim=1)
                ).mean()
                L[f'{m}_ce'] = sum(
                    F.cross_entropy(
                        l.float().permute(0, 2, 1).reshape(-1, l.shape[1])
                        * args.logit_scale,  # every part is classified
                        Y[m].repeat_interleave(l.shape[2]),
                        label_smoothing=args.label_smoothing,
                    )
                    for l in logits
                ) / len(logits)
            loss = sum(L[f'{m}_lat'] + args.w_emb * L[f'{m}_emb'] + args.w_ce * L[f'{m}_ce'] for m in picked)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()

        history.append({k: float(v.detach()) for k, v in L.items()})
        if it % 50 == 0:
            names = sorted({k for h in history for k in h})
            means = {k: np.mean([h[k] for h in history if k in h]) for k in names}
            history = []
            log(
                f'it {it} '
                + ' '.join(f'{k} {v:.3f}' for k, v in means.items())
                + f' | {(time.time() - t0) / it:.2f} s/it'
            )
        if it % args.save_every == 0 or it == args.iters:
            ckpt = {
                'imaginer': net.state_dict(),
                'shapes': shapes,
                'aligned': sorted(net.aligned),
                'mu': mu,
                'sd': sd,
                'dataset': args.dataset,
                'args': vars(args),
                'it': it,
            }
            torch.save(ckpt, f'{args.out}/{it:05d}.pt')
            log('saved', it)


if __name__ == '__main__':
    main()
