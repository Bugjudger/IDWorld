"""Step 5: IDWorld's condition heads, linear heads on the condition features of the student's own pass (features.py; at test time they
come from the same pass as the embeddings, IDWorld.embed). One set of heads per model, the same labels and recipe for every model.
Training labels only; 10 % of the training identities held out for early stopping.
  elevation   5 levels (about 5, 30, 55, 75 deg, overhead), CCGR-MINI training labels; every training sequence also seen down-sampled by
              2 / 3 / 4 (so blur is not read as elevation). At use, the probabilities are averaged over each camera's sequences.
  orientation 5 classes (front, front-diagonal, side, back-diagonal, back); CCGR-MINI training labels (same rows, same augmentation).
  outfit      128-d projection, P(same outfit) = sigmoid(a cos + b); same-person pairs of CCPG training ids (outfit = U#_D# code) and MEVID
              training ids (clothes id).
-> <OUT>/condition_heads_<model>.pt {'elevation', 'orientation': {W, b, mu, sd}, 'outfit': {W, ab, mu, sd}} (infer.condition_probs
   turns them into the outputs 'elevation', 'direction', 'outfit'). They are read by fit.py and evaluate.py.
Usage: python stages/5_condition_table/heads.py [--out <WORK>]"""

import os, sys, argparse, numpy as np, torch, torch.nn.functional as TF

from idworld.paths import OUT as OUT_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=OUT_DIR)
args = ap.parse_args()
FE = torch.load(f'{args.out}/cond_feats.pt', weights_only=False)


def pitch_of(key):
    """CCGR-MINI view name '<angle>_<level>' (level 1-4 = 5 / 30 / 55 / 75 deg) or 'over'"""
    v = key.split('-')[2].replace('.avi', '')
    return 4 if v == 'over' else {'1': 0, '2': 1, '3': 2, '4': 3}[v[-1]]


def ori_of(key):
    """Walking direction relative to the camera, from the view angle"""
    v = key.split('-')[2].replace('.avi', '')
    if v == 'over':
        return 2
    ang = float(v.rsplit('_', 1)[0].replace('_', '.'))
    return 0 if ang < 30 else 1 if ang < 80 else 2 if ang < 100 else 3 if ang < 150 else 4


def held(ids, seed=1):
    v = set(
        np.random.RandomState(seed).choice(np.unique(ids), max(1, len(np.unique(ids)) // 10), replace=False).tolist()
    )
    return np.array([i in v for i in ids])


def linear_head(X, y, isv, C):
    """X: (copies, n, 768) full + reduced-resolution copies; early stopping on the held-out identities"""
    XA = X.flatten(0, 1)
    yA = y.repeat(len(X))
    VA = isv.repeat(len(X))
    mu, sd = XA[~VA].mean(0), XA[~VA].std(0) + 1e-6
    nz = lambda x: (x - mu) / sd
    torch.manual_seed(0)
    W = torch.zeros(X.shape[-1], C, requires_grad=True)
    b = torch.zeros(C, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2, weight_decay=1e-4)
    best = (0, None)
    for ep in range(400):
        opt.zero_grad()
        TF.cross_entropy(nz(XA[~VA]) @ W + b, yA[~VA]).backward()
        opt.step()
        with torch.no_grad():
            acc = ((nz(XA[VA]) @ W + b).argmax(1) == yA[VA]).float().mean().item()
        if acc > best[0]:
            best = (acc, (W.detach().clone(), b.detach().clone()))
    return {'W': best[1][0], 'b': best[1][1], 'mu': mu, 'sd': sd, 'held_out_acc': best[0]}


def outfit_head(fe):
    torch.manual_seed(0)
    ck, CX = fe['ccpg_train']['keys'], fe['ccpg_train']['F']
    mk, MX = fe['mevid_train']['keys'], fe['mevid_train']['F']
    P = np.array([k.split('/')[0] for k in ck] + [k.split('/')[0] for k in mk])
    O = np.array(
        [k.split('/')[0] + '/' + k.split('/')[1].replace('_BG', '') for k in ck]
        + ['/'.join(k.split('/')[:2]) for k in mk]
    )
    src = np.array([0] * len(ck) + [1] * len(mk))
    Xo = torch.cat([CX, MX])
    mu, sd = Xo.mean(0), Xo.std(0) + 1e-6
    Xn = (Xo - mu) / sd
    isv = np.zeros(len(P), bool)
    for s in (0, 1):
        isv[src == s] = held(P[src == s])

    def pairs(rows, seed):
        rng = np.random.RandomState(seed)
        by = {}
        for r in rows:
            by.setdefault(P[r], []).append(r)
        out = []
        for p, rs in by.items():
            if len(rs) < 2:
                continue
            for _ in range(40 * len(rs) // 10 + 1):
                i, j = rng.choice(rs, 2, replace=False)
                out.append((i, j, int(O[i] == O[j])))
        return np.array(out)

    trp, vap = pairs(np.where(~isv)[0], 0), pairs(np.where(isv)[0], 1)
    yt, yv = torch.tensor(trp[:, 2]).float(), torch.tensor(vap[:, 2]).float()
    W = (torch.randn(Xo.shape[1], 128) * 0.02).requires_grad_()
    ab = torch.tensor([5.0, 0.0], requires_grad=True)
    opt = torch.optim.Adam([W, ab], lr=3e-3, weight_decay=1e-4)

    def logit(pp):
        e = TF.normalize(Xn @ W, dim=1)
        return ab[0] * (e[torch.as_tensor(pp[:, 0])] * e[torch.as_tensor(pp[:, 1])]).sum(1) + ab[1]

    best = (1e9, None)
    for ep in range(800):
        opt.zero_grad()
        TF.binary_cross_entropy_with_logits(logit(trp), yt).backward()
        opt.step()
        with torch.no_grad():
            lv = TF.binary_cross_entropy_with_logits(logit(vap), yv).item()
            if lv < best[0]:
                best = (lv, (W.detach().clone(), ab.detach().clone()))
    W, ab = best[1]
    with torch.no_grad():
        pv = torch.sigmoid(logit(vap))
        auc = (pv[yv == 1][:, None] > pv[yv == 0][None]).float().mean().item()
    return {'W': W, 'ab': ab, 'mu': mu, 'sd': sd, 'held_out_auc': auc}


for model, fe in FE.items():
    K = fe['ccgr_train']['keys']
    X = torch.stack([fe['ccgr_train']['F']] + [fe[f'ccgr_train_x{d}']['F'] for d in (2, 3, 4)])
    isv = torch.from_numpy(held(np.array([k.split('-')[0] for k in K])))
    H = {
        'elevation': linear_head(X, torch.tensor([pitch_of(k) for k in K]), isv, 5),
        'orientation': linear_head(X, torch.tensor([ori_of(k) for k in K]), isv, 5),
        'outfit': outfit_head(fe),
    }
    torch.save(H, f'{args.out}/condition_heads_{model}.pt')
    print(
        f'{model}: held-out elevation acc {H["elevation"]["held_out_acc"]:.3f}, orientation acc {H["orientation"]["held_out_acc"]:.3f}, outfit AUC {H["outfit"]["held_out_auc"]:.3f}',
        flush=True,
    )
