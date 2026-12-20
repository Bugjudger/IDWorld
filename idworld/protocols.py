"""Evaluation stores and the official protocols.

A store holds, for one (model, split), the per-query z-scored distance of every probe to every candidate, for every channel:
  Z (Np, Nu, 6) fp16, channels rgb + CHANNELS; each probe row is z-scored over its candidates (z = (d - mean) / std)
Candidates: the official gallery (CCGR-MINI, CCVID, MEVID); every sequence of the split for the gait protocols that rank a probe against
one gallery subset per view (CCPG, CASIA-B*, SUSTech1K). The fused distance of a probe-candidate pair is z_rgb + sum_m w_m z_m.
Store fields: name; Z; plab / ulab (identity of probes / candidates); keys / ukeys (sequence keys); gait stores also ptype / pview (type and
view of each probe), views, setidx (candidate indices of each gallery subset), setmeta (what each subset is), psets, pself; ReID stores
also pcam / ucam and pclothes / uclothes.
Metrics (paper tables):
  CCGR-MINI : Rank-1 / mAP over the official gallery (OpenGait evaluate_CCGR_MINI)
  CCPG      : CL / UP / DN / BG Rank-1, identical views excluded (OpenGait evaluate_CCPG, gait protocol)
  CASIA-B*  : NM / BG / CL; SUSTech1K: CL / Overall (OpenGait single-view-gallery protocol, identical views excluded)
  CCVID     : General and cloth-changing (CC) Rank-1 / mAP (CAL protocol);  MEVID: overall Rank-1 / mAP (Kitware MEVID protocol).
"""

import numpy as np
import torch

from .config import CHANNELS

CH = ['rgb'] + CHANNELS
# CCPG: the probe types and gallery types of the four settings
CCPG_NAMES = ['CL', 'UP', 'DN', 'BG']
CCPG_PROBES = [['U0_D0_BG', 'U0_D0'], ['U3_D3'], ['U1_D0'], ['U0_D0_BG']]
CCPG_GALLERIES = [['U1_D1', 'U2_D2', 'U3_D3'], ['U0_D3'], ['U1_D1'], ['U0_D0']]
# CASIA-B* / SUSTech1K: the gallery types and the probe groups
CASIAB_GALLERY = ['nm-01', 'nm-02', 'nm-03', 'nm-04']
CASIAB_PROBES = {'NM': ['nm-05', 'nm-06'], 'BG': ['bg-01', 'bg-02'], 'CL': ['cl-01', 'cl-02']}
SUSTECH_GALLERY = '00-nm'
SUSTECH_PROBES = {'CL': ['cl'], 'Overall': ['01', '02', '03', '04']}


def zscore(D):
    return (D - D.mean(1, keepdim=True)) / (D.std(1, keepdim=True) + 1e-6)


def stack(per_channel):
    """{channel: (Np, Nu)} -> (Np, Nu, 6) fp16."""
    return torch.stack([per_channel[m].half().cpu() for m in CH], -1)


def labels(x):
    """Identity names -> integer labels."""
    return torch.from_numpy(np.unique(np.asarray(x), return_inverse=True)[1])


# ------------------------------------------------------------------ stores
def gait_store(name, seqs, D, probes):
    """CCPG / CASIA-B* / SUSTech1K. seqs: dicts with key, pid, type, view; probes: probe indices; D: {channel: (len(probes), N)} distances
    of every probe to every sequence of the split. Probes are ranked against one gallery subset per gallery view (identical views
    excluded)."""
    pid = np.array([s['pid'] for s in seqs])
    typ = np.array([s['type'] for s in seqs])
    view = np.array([s['view'] for s in seqs])
    views = sorted(set(view))
    if name.startswith('ccpg'):  # one gallery subset per (setting, gallery view)
        subsets, subset_of = [], {}
        for setting, gallery_types in enumerate(CCPG_GALLERIES):
            for gv in views:
                subset_of[(setting, gv)] = len(subsets)
                subsets.append(torch.from_numpy(np.where(np.isin(typ, gallery_types) & (view == gv))[0]))
        probe_subsets = [
            [
                subset_of[(setting, gv)]
                for setting, probe_types in enumerate(CCPG_PROBES)
                if typ[i] in probe_types
                for gv in views
                if gv != view[i] and len(subsets[subset_of[(setting, gv)]])
            ]
            for i in probes
        ]
        setmeta = [k for k, _ in sorted(subset_of.items(), key=lambda x: x[1])]
    else:  # one gallery subset per gallery view
        if name.startswith('sustech'):
            is_gallery = np.char.find(typ.astype(str), SUSTECH_GALLERY) >= 0
        else:
            is_gallery = np.isin(typ, CASIAB_GALLERY)
        subsets = [torch.from_numpy(np.where(is_gallery & (view == gv))[0]) for gv in views]
        probe_subsets = [[b for b, gv in enumerate(views) if gv != view[i] and len(subsets[b])] for i in probes]
        setmeta = list(views)
    P = torch.tensor(list(probes))
    lab = labels(pid)
    return dict(
        name=name,
        Z=stack({m: zscore(D[m].cuda().float()) for m in CH}),
        plab=lab[P],
        ulab=lab,
        pself=P.clone(),
        setidx=subsets,
        psets=probe_subsets,
        keys=[seqs[i]['key'] for i in probes],
        ukeys=[s['key'] for s in seqs],
        ptype=list(typ[probes]),
        pview=list(view[probes]),
        views=views,
        setmeta=setmeta,
    )


def gallery_store(name, seqs, D, gallery, junk=None):
    """CCGR-MINI / CCVID / MEVID: probes vs the official gallery. gallery: bool (N,); D: {channel: (N, N)} or {channel: (Np, Ng)}."""
    is_gallery = np.asarray(gallery)
    P, G = np.where(~is_gallery)[0], np.where(is_gallery)[0]
    lab = labels([s['pid'] for s in seqs])
    probe_vs_gallery = lambda d: d if d.shape == (len(P), len(G)) else d[torch.as_tensor(P)][:, torch.as_tensor(G)]
    S = dict(
        name=name,
        Z=stack({m: zscore(probe_vs_gallery(D[m]).cuda().float()) for m in CH}),
        plab=lab[P],
        ulab=lab[G],
        keys=[seqs[i]['key'] for i in P],
        ukeys=[seqs[i]['key'] for i in G],
    )
    for field in ('cam', 'clothes'):
        if field in seqs[0]:
            S['p' + field] = np.array([seqs[i][field] for i in P])
            S['u' + field] = np.array([seqs[i][field] for i in G])
    return S


def fused(S, W, chunk=2048):
    """Fused distance z_rgb + sum_m w_m z_m (Np, Nu) on the GPU. W: (Np, Nu, 5) pairwise weights, or a function rows -> weights."""
    out = []
    for i in range(0, len(S['Z']), chunk):
        z = S['Z'][i : i + chunk].cuda().float()
        w = W(slice(i, i + chunk)) if callable(W) else torch.as_tensor(W[i : i + chunk]).cuda().float()
        out.append(z[..., 0] + (z[..., 1:] * w).sum(-1))
    return torch.cat(out)


# ------------------------------------------------------------------ metrics
def ranked_matches(D, same):
    """Sort each probe's candidates by distance -> (n, Nu) bool, True where the candidate is a true match."""
    return torch.gather(same, 1, D.argsort(1))


def average_precision(matches):
    hits = matches.float().cumsum(1)
    precision = hits / torch.arange(1, matches.shape[1] + 1, device=matches.device)
    return (precision * matches).sum(1) / matches.sum(1)


def reid_eval(D, same, junk):
    """CAL / MEVID: junk removed, queries without a valid positive skipped -> Rank-1, mAP."""
    D = D.clone()
    D[junk] = float('inf')
    order = D.argsort(1)
    matches = torch.gather(same, 1, order) & ~torch.gather(junk, 1, order)
    matches = matches[matches.any(1)]
    ap = average_precision(matches)
    return matches[:, 0].double().mean().item() * 100, ap.double().mean().item() * 100


def gallery_metrics(S, D):
    """CCGR-MINI: Rank-1 / Rank-5 / mAP over the official gallery (OpenGait evaluate_rank, no junk)."""
    same = (S['plab'][:, None] == S['ulab'][None]).to(D.device)
    matches = ranked_matches(D, same)
    matches = matches[matches.any(1)]
    ap = average_precision(matches)
    return {
        'R1': matches[:, 0].double().mean().item() * 100,
        'R5': matches[:, :5].any(1).double().mean().item() * 100,
        'mAP': ap.double().mean().item() * 100,
    }


def video_reid_metrics(S, D):
    """CCVID (General, CC) and MEVID (overall): same identity under the same camera is junk; CC also drops same-outfit matches."""
    dev = D.device
    same = torch.from_numpy(np.asarray(S['plab'])[:, None] == np.asarray(S['ulab'])[None]).to(dev)
    same_cam = torch.from_numpy(S['pcam'][:, None] == S['ucam'][None]).to(dev)
    same_clothes = torch.from_numpy(S['pclothes'][:, None] == S['uclothes'][None]).to(dev)
    if S['name'].startswith('ccvid'):
        return {
            'general': reid_eval(D, same, same & same_cam),
            'CC': reid_eval(D, same, (same & same_cam) | (same & same_clothes)),
        }
    return {'overall': reid_eval(D, same, same & same_cam)}


def gait_metrics(S, D):
    """CCPG / CASIA-B* / SUSTech1K: nearest neighbour in each gallery-view subset, averaged over (probe view, gallery view) pairs with
    identical views excluded."""
    dev = D.device
    views = S['views']
    n_views = len(views)
    view_index = {v: i for i, v in enumerate(views)}
    cand_lab, probe_lab = S['ulab'].to(dev), S['plab'].to(dev)
    ptype, pview = np.array(S['ptype']), np.array(S['pview'])

    def hit_rate(rows, subset):
        """Rank-1 (%) of the probes `rows` against one gallery subset"""
        idx = S['setidx'][subset].to(dev)
        nearest = D[rows][:, idx].argmin(1)
        return float((cand_lab[idx][nearest] == probe_lab[rows]).float().mean()) * 100

    out = {}
    if S['name'].startswith('ccpg'):  # each cell rounded to 2 decimals, as OpenGait
        subset_of = {k: i for i, k in enumerate(S['setmeta'])}
        for setting, (setting_name, probe_types) in enumerate(zip(CCPG_NAMES, CCPG_PROBES)):
            acc = np.zeros((n_views, n_views))
            for pv in views:
                rows = torch.from_numpy(np.where(np.isin(ptype, probe_types) & (pview == pv))[0]).to(dev)
                for gv in views:
                    subset = subset_of[(setting, gv)]
                    if gv == pv or len(rows) == 0 or len(S['setidx'][subset]) == 0:
                        continue
                    acc[view_index[pv], view_index[gv]] = np.round(hit_rate(rows, subset), 2)
            out[setting_name] = float(acc.sum() / (n_views * (n_views - 1)))
        out['mean'] = float(np.mean([out[k] for k in CCPG_NAMES]))
        return out
    sustech = S['name'].startswith('sustech')
    for group, probe_types in (SUSTECH_PROBES if sustech else CASIAB_PROBES).items():
        if sustech:
            is_probe = np.any([np.char.find(ptype.astype(str), p) >= 0 for p in probe_types], 0)
        else:
            is_probe = np.isin(ptype, probe_types)
        acc = np.full((n_views, n_views), -1.0)
        for pv in views:
            rows = torch.from_numpy(np.where(is_probe & (pview == pv))[0]).to(dev)
            for b, gv in enumerate(views):
                if len(rows) and len(S['setidx'][b]):
                    acc[view_index[pv], b] = hit_rate(rows, b)
        out[group] = float(np.mean(np.sum(acc - np.diag(np.diag(acc)), 1) / (n_views - 1)))
    return out


def metrics(S, D):
    """Official numbers of a store under the fused distance D (Np, Nu)."""
    if S['name'].startswith('ccgr'):
        return gallery_metrics(S, D)
    if S['name'].startswith(('ccvid', 'mevid')):
        return video_reid_metrics(S, D)
    return gait_metrics(S, D)
