"""IDWorld at test time: RGB frames in, ONE student pass out: the rgb embedding, the 5 imagined channels and the conditions.
No generator, no silhouette, no head crop: the imaginer predicts each teacher's latent and only the teacher's deep layers read it out.
The condition heads (elevation, walking direction, outfit) are linear heads on the student's own frozen DINOv2 features of the same pass;
the condition table turns the conditions of a probe-gallery pair into the weights of the channels.

    model = IDWorld('ccpg', 'checkpoints/idworld/ccpg.pt')           # one file per dataset: imaginer + condition heads
    out = model.embed(frames)        # frames (T, 3, 256, 128) uint8 -> {channel: (256, parts)}, 'cond': {'elevation', 'direction', 'outfit'}
    table = json.load(open('configs/condition_tables.json'))['gait']           # 'video' for MEVID
    D = fused_distance(probe_outs, gallery_outs, table, model.ab)   # (n_probe, n_gallery)
"""

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .fusion import weights
from .imaginer import Imaginer
from .models import load_opengait, load_teacher, student_front, gaitnet_readout

CONDITION_FRAMES = 8  # frames of a sequence whose features give its conditions


def cond_frames(n_frames, n=CONDITION_FRAMES):
    """Indices of the n evenly spaced frames whose features give the conditions of a sequence."""
    return np.unique(np.linspace(0, n_frames - 1, n).round().astype(int))


def condition_probs(heads, feats):
    """Condition heads (step 5, stages/5_condition_table/heads.py) on condition features (n, 768) ->
    'elevation': P(camera elevation) (n, 5) over about 5 / 30 / 55 / 75 deg and overhead; 'direction': P(walking direction) (n, 5),
    front ... back; 'outfit': outfit embedding (n, 128), with P(same outfit) = sigmoid(a cos + b)."""
    f = feats.float()
    standardise = lambda p: (f - p['mu'].to(f)) / p['sd'].to(f)
    classify = lambda p: torch.softmax(standardise(p) @ p['W'].to(f) + p['b'].to(f), 1)
    outfit = heads['outfit']
    return {
        'elevation': classify(heads['elevation']),
        'direction': classify(heads['orientation']),
        'outfit': F.normalize(standardise(outfit) @ outfit['W'].to(f), dim=1),
    }


class IDWorld:
    """The released model of one dataset: the frozen student, the frozen teachers' deep layers, the imaginer and the condition heads."""

    def __init__(self, dataset, ckpt, channels=None, heads=None):
        spec = C.DATASETS[dataset]
        ck = torch.load(ckpt, map_location='cuda', weights_only=False)
        self.channels = list(channels or C.CHANNELS)
        self.mu, self.sd = ck['mu'], ck['sd']  # per-channel normalisation of the teacher latents
        self.student = load_opengait(*spec['student'], tag=f'{dataset}_student')
        self.teachers = {m: load_teacher(*spec['teachers'][m], tag=f'{dataset}_{m}') for m in self.channels}
        args = ck['args']
        self.net = Imaginer(ck['shapes'], aligned=ck['aligned'], d=args['d'], depth=args['depth'], heads=args['heads'])
        self.net = self.net.cuda().eval()
        self.net.load_state_dict(ck['imaginer'])
        if heads:  # condition heads from a separate file (output of step 5, stages/5_condition_table/heads.py)
            self.heads = torch.load(heads, map_location='cuda', weights_only=False)
        else:  # the released file holds them; None for an imaginer checkpoint of step 4 (no condition heads yet)
            self.heads = ck.get('condition_heads')
        self.ab = self.heads['outfit']['ab'].tolist() if self.heads else None  # (a, b) of P(same outfit)

    @torch.no_grad()
    def embed(self, frames, chunk=64):
        """frames (T, 3, 256, 128) uint8 (cpu or cuda) ->
        {'rgb': (256, parts), <channel>: (256, parts), 'cond_feat': (768,), 'cond': {'elevation', 'direction', 'outfit'} (when heads are loaded)}.
        """
        human_space, latents, cond_feats = [], {m: [] for m in self.channels}, []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(frames), chunk):
                x = torch.as_tensor(frames[i : i + chunk]).cuda()[None]
                tokens, mask, hs, cf = student_front(self.student, x, cond=True)  # the ONE student pass
                context = self.net.context(tokens, mask)
                human_space.append(hs)
                cond_feats.append(cf.float())
                for m in self.channels:  # imagined teacher latent, de-normalised
                    latents[m].append(self.net(context, m, mask).float() * self.sd[m] + self.mu[m])
            out = {'rgb': gaitnet_readout(self.student, torch.cat(human_space), 1)[0][0].float()}
            for m in self.channels:  # each teacher's deep layers read the imagined latent out
                out[m] = self.teachers[m].readout(torch.cat(latents[m]), 1)[0][0].float()
        cond_feats = torch.cat(cond_feats)
        picked = torch.as_tensor(cond_frames(len(cond_feats)), device=cond_feats.device)
        out['cond_feat'] = cond_feats[picked].mean(0)
        if self.heads:
            out['cond'] = {k: v[0] for k, v in condition_probs(self.heads, out['cond_feat'][None]).items()}
        return out


def part_distance(A, B, parts_per_step=8):
    """(n, c, parts) x (m, c, parts) -> (n, m): mean over parts of the euclidean distance (OpenGait 'euc')."""
    A, B = A.cuda().float().permute(2, 0, 1), B.cuda().float().permute(2, 0, 1)  # (parts, n, c), (parts, m, c)
    D = torch.zeros(A.shape[1], B.shape[1], device='cuda')
    for j in range(0, A.shape[0], parts_per_step):
        a, b = A[j : j + parts_per_step], B[j : j + parts_per_step]
        squared = (a**2).sum(-1)[:, :, None] + (b**2).sum(-1)[:, None] - 2 * a @ b.transpose(1, 2)
        D += squared.clamp(min=0).sqrt().sum(0)
    return D / A.shape[0]


def average_by_camera(outs, cams):
    """Elevation is a camera property: average P(elevation) over the sequences of each camera."""
    cams = np.asarray(cams)
    res = [dict(o, cond=dict(o['cond'])) for o in outs]
    for c in set(cams.tolist()):
        idx = np.where(cams == c)[0]
        mean = torch.stack([outs[i]['cond']['elevation'] for i in idx]).mean(0)
        for i in idx:
            res[i]['cond']['elevation'] = mean
    return res


def fused_distance(probes, gallery, table, outfit_ab):
    """probes, gallery: lists of embed() outputs (optionally average_by_camera). Per-channel distances are z-scored over the gallery for
    each probe; D = z_rgb + sum_m w_m(probe, gallery) z_m, with w from the condition table."""
    zscore = lambda d: (d - d.mean(1, keepdim=True)) / (d.std(1, keepdim=True) + 1e-6)
    stack = lambda outs, m: torch.stack([o[m] for o in outs])
    Z = torch.stack([zscore(part_distance(stack(probes, m), stack(gallery, m))) for m in ['rgb'] + C.CHANNELS], -1)
    attributes = lambda outs: {
        k: torch.stack([o['cond'][k] for o in outs]).cuda().float() for k in ('elevation', 'direction', 'outfit')
    }
    W = weights(table, attributes(probes), attributes(gallery), outfit_ab)
    return Z[..., 0] + (Z[..., 1:] * W).sum(-1)
