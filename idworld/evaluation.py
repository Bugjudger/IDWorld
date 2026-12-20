"""Evaluation on stores (built by idworld/stores.py from the embeddings of extract.py): condition attributes, training sources for the
condition table, and the official numbers.

A store '<model>_<set>' (e.g. 'ccgr_casiab_test') holds the z-scored distances of one model on one split (see protocols.py) and the
condition feature of every sequence (the same student pass as its embeddings). The model's own condition heads turn the features into
elevation / walking direction / outfit."""

import os

import numpy as np
import torch

from . import fusion
from . import protocols
from .config import CKPT
from .infer import condition_probs

# the test sets of Tables 1-4: store -> table family
TEST_SETS = [
    ('ccpg_ccpg_test', 'gait'),
    ('ccgr_ccgr_test', 'gait'),
    ('ccgr_ccpg_test', 'gait'),
    ('ccgr_casiab_test', 'gait'),
    ('ccgr_sustech_test', 'gait'),
    ('ccgr_ccvid_test', 'gait'),
    ('mevid_mevid_test', 'video'),
]
# the training identities each table is fit on (stores of the CCGR-MINI model)
TABLE_SOURCES = {'gait': ['ccgr_ccgr_train', 'ccgr_ccpg_train'], 'video': ['ccgr_mevid_train']}
TABLE_MODEL = 'ccgr'  # the tables are fit on CCGR-MINI-model stores


def condition_set(store_set):
    """Evaluation set of a store (e.g. 'casiab_test') -> the dataset whose camera naming it uses."""
    ds, split = store_set.rsplit('_', 1)
    return f'mevid_{split}' if ds == 'mevid' else ds


def camera(dataset, key):
    """Camera id of a sequence (used only to average the elevation probabilities over each camera)."""
    if dataset == 'ccgr':
        return key.split('-')[2]
    if dataset == 'ccpg':
        return key.split('/')[2].split('_')[0]
    if dataset == 'casiab':
        return key.split('-')[3]
    if dataset == 'sustech':
        return '-'.join(key.split('-')[3:])
    raise KeyError(dataset)


class Evaluator:
    """stores_dir: the stores of idworld/stores.py; heads_dir: the condition heads of step 5 (stages/5_condition_table/heads.py:
    condition_heads_<model>.pt). Without them the heads of the released model file ($IDWORLD_CHECKPOINTS/idworld/<model>.pt) are used."""

    def __init__(self, stores_dir, heads_dir):
        self.stores_dir, self.heads_dir = stores_dir, heads_dir
        self._heads = {}

    def has(self, name):
        return os.path.exists(f'{self.stores_dir}/{name}.pt')

    def load(self, name):
        S = torch.load(f'{self.stores_dir}/{name}.pt', weights_only=False)
        S['model'] = name.split('_')[0]  # store '<model>_<set>'
        return S

    def heads(self, model):
        if model not in self._heads:
            stage6 = f'{self.heads_dir}/condition_heads_{model}.pt'
            if os.path.exists(stage6):
                self._heads[model] = torch.load(stage6, map_location='cuda', weights_only=False)
            else:
                released = f'{CKPT}/idworld/{model}.pt'
                self._heads[model] = torch.load(released, map_location='cuda', weights_only=False)['condition_heads']
        return self._heads[model]

    def outfit_ab(self, model):
        return self.heads(model)['outfit']['ab'].tolist()

    def attributes(self, S):
        """-> (probe attributes, candidate attributes) on the GPU: 'elevation', 'direction' probabilities and 'outfit' embeddings; the
        elevation probabilities are averaged over each camera's sequences of the split."""
        dataset = condition_set(S['name'])
        probs = condition_probs(self.heads(S['model']), S['F'].cuda())
        feat_index = {k: i for i, k in enumerate(S['Fkeys'])}
        keys = list(S['keys']) + list(S['ukeys'])  # probes, then candidates
        if 'pcam' in S:
            cams = list(S['pcam']) + list(S['ucam'])
        else:
            cams = [camera(dataset, k) for k in keys]
        idx = torch.tensor([feat_index[k] for k in keys]).cuda()
        elevation = probs['elevation'][idx]
        cam_names = sorted(set(map(str, cams)))
        cam_of = torch.tensor([cam_names.index(str(c)) for c in cams]).cuda()
        first = {}
        for j, k in enumerate(keys):
            first.setdefault(k, j)
        once = torch.tensor(sorted(first.values())).cuda()  # every sequence once (a probe may also be a candidate)
        cam_sum = torch.zeros(len(cam_names), 5, device='cuda').index_add_(0, cam_of[once], elevation[once])
        cam_mean = cam_sum / torch.bincount(cam_of[once], minlength=len(cam_names))[:, None].float()
        att = {'elevation': cam_mean[cam_of], 'direction': probs['direction'][idx], 'outfit': probs['outfit'][idx]}
        n_probe = len(S['keys'])
        return {k: v[:n_probe] for k, v in att.items()}, {k: v[n_probe:] for k, v in att.items()}

    def source(self, S):
        """A training store -> fusion.Source, with the protocol's excluded pairs (junk) removed from the true matches."""
        probe_att, cand_att = self.attributes(S)
        n = len(S['plab'])
        pos = S['ulab'][None] == S['plab'][:, None]
        if S['name'].endswith(
            'mevid_train'
        ):  # MEVID protocol: same identity under the same camera excluded (and the probe itself)
            pid = S['plab'].numpy()
            cam = np.asarray(S['pcam'])
            same = torch.from_numpy(pid[:, None] == pid[None])
            junk = (same & torch.from_numpy(cam[:, None] == cam[None])) | torch.eye(n, dtype=torch.bool)
        elif S['name'].endswith('ccpg_train'):  # CCPG protocol: identical views excluded
            pview = np.array([k.split('/')[2].split('_')[0] for k in S['keys']])
            cview = np.array([k.split('/')[2].split('_')[0] for k in S['ukeys']])
            junk = torch.from_numpy(pview[:, None] == cview[None])
        else:
            junk = torch.zeros_like(pos)
        return fusion.Source(S['Z'], pos & ~junk, junk, probe_att, cand_att, S['plab'].numpy())

    def sources(self, family):
        return [self.source(self.load(n)) for n in TABLE_SOURCES[family]]

    def evaluate(self, S, table):
        """-> {'IDWorld': official numbers with the condition table, 'rgb': rgb alone}."""
        probe_att, cand_att = self.attributes(S)
        ab = self.outfit_ab(S['model'])
        def chunk_weights(rows):
            return fusion.weights(table, {k: v[rows] for k, v in probe_att.items()}, cand_att, ab)

        out = {
            'IDWorld': protocols.metrics(S, protocols.fused(S, chunk_weights)),
            'rgb': protocols.metrics(S, S['Z'][..., 0].cuda().float()),
        }
        return out
