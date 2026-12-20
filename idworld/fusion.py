"""Adaptive fusion (paper Sec. 3.4): the condition table.

The weight of each imagined condition depends on how the probe q and the gallery sequence g differ. The condition heads give, for the
pair, the probability of each state of four relations:

  elevation   gap between the camera elevations (5 levels, eye level ... overhead):   same / 1 level apart / >= 2 levels apart
  overhead    how many of the two are seen from overhead:                             neither / one / both
  direction   gap between the walking directions (5 classes, front ... back):         same / 45 / 90 / >= 135 degrees
  outfit      P(same outfit) = sigmoid(a cos + b) of the two outfit embeddings:       same / changed

The table has one column per imagined condition, a base row, and one row per state. Every "no gap" row is zero, so

  w(q, g) = max(0, base + sum over the four relations of E[row of its state])        D(q, g) = z_rgb + sum_c w_c z_c

The entries follow common sense (SIGN, MONOTONE, FLOOR below) and are fit on training identities by coordinate ascent, starting from a
predefined table (configs/condition_table_init.json) and pulled toward it by an L1 penalty.
"""

import numpy as np
import torch

SIL, HEAD, SIDE, BACK, GREY = range(5)  # the imagined conditions, in the order of config.CHANNELS

# relation -> (attribute it is read from, state(level of q, level of g), number of states). All relations are symmetric in q and g.
RELATIONS = {
    'elevation': ('elevation', lambda a, b: min(abs(a - b), 2), 3),
    'overhead': ('elevation', lambda a, b: int(a == 4) + int(b == 4), 3),  # level 4 of the elevation = overhead
    'direction': ('direction', lambda a, b: min(abs(a - b), 3), 4),
    'outfit': (None, None, 2),  # from the outfit embeddings, not from levels
}
STATE = {r: torch.tensor([[f(a, b) for b in range(5)] for a in range(5)]) for r, (_, f, _) in RELATIONS.items() if f}

# Common sense. +1: the relation can only raise the condition; -1: it can only lower it; absent: no effect.
#   a viewpoint gap raises the canonical views (side, back) and lowers what is tied to the camera view (silhouette, head);
#   an outfit change raises the conditions that do not depend on clothing (silhouette, gray outfit, head).
SIGN = {
    'elevation': {SIDE: 1, BACK: 1, SIL: -1, HEAD: -1},
    'overhead': {SIDE: 1, BACK: 1, SIL: -1, HEAD: -1},
    'direction': {SIDE: 1, BACK: 1, HEAD: -1},
    'outfit': {SIL: 1, GREY: 1, HEAD: 1},
}
MONOTONE = {'elevation', 'direction'}  # the effect grows with the gap: each state adds a non-negative step to the one before
# Every condition acts where it helps (paper Tab. 7): smallest allowed magnitudes, per table.
_OUTFIT = {('outfit', c, 1): 0.1 for c in (SIL, GREY, HEAD)}
_OVERHEAD = {('overhead', c, s): 0.1 for c in (SIDE, BACK) for s in (1, 2)}
_GAPS = {(r, c, 1): 0.1 for r in ('elevation', 'direction') for c in (SIDE, BACK)}
FLOOR = {'gait': {**_OUTFIT, **_OVERHEAD}, 'video': {**_OUTFIT, **_OVERHEAD, **_GAPS}}
BASE_FLOOR = {'gait': {SIL: 0.25}, 'video': {SIL: 0.25, HEAD: 0.1}}  # side and back are 0 in the base: no gap, nothing to re-view

RAISE_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]  # magnitudes tried for a cell that raises a condition
LOWER_GRID = [0.0, 0.1, 0.2, 0.3, 0.5]  # ... that lowers a condition
BASE_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]  # values tried for a base weight
L1_STRENGTHS = (0.0, 0.002, 0.005, 0.01)
N_PASSES = 2  # passes of coordinate ascent


def weights(table, probe_att, cand_att, outfit_ab):
    """Expected weights (n_probe, n_cand, 5) of the imagined conditions for every probe-candidate pair.
    table: {'base': (5,), 'rows': {relation: (n_states, 5)}}. probe_att / cand_att: 'elevation' (n, 5) and 'direction' (n, 5)
    probabilities, 'outfit' (n, 128) embeddings, on the GPU. outfit_ab = (a, b) of P(same outfit). No condition is decided hard: every
    row is weighted by the probability of its state."""
    n_probe, n_cand = len(probe_att['elevation']), len(cand_att['elevation'])
    device = probe_att['elevation'].device
    W = torch.tensor(table['base'], dtype=torch.float32, device=device)[None, None].expand(n_probe, n_cand, -1).clone()
    for relation, rows in table['rows'].items():
        rows = torch.as_tensor(np.asarray(rows), dtype=torch.float32, device=device)
        if relation == 'outfit':
            cos = probe_att['outfit'] @ cand_att['outfit'].T
            p_same = torch.sigmoid(outfit_ab[0] * cos + outfit_ab[1])[..., None]
            W = W + p_same * rows[0] + (1 - p_same) * rows[1]
            continue
        attribute = RELATIONS[relation][0]
        cell = rows[STATE[relation].to(device)]  # (5, 5, 5): the row of every (level of q, level of g)
        W = W + torch.einsum('pa,gb,abc->pgc', probe_att[attribute], cand_att[attribute], cell)
    return W.clamp(min=0)


class Source:
    """One labelled training set the table is fit on.
    Z: z-scored distances (n_probe, n_cand, 6) of rgb + the 5 imagined conditions; pos / junk: (n_probe, n_cand) true matches / pairs
    the protocol excludes; probe_att / cand_att: as in weights(); labels: identity of each probe (for the held-out split)."""

    def __init__(self, Z, pos, junk, probe_att, cand_att, labels):
        self.Z, self.pos, self.junk = Z.cuda(), pos.cuda(), junk.cuda()
        self.probe_att, self.cand_att, self.labels, self.n = probe_att, cand_att, labels, len(Z)

    def gain(self, table, rows, outfit_ab, chunk=512):
        """Mean over the probes `rows` of the change in (1 / rank of the first true match + 0.5 * hit@1) from rgb alone to the fused
        distance."""
        total = 0.0
        for i in range(0, len(rows), chunk):
            r = torch.as_tensor(rows[i : i + chunk]).cuda()
            z, junk, pos = self.Z[r].float(), self.junk[r], self.pos[r]
            has_match = pos.any(1)
            probe_att = {k: v[r] for k, v in self.probe_att.items()}
            fused = z[..., 0] + (z[..., 1:] * weights(table, probe_att, self.cand_att, outfit_ab)).sum(-1)
            for D, sign in ((fused, 1), (z[..., 0], -1)):  # + fused score, - rgb score
                D = D.masked_fill(junk, float('inf'))
                first_match = torch.where(pos, D, torch.full_like(D, float('inf'))).min(1).values
                rank = (D < first_match[:, None]).sum(1) + 1
                total += sign * ((1.0 / rank.float() + 0.5 * (rank == 1).float()) * has_match).sum().item()
        return total / len(rows)


def held_out(labels, seed=1):
    """10 % of the training identities held out -> (rows to fit on, held-out rows)."""
    ids = np.unique(labels)
    held = set(np.random.RandomState(seed).choice(ids, max(1, len(ids) // 10), replace=False).tolist())
    is_held = np.array([l in held for l in labels])
    return np.where(~is_held)[0], np.where(is_held)[0]


def source_scale(source, rows, outfit_ab):
    """The largest absolute gain of one condition alone (rgb + 0.5 x condition). Dividing a source's gain by it makes every source
    count the same."""
    alone = lambda c: {'base': [0.5 if k == c else 0.0 for k in range(5)], 'rows': {}}
    return max(abs(source.gain(alone(c), rows, outfit_ab)) for c in range(5))


class Table:
    """The free numbers of a condition table: the base weights, and one non-negative magnitude per (relation, condition, state)."""

    def __init__(self, family, init):
        self.family = family
        self.base = [float(v) for v in init['base']]
        self.cells = {}
        for relation, conditions in SIGN.items():
            for c, sign in conditions.items():
                values = np.asarray(init['rows'][relation], dtype=float)[1:, c] * sign
                if relation in MONOTONE:  # cumulative steps
                    values = np.diff(np.concatenate([[0.0], values]))
                for s, v in enumerate(np.round(values, 4), 1):
                    self.cells[(relation, c, s)] = float(v)
        self.base0, self.cells0 = list(self.base), dict(self.cells)

    def table(self):
        rows = {r: np.zeros((n_states, 5)) for r, (_, _, n_states) in RELATIONS.items()}
        for relation, conditions in SIGN.items():
            for c, sign in conditions.items():
                values = [self.cells[(relation, c, s)] for s in range(1, RELATIONS[relation][2])]
                rows[relation][1:, c] = sign * (np.cumsum(values) if relation in MONOTONE else np.array(values)) + 0.0  # no -0.0
        return {'base': [float(v) for v in self.base], 'rows': {r: v.tolist() for r, v in rows.items()}}

    def grid(self, key):
        relation, c, _ = key
        grid = RAISE_GRID if SIGN[relation][c] > 0 else LOWER_GRID
        return [v for v in grid if v >= FLOOR[self.family].get(key, 0.0)]

    def distance_to_init(self):
        return sum(abs(v - self.cells0[k]) for k, v in self.cells.items()) + sum(abs(a - b) for a, b in zip(self.base, self.base0))


def fit(sources, outfit_ab, family, init, lam=0.0, held=False, log=print):
    """Coordinate ascent from the predefined table `init`.
    Objective: mean over the sources of (gain / scale of the source) - lam * |table - init|_1.
    held: fit on 90 % of each source's identities and also return the gain on the other 10 %.
    -> (table, objective, held-out gains or None)"""
    splits = [held_out(s.labels) for s in sources]
    rows = [splits[j][0] if held else np.arange(s.n) for j, s in enumerate(sources)]
    scales = [source_scale(s, rows[j], outfit_ab) for j, s in enumerate(sources)]
    T = Table(family, init)

    def objective():
        table = T.table()
        gains = [s.gain(table, rows[j], outfit_ab) / scales[j] for j, s in enumerate(sources)]
        return float(np.mean(gains)) - lam * T.distance_to_init()

    def ascend(values, key, grid, current):
        """Try every value of `grid` for values[key]; keep the best."""
        best = (current, values[key])
        for v in grid:
            values[key] = v
            obj = objective()
            if obj > best[0] + 1e-6:
                best = (obj, v)
        values[key] = best[1]
        return best[0]

    current = objective()
    for p in range(N_PASSES):
        for c in (SIL, HEAD, GREY):  # the base weights
            current = ascend(T.base, c, [v for v in BASE_GRID if v >= BASE_FLOOR[family].get(c, 0.0)], current)
        for key in list(T.cells):  # the table cells
            current = ascend(T.cells, key, T.grid(key), current)
        log(f'  pass {p + 1}: objective {current:+.4f}')
    table = T.table()
    held_gains = [s.gain(table, splits[j][1], outfit_ab) / scales[j] for j, s in enumerate(sources)] if held else None
    return table, current, held_gains


def fit_table(sources, outfit_ab, family, init, log=print):
    """Choose the L1 strength on held-out training identities (the smallest of equally good ones), then fit on every training identity."""
    held_out_gain = {}
    for lam in L1_STRENGTHS:
        held_out_gain[lam] = float(np.mean(fit(sources, outfit_ab, family, init, lam, held=True, log=log)[2]))
        log(f'lambda {lam}: held-out gain {held_out_gain[lam]:.4f}')
    lam = max(L1_STRENGTHS, key=lambda l: (held_out_gain[l], -l))
    table, objective, _ = fit(sources, outfit_ab, family, init, lam, log=log)
    return {**table, 'lambda': lam, 'held_out': {str(k): v for k, v in held_out_gain.items()}, 'objective': objective}
