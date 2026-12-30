"""One-to-one pairing in the two held-out count panels.

This descriptive, retrospective analysis follows the single-match summary.
Only the sequence features and total depth enter the assignment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from lazypass.ctcf import CTCF
from .bootstrap import groups
from .inputs import CACHE
from .metrics import dump
from .placement import decompose


def match(chrom, position, focal, depth, gc, sufficient, low):
    """Maximize size first, then minimize normalized squared distance."""
    tr = np.flatnonzero(sufficient)
    co = np.flatnonzero(low)
    if not len(tr) or not len(co):
        return np.empty(0, int), np.empty(0, int)
    if np.any(sufficient & low):
        raise ValueError('Two disjoint groups are required')
    def compare(x):
        return abs(x[tr, None] - x[co])
    valid = (np.sign(focal[tr, None]) == np.sign(focal[co]))
    valid &= ((chrom[tr, None] != chrom[co]) | (compare(position) >= 510))
    dif = np.array([compare(abs(focal)) / .1, compare(np.log2(depth)),
                    compare(gc) / .05])
    valid &= np.all(dif <= 1 + 1e-12, axis=0)
    # Each real match costs at most three. Leaving one candidate
    # unmatched costs more than all real matches together.
    n = len(tr)
    no_match = 4. * n
    costs = np.where(valid, np.sum(dif**2, axis=0), np.inf)
    left, right = linear_sum_assignment(np.c_[costs, np.full((n, n), no_match)])
    take = right < len(co)
    return tr[left[take]], co[right[take]]


def evaluate(frame):
    model = CTCF.load()
    rows, joint = [], []
    for name, d in groups(frame).items():
        if name not in ('both','alleledb'):
            continue
        u = d[d.local.abs().ge(.4)]
        a = decompose(u, model)
        focal, n = u.local.to_numpy(), u.n.to_numpy()
        gc = u.seq_ref.str.count('[GC]').to_numpy() / 510
        share = np.where(focal > 0, u.c_alt, u.c_ref)/n
        low = a['total'] < 1.
        high = a['strongest'] >= 1.
        for label, test in [('all', high), ('separated', high & a['separated'])]:
            i, j = match(u.chrom.to_numpy(), u.pos0.to_numpy(), focal, n, gc, test, low)
            assert np.all(test[i]) and np.all(low[j])
            assert len(np.unique(np.r_[i,j])) == 2*len(i)
            assert np.all(np.sign(focal[i]) == np.sign(focal[j]))
            if label == 'all':
                # Tabulate the paired fractions at 0.01 percentage point
                # resolution for display. Use unrounded data for inference.
                bins = np.rint(10000 * np.c_[share[j], share[i]]).astype(int)
                values, counts = np.unique(bins, axis=0, return_counts=True)
                for (a0, b0), count in zip(values, counts):
                    joint.append(dict(set=name, low=a0/100, high=b0/100, pairs=count))
            metrics = {'share': share, 'abs_focal': abs(focal), 'log2_depth': np.log2(n),
                       'gc': gc, 'abs_y': u.y.abs().to_numpy(),
                       'abs_predicted': abs(u.lp.to_numpy())}
            for key, value in metrics.items():
                delta = value[i] - value[j]
                rows.append(dict(set=name, group=label, candidates=test.sum(), pool=low.sum(),
                                 pairs=len(i), metric=key, high=value[i].mean(), low=value[j].mean(),
                                 difference=delta.mean(), median=np.median(delta),
                                 mean_distance=abs(delta).mean(), max_distance=abs(delta).max(),
                                 lower=(delta<0).sum(), tied=(delta==0).sum(), higher=(delta>0).sum()))
    dump(rows, 'matched_pairs')
    dump(joint, 'matched_shares')


if __name__ == '__main__':
    evaluate(pd.read_parquet(CACHE / 'study.parquet'))
