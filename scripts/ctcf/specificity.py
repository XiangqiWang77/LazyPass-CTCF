"""Does the order of bases in the flanking motif matter?

Exploratory controls after selecting and testing the primary score. Reorder
only the motif used in the flanks. Preserve the exact marginal distribution
of flanking affinity in each panel by rank matching. The resulting scores
are descriptive controls, not a randomization test of an exchangeable null.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from lazypass.ctcf import CTCF
from lazypass.affinity import encode
from lazypass.solver import beta_binomial_logpmf
from .bootstrap import Blocks, groups, interval, safe
from .inputs import CACHE, count_inputs
from .metrics import dump
from .refit import sufficient


def rank_match(target, source):
    out = np.empty_like(source)
    out[np.argsort(source, kind='stable')] = np.sort(target)
    return out


def compare(frame, permutations=199, seed=808):
    model = CTCF.load()
    rho = count_inputs(frame)[2]
    rows, raw, strata = [], [], []
    shuffled = np.random.default_rng(seed)
    matrices = [shuffled.permutation(model.matrix) for _ in range(permutations)]
    for name, d in groups(frame).items():
        if name not in ('both', 'alleledb'):
            continue
        d = d[abs(d.local) >= .4]
        b = Blocks(d)
        a = encode(d.alt.to_list()).ravel()
        x = encode(d.seq_ref.to_list())
        matrix = model.matrix
        mass = sufficient(x, a, matrix)[:, :, 0]
        r, alt, f = mass.T
        def score(v):
            return model.signal(alt+v)-model.signal(r+v)
        def logprob(z):
            return beta_binomial_logpmf(d.c_alt.to_numpy(), d.n.to_numpy(), expit(z), rho)
        np.testing.assert_allclose(score(f), d.lp, atol=1e-10)
        np.testing.assert_allclose(score(0.), d.local, atol=1e-10)
        ll0 = logprob(score(0.))
        ll = logprob(score(f))
        ls = []
        for j, M in enumerate(matrices):
            decoy = sufficient(x, a, M)[:, 2, 0]
            l = logprob(score(rank_match(f, decoy)))
            ls.append(l)
            raw.append(dict(set=name, perm=j, delta=(l-ll0).mean()))
        mean_control = np.mean(ls, axis=0)
        for k, v in [('real_minus_focal', ll-ll0), ('control_minus_focal', mean_control-ll0),
                     ('real_minus_control', ll-mean_control)]:
            rows.append(dict(set=name, term=k, n=len(d), **interval(b.total(v)/b.m)))
        high = d.reduction.ge(.5).to_numpy()
        D = d.local.to_numpy()
        signed = np.sign(D) * d.y.to_numpy()
        ratio = np.where(D>0, d.c_alt, d.c_ref) / d.n.to_numpy()
        gc = d.seq_ref.str.count('[GC]').to_numpy()/510.
        conf = np.column_stack([np.ones(len(d)), high, abs(D), np.log(d.n), gc,
                                np.sign(D), d.focal_high.to_numpy()])
        for term, y in [('share', ratio), ('abs_y', abs(signed)), ('signed_y', signed)]:
            adj = b.linear(conf, y, np.ones(len(d)))[:, 1]
            rows.append(dict(set=name, term='adjusted_'+term, n=len(d), **interval(adj)))
            for side, take in [('ref', D<0), ('alt', D>0), ('all', np.ones(len(d), bool))]:
                vals = []
                for large in (False, True):
                    t = take & (large == high)
                    vals.append(safe(b.total(t*y), b.total(t)))
                strata.append(dict(set=name, side=side, term=term, low_n=int((take&~high).sum()),
                                   high_n=int((take&high).sum()), low=vals[0][0], high=vals[1][0],
                                   **interval(vals[1]-vals[0])))
        print(name, 'tested', len(d), 'sites', flush=True)
    dump(rows,'specificity')
    dump(raw,'decoys')
    dump(strata,'by_allele')


if __name__ == '__main__':
    compare(pd.read_parquet(CACHE/'study.parquet'))
