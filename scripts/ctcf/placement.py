"""Quantify attenuation due to a single flanking placement versus a sum.

Use the fixed fitted model on the focal subsets. See placement.md. No fitted
parameters, choices of loci or variant-level measurements are exported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lazypass.affinity import encode, site_scores
from lazypass.ctcf import CTCF
from .bootstrap import Blocks, groups, interval, safe, eligible, endpoint
from .inputs import CACHE, count_inputs
from .metrics import dump


def decompose(d, model):
    seq = encode(d.seq_ref.to_list())
    alt = encode(d.alt.to_list()).ravel()
    x, xa, distance, hit = site_scores(seq, alt, model.matrix, 255)
    flank = abs(distance) <= model.radius
    flank[hit] = False
    r = np.exp(x[:, hit]).sum(axis=(1, 2))
    a = np.exp(xa).sum(axis=(1, 2))
    f = np.exp(x[:, flank])
    w = f.sum(axis=(1, 2))
    peak = f.max(axis=(1, 2))
    together = f.sum(axis=2).max(axis=1)
    idx = f.reshape(len(f), -1).argmax(axis=1)
    offset = distance[flank][idx//2]
    def score(v):
        return model.signal(a+v) - model.signal(r+v)
    half = model.half_affinity(r, a)
    np.testing.assert_allclose(score(w), d.lp, atol=1e-10)
    np.testing.assert_allclose(score(0.), d.local, atol=1e-10)
    np.testing.assert_allclose(score(half), d.local/2, atol=1e-10)
    np.testing.assert_array_equal(w >= half, d.reduction >= .5)
    assert (half > 0).all()
    # A 19-base focal placement can cover at most the bases -18 to +18.
    # For a separated start its entire word must be outside this union.
    separated = np.abs(offset) > 1.5 * (len(model.matrix) - 1)
    return dict(separated=separated, total=w/half, strongest=peak/half, both_strands=together/half,
                other=(w-peak)/half, position=offset, fraction=peak/w,
                focal=abs(score(0.)), full=abs(score(w)), one=abs(score(peak)))


def score_ablation(d):
    """Ablate a single *oriented* placement, keeping every parameter fixed."""
    model = CTCF.load()
    rho = count_inputs(d)[2]
    rows, metrics = [], []
    for name, u in groups(d).items():
        if name not in ('both', 'alleledb', 'adastra'):
            continue
        pieces = []
        seq = encode(u.seq_ref.to_list())
        alt = encode(u.alt.to_list()).ravel()
        for i in range(0, len(u), 512):
            x, xa, dist, hit = site_scores(seq[i:i+512], alt[i:i+512], model.matrix, 255)
            r, a = np.exp(x[:, hit]).sum(axis=(1, 2)), np.exp(xa).sum(axis=(1, 2))
            mask = abs(dist) <= model.radius
            mask[hit] = False
            f = np.exp(x[:, mask])
            peak = np.max(f, axis=(1, 2))
            other = f.sum(axis=(1, 2)) - peak
            def score(v):
                return model.signal(a+v)-model.signal(r+v)
            pieces.append(np.column_stack([score(peak), score(other)]))
        frame = u.copy()
        frame[['strongest', 'remainder']] = np.vstack(pieces)
        keys = ['lp', 'local', 'strongest', 'remainder']
        if name != 'adastra':
            for metric, result in Blocks(frame).metric(frame, keys, rho).items():
                for j, key in enumerate(keys):
                    delta = interval(result[:, j]-result[:, 0])
                    metrics.append(dict(set=name, model=key, metric=metric,
                                        **interval(result[:, j]),
                                        **{'diff_'+k:v for k,v in delta.items()}))
        x = eligible(frame, name)
        obs, goal = endpoint(x, name)
        k = int(np.ceil(len(x)*.01))
        base = np.argsort(-abs(x.lp.to_numpy()), kind='stable')[:k]
        b = Blocks(x)
        for key in keys:
            z = x[key].to_numpy()
            ix = np.argsort(-abs(z), kind='stable')[:k]
            success = goal & (z*obs > 0)
            vals = b.top(z, dict(correct=success), [.01])['correct'][:, 0]
            if key == 'lp':
                reference = vals
            rows.append(dict(set=name, model=key, k=k, overlap=len(set(ix) & set(base)),
                             correct=int(success[ix].sum()), **interval(vals),
                             **{'diff_'+k:v for k,v in interval(vals-reference).items()}))
    dump(metrics, 'placement_ablation')
    dump(rows, 'placement_rank')


def summarize(d):
    rows, subsets, dose, locations = [], [], [], []
    hist = []
    for label, u in groups(d).items():
        if label not in ['both', 'alleledb']:
            continue
        q = u[u.local.abs() >= .4]
        b = Blocks(q)
        a = decompose(q, CTCF.load())
        hi = a['total'] >= 1.
        one = a['strongest'] >= 1.
        together = a['both_strands'] >= 1.
        gone = a['other'] < 1.
        fav = np.where(q.local > 0, q.c_alt, q.c_ref)/q.n.to_numpy()
        assert (one <= together).all() and (together <= hi).all()
        m = b.total(hi)
        for what, cond in [('sufficient', one), ('both_strands', together),
                           ('necessary', gone), ('both', one & gone),
                           ('separated', one & a['separated'])]:
            rows.append(dict(set=label, contrast=what, positive=int((hi & cond).sum()),
                             n=int(hi.sum()), **interval(safe(b.total(hi & cond), m))))
        target = b.total(fav*(~hi))
        base = safe(target, b.total(~hi))
        def compare(mask):
            z = b.total(np.column_stack([mask, mask*fav, mask*a['focal'], mask*a['full'],
                                         mask*a['one'], mask*a['fraction']]))
            v = safe(z[:, 1:], z[:, :1])
            avg = interval(v[:, 0])
            diff = interval(v[:, 0] - base)
            return dict(n=int(mask.sum()), blocks=len(np.unique(b.bid[mask])), **avg,
                        **{'gap_'+k:val for k,val in diff.items()},
                        focal=v[0,1], full=v[0,2], largest_only=v[0,3],
                        max_fraction=v[0,4], median_bp=np.median(abs(a['position'][mask])))
        for group, mask in [('low', ~hi), ('sum', hi & ~one), ('single', one),
                            ('high', hi), ('both', one & gone),
                            ('separated', one & a['separated'])]:
            subsets.append(dict(set=label, group=group, **compare(mask)))
        cuts = [-np.inf, -4, -2, -1, 0, 1, 2, 4, np.inf]
        for left, right in zip(cuts[:-1], cuts[1:]):
            v = np.log2(a['total'])
            mask = (v >= left) & (v < right)
            if mask.any():
                dose.append(dict(set=label, left=left, right=right, **compare(mask)))
        z = np.log10(a['strongest'][hi])
        bins = np.arange(-5, 51, dtype=float) / 10
        values, _ = np.histogram(z, bins)
        assert values.sum() == hi.sum()
        assert values[bins[:-1]>=0].sum() == one.sum()
        for start, end, count in zip(bins[:-1], bins[1:], values):
            hist.append(dict(set=label, start=start, end=end, n=count))
        for first in range(10, 91, 10):
            distance = abs(a['position'])
            mask = one & (distance >= first) & (distance < (101 if first == 90 else first+10))
            locations.append(dict(set=label, first=first, last=100 if first==90 else first+9,
                                  sufficient=int(mask.sum()), n=int(one.sum())))
    for table, name in [(hist, 'placement_histogram'), (rows, 'placement_fractions'), (subsets, 'placement_groups'),
                        (dose, 'placement_dose'), (locations, 'placement_distance')]:
        dump(table, name)


def fixed_cutoff(model, ref, alt, tau):
    """Shared affinity at a fixed list cutoff, in the units of the fitted model."""
    return model.cutoff_affinity(ref,alt,tau)


def displacements(frame):
    """Hold the full-list cutoff fixed and decompose each displaced score."""
    from .metrics import BUDGETS
    model = CTCF.load()
    rows, profiles = [], []
    for key, panel in groups(frame).items():
        if key not in ('both','alleledb','adastra'):
            continue
        v = eligible(panel, key)
        y, hits = endpoint(v, key)
        d, m = [np.abs(v[k].to_numpy()) for k in ('local','lp')]
        o, p = [np.argsort(-z, kind='stable') for z in (m, d)]
        for budget in BUDGETS:
            k = int(np.ceil(len(v) * budget))
            tau = m[o[k-1]]
            assert tau > m[o[k]] and d[p[k-1]] > d[p[k]]
            out = np.setdiff1d(p[:k], o[:k])
            new = np.setdiff1d(o[:k], p[:k])
            assert len(out) == len(new)
            removed = v.iloc[out]
            q = decompose(removed, model)
            r, a = [np.exp(removed[t].to_numpy()) for t in ('focal_low','focal_high')]
            half = model.half_affinity(r, a)
            cut = fixed_cutoff(model, r, a, tau)
            np.testing.assert_allclose(model.signal(a+cut)-model.signal(r+cut), tau, atol=1.e-11)
            enough = q['strongest'] * half > cut
            need = q['other'] * half < cut
            np.testing.assert_array_equal(enough, q['one'] < tau)
            other = q['other'] * half
            rest = model.signal(a+other)-model.signal(r+other)
            np.testing.assert_array_equal(need, rest > tau)
            assert (m[out] < tau).all() and (d[out] > tau).all()
            if budget == .01:
                # For a fixed set of displaced sites, tabulate the empirical
                # number reaching each score. Include the exact cutoff so
                # the crossing is computed before any display rounding.
                series = {'focal': d[out], 'without': rest,
                          'one': q['one'], 'full': m[out]}
                assert all(np.all(z >= 0) for z in series.values())
                assert np.all(m[out] <= np.minimum(q['one'],rest)+1e-11)
                assert np.all(np.maximum(q['one'],rest) <= d[out]+1e-11)
                top = np.ceil(d[out].max()*10)/10+.1
                grid = np.unique(np.r_[np.arange(0,top+.001,.01),tau])
                for cutoff in grid:
                    profiles.append(dict(set=key, threshold=cutoff, at_cutoff=int(cutoff==tau),
                                         removed=len(out),
                                         **{name:int((x>=cutoff).sum())
                                            for name,x in series.items()}))
            correct = hits & (v.local.to_numpy()*y > 0)
            rows.append(dict(set=key, budget=budget, k=k, cutoff=tau, focal_cutoff=d[p[k-1]],
                        removed=len(out), halved=(q['total']>=1).sum(),
                        sufficient=enough.sum(), necessary=need.sum(),
                        both=(enough & need).sum(),
                        separated=(enough & q['separated']).sum(),
                        removed_correct=correct[out].sum(), new_correct=correct[new].sum()))
    dump(rows,'placement_cutoff')
    dump(profiles,'cutoff_profile')


if __name__ == '__main__':
    frame = pd.read_parquet(CACHE / 'study.parquet')
    summarize(frame)
    score_ablation(frame)
    displacements(frame)
