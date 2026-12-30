"""Observed allele balance and changes in shortlist membership.

These descriptive checks use the already fitted model, the same two held-out
count panels and the three existing 1% lists. No labels enter model selection.
Only grouped counts and block summaries leave the local study directory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bootstrap import Blocks, eligible, endpoint, groups, interval, safe
from .inputs import CACHE
from .metrics import dump


def unlike(k, n):
    """Probability of different alleles on two distinct reads at one position."""
    k, n = np.broadcast_arrays(np.asarray(k, float), np.asarray(n, float))
    if (not np.isfinite([k,n]).all() or np.any(n < 2) or np.any(k < 0)
            or np.any(k > n) or np.any(k != np.floor(k)) or np.any(n != np.floor(n))):
        raise ValueError('Expected integer counts with n >= 2 and 0 <= k <= n')
    return 2*(k/n)*((n-k)/(n-1))


def read_pairs(frame):
    rows, counts = [], []
    for key, panel in groups(frame).items():
        if key == 'adastra':
            continue
        d = panel[panel.local.abs() >= .4]
        for depth in (10, 20):
            v = d[d.n >= depth]
            obs = unlike(v.c_alt, v.n)
            np.testing.assert_allclose(obs, unlike(v.c_ref, v.n), rtol=1e-14)
            high = v.reduction.to_numpy() >= .5
            np.testing.assert_array_equal(high, (v.lp.abs() <= v.local.abs()/2).to_numpy())
            block = Blocks(v)
            draws = []
            for group, take in [('low', ~high), ('high', high)]:
                prob = safe(block.total(obs*take), block.total(take))
                draws.append(prob)
                rows.append(dict(set=key, depth=depth, group=group, n=take.sum(),
                                 blocks=len(np.unique(block.bid[take])), **interval(prob)))
                if depth == 10 and key in ('both', 'alleledb'):
                    # Joint frequency table of the two read counts, pooled across
                    # loci. No locus, donor, tissue or reference allele identifiers.
                    favored = np.where(v.local > 0, v.c_alt, v.c_ref)[take].astype(np.int64)
                    other = v.n.to_numpy(np.int64)[take] - favored
                    vals, mult = np.unique(np.c_[favored, other], axis=0, return_counts=True)
                    assert mult.sum() == take.sum()
                    for (a,b),m in zip(vals,mult):
                        counts.append(dict(set=key, group=group, favored=a, other=b, sites=m))
            rows.append(dict(set=key, depth=depth, group='change', n=len(v),
                             blocks=block.size, **interval(draws[1]-draws[0])))
    dump(rows, 'read_pairs')
    dump(counts, 'count_frequencies')


def physical_distance(frame):
    """Count sufficient placements by distance and favored-allele fraction.

    For a 19-base motif, centers 28 or more bases away put the whole word
    outside the union of all placements that cover the substitution.
    """
    from lazypass.ctcf import CTCF
    from .placement import decompose
    rows = []
    for key in ('both','alleledb'):
        d = groups(frame)[key]
        v = d[d.local.abs().ge(.4)]
        a = decompose(v, CTCF.load())
        one = a['strongest'] >= 1
        read = np.where(v.local > 0, v.c_alt, v.c_ref) / v.n.to_numpy()
        d0 = abs(a['position']).astype(int)
        np.testing.assert_array_equal(d0>=28, a['separated'])
        # Only the magnitude of the offset is retained. Group read shares
        # to the nearest percentage point for the separation audit.
        xy = np.c_[d0[one],np.rint(100*read[one]).astype(int)]
        cells, mult = np.unique(xy, axis=0, return_counts=True)
        for (x,y),n in zip(cells,mult):
            rows.append(dict(set=key, distance=x, percent=y, n=n))
    dump(rows, 'match_distance_reads')


def membership(frame):
    """Bin the union of focal and full shortlists on their original score scales.

    Anchor each grid to its own cutoff so no bin straddles a selection
    boundary. Report the two mean scores in each bin. Unlike independent
    bin midpoints, these obey 0 <= mean(abs(full)) <= mean(abs(focal)).
    """
    rows = []
    for key, panel in groups(frame).items():
        if key not in ('both', 'alleledb', 'adastra'):
            continue
        v = eligible(panel, key)
        obs, goal = endpoint(v, key)
        correct = goal & (v.local.to_numpy()*obs > 0)
        k = int(np.ceil(len(v)*.01))
        x, y = np.abs(v[['local','lp']].to_numpy().T)
        assert np.all(y <= x+1e-12)
        thresholds = [np.partition(s, -k)[-k] for s in (x, y)]
        keep_x, keep_y = x >= thresholds[0], y >= thresholds[1]
        assert keep_x.sum() == keep_y.sum() == k
        width = .025
        i, j = [np.floor((s-cut)/width).astype(int) for s, cut in zip((x,y), thresholds)]
        for label, take in [('kept', keep_x & keep_y), ('out', keep_x & ~keep_y),
                            ('in', ~keep_x & keep_y)]:
            bins, index = np.unique(np.c_[i[take], j[take]], axis=0, return_inverse=True)
            hits = np.bincount(index, weights=correct[take])
            counts = np.bincount(index)
            mx = np.bincount(index, weights=x[take])/counts
            my = np.bincount(index, weights=y[take])/counts
            assert np.all((my >= 0) & (my <= mx+1e-12))
            for (a,b),n,h,u,w in zip(bins, counts, hits, mx, my):
                rows.append(dict(set=key, group=label, width=width, xbin=a, ybin=b, n=n,
                                 successes=int(h), mean_focal=u, mean_full=w))
    dump(rows, 'membership_grid')


if __name__ == '__main__':
    data = pd.read_parquet(CACHE/'study.parquet',
        columns=['chrom','pos0','split','local','lp','n','c_alt','c_ref','reduction',
                 'total_cover','fdrp_bh_alt','fdrp_bh_ref','y','seq_ref','alt'])
    read_pairs(data)
    membership(data)
    physical_distance(data)
