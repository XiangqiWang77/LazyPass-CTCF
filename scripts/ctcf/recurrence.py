"""Estimate two-tissue recurrence for a uniformly sampled held-out variant."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .bootstrap import Blocks, interval, safe
from .inputs import CACHE
from .metrics import dump
from .tissues import KEY, records


def two_successes(hits, tested):
    """Two distinct tissues, drawn without replacement, both have the specified outcome."""
    h, t = np.broadcast_arrays(np.asarray(hits, float), np.asarray(tested, float))
    if (not np.isfinite([h,t]).all() or np.any(t < 2) or np.any(h < 0)
            or np.any(h > t) or np.any(h != np.floor(h)) or np.any(t != np.floor(t))):
        raise ValueError('Expected integer counts with tested >= 2 and 0 <= hits <= tested')
    return h*(h-1)/(t*(t-1))


def standardized(favored, total, depth):
    """Conditional probability of a directional hit in a fixed number of reads."""
    if depth not in (10, 20):
        raise ValueError('The two study depths are 10 and 20')
    f,n = np.broadcast_arrays(np.asarray(favored),np.asarray(total))
    if (not np.isfinite([f,n]).all() or np.any(n<depth) or np.any(f<0) or np.any(f>n)
            or np.any(n!=np.floor(n)) or np.any(f!=np.floor(f))):
        raise ValueError('Invalid counts for fixed-depth sampling')
    count = np.arange(depth+1)
    cut = np.flatnonzero(np.log((count+.5)/(depth-count+.5))>=.4)[0]
    return hypergeom.sf(cut-1,n.astype(int),f.astype(int),depth)


def mean_product(s, squared, n):
    """Mean product over two distinct tissues, using first and second power sums."""
    if np.any(np.asarray(n)<2):
        raise ValueError('Two or more tissues are required')
    return np.clip((s**2-squared)/(n*(n-1)),0.,1.)


def pair_counts(eligible, group, depth):
    """Group unordered pairs by coverage so each site can be weighted equally."""
    sites = eligible[eligible.tested.ge(2)]
    high = sites.lp.abs() <= sites.local.abs()/2
    for (above, m), part in sites.groupby([high, 'tested'], sort=True):
        row = dict(group=group, depth=depth, flank='high' if above else 'low',
                   tissues=int(m), sites=len(part))
        for key in ('directional', 'either'):
            h = part[key].to_numpy(dtype=np.int64)
            row[key] = int((h*(h-1)//2).sum())
        # The sum over unordered pairs of products of the two sampling probabilities.
        expected = (part['first']**2-part.second)/2
        row['standardized'] = expected.clip(0, m*(m-1)//2).sum()
        yield row


def within_variants(frame, experiments, *, counts=None):
    """Pool reads within tissues, then give each SNV one vote over tissue pairs."""
    focus = frame[frame.split.isin(('reserve','test')) & frame.local.abs().ge(.4)]
    focus = focus[KEY+['local','lp']]
    results = []
    for group, source in [('all',experiments),('isolated',experiments[experiments.isolated])]:
        x = source.merge(focus[KEY], on=KEY, validate='many_to_one')
        pooled = x.groupby(KEY+['tissue'],as_index=False)[['cr','ca']].sum()
        for depth in (10,20):
            c = pooled[pooled.cr+pooled.ca>=depth].copy()
            c['y'] = np.log((c.ca+.5)/(c.cr+.5))
            v = focus.merge(c, on=KEY, validate='one_to_many')
            v['directional'] = (np.sign(v.local)*v.y>=.4).astype(int)
            v['either'] = (v.y.abs()>=.4).astype(int)
            favored = np.where(v.local>0,v.ca,v.cr)
            v['p'] = standardized(favored,v.ca+v.cr,depth)
            v['p2'] = v.p**2
            stats = v.groupby(KEY,as_index=False).agg(
                tested=('tissue','size'), directional=('directional','sum'), either=('either','sum'),
                first=('p','sum'), second=('p2','sum'))
            eligible = focus.merge(stats, on=KEY, validate='one_to_one')
            if counts is not None:
                counts.extend(pair_counts(eligible, group, depth))
            for minimum in (2,5):
                a = eligible[eligible.tested.ge(minimum)]
                high = (a.lp.abs()<=a.local.abs()/2).to_numpy()
                if min(high.sum(),(~high).sum())<5:
                    continue
                block = Blocks(a)
                for metric in ('directional','either','standardized'):
                    if metric=='standardized':
                        z = mean_product(a['first'].to_numpy(),a.second.to_numpy(),a.tested.to_numpy())
                    else:
                        z = two_successes(a[metric],a.tested)
                    m = block.total(np.c_[~high,high,z*~high,z*high])
                    diff = safe(m[:,3],m[:,1])-safe(m[:,2],m[:,0])
                    results.append(dict(group=group,depth=depth,minimum=minimum,metric=metric,
                        n0=(~high).sum(),n1=high.sum(),low=z[~high].mean(),high=z[high].mean(),
                        blocks=block.size,**interval(diff)))
    return results


def main():
    frame = pd.read_parquet(CACHE/'study.parquet', columns=KEY+['split','local','lp'])
    counts = []
    results = within_variants(frame, records(), counts=counts)
    dump(counts, 'tissue_pair_counts')
    dump(results,'tissue_recurrence')
    print(pd.DataFrame(results)[['group','depth','minimum','metric','n0','n1',
                                'low','high','value','se']].round(4).to_string(index=False))


if __name__=='__main__':
    main()
