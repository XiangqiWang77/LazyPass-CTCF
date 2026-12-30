"""Compare equal-sized review lists with overlap and within-block repeats counted once."""
from __future__ import annotations

import json
import numpy as np
from lazypass.affinity import encode, summarize_sites, response
from scripts.ctcf.fixed import inputs, OUT as FIXED
from .fit import OLD
from .metrics import Blocks, summary, dump


def motif_score(frame):
    with np.load(OLD/'motif_H11.npz') as z:
        matrix = z['m']
    theta = np.array(json.loads((FIXED/'motif_fits.json').read_text())['H11_100_cap'])
    scores = summarize_sites(encode(frame.seq_ref.tolist()),encode(frame.alt.tolist()).ravel(),
                             matrix,255,radii=(100,))
    return response(theta,*inputs(scores,100),ceiling=True)[0]


class Ordered:
    def __init__(self, values):
        u,self.index = np.unique(np.asarray(values),return_inverse=True)
        if not np.isfinite(u).all():
            raise ValueError('Missing predictions')
        self.count = len(u)
        self.order = np.argsort(np.asarray(values),kind='stable')

    def take(self, copies, budget, strict=False):
        """Select a prefix after resampling, with expected counts at the last tie."""
        freq = np.bincount(self.index, weights=copies, minlength=self.count)
        end = np.cumsum(freq)
        if not 0 < budget <= end[-1]:
            raise ValueError('Review budget outside eligible list')
        cutoff = np.searchsorted(end,budget)
        at = self.index == cutoff
        miss = end[cutoff]-budget
        if strict and miss and np.count_nonzero(copies[at])>1:
            # A union needs actual members. Resolve exact ties by the fixed input
            # order in both sets before taking the union of sampled copies.
            ids = self.order[at[self.order]]
            counts = np.asarray(copies[ids],float)
            keep = np.clip(freq[cutoff]-miss-np.cumsum(counts)+counts,0,counts)
            selected = np.asarray(copies,float)*(self.index<cutoff)
            selected[ids] = keep
            return selected
        take = np.asarray(copies,float)*(self.index<=cutoff)
        if miss:
            take[at] *= 1.-miss/freq[cutoff]
        return take


def replay(rank, copies, events, long):
    # An item resampled three times can occupy three places. Use a common ordering
    # of those copies across both prefixes when measuring their intersection.
    copies = np.asarray(copies,float)
    k = int(np.ceil(copies.sum()/100.))
    a,b = [rank[key].take(copies,k,strict=True) for key in ('tied','motif')]
    union = np.maximum(a,b)
    n = round(union.sum())
    if not np.isclose(n,union.sum()):
        raise ValueError('Fractional union with distinct ties')
    run = rank['tract']
    lists = {'union':union, 'motif_run':b+run.take(copies-b,n-k) if n>k else b}
    for key,r in rank.items():
        lists[key] = r.take(copies,n)
    return n,{key:(take[events].sum(),take[events & long].sum()) for key,take in lists.items()}


def compare(frame, label, reps=2000):
    models = ['tied','motif','tract']
    if label in ('both','alleledb'):
        models += ['paired','cnn','deep']
    ranks = {key:Ordered(frame[key]) for key in models}
    event = np.asarray(frame.y<=-2)
    long = np.asarray(frame.run_alt>=6)
    bootstrap = Blocks(frame,reps=reps)
    scores = {}
    sizes = []
    for draw in bootstrap.draws:
        n,vals = replay(ranks,draw[bootstrap.bid],event,long)
        sizes.append(n)
        for key,record in vals.items():
            scores.setdefault(key,[]).append(record)
    rows = []
    reference = np.array(scores['union'])[:,0]/sizes
    for key,s in scores.items():
        count,l = s[0]
        precision = np.array(s)[:,0]/sizes
        rows.append(dict(panel=label,model=key,n=len(frame),blocks=bootstrap.size,
                        budget=sizes[0],cases=count,long_cases=l,short_cases=count-l,
                        **summary(precision,'precision'),**summary(reference-precision,'delta')))
    return rows


def main():
    from .biology import pools
    results = []
    for key,t in pools(True):
        if key not in ('both','alleledb','replicate','outside'):
            continue
        if key in ('both','alleledb'):
            np.testing.assert_allclose(motif_score(t.iloc[:512]),t.motif.iloc[:512],atol=1e-10)
        else:
            t['motif'] = motif_score(t)
        rows = compare(t,key)
        results.extend(rows)
        print(key,rows[0]['budget'],[(r['model'],round(r['cases'],1),
              round(100*r['delta_se'],2)) for r in rows],flush=True)
    dump(results,'budget')


if __name__=='__main__':
    main()
