"""Check whether the last layer changes alternate order and within-class association."""
from __future__ import annotations

from itertools import permutations
import numpy as np
from lazypass.constants import BASES
from lazypass.readout import targets, Readout
from .alternatives import other_scores
from .fit import ENCODERS, CACHE, counts, dataset, frozen, sign_inputs, corr
from .metrics import dump


def center(v, types, weights):
    """Weighted residual after removing a separate mean for each substitution."""
    return v-(np.bincount(types,weights*v)/np.bincount(types,weights))[types]


def orders(scores, refs, key):
    """Count complete increasing orderings, stratified by reference nucleotide."""
    result = []
    for j,reference in enumerate(BASES):
        names = [b for b in BASES if b!=reference]
        q = scores[refs==j]
        if np.any(np.diff(np.sort(q,axis=1),axis=1)==0):
            raise ValueError('An ordering includes a tied score')
        indices = np.argsort(q,axis=1)
        for order in permutations(range(3)):
            n = (indices==order).all(1).sum()
            result.append(dict(encoder=key,reference=reference,
                       increasing=''.join(names[i] for i in order),count=n,total=len(q)))
    return result


def run():
    residuals,by_rank = [],[]
    for key in (*ENCODERS,'extended'):
        if key=='extended':
            d,encode = dataset()
            h = encode('ref')
        else:
            d = counts().iloc[:36000]
            h = frozen(key,'ref')
        m = d.split.isin(['test','reserve']).to_numpy()
        x = h[m].astype(float)
        v = d[m]
        c = v.snv_idx.to_numpy()
        with np.load(CACHE/f'{key}.npz') as f:
            if str(f['signature'])!=sign_inputs(d):
                raise ValueError('Check row alignment')
            y,w = targets(v.c_ref,v.c_alt,float(f['rho']))
            response = center(y,c,w)
            names = (('tied_offset','tied_reference','tied') if key=='extended'
                     else ('offset','reference','separate'))
            for model in names:
                head = Readout(f[model+'_w'],f[model+'_b'])
                scores,observed = other_scores(x,c,head)
                np.testing.assert_allclose(observed,f[model][m],atol=1e-10)
                residuals.append(dict(encoder=key,model=model,n=len(v),wr=corr(y,observed,w),
                  within=corr(response,center(observed,c,w),w)))
                if model==names[-1]:
                    by_rank.extend(orders(scores,c//3,key))
                else:
                    for j in range(4):
                        gap = np.diff(scores[c//3==j],axis=1)
                        np.testing.assert_allclose(gap,np.broadcast_to(gap.mean(0),gap.shape),atol=1e-10)
        print(key,np.round([r['within'] for r in residuals[-3:]],4),
              sum(max(t['count'] for t in by_rank if t['encoder']==key and
                  t['reference']==ref) for ref in BASES),len(v),flush=True)
    dump(residuals,'within_class')
    dump(by_rank,'orders')


if __name__=='__main__':
    run()
