"""Compare two equal-size review lists by CTCF alignment, local context and reads."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lazypass.affinity import encode, alignments
from .metrics import panel, cohort, dump, OLD


def placements(t,matrix):
    """Highest-scoring reference placement that spans the SNV, on either strand."""
    width=len(matrix)
    z=encode([s[256-width:255+width] for s in t.seq_ref])
    matches=alignments(z,matrix)
    k=matches.reshape(len(t),-1).argmax(1)
    start=k//2
    strand=k%2==1
    seq=z[np.arange(len(t))[:,None],start[:,None]+np.arange(width)]
    seq[strand]=3-seq[strand,::-1]
    center=np.where(strand,start,width-start-1)
    ref=encode(t.ref.tolist()).ravel()
    alt=encode(t.alt.tolist()).ravel()
    r,a=[np.where(strand,3-b,b) for b in [ref,alt]]
    np.testing.assert_array_equal(r,seq[np.arange(len(t)),center])
    return seq,matches.reshape(len(t),-1).max(1),matrix[center,a]-matrix[center,r]


def flags(score,k):
    z=np.asarray(score)
    order=np.argsort(z,kind='stable')
    assert z[order[k-1]]<z[order[k]]
    keep=np.zeros(len(score),bool)
    keep[order[:k]]=True
    return keep


def main():
    d,rho=panel(False)
    with np.load(OLD/'motif_H11.npz') as z:matrix=z['m']
    rows,logo,density=[],[],[]
    for tag in ('val','test','reserve','both','alleledb'):
        t=cohort(d,tag)
        n=len(t)
        hit=t.y<=-2
        for frac in (.005,.01,.02,.05,.10):
            k=int(np.ceil(n*frac))
            lp=flags(t.tied,k)
            motif=flags(t.motif,k)
            for label,m in [('tied',lp),('motif',motif),('both',lp&motif),('union',lp|motif)]:
                q=t[m]
                seq,fit,shift=placements(q,matrix) if len(q) else (None,None,None)
                rows.append(dict(panel=tag,fraction=frac,method=label,budget=k,n=len(q),
                          events=hit[m].sum(),long=(q.run_alt>=6).sum(),mean=q.y.mean() if len(q)>=20 else np.nan,
                          match=np.median(fit) if len(q)>=20 else np.nan,
                          shift=np.median(shift) if len(q)>=20 else np.nan))
                if label not in ('tied','motif') or frac!=.01 or tag not in ('both','alleledb'):continue
                for j,counts in enumerate(seq.T):
                    freqs={u:int((counts==a).sum()) for a,u in enumerate('ACGT')}
                    logo.append(dict(panel=tag,method=label,column=j+1,n=len(q),**freqs))
                for metric,y,h in [('ratio',q.y.to_numpy(),.22),('shift',shift,.25)]:
                    grid=np.arange(-8.,8.001,.05)
                    yhat=np.exp(-.5*((grid[:,None]-y)/h)**2).mean(1)/(np.sqrt(2*np.pi)*h)
                    lo,med,hi=np.quantile(y,[.25,.5,.75])
                    for v,p in zip(grid,yhat):
                        density.append(dict(panel=tag,method=label,variable=metric,x=v,density=p,
                                   q1=lo,median=med,q3=hi,bandwidth=h))
    dump(rows,'overlap')
    dump(logo,'site_logos')
    dump(density,'site_density')


if __name__=='__main__':
    main()
