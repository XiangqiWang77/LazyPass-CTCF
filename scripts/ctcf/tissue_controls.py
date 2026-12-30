"""Tissue-pair sensitivity checks using the measured EN-TEx read counts."""
from __future__ import annotations
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import linear_sum_assignment

from .inputs import CACHE, OUT
from .metrics import dump
from .tissues import KEY, records


def balanced_sets(depth, score):
    """Match strong to weak sites on direction and depth in both tissues.

    First maximize the number of pairs. Then minimize the sum of squared
    log2 depth differences, breaking ties by the order of the input rows.
    """
    strong = np.flatnonzero(abs(score)>=.4)
    weak = np.flatnonzero(abs(score)<.4)
    if not len(strong) or not len(weak):
        return np.empty(0,int),np.empty(0,int)
    logd = np.log2(depth)
    gap = logd[strong,None,:]-logd[weak,:]
    valid = (score[strong,None]*score[weak]>0) & (abs(gap)<=1+1.e-12).all(axis=2)
    n=len(strong)
    cost = np.where(valid,(gap*gap).sum(axis=2),np.inf)
    i,j=linear_sum_assignment(np.c_[cost,np.full((n,n),3.*n)])
    take=j<len(weak)
    return strong[i[take]],weak[j[take]]


def distinct_donors(na, nb):
    """Choose one record per tissue and site, without using allele fractions.

    Among pairs of different donors maximize the smaller read depth, then
    total depth. On a tie retain the first pair in donor index order.
    """
    n,groups=na.shape
    best=np.zeros(n,dtype=na.dtype)
    tot=np.zeros_like(best)
    ia=np.zeros(n,int)
    ib=np.ones(n,int)
    for i,j in permutations(range(groups),2):
        low=np.minimum(na[:,i],nb[:,j])
        two=na[:,i]+nb[:,j]
        change=(low>best) | ((low==best) & (two>tot))
        best[change]=low[change]
        tot[change]=two[change]
        ia[change],ib[change]=i,j
    return best,ia,ib


def assess(frame, names, obs):
    t=frame[frame.split.isin(['test','reserve'])].copy()
    t=t.sort_values(KEY).reset_index(drop=True)
    t['row']=np.arange(len(t))
    loc=obs.merge(t[KEY+['row']],on=KEY,how='inner',validate='many_to_one')
    by=loc[loc.tissue.isin(names)].groupby(['row','tissue','donor'],as_index=False)[['ca','cr']].sum()
    x,y,z=by.row.to_numpy(),pd.Index(names).get_indexer(by.tissue),by.donor.to_numpy()-1
    assert z.min()==0 and z.max()==3
    d=np.zeros((len(t),len(names),4),dtype=np.int64)
    a=np.zeros_like(d)
    d[x,y,z]=by.ca+by.cr
    a[x,y,z]=by.ca
    local=t.local.to_numpy()
    pooled=d.sum(axis=2)
    pooled_alt=a.sum(axis=2)
    log=(lambda A,N: np.log((A+.5)/(N-A+.5)))
    ratio=log(pooled_alt,pooled)
    out=[]
    for i,j in combinations(range(len(names)),2):
        def add(method,u,v,si,wi):
            if min(len(si),len(wi))<20: return
            r1=spearmanr(u[si],v[si]).statistic
            r0=spearmanr(u[wi],v[wi]).statistic
            if not np.isfinite([r1,r0]).all(): return
            out.append(dict(method=method,first=names[i],second=names[j],
                            n_strong=len(si),n_weak=len(wi),strong=r1,weak=r0))
        shared=np.flatnonzero((pooled[:,i]>=10)&(pooled[:,j]>=10))
        if (abs(local[shared])>=.4).sum()<20: continue
        si,wi=balanced_sets(pooled[shared][:,[i,j]],local[shared])
        add('matched',ratio[:,i],ratio[:,j],shared[si],shared[wi])
        valid=shared[(d[shared,i,:].max(axis=1)>=10)&(d[shared,j,:].max(axis=1)>=10)]
        small,ia,ib=distinct_donors(d[valid,i,:],d[valid,j,:])
        hi=abs(local[valid])>=.4
        si=np.flatnonzero((small>=10)&hi)
        wi=np.flatnonzero((small>=10)&~hi)
        if min(len(si),len(wi))<20: continue
        assert (ia!=ib).all()
        u=log(a[valid,i,ia],d[valid,i,ia])
        v=log(a[valid,j,ib],d[valid,j,ib])
        add('different',u,v,si,wi)
    dump(out,'tissue_controls')
    for key,q in pd.DataFrame(out).groupby('method'):
        print(key,len(q),q.strong.median(),q.weak.median(),(q.strong>q.weak).sum(),
              'sites',q.n_strong.min(),q.n_strong.max(),q.n_weak.min(),q.n_weak.max())


def main():
    frame=pd.read_parquet(CACHE/'study.parquet',columns=KEY+['split','local'])
    names=pd.read_csv(OUT/'tissue_detail.csv').tissue.sort_values().tolist()
    assess(frame,names,records())


if __name__=='__main__':
    main()
