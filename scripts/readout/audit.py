"""Aggregate sufficient statistics, tie-aware ranking uncertainty and tissue checks."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scripts.ctcf.tissues import KEY, records
from .biology import pools
from .metrics import Blocks, summary, dump, EVAL
from .ranking import rank_stats


def moments(q,name):
    rows=[]
    by=['type'] if name in ('test','reserve','alleledb','val') else ['transition']
    for _,d in q.groupby(by):
        y,w=d.y.to_numpy(),d.w.to_numpy()
        group=d.type.iloc[0] if by==['type'] else ('transition' if d.transition.iloc[0] else 'transversion')
        assert len(d)>20
        for key in EVAL:
            if key not in d or not np.isfinite(d[key]).all():continue
            z=d[key].to_numpy()
            rows.append(dict(panel=name,substitution=group,n=len(w),model=key,
                        sum_w=w.sum(),sum_y=w@y,sum_yy=w@(y*y),
                        sum_z=w@z,sum_zz=w@(z*z),sum_yz=w@(y*z)))
    return rows


def bootstrap_yield(b,score,hit,f=.01):
    """Select whole tied groups, splitting the last by expected membership.

    Replicate sites by block count before any tie is split. In each draw
    use the fraction of the last tied group that fills the requested budget.
    """
    order=np.argsort(score,kind='stable')
    s=np.asarray(score)[order]
    h=np.asarray(hit)[order].astype(float)
    need=np.ceil(b.m*f).astype(int)
    n=min(len(s),max(3*need.max(),100))
    while True:
        n=np.searchsorted(s,s[n-1],side='right')
        starts=np.r_[0,np.flatnonzero(np.diff(s[:n])!=0)+1]
        w=b.draws[:,b.bid[order[:n]]]
        cum=np.cumsum(np.add.reduceat(w,starts,axis=1),axis=1)
        if np.all(cum[:,-1]>=need):break
        n=min(len(s),n*2)
    npos=np.cumsum(np.add.reduceat(w*h[None,:n],starts,axis=1),axis=1)
    return np.array([np.interp(m,np.r_[0,a],np.r_[0,p])/m for m,a,p in zip(need,cum,npos)])


def precision(rows,name,d,hit,task):
    b=Blocks(d)
    expected=np.mean(hit)
    base=bootstrap_yield(b,d.tied,hit)
    for key in ('tied','tied_reference','tied_offset','tract','motif','cnn','deep','paired'):
        if key not in d or not np.isfinite(d[key]).all():continue
        p=bootstrap_yield(b,d[key],hit)
        v=next(r for r in rank_stats(d[key],hit,~hit) if r['fraction']==.01)
        np.testing.assert_allclose(v['precision'],p[0],atol=1e-10)
        rows.append(dict(panel=name,target=task,model=key,n=len(d),events=int(hit.sum()),random=expected,
                         k=v['budget'],cases=v['cases'],recall=v['recall'],ap=v['ap'],
                         **summary(p,'precision'),**summary(base-p,'delta')))


def tissue_hits(t):
    q=t.rename(columns={'reference':'reference_slope','ref':'reference'})
    a=records().groupby(KEY+['tissue'],as_index=False)[['cr','ca']].sum()
    a=a[a.cr+a.ca>=10].copy()
    a['strong']=np.log((a.ca+.5)/(a.cr+.5))<=-2
    g=a.groupby(KEY,as_index=False).agg(tissues=('cr','size'),hits=('strong','sum'))
    return q.merge(g[g.tissues>=2],on=KEY,validate='one_to_one')


def main():
    summary_rows=[]
    prices=[]
    for tag,d in pools(True):
        if tag=='train':continue
        print(tag,len(d),flush=True)
        if tag!='both':summary_rows.extend(moments(d,tag))
        if tag in ('both','replicate','outside','alleledb'):
            precision(prices,tag,d,d.y<=-2,'pooled')
        if tag=='both':
            multi=tissue_hits(d)
            precision(prices,tag,multi,multi.hits>=2,'recurrent')
    dump(summary_rows,'moments')
    dump(prices,'yield')


if __name__=='__main__':
    main()
