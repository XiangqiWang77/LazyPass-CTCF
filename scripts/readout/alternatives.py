"""Scoring the other two substitutions at the same base and validating dense maps."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from lazypass.readout import Readout, targets
from .fit import CACHE, OUT, counts, dataset, sign_inputs
from .controls import annotate
from .metrics import dump, summary, Blocks, metrics

LETTERS=np.frombuffer(b'ACGT',dtype=np.uint8)


def codes(s):
    a=np.frombuffer(''.join(s).encode(),dtype=np.uint8).reshape(len(s),-1)
    z=np.searchsorted(LETTERS,a)
    assert np.array_equal(LETTERS[z],a)
    return z


def other_scores(features,classes,model):
    """Return all three non-reference substitutions from the identical features."""
    x=features @ model.weight.T+model.bias
    idx=np.arange(len(classes))
    active=3*(classes//3)[:,None]+np.arange(3)
    s=x[idx[:,None],active]
    return s,s[idx,classes%3]


def alternatives():
    d,f=dataset()
    with np.load(CACHE/'extended.npz') as z:
        rho=float(z['rho'])
    c=d.snv_idx.to_numpy()
    model=Readout.load()
    s,observed=other_scores(f('ref'),c,model)
    with np.load(CACHE/'extended.npz') as z:
        np.testing.assert_allclose(observed,z['tied'],atol=1e-10)
    d=annotate(d)
    d['y'],d['w']=targets(d.c_ref,d.c_alt,rho)
    d['mean_three']=s.mean(1)
    d['correct']=observed
    d['mean_other']=(s.sum(1)-observed)/2
    d['first']=observed==s.min(1)
    rows,contrasts,rank=[],[],[]
    for tag in ('test','reserve','both','alleledb'):
        v=d[d.split.isin(['test','reserve'] if tag=='both' else [tag])]
        for name,g in [('all',v),('long',v[v.run_alt>=6]),('short',v[v.run_alt<6])]:
            metrics(rows,contrasts,g,('mean_three','correct','mean_other'),
                    dict(panel=tag,subgroup=name),key='correct')
            for group,q in [('all',g),('negative',g[g.y<=-2])]:
                b=Blocks(q)
                p=b.total(q['first'])/b.m
                diff=q.correct-q.mean_other
                rank.append(dict(panel=tag,subgroup=name,event=group,n=len(q),
                             hits=int(q['first'].sum()),**summary(p,'lowest'),
                             **summary(b.total(diff)/b.m,'difference')))
    dump(rows,'alternative_accuracy')
    dump(contrasts,'alternative_contrasts')
    dump(rank,'alternative_rank')


def gaps(d,x,z,prefix=''):
    """Find potential long C/G runs independent of the observed variant and scores.

    Require at least two identical bases on both sides of an interruption
    and at least five such bases in total. Keep the most central occurrence
    of any genomic coordinate, with ties resolved in input order.
    """
    sites=[]
    for base in (1,2):
        eq=x==base
        a=(~eq[:,3:-3] & eq[:,1:-5] & eq[:,2:-4] & eq[:,4:-2] & eq[:,5:-1]
           & (eq[:,:-6]|eq[:,6:]))
        i,j=np.where(a)
        j+=3
        use=(j>=15)&(j<=494)
        i,j=i[use],j[use]
        sites.append(pd.DataFrame(dict(chrom=d.chrom.to_numpy()[i],pos0=d.pos0.to_numpy()[i]+j-255,
                     seq=i,offset=j,base=base,dist=np.abs(j-255))))
    loci=pd.concat(sites,ignore_index=True).sort_values('dist',kind='stable')
    q=loci.drop_duplicates(['chrom','pos0'])
    i,j,b=q.seq.to_numpy(),q.offset.to_numpy(),q.base.to_numpy()
    # Put both strands in the orientation where the tract-completing base is C.
    rows=i[:,None]
    cols=j[:,None]+np.where(b[:,None]==1,1,-1)*np.arange(-10,11)
    ref=x[rows,cols]
    ref=np.where(b[:,None]==1,ref,3-ref)
    y=z[rows,cols].copy()
    y[b==2]=y[b==2,:,::-1]
    assert (ref[:,10]!=1).all()
    np.testing.assert_array_equal(y[np.arange(len(y))[:,None],np.arange(21),ref],0.)
    alt=y[:,10,1]
    other=(y[:,10].sum(1)-alt)/2
    active=np.arange(4)!=ref[:,10,None]
    lowest=alt==np.where(active,y[:,10],np.inf).min(1)
    blocks=Blocks(q)
    rank=[]
    for key,a in [('C',alt),('others',other),('gap',alt-other),('lowest',lowest)]:
        rank.append(dict(statistic=key,n=len(q),blocks=blocks.size,**summary(
                                blocks.total(a)/blocks.m,'mean')))
    dump(rank,prefix+'gap_rank')
    profile=[]
    for k in range(21):
        count=np.bincount(ref[:,k],minlength=4)
        for v,letter in enumerate('ACGT'):
            mask=ref[:,k]!=v
            score=y[mask,k,v]
            profile.append(dict(position=k-10,base=letter,reference_count=count[v],
                            valid=len(score),mean=score.mean() if len(score) else np.nan,
                            median=np.median(score) if len(score) else np.nan,
                            lower=np.quantile(score,.25) if len(score) else np.nan,
                            upper=np.quantile(score,.75) if len(score) else np.nan))
    dump(profile,prefix+'gap_profile')


def maps():
    d=counts()
    with np.load(CACHE/'maps.npz') as a:
        assert str(a['signature'])==sign_inputs(d)
        index=a['index']
        z=a['maps']
        err=a['center_error']
    with np.load(CACHE/'extended.npz') as a:
        score=a['tied'][index]
    sub=d.iloc[index].reset_index(drop=True)
    assert ((z!=0).sum(2)<=3).all()
    rows=[]
    for name,take in [('both',sub.split.ne('alleledb')),('alleledb',sub.split.eq('alleledb'))]:
        m=take.to_numpy()
        t=sub[take].reset_index(drop=True)
        x=codes(t.seq_ref)
        q=z[m]
        np.testing.assert_array_equal(np.take_along_axis(q,x[:,:,None],axis=2),0.)
        rows.append(dict(panel=name,n=len(t),scores=len(t)*1530,mae=np.mean(abs(err[m])),
                    max_error=max(abs(err[m])),agreement=np.corrcoef(score[m],score[m]+err[m])[0,1]))
        if name=='both':
            gaps(t,x,q)
    dump(rows,'map_check')
    with np.load(CACHE/'time_maps.npz') as a:
        ii=a['index']
        result=a['scores']
    timing=pd.read_csv(OUT/'timing.csv')
    x=codes(d.seq_ref.iloc[ii])
    assert len(timing)==len(x)
    r=[]
    for j,u in enumerate(result):
        keep=np.arange(4)!=x[j,:,None]
        r.append(np.corrcoef(u[:,keep])[0,1])
    np.testing.assert_allclose(r,timing.correlation,atol=1.e-10)
    np.testing.assert_allclose(timing.paired_ms/timing.one_ms,timing.ratio,rtol=1.e-9)


if __name__=='__main__':
    alternatives()
    maps()
