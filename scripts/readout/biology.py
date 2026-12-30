"""Test the sequence-context observation with pooled and within-tissue read counts."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from lazypass.constants import revcomp
from lazypass.readout import Readout, targets, predict_path
from scripts.ctcf.tissues import records, KEY
from scripts.ctcf.data import distance_to
from scripts.ctcf.bootstrap import Blocks, safe
from .fit import CACHE, sign_inputs, select, counts, corr
from .controls import annotate, designs
from .metrics import panel, dump, cohort, summary, metrics


def independent(rho,with_features):
    """Non-overlapping sites from the additional pool. Primary estimates stay fixed."""
    t = counts()
    fit = t[t.split.isin(('train','val'))].copy()
    unused = pd.read_parquet(CACHE/'extra.parquet')
    seqs=set(fit.seq_ref)
    keep = (distance_to(fit,unused)>=510) & ~unused.seq_ref.isin(seqs).to_numpy()
    keep &= ~unused.seq_ref.map(revcomp).isin(seqs).to_numpy()
    u = annotate(unused[keep].copy().reset_index(drop=True))
    if with_features:
        with np.load(CACHE/'extra_feats.npz') as z, np.load(CACHE/'extended.npz') as p:
            assert str(z['signature'])==sign_inputs(unused)
            for key in ['tied','tied_offset','tied_reference']:
                u[key] = Readout(p[key+'_w'],p[key+'_b']).predict(
                    z['x'][keep].astype(float),u.snv_idx.to_numpy())
    else:
        u['tied']=np.nan
    q = pd.concat((annotate(fit),u),ignore_index=True)
    tr,va = [q.split.eq(s).to_numpy() for s in ('train','val')]
    x = next(x for key,x in designs(q) if key=='tract')
    c = np.minimum(q.snv_idx,11-q.snv_idx).to_numpy()
    y,w = targets(q.c_ref,q.c_alt,rho)
    beta,b,_,_,_ = select(x,c,y,w,tr,va)
    u['tract'] = predict_path(x[len(fit):],c[len(fit):],beta,b)
    u['n'] = u.c_ref+u.c_alt
    u['y'],u['w'] = targets(u.c_ref,u.c_alt,rho)
    return u


def pools(with_features):
    d,rho=panel(with_features)
    for name in ('train','val','test','reserve','both','alleledb'):
        yield name,cohort(d,name)
    yield 'replicate',independent(rho,with_features)
    if with_features:
        yield 'outside',cohort(d,'outside')
    else:
        other=annotate(pd.read_parquet(CACHE/'outside.parquet'))
        other['y'],other['w']=targets(other.c_ref,other.c_alt,rho)
        other['n']=other.c_ref+other.c_alt
        other['tied']=np.nan
        yield 'outside',other


def matched(d,exposed,event,bootstrap,stratified=True):
    """Direct standardization of short-run rates to the exposed stratum counts.

    In each bootstrap sample, discard strata with no controls. All three
    quantities use exactly the same supported strata in the resample.
    """
    if stratified:
        dep=np.digitize(d.n,[20,50,100,200])
        gc=np.digitize(d.gc,[.4,.5,.6,.7])
        group=(d.snv_idx.to_numpy()*5+dep)*5+gc
    else:
        group=np.zeros(len(d),int)
    g,idx=np.unique(group[exposed],return_inverse=True)
    if not len(g):
        raise ValueError('Empty exposed group')
    use=np.isin(group,g)
    a=np.searchsorted(g,group[use])
    j=bootstrap.bid[use]*len(g)+a
    def total(v):
        per=np.bincount(j,weights=np.asarray(v,float)[use],
                        minlength=bootstrap.size*len(g)).reshape(bootstrap.size,-1)
        return bootstrap.draws@per
    n1,h1,n0,h0=map(total,[exposed,exposed&event,~exposed,~exposed&event])
    support=(n0>0)
    den=(n1*support).sum(1)
    rate=safe((h1*support).sum(1),den)
    base=safe((n1*np.nan_to_num(safe(h0,n0))).sum(1),den)
    return dict(n_supported=int(den[0]),**summary(rate,'rate'),**summary(base,'base'),
                **summary(rate-base,'difference'))


def frequency(name,d,exposed,hit,tag,cut=2,match=False):
    e,h=map(np.asarray,(exposed,hit))
    assert e.dtype==bool and h.dtype==bool
    b=Blocks(d)
    terms=matched(d,e,h,b,match)
    return dict(panel=name,comparison=tag,threshold=cut,matched=int(match),n=len(d),
                exposed=e.sum(),cases=(e&h).sum(),others=(~e&h).sum(),
                **terms)


def dose(name,a,source,bin_no):
    b=Blocks(a)
    low,high=(a.y<=-2).to_numpy(),(a.y>=2).to_numpy()
    z=b.total(np.column_stack((low,high,a.y,a.tied)))/b.m[:,None]
    return dict(panel=name,allele=source,bin=bin_no,n=len(a),blocks=b.size,
                median_depth=a.n.median(),n_negative=low.sum(),n_positive=high.sum(),gc=a.gc.mean(),
                **summary(z[:,0],'neg_fraction'),**summary(z[:,1],'pos_fraction'),
                **summary(z[:,2],'log_ratio'),**summary(z[:,3],'pred'))


def position(rows,d,tag):
    """Reference base frequencies in strand-normalized substitution classes."""
    for name in ('A>C','C>G'):
        q=d[d.pair==name].sort_values('tied',kind='stable')
        for group,a in [('all',q),('lowest',q.iloc[:int(np.ceil(len(q)/10))]),
                        ('skewed',q[q.y<=-2])]:
            ss=[s[245:266] if i<6 else revcomp(s[245:266]) for s,i in zip(a.seq_ref,a.snv_idx)]
            z=np.array([list(s) for s in ss])
            assert np.all(z[:,10]==name[0])
            for i in range(21):
                counts={b:int(np.sum(z[:,i]==b)) for b in 'ACGT'}
                rows.append(dict(panel=tag,pair=name,group=group,n=len(a),position=i-10,**counts))


def tissue_table(test,tag,events):
    """Aggregate the donors within each tissue, count a locus once for recurrence."""
    t=test.drop(columns='reference',errors='ignore').rename(columns={'ref':'reference'})
    chk=t[KEY+['c_ref','c_alt','run_alt','run_ref','tied','snv_idx','gc','n']].copy()
    rec=events.merge(chk[KEY],on=KEY,validate='many_to_one')
    clean=rec.groupby(KEY,as_index=False).agg(cr=('cr','sum'),ca=('ca','sum'),
                      isolated=('isolated','min'),obs=('cr','size'),donors=('donor','nunique'))
    check=chk.merge(clean,on=KEY,how='left',validate='one_to_one')
    np.testing.assert_equal(check.cr.to_numpy(),check.c_ref.to_numpy())
    np.testing.assert_equal(check.ca.to_numpy(),check.c_alt.to_numpy())
    x=rec.groupby(KEY+['tissue'],as_index=False)[['cr','ca']].sum()
    x=x[x.cr+x.ca>=10].copy()
    x['y']=np.log((x.ca+.5)/(x.cr+.5))
    x['lower']=x.y<=-2
    x['upper']=x.y>=2
    x['ref_dir']=x.y<0
    x['n']=x.cr+x.ca
    g=x.groupby(KEY,as_index=False).agg(tissues=('tissue','size'),ref2=('lower','sum'),
                 alt2=('upper','sum'),ref_dir=('ref_dir','sum'),ave=('y','mean'))
    x=x.merge(chk[KEY+['run_alt','tied']],on=KEY,validate='many_to_one')
    g=check.merge(g,on=KEY,validate='one_to_one')
    rows=[]
    for label,v in [('all',g),('isolated',g[g.isolated]),('single_donor',g[g.donors==1])]:
        for nt in [2,3,5]:
            a=v[v.tissues>=nt]
            if not (a.run_alt>=6).any():continue
            hit=a.ref2>=2
            row=frequency(tag,a,a.run_alt>=6,hit,label)
            row.update(min_tissues=nt,opposite=((a.run_alt>=6)&(a.alt2>=2)).sum(),
                       records=len(rec),experiments=rec.experiment.nunique(),tissues=rec.tissue.nunique(),
                       median_exposed=a.loc[a.run_alt>=6,'tissues'].median(),
                       median_control=a.loc[a.run_alt<6,'tissues'].median())
            rows.append(row)
    return rows,x,g


def main(with_features):
    freq,shape,logos,tissues=[],[],[],[]
    rows,diffs=[],[]
    extra=[]
    events=records()
    for name,d in pools(with_features):
        print(name,len(d),'long',(d.run_alt>=6).sum(),flush=True)
        long=(d.run_alt>=6)
        for side in ('ref','alt'):
            length=d['run_'+side]
            lab=np.select((length<=5,length<=7,length<=9),(length,6,8),default=10)
            for bin_no,g in d.groupby(lab):
                shape.append(dose(name,g,side,bin_no))
        for k in [1.,1.5,2.,2.5,3.]:
            freq.append(frequency(name,d,long,d.y<=-k,'alt_run',k))
        freq.append(frequency(name,d,long,d.y>=2,'reverse_direction'))
        freq.append(frequency(name,d,d.run_ref>=6,d.y<=-2,'ref_run'))
        if name=='train':continue
        for label,part in [('all',d),('higher_depth',d[d.n>=20]),('to_gc',d[d.to_gc]),
                           ('to_at',d[~d.to_gc]),('both_seen',d[(d.c_ref*d.c_alt)>0])]:
            if (part.run_alt>=6).any():
                freq.append(frequency(name,part,part.run_alt>=6,part.y<=-2,label))
        if name in ('both','replicate','outside','alleledb'):
            freq.append(frequency(name,d,long,d.y<=-2,'alt_run',match=True))
            for cut in (4,5,7,8,9,10):
                freq.append(frequency(name,d,d.run_alt>=cut,d.y<=-2,'length_'+str(cut)))
        if name in ('both','alleledb'):
            clean=d[d['unique'].eq(True)]
            freq.append(frequency(name,clean,clean.run_alt>=6,clean.y<=-2,'unique'))
        if name=='both':
            position(logos,d,name)
        if name in ('both','outside'):
            tab,obs,g=tissue_table(d,name,events)
            tissues.extend(tab)
            for k,v in obs.groupby('tissue'):
                e=v.run_alt>=6
                extra.append(dict(panel=name,tissue=k,n=len(v),exposed=e.sum(),hits=v.lower[e].sum(),
                                  other=v.lower[~e].sum(),mean=v.y.mean(),depth=v.n.median()))
            if name=='both':
                clean=d.copy()
                # Use an exact identifier merge to transfer the isolation flag.
                flags=events.groupby(KEY,as_index=False).isolated.min().rename(columns={'reference':'ref'})
                clean=clean.merge(flags,on=['chrom','pos0','ref','alt'],validate='one_to_one')
                clean=clean[clean.isolated]
                freq.append(frequency(name,clean,clean.run_alt>=6,clean.y<=-2,'isolated'))
        if d.tied.notna().all():
            names=['tied','tied_offset','tied_reference','tract']
            if name in ('both','test','reserve','val','alleledb'):
                names+=['paired','motif','cnn','deep']
            for label,v in [('all',d),('long',d[long]),('short',d[~long])]:
                metrics(rows,diffs,v,names,dict(panel=name,subgroup=label))
    for data,key in [(freq,'runs'),(shape,'run_length'),(logos,'flanks'),
                     (tissues,'recurrence'),(extra,'tissues'),(rows,'run_accuracy'),(diffs,'run_differences')]:
        dump(data,key)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true',help='compute read summaries before feature extraction')
    main(not p.parse_args().partial)
