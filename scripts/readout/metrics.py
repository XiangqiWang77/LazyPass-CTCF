"""Paired, chromosome-aware summaries. No variant-level data leave the local cache."""
from __future__ import annotations
import numpy as np
import pandas as pd
from lazypass.readout import Readout, targets
from scripts.ctcf.bootstrap import Blocks, safe
from scripts.ctcf.inputs import panel as stored_panel, fingerprint, read_gpu
from .fit import CACHE, OLD, OUT, counts, sign_inputs
from .controls import annotate

DIRECT = ('mean','pooled','offset','reference','separate','separate_steps',
          'tied_offset','tied_reference','tied','tied_steps','unweighted',
          'center','window','paired')
SIMPLE = ('gc_only','onehot','pentamer','tract')
OTHERS = ('motif','cnn','deep')
EVAL = (*DIRECT,*SIMPLE,*OTHERS)
ALL = ('train','val','test','reserve','both','alleledb','outside')
PROJECT = ('tied_offset','tied_reference','tied','paired','tract')


def dump(rows,name):
    data = pd.DataFrame(rows)
    if not len(data):
        raise ValueError(f'No data for {name}')
    OUT.mkdir(exist_ok=True,parents=True)
    data.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    print(name,len(data),'rows',flush=True)


def summary(draws,key):
    v = np.asarray(draws,float)
    ok = v[1:][np.isfinite(v[1:])]
    return {key:v[0],key+'_se':ok.std(ddof=1) if len(ok)>1 else np.nan}


def panel(include_outside=True):
    original = counts()
    with np.load(CACHE/'extended.npz') as z:
        assert str(z['signature'])==sign_inputs(original)
        rho = float(z['rho'])
        for name in DIRECT:
            original[name] = z[name]
    # The external comparators were trained on the identical training rows.
    reference=stored_panel()
    sig=fingerprint(reference)
    cols=['chrom','pos0','alt','seq_ref','split','c_ref','c_alt']
    pd.testing.assert_frame_equal(reference.iloc[:len(original)][cols],original[cols],
                                  check_dtype=False,check_categorical=False)
    use=reference.split.ne('train').to_numpy()
    deep=[]
    for i in range(1,6):
        with np.load(OLD/f'deepallele_{i}.npz') as a:
            assert str(a['sig'])==sig
            deep.append(a['ratio'].astype(float))
    kept=original.split.ne('train').to_numpy()
    for method,results in [('deep',deep),('cnn',[read_gpu(f'cnn{i}',sig).astype(float) for i in range(42,47)])]:
        assert all(v.shape==(use.sum(),) for v in results)
        original[method]=np.nan
        original.loc[kept,method]=np.mean(results,axis=0)[:kept.sum()]
    with np.load(OLD/'motif_reads.npz') as a:
        assert str(a['sig'])==sig
        original['motif']=a['H11_100_cap'][:len(original)]
    with np.load(OLD/'uniqueness.npz') as z:
        assert str(z['sig'])==sig
        u = z['n'][:len(original)]
        original['unique'] = (u[:,0,1]==1)&(u[:,1,1]==0)
    outside = pd.read_parquet(CACHE/'outside.parquet')
    if include_outside:
        with np.load(CACHE/'outside_feats.npz') as z, np.load(CACHE/'extended.npz') as p:
            assert str(z['signature'])==sign_inputs(outside)
            for m in ['tied','tied_offset','tied_reference']:
                model = Readout(p[m+'_w'],p[m+'_b'])
                outside[m] = model.predict(z['x'].astype(float),outside.snv_idx.to_numpy())
    d = pd.concat((original,outside),ignore_index=True)
    with np.load(CACHE/'controls.npz') as z:
        assert str(z['signature'])==sign_inputs(d)
        for name in SIMPLE:
            d[name] = z['gc' if name=='gc_only' else name]
    d['n'] = d.c_ref+d.c_alt
    d['y'],d['w'] = targets(d.c_ref,d.c_alt,rho)
    if not include_outside:
        d = d.iloc[:len(original)].copy()
    return annotate(d),rho


def cohort(d,tag):
    return d[d.split.isin(['test','reserve'] if tag=='both' else [tag])].reset_index(drop=True)


def metrics(rows,contrasts,d,models,group,key='tied',n_tests=2000):
    """All models in a comparison receive the same draws of whole 1-Mb intervals."""
    x,y,w = d[list(models)].to_numpy(),d.y.to_numpy(),d.w.to_numpy()
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(w>0)
    b = Blocks(d,reps=n_tests)
    r = b.corr(x,y,w)
    p = b.corr(x,y)
    error = (x-y[:,None])**2
    risk = b.total(error*w[:,None])/b.total(w)[:,None]
    base = models.index(key)
    for j,m in enumerate(models):
        info = dict(**group,n=len(d),blocks=b.size)
        rows.append(dict(**info,model=m,**summary(r[:,j],'wr'),**summary(p[:,j],'r'),
                         **summary(risk[:,j],'mse'),avg=x[:,j].mean(),sd=x[:,j].std(ddof=1)))
        if j!=base:
            contrasts.append(dict(**info,model=key,against=m,
                                  **summary(r[:,base]-r[:,j],'delta'),
                                  **summary(risk[:,base]-risk[:,j],'loss_delta')))
    return r


def profiles(a,rows,tag):
    """Classify the three alternatives for each reference allele in the same order."""
    for j,g in a.groupby('type',sort=True):
        b = Blocks(g)
        rows.append(dict(panel=tag,ref=j[0],alt=j[2],n=len(g),blocks=b.size,
                         pred=g.tied.mean(),observed=g.y.mean(),depth=g.n.median(),
                         **summary(b.corr(g.tied,g.y,g.w),'wr')))
