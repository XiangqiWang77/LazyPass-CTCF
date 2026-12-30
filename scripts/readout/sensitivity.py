"""Train on different numbers of variants, donors, and an independent count study."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from lazypass.readout import targets, canonical, predict_path
from lazypass.solver import estimate_beta_binomial_rho
from .fit import select, dataset, CACHE, sign_inputs, corr, OUT


def fit(d,x,c,tr,va,te,ref='c_ref',alt='c_alt',mode='separate'):
    r,a = d[ref].to_numpy(),d[alt].to_numpy()
    rho = estimate_beta_binomial_rho(r[tr],a[tr])
    y,w = targets(r,a,rho)
    beta,b,lam,risk,sec = select(x,c,y,w,tr,va,mode)
    z = predict_path(x[te],c[te],beta,b)
    return z,dict(ntrain=tr.sum(),nval=va.sum(),ntest=te.sum(),rho=rho,penalty=lam,
                  val_mse=risk.min(),wr=corr(y[te],z,w[te]),seconds=sec)


def donors(d,x,c):
    rows=[]
    original=d.split.eq('train').to_numpy()
    val=d.split.eq('val').to_numpy()
    test=d.split.isin(['test','reserve']).to_numpy()
    out={}
    for i in range(1,5):
        # For each SNV compare counts from the target donor with pooled counts from the others.
        e = d[['chrom','pos0','split','seq_ref','alt','c_ref','c_alt']].copy()
        for allele in ['ref','alt']:
            u = d[allele+str(i)].fillna(0)
            e['c_'+allele] = np.where(test,u,d['c_'+allele]-u)
        use = (e.c_ref+e.c_alt>=10).to_numpy() & (original|val|test)
        q = e[use].reset_index(drop=True)
        for mode in ('offset','separate'):
            z,row = fit(q,x[use],c[use],original[use],val[use],test[use],mode=mode)
            rows.append(dict(rotation=i,model=mode,**row))
            out[f'i{i}']=np.flatnonzero(use&test)
            out[f'{mode}{i}']=z
            print('donor',i,mode,row,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'donors.csv',index=False,float_format='%.12g')
    np.savez(CACHE/'donors.npz',**out)


def external(d,x,c,features):
    """Refit on AlleleDB only, preserving the same chromosome partition."""
    use = d.split.eq('alleledb').to_numpy()
    q = d[use].reset_index(drop=True)
    ref,t = x[use],c[use]
    va = q.chrom.isin(['chr8','chr9']).to_numpy()
    te = q.chrom.isin(['chr10','chr20','chr21','chr22']).to_numpy()
    tr = ~va&~te
    alt = canonical(features('alt')[use], q.snv_idx.to_numpy())[0]
    out = {'index':np.flatnonzero(use)[te]}
    rows = []
    for key in ['offset','reference','separate','paired']:
        z,row = fit(q,ref if key!='paired' else np.column_stack((ref,alt-ref)),t,tr,va,te,
                    mode=key if key!='paired' else 'separate')
        rows.append(dict(model=key,**row))
        out[key]=z
        print('AlleleDB',key,row,flush=True)
    np.savez(CACHE/'external.npz',**out)
    pd.DataFrame(rows).to_csv(OUT/'external_fit.csv',index=False,float_format='%.12g')


def size(d,x,c):
    # Nested random samples of original training chromosomes. Keep held-out sites fixed.
    held=d.split.isin(['test','reserve']).to_numpy()
    va=d.split.eq('val').to_numpy()
    eligible=np.flatnonzero(d.split.eq('train'))
    rows=[]
    out={}
    for seed in (122,334,595,782,919):
        order=np.random.default_rng(seed).permutation(eligible)
        for n in (1000,2500,5000,10000,20000):
            tr = np.zeros(len(d),bool)
            tr[order[:n]]=True
            z,row = fit(d,x,c,tr,va,held)
            out[f's{seed}_n{n}']=z
            rows.append(dict(seed=seed,**row))
            print('size',seed,n,row['wr'],flush=True)
    np.savez(CACHE/'sizes.npz',**out)
    pd.DataFrame(rows).to_csv(OUT/'sizes.csv',index=False,float_format='%.12g')


def all_training(d,x,c):
    e = pd.read_parquet(CACHE/'extra.parquet')
    with np.load(CACHE/'extra_feats.npz') as add:
        assert str(add['signature'])==sign_inputs(e)
        xx,cc = canonical(add['x'].astype(np.float32),e.snv_idx.to_numpy())
    base = d.split.ne('alleledb').to_numpy()
    q = pd.concat([d[base],e],ignore_index=True)
    x,c=np.vstack((x[base],xx)),np.r_[c[base],cc]
    tr,va,te = [q.split.isin(k).to_numpy() for k in [('train','extra'),('val',),('test','reserve')]]
    out={}
    rows=[]
    for mode in ('offset','reference','separate'):
        z,row=fit(q,x,c,tr,va,te,mode=mode)
        rows.append(dict(model=mode,**row))
        out[mode]=z
        print('more',mode,row,flush=True)
    np.savez(CACHE/'more.npz',**out)
    pd.DataFrame(rows).to_csv(OUT/'more.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('checks',nargs='+',choices=('size','extra','donors','external'))
    args=parser.parse_args()
    d,features=dataset()
    x,c=canonical(features('ref'),d.snv_idx.to_numpy())
    for task in args.checks:
        if task=='external':external(d,x,c,features)
        if task=='size':size(d,x,c)
        if task=='donors':donors(d,x,c)
        if task=='extra':all_training(d,x,c)
