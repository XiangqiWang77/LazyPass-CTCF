"""Select a ridge penalty on chromosomes 8 and 9 for fixed CTCF features."""
from __future__ import annotations

import argparse
import json
import time
import numpy as np
import pandas as pd
from lazypass import FEAT_ROOT
from lazypass.constants import SNV_CLASSES
from lazypass.readout import (PENALTIES, WEIGHTS, targets, canonical, expand,
                               ridge_path, predict_path, Readout)
from lazypass.solver import estimate_beta_binomial_rho, refine_head_irls_betabinom
from scripts.ctcf.inputs import CACHE as OLD, read_gpu, fingerprint

CACHE = OLD/'readout'
OUT = WEIGHTS.parent
ENCODERS = {'caduceus-ps-131k':16, 'caduceus-ph-131k':16,
            'hyenadna-medium-160k':8, 'nt-v2-500m-ms':29,
            'dnabert2-117m':12, 'evo2-1b-base':25}
PS = next(iter(ENCODERS))


def counts():
    return pd.read_parquet(OLD/'counts.parquet')


def sign_inputs(d):
    return fingerprint(d.rename(columns={'ref':'reference'}))


def frozen(name, allele, layer=None):
    folder = FEAT_ROOT/name
    tag = f'L{layer or ENCODERS[name]}_'
    with np.load(folder/f'entex_CTCF_{allele}.npz') as z:
        if 'signature' in z and str(z['signature'])!=sign_inputs(counts().iloc[:36000]):
            raise ValueError('Feature and count order disagree')
        x = np.concatenate([z[tag+'center'],z[tag+'w5']],axis=1).astype(np.float32)
        if len(x)!=36000 or not np.isfinite(x).all():
            raise ValueError('Invalid common-panel features')
        return x


def dataset():
    """The extended PS feature file also contains unused rows for archive calls."""
    d = counts()
    all_rows = pd.concat([d,pd.read_parquet(OLD/'calls.parquet')],ignore_index=True)
    sig = sign_inputs(all_rows)
    def features(allele):
        return read_gpu(allele,sig)[:len(d)].astype(np.float32)
    return d,features


def corr(y,p,w):
    a,b = [v-np.average(v,weights=w) for v in (y,p)]
    return np.sum(w*a*b)/np.sqrt(np.sum(w*a*a)*np.sum(w*b*b))


def select(x,c,y,w,tr,va,mode='separate',grid=PENALTIES):
    start = time.perf_counter()
    beta,b = ridge_path(x[tr],c[tr],y[tr],w[tr],grid,mode=mode)
    z = predict_path(x[va],c[va],beta,b)
    risk = np.average((y[va,None]-z)**2,weights=w[va],axis=0)
    j = int(risk.argmin())
    seconds = time.perf_counter()-start
    return beta[...,j].copy(),b[...,j].copy(),float(grid[j]),risk,seconds


def refine(beta,b,x,c,tr,cr,ca,rho,penalty):
    # Refinement uses a working curvature with the null variance factor 1/4.
    weight,off = beta.copy(),b.copy()
    for j in range(len(b)):
        use = tr & (c==j)
        weight[j],off[j],_ = refine_head_irls_betabinom(
            x[use],cr[use],ca[use],rho,beta[j],b[j],penalty/4,n_iters=3)
    return weight,off


def run(d,features,backbone,extended):
    c = d.snv_idx.to_numpy(int)
    tr,va = [d.split.eq(k).to_numpy() for k in ('train','val')]
    assert tr.sum()==28398 and va.sum()==3182
    cr,ca = [d[k].to_numpy(dtype=float) for k in ('c_ref','c_alt')]
    rho = estimate_beta_binomial_rho(cr[tr],ca[tr])
    y,w = targets(cr,ca,rho)
    rows, pred, params = [], {}, {}
    rep = 'extended' if extended else backbone
    def record(label,model,prediction,lam,sec=0.,risk=None):
        if not np.isfinite(prediction).all():
            raise ValueError(label)
        pred[label] = prediction
        if model is not None:
            params[label+'_w'], params[label+'_b'] = model
        v = corr(y[va],prediction[va],w[va])
        if risk is not None:
            for a,b in zip(PENALTIES,risk):
                rows.append((label,a,b,float(a==lam),v,sec))
        print(rep,label,lam,'validation',round(v,4),'fit',round(sec,2),'s',flush=True)

    def fit(label,x,mode='separate',tie=False,unit=False,compare=False):
        z,t = canonical(x,c) if tie else (x,c)
        beta,b,lam,risk,sec = select(z,t,y,np.ones_like(w) if unit else w,tr,va,mode)
        pars = expand(beta,b) if tie else (beta,b)
        record(label,pars,predict_path(x,c,*pars),lam,sec,risk)
        if compare:
            tic = time.perf_counter()
            m = refine(beta,b,z,t,tr,cr,ca,rho,lam)
            model = expand(*m) if tie else m
            record(label+'_steps',model,predict_path(x,c,*model),lam,time.perf_counter()-tic)

    ref = features('ref')
    assert len(ref)==len(d)
    record('mean',None,(np.bincount(c[tr],w[tr]*y[tr])/np.bincount(c[tr],w[tr]))[c],0.)
    for mode in ('pooled','offset','reference','separate'):
        fit(mode,ref,mode,compare=extended and mode=='separate')
    if extended:
        fit('tied',ref,tie=True,compare=True)
        fit('tied_offset',ref,'offset',tie=True)
        fit('tied_reference',ref,'reference',tie=True)
        fit('unweighted',ref,tie=True,unit=True)
        fit('center',ref[:,:512],tie=True)
        fit('window',ref[:,512:],tie=True)
    alt = features('alt')
    both = np.column_stack((ref,alt-ref))
    fit('paired',both,tie=extended)
    if extended:
        swapped = np.array([SNV_CLASSES.index(k[::-1]) for k in SNV_CLASSES])[c]
        pred['tied_swap'] = predict_path(alt,swapped,params['tied_w'],params['tied_b'])
        pred['paired_swap'] = predict_path(np.column_stack((alt,ref-alt)),swapped,
                                           params['paired_w'],params['paired_b'])
    CACHE.mkdir(exist_ok=True)
    tag = sign_inputs(d)
    np.savez(CACHE/f'{rep}.npz',**pred,**params,rho=rho,signature=tag)
    pd.DataFrame(rows,columns=['model','penalty','mse','best','val_r','seconds']).to_csv(
        CACHE/f'{rep}.csv',index=False)


def export():
    with np.load(CACHE/'extended.npz') as z:
        q = pd.read_csv(CACHE/'extended.csv').query("model=='tied' & best==1").iloc[0]
        info = dict(encoder=PS,layer=16,radius=5,substitutions=SNV_CLASSES,rho=float(z['rho']),
                    penalty=float(q.penalty),weights=z['tied_w'].tolist(),bias=z['tied_b'].tolist())
    OUT.mkdir(parents=True,exist_ok=True)
    WEIGHTS.write_text(json.dumps(info,separators=(',',':'))+'\n')
    Readout.load()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',choices=['extended',*ENCODERS,'export'])
    for key in parser.parse_args().runs:
        if key=='extended':
            data,f = dataset()
            run(data,f,PS,True)
        elif key=='export':
            export()
        else:
            sub = counts().iloc[:36000].copy()
            run(sub,lambda allele:frozen(key,allele),key,False)


if __name__=='__main__':
    main()
