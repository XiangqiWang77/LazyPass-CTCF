"""Compare the original count probes and nested one-strand-class controls.

Use the A/C-reference orientation as the representative of each complementary
pair. The same channel permutation for every example in the paired class, and
isotropic ridge penalties, make training the other six heads redundant.
"""
from __future__ import annotations

import argparse
import json
import time
import numpy as np
from scipy.special import expit

from lazypass.constants import RC_SNV_IDX, SNV_CLASSES, SNV_TO_IDX
from lazypass.solver import (LazyPassModel, beta_binomial_depth_weights,
                            beta_binomial_logpmf, smoothed_log_ratio)
from .inputs import CACHE, OUT, panel, fingerprint, count_inputs, read_gpu
from .fixed import cor


def flip(z,block=512):
    return z.reshape(len(z),-1,block)[:,:,::-1].reshape(z.shape)


def canonical(z,s,block=512):
    rev = s>=6
    assert np.array_equal(RC_SNV_IDX,np.arange(11,-1,-1))
    x = z.copy()
    x[rev] = flip(z[rev],block)
    return x,np.minimum(s,RC_SNV_IDX[s])


def reverse_class(s):
    return np.array([SNV_TO_IDX[k[::-1]] for k in SNV_CLASSES])[s]


def intercept_ridge(x,s,y,w,cr,ca,rho,grid):
    """Weighted ridge with a free intercept per class, one common slope.

    The diagonal includes w_i/sum_{j: s_j=s_i} w_j for the intercept. This
    implementation is for the tall design used in the shared-slope controls.
    """
    x = np.asarray(x,float)
    ws = np.bincount(s,w)
    if np.any(np.bincount(s)<2):
        raise ValueError('At least two training observations are needed per group')
    mu = np.stack([np.average(x[s==k],axis=0,weights=w[s==k]) for k in range(len(ws))])
    nu = np.bincount(s,w*y)/ws
    h0 = w/ws[s]
    yc = (y-nu[s])*np.sqrt(w)
    a = np.sqrt(w[:,None])*(x-mu[s])
    d,v = np.linalg.eigh(a.T@a)
    q = a@v
    c = q.T@yc
    inv = 1/(np.maximum(d[:,None],0.)+grid)
    e = yc[:,None] - q@(c[:,None]*inv)
    denom = 1.-h0[:,None]-(q*q)@inv
    if np.min(denom)<=1e-9:
        raise ValueError('Use the tall design for the shared model')
    pred = y[:,None]-e/(denom*np.sqrt(w[:,None]))
    crit = -beta_binomial_logpmf(ca[:,None],(cr+ca)[:,None],
                                 expit(pred.clip(-8,8)),rho).mean(0)
    k = crit.argmin()
    b = v@(c*inv[:,k])
    return b,nu-mu@b,grid[k],crit


def fit_conditional(x,s,cr,ca,rho):
    """Common-slope, class-offset ridge without likelihood refinement."""
    w = beta_binomial_depth_weights(cr,ca,rho)
    y = smoothed_log_ratio(cr,ca)
    return intercept_ridge(x,s,y,w,cr,ca,rho,np.logspace(-2,9,55))[:3]


def heads(x,s,tr,cr,ca,rho,iters=3):
    model = LazyPassModel(rho=rho,irls_iters=iters)
    model.fit(x[tr],s[tr],c_ref=cr[tr],c_alt=ca[tr])
    return model.W_[:6],model.b_[:6],np.array([a.lam for a in model.head_diagnostics_.values()])


def score(x,s,params):
    W,b = params[:2]
    if W.ndim==1:
        return x@W+b[s]
    y = np.empty(len(x))
    for k in range(6):
        a = s==k
        y[a] = x[a]@W[k]+b[k]
    return y


def run(d,paired,original_cache=False):
    sig = fingerprint(d)
    if original_cache:
        from lazypass import FEAT_ROOT
        d = d.iloc[:36000].copy()
        def cached(key):
            f = FEAT_ROOT/f'caduceus-ps-131k/entex_CTCF_{key}.npz'
            with np.load(f) as z:
                return np.hstack([z[q] for q in ['L16_center','L16_w5']]).astype(np.float32)
    else:
        def cached(key):
            return read_gpu(key,sig).astype(np.float32)
    start = time.perf_counter()
    cr,ca,rho,y,w = count_inputs(d)
    tr,va = (d.split.eq(k).to_numpy() for k in ('train','val'))
    s0 = d.snv_idx.to_numpy()
    ref = cached('ref')
    x,s = canonical(ref,s0)
    pred,params,info = {},{},{}
    if not paired:
        for name,group in [('shared',np.zeros(len(x),int)), ('offset',s)]:
            p = fit_conditional(x[tr],group[tr],cr[tr],ca[tr],rho)
            pred[name] = score(x,group,p)
            if name=='offset':
                pred['class'] = (np.bincount(s[tr],w[tr]*y[tr])/np.bincount(s[tr],w[tr]))[s]
            params[name+'_W'],params[name+'_b'] = p[:2]
            info[name] = float(p[2])
        for it in (0,3):
            key = 'ref' if it else 'ridge'
            p = heads(x,s,tr,cr,ca,rho,it)
            pred[key] = score(x,s,p)
            params[key+'_W'],params[key+'_b'] = p[:2]
            info[key] = p[2].tolist()
        name = 'single'
    else:
        alt = cached('alt')
        x,s = canonical(np.column_stack([ref,alt-ref]),s0)
        p = heads(x,s,tr,cr,ca,rho)
        pred['paired'] = score(x,s,p)
        params['paired_W'],params['paired_b'] = p[:2]
        info['paired'] = p[2].tolist()
        del x
        # Check how consistently the fitted probes reverse direction on allele swap.
        q = np.load(CACHE/('single'+('_original' if original_cache else '')+'.npz'))
        assert str(q['sig'])==sig
        for key,z,par in [('ref',alt,[q['ref_W'],q['ref_b']]),
                          ('paired',np.column_stack([alt,ref-alt]),p)]:
            rev,sc = canonical(z,reverse_class(s0))
            pred[key+'_swap'] = score(rev,sc,par)
            del rev
        name = 'paired'
    if original_cache:
        name += '_original'
    for key,v in pred.items():
        print(name,key,'validation r',cor(y[va],v[va],w[va]),flush=True)
    print(name,info,'time',round(time.perf_counter()-start,3),flush=True)
    np.savez(CACHE/f'{name}.npz',sig=sig,**params,**pred)
    (CACHE/f'{name}_penalty.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--original-cache',action='store_true')
    p.add_argument('--paired',action='store_true')
    a = p.parse_args()
    run(panel(),a.paired,a.original_cache)
