"""Independently tune the count-likelihood comparators on the same validation grid."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from lazypass.readout import PENALTIES, targets, canonical, ridge_path, predict_path
from lazypass.solver import beta_binomial_logpmf, refine_head_irls_betabinom
from .fit import CACHE, dataset, corr, sign_inputs
from .metrics import dump, Blocks, summary


def run():
    d,features=dataset()
    with np.load(CACHE/'extended.npz') as z:
        assert str(z['signature'])==sign_inputs(d)
        rho=float(z['rho'])
        primary=z['tied']
        inherited=z['tied_steps']
    x,c=canonical(features('ref'),d.snv_idx.to_numpy())
    r,a=d.c_ref.to_numpy(float),d.c_alt.to_numpy(float)
    y,w=targets(r,a,rho)
    tr,va,te=[d.split.isin(tag).to_numpy() for tag in [('train',),('val',),('test','reserve')]]
    beta,b=ridge_path(x[tr],c[tr],y[tr],w[tr])
    paths=[]
    best={}
    for i,lam in enumerate(PENALTIES):
        h,k=beta[...,i].copy(),b[...,i].copy()
        counts=np.zeros(6,int)
        previous=0
        for iterations in (0,3,12):
            if iterations:
                for j in range(6):
                    t=tr&(c==j)
                    h[j],k[j],n=refine_head_irls_betabinom(
                        x[t],r[t],a[t],rho,h[j],k[j],lam/4,n_iters=iterations-previous)
                    counts[j]+=n
            previous=iterations
            p=predict_path(x[va],c[va],h,k)
            mse=np.average((y[va]-p)**2,weights=w[va])
            nll=-np.mean(beta_binomial_logpmf(a[va],r[va]+a[va],expit(p),rho))
            paths.append(dict(updates=iterations,penalty=lam,attempted_min=counts.min(),
                         attempted_max=counts.max(),mse=mse,nll=nll,wr=corr(y[va],p,w[va])))
            if lam==100 and iterations in (0,3):
                np.testing.assert_allclose(p,(primary if iterations==0 else inherited)[va],atol=2e-6)
            for criterion,risk in [('mse',mse),('nll',nll)]:
                key=iterations,criterion
                if key not in best or risk<best[key][0]:
                    best[key]=risk,lam,h.copy(),k.copy()
            print('path',lam,iterations,mse,nll,flush=True)
    dump(paths,'iteration_paths')
    blocks=Blocks(d[te])
    base=blocks.corr(primary[te],y[te],w[te])
    rows=[]
    for (m,criterion),(v,lam,h,k) in best.items():
        p=predict_path(x[te],c[te],h,k)
        score=blocks.corr(p,y[te],w[te])
        loss=-beta_binomial_logpmf(a[te],a[te]+r[te],expit(p),rho)
        rows.append(dict(updates=m,selection=criterion,penalty=lam,validation=v,
                         **summary(score,'wr'),**summary(base-score,'delta'),
                         mse=np.average((y[te]-p)**2,weights=w[te]),nll=loss.mean()))
        print(rows[-1],flush=True)
    dump(rows,'iterations')


if __name__=='__main__':
    run()
