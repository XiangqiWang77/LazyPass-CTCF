"""Additional within-locus and between-donor checks in the same CTCF assay."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.special import expit
from lazypass.affinity import encode,fit_response
from lazypass.solver import (estimate_beta_binomial_rho,smoothed_log_ratio,
                             beta_binomial_depth_weights)
from .inputs import CACHE,OUT,matrices,panel,fingerprint,read_motif,count_inputs
from .fixed import cor,inputs
from .bootstrap import Blocks,interval
from .refit import sufficient,contrast,optimize
from .study import assemble
from .metrics import dump


def individual(d):
    """Pool the remaining donors for training and hold out specified donor plus chromosomes."""
    prior = matrices()['H11']
    x,alt = encode(d.seq_ref.to_list()), encode(d.alt.to_list()).ravel()
    r,a = inputs(read_motif('H11',fingerprint(panel())),100)
    r,a = r[:len(d)],a[:len(d)]
    rows = []
    test = d.split.isin(['test','reserve']).to_numpy()
    for j in range(1,5):
        cr = d[f'ref{j}'].to_numpy()
        ca = d[f'alt{j}'].to_numpy()
        nr,na = d.c_ref.to_numpy()-cr,d.c_alt.to_numpy()-ca
        tr = d.split.eq('train').to_numpy()&(nr+na>=10)
        te = test&(cr+ca>=10)
        rho = estimate_beta_binomial_rho(nr[tr],na[tr])
        base = fit_response(r[tr],a[tr],nr[tr],na[tr],rho,ceiling=True)
        init = np.r_[base,np.zeros(prior.size)]
        for penalty in (100.,10.):
            init,_,_ = optimize(prior,penalty,x[tr],alt[tr],nr[tr],na[tr],rho,100,True,init)
        fit = prior+init[3:].reshape(prior.shape)
        stats = sufficient(x[te],alt[te],fit)
        q = contrast(init,stats)[0]
        stats[:,2] = 0.
        direct = contrast(init,stats)[0]
        b = Blocks(d.loc[te])
        y = smoothed_log_ratio(cr[te],ca[te])
        w = beta_binomial_depth_weights(cr[te],ca[te],rho)
        u = b.corr(q,y,w)
        v = b.corr(direct,y,w)
        beta = b.linear(np.c_[np.ones(len(q)),direct,q-direct],y,w)[:,2]
        for metric,p in [('wr',u),('local',v),('delta',u-v),('attenuation',beta)]:
            rows.append(dict(donor=j,train=int(tr.sum()),test=int(te.sum()),blocks=b.size,
                         rho=rho,metric=metric,**interval(p)))
        print('Donor',j,tr.sum(),te.sum(),u[0],flush=True)
    dump(rows,'donors')


def matched(d):
    rho = count_inputs(d)[2]
    f = d[d.split.isin(['test','reserve'])].copy()
    al = pd.read_parquet(CACHE/'all_db.parquet').rename(columns={'ref':'reference','c_alt':'ca2',
                                                                'c_ref':'cr2','seq_ref':'seq2'})
    v = f.merge(al[['chrom','pos0','reference','alt','cr2','ca2','seq2']],
                on=['chrom','pos0','reference','alt'],how='inner',validate='one_to_one')
    assert (v.seq_ref==v.seq2).all()
    est = []
    for n in [10,20,50]:
        t = v[(v.ca2+v.cr2>=n)&(v.n>=n)].copy()
        b = Blocks(t)
        a = t.y.to_numpy()
        a2 = smoothed_log_ratio(t.cr2.to_numpy(),t.ca2.to_numpy())
        # Common weights based on lower depth so both correlations use identical locus weights.
        depth = np.minimum(t.n.to_numpy(),t.ca2.to_numpy()+t.cr2.to_numpy())
        w = depth/(1+(depth-1)*rho)
        obs = b.corr(a,a2,w)
        delta = {}
        for name,yy in [('EN-TEx',a),('AlleleDB',a2)]:
            p = b.corr(t[['lp','ref','hybrid']].to_numpy(),yy,w)
            delta[name] = p[:,2]-p[:,0]
            for k,val in zip(['lp','ref','hybrid','gain'],[*p.T,delta[name]]):
                est.append(dict(depth=n,cohort=name,metric=k,n=len(t),**interval(val)))
        for k,val in [('observed',obs),('difference',delta['EN-TEx']-delta['AlleleDB'])]:
            est.append(dict(depth=n,cohort='paired',metric=k,n=len(t),**interval(val)))
    dump(est,'same_sites')


if __name__=='__main__':
    d,rho,c = assemble(False)
    matched(d)
    individual(d[d.split.isin(['train','val','reserve','test'])].reset_index(drop=True))
