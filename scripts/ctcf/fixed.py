"""Fit fixed motif readouts only in training. Score model choices on chr8 and chr9."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.special import expit

from lazypass.affinity import fit_response, response, fit_slope
from lazypass.solver import beta_binomial_logpmf
from .inputs import CACHE, OUT, panel, fingerprint, read_motif, count_inputs

RADII = [0,25,50,100,200]
MODELS = ['J15','J19','MC','H11']


def cor(x,y,w=None):
    xx = x-np.average(x,weights=w)
    yy = y-np.average(y,weights=w)
    w = 1 if w is None else w
    return np.sum(w*xx*yy)/np.sqrt(np.sum(w*xx*xx)*np.sum(w*yy*yy))


def inputs(m,radius):
    if radius==0:
        return m['r'],m['a']
    return tuple(np.logaddexp(m[allele],m[f'f{radius}']) for allele in ['r','a'])


def fit(d,sig):
    tr,va = [d.split.eq(x).to_numpy() for x in ('train','val')]
    cr,ca,rho,y,w = count_inputs(d)
    rows,allpred,parameters = [],{},{}
    def add(k,name,p,theta):
        allpred[name] = p
        parameters[name] = np.asarray(theta).tolist()
        rows.append(dict(motif=k,model=name,wr=cor(p[va],y[va],w[va]),
                         nll=-beta_binomial_logpmf(ca[va],cr[va]+ca[va],expit(p[va]),rho).mean(),
                         scale=theta[0],floor=theta[1] if len(theta)>1 else None,
                         gap=theta[2] if len(theta)>2 else None))
    for k in MODELS:
        m = read_motif(k,sig)
        for radius in RADII:
            r,a = inputs(m,radius)
            for ceiling in (False,True):
                name = f'{k}_{radius}_'+('cap' if ceiling else 'base')
                t = fit_response(r[tr],a[tr],cr[tr],ca[tr],rho,ceiling)
                p = response(t,r,a,ceiling)[0]
                add(k,name,p,t)
        for lab,v in [('shift',m['shift']),('raw',m['a']-m['r'])]:
            t = fit_slope(v[tr],cr[tr],ca[tr],rho)
            add(k,k+'_'+lab,v*t[0],t)
        print(k,'complete',flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(OUT/'validation.csv',index=False)
    print(results.round(5).to_string(index=False),flush=True)
    np.savez(CACHE/'motif_reads.npz',sig=sig,**allpred)
    (OUT/'motif_fits.json').write_text(json.dumps(parameters,indent=2)+'\n')


if __name__=='__main__':
    data = panel()
    fit(data,fingerprint(data))
