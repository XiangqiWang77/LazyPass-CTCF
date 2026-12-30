"""Nested models of the contribution of unchanged flanking sequence."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.special import expit

from lazypass.neighborhood import components,shift,fit
from lazypass.solver import beta_binomial_logpmf
from .inputs import CACHE,OUT,panel,fingerprint,count_inputs,read_motif
from .fixed import MODELS,cor


def train(d,sig):
    tr,va = [d.split.eq(x).to_numpy() for x in ('train','val')]
    cr,ca,rho,y,w = count_inputs(d)
    rows,params,pred = [],{},{}
    for k in MODELS:
        m = read_motif(k,sig)
        r,a,f = components(m)
        for cap in [False,True]:
            key = k+('_sat' if cap else '_mix')
            theta = fit(r[tr],a[tr],f[tr],cr[tr],ca[tr],rho,cap)
            z = shift(theta,r,a,f,cap)
            theta0 = theta.copy()
            theta0[-4:] = 0
            pred[key] = z
            pred[key+'_removed'] = shift(theta0,r,a,f,cap)
            params[key] = theta.tolist()
            rows.append(dict(motif=k,model=key,wr=cor(z[va],y[va],w[va]),
                             nll=-beta_binomial_logpmf(ca[va],ca[va]+cr[va],expit(z[va]),rho).mean(),
                             scale=theta[0],lb=theta[1],gap=theta[2] if cap else None,
                             **dict(zip(['g25','g50','g100','g200'],theta[-4:]))))
            print(key,np.round(theta,5),'val',np.round(rows[-1]['wr'],6),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'distance_validation.csv',index=False)
    (OUT/'distance_params.json').write_text(json.dumps(params,indent=2)+'\n')
    np.savez(CACHE/'distance.npz',sig=sig,**pred)


if __name__=='__main__':
    d = panel()
    train(d,fingerprint(d))
