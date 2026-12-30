"""Estimate a CTCF readout on EN-TEx training counts and select by validation NLL."""
from __future__ import annotations
import json
import time
import numpy as np
import pandas as pd
from scipy.special import expit
from lazypass.affinity import encode
from scripts.ctcf.decay import placements,predict,learn
from lazypass.solver import beta_binomial_logpmf
from .inputs import CACHE,OUT,panel,matrices,fingerprint,count_inputs
from .fixed import cor


def fit():
    d = panel()
    sig = fingerprint(d)
    seqs,alt = encode(d.seq_ref.tolist()),encode(d.alt.tolist()).ravel()
    tr,va = (d.split.eq(k).to_numpy() for k in ['train','val'])
    cr,ca,rho,y,w = count_inputs(d)
    rows = []
    mats = matrices()
    for key in ['H11','MC','J15','J19']:
        mat = mats[key]
        dest = CACHE/f'context_{key}.npz'
        if not dest.exists():
            t0 = time.perf_counter()
            pieces = placements(seqs[tr],alt[tr],mat,255)
            print('Fitting',key,flush=True)
            init = np.array([-2.,-5. if key=='MC' else -10.,0.,np.log(50.)])
            restricted = learn(pieces,cr[tr],ca[tr],rho,False,init)
            theta = learn(pieces,cr[tr],ca[tr],rho,True,init)
            print('Coefficients',theta,'fitting seconds',time.perf_counter()-t0,flush=True)
            z = predict(seqs,alt,mat,255,theta)
            local = predict(seqs,alt,mat,255,restricted)
            stripped = np.log(np.exp(restricted[0])+local[:,2])-np.log(np.exp(restricted[0])+local[:,1])
            np.savez(dest,theta=theta,restricted=restricted,z=z,local=stripped,sig=sig)
        with np.load(dest) as record:
            assert str(record['sig'])==sig
            for mode,p,coef in [('context',record['z'][:,0],record['theta']),
                                ('focal',record['local'],record['restricted'])]:
                val = p[va]
                rows.append(dict(motif=key,mode=mode,wr=cor(val,y[va],w[va]),
                              nll=-beta_binomial_logpmf(ca[va],ca[va]+cr[va],expit(val),rho).mean(),
                              B=np.exp(coef[0]),tau=coef[1],T=np.exp(coef[2]),ell=np.exp(coef[3])))
                print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'context_validation.csv',index=False)


if __name__=='__main__':
    fit()
