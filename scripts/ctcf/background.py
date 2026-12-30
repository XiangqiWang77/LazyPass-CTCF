"""Fixed-matrix cumulative-affinity comparison with scale fixed at one.

Follow the allele probability formula of Li et al. (Genome Biology, 2024).
Fit the background and dispersion using EN-TEx training loci. These models
share our windows and exclusions. They are not reconstructions of that
study's fitted coefficients, experimental preprocessing or data split.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from lazypass.solver import beta_binomial_logpmf
from .fixed import cor, inputs, RADII
from .inputs import CACHE, OUT, panel, fingerprint, read_motif, count_inputs


def fit(frame):
    tr, va = (frame.split.eq(k).to_numpy() for k in ('train','val'))
    cr,ca,rho,y,w = count_inputs(frame)
    n = cr + ca
    sig = fingerprint(frame)
    rows = []
    predictions = {}
    for motif in ['H11','MC']:
        mat = read_motif(motif, sig)
        for radius in RADII:
            r, a = inputs(mat, radius)
            def score(background, keep):
                return np.logaddexp(a[keep], background)-np.logaddexp(r[keep], background)

            def nll(params, keep, common=False):
                lb, lrho = params
                p = expit(score(lb,keep))
                return -beta_binomial_logpmf(ca[keep],n[keep],p,rho if common else np.exp(lrho)).mean()

            runs = [minimize(nll, [start,np.log(rho)],args=(tr,),method='L-BFGS-B',
                       bounds=[(-40.,3.),(-12.,np.log(.35))],jac='3-point',
                       options={'ftol':1e-12,'gtol':1e-8,'maxls':50}) for start in [-18.,-11.,-5.]]
            result = min(runs,key=lambda z:z.fun)
            if not result.success:
                raise RuntimeError(result.message)
            lb,lrho = result.x
            z = score(lb,slice(None))
            name = f'background_{motif}_{radius}'
            rows.append(dict(motif=motif, radius=radius, model=name, logB=lb, rho=np.exp(lrho),
                         train_nll=result.fun, nll=nll(result.x,va),
                         common_nll=nll(result.x,va,True),wr=cor(z[va],y[va],w[va])))
            predictions[name] = z
        print(motif,'complete',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'background.csv',index=False,float_format='%.12g')
    np.savez(CACHE/'background.npz',sig=sig,**predictions)


if __name__ == '__main__':
    fit(panel())
