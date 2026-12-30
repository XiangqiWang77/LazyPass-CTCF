"""Training-count models and an additional validation of raw scores."""
from __future__ import annotations
import argparse
import json

import numpy as np
import pandas as pd

from lazypass.affinity import encode, fit_response
from lazypass.ctcf import CTCF
from lazypass.solver import estimate_beta_binomial_rho
from .inputs import matrices
from .refit import optimize, sufficient
from .screen_data import BASE, DEST, signature, read_frame


def fit_prior(d):
    en = d[d.cohort.eq('entex') & d.part.eq('fit')]
    x = encode(en.seq_ref.to_list())
    alt = encode(en.alt.to_list()).ravel()
    cr, ca = [en[k].to_numpy(float) for k in ('c_ref', 'c_alt')]
    rho = estimate_beta_binomial_rho(cr, ca)
    m = matrices()['H11']
    r,a,f = sufficient(x, alt, m)[:,:,0].T
    v = fit_response(np.log(r+f), np.log(a+f), cr, ca, rho, ceiling=True)
    init = np.r_[v, np.zeros(m.size)]
    print('New training counts',len(en),'rho',rho,'initial fit',v,flush=True)
    for penalty in [100.,10.]:
        init,n,ll = optimize(m, penalty, x, alt, cr, ca, rho, 100, True, init)
        print('Refit',penalty,n,ll,init[:3],flush=True)
    fitted = m+init[3:].reshape(m.shape)
    return dict(matrix=fitted.tolist(), initial=m.tolist(), fixed=v.tolist(),
                params=init[:3].tolist(), radius=100, rho=float(rho))


def motif(record, fixed=False):
    a,b,h = record['fixed' if fixed else 'params']
    return CTCF(np.asarray(record['initial' if fixed else 'matrix']),a,b,b+h,record['radius'])


def scores(calls, model):
    x = encode(calls.seq_ref.to_list())
    alt = encode(calls.alt.to_list()).ravel()
    r, a, f = np.concatenate([sufficient(x[j:j+512], alt[j:j+512], model.matrix)[:,:,0]
                              for j in range(0,len(x),512)]).T
    return model.signal(a+f)-model.signal(r+f), model.signal(a)-model.signal(r)


def validation(refit=False):
    d = read_frame()
    sig = signature(d)
    path = DEST/'count_prior.json'
    if refit or not path.exists():
        record = fit_prior(d)
        path.write_text(json.dumps(record, indent=2)+'\n')
    record = json.loads(path.read_text())
    v = d[d.cohort.eq('calls')]
    y = v.outcome.to_numpy()
    k = int(np.ceil(.01*len(y)))
    lp, focal = scores(v, motif(record))
    fixed, _ = scores(v, motif(record, True))
    estimates = []
    for j in range(1, 6):
        meta = json.loads((DEST/f'da{j}.json').read_text())
        assert meta['seed']==j and np.argmin(meta['loss'])+1==meta['best_epoch']
        with np.load(BASE/f'da{j}.npz') as data:
            assert str(data['sig'])==sig and data['pred'].shape==(len(v),3)
            estimates.append(data['pred'].astype(float))
    da = np.mean(estimates,axis=0)
    ratio, diff = -da[:,2], da[:,1]-da[:,0]
    models = dict(archive=v.motif_fc.fillna(0).to_numpy(),fixed=fixed,local=focal,lp=lp,
                  ratio=ratio,diff=diff,ratio_plus=(ratio+lp)/2,diff_plus=(diff+lp)/2)
    rows = []
    for name, z in models.items():
        assert len(y)==len(z) and np.isfinite(z).all()
        chosen = np.argsort(-abs(z),kind='stable')[:k]
        rows.append(dict(model=name,n=len(y),selected=k,correct=(y[chosen]*z[chosen]>0).sum()))
    out = pd.DataFrame(rows)
    out.to_csv(DEST/'validation.csv',index=False)
    print(out.to_string(index=False))


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--refit', action='store_true', help='Repeat the two matrix fits')
    validation(args.parse_args().refit)
