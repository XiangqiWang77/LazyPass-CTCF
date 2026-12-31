"""Learn the CTCF-conditioned linear layer on frozen reference states.

The training path reads only the training and validation rows. All test sets
share one serialized fit. Evaluation reads the original models from disk.
"""
from __future__ import annotations
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from lazypass.context import (CTContext, FILE, N_MOTIF, N_FIXED, PROFILES,
                              RADIUS, codes, motif_change, multipliers,
                              run_terms, window_state)
from lazypass.affinity import encode, summarize_sites
from lazypass.readout import PENALTIES, Readout, targets, _centered_path
from lazypass.solver import estimate_beta_binomial_rho
from scripts.ctcf.inputs import CACHE as OLD, fingerprint, panel as original
from .fit import CACHE, OUT, counts, dataset, sign_inputs, corr
from .controls import annotate
from .metrics import dump
from .confirm import ROOT

MODELS = ('constant','motifs','runs','fixed','additive','with_motif','with_run','context')
KEYS = ('terms','gates','x','group')


def profiles():
    result = {}
    for k in PROFILES:
        with np.load(OLD/f'motif_{k}.npz') as a:
            result[k] = a['m'].copy()
    return result


def descriptors(d, matrices, source=None):
    """Reference/alternate features using an independent per-SNV implementation."""
    parts = []
    if source is None:
        seq, alt = encode(d.seq_ref.to_list()), codes(''.join(d.alt))
    for k in PROFILES:
        if source is None:
            q = summarize_sites(seq,alt,matrices[k],255,radii=(RADIUS,))
        else:
            sig,idx = source
            with np.load(OLD/f'motif_{k}.npz') as f:
                if str(f['sig']) != sig or not np.array_equal(f['m'],matrices[k]):
                    raise ValueError('Check the motif cache')
                q = {key:f[key][idx] for key in ('r','a',f'f{RADIUS}')}
        ref, new = [np.logaddexp(q[tag],q[f'f{RADIUS}']) for tag in ('r','a')]
        parts.append(motif_change(k,ref,new))
    ht = d.run_alt.to_numpy()
    parts.append(run_terms(ht,d.run_ref.to_numpy(),codes(''.join(d.alt)),codes(''.join(d.ref))))
    terms = np.column_stack(parts)
    return terms, multipliers(terms,ht)


def combine(d,x,matrices,source=None):
    d = annotate(d.copy().reset_index(drop=True))
    v,g = descriptors(d,matrices,source)
    c = d.snv_idx.to_numpy(dtype=np.int64)
    return dict(terms=v, gates=g, x=window_state(x), group=np.minimum(c,11-c))


def common(subset):
    d,f = dataset()
    idx = np.flatnonzero(d.split.isin(subset))
    data = d.iloc[idx].reset_index(drop=True)
    return data,combine(data,f('ref')[idx],profiles(),(fingerprint(original()),idx))


def normalized(h,train):
    v,x = h['terms'],h['x']
    mean = v[train].mean(axis=0)
    scale = v[train].std(axis=0)
    scale[scale==0] = 1.
    center = x[train].mean(axis=0)
    return (v-mean)/scale,x-center,(mean,scale,center)


def design(model,features,state,gates):
    if model == 'constant':
        return np.ones((len(features),1))
    if model == 'motifs':
        return features[:,:N_MOTIF]
    if model == 'runs':
        return features[:,N_MOTIF:]
    if model == 'fixed':
        return features
    if model == 'additive':
        return np.column_stack([features,state])
    if model in ('with_motif','with_run','context'):
        js = {'with_motif':[0], 'with_run':[1], 'context':[0,1]}[model]
        return np.column_stack([features] + [state*gates[:,j,None] for j in js])
    raise ValueError(model)


def fit_one(x,y,w,g,train,val,penalties=PENALTIES):
    gid,a,b = _centered_path(x[train],y[train],w[train],g[train],penalties)
    if not np.array_equal(gid,np.arange(6)):
        raise ValueError('All six change pairs must be present in training')
    z = x[val]@a + b[g[val]]
    risk = np.average((y[val,None]-z)**2,axis=0,weights=w[val])
    j = int(risk.argmin())
    wr = np.array([corr(p,y[val],w[val]) for p in z.T])
    return a[:,j],b[:,j],float(penalties[j]),risk,wr


def train_all(d,h,rho,models=MODELS):
    train,val = [d.split.eq(key).to_numpy() for key in ('train','val')]
    assert train.sum()==28398 and val.sum()==3182
    y,w = targets(d.c_ref,d.c_alt,rho)
    v,x,norm = normalized(h,train)
    data = dict(mean=norm[0],scale=norm[1],center=norm[2],rho=rho,signature=sign_inputs(d))
    results = []
    for name in models:
        z = design(name,v,x,h['gates'])
        a,b,penalty,risk,wr = fit_one(z,y,w,h['group'],train,val)
        data[name+'_w'],data[name+'_b'] = a,b
        data[name+'_lambda'] = penalty
        print(name,z.shape[1],penalty,'validation wr %.5f MSE %.6f'%(wr[risk.argmin()],risk.min()),flush=True)
        for p,m,r in zip(PENALTIES,risk,wr):
            results.append(dict(model=name,width=z.shape[1],penalty=p,mse=m,wr=r,selected=int(p==penalty)))
    return data,results


def fit():
    ROOT.mkdir(exist_ok=True,parents=True)
    d,h = common(('train','val'))
    train=d.split.eq('train').to_numpy()
    rho=estimate_beta_binomial_rho(d.c_ref.to_numpy()[train],d.c_alt.to_numpy()[train])
    data,results = train_all(d,h,rho)
    dump(results,'context_validation')
    np.savez(ROOT/'fit.npz',**data)
    head = CTContext(data['context_b'],data['context_w'],data['mean'],data['scale'],data['center'],profiles())
    head.export(FILE,rho,data['context_lambda'])
    scores = predictions(h,load_parameters())['context']
    check = CTContext.load().evaluate(h['x'],h['terms'],h['gates'],h['group'])
    np.testing.assert_allclose(scores,check,atol=1e-11,rtol=0)
    # Second route to the optimum, with explicit class intercepts.
    v,x,_ = normalized(h,train)
    z = design('context',v,x,h['gates'])
    A = np.column_stack([np.eye(6)[h['group']],z])
    y,w = targets(d.c_ref,d.c_alt,rho)
    T = A[train].T*w[train]
    G = T@A[train]
    G[np.diag_indices_from(G)] += np.r_[np.zeros(6),np.full(z.shape[1],data['context_lambda'])]
    t = T@y[train]
    beta = solve(G,t,assume_a='pos')
    saved = np.r_[head.bias,head.weight]
    delta = float(np.max(abs(A@beta-scores)))
    assert delta < 1e-7
    dump([dict(n=len(A),n_fit=int(train.sum()),parameters=len(saved),
               coefficient_error=np.linalg.norm(beta-saved)/np.linalg.norm(beta),
               residual=np.linalg.norm(G@saved-t)/np.linalg.norm(t),score_error=delta)],
          'context_equations')


def load_parameters():
    with np.load(ROOT/'fit.npz') as f:
        return dict(f)


def predictions(h,params):
    x,v = h['x']-params['center'],(h['terms']-params['mean'])/params['scale']
    pred={}
    for name in MODELS:
        z = design(name,v,x,h['gates'])
        pred[name]= z@params[name+'_w'] + params[name+'_b'][h['group']]
    return pred


def package(panel, d, h):
    data = load_parameters()
    y,w = targets(d.c_ref,d.c_alt,float(data['rho']))
    p = predictions(h,data)
    # The public routine and the matrix fitted above must produce the same scores.
    expected = CTContext.load().evaluate(h['x'],h['terms'],h['gates'],h['group'])
    np.testing.assert_allclose(expected,p['context'],atol=1e-11,rtol=0)
    for tag in (['test','reserve','both','alleledb'] if panel=='original' else [panel]):
        m = d.split.isin(['test','reserve'] if tag=='both' else [tag]).to_numpy()
        print(tag,sum(m),{k:round(corr(y[m],pr[m],w[m]),6) for k,pr in p.items()},flush=True)
    np.savez(ROOT/(panel+'_scores.npz'),signature=sign_inputs(d),**p)
    np.savez(ROOT/(panel+'_basis.npz'),signature=sign_inputs(d),**h)


def others(panel):
    from .confirm import independent
    from .budget import motif_score
    if panel=='replicate':
        a = counts()
        d = pd.read_parquet(CACHE/'extra.parquet')
        subset = independent(a[a.split.isin(['train','val'])],d)
        file = CACHE/'extra_feats.npz'
    elif panel=='additional':
        d = pd.read_parquet(ROOT/'additional.parquet')
        subset = np.ones(len(d),bool)
        file = ROOT/'additional.npz'
    elif panel=='outside':
        d = pd.read_parquet(CACHE/'outside.parquet')
        subset = np.ones(len(d),bool)
        file = CACHE/'outside_feats.npz'
    else:
        raise ValueError(panel)
    with np.load(file) as z:
        assert str(z['signature'])==sign_inputs(d)
        x = z['x'][subset].astype(float)
    d = d[subset].copy().reset_index(drop=True)
    d['split'] = panel
    if panel != 'outside':
        assert sign_inputs(d) == sign_inputs(pd.read_parquet(ROOT/(panel+'.parquet')))
    package(panel,d,combine(d,x,profiles()))
    np.savez(ROOT/(panel+'_controls.npz'), signature=sign_inputs(d),
             tied=Readout.load().predict(x,d.snv_idx.to_numpy()), motif=motif_score(d))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('steps',nargs='+',choices=['fit','original','replicate','additional','outside'])
    for step in parser.parse_args().steps:
        if step == 'fit':
            fit()
        elif step == 'original':
            package(step,*common(('test','reserve','alleledb')))
        else:
            others(step)


if __name__ == '__main__':
    main()
