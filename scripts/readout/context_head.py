"""Compare a nonlinear last layer with the closed form on the same CTCF inputs.

Both designs use the 534 measured quantities of equation (3) and the same
six indicators. The training step uses only the fitting and validation rows.
The per-epoch record and model summaries contain no variant-level records.
"""
from __future__ import annotations

import argparse
import copy
import numpy as np
import pandas as pd

from lazypass.readout import targets
from .fit import CACHE, counts, sign_inputs
from .confirm import ROOT, expanded_frame
from .metrics import metrics, dump
from .controls import annotate
from .context_fit import KEYS, profiles, common, combine, normalized, design, fit_one

SEEDS = tuple(range(42, 47))
EPOCHS = 50
SIZES = {'primary': 28398, 'expanded': 64349}
SCALES = ('original', 'standardized')


def matrix(h, norm):
    """Transform a panel using the training means and standard deviations."""
    mean, scale, center = norm
    q = (h['terms']-mean) / scale
    z = design('context', q, h['x']-center, h['gates'])
    return np.column_stack([np.eye(6)[h['group']], z])


def rescale(z, training, mode):
    """Keep the six dummy variables unchanged in both scaling conditions."""
    if mode not in SCALES:
        raise ValueError('Unknown feature scaling')
    center = np.zeros(z.shape[1])
    scale = np.ones(z.shape[1])
    if mode == 'standardized':
        q = z[training, 6:]
        center[6:] = q.mean(axis=0)
        scale[6:] = q.std(axis=0)
        scale[scale == 0] = 1.
    return center, scale


def network():
    from torch import nn
    return nn.Sequential(nn.Linear(540,64), nn.GELU(), nn.Dropout(.2), nn.Linear(64,1))


def learn(inputs, y, weights, tr, va, seed):
    """Train a fully connected comparator for 50 epochs and keep the validation minimum."""
    import torch
    torch.manual_seed(seed)
    f = torch.as_tensor(inputs,dtype=torch.float32)
    x, v = f[tr], f[va]
    labels = torch.tensor(y[tr],dtype=torch.float32)
    w = torch.tensor(weights[tr]/weights[tr].mean(),dtype=torch.float32)
    net = network()
    opt = torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-3)
    curve = []
    best = np.inf
    for epoch in range(1,EPOCHS+1):
        net.train()
        for idx in torch.randperm(len(x)).split(256):
            opt.zero_grad(set_to_none=True)
            error = net(x[idx]).flatten() - labels[idx]
            loss = torch.mean(w[idx]*error.square())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(v).flatten().numpy().astype(float)
        mse = np.average((pred-y[va])**2,weights=weights[va])
        if mse < best:
            best, selected = mse, epoch
            state = copy.deepcopy(net.state_dict())
            kept = pred
        curve.append(dict(seed=seed,epoch=epoch,val_mse=mse))
    for r in curve:
        r['best_epoch'] = int(r['epoch']==selected)
    print(seed,selected,round(float(best),6),flush=True)
    return curve, kept, state


def train(size):
    import torch
    from .context_checks import dispersion
    d,h = common(('train','val'))
    if size=='expanded':
        e = pd.read_parquet(CACHE/'extra.parquet')
        with np.load(CACHE/'extra_feats.npz') as p:
            assert str(p['signature'])==sign_inputs(e)
            extra = combine(e,p['x'].astype(np.float32),profiles())
        h = {k:np.concatenate([h[k],extra[k]]) for k in KEYS}
        e['split'] = 'train'
        d = pd.concat([d,e],ignore_index=True)
    tr,va = (d.split.eq(t).to_numpy(copy=True) for t in ('train','val'))
    assert (tr|va).all() and tr.sum()==SIZES[size] and va.sum()==3182
    rho = dispersion(d,tr)
    y,w = targets(d.c_ref,d.c_alt,rho)
    norm = normalized(h,tr)[2]
    z = matrix(h,norm)
    assert z.shape==(len(d),540)
    slopes,offsets,penalty,*_ = fit_one(z[:,6:],y,w,h['group'],tr,va)
    coef = np.r_[offsets,slopes]
    history, fits, candidates = [],[],[]
    for mode in SCALES:
        print(size,mode,flush=True)
        offset,scale = rescale(z,tr,mode)
        x = (z-offset)/scale
        states, predictions = [],[]
        for seed in SEEDS:
            curve,pred,state = learn(x,y,w,tr,va,seed)
            history.extend(dict(size=size,scaling=mode,**r) for r in curve)
            states.append(state)
            predictions.append(pred)
        p = np.mean(predictions,axis=0)
        fits.append(dict(size=size,ntrain=int(tr.sum()),nval=int(va.sum()),rho=rho,
                         scaling=mode,parameters=sum(v.numel() for v in states[0].values()),
                         val_mse=np.average((p-y[va])**2,weights=w[va])))
        candidates.append((offset,scale,states,p))
    winner = int(np.argmin([r['val_mse'] for r in fits]))
    for i,r in enumerate(fits):
        r['selected'] = int(i==winner)
    offset,scale,states,p = candidates[winner]
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.save(states,ROOT/f'nonlinear_{size}.pt')
    np.savez(ROOT/f'nonlinear_{size}.npz',mean=norm[0],scale=norm[1],center=norm[2],
             coef=coef,rho=rho,offset=offset,sd=scale,penalty=penalty)
    # Check expression of the nonlinear fits and their mean on held-out validation inputs.
    test = neural_scores(size,(z[va]-offset)/scale)
    np.testing.assert_allclose(test.mean(axis=1),p,atol=2e-6,rtol=1e-5)
    print('Selected',fits[winner],flush=True)
    return history,fits


def neural_scores(size,z):
    import torch
    x = torch.as_tensor(z,dtype=torch.float32)
    saved = torch.load(ROOT/f'nonlinear_{size}.pt',weights_only=True,map_location='cpu')
    assert len(saved)==len(SEEDS)
    net = network()
    net.eval()
    predictions = []
    with torch.no_grad():
        for state in saved:
            net.load_state_dict(state)
            predictions.append(net(x).flatten().numpy().astype(float))
    return np.column_stack(predictions)


def fit():
    paths, comparisons = [],[]
    for size in SIZES:
        history,fits = train(size)
        paths.extend(history)
        comparisons.extend(fits)
    dump(paths,'context_head_path')
    dump(comparisons,'context_head_fit')


def evaluate():
    from .context_eval import moments, delivery
    from .context_biology import recurrence_rows
    from .context_direction import tail_rows
    scores, changes, sums = [],[],[]
    ranking, tails, recurrence = [],[],[]
    for name in ('original','replicate','additional'):
        if name=='original':
            d = counts()
            d = d[d.split.isin(['test','reserve','alleledb'])].reset_index(drop=True)
            panels = ('both','alleledb','expanded')
        else:
            d = pd.read_parquet(ROOT/f'{name}.parquet')
            panels = (name,)
        with np.load(ROOT/f'{name}_basis.npz') as b, np.load(ROOT/f'{name}_scores.npz') as p:
            assert str(b['signature'])==str(p['signature'])==sign_inputs(d)
            h = {k:b[k] for k in KEYS}
            saved = p['context']
        for panel in panels:
            size = 'expanded' if panel=='expanded' else 'primary'
            splits = ['test','reserve'] if panel in ('both','expanded') else [panel]
            keep = d.split.isin(splits).to_numpy()
            g = annotate(d[keep].copy().reset_index(drop=True))
            if size=='expanded':
                with np.load(ROOT/'expanded'/'scores.npz') as a:
                    expanded = expanded_frame()
                    assert str(a['signature'])==sign_inputs(expanded)
                    assert sign_inputs(g)==sign_inputs(expanded[expanded.split.isin(splits)])
                    check = a['context']
            else:
                check = saved[keep]
            with np.load(ROOT/f'nonlinear_{size}.npz') as q:
                g['y'],g['w'] = targets(g.c_ref,g.c_alt,float(q['rho']))
                z = matrix({k:v[keep] for k,v in h.items()},(q['mean'],q['scale'],q['center']))
                g['context'] = z @ q['coef']
                np.testing.assert_allclose(g.context,check,atol=2e-8,rtol=0.)
                predictions = neural_scores(size,(z-q['offset'])/q['sd'])
            models = ['context','nonlinear']
            g['nonlinear'] = predictions.mean(axis=1)
            for seed,a in zip(SEEDS,predictions.T):
                models.append(f'nonlinear{seed}')
                g[models[-1]] = a
            metrics(scores,changes,g,models,dict(panel=panel),key='context')
            sums.extend(moments(g,models,panel))
            if panel!='expanded':
                delivery(g,['nonlinear'],panel,ranking)
                tails.extend(tail_rows(g,panel,['nonlinear']))
            if panel=='both':
                recurrence.extend(recurrence_rows(g,['nonlinear']))
            print(panel,len(g),flush=True)
    dump(scores,'context_head_scores')
    dump(changes,'context_head_changes')
    dump(sums,'context_head_moments')
    dump(ranking,'context_head_ranking')
    dump(tails,'context_head_tails')
    dump(recurrence,'context_head_recurrence')


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('steps',nargs='+',choices=['fit','evaluate'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for step in args.steps:
        {'fit':fit,'evaluate':evaluate}[step]()


if __name__=='__main__':
    main()
