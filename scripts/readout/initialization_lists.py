"""Check alternate choice, genomic context and equal-budget selection at each initialization."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lazypass.readout import Readout, canonical, expand, ridge_path
from .alternatives import other_scores
from .audit import bootstrap_yield
from .fit import CACHE, OUT, dataset, sign_inputs
from .lists import flags
from .metrics import Blocks, cohort, dump, panel, summary
from .pretraining import SEEDS
from .ranking import rank_stats


def collect():
    d,features = dataset()
    sig = sign_inputs(d)
    cases,_ = panel(False)
    if sig!=sign_inputs(cases):
        raise ValueError('Input order in the comparison tables')
    train = d.split.eq('train').to_numpy()
    test = d.split.isin(('test','reserve','alleledb')).to_numpy()
    classes = d.snv_idx.to_numpy()
    y,w = cases.y.to_numpy(),cases.w.to_numpy()
    table = pd.read_csv(OUT/'initializations.csv').query("model=='tied'")
    def record(f,head):
        score,observed = other_scores(f[test],classes[test],head)
        return np.column_stack((observed,score.mean(1)))
    scores = [record(features('ref'),Readout.load())]
    for seed in SEEDS:
        grid = table.loc[table.seed==seed,'penalty'].unique()
        if len(grid)!=1:
            raise ValueError('Expected one validation penalty')
        with np.load(CACHE/f'init_{seed}.npz') as z:
            if str(z['signature'])!=sig:
                raise ValueError('Inconsistent random features')
            f = z['x'].astype(np.float32)
        u,c = canonical(f[train],classes[train])
        a,b = ridge_path(u,c,y[train],w[train],grid)
        head = Readout(*expand(a[:,:,0],b[:,0]))
        scores.append(record(f,head))
    out = cases[test].reset_index(drop=True)
    np.testing.assert_allclose(scores[0][:,0],out.tied,atol=1e-10)
    for i,score in enumerate(scores):
        out[f'p{i}'],out[f'm{i}'] = score.T
    return out,table


def evaluate(d, table, name):
    obs,w = d.y.to_numpy(),d.w.to_numpy()
    long = d.run_alt.to_numpy()>=6
    hit = obs<=-2
    k = int(np.ceil(len(d)/100))
    b = Blocks(d)
    x,avg = [d[[prefix+str(i) for i in range(1+len(SEEDS))]].to_numpy() for prefix in ('p','m')]
    scores = b.corr(x,obs,w)
    mean = b.corr(avg,obs,w)
    conditional = {}
    for tag,mask in [('long',long),('short',~long)]:
        conditional[tag] = Blocks(d[mask]).corr(x[mask],obs[mask],w[mask])
    rows = []
    pre = flags(x[:,0],k)
    motif = flags(d.motif,k)
    precision = []
    for j,seed in enumerate((0,*SEEDS)):
        if j:
            original = table.loc[(table.panel==name)&(table.seed==seed),'wr'].item()
            np.testing.assert_allclose(scores[0,j],original,atol=1e-9)
        score = x[:,j]
        precision.append(bootstrap_yield(b,score,hit))
        selected = flags(score,k)
        joined = selected|motif
        ap = next(rank_stats(score,hit,obs>=2))['ap']
        rows.append(dict(panel=name,seed=seed,encoder='pretrained' if not j else 'initialized',
                         n=len(d),k=k,wr=scores[0,j],three=mean[0,j],
                         long_wr=conditional['long'][0,j],short_wr=conditional['short'][0,j],
                         cases=(selected&hit).sum(),long_cases=(selected&hit&long).sum(),
                         short_cases=(selected&hit&~long).sum(),ap=ap,
                         shared=(selected&pre).sum(),shared_events=(selected&hit&pre).sum(),
                         union_n=joined.sum(),union_hits=(joined&hit).sum()))
    changes = []
    for key,values in [('overall',scores),('measured_minus_mean',scores-mean),
                       ('precision',np.column_stack(precision)),*conditional.items()]:
        changes.append(dict(panel=name,metric=key,initialized=values[0,1:].mean(),
                            seed_sd=values[0,1:].std(ddof=1),pretrained=values[0,0],
                            **summary(values[:,0]-values[:,1:].mean(1),'difference')))
    return rows,changes


def main():
    frame,table = collect()
    rows,changes = [],[]
    for tag in ('both','alleledb'):
        records,diff = evaluate(cohort(frame,tag),table,tag)
        rows.extend(records)
        changes.extend(diff)
    dump(rows,'initialization_lists')
    dump(changes,'initialization_contrasts')


if __name__=='__main__':
    main()
