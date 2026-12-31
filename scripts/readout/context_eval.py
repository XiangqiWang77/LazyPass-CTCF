"""Compare frozen readouts and paired predictors with the same genomic block draws."""
from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
from .confirm import ROOT, frame
from .fit import CACHE, sign_inputs
from .metrics import Blocks, metrics, panel, dump, cohort, summary
from .ranking import rank_stats
from .audit import bootstrap_yield
from .context_fit import MODELS
from .controls import annotate
from lazypass.readout import targets

CORE = ['tied','motif','motifs','runs','fixed','additive','with_motif','with_run','context']
PAIRED = ['cnn','deep']
MAIN = ('both','replicate','additional','alleledb')
METHODS = ['tied','motif','fixed','context','cnn','deep','refcnn']


def read_scores(d, name):
    with np.load(ROOT/(name+'.npz')) as f:
        if str(f['signature']) != sign_inputs(d):
            raise ValueError('Row order mismatch for '+name)
        for key in f.files:
            if key!='signature':
                d[key] = f[key]


def refit_scores(d, folder, mode):
    """Only three models were retrained. Preserve seed-specific benchmark identities."""
    key = sign_inputs(d)
    scores = []
    for i in range(5):
        if mode == 'deep':
            with np.load(folder/f'deepallele_{i+1}.npz') as z:
                if str(z['sig'])!=key:
                    raise ValueError('Check neural network row order')
                scores.append(z['ratio'].astype(float))
        else:
            name = mode+str(i+42)
            meta = json.loads((folder/(name+'.json')).read_text())
            if meta['signature'] != key:
                raise ValueError('Check CNN row order')
            scores.append(np.load(folder/(name+'.npy')).astype(float))
    a = np.column_stack(scores)
    if len(a)!=d.split.ne('train').sum() or not np.isfinite(a).all():
        raise ValueError('Predictions do not cover all query variants')
    return a


def make_panel(retrained=()):
    base,rho = panel(False)
    base = base[base.split.isin(['test','reserve','alleledb'])].copy().reset_index(drop=True)
    read_scores(base,'original_scores')
    parts = [base]
    for sub in ['replicate','additional','outside']:
        folder = CACHE if sub=='outside' else ROOT
        d = annotate(pd.read_parquet(folder/(sub+'.parquet')))
        d['split']=sub
        read_scores(d,sub+'_controls')
        read_scores(d,sub+'_scores')
        if sub!='outside' and ('refcnn' in retrained or (ROOT/(sub+'_paired.npz')).exists()):
            read_scores(d,sub+'_paired')
        d['y'],d['w'] = targets(d.c_ref,d.c_alt,rho)
        parts.append(d)
    data = pd.concat(parts,ignore_index=True)
    if retrained:
        raw = frame()
        keep = raw[raw.split!='train'].split.ne('val').to_numpy()
        within = data.split.ne('outside')
        assert sign_inputs(raw[~raw.split.isin(['train','val'])]) == sign_inputs(data[within])
        for model in retrained:
            a = refit_scores(raw,ROOT,model)[keep]
            name = model+'_repeat' if model in PAIRED else model
            data.loc[within,name] = a.mean(axis=1)
            # For the two added sets, use the fresh five fits. Use the original five
            # predictions on the original panels, with the new fits as a replication.
            if model in PAIRED:
                new = data.split.isin(['replicate','additional'])
                data.loc[new,model] = data.loc[new,name]
    add_means(data)
    return data


MEANS = {'neural_pair': ('cnn','deep'), 'fixed_cnn': ('fixed','cnn'),
         'plus_cnn': ('context','cnn'), 'plus_deep': ('context','deep'),
         'fixed_deep': ('fixed','deep')}


def add_means(data):
    """Reuse the same unit weights in the primary and expanded comparisons."""
    for name,(a,b) in MEANS.items():
        data[name] = .5*(data[a]+data[b])


def moments(d,models,tag):
    for ref,sub in d.groupby('pair',sort=True):
        y,w = sub.y.to_numpy(),sub.w.to_numpy()
        for model in models:
            z = sub[model].to_numpy()
            yield dict(panel=tag,pair=ref,model=model,sum_n=len(sub),sum_w=w.sum(),
                       sum_y=w@y,sum_yy=(w*y)@y,sum_z=w@z,sum_zz=(w*z)@z,sum_yz=(w*y)@z)


def network_rows(model,stage,d,arr,panel):
    """Keep the means of five correlations separate from the five-score ensemble."""
    b=Blocks(d)
    y,w=d.y.to_numpy(),d.w.to_numpy()
    labels=list(range(1,6) if model=='deep' else range(42,47))
    assert arr.shape==(len(y),5)
    s=np.column_stack([d.context,arr,arr.mean(1)])
    r=b.corr(s,y,w)
    loss=b.total((s-y[:,None])**2*w[:,None])/b.total(w)[:,None]
    for label,x,l in zip([*labels,'ensemble','mean'],
                         [*r[:,1:].T,r[:,1:6].mean(1)],[*loss[:,1:].T,loss[:,1:6].mean(1)]):
        yield dict(panel=panel,stage=stage,model=model,fit=label,n=len(d),
                   **summary(x,'wr'),**summary(l,'mse'),**summary(r[:,0]-x,'gap'),
                   **summary(loss[:,0]-l,'loss_delta'))


def delivery(d,models,tag,rows):
    b = Blocks(d)
    hit = d.y.to_numpy()<=-2
    base = bootstrap_yield(b,d.context,hit)
    for model in models:
        precision = bootstrap_yield(b,d[model],hit)
        for info in rank_stats(d[model],hit,d.y.to_numpy()>=2):
            if info['fraction'] == .01:
                np.testing.assert_allclose(info['precision'], precision[0],atol=1e-12)
                info.update(precision_se=precision[1:].std(ddof=1), **summary(base-precision,'difference'))
            rows.append(dict(panel=tag,model=model,**info))


def evaluate(retrained=()):
    full = make_panel(retrained)
    result,pairs,sums,rank,groups,diffs,by_change = [],[],[],[],[],[],[]
    for name in (*MAIN,'outside','test','reserve'):
        d = cohort(full,name)
        models = [m for m in [*CORE,'paired','tract','refcnn','cnn','deep','cnn_repeat','deep_repeat',
                               *MEANS] if m in d and d[m].notna().all()]
        r = metrics(result,pairs,d,models,dict(panel=name),key='context')
        print(name, len(d), {k:round(float(r[0,i]),5) for i,k in enumerate(models)},flush=True)
        sums.extend(moments(d,models,name))
        if name not in MAIN and name!='outside':
            continue
        tested = [m for m in models if m in METHODS+['motifs','runs','paired',*MEANS]]
        if name in MAIN:
            delivery(d,tested,name,rank)
        # A threshold analysis by run length separates the two sources of signal.
        for category,subset in [('long',d.run_alt>=6),('short',d.run_alt<6),
                                ('small motif',d.motif.abs()<.02),('large motif',d.motif.abs()>=.4)]:
            metrics(groups,diffs,d[subset],tested,dict(panel=name,category=category),key='context')
        if name=='outside':
            continue
        for change,q in d.groupby('type',sort=True):
            b=Blocks(q)
            for m in ('context','fixed','tied','motif'):
                by_change.append(dict(panel=name,substitution=change,model=m,n=len(q),
                                      **summary(b.corr(q[m],q.y,q.w),'wr')))
    dest = 'context_' if 'refcnn' in retrained and len(retrained)==3 else 'interim_'
    for items,key in [(result,'accuracy'), (pairs,'differences'), (sums,'moments'), (rank,'ranking'),
                      (groups,'strata'), (diffs,'contrasts'), (by_change,'changes')]:
        if dest=='interim_':
            pd.DataFrame(items).to_csv(ROOT/(dest+key+'.csv'),index=False)
        else:
            dump(items,dest+key)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('ridge','paired','all'),default='all')
    requested = dict(ridge=(),paired=PAIRED,all=PAIRED+['refcnn'])
    evaluate(requested[p.parse_args().stage])
