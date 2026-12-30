"""Five groups of disjoint test chromosomes, with chromosomes 8 and 9 for validation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from lazypass.readout import canonical, targets
from .fit import dataset, CACHE, PS, frozen, select, predict_path, corr
from .metrics import dump, metrics
from .sensitivity import fit


FOLDS = ((10,20,21,22), (1,7,13,19), (2,6,14,18), (3,5,15,17), (4,11,12,16))


def rotations(d,x,c):
    holdout = d.split.eq('val').to_numpy()
    assembled = np.zeros(len(x),bool)
    rows,comparisons,fitdata = [],[],[]
    for i,chrom in enumerate(FOLDS):
        te = d.chrom.isin([f'chr{k}' for k in chrom]).to_numpy()
        assert not np.any(assembled & te) and not np.any(holdout & te)
        assembled |= te
        tr = ~te&~holdout
        cases = d[te].copy().reset_index(drop=True)
        for name in ('offset','reference','separate'):
            y,row = fit(d,x,c,tr,holdout,te,mode=name)
            cases[name]=y
            fitdata.append(dict(fold=i+1,model=name,**row))
        cases['y'],cases['w'] = targets(cases.c_ref,cases.c_alt,row['rho'])
        metrics(rows,comparisons,cases,('offset','reference','separate'),
                dict(fold=i+1,chromosomes='/'.join(map(str,chrom))),key='separate')
        print('fold',i+1,np.round([a['wr'] for a in rows[-3:]],4),flush=True)
    assert np.all(assembled==~holdout)
    dump(rows,'folds')
    dump(comparisons,'fold_contrasts')
    dump(fitdata,'fold_training')


def layers(d):
    train,val,test=[d.split.eq(a).to_numpy() for a in ('train','val','test')]
    rows=[]
    for l in (8,12,16):
        x,c=canonical(frozen(PS,'ref',layer=l),d.snv_idx.to_numpy())
        for name in ('offset','reference','separate'):
            p,row=fit(d,x,c,train,val,test,mode=name)
            rows.append(dict(layer=l,model=name,**row))
    dump(rows,'layers')


if __name__=='__main__':
    data,features = dataset()
    x,c = canonical(features('ref')[:36000],data.snv_idx.to_numpy()[:36000])
    d = data.iloc[:36000].copy()
    rotations(d,x,c)
    layers(d)
