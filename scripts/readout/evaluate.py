"""Generate model comparisons, conditional analyses and validation paths."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from lazypass.constants import SNV_CLASSES
from .fit import CACHE, OUT, ENCODERS, sign_inputs, counts, targets, dataset
from .metrics import (EVAL, SIMPLE, PROJECT, ALL, Blocks, panel, cohort, summary,
                      dump, metrics, profiles)


def six():
    original = counts().iloc[:36000].copy()
    assert len(original)==36000
    paths,rows,pairs,checks = [],[],[],[]
    models = ('mean','pooled','offset','reference','separate','paired')
    for encoder in ENCODERS:
        with np.load(CACHE/f'{encoder}.npz') as z:
            assert str(z['signature'])==sign_inputs(original)
            d = original.copy()
            d['y'],d['w'] = targets(d.c_ref,d.c_alt,float(z['rho']))
            for m in models:
                d[m] = z[m]
            width = z['separate_w'].shape[-1]
        for tag in ('test','val'):
            sub = cohort(d,tag)
            r = metrics(rows,pairs,sub,models,dict(panel=tag,encoder=encoder,
                        features=width,layer=ENCODERS[encoder]),key='separate')
            print(encoder,tag,r[0].round(3),flush=True)
        paths.append(pd.read_csv(CACHE/f'{encoder}.csv').assign(encoder=encoder))
        # The two Caduceus-PS extractions used distinct batch jobs.
        if encoder=='caduceus-ps-131k':
            with np.load(CACHE/'extended.npz') as z:
                for m in models[:-1]:
                    delta = z[m][:len(original)]-d[m].to_numpy()
                    checks.append(dict(model=m,n=len(delta),mae=abs(delta).mean(),max_error=max(abs(delta))))
    dump(rows,'encoders')
    dump(pairs,'encoder_contrasts')
    dump(checks,'feature_check')
    paths.append(pd.read_csv(CACHE/'extended.csv').assign(encoder='extended'))
    path = pd.concat(paths,ignore_index=True).rename(columns={'val_r':'selected_wr','seconds':'path_s'})
    dump(path,'validation')


def strata(d):
    for key,m in [('unique',d['unique'].eq(True)),('depth10_19',d.n<20),
                  ('depth20_99',d.n.between(20,99)),('depth100',d.n>=100),
                  ('two_alleles',(d.c_ref>0)&(d.c_alt>0)),('central',abs(d.y)<2),
                  ('short_alt',d.run_alt<6),('long_alt',d.run_alt>=6),
                  ('both_short',(d.run_alt<6)&(d.run_ref<6)),
                  ('no_long_gc',~((d.run_alt>=6)&d.to_gc)),('transition',d.transition),
                  ('transversion',~d.transition),('near_zero_motif',abs(d.motif)<.02),
                  ('high_motif',abs(d.motif)>=.4)]:
        yield key,d[m]
    for k,v in d.groupby('pair'):
        yield k,v
    for k,v in d.groupby('chrom'):
        yield k.replace('chr','chromosome_'),v
    new = d[d.split.eq('reserve')]
    if len(new):
        yield 'distant',new[new.d_all>=510]


def primary(with_outside):
    d,rho = panel(with_outside)
    rows,changes,types,info = [],[],[],[]
    rr,cc = [],[]
    for tag in (*ALL,'replicate'):
        if tag=='replicate':
            from .biology import independent
            t = independent(rho,False)
        else:
            t = cohort(d,tag)
        if not len(t):continue
        names = EVAL if tag!='outside' else ('tied','tied_offset','tied_reference',*SIMPLE)
        info.append(dict(panel=tag,n=len(t),blocks=Blocks(t,reps=1).size,
                         chromosomes=t.chrom.nunique(),median_depth=t.n.median(),mean=t.y.mean(),
                         depth20=(t.n>=20).sum(),neg2=(t.y<=-2).sum(),pos2=(t.y>=2).sum(),
                         transitions=t.transition.sum(),distinct=t[['chrom','pos0']].drop_duplicates().shape[0]))
        if tag in ('train','replicate'):continue
        metrics(rows,changes,t,names,dict(panel=tag))
        profiles(t,types,tag)
        if tag=='both':
            print({p['model']:round(p['wr'],4) for p in rows if p['panel']==tag})
        if tag in ('both','alleledb'):
            for group,sub in strata(t):
                if len(sub)<20 or (tag=='alleledb' and group.startswith('chromosome')):continue
                metrics(rr,cc,sub,(*PROJECT,'motif','cnn','deep'),
                        dict(panel=tag,stratum=group))
    dump(rows,'accuracy')
    dump(changes,'comparisons')
    dump(info,'panels')
    dump(types,'substitutions')
    dump(rr,'strata')
    dump(cc,'strata_contrasts')


def sensitivity(more):
    d = counts()
    rows,changes = [],[]
    donors = pd.read_csv(OUT/'donors.csv')
    with np.load(CACHE/'donors.npz') as a:
        for j in range(1,5):
            z = d.iloc[a['i'+str(j)]].copy()
            fit = donors[donors.rotation==j]
            z['y'],z['w'] = targets(z[f'ref{j}'],z[f'alt{j}'],fit.rho.iloc[0])
            for model in ('offset','separate'):
                z[model] = a[model+str(j)]
            metrics(rows,changes,z,('offset','separate'),dict(panel='donor_'+str(j)),key='separate')
            np.testing.assert_allclose([r['wr'] for r in rows[-2:]],fit.wr,atol=1e-9)
    for key in (['external','more'] if more else ['external']):
        fit = pd.read_csv(OUT/('more.csv' if key=='more' else 'external_fit.csv'))
        with np.load(CACHE/f'{key}.npz') as a:
            z = d.iloc[a['index']].copy() if key=='external' else cohort(d,'both')
            z['y'],z['w'] = targets(z.c_ref,z.c_alt,fit.rho.iloc[0])
            for model in fit.model:
                z[model] = a[model]
            metrics(rows,changes,z,list(fit.model),dict(panel=key),key='separate')
            np.testing.assert_allclose([r['wr'] for r in rows[-len(fit):]],fit.wr,atol=1e-9)
    dump(rows,'refits')
    dump(changes,'refit_contrasts')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true',help='interim CPU results without new GPU features')
    p.add_argument('--tasks',nargs='+',choices=['primary','sensitivity','six'],
                   default=['primary','sensitivity','six'])
    args=p.parse_args()
    if 'primary' in args.tasks:primary(not args.partial)
    if 'sensitivity' in args.tasks:sensitivity(not args.partial)
    if 'six' in args.tasks:six()
