"""Assemble fixed predictors and the spatial controls in matching row order."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.special import expit

from .inputs import (CACHE,OUT,panel,read_gpu,fingerprint,count_inputs,
                     read_motif,matrices)
from .fixed import cor
from lazypass.affinity import response,encode,summarize_sites
from lazypass.solver import beta_binomial_logpmf

INDEX = 'H11_100_cap_10'
SEEDS = [42,43,44,45,46]


def load_np(name,sig):
    a = np.load(CACHE/(name+'.npz'))
    if str(a['sig'])!=sig:
        raise ValueError(name+' row mismatch')
    return a


def adjustment(d,sig,fit):
    path = CACHE/'spatial.npz'
    if not path.exists():
        x = encode(d.seq_ref.to_list())
        a = encode(d.alt.to_list()).ravel()
        views = summarize_sites(x,a,fit['matrix'],255)
        np.savez(path,sig=sig,theta=fit['theta'],**views)
    m = load_np('spatial',sig)
    np.testing.assert_array_equal(m['theta'],fit['theta'])
    # Independent full Python alignments vs C likelihood evaluation.
    z = fit['mass']
    np.testing.assert_allclose(np.exp(np.c_[m['r'],m['a'],m['f100']]),z,rtol=1e-10)
    theta = fit['theta'][:3]
    s = {}
    for key,r in [('local',0),('near',100),('d25',25),('d50',50),('d200',200)]:
        f = 0 if r==0 else np.exp(m[f'f{r}'])
        s[key] = response(theta,np.log(z[:,0]+f),np.log(z[:,1]+f),True)[0]
    np.testing.assert_allclose(s['near'],fit['z'],atol=1e-10)
    width = len(fit['matrix'])
    assert width%2==1
    far = np.maximum(np.exp(m['f200'])-z[:,2],0.)*(201-width)/200
    s['far'] = response(theta,np.log(z[:,0]+far),np.log(z[:,1]+far),True)[0]
    s['reduction'] = 1.-np.divide(abs(s['near']),abs(s['local']),
                                    out=np.ones(len(d)),where=abs(s['local'])>1e-10)
    assert s['reduction'].min()>=-1e-6 and s['reduction'].max()<=1.
    s['column'] = m['position']+1
    s['best'] = np.maximum(m['max_r'],m['max_a'])
    s['focal_high'] = np.maximum(m['r'],m['a'])
    s['focal_low'] = np.minimum(m['r'],m['a'])
    s['flank'] = m['f100']
    return s


def assemble(complete=True):
    d = panel()
    sig = fingerprint(d)
    cr,ca,rho,y,w = count_inputs(d)
    tr = d.split.eq('train').to_numpy()
    fit = load_np('adapt_'+INDEX,sig)
    fixed = load_np('motif_reads',sig)
    one = load_np('single',sig)
    s = {k:one[k] for k in ['class','shared','offset','ridge','ref']}
    for key in ['H11_100_cap','H11_100_base','H11_0_cap','H11_shift','H11_raw',
                'MC_100_base','MC_100_cap','J15_100_cap','J19_100_cap','MC_0_base']:
        s[key] = fixed[key]
    background = load_np('background',sig)
    prior_val = pd.read_csv(OUT/'background.csv')
    for key in ['MC','H11']:
        sub = prior_val[prior_val.motif == key]
        s['published_'+key] = background[sub.loc[sub.nll.idxmin(),'model']]
        s['published_'+key+'_100'] = background[f'background_{key}_100']
    s['lp'] = fit['z']
    s['focal'] = load_np('adapt_H11_0_cap_10',sig)['z']
    s['uncapped'] = load_np('adapt_H11_100_base_10',sig)['z']
    s.update(adjustment(d,sig,fit))
    coef = {}
    def mix(name,others):
        # Descriptive equal averages have no free coefficients.
        coef[name] = {k: 1.0 / len(others) for k in others}
        s[name] = np.mean([s[k] for k in others], axis=0)
    mix('hybrid',['lp','ref'])
    if complete or (CACHE/'paired.npz').exists():
        two = load_np('paired',sig)
        s.update({k:two[k] for k in ['paired','paired_swap','ref_swap']})
        mix('pair_plus',['lp','paired'])
        s['hybrid_swap'] = -coef['hybrid']['lp']*s['lp']+coef['hybrid']['ref']*s['ref_swap']
        s['pair_plus_swap'] = -coef['pair_plus']['lp']*s['lp']+coef['pair_plus']['paired']*s['paired_swap']
        for key in ('ref','paired'):
            s[key+'_odd'] = (s[key]-s[key+'_swap'])*.5
            s[key+'_even'] = (s[key]+s[key+'_swap'])*.5
            mix(key+'_odd_plus',['lp',key+'_odd'])
    if complete:
        for seed in SEEDS:
            name = f'cnn{seed}'
            s[name] = np.full(len(d),np.nan)
            s[name][~tr] = read_gpu(name,sig)
        s['cnn'] = np.mean([s[f'cnn{seed}'] for seed in SEEDS],axis=0)
        mix('cnn_plus',['lp','cnn'])
        for k in ('J15','MC','J19'):
            vs = [load_np('adapt_'+k+'_100_cap_'+str(lam),sig) for lam in (100,10,1)]
            best = min(vs,key=lambda a:float(a['val_nll']))
            s['alt_'+k] = best['z']
        (OUT/'combined_weights.json').write_text(json.dumps(coef,indent=2)+'\n')
    qc = pd.DataFrame(dict(y=y,w=w,n=cr+ca))
    a = pd.concat([d.rename(columns={'ref':'reference'}),qc,pd.DataFrame(s)],axis=1)
    assert len(set(a.columns))==len(a.columns)
    return a,rho,coef


def summary(d,rho,models):
    out = []
    for name in models:
        for label in ['val','test','reserve','alleledb','adastra']:
            z = d[d.split.eq(label)]
            p = z[name].to_numpy()
            if label!='adastra':
                elig = z.n.ge(20).to_numpy()
                obs = z.y.to_numpy()
                hit = abs(obs)>=.4
                rw = cor(p,obs,z.w.to_numpy())
                nll = -beta_binomial_logpmf(z.c_alt.to_numpy(),z.n.to_numpy(),expit(p),rho).mean()
            else:
                elig = z.total_cover.ge(20).to_numpy()
                obs = z.fdrp_bh_alt.le(.05).astype(int).to_numpy()-z.fdrp_bh_ref.le(.05).astype(int).to_numpy()
                hit = obs!=0
                rw,nll = np.nan,np.nan
            ix = np.flatnonzero(elig)
            b = int(np.ceil(.01*len(ix)))
            top = ix[np.argsort(-abs(p[ix]),kind='stable')[:b]]
            out.append(dict(set=label,model=name,rw=rw,nll=nll,eligible=len(ix),budget=b,
                            base=hit[ix].mean(),hit=hit[top].sum(),hit_dir=((obs[top]*p[top]>0)&hit[top]).sum(),
                            direction=np.mean((obs*p>0)[hit&elig])))
    return pd.DataFrame(out)


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    a = p.parse_args()
    d,rho,coef = assemble(not a.partial)
    print(coef,flush=True)
    keys = ['shared','offset','ridge','ref','MC_100_base','H11_100_cap',
            'focal','local','far','uncapped','lp','hybrid']
    if not a.partial:
        keys += ['paired','pair_plus','cnn','cnn_plus','alt_J15','alt_J19','alt_MC']
    print(summary(d,rho,keys).round(5).sort_values('set',kind='stable').to_string(index=False),flush=True)
    if not a.partial:
        d.to_parquet(CACHE/'study.parquet',index=False)
