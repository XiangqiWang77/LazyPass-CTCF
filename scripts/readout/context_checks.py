"""CTCF ridge controls for data size, genomic splits, donors and frozen weights."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from lazypass.readout import targets
from lazypass.solver import estimate_beta_binomial_rho
from lazypass.context import window_state
from .fit import sign_inputs, CACHE, corr
from .context_fit import normalized, design, fit_one, common, combine, profiles, KEYS
from .context_eval import refit_scores, moments, add_means, MEANS, network_rows
from .confirm import ROOT, expanded_frame
from .metrics import metrics, dump, Blocks, summary
from .pretraining import SEEDS
from .rotations import FOLDS


def fit_sub(d,h,rho,train,val,test,include=('context','fixed')):
    y,w=targets(d.c_ref,d.c_alt,rho)
    v,x,norm=normalized(h,train)
    out=d[test].copy().reset_index(drop=True)
    out['y'],out['w']=y[test],w[test]
    meta={}
    for model in include:
        z=design(model,v,x,h['gates'])
        a,b,penalty,risk,wr=fit_one(z,y,w,h['group'],train,val)
        out[model]=z[test]@a+b[h['group'][test]]
        meta[model]=dict(ntrain=train.sum(),nval=val.sum(),rho=rho,penalty=penalty,
                         val_mse=risk.min(),val_r=wr[risk.argmin()])
    return out,meta


def dispersion(d,tr):
    return estimate_beta_binomial_rho(d.c_ref.to_numpy()[tr],d.c_alt.to_numpy()[tr])


def holdouts():
    d,h=common(('train','val','test','reserve'))
    tr,va,te=[d.split.isin(a).to_numpy() for a in [('train',),('val',),('test','reserve')]]
    scores,changes,log=[],[],[]
    def assess(q,z,train,val,test,name,i,base=None):
        t,meta=fit_sub(q,z,dispersion(q,train),train,val,test)
        models=['context','fixed']
        if base is not None:
            t['tied']=base
            models.append('tied')
        for label,values in meta.items():
            log.append(dict(type=name,index=i,model=label,**values))
        rs=metrics(scores,changes,t,models,dict(type=name,index=i),key='context')
        print(name,i,len(t),rs[0],flush=True)
    small=np.arange(len(d))<36000
    for i,chrom in enumerate(FOLDS,1):
        test=small&d.chrom.isin([f'chr{k}' for k in chrom]).to_numpy()
        assess(d,h,small&~test&~va,va,test,'chromosome',i)
    with np.load(CACHE/'donors.npz') as results:
        for i in range(1,5):
            q=d.copy()
            for allele in ['ref','alt']:
                own=d[f'{allele}{i}'].fillna(0)
                q['c_'+allele]=np.where(te,own,d['c_'+allele]-own)
            use=(q.c_ref+q.c_alt>=10).to_numpy()
            np.testing.assert_array_equal(results[f'i{i}'],np.flatnonzero(te&use))
            # Drop uncovered rows before transforming counts for the held-out donor.
            assess(q[use].reset_index(drop=True),{k:v[use] for k,v in h.items()},
                   tr[use],va[use],te[use],'donor',i,results[f'separate{i}'])
    # The four inner rotations use only chromosomes in the original training split.
    chrom=sorted({int(s[3:]) for s in d.chrom[tr]})
    assert len(chrom)==16
    for i in range(4):
        test=d.chrom.isin(['chr'+str(k) for k in chrom[i::4]]).to_numpy()
        fit=tr&~test
        rho=dispersion(d,fit)
        y,w=targets(d.c_ref,d.c_alt,rho)
        v,x,_=normalized(h,fit)
        sample=d[test].copy()
        sample['y'],sample['w']=y[test],w[test]
        # Repeat the fixed penalty chosen on the original validation chromosomes.
        models=['fixed','context']
        with np.load(ROOT/'fit.npz') as p:
            for model in models:
                penalty=float(p[model+'_lambda'])
                z=design(model,v,x,h['gates'])
                a,b,*_=fit_one(z,y,w,h['group'],fit,va,np.array([penalty]))
                sample[model]=z[test]@a+b[h['group'][test]]
                log.append(dict(type='inner',index=i+1,model=model,ntrain=fit.sum(),nval=va.sum(),
                                rho=rho,penalty=penalty))
        metrics(scores,changes,sample,models,dict(type='inner',index=i+1),key='context')
    dump(scores,'context_holdouts')
    dump(changes,'context_holdout_changes')
    dump(log,'context_rotations')


def random_weights():
    d,h=common(('train','val','test','reserve','alleledb'))
    tr,va=[d.split.eq(name).to_numpy() for name in ('train','val')]
    te=~(tr|va)
    rho=dispersion(d,tr)
    out,_=fit_sub(d,h,rho,tr,va,te)
    records,contrasts=[],[]
    for seed in SEEDS:
        with np.load(CACHE/f'init_{seed}.npz') as inp:
            assert str(inp['signature'])==sign_inputs(d)
            h['x']=window_state(inp['x'].astype(np.float32))
        fit,meta=fit_sub(d,h,rho,tr,va,te,include=('context',))
        out[f'init{seed}']=fit.context
        for panel,mask in [('both',out.split.isin(['test','reserve'])),('alleledb',out.split=='alleledb')]:
            g=fit[mask]
            records.append(dict(panel=panel,seed=seed,n=len(g),**meta['context'],
                                wr=corr(g.context,g.y,g.w),mse=np.average((g.context-g.y)**2,weights=g.w)))
    for name,mask in [('both',out.split.isin(['test','reserve'])),('alleledb',out.split=='alleledb')]:
        g=out[mask]
        models=['context','fixed'] + [f'init{k}' for k in SEEDS]
        b=Blocks(g)
        r=b.corr(g[models],g.y,g.w)
        mean=r[:,2:].mean(axis=1)
        row=dict(panel=name,n=len(g),pretrained=r[0,0],fixed=r[0,1],
                 random_mean=mean[0],sd=r[0,2:].std(ddof=1),**summary(r[:,0]-mean,'gap'),
                 **summary(r[:,0]-r[:,1],'gap_fixed'))
        contrasts.append(row)
        print(name,row,flush=True)
    dump(records,'context_seeds')
    dump(contrasts,'context_pretraining')


def expanded():
    original,h=common(('train','val','test','reserve'))
    extra=pd.read_parquet(CACHE/'extra.parquet')
    with np.load(CACHE/'extra_feats.npz') as z:
        assert str(z['signature'])==sign_inputs(extra)
        new=combine(extra,z['x'].astype(np.float32),profiles())
    extra['split']='train'
    d=expanded_frame()
    assert sign_inputs(d)==sign_inputs(pd.concat([original,extra],ignore_index=True))
    data={key:np.concatenate([h[key],new[key]]) for key in KEYS}
    tr,va,te=[d.split.isin(s).to_numpy() for s in [('train',),('val',),('test','reserve')]]
    r=dispersion(d,tr)
    sub,meta=fit_sub(d,data,r,tr,va,te,include=('context','fixed','motifs','runs'))
    with np.load(CACHE/'more.npz') as z:
        sub['tied']=z['separate']
    columns=['context','fixed','tied','motifs','runs']
    folder=ROOT/'expanded'
    folder.mkdir(exist_ok=True,parents=True)
    np.savez(folder/'scores.npz',signature=sign_inputs(d),rho=r,**{k:sub[k].to_numpy() for k in columns})
    dump([dict(model=k,**v) for k,v in meta.items()],'context_size_fit')
    print('Additional training',len(sub),{k:round(float(corr(sub[k],sub.y,sub.w)),5) for k in columns})


def direct_fit():
    """Solve on weighted, penalty-augmented rows without forming a cross-product."""
    import json
    from lazypass.context import CTContext, FILE
    from lazypass.constants import SNV_CLASSES
    model = CTContext.load()
    param = json.loads(FILE.read_text())
    d,h = common(('train','val'))
    t = d.split.eq('train').to_numpy()
    letters = dict(zip('ACGT','TGCA'))
    keys = list(SNV_CLASSES)
    def group(r,a):
        i = keys.index(r+'>'+a)
        return min(i,keys.index(letters[r]+'>'+letters[a]))
    gid = np.array([group(r,a) for r,a in zip(d.ref,d.alt)])
    np.testing.assert_array_equal(gid,h['group'])
    raw = h['terms']
    scale = raw[t].std(axis=0)
    fixed = (raw-raw[t].mean(axis=0))/np.where(scale>0,scale,1.)
    state = h['x']-h['x'][t].mean(axis=0)
    inputs = np.column_stack([np.eye(6)[gid],fixed,
                              h['gates'][:,0:1]*state,h['gates'][:,1:2]*state])
    depth = (d.c_ref+d.c_alt).to_numpy()
    response = np.log((d.c_alt.to_numpy()+.5)/(d.c_ref.to_numpy()+.5))
    factor = np.sqrt(depth[t]/(1+param['rho']*(depth[t]-1)))
    rows = np.vstack((inputs[t]*factor[:,None],np.sqrt(param['penalty'])*np.eye(540)[6:]))
    target = np.r_[response[t]*factor,np.zeros(534)]
    beta,_,rank,sv = np.linalg.lstsq(rows,target,rcond=None)
    assert rank==540
    ref = np.r_[model.bias,model.weight]
    delta = inputs @ (beta-ref)
    assert np.max(abs(delta))<1e-7
    result = dict(n=len(d),fit=int(t.sum()),rank=rank,condition=sv[0]/sv[-1],
                  coefficient_error=np.linalg.norm(beta-ref)/np.linalg.norm(beta),
                  max_error=np.max(abs(delta)),rms_error=np.mean(delta**2)**.5)
    print(result)
    dump([result],'context_direct')


def size_comparison():
    folder=ROOT/'expanded'
    d=expanded_frame()
    mask=d.split.isin(['test','reserve'])
    g=d[mask].copy()
    names=['context','fixed','tied','motifs','runs']
    with np.load(folder/'scores.npz') as z:
        assert str(z['signature'])==sign_inputs(d)
        g['y'],g['w']=targets(g.c_ref,g.c_alt,float(z['rho']))
        for k in names:
            g[k]=z[k]
    networks=[]
    for model in ('refcnn','cnn','deep'):
        a=refit_scores(d,folder,model)
        test=a[mask[d.split!='train'].to_numpy()]
        g[model]=test.mean(axis=1)
        networks.extend(network_rows(model,'expanded',g,test,'expanded'))
    dump(networks,'context_size_networks')
    add_means(g)
    names+=['refcnn','cnn','deep',*MEANS]
    scores,changes=[],[]
    metrics(scores,changes,g,names,dict(panel='expanded'),key='context')
    metrics([],changes,g,['plus_cnn','context','cnn','deep','plus_deep','neural_pair','fixed_cnn','fixed_deep'],
            dict(panel='expanded'),key='plus_cnn')
    # Keep DeepAllele fixed and compare its two partners on the very same blocks.
    metrics([],changes,g,['plus_deep','neural_pair','fixed_deep','deep'],dict(panel='expanded'),key='plus_deep')
    dump(scores,'context_size')
    dump(changes,'context_size_changes')
    from .controls import annotate
    dump(list(moments(annotate(g),names,'expanded')),'context_size_moments')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    todo={'holdouts':holdouts,'random':random_weights,'expand':expanded,'size':size_comparison,'direct':direct_fit}
    parser.add_argument('steps',nargs='+',choices=todo)
    for key in parser.parse_args().steps:
        todo[key]()
