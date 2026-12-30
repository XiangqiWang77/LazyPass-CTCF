"""Sensitivity to sequence repetitiveness, read depth, panel and chromosome."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .inputs import augmented, CACHE,OUT,fingerprint,panel
from .bootstrap import Blocks,groups,interval,endpoint
from .metrics import dump


def run(d):
    q = np.load(CACHE/'uniqueness.npz')
    assert str(q['sig'])==fingerprint(panel())
    h = q['n']
    d = d.assign(unique31=(h[:,0,0]==1)&(h[:,1,0]==0),
                 unique51=(h[:,0,1]==1)&(h[:,1,1]==0))
    rows,ada = [],[]
    for label,t in groups(d).items():
        if label=='adastra':
            for tag,a in [('primary',t),('single_copy',t[t.unique51]),
                          ('no_dosage',t[t.mean_BAD==1]),('no_repeat',t[t.repeat_type.isna()]),
                          ('multiple',t[t.n_aggregated>=2])]:
                for cutoff in [.01,.05,.1]:
                    x,y = a.fdrp_bh_ref.le(cutoff).astype(int),a.fdrp_bh_alt.le(cutoff).astype(int)
                    z = (y-x).to_numpy()
                    for model in ['ratio','diff','ratio_plus','diff_plus','lp','hybrid','H11_100_cap','focal','cnn']:
                        if model not in a: continue
                        pred = a[model].to_numpy()
                        ix = np.argsort(-abs(pred),kind='stable')[:int(np.ceil(.01*len(a)))]
                        ada.append(dict(group=tag,model=model,cutoff=cutoff,n=len(a),
                               calls=int((z!=0).sum()),both=int((x*y).sum()),k=len(ix),
                               hits=int((z[ix]!=0).sum()),correct=int((pred[ix]*z[ix]>0).sum())))
            continue
        if label in ['test','reserve']: continue
        subsets = {'all':t,'unique31':t[t.unique31], 'unique51':t[t.unique51],
                   'nonunique31':t[~t.unique31], 'nonunique51':t[~t.unique51],
                   'strong_local':t[abs(t.local)>=.4],'weak_local':t[abs(t.local)<.4],
                   'low':t[t.n<20],'mid':t[(t.n>=20)&(t.n<100)],'deep':t[t.n>=100],
                   'common_depth':t[(t.n>=20)&(t.n<100)&t.unique51],
                   'trim_1pct':t[t.n<t.n.quantile(.99)]}
        if label=='both':
            subsets['reserve_disjoint'] = t[t.split.eq('reserve')&t.d_all.ge(510)]
            for c in ['chr10','chr20','chr21','chr22']:
                subsets[c] = t[t.chrom.eq(c)]
        else:
            subsets['same_chr'] = t[t.chrom.isin(['chr10','chr20','chr21','chr22'])]
        for group,u in subsets.items():
            if len(u)<40:
                continue
            b = Blocks(u)
            metrics = ['lp','H11_100_cap','local','ref','hybrid','paired','pair_plus']
            if 'cnn' in u: metrics+=['cnn']
            y,w = u.y.to_numpy(),u.w.to_numpy()
            vals = b.corr(u[metrics].to_numpy(),y,w)
            xr = dict(zip(metrics,vals.T))
            xr.update(dict(gain=xr['hybrid']-xr['lp'],refit=xr['lp']-xr['H11_100_cap'],
                           flanks=xr['lp']-xr['local']))
            for name,v in xr.items():
                rows.append(dict(set=label,group=group,model=name,n=len(u),blocks=b.size,
                                  mean_y=y.mean(),med_n=np.median(u.n),**interval(v)))
            a = u[abs(u.local)>=.4]
            if len(a)<20 or min(a.reduction.ge(.5).sum(),a.reduction.lt(.5).sum())<5:
                continue
            ba = Blocks(a)
            z = a.y.to_numpy()*np.sign(a.local.to_numpy())
            high = a.reduction.ge(.5).to_numpy()
            sig = ba.total(np.c_[z*high,z*~high,high,~high])
            keep = (sig[:,2]>0)&(sig[:,3]>0)
            dv = np.full(len(sig),np.nan)
            dv[keep] = sig[keep,0]/sig[keep,2]-sig[keep,1]/sig[keep,3]
            rows.append(dict(set=label,group=group,model='signed_y',n=len(a),blocks=ba.size,
                             **interval(dv)))
        print(label,flush=True)
    dump(rows,'robust')
    dump(ada,'adastra_sensitivity')


if __name__=='__main__':
    run(augmented())
