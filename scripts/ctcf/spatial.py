"""Test a fixed attenuation prediction in new loci, with distant-band controls."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.special import expit
from lazypass.affinity import encode
from .inputs import CACHE,OUT,panel,count_inputs,matrices
from .bootstrap import Blocks,groups,endpoint,interval,safe
from .metrics import dump,WIDTHS
from .study import INDEX


def spatial(d):
    coefs,means,changes,dist,counts = [],[],[],[],[]
    for key,m in groups(d).items():
        m = m.copy()
        mode = key=='adastra'
        y = endpoint(m,key)[0] if mode else m.y.to_numpy()
        n = m.total_cover.to_numpy() if mode else m.n.to_numpy()
        w = np.ones(len(m)) if mode else m.w.to_numpy()
        focal,near,far,ratio = [m[f].to_numpy() for f in ('local','lp','far','reduction')]
        sign = np.sign(focal)
        signed = sign*y
        gc = (m.seq_ref.str.count('[GC]')/510).to_numpy()
        design = np.column_stack([np.ones(len(m)),focal,near-focal,far-focal])
        base = np.column_stack([design,gc,np.log(n),pd.get_dummies(m.snv_idx,drop_first=True).to_numpy(dtype=float)])
        for width in WIDTHS:
            if not mode:
                b = Blocks(m,width)
                for cov,x in [('plain',design),('adjusted',base)]:
                    reg = b.linear(x,y,w)
                    for label,col in [('local',reg[:,1]),('near',reg[:,2]),('outer',reg[:,3]),
                                      ('near_minus_outer',reg[:,2]-reg[:,3])]:
                        coefs.append(dict(set=key,width=width,mode=cov,term=label,**interval(col)))
            if width!=1_000_000:
                continue
            select = abs(focal)>=.4
            high = ratio>=.5
            if not mode:
                frac = (1+sign*(m.c_alt.to_numpy()-m.c_ref.to_numpy())/n)/2
                sub = np.where(select)[0]
                u = m.iloc[sub]
                bg = Blocks(u,width)
                # Equal site contributions for both the raw and adjusted group gaps.
                xc = np.column_stack([np.ones(len(sub)),high[sub],abs(focal[sub]),np.log(n[sub]),
                                      gc[sub],sign[sub],m.focal_high.to_numpy()[sub]])
                adj = bg.linear(xc,signed[sub],np.ones(len(sub)))[:,1]
                changes.append(dict(set=key,metric='adjusted_y',cut=.4,half=.5,**interval(adj)))
            for cut,half in [(.4,.5),(.4,.25),(.4,.75),(.2,.5),(.7,.5)]:
                select = abs(focal)>=cut
                masks = [select&(ratio<half),select&(ratio>=half)]
                if min(z.sum() for z in masks)==0:
                    continue
                b = Blocks(m.loc[select], width)
                both = []
                for i,take in enumerate(masks):
                    numer = [abs(focal),abs(near),signed,(signed>0).astype(float)]
                    if not mode:
                        numer += [frac]
                    vals = b.total(np.column_stack([take]+[take*q for q in numer])[select])
                    avg = safe(vals[:,1:],vals[:,:1])
                    both.append(avg)
                    labels = ['D','prediction','observed','direction']+([] if mode else ['fraction'])
                    for j,label in enumerate(labels):
                        means.append(dict(set=key,high=i,cut=cut,half=half,n=int(take.sum()),
                                          metric=label,**interval(avg[:,j])))
                    if cut==.4 and half==.5 and not mode:
                        x = np.linspace(0,1,121)
                        # Reflection at the support boundaries for a bounded violin density.
                        kde = gaussian_kde(frac[take])
                        den = kde(x)+kde(-x)+kde(2-x)
                        for value,freq in zip(x,den):
                            dist.append(dict(set=key,high=i,fraction=value,density=freq))
                        counts.append(dict(set=key,high=i,n=int(take.sum()),nref=int((take&(sign<0)).sum()),
                                       nalt=int((take&(sign>0)).sum()),depth=np.median(n[take]),
                                       q25=np.quantile(frac[take],.25),q50=np.median(frac[take]),
                                       q75=np.quantile(frac[take],.75),median_y=np.median(signed[take])))
                for j,label in enumerate(labels):
                    changes.append(dict(set=key,metric=label,cut=cut,half=half,
                                        **interval(both[1][:,j]-both[0][:,j])))
        print('Spatial controls',key,flush=True)
    for a,k in [(coefs,'attenuation_fit'),(means,'attenuation_means'),(changes,'attenuation_change'),
                (dist,'violin'),(counts,'attenuation_n')]:
        dump(a,k)


def kinetics(d):
    out = []
    dose = []
    for key,m in groups(d).items():
        is_call = key=='adastra'
        if is_call:
            # ADASTRA provides adjusted P values. Its effect sizes are not raw counts.
            obs,target = endpoint(m,key)
        else:
            obs = m.y.to_numpy()
            target = abs(obs)>=.4
        p = m.lp.to_numpy()
        z = abs(m.local.to_numpy())
        a = m.reduction.to_numpy()
        edges = np.array([0.,.1,.25,.5,.75,.9,1.01])
        for k in range(len(edges)-1):
            sel = (z>=.4)&(a>=edges[k])&(a<edges[k+1])
            if not sel.any(): continue
            dose.append(dict(set=key,group=k,low=edges[k],high=edges[k+1],n=sel.sum(),
                        attenuation=a[sel].mean(),D=z[sel].mean(),prediction=abs(p[sel]).mean(),
                        signed=(obs[sel]*np.sign(p[sel])).mean(),right=(obs[sel]*p[sel]>0).mean()))
        for name in ['lp','hybrid'] if 'hybrid' in m else ['lp']:
            p = m[name].to_numpy()
            edges = [-np.inf,-1.,-.5,-.2,-.05,0.,.05,.2,.5,1.,np.inf]
            b = Blocks(m)
            for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
                take = (p>=lo)&(p<hi)
                if not take.any(): continue
                v = b.total(np.c_[take,take*obs,take*target,take*target*(obs*p>0)])
                out.append(dict(set=key,model=name,group=i,n=take.sum(),
                              pred=p[take].mean(),frac=target[take].mean(),positive=(obs[take]>0).sum(),
                              **interval(safe(v[:,1],v[:,0]))))
    dump(out,'prediction_bins')
    dump(dose,'attenuation_dose')


def export(d):
    with np.load(CACHE/('adapt_'+INDEX+'.npz')) as f:
        prior = matrices()['H11']
        m = f['matrix']
        theta = f['theta'][:3]
    pd.DataFrame(dict(pos=np.arange(1,len(m)+1),**{b:m[:,i] for i,b in enumerate('ACGT')},
                   **{'start_'+b:prior[:,i] for i,b in enumerate('ACGT')})).to_csv(OUT/'learned_matrix.csv',index=False)
    (OUT/'model.json').write_text(json.dumps(dict(matrix='H11',source='CTCF_HUMAN.H11MO.0.A',
              radius=100,penalty=10,scale=theta[0],logB=theta[1],gap=theta[2],rho=count_inputs(d)[2],
              logU=theta[1]+theta[2],max_score=theta[0]*theta[2]),indent=2)+'\n')
    rows = []
    for file in sorted(CACHE.glob('adapt_*.npz')):
        with np.load(file) as a:
            rows.append(dict(model=str(a['model']),penalty=float(a['penalty']),steps=int(a['iterations']),
                         wr=float(a['val_r']),nll=float(a['val_nll'])))
    dump(rows,'matrix_validation')


if __name__=='__main__':
    d = pd.read_parquet(CACHE/'study.parquet')
    export(d)
    spatial(d)
    kinetics(d)
