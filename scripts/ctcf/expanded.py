"""Additional rank controls using equalised coverage and ADASTRA's supplied PWM."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from .inputs import augmented, CACHE
from .metrics import TOP, dump
from .bootstrap import Blocks, eligible, groups, endpoint, interval


def equal_depth(d):
    """Exact expected number of successes on subsampling 20 reads per variant."""
    rows = []
    depth = 20
    thresholds = np.arange(depth+1)
    cutoff = thresholds[np.log((thresholds+.5)/(depth-thresholds+.5))>=.4].min()
    assert cutoff == 13
    for name,t in groups(d).items():
        if name not in ('both','alleledb'):
            continue
        v = eligible(t,name,depth)
        b = Blocks(v)
        n = v.n.to_numpy(dtype=np.int64)
        p_alt = hypergeom.sf(cutoff-1,n,v.c_alt.to_numpy(dtype=np.int64),depth)
        p_ref = hypergeom.sf(cutoff-1,n,v.c_ref.to_numpy(dtype=np.int64),depth)
        for model in TOP:
            z = v[model].to_numpy()
            k = int(np.ceil(.01*len(z)))
            pref = np.where(z>0,p_alt,np.where(z<0,p_ref,0.))
            avg = b.top(z,{'sub':pref},[.01])['sub'][:,0]
            rows.append(dict(set=name,model=model,n=len(z),k=k,expected=k*avg[0],
                             **interval(avg)))
    dump(rows,'equal_depth')


def supplied_pwm(d):
    """Use the v12 annotation as a comparator only. Read no concordance labels."""
    t = d[d.split.eq('adastra')]
    v = eligible(t,'adastra')
    x = pd.read_csv(CACHE/'CTCF_HUMAN.tsv',sep='\t',usecols=['#chr','start','ref','alt','motif_fc'])
    x = x.rename(columns={'#chr':'chrom','start':'pos0','ref':'reference'})
    w = v.merge(x,how='left',on=['chrom','pos0','reference','alt'],validate='many_to_one')
    assert len(w)==len(v) and (w.lp==v.lp).all()
    observed,hit = endpoint(w,'adastra')
    missing = w.motif_fc.isna().sum()
    w['archive'] = pd.to_numeric(w.motif_fc.fillna(0.))
    assert np.isfinite(w.archive).all()
    b = Blocks(w)
    rows = []
    fractions = [.005,.01,.02,.05,.1]
    res = {}
    for name in ('archive','lp','hybrid','focal','H11_100_cap','published_MC','cnn'):
        score = w[name].to_numpy()
        order = np.argsort(-abs(score),kind='stable')
        k = np.ceil(len(w)*np.array(fractions)).astype(int)
        result = b.top(score,dict(correct=(score*observed>0)),fractions)['correct']
        res[name] = result
        for j,n in enumerate(k):
            ix = order[:n]
            tied = abs(score[order[n-1]])==abs(score[order[n]])
            rows.append(dict(model=name,budget=fractions[j],n=len(w),k=n,missing=missing,
                             boundary_tie=tied,hits=int(hit[ix].sum()),
                             correct=int((score[ix]*observed[ix]>0).sum()),**interval(result[:,j])))
    for j,n in enumerate(k):
        rows.append(dict(model='change',budget=fractions[j],n=len(w),k=n,
                         **interval(res['lp'][:,j]-res['archive'][:,j])))
    dump(rows,'archive_pwm')


if __name__ == '__main__':
    d = augmented()
    equal_depth(d)
    supplied_pwm(d)
