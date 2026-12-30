"""Secondary EN-TEx checks at tissue resolution. Do not export individual records."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lazypass import DATA_ROOT
from lazypass.ctcf import CTCF
from lazypass.ranking import shortlist
from lazypass.solver import smoothed_log_ratio
from .inputs import ABC, augmented, CACHE, count_inputs
from .bootstrap import Blocks, interval, safe
from .metrics import dump

KEY = ['chrom','pos0','reference','alt']
COHORTS = ('both','outside')
MODELS = ['ratio','diff','ratio_plus','diff_plus','lp','local','focal','H11_100_cap','cnn','hybrid','cnn_plus']


def records():
    """Preserve locus, tissue and donor labels only in the local cache."""
    dest = CACHE/'per_experiment.parquet'
    if not dest.exists():
        from .data import TEST
        positions = {}
        rows = []
        tags = {c.encode() for c in TEST}
        with (DATA_ROOT/'entex/hetSNVs_default_AS.tsv').open('rb') as f:
            header = next(f).decode().strip().split('\t')
            assert header[16]=='imbalance_significance'
            for line in f:
                if line.split(b'\t',1)[0] not in tags:
                    continue
                v = line.decode().rstrip().split('\t')
                r,b,d = [t.upper() for t in v[3:6]]
                if r not in {b,d} or b==d or not {r,b,d}.issubset(set(ABC)):
                    continue
                c,p = v[0],int(v[1])
                donor = int(v[7].split('-')[1])
                positions.setdefault((c,donor),set()).add(p)
                if v[9]!='TF-ChIP-seq_CTCF':
                    continue
                a = b if d==r else d
                cr,ca = [int(v[10+ABC.index(q)]) for q in (r,a)]
                if cr+ca==0:
                    continue
                sig = int(v[16])
                assert sig in [0,1]
                rows.append((c,p,r,a,donor,v[8],v[6],cr,ca,sig))
        frame = pd.DataFrame(rows,columns=KEY+['donor','tissue','experiment','cr','ca','sig'])
        assert not frame.duplicated(KEY+['experiment']).any()
        frame['nrow'] = frame.cr+frame.ca
        frame['isolated'] = False
        for pair,ids in frame.groupby(['chrom','donor']).groups.items():
            pos = frame.loc[ids,'pos0'].to_numpy()
            q = np.r_[-10**9, sorted(positions[pair]), 10**9]
            hit = np.searchsorted(q,pos)
            assert np.array_equal(pos,q[hit])
            gap = np.minimum(q[hit+1]-pos,pos-q[hit-1])
            frame.loc[ids,'isolated'] = gap>109
        frame.to_parquet(dest,index=False)
    return pd.read_parquet(dest)


def split(d,x):
    from .data import distance_to, reference_windows
    tests = d[d.split.isin(('reserve','test'))]
    t = tests[KEY+['c_ref','c_alt','n','snv_idx']+MODELS].copy()
    counts = x.groupby(KEY,as_index=False)[['cr','ca']].sum()
    counts = counts[(counts.cr+counts.ca)>=10]
    check = t.merge(counts,on=KEY,how='left',validate='one_to_one')
    np.testing.assert_array_equal(check.cr,check.c_ref)
    np.testing.assert_array_equal(check.ca,check.c_alt)
    # Exclude every 510 bp window touching any prior study variant.
    extra = counts[distance_to(d,counts)>=510].rename(columns={'reference':'ref'}).copy()
    n0 = len(extra)
    z = reference_windows(extra)
    z = z[~z.seq_ref.isin(d.seq_ref)].reset_index(drop=True)
    model = CTCF.load()
    ordered = shortlist(model,z.seq_ref.to_list(),[255]*len(z),z.alt.to_list(),len(z),prune=False)
    z['lp'],z['local'] = np.nan,np.nan
    z.loc[ordered.index,'lp'] = ordered.log_odds
    z.loc[ordered.index,'local'] = ordered.focal
    z = z.rename(columns={'ref':'reference', 'ca':'c_alt', 'cr':'c_ref'})
    z['n'] = z.c_ref+z.c_alt
    print('Records',len(x),'Experiments',x.experiment.nunique(),'Tissues',x.tissue.nunique(),
          'Test SNVs',len(t),'Disjoint',n0,'verified',len(z),flush=True)
    return t, z


def share_table(t,obs,label):
    averages = []
    by_tissue = []
    for group,sub in [('all',obs),('isolated',obs[obs.isolated])]:
        c = sub.groupby(KEY+['tissue'],as_index=False)[['cr','ca']].sum()
        c = c[c.cr+c.ca>=10]
        c['fraction'] = c.ca/(c.ca+c.cr)
        collapsed = c.groupby(KEY,as_index=False).agg(p=('fraction','mean'),tissues=('tissue','size'))
        if group=='all' and label=='both':
            # Descriptive per-tissue summaries, not independent replications.
            focus = t[abs(t.local)>=.4].copy()
            focus['high'] = abs(focus.lp)<=abs(focus.local)/2
            frame = c.merge(focus[KEY+['local','high']],on=KEY,validate='many_to_one')
            frame['share'] = np.where(frame.local>0,frame.fraction,1-frame.fraction)
            for tissue,a in frame.groupby('tissue'):
                low,high = a[~a.high],a[a.high]
                if min(len(low),len(high))>=5:
                    by_tissue.append(dict(tissue=tissue,n0=len(low),n1=len(high),
                                         mean0=low.share.mean(),mean1=high.share.mean()))
        merged = t.merge(collapsed,on=KEY,validate='one_to_one')
        for minimum in (1,2,5):
            q = merged[merged.tissues.ge(minimum)&merged.local.abs().ge(.4)].copy()
            hi = (abs(q.lp)<=abs(q.local)/2).to_numpy()
            if min(sum(hi),sum(~hi))<5:
                continue
            frac = np.where(q.local>0,q.p,1-q.p)
            b = Blocks(q)
            v = b.total(np.c_[hi,~hi,frac*hi,frac*~hi])
            change = safe(v[:,2],v[:,0])-safe(v[:,3],v[:,1])
            averages.append(dict(set=label,group=group,min_tissues=minimum,n=len(q),
                                 n0=sum(~hi),n1=sum(hi),low=frac[~hi].mean(),high=frac[hi].mean(),
                                 **interval(change)))
    return averages,by_tissue


def calls(t,obs,label):
    out,pairs,byrank = [],[],[]
    for cut in (10,20,30):
        q = obs[obs.nrow>=cut].copy()
        q['ref_win'] = q.sig.eq(1)&q.cr.gt(q.ca)
        q['alt_win'] = q.sig.eq(1)&q.ca.gt(q.cr)
        s = q.groupby(KEY+['tissue'],as_index=False)[['ref_win','alt_win']].max()
        a = s.groupby(KEY,as_index=False).agg(t=('tissue','size'),ref_sig=('ref_win','sum'),
                                            alt_sig=('alt_win','sum'))
        v = t.merge(a[a.t.ge(2)],on=KEY,how='inner',validate='one_to_one')
        b = Blocks(v)
        n = v.n.to_numpy()
        cr,ca = v.ref_sig.to_numpy(),v.alt_sig.to_numpy()
        obs_sign = ((ca>=2)&(cr==0)).astype(int)-((cr>=2)&(ca==0)).astype(int)
        conflicting = (ca>0)&(cr>0)
        hit = obs_sign!=0
        # Exact expectation matched to the selected sites' directions, mutation
        # classes, depth categories and number of qualifying tissues.
        code = np.array([4*ABC.index(a)+ABC.index(b) for a,b in zip(v.reference,v.alt)])
        n_bin = np.searchsorted([50,100,200,500,1000],n,side='right')
        ts = np.searchsorted([3,5,10,20],v.t.to_numpy(),side='right')
        idx = code+16*(n_bin+6*ts)
        counts = np.bincount(idx)
        p_alt = np.bincount(idx,weights=obs_sign>0)[idx]/counts[idx]
        p_ref = np.bincount(idx,weights=obs_sign<0)[idx]/counts[idx]
        vals = {}
        for k in MODELS:
            if k not in v: continue
            z = v[k].to_numpy()
            match = np.where(z>0,p_alt,p_ref)
            success = z*obs_sign>0
            signed_any = np.where(z>0,ca,cr)
            wrong_any = np.where(z>0,cr,ca)
            order = np.argsort(-abs(z),kind='stable')
            rates = b.top(z,{'success':success},[.01,.05])['success']
            vals[k] = rates
            if k=='lp' and cut==20 and label=='both':
                cuts = [.01,.05,.10,.25,.50,1.00]
                cumulative = b.top(z,dict(right=success,wrong=z*obs_sign<0,conflict=conflicting),cuts)
                sizes = np.ceil(b.m[:,None]*np.asarray(cuts)).astype(int)
                total = np.diff(sizes,axis=1,prepend=0)
                nums = {q:np.rint(np.diff(cumulative[q]*sizes,axis=1,prepend=0)) for q in cumulative}
                for h,limit in enumerate(cuts):
                    byrank.append(dict(first=sizes[0,h]-total[0,h]+1,last=sizes[0,h],
                                      bin_end=limit,n=total[0,h],
                                      right=int(nums['right'][0,h]),wrong=int(nums['wrong'][0,h]),
                                      conflicts=int(nums['conflict'][0,h]),
                                      **interval(safe(nums['right'][:,h],total[:,h]))))
            for j,f in enumerate([.01,.05]):
                size = int(np.ceil(f*len(v)))
                ix = order[:size]
                out.append(dict(set=label,min_depth=cut,n=len(v),total_hits=hit.sum(),
                         total_conflicts=conflicting.sum(),budget=f,model=k,k=size,hits=hit[ix].sum(),
                         correct=success[ix].sum(),expected=match[ix].sum(),
                         one=((signed_any[ix]==1)&(wrong_any[ix]==0)).sum(),
                         opposite=((signed_any[ix]==0)&(wrong_any[ix]>=2)).sum(),
                         conflicts=conflicting[ix].sum(),**interval(rates[:,j])))
        for k in vals:
            if k=='lp': continue
            for j,f in enumerate([.01,.05]):
                pairs.append(dict(set=label,min_depth=cut,budget=f,comparator=k,
                                  **interval(vals['lp'][:,j]-vals[k][:,j])))
    return out,pairs,byrank


def statistics(d):
    x = records()
    t,z = split(d,x)
    mean,sites,hits,changes,info = [],[],[],[],[]
    rho = count_inputs(d)[2]
    depths,ranking = [],[]
    for label,v in zip(COHORTS,[t,z]):
        obs = x.merge(v[KEY],on=KEY,how='inner',validate='many_to_one')
        print(label,'Qualifying observations',len(obs),flush=True)
        b = Blocks(v)
        n = v.n.to_numpy()
        y = smoothed_log_ratio(v.c_ref.to_numpy(),v.c_alt.to_numpy())
        w = n/(1+(n-1)*rho)
        for lo,hi in [(10,20),(20,50),(50,100),(100,10**10),(20,10**10)]:
            sub = (n>=lo)&(n<hi)
            blocks = Blocks(v.loc[sub])
            res = blocks.corr(v.lp.to_numpy()[sub],y[sub],w[sub])
            depths.append(dict(set=label,start=lo,end=hi,n=int(sub.sum()),blocks=blocks.size,
                               **interval(res)))
        for name in ('lp','local'):
            p = v[name].to_numpy()
            sel = np.flatnonzero(n>=20)
            k = int(np.ceil(len(sel)*.01))
            ix = sel[np.argsort(-abs(p[sel]),kind='stable')[:k]]
            good = abs(y)>=.4
            info.append(dict(set=label,model=name,n=len(v),blocks=b.size,depth=np.median(n),
                        obs=len(obs),tissues=obs.tissue.nunique(),experiments=obs.experiment.nunique(),
                        strong=good[sel].sum(),eligible=len(sel),k=k,hit=good[ix].sum(),
                        correct=int((good[ix]&(y[ix]*p[ix]>0)).sum()),**interval(b.corr(p,y,w))))
        u,vv = share_table(v,obs,label)
        mean.extend(u)
        sites.extend(vv)
        a,c,r = calls(v,obs,label)
        ranking.extend(r)
        hits.extend(a)
        changes.extend(c)
    for r,n in [(ranking,'tissue_rank'),(depths,'depth_panels'),(mean,'tissue_share'),(sites,'tissue_detail'),(hits,'tissue_hits'),
                (changes,'tissue_contrasts'),(info,'tissue_panels')]:
        dump(r,n)


if __name__ == '__main__':
    statistics(augmented())
