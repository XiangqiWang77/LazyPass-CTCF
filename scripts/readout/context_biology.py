"""Sequence interpretation of frozen CTCF predictions and equal-budget comparisons."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

from lazypass.affinity import alignments
from lazypass.context import CTContext
from scripts.ctcf.bootstrap import safe
from .alternatives import codes, gaps
from .budget import Ordered
from .confirm import ROOT
from .context_eval import MAIN, make_panel
from .context_fit import common, predictions, load_parameters
from .fit import counts, sign_inputs
from .metrics import Blocks, panel, cohort, summary, dump, metrics


def motif_map(d,x,scores):
    """Orient distinct H11 placements before tallying alleles or averaging scores."""
    m = CTContext.load().matrices['H11']
    k = len(m)
    starts = np.arange(510-k+1)
    starts = starts[abs(starts+(k-1)/2-255)<=100]
    best = []
    for i in range(0,len(d),512):
        s = alignments(x[i:i+512],m)[:,starts]
        best.append(s.reshape(len(s),-1).argmax(axis=1))
    top = np.concatenate(best)
    start = starts[top//2]
    rev = top%2
    # Choose the most central view of each placement, before ranking by affinity.
    loc = pd.DataFrame(dict(chrom=d.chrom.to_numpy(),pos0=d.pos0.to_numpy()+start-255,
                            distance=abs(start+(k-1)/2-255)))
    selected = loc.sort_values('distance',kind='stable').drop_duplicates(['chrom','pos0']).index.to_numpy()
    positions = start[:,None]+np.where(rev[:,None],np.arange(k)[::-1],np.arange(k))
    index = np.arange(len(d))[:,None]
    bases = x[index,positions]
    ref = np.where(rev[:,None],3-bases,bases)
    strengths = m[np.arange(k),ref].sum(axis=1)
    order = np.argsort(-strengths[selected],kind='stable')
    n = len(selected)
    keep = selected[order[:int(np.ceil(n/4))]]
    seq = ref[keep]
    y = scores[keep[:,None],positions[keep]].astype(float)
    y[rev[keep]==1] = y[rev[keep]==1,:,::-1]
    np.testing.assert_array_equal(np.take_along_axis(y,seq[:,:,None],axis=2),0.)
    profile = []
    for j in range(k):
        for a,base in enumerate('ACGT'):
            take = seq[:,j]!=a
            z = y[take,j,a]
            profile.append(dict(position=j+1,base=base,unique=n,n=len(keep),
                                reference_count=(~take).sum(),valid=len(z),
                                mean=z.mean() if len(z) else np.nan,
                                median=np.median(z) if len(z) else np.nan,
                                lower=np.quantile(z,.25) if len(z) else np.nan,
                                upper=np.quantile(z,.75) if len(z) else np.nan))
    dump(profile,'context_motif_profile')


def dense():
    d = counts()
    d = d[d.split.isin(['test','reserve'])].reset_index(drop=True)
    with np.load(ROOT/'maps.npz') as a:
        assert str(a['signature'])==sign_inputs(d)
        values = a['maps']
    x = codes(d.seq_ref)
    assert values.shape==(len(d),510,4) and np.isfinite(values).all()
    gaps(d,x,values,prefix='context_')
    motif_map(d,x,values)


def breakdown():
    """Relate a motif-only readout to data and to each predictor, by direction."""
    full = make_panel()
    grouped,association,overlap,ranked,along,lengths,density,membership = [],[],[],[],[],[],[],[]
    val,q = common(('val',))
    first = cohort(panel(False)[0],'val')
    assert sign_inputs(val)==sign_inputs(first)
    for key,v in predictions(q,load_parameters()).items():
        first[key]=v

    for name in ('val',*MAIN,'outside'):
        g = first if name=='val' else cohort(full,name)
        models = [m for m in ('tied','motif','motifs','runs','fixed','context','cnn','deep','plus_cnn')
                  if m in g and g[m].notna().all()]
        b = Blocks(g)
        for base in ('motif','runs','tract'):
            if base not in g or g[base].isna().any():
                continue
            r = b.corr(g[models].to_numpy(),g[base],g.w)
            for j,m in enumerate(models):
                association.append(dict(panel=name,n=len(g),base=base,model=m,
                                        **summary(r[:,j],'wr')))
        score = g.motif.to_numpy()
        # Scores exactly on the boundaries are grouped with larger magnitudes.
        groups = np.sign(score).astype(int)*np.searchsorted([.02,.1,.4],abs(score),side='right')
        for i in range(-3,4):
            take = groups==i
            if not take.any():
                continue
            sub = g[take]
            v = Blocks(sub)
            def average(key):
                return summary(safe(v.total(sub.w*sub[key]),v.total(sub.w)),key)
            values = dict(panel=name,level=i,n=len(sub),blocks=v.size,long=int(sub.run_alt.ge(6).sum()),
                          negative=int(sub.y.le(-2).sum()),positive=int(sub.y.ge(2).sum()),
                          below=int(sub.y.lt(0).sum()),above=int(sub.y.gt(0).sum()),**average('y'))
            for m in models:
                values.update(average(m))
            grouped.append(values)
        for i,sub in g.groupby(np.searchsorted([2,3,4,5,6,8,10],g.run_alt,side='right')):
            b = Blocks(sub)
            values = dict(panel=name,level=i,n=len(sub),blocks=b.size)
            for key in ['y',*models]:
                values.update(summary(safe(b.total(sub.w*sub[key]),b.total(sub.w)),key))
            lengths.append(values)
        # Joint variation in predicted motif change and alternate-run length.
        for key,mask in [('loss',score<=-.4),('middle',abs(score)<.4),('gain',score>=.4)]:
            for label,cut in [('long',g.run_alt.ge(6)),('short',g.run_alt.lt(6))]:
                u=g[cut&mask]
                overlap.append(dict(panel=name,motif=key,run=label,n=len(u),
                                    negative=int((u.y<=-2).sum()),positive=int((u.y>=2).sum())))
        if name=='val':
            continue
        hit = g.y.le(-2).to_numpy()
        long = g.run_alt.ge(6).to_numpy()
        for m in models:
            q = Ordered(g[m])
            # Include complete ties proportionately across the curve.
            for k in sorted(set([*range(25,501,25),int(np.ceil(len(g)/100))])):
                take = q.take(np.ones(len(g)),k)
                ranked.append(dict(panel=name,model=m,n=len(g),budget=k,cases=take[hit].sum(),
                                   total=hit.sum(),opposite=take[g.y.ge(2)].sum(),
                                   long_cases=take[long&hit].sum(),run=take[long].sum(),
                                   motif_loss=take[score<=-.4].sum()))
        # Fixed ordering at the 1% boundary for list membership.
        k = int(np.ceil(len(g)/100))
        sets = {m:np.argsort(g[m].to_numpy(),kind='stable')[:k] for m in models}
        from .lists import flags
        include=['tied','motif','context']
        marks=np.column_stack([flags(g[m],k) for m in include])
        for mask in range(1,8):
            keys = (mask>>np.arange(3))&1
            take = (marks==keys).all(axis=1)
            membership.append(dict(panel=name,budget=k,**dict(zip(include,keys)),
                                   n=int(take.sum()),cases=int((take&hit).sum()),
                                   long=int((take&long).sum())))
        grid = np.arange(-8.,8.001,.05)
        for m in include:
            y=g.y.to_numpy()[sets[m]]
            h=.22
            pdf=np.exp(-.5*((grid[:,None]-y)/h)**2).mean(1)/(np.sqrt(2*np.pi)*h)
            lo,med,hi=np.quantile(y,[.25,.5,.75])
            for v,p in zip(grid,pdf):
                density.append(dict(panel=name,model=m,x=v,density=p,n=k,q1=lo,median=med,
                                    q3=hi,bandwidth=h))
        for m in models:
            for p in models:
                same = np.intersect1d(sets[m],sets[p])
                along.append(dict(panel=name,model=m,other=p,budget=k,n=len(same),
                                  cases=hit[same].sum(),long=long[same].sum()))
    dump(grouped,'context_direction')
    dump(lengths,'context_lengths')
    dump(association,'context_association')
    dump(overlap,'context_joint')
    dump(ranked,'context_yield')
    dump(along,'context_overlap')
    dump(density,'context_density')
    dump(membership,'context_lists')


def recurrence(include_reference=True):
    models=['tied','motif','motifs','runs','fixed','context','paired','cnn','deep',
            'plus_cnn','plus_deep','neural_pair']
    if include_reference:
        models.append('refcnn')
    data=make_panel(['refcnn'] if include_reference else [])
    g=cohort(data,'both')
    dump(recurrence_rows(g,models),'context_recurrence')


def recurrence_rows(g,models):
    from .audit import bootstrap_yield, tissue_hits
    from .ranking import rank_stats
    multi=tissue_hits(g)
    assert len(multi)==7207 and (multi.hits>=2).sum()==143
    rows=[]
    for target,t,hit in [('pooled',g,g.y<=-2),('recurrent',multi,multi.hits>=2)]:
        b=Blocks(t)
        base=bootstrap_yield(b,t.context,hit)
        for model in models:
            prec=bootstrap_yield(b,t[model],hit)
            v=next(item for item in rank_stats(t[model],hit,~hit) if item['fraction']==.01)
            np.testing.assert_allclose(prec[0],v['precision'],atol=1e-10)
            rows.append(dict(target=target,model=model,events=int(hit.sum()),n=len(t),
                             k=v['budget'],cases=v['cases'],recall=v['recall'],ap=v['ap'],
                             **summary(prec,'precision'),**summary(base-prec,'delta')))
    return rows


def paired():
    """Paired uncertainty of fixed equal means, plus uncertainty for the next 200 sites."""
    data = make_panel(['cnn','deep','refcnn'])
    scores,changes,budget = [],[],[]
    for name in MAIN:
        g = cohort(data,name)
        b = Blocks(g)
        metrics(scores,changes,g,['plus_cnn','context','cnn','deep','plus_deep','neural_pair','fixed_cnn','fixed_deep'],
                dict(panel=name),key='plus_cnn')
        metrics([],changes,g,['plus_deep','neural_pair','fixed_deep','deep'],
                dict(panel=name),key='plus_deep')
        # Use the same 200-site budget across resamples, resolving ties by average yield.
        k = 200
        hit = np.asarray(g.y<=-2)
        picked = {}
        for model in ('context','tied','motif','fixed','refcnn','cnn','deep','plus_cnn','plus_deep','neural_pair','fixed_cnn','fixed_deep'):
            q = Ordered(g[model])
            picked[model] = np.array([q.take(draw[b.bid],k)[hit].sum() for draw in b.draws])
        for model,v in picked.items():
            budget.append(dict(panel=name,model=model,n=len(g),budget=k,
                          **summary(v,'hits'),**summary(picked['context']-v,'delta')))
    dump(changes,'context_mixtures')
    dump(budget,'context_200')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    tasks = dict(breakdown=breakdown,dense=dense,paired=paired,recurrence=recurrence,
                 initial=lambda:recurrence(False))
    p.add_argument('steps',nargs='+',choices=tasks)
    for step in p.parse_args().steps:
        tasks[step]()
