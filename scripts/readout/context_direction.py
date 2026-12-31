"""Review both tails, the identity of an edit, and within-tissue motif direction."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

from lazypass.context import CTContext, codes, map_terms
from scripts.ctcf.tissues import KEY
from lazypass import DATA_ROOT
from .confirm import ROOT
from .fit import sign_inputs
from .context_eval import MAIN, make_panel
from .metrics import Blocks, metrics, summary, dump, cohort, safe
from .ranking import rank_stats
from .audit import bootstrap_yield


def alternatives():
    """Hold the context fixed and compare the recorded ALT with the other two edits."""
    all_sites=make_panel()
    head=CTContext.load()
    output,contrasts,ranks=[],[],[]
    for name,panels in [('original',['both','alleledb']),('replicate',['replicate']),
                        ('additional',['additional'])]:
        d=all_sites[all_sites.split.isin(['test','reserve','alleledb'] if name=='original' else panels)]
        d=d.copy().reset_index(drop=True)
        file=ROOT/(name+'_edits.npz')
        basis=ROOT/(name+'_basis.npz')
        sig=sign_inputs(d)
        with np.load(basis) as z:
            assert str(z['signature'])==sig
            h=z['x']
        if file.exists():
            with np.load(file) as f:
                if str(f['signature'])!=sig:
                    raise ValueError('Edit map row order')
                scores=f['scores']
        else:
            t=np.empty((len(d),4,22))
            v=np.empty((len(d),4,2))
            c=np.empty((len(d),4),int)
            for j,seq in enumerate(d.seq_ref):
                terms,gates,groups=map_terms(seq,head.matrices)
                t[j],v[j],c[j]=terms[255],gates[255],groups[255]
                if (j+1)%5000==0:
                    print(name,j+1,flush=True)
            scores=head.evaluate(h,t,v,c)
            scores[np.arange(len(d)),codes(''.join(d.ref))]=0.
            np.savez(file,scores=scores,signature=sig)
        observed=scores[np.arange(len(d)),codes(''.join(d.alt))]
        np.testing.assert_allclose(d.context,observed,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(scores[np.arange(len(d)),codes(''.join(d.ref))],0.)
        d['three']=scores.sum(axis=1)/3
        d['others']=(scores.sum(axis=1)-observed)/2
        active=np.arange(4)!=codes(''.join(d.ref))[:,None]
        d['lowest']=observed==np.where(active,scores,np.inf).min(axis=1)
        d['highest']=observed==np.where(active,scores,-np.inf).max(axis=1)
        for p in panels:
            a=cohort(d,p)
            for part,q in [('all',a),('long',a[a.run_alt>=6]),('short',a[a.run_alt<6]),
                           ('large',a[a.motif.abs()>=.4])]:
                metric=metrics(output,contrasts,q,['context','three','others'],
                               dict(panel=p,group=part),key='context')
                print(p,part,len(q),np.round(metric[0],4),flush=True)
                for event,mask in [('negative',q.y<=-2),('positive',q.y>=2)]:
                    group=q[mask]
                    if len(group)==0:
                        continue
                    ranks.append(dict(panel=p,group=part,event=event,n=len(group),
                              lowest=int(group.lowest.sum()),highest=int(group.highest.sum())))
    dump(output,'context_alternatives')
    dump(contrasts,'context_alternative_changes')
    dump(ranks,'context_alternative_rank')


def tissue_counts(data):
    """Stream only the large-change rows in the three EN-TEx sets and verify pooled counts."""
    q=data[data.split.isin(['test','reserve','replicate','additional'])&(data.motif.abs()>=.4)]
    q=q.rename(columns={'reference':'reference_slope','ref':'reference'})
    keep=set(q[KEY].itertuples(index=False,name=None))
    assert len(keep)==len(q)
    rows=[]
    with (DATA_ROOT/'entex/hetSNVs_default_AS.tsv').open('rb') as handle:
        header=next(handle).decode().rstrip().split('\t')
        assert header[9:14]==['assay','cA','cC','cG','cT']
        for line in handle:
            if b'\tTF-ChIP-seq_CTCF\t' not in line:
                continue
            v=line.decode().rstrip().split('\t')
            r,b,c=[a.upper() for a in v[3:6]]
            if b==c or r not in (b,c):
                continue
            alt=c if r==b else b
            key=(v[0],int(v[1]),r,alt)
            if key in keep:
                rows.append((*key,v[8],*[int(v[10+'ACGT'.index(a)]) for a in (r,alt)]))
    d=pd.DataFrame(rows,columns=KEY+['tissue','cr','ca'])
    a=d.groupby(KEY+['tissue'],as_index=False)[['cr','ca']].sum()
    chk=q.merge(a.groupby(KEY,as_index=False)[['cr','ca']].sum(),on=KEY,validate='one_to_one')
    assert len(chk)==len(q)
    np.testing.assert_array_equal(chk[['c_ref','c_alt']].to_numpy(),chk[['cr','ca']].to_numpy())
    return a[a.cr+a.ca>=10].copy()


def tissue():
    data=make_panel()
    a=tissue_counts(data)
    rows=[]
    for tag in ('both','replicate','additional'):
        base=cohort(data,tag)
        base=base[base.motif.abs()>=.4].copy()
        source=base.rename(columns={'reference':'reference_slope','ref':'reference'})
        t=source[KEY+['run_alt','motif']].merge(a,on=KEY,validate='one_to_many')
        t['with_score']=((t.ca-t.cr)*t.motif>0).astype(int)
        t['against_score']=((t.ca-t.cr)*t.motif<0).astype(int)
        g=t.groupby(KEY,as_index=False).agg(wins=('with_score','sum'),losses=('against_score','sum'),
                  tissues=('cr','size'),length=('run_alt','first'),effect=('motif','first'))
        for threshold in [2,5]:
            q=g[g.tissues>=threshold]
            for kind,sub in [('all',q),('short',q[q.length<6])]:
                for direction,d in [('loss',sub[sub.effect<0]),('gain',sub[sub.effect>0])]:
                    if len(d)==0:
                        continue
                    b=Blocks(d)
                    majority=d.wins>d.losses
                    rows.append(dict(panel=tag,minimum=threshold,direction=direction,group=kind,
                        n=len(d),agree=int(majority.sum()),tied=int((d.wins==d.losses).sum()),
                        opposite=int((d.wins<d.losses).sum()),median_tissues=d.tissues.median(),
                        **summary(safe(b.total(majority),b.m),'fraction')))
    assert len(rows)==24
    dump(rows,'context_tissue_direction')


def tails():
    results=[]
    full=make_panel(['cnn','deep','refcnn'])
    keys=['context','tied','fixed','motif','paired','refcnn','cnn','deep']
    for panel in MAIN:
        d=cohort(full,panel)
        results.extend(tail_rows(d,panel,keys))
    dump(results,'context_tails')


def tail_rows(d,panel,keys):
    results=[]
    b=Blocks(d)
    for task,y,sign in [('positive',d.y,1),('magnitude',abs(d.y),0)]:
        hit=y>=2
        base=bootstrap_yield(b,-d.context if sign else -abs(d.context),hit)
        for m in keys:
            s=d[m] if sign else abs(d[m])
            v=next(t for t in rank_stats(-s,hit,y<=-2) if t['fraction']==.01)
            prec=bootstrap_yield(b,-s,hit)
            correct=(d[m]*d.y>0)&hit
            correct_yield=next(t for t in rank_stats(-s,correct,~correct) if t['fraction']==.01)
            results.append(dict(panel=panel,task=task,model=m,directional=correct_yield['cases'],
                        **v,precision_se=prec[1:].std(ddof=1),**summary(base-prec,'delta')))
    return results


if __name__=='__main__':
    tasks=dict(alternatives=alternatives,tissue=tissue,tails=tails)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('steps',nargs='+',choices=tasks)
    for step in cli.parse_args().steps:
        tasks[step]()
