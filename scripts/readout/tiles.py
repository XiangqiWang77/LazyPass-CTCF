"""Relocate labeled SNVs across 510-bp windows and test a fixed genome tiling."""
from __future__ import annotations
import argparse
import time
import numpy as np
import pandas as pd
from lazypass import DATA_ROOT
from lazypass.readout import targets
from .fit import CACHE, counts, sign_inputs
from .metrics import dump, Blocks, summary

POSITIONS = (0,5,16,32,64,128,255,381,445,477,493,504,509)


def test_cases():
    d = counts()
    return d[d.split.isin(('test','reserve'))].copy().reset_index(drop=True)


def prepare():
    from pyfaidx import Fasta
    d = test_cases()
    fa = Fasta(str(DATA_ROOT/'genomes/hg38.fa'),rebuild=False)
    seqs = []
    valid = []
    for i,(chrom,p,seq) in enumerate(d[['chrom','pos0','seq_ref']].itertuples(index=False,name=None)):
        if p<509 or p+510>len(fa[chrom]):continue
        x = str(fa[chrom][p-509:p+510]).upper()
        assert x[254:764]==seq
        if set(x)<=set('ACGT'):
            valid.append(i)
            seqs.append(x)
    fa.close()
    # The same matched set will be used throughout, including at both edges.
    print('Valid 1,019-base windows',len(valid),'of',len(d),flush=True)
    np.savez(CACHE/'tiling.npz',signature=sign_inputs(d),index=valid,sequences=np.asarray(seqs,'S1019'))


def scan(batch):
    import torch
    from .scan import Scanner, ids
    torch.backends.cuda.matmul.allow_tf32 = False
    data = test_cases()
    with np.load(CACHE/'tiling.npz') as a:
        assert str(a['signature'])==sign_inputs(data)
        index = a['index']
        context = a['sequences'].astype(str)
    d = data.iloc[index].reset_index(drop=True)
    result = {}
    pos = d.pos0.to_numpy()
    target = np.array(['ACGT'.index(a) for a in d.alt])
    with torch.inference_mode():
        g = Scanner()
        print(torch.cuda.get_device_name(),len(d),'SNVs',flush=True)
        def score(s):
            x=ids(g.tok,s)
            return torch.cat([g.dense(x[i:i+batch]).cpu() for i in range(0,len(s),batch)]).numpy()
        for j in POSITIONS:
            seqs=[s[509-j:1019-j] for s in context]
            z=score(seqs)
            result['j'+str(j)] = z[np.arange(len(d)),j,target]
            print('position',j,'mean score',result['j'+str(j)].mean(),flush=True)
        for step in (510,256):
            trim=(510-step)//2
            j=(pos-trim)%step+trim
            starts = pos-j
            unique,first,inverse = np.unique(np.array(
                [c+'_'+str(start) for c,start in zip(d.chrom,starts)]),
                return_index=True,return_inverse=True)
            seqs=[context[i][509-j[i]:1019-j[i]] for i in first]
            assert all(seqs[k]==s[509-h:1019-h] for s,h,k in zip(context,j,inverse))
            z = score(seqs)
            result['t'+str(step)] = z[inverse,j,target]
            result['n'+str(step)] = np.bincount(inverse)
            print('step',step,len(seqs),'windows',flush=True)
    np.savez(CACHE/'positions.npz',index=index,signature=sign_inputs(data),**result)


def evaluate(file=CACHE/'positions.npz', name='positions'):
    data=test_cases()
    with np.load(file) as a, np.load(CACHE/'extended.npz') as ext:
        assert str(a['signature'])==sign_inputs(data)
        d=data.iloc[a['index']].copy()
        y,w=targets(d.c_ref,d.c_alt,float(ext['rho']))
        b=Blocks(d)
        x=a['j255']
        rows=[]
        for tag in ['j'+str(j) for j in POSITIONS]+['t510','t256']:
            score=a[tag]
            group=tag[0]=='t'
            n=a['n'+tag[1:]] if group else np.ones(len(d),int)
            rows.append(dict(design='grid' if group else 'shift',position=int(tag[1:]),n=len(d),
                        windows=len(n),multi=(n>1).sum(),variants_shared=n[n>1].sum(),
                        **summary(b.corr(score,y,w),'wr'),**summary(b.corr(score,x),'agreement'),
                        mae=np.mean(abs(score-x))))
        dump(rows,name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('prepare','scan','evaluate'))
    p.add_argument('--batch',type=int,default=128)
    a=p.parse_args()
    if a.task=='prepare':prepare()
    if a.task=='scan':scan(a.batch)
    if a.task=='evaluate':evaluate()
