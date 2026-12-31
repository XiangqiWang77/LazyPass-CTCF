"""Evaluate the conditioned readout at known variants under shifted and tiled inputs."""
from __future__ import annotations
import argparse
import numpy as np

from lazypass.affinity import encode, summarize_sites
from lazypass.context import (CTContext, PROFILES, RADIUS, codes, changes, run_terms,
                              motif_change, multipliers, window_state)
from .confirm import ROOT
from .fit import CACHE, sign_inputs
from .tiles import POSITIONS, test_cases


def windows(d,context):
    for j in POSITIONS:
        seqs=[s[509-j:1019-j] for s in context]
        yield 'j'+str(j),seqs,np.arange(len(d)),np.full(len(d),j)
    pos=d.pos0.to_numpy()
    for step in (510,256):
        trim=(510-step)//2
        j=(pos-trim)%step+trim
        _,first,inverse=np.unique([c+'_'+str(k) for c,k in zip(d.chrom,pos-j)],
                                 return_index=True,return_inverse=True)
        seqs=[context[i][509-j[i]:1019-j[i]] for i in first]
        assert all(seqs[k]==s[509-h:1019-h] for s,h,k in zip(context,j,inverse))
        yield 't'+str(step),seqs,inverse,j


def inputs():
    data=test_cases()
    with np.load(CACHE/'tiling.npz') as a:
        assert str(a['signature'])==sign_inputs(data)
        index=a['index']
        context=a['sequences'].astype(str)
    return data.iloc[index].reset_index(drop=True),index,context,sign_inputs(data)


def prepare():
    """Calculate the sequence terms for each position. The context windows stay fixed."""
    head=CTContext.load()
    d,index,context,sig=inputs()
    ref=codes(''.join(d.ref))
    alt=codes(''.join(d.alt))
    group=changes(ref,alt)
    result={}
    for tag,seqs,inverse,position in windows(d,context):
        z=encode(seqs)[inverse]
        i=np.arange(len(d))
        np.testing.assert_array_equal(z[i,position],ref)
        def run(b):
            x=np.arange(z.shape[1])
            match=(z==b[:,None])
            left=np.max(np.where(~match&(x<position[:,None]),x,-1),axis=1)
            right=np.min(np.where(~match&(x>position[:,None]),x,z.shape[1]),axis=1)
            return right-left-1
        s=[]
        for name in PROFILES:
            a=np.empty((len(z),3))
            for j in np.unique(position):
                mask=position==j
                value=summarize_sites(z[mask],alt[mask],head.matrices[name],int(j),radii=(RADIUS,))
                r,v=[np.logaddexp(value[k],value['f'+str(RADIUS)]) for k in ('r','a')]
                a[mask]=motif_change(name,r,v)
            s.append(a)
        length=run(alt)
        u=np.column_stack([*s,run_terms(length,run(ref),alt,ref)])
        result[tag]=np.column_stack([u,multipliers(u,length)])
        print(tag,len(seqs),flush=True)
    np.savez(ROOT/'tile_terms.npz',index=index,signature=sig,group=group,**result)


def scan(batch):
    import torch
    from .scan import Scanner,ids
    torch.backends.cuda.matmul.allow_tf32=False
    head=CTContext.load()
    d,index,context,sig=inputs()
    results={}
    with torch.inference_mode(),np.load(ROOT/'tile_terms.npz') as terms:
        assert str(terms['signature'])==sig and np.array_equal(terms['index'],index)
        encoder=Scanner()
        for tag,seqs,inverse,position in windows(d,context):
            x=ids(encoder.tok,seqs)
            state=np.empty((len(d),256))
            for start in range(0,len(x),batch):
                h=encoder.reference(x[start:start+batch])
                take=(inverse>=start)&(inverse<start+len(h))
                i=torch.as_tensor(inverse[take]-start,device=h.device)
                j=torch.as_tensor(position[take],device=h.device)
                state[take]=window_state(h[i,j].cpu().numpy())
            v=terms[tag]
            results[tag]=head.evaluate(state,v[:,:-2],v[:,-2:],terms['group'])
            if tag.startswith('t'):
                results['n'+tag[1:]]=np.bincount(inverse)
            print(tag,len(seqs),np.mean(results[tag]),flush=True)
    np.savez(ROOT/'positions.npz',index=index,signature=sig,**results)


if __name__=='__main__':
    from .tiles import evaluate
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='+',choices=('prepare','scan','evaluate'))
    parser.add_argument('--batch',type=int,default=128)
    args=parser.parse_args()
    for task in args.tasks:
        if task=='prepare':
            prepare()
        elif task=='scan':
            scan(args.batch)
        else:
            evaluate(ROOT/'positions.npz','context_positions')
