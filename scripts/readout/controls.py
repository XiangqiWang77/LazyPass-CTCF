"""Sequence controls and an independent check of the fitted ridge equations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solve

from lazypass.constants import revcomp, SNV_CLASSES
from lazypass.readout import Readout, targets, canonical, predict_path, PENALTIES
from .fit import CACHE, OUT, dataset, sign_inputs, select


def length(seq,base,center=255):
    """Length of the homopolymer containing the indicated allele at center."""
    left, right = seq[:center],seq[center+1:]
    return 1+len(left)-len(left.rstrip(base))+len(right)-len(right.lstrip(base))


def annotate(d):
    """For the two possible alleles, count the adjacent copies of that allele."""
    for k in ['ref','alt']:
        d['run_'+k] = [length(s,b) for s,b in zip(d.seq_ref,d[k])]
    d['gc'] = d.seq_ref.str.slice(230,281).str.count('[CG]')/51.
    d['to_gc'] = d.alt.isin(['C','G'])
    d['transition'] = d.snv_idx.isin([1,5,6,10])
    d['type'] = np.array(SNV_CLASSES)[d.snv_idx]
    d['pair'] = np.array(SNV_CLASSES)[np.minimum(d.snv_idx,11-d.snv_idx)]
    return d


def designs(d):
    """Reference-oriented controls. Use the same six slope groups as LazyPass."""
    seqs = [s[245:266] if c<6 else revcomp(s[245:266]) for s,c in zip(d.seq_ref,d.snv_idx)]
    codes = np.frombuffer(''.join(seqs).encode(),np.uint8).reshape(-1,21)
    z = np.searchsorted(np.frombuffer(b'ACGT',np.uint8),codes)
    yield 'gc',d.gc.to_numpy()[:,None]
    yield 'onehot',np.eye(4,dtype=np.float32)[np.delete(z,10,axis=1)].reshape(len(z),80)
    kmer = z[:,[8,9,11,12]]@np.array([64,16,4,1])
    yield 'pentamer',np.eye(256,dtype=np.float32)[kmer]
    # Indicator thresholds allow the associations to differ at each tract length.
    z = d[['run_ref','run_alt']].to_numpy()
    yield 'tract',(z[:,:,None]>=np.arange(2,11)).reshape(len(d),18).astype(float)


def controls(d,sig,rho):
    y,w = targets(d.c_ref,d.c_alt,rho)
    tr,va = [d.split.eq(k).to_numpy() for k in ('train','val')]
    c = d.snv_idx.to_numpy()
    alt = np.minimum(c,11-c)
    predictions,results = {},[]
    for name,x in designs(d):
        beta,b,penalty,risk,seconds = select(x,alt,y,w,tr,va)
        predictions[name] = predict_path(x,alt,beta,b)
        for a,v in zip(PENALTIES,risk):
            results.append(dict(model=name,penalty=a,mse=v,best=int(a==penalty)))
        print(name,'penalty',penalty,'validation error',min(risk),flush=True)
    pd.DataFrame(results).to_csv(OUT/'control_paths.csv',index=False,float_format='%.12g')
    np.savez(CACHE/'controls.npz',**predictions,signature=sig)


def check(d,features,rho):
    """Solve the full weighted normal equations, intercept included, by Cholesky."""
    y,w = targets(d.c_ref,d.c_alt,rho)
    head = Readout.load()
    x,c = canonical(features('ref'),d.snv_idx.to_numpy())
    lam = float(pd.read_csv(CACHE/'extended.csv').query("model=='tied' and best==1").penalty.iloc[0])
    rows = []
    for k in range(6):
        use = (c==k)&d.split.eq('train').to_numpy()
        # The last column is a free intercept. Use a second algebraic route.
        design = np.column_stack((x[use],np.ones(use.sum())))
        q = design.T*w[use]
        gram = q@design
        gram[np.diag_indices(len(gram)-1)] += lam
        rhs = q@y[use]
        beta = solve(gram,rhs,assume_a='pos')
        stored = np.r_[head.weight[k],head.bias[k]]
        discrepancy = np.linalg.norm(stored-beta)/np.linalg.norm(beta)
        residual = np.linalg.norm(gram@stored-rhs)/np.linalg.norm(rhs)
        p = x[c==k].astype(float)@(stored[:-1]-beta[:-1])+(stored[-1]-beta[-1])
        tested = int((c==k).sum())
        rows.append(dict(pair=SNV_CLASSES[k],n_fit=use.sum(),n_checked=tested,
                         coefficient_error=discrepancy,residual=residual,score_error=np.max(abs(p))))
    frame = pd.DataFrame(rows)
    print('Largest discrepancy',frame.score_error.max(),'relative residual',frame.residual.max())
    assert frame.score_error.max()<1e-7 and frame.residual.max()<1e-8
    frame.to_csv(OUT/'normal_equations.csv',index=False,float_format='%.12g')


def main():
    d,features = dataset()
    outside = pd.read_parquet(CACHE/'outside.parquet')
    with np.load(CACHE/'extended.npz') as z:
        assert sign_inputs(d)==str(z['signature'])
        rho = float(z['rho'])
    check(d,features,rho)
    q = pd.concat((d,outside),ignore_index=True)
    controls(annotate(q),sign_inputs(q),rho)


if __name__=='__main__':
    main()
