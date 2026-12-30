"""Exact top-k selection when scoring one substitution in each of many windows."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .affinity import encode, alignments, site_scores


@dataclass(frozen=True)
class Ranked:
    """Indices into the input and corresponding scores in decreasing absolute order."""
    index: np.ndarray
    log_odds: np.ndarray
    focal: np.ndarray
    evaluated: int
    total: int
    threshold: float


def shortlist(model, sequences, positions, alternates, k, *, prune=True, batch=512):
    """Rank known SNVs exactly, using full neighbourhoods only where necessary.

    All windows must include radius + floor((m-1)/2) bases on each side of the
    zero-based focal position. Windows can have different lengths. Stable ties
    keep input order. Use model.scan for dense scores or truncated windows.
    """
    n = len(sequences)
    m = len(model.matrix)
    span = model.radius + (m-1)//2
    if len(positions)!=n or len(alternates)!=n or not 1<=k<=n or batch<1:
        raise ValueError('Require one SNV per window, a positive batch size and 1 <= k <= N')
    if not isinstance(k,(int,np.integer)) or not isinstance(batch,(int,np.integer)):
        raise TypeError('k and batch must be integers')
    windows = []
    for x,p in zip(sequences,positions):
        if p<span or p+span>=len(x):
            raise ValueError(f'Top-k mode needs {span} bases on each side of the SNV')
        windows.append(x[p-span:p+span+1].upper())
    seq = encode(windows)
    alt = encode([b.upper() for b in alternates])
    if alt.shape!=(n,1) or np.any(seq[:,span]==alt[:,0]):
        raise ValueError('Expected one distinct alternate base per window')
    ref_sum, alt_sum = np.empty((2,n))
    for lo in range(0,n,batch):
        b = slice(lo,lo+batch)
        x = seq[b,span-m+1:span+m]
        ref,mut,_,_ = site_scores(x,alt[b,0],model.matrix,m-1)
        ref_sum[b] = np.exp(ref).sum(axis=(1,2))
        alt_sum[b] = np.exp(mut).sum(axis=(1,2))
    focal = model.signal(alt_sum)-model.signal(ref_sum)
    full = np.full(n,np.nan)
    def evaluate(ix):
        for start in range(0,len(ix),batch):
            j = ix[start:start+batch]
            total = np.zeros(len(j))
            if span>=m:
                for region in (slice(0,span),slice(span+1,None)):
                    w = alignments(seq[j,region],model.matrix)
                    total += np.exp(w).sum(axis=(1,2))
            full[j] = model.signal(alt_sum[j]+total)-model.signal(ref_sum[j]+total)
    if prune and k<n:
        order = np.argsort(-np.abs(focal),kind='stable')
        # A prefix of k always has to be visited. Thereafter process small
        # batches and maintain only the k largest magnitudes seen so far.
        evaluate(order[:k])
        best = np.abs(full[order[:k]])
        threshold = float(best.min())
        start = k
        guard = 64*np.finfo(float).eps*(1+model.scale*(model.logU-model.logB))
        while start<n and abs(focal[order[start]])>=threshold-guard:
            more = order[start:start+min(batch,32)]
            more = more[np.abs(focal[more])>=threshold-guard]
            evaluate(more)
            best = np.partition(np.r_[best,np.abs(full[more])],-k)[-k:]
            threshold = float(best.min())
            start += len(more)
    else:
        threshold = 0.
        evaluate(np.arange(n))
    checked = np.flatnonzero(np.isfinite(full))
    ranked = checked[np.argsort(-np.abs(full[checked]),kind='stable')[:k]]
    return Ranked(ranked,full[ranked],focal[ranked],len(checked),n,threshold)
