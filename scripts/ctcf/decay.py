"""LazyPass for allelic CTCF counts. All sums refer to a fixed input window.

The dense implementation applies each position matrix once per strand and
uses two running sums for allele-independent context. The focal implementation
uses literal sums, independently of the recurrence, for fitting and verification.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.signal import lfilter

from lazypass.affinity import alignments, site_scores, fit_count_function


def placements(seqs,alt,matrix,p):
    """Three alignment sets: overlapping reference, overlapping alternate, flanks."""
    e,ea,dist,hit = site_scores(seqs,alt,matrix,p)
    keep = np.ones(len(dist),bool)
    keep[hit] = False
    def pack(x,d):
        return np.ascontiguousarray(x.reshape(len(e),-1)),np.repeat(np.abs(d),2)
    return pack(e[:,hit],dist[hit]),pack(ea,dist[hit]),pack(e[:,keep],dist[keep])


def mass(theta,term,gradient=False):
    """Sum oriented weights and optionally differentiate w.r.t. the log parameters.

    theta = (log floor, motif midpoint, log temperature, log distance scale).
    """
    e,d = term
    if e.shape[1]==0:
        return np.zeros(len(e)), np.zeros((len(e),4)) if gradient else None
    _,tau,lt,ll = theta
    scale = np.exp(-lt)
    x = (e-tau)*scale
    z = expit(x)
    h = d*np.exp(-ll)
    w = np.exp(-h)
    out = z@w
    if not gradient:
        return out,None
    g = np.zeros((len(e),4))
    g[:,3] = z@(h*w)
    z *= 1-z
    g[:,1] = -scale*(z@w)
    z *= x
    g[:,2] = -(z@w)
    return out,g


def evaluate(theta,terms,flanks=True,gradient=False):
    """Calculate the two-allele log ratio, Jacobian and three mass contributions."""
    r,gr = mass(theta,terms[0],gradient)
    a,ga = mass(theta,terms[1],gradient)
    if flanks:
        f,gf = mass(theta,terms[2],gradient)
    else:
        f,gf = np.zeros_like(r),np.zeros((len(r),4))
    b = np.exp(theta[0])
    common = b+f
    logratio = np.log(common+a)-np.log(common+r)
    if not gradient:
        return logratio,None,(r,a,f)
    gf[:,0] = b
    jac = (gf+ga)/(common+a)[:,None]-(gf+gr)/(common+r)[:,None]
    return logratio,jac,(r,a,f)


def learn(terms,cr,ca,rho,flanks=True,init=None):
    """Fit bounded physical scales on training counts. No locus-specific weights."""
    bounds = [(-9.,3.),(-35.,2.),(np.log(.12),np.log(8.)),(np.log(2.),np.log(500.))]
    if not flanks:
        bounds[3] = (np.log(500.),np.log(500.))
    if init is None:
        init = [-2.,-9.,0.,np.log(50.)]
    def fn(theta):
        z,j,_ = evaluate(theta,terms,flanks,True)
        return z,j
    return fit_count_function(fn,[init],bounds,cr,ca,rho)


def predict(seqs,alt,matrix,p,theta,batch=1024):
    """Batched direct evaluation for many observed variant windows."""
    rows = []
    for i in range(0,len(seqs),batch):
        terms = placements(seqs[i:i+batch],alt[i:i+batch],matrix,p)
        y,_,(r,a,f) = evaluate(theta,terms)
        rows.append(np.column_stack([y,r,a,f]))
    return np.vstack(rows)


def flank_sums(weights,L,width,decay):
    """All non-overlapping placements, including both strands in weights."""
    if len(weights)!=L-width+1 or not 0<decay<=1:
        raise ValueError('Incompatible window length or decay')
    f = np.zeros(L)
    # At p the nearest unaffected start on the left is p-width. The
    # corresponding one on the right is p+1. Both are (width+1)/2 away.
    if L>width:
        f[width:] = lfilter([1.],[1.,-decay],weights)[:-1]
        f[:-width] += lfilter([1.],[1.,-decay],weights[::-1])[-2::-1]
        f *= decay**((width+1)/2)
    return f


def scan(seq,matrix,theta,return_parts=False):
    """Return an L by 4 log-odds map (ACGT columns), with the unchanged score zero.

    For an L-base input and w-row motif, time is O(Lw) and working storage O(L)
    for a fixed four-letter alphabet. No alternate sequence is materialized.
    """
    L,w = len(seq),len(matrix)
    logb,tau,lt,ll = theta
    rate,decay = np.exp(-lt),np.exp(-np.exp(-ll))
    e = alignments(seq[None],matrix)[0]
    mass0 = expit((e-tau)*rate).sum(axis=1)
    f = flank_sums(mass0,L,w,decay)
    v = np.zeros((L,4))
    for o,m in enumerate((matrix,matrix[::-1,::-1])):
        for j,row in enumerate(m):
            sl = slice(j,L-w+1+j)
            change = row-row[seq[sl],None]
            kernel = decay**abs(j-(w-1)/2)
            v[sl] += kernel*expit((e[:,o,None]+change-tau)*rate)
    logs = np.log(np.exp(logb)+f[:,None]+v)
    y = logs-logs[np.arange(L),seq,None]
    return (y,v,f) if return_parts else y
