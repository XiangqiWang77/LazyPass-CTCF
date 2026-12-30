"""Two-strand position-specific affinities and allelic count responses.

The site functions use zero-based indices. A site is always the same physical
base when changing strand, including in even-length sequences.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, expit, logsumexp
from scipy.optimize import minimize

from .solver import beta_binomial_logpmf

ABC = 'ACGT'
IDX = np.full(256,-1,dtype=np.int8)
IDX[[ord(b) for b in ABC]] = np.arange(4,dtype=np.int8)


def encode(seqs):
    """ACGT strings of equal length to an n by L integer array."""
    if not len(seqs) or not len(seqs[0]) or any(len(s)!=len(seqs[0]) for s in seqs):
        raise ValueError('Expected one or more nonempty, equal-length sequences')
    out = IDX[np.frombuffer(''.join(seqs).encode('ascii'),np.uint8)].reshape(len(seqs),-1)
    if out.min()<0:
        raise ValueError('Non-ACGT base in sequence')
    return out


def alignments(seqs, matrix):
    """Log affinity at each valid start, for both motif orientations."""
    n,L = seqs.shape
    w = len(matrix)
    if w>L:
        raise ValueError('Sequence shorter than matrix')
    y = np.zeros((n,L-w+1,2))
    for j in range(w):
        a = seqs[:,j:j+L-w+1]
        y[:,:,0] += matrix[j,a]
        y[:,:,1] += matrix[-1-j,3-a]
    return y


def offsets(L,w,p):
    if not 0<=p<L:
        raise ValueError('Focal site outside sequence')
    start = np.arange(L-w+1)
    return start+(w-1)*.5-p, np.nonzero((start<=p)&(p<start+w))[0]


def site_scores(seqs,alt,matrix,p):
    """Reference alignments and updated log scores at affected starts only."""
    if len(alt)!=len(seqs) or alt.min()<0 or alt.max()>3:
        raise ValueError('Invalid alternate allele vector')
    z = alignments(seqs,matrix)
    dist,hit = offsets(seqs.shape[1],len(matrix),p)
    ref = seqs[:,p,None]
    m = matrix[p-hit]
    rc = matrix[::-1,::-1][p-hit]
    j = np.arange(len(hit))
    delta = np.stack([a[j,alt[:,None]]-a[j,ref] for a in (m,rc)],axis=-1)
    return z, z[:,hit]+delta, dist, hit


def summarize_sites(seqs,alt,matrix,p,radii=(25,50,100,200),batch=768):
    """Accumulate matched reference and alternate evidence without cancellation.

    Includes all overlapping starts as well as optional flanking bands.
    """
    if any(radius<(len(matrix)-1)*.5 for radius in radii):
        raise ValueError('A radius would omit some affected positions')
    chunks = []
    for i in range(0,len(seqs),batch):
        x,xa,dist,hit = site_scores(seqs[i:i+batch],alt[i:i+batch],matrix,p)
        xr = x[:,hit]
        vals = dict(r=logsumexp(xr,axis=(1,2)),a=logsumexp(xa,axis=(1,2)),
                    max_r=xr.max((1,2)),max_a=xa.max((1,2)))
        best = np.maximum(xr,xa).reshape(len(xr),-1).argmax(1)
        strand = best%2
        j = p-hit[best//2]
        vals['position'] = np.where(strand==0,j,len(matrix)-1-j)
        vals['strand'] = strand
        vals['shift'] = (xa-xr).reshape(len(xr),-1)[np.arange(len(xr)),best]
        for radius in radii:
            flank = abs(dist)<=radius
            flank[hit]=False
            vals[f'f{radius}'] = logsumexp(x[:,flank],axis=(1,2))
        chunks.append(vals)
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def dense_log_affinity(seq,matrix,radius=None):
    """Return log affinities for all four alleles at each base of one window.

    Step 1 evaluates each two-strand window once. Step 2 accumulates up to
    w affected starts per position. If supplied, radius is the maximum distance
    from the focal position to a start's midpoint. Flanks are the unaffected
    starts within that band. No subtraction of nearly equal sums is needed.
    """
    L,w = len(seq),len(matrix)
    if radius is not None and radius<(w-1)*.5:
        raise ValueError('Radius must cover every overlapping alignment')
    v = alignments(seq[None],matrix)[0]
    out = np.zeros((L,4))
    for strand,M in enumerate([matrix,matrix[::-1,::-1]]):
        for j,m in enumerate(M):
            sl = slice(j,j+L-w+1)
            out[sl] += np.exp(v[:,strand,None]-m[seq[sl],None]+m)
    if radius is not None:
        # Direct convolution sums each flank separately. The complexity is
        # linear for fixed radius and fixed motif width.
        d = int(np.floor(radius-(w-1)*.5))
        if d:
            x = np.exp(v).sum(axis=1)
            f = np.convolve(x,np.ones(d))
            # Unaffected starts t in [p-w+1-d,p-w] or [p+1,p+d].
            end = np.arange(L)[:,None]+[-w,d]
            out += np.where((end>=0)&(end<len(f)),f[end.clip(0,len(f)-1)],0).sum(axis=1)[:,None]
    return np.log(out)


def count_gradient(eta,cr,ca,rho):
    """Derivative of the log count likelihood with respect to the log odds."""
    p = expit(eta)
    if rho==0:
        return ca-(ca+cr)*p
    m = (1-rho)/rho
    a,b = m*p,m*(1-p)
    return m*p*(1-p)*(digamma(ca+a)-digamma(a)-digamma(cr+b)+digamma(b))


def fit_count_function(fn,starts,bounds,cr,ca,rho):
    """Fit a low-dimensional score by beta-binomial likelihood, rho held fixed."""
    def objective(theta):
        z,j = fn(theta)
        eta = np.clip(z,-12.,12.)
        g = count_gradient(eta,cr,ca,rho)*(np.abs(z)<12.)
        ll = beta_binomial_logpmf(ca,ca+cr,expit(eta),rho)
        return -ll.mean(), -(j.T@g)/len(g)
    results = [minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',
                        options=dict(maxiter=300,ftol=1e-13,gtol=1e-8)) for start in starts]
    best = min((r for r in results if r.success), key=lambda r:r.fun,default=None)
    if best is None:
        raise RuntimeError('Count fit failed '+str([r.message for r in results]))
    return best.x


def response(theta,r,a,ceiling=False):
    """Return an odd score of ordered log-affinities and its parameter Jacobian.

    A floor B = exp(b) reduces the leverage of weak motif matches.
    An optional soft upper transition at exp(b+gap) also attenuates differences
    between strong matches. Both scales are fitted in log space.
    """
    scale,b = theta[:2]
    v = np.logaddexp(0.,a-b)-np.logaddexp(0.,r-b)
    low = expit(r-b)-expit(a-b)
    if not ceiling:
        return scale*v,np.stack([v,scale*low],axis=1)
    s = b+theta[2]
    v -= np.logaddexp(0.,a-s)-np.logaddexp(0.,r-s)
    high = expit(a-s)-expit(r-s)
    return scale*v,np.stack([v,scale*(low+high),scale*high],axis=1)


def fit_response(r,a,cr,ca,rho,ceiling=False):
    starts = [[.4,-11.],[.5,-5.]]
    bounds = [(0.,5.),(-50.,4.)]
    if ceiling:
        starts = [starts[0]+[7.],starts[1]+[4.]]
        bounds.append((.05,60.))
    return fit_count_function(lambda t:response(t,r,a,ceiling),starts,bounds,cr,ca,rho)


def fit_slope(v,cr,ca,rho):
    """Fit one nonnegative slope on training counts for the raw motif controls."""
    x = np.asarray(v)[:, None]
    return fit_count_function(lambda t:(x @ t, x),[[1.]],[(0.,20.)],cr,ca,rho)
