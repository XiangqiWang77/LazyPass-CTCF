"""Count-calibrated scores with a shared, distance-dependent motif contribution."""
from __future__ import annotations

import numpy as np
from .affinity import fit_count_function, alignments

BANDS = (25,50,100,200)


def components(m):
    """Return overlapping affinity for each allele and cumulative flanks."""
    return (np.exp(m['r']), np.exp(m['a']),
            np.exp(np.stack([m[f'f{j}'] for j in BANDS],axis=1)))


def shift(theta,r,a,f,cap=False,derivative=False):
    """Contrast log responses. Columns of f are nested external affinity sums.

    A nonnegative mixture of the columns gives a nonincreasing weight with
    distance. Parameter order is scale, log floor, [log gap], mixture weights.
    """
    k = 3 if cap else 2
    scale,lb = theta[:2]
    b = np.exp(lb)
    base = b+f@theta[k:]
    difference = a-r
    v = np.log(base+a)-np.log(base+r)
    g = -difference/((base+a)*(base+r))
    if cap:
        upper = np.exp(lb+theta[2])
        extra = upper+f@theta[k:]
        v -= np.log(extra+a)-np.log(extra+r)
        h = difference/((extra+a)*(extra+r))
    if not derivative:
        return scale*v
    cols = [v,scale*b*g]
    if cap:
        cols[1] += scale*upper*h
        cols.append(scale*upper*h)
        g = g+h
    return scale*v,np.column_stack([*cols,(scale*g[:,None])*f])


def fit(r,a,f,cr,ca,rho,cap=False,init=None):
    """Bounded count likelihood, using two deterministic starts per fit."""
    if init is None:
        init = [-12.,-6.]
    n = f.shape[1]
    bounds = [(.001,5.),(-40.,3.)]+([(.05,50.)] if cap else [])+[(0.,10.)]*n
    starts = [[.45,v]+([max(3.,-v-4)] if cap else [])+[.2]*n for v in init]
    return fit_count_function(lambda t:shift(t,r,a,f,cap,True),starts,bounds,cr,ca,rho)


def flank_sum(x,L,width,radius):
    """Two interval sums for each base, calculated with prefix sums."""
    if radius < (width-1)/2 or len(x)!=L-width+1:
        raise ValueError('Radius must cover all focal starts and L must match')
    c = np.r_[0.,np.cumsum(x,dtype=np.float64)]
    d = int(np.floor(radius-(width-1)/2))
    i = np.arange(L)
    left = (i-width+1).clip(0,len(x))
    right = (i+1).clip(0,len(x))
    lo = (i-width+1-d).clip(0,len(x))
    hi = (i+1+d).clip(0,len(x))
    return (c[left]-c[lo])+(c[hi]-c[right])


def scan(seq,matrix,theta,cap=False,return_parts=False):
    """Dense exact allele scoring by updating the terms containing each site."""
    L,w = len(seq),len(matrix)
    e = alignments(seq[None],matrix)[0]
    x = np.exp(e)
    f = np.column_stack([flank_sum(x.sum(axis=1),L,w,r) for r in BANDS])
    v = np.zeros((L,4))
    for o,m in enumerate((matrix,matrix[::-1,::-1])):
        for j,row in enumerate(m):
            sl = slice(j,L-w+1+j)
            v[sl] += x[:,o,None]*np.exp(row-row[seq[sl],None])
    ref = v[np.arange(L),seq]
    result = np.stack([shift(theta,ref,v[:,b],f,cap) for b in range(4)],axis=1)
    if return_parts:
        return result,v,f
    return result
