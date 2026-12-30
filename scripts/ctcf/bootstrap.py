"""Paired nonparametric bootstrap by occupied genomic interval."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.special import expit
from lazypass.solver import beta_binomial_logpmf


def interval(x):
    """Estimate and bootstrap SE. Row zero is the original sample, never a draw.

    Retain the previous quantile fields for compatibility with archived results.
    For a paired contrast callers supply the difference from each joint draw.
    """
    a = np.asarray(x, dtype=float)
    draws = a[1:][np.isfinite(a[1:])]
    se = float(draws.std(ddof=1)) if len(draws)>1 else np.nan
    lo, hi = np.quantile(draws, [.025, .975]) if len(draws) else (np.nan, np.nan)
    return dict(value=float(a[0]),lo=float(lo),hi=float(hi),valid=int(len(draws)),se=se)


def safe(x,y):
    x,y = np.broadcast_arrays(x,y)
    return np.divide(x,y,out=np.full(x.shape,np.nan),where=y>0)


class Blocks:
    def __init__(self,d,width=1_000_000,reps=2000,seed=20261230):
        self.width=width
        ids = d.chrom.astype(str)+'_'+(d.pos0//width).astype(str)
        uniq,self.bid = np.unique(ids,return_inverse=True)
        self.size = len(uniq)
        self.n = len(d)
        self.reps = reps
        rng = np.random.default_rng(seed)
        self.draws = np.vstack([np.ones(self.size,dtype=np.int16),
                         rng.multinomial(self.size,np.full(self.size,1/self.size),size=reps).astype(np.int16)])
        self.counts = np.bincount(self.bid,minlength=self.size)
        self.m = self.draws@self.counts

    def total(self,v):
        a = np.asarray(v,dtype=float)
        scalar = a.ndim==1
        a = a.reshape(self.n,-1)
        b = np.column_stack([np.bincount(self.bid,x,minlength=self.size) for x in a.T])
        s = self.draws.astype(np.float64)@b
        return s[:,0] if scalar else s

    def corr(self,x,y,w=None):
        if w is None:
            w = np.ones(len(y))
        x,y,w = map(np.asarray,(x,y,w))
        scalar = x.ndim==1
        x = x.reshape(self.n,-1)
        if y.shape!=(len(x),) or w.shape!=(len(x),):
            raise ValueError("One response and one weight per row required")
        a = self.total(w[:,None]*np.column_stack([np.ones(len(y)),y,y*y,x,x*x,x*y[:,None]]))
        mx,mxx,mxy = np.split(a[:,3:],3,axis=1)
        sw,my,myy = a[:,:3].T[:,:,None]
        z = safe(mxy*sw-mx*my, np.sqrt(np.maximum(0.,(mxx*sw-mx**2)*(myy*sw-my**2))))
        return z[:,0] if scalar else z

    def metric(self,d,models,rho):
        x = d[models].to_numpy(float)
        obs = d.y.to_numpy()
        w = d.w.to_numpy()
        loss = -beta_binomial_logpmf(d.c_alt.to_numpy()[:,None],
                                      d.n.to_numpy()[:,None],expit(x),rho)
        return {'wr':self.corr(x,obs,w), 'pearson':self.corr(x,obs),
                'nll': self.total(loss)/self.m[:,None]}

    def linear(self,x,y,w):
        """Weighted least squares per resample using block sufficient statistics."""
        u = np.asarray(x)
        n,k = u.shape
        xy = np.c_[u,y]
        stats = self.total((u*w[:,None])[:,:,None]*xy[:,None,:])
        m = stats.reshape(-1,k,k+1)
        return np.einsum('bij,bj->bi',np.linalg.pinv(m[:,:,:k],rcond=1e-12),m[:,:,k])

    def selected(self,score,fractions):
        """Yield prefix counts for block-replicated rankings at each budget.

        Contiguous repetitions of a locus represent bootstrap multiplicities.
        Stable ties are broken by input order. A partially selected last locus
        contributes only its remaining multiplicity.
        """
        order = np.argsort(-np.abs(score),kind='stable')
        need = np.ceil(self.m[:,None]*np.asarray(fractions)).astype(int)
        nuse = min(max(100,2*int(need.max())),self.n)
        while True:
            mult = self.draws[:,self.bid[order[:nuse]]]
            counts = np.cumsum(mult,axis=1,dtype=np.int32)
            if np.all(counts[:,-1]>=need.max(axis=1)):
                break
            if nuse==self.n:
                raise AssertionError('Unreachable requested budget')
            nuse = min(self.n,nuse*2)
        idx = np.stack([np.searchsorted(v,q) for v,q in zip(counts,need)])
        last = np.take_along_axis(counts,idx,axis=1)-need
        return order[:nuse],mult,idx,last,need

    def top(self,score,targets,fractions):
        order,mult,idx,last,need = self.selected(score,fractions)
        out = {}
        for key,v in targets.items():
            x = np.asarray(v)[order]
            val = np.cumsum(mult*x[None,:],axis=1,dtype=np.float64)
            out[key] = (np.take_along_axis(val,idx,axis=1)-last*x[idx])/need
        return out


def endpoint(d,name,threshold=.4):
    """The two independent archives use different outcomes."""
    if name=='adastra':
        ar = d.fdrp_bh_ref.le(.05).astype(int).to_numpy()
        aa = d.fdrp_bh_alt.le(.05).astype(int).to_numpy()
        observed = aa-ar
        return observed, observed!=0
    obs = d.y.to_numpy()
    return obs,abs(obs)>=threshold


def groups(d):
    return {'test':d[d.split.eq('test')], 'reserve':d[d.split.eq('reserve')],
            'both':d[d.split.isin(['test','reserve'])],
            'alleledb':d[d.split.eq('alleledb')], 'adastra':d[d.split.eq('adastra')]}


def eligible(d,name,depth=20):
    return d[(d.total_cover if name=='adastra' else d.n).ge(depth)].reset_index(drop=True)
