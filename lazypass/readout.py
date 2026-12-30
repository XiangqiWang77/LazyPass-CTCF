"""LazyPass for frozen genomic features. Only NumPy is required for the readout."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from . import PROJECT_ROOT
from .constants import BASES, SNV_CLASSES, RC_SNV_IDX

PENALTIES = 10.0**np.arange(-2., 9.01, .5)
WEIGHTS = PROJECT_ROOT/'results_summary'/'readout'/'coefficients.json'


def targets(ref, alt, rho):
    """Alternate/reference natural log ratio and depth weight at each SNV."""
    r, a = np.asarray(ref, float), np.asarray(alt, float)
    n = a+r
    if (r.shape != a.shape or r.ndim != 1 or not np.isfinite([r,a]).all()
            or not 0 <= rho <= 1 or np.any(np.minimum(a,r) < 0) or np.any(n <= 0)):
        raise ValueError('Expected aligned nonnegative read counts with positive coverage')
    return np.log((a+.5)/(r+.5)), n/(1.+rho*(n-1.))


def _centered_path(x, y, w, group, lambdas):
    """Free intercept per group and a common ridge slope for all supplied rows.

    Weighted centering removes the intercepts analytically. Factor the smaller
    of the feature and sample Gram matrices once for the entire penalty path.
    """
    gid, g = np.unique(group, return_inverse=True)
    mean = np.array([np.average(x[g==i],axis=0,weights=w[g==i]) for i in range(len(gid))])
    intercept = np.bincount(g, w*y)/np.bincount(g, w)
    z = (x - mean[g])*np.sqrt(w[:,None])
    t = (y-intercept[g])*np.sqrt(w)
    if len(z) >= z.shape[1]:
        d,u = np.linalg.eigh(z.T@z)
        proj = u.T@(z.T@t)
        slopes = u@(proj[:,None]/(np.maximum(0.,d[:,None])+lambdas))
    else:
        d,u = np.linalg.eigh(z@z.T)
        proj = u.T@t
        slopes = z.T@(u@(proj[:,None]/(np.maximum(0.,d[:,None])+lambdas)))
    return gid, slopes, intercept[:,None]-mean@slopes


def ridge_path(x, classes, y, w, lambdas=PENALTIES, mode='separate'):
    """Return coefficients shaped (substitutions, features, penalties), and offsets.

    Each offset is specific to a directed substitution, except in mode 'pooled'.
    Modes 'offset' and 'reference' tie the slopes across all changes or across
    changes from the same reference base. Inputs use the order in SNV_CLASSES.
    """
    x, y, w = (np.asarray(a, float) for a in (x,y,w))
    c, lam = np.asarray(classes), np.atleast_1d(np.asarray(lambdas,float))
    if (x.ndim!=2 or x.shape[1]==0 or c.shape!=y.shape or c.shape!=w.shape or
            c.shape!=(len(x),) or not np.issubdtype(c.dtype,np.integer) or
            not np.isfinite(x).all() or not np.isfinite([w,y]).all() or np.any(w<=0)):
        raise ValueError('Check design, substitution indices, targets and sample weights')
    if lam.ndim!=1 or not len(lam) or not np.isfinite(lam).all() or np.any(lam<=0):
        raise ValueError('Use finite, strictly positive penalties')
    n = len(np.unique(c))
    if n not in (6,12) or not np.array_equal(np.unique(c),np.arange(n)):
        raise ValueError('Training data must include all 12 substitutions or all 6 strand pairs')
    tags = {'separate':c, 'reference':c//3, 'offset':c*0, 'pooled':c*0}
    if mode not in tags:
        raise ValueError('Unknown slope model')
    out = np.empty((n,x.shape[1],len(lam)))
    off = np.empty((n,len(lam)))
    group = tags[mode]
    for k in np.unique(group):
        use = group == k
        idx, beta, b = _centered_path(x[use],y[use],w[use],
                                      c[use] if mode!='pooled' else c[use]*0,lam)
        if mode=='pooled':
            out[:] = beta
            off[:] = b
        else:
            out[idx] = beta
            off[idx] = b
    return out, off


def predict_path(x, classes, weight, bias):
    x, c = np.asarray(x), np.asarray(classes)
    if c.shape!=(len(x),) or not np.issubdtype(c.dtype,np.integer) or np.any((c<0)|(c>=len(weight))):
        raise ValueError('Invalid substitution indices')
    z = np.empty((len(c),*bias.shape[1:]),float)
    for i in np.unique(c):
        take = c==i
        z[take] = x[take]@weight[i]+bias[i]
    return z


def flip_features(x, width=512):
    """Reverse the channels of each Caduceus-PS feature block."""
    z = np.asarray(x)
    if z.ndim < 1 or width<=0 or z.shape[-1]%width:
        raise ValueError('Expected complete channel blocks')
    return z.reshape(*z.shape[:-1],-1,width)[...,::-1].reshape(z.shape)


def canonical(x, classes, width=512):
    """Orient complementary substitutions to the same A or C reference."""
    c = np.asarray(classes)
    v = np.copy(x)
    if c.shape!=(len(v),) or not np.issubdtype(c.dtype,np.integer) or np.any((c<0)|(c>11)):
        raise ValueError('Invalid substitution indices')
    rev = c>RC_SNV_IDX[c]
    v[rev] = flip_features(v[rev],width)
    return v,np.minimum(c,RC_SNV_IDX[c])


def expand(weight,bias,width=512):
    """Expand a strand-tied model to its 12 columns for a single matrix product."""
    if len(weight)!=6 or len(bias)!=6:
        raise ValueError('Expected six complementary substitution pairs')
    return np.vstack([weight,flip_features(weight[::-1],width)]), np.r_[bias,bias[::-1]]


def summarize(hidden, radius=5):
    """Combine each base with its centered neighborhood, clipping at both ends."""
    h = np.asarray(hidden,dtype=float)
    if h.ndim<2 or not h.shape[-2] or not isinstance(radius,(int,np.integer)) or radius<0:
        raise ValueError('Expected base-aligned features and a nonnegative integer radius')
    n = h.shape[-2]
    positions = np.arange(n)
    left,right = np.maximum(positions-radius,0),np.minimum(positions+radius+1,n)
    prefix = np.concatenate([np.zeros_like(h[...,:1,:]),np.cumsum(h,axis=-2)],axis=-2)
    means = (prefix[...,right,:]-prefix[...,left,:])/(right-left)[:,None]
    return np.concatenate((h,means),axis=-1)


def scatter(scores,sequence):
    """Gather the three valid alternatives at each position in A,C,G,T order."""
    code = np.array([BASES.index(b) for b in sequence.upper()],dtype=int)
    z = np.asarray(scores)
    if z.shape!=(len(code),12):
        raise ValueError('Expected one row with 12 outputs per reference base')
    out = np.zeros((len(code),4),z.dtype)
    for j in range(4):
        use = code==j
        out[np.ix_(use,np.arange(4)!=j)] = z[use,3*j:3*j+3]
    return out


@dataclass(frozen=True)
class Readout:
    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self):
        if (self.weight.ndim!=2 or self.weight.shape[0]!=12 or not self.weight.shape[1]
                or self.bias.shape!=(12,)
                or not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all()):
            raise ValueError('Expected 12 finite weights and offsets')

    @classmethod
    def load(cls,path=WEIGHTS):
        obj = json.loads(Path(path).read_text())
        if obj['substitutions']!=SNV_CLASSES:
            raise ValueError('Substitution order mismatch')
        if (obj.get('encoder'),obj.get('layer'),obj.get('radius'))!=('caduceus-ps-131k',16,5):
            raise ValueError('Expected final-layer Caduceus-PS features with radius five')
        result = cls(np.asarray(obj['weights'],float),np.asarray(obj['bias'],float))
        if result.weight.shape != (12,1024):
            raise ValueError('Expected center and mean features of width 512 each')
        return result

    def predict(self,features,classes):
        return predict_path(features,classes,self.weight,self.bias)

    def scan(self,sequence,features):
        """Read from a single frozen embedding of a reference sequence."""
        x = np.asarray(features)
        if x.shape != (len(sequence),self.weight.shape[1]) or not np.isfinite(x).all():
            raise ValueError('Expected one finite feature vector per base')
        return scatter(x @ self.weight.T+self.bias,sequence)
