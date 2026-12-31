"""Fixed biological features for the CTCF ridge readout. Scanning requires only NumPy.

The two motif matrices are on the natural log scale, with the largest entry
in each row set to zero. A change affects only the placements that span it.
The frozen genome model supplies one vector per reference base.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .constants import SNV_CLASSES
from .readout import WEIGHTS

FILE = WEIGHTS.parent / 'context.json'
BASES = 'ACGT'
PROFILES = ('H11', 'MC')
THRESHOLDS = {'H11': (-14., -10., -6.), 'MC': (-8., -6., -4.)}
SCALES = {'H11': 1., 'MC': .65}
KNOTS = np.array([2., 5., 8., 11.])
RADIUS = 100
N_MOTIF = 6
N_RUN = 16
N_FIXED = N_MOTIF + N_RUN
TABLE = np.full(256, -1, dtype=np.int16)
TABLE[np.frombuffer(b'ACGT', dtype=np.uint8)] = np.arange(4)


def codes(sequence):
    v = TABLE[np.frombuffer(sequence.upper().encode('ascii'), dtype=np.uint8)]
    if not len(v) or v.min() < 0:
        raise ValueError('Expected a nonempty A/C/G/T sequence')
    return v


def changes(ref_code, alt_code):
    """Class in the six complementary pairs. The score of an unchanged base is set to zero."""
    raw = 3 * ref_code + alt_code - (alt_code > ref_code)
    return np.where(ref_code == alt_code, 0, np.minimum(raw,11-raw))


def motif_change(profile, log_ref, log_alt):
    """Use three fixed background levels to cover weak through strong matches."""
    thresholds = np.asarray(THRESHOLDS[profile])
    def activity(log_mass):
        return np.logaddexp(0., (log_mass[...,None] - thresholds) / SCALES[profile])
    return activity(np.asarray(log_alt)) - activity(np.asarray(log_ref))


def run_terms(alt, ref, alt_code, ref_code):
    """Four ramps per allele, each with a separate C/G term."""
    parts = []
    for length, base in ((alt,alt_code), (ref,ref_code)):
        r = np.clip(np.asarray(length)[...,None] - KNOTS, 0., 3.)
        gc = (base == 1) | (base == 2)
        parts.extend([r, r * gc[...,None]])
    return np.concatenate(parts, axis=-1)


def multipliers(terms, alt_length):
    """Signed motif change and the scaled length of an alternate run."""
    d = (terms[...,0] - terms[...,2] + terms[...,3] - terms[...,5]) / 4.
    t = np.clip((alt_length-2.)/8., 0., 1.)
    return np.stack([d,t],axis=-1)


def window_state(features):
    """Average strand-paired channels of the 11-base mean, excluding the center-only block."""
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[1] != 1024 or not np.isfinite(x).all():
        raise ValueError('Expected finite center and neighborhood features with 1,024 columns')
    a = x[:,512:].astype(np.float64)
    return .5*(a[:,:256] + a[:,511:255:-1])


def all_runs(sequence):
    """Run length for each allele at each position, including the position itself."""
    x = np.asarray(sequence)
    same = x[:,None] == np.arange(4)
    loc = np.arange(len(x))[:,None]
    left = np.maximum.accumulate(np.where(same,-1,loc),axis=0)
    right = np.minimum.accumulate(np.where(same,len(x),loc)[::-1],axis=0)[::-1]
    before = np.vstack((np.full((1,4),-1),left[:-1]))
    after = np.vstack((right[1:],np.full((1,4),len(x))))
    return after-before-1


def log_mass(sequence, matrix, radius=RADIUS):
    """Compute the sum of binding weights for each base, then take its log.

    A placement belongs to a position when its center lies within the chosen
    radius. Score all reference placements once. For each column, replace
    only that contribution. Convolutions add the unaffected flanks directly.
    """
    x, m = np.asarray(sequence), np.asarray(matrix,float)
    length, k = len(x), len(m)
    if length < k or k < 1 or m.shape != (k,4) or radius < (k-1)/2:
        raise ValueError('Check motif width, sequence length and radius')
    n = length-k+1
    matrix_pair = np.stack([m,m[::-1,::-1]],axis=-1)
    score = np.zeros((n,2))
    for j in range(k):
        score += matrix_pair[j,x[j:j+n]]
    out = np.zeros((length,4))
    for strand, pwm in enumerate((m,m[::-1,::-1])):
        for j, row in enumerate(pwm):
            s = slice(j,j+n)
            out[s] += np.exp(score[:,strand,None] - row[x[s],None] + row)
    width = int(np.floor(radius-(k-1)/2))
    if width:
        f = np.convolve(np.exp(score).sum(axis=1),np.ones(width))
        ends = np.arange(length)[:,None] + [-k,width]
        v = np.where((ends>=0) & (ends<len(f)), f[ends.clip(0,len(f)-1)], 0.)
        out += v.sum(axis=1)[:,None]
    return np.log(out)


def map_terms(sequence, matrices):
    x = codes(sequence)
    rows = np.arange(len(x))
    cols = np.arange(4)
    parts = []
    for profile in PROFILES:
        s = log_mass(x,matrices[profile])
        parts.append(motif_change(profile,s[rows,x,None],s))
    lengths = all_runs(x)
    parts.append(run_terms(lengths, np.broadcast_to(lengths[rows,x,None],lengths.shape),
                           np.broadcast_to(cols,lengths.shape),x[:,None]))
    v = np.concatenate(parts,axis=2)
    return v, multipliers(v, lengths), changes(x[:,None],cols)


@dataclass(frozen=True)
class CTContext:
    """Six class offsets, fixed features, and two linear functions of frozen states."""
    bias: np.ndarray
    weight: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    center: np.ndarray
    matrices: dict

    def __post_init__(self):
        for key, size in [('bias',6),('weight',N_FIXED+512),('mean',N_FIXED),
                          ('scale',N_FIXED),('center',256)]:
            x = getattr(self,key)
            if x.shape != (size,) or not np.isfinite(x).all():
                raise ValueError('Check shape and finite values of '+key)
        if np.min(self.scale) <= 0:
            raise ValueError('Feature scales must be positive')
        for key, width in zip(PROFILES,(19,18)):
            p = self.matrices[key]
            if p.shape != (width,4) or not np.isfinite(p).all():
                raise ValueError('Check CTCF matrix '+key)

    @classmethod
    def load(cls,path=FILE):
        obj = json.loads(Path(path).read_text())
        if (obj['substitutions'] != SNV_CLASSES or obj['encoder'] != 'caduceus-ps-131k'
                or obj['layer'] != 16 or obj['radius'] != 5 or obj['format'] != 'ctcf-1'):
            raise ValueError('Incompatible CTCF readout')
        return cls(*(np.asarray(obj[k],float) for k in ('bias','weight','mean','scale','center')),
                   {k:np.asarray(obj['matrices'][k],float) for k in PROFILES})

    def export(self, path, rho, penalty):
        obj = dict(format='ctcf-1', substitutions=SNV_CLASSES, encoder='caduceus-ps-131k',
                   layer=16, radius=5, rho=float(rho), penalty=float(penalty),
                   matrices={k:self.matrices[k].tolist() for k in PROFILES},
                   **{k:getattr(self,k).tolist() for k in ('bias','weight','mean','scale','center')})
        Path(path).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')

    def evaluate(self, states, terms, change, group):
        """Score a matrix of SNVs, or an entire window, with two projections per position."""
        z = (states-self.center) @ self.weight[N_FIXED:].reshape(2,256).T
        if terms.ndim == 3:
            z = z[:,None,:]
        fixed = (terms-self.mean)/self.scale @ self.weight[:N_FIXED]
        return self.bias[group] + fixed + np.sum(change*z,axis=-1)

    def scan(self, sequence, features):
        """One 1,024-dimensional reference feature vector per input position."""
        if len(sequence) != len(features):
            raise ValueError('Sequence and feature lengths must match')
        terms,change,group = map_terms(sequence,self.matrices)
        scores = self.evaluate(window_state(features),terms,change,group)
        scores[np.arange(len(sequence)),codes(sequence)] = 0.
        return scores
