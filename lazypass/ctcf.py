"""A CTCF motif fitted to allelic counts for human allelic imbalance.

Usage: python -m lazypass.ctcf input.tsv predictions.tsv [--top-k K] [--explain]
The input fields are id, sequence, pos (zero-based within sequence), and alt.
Each row should contain a reference window and an observed alternate base.
All values use natural logarithms. No model downloads or GPU are necessary.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import PROJECT_ROOT
from .affinity import ABC,alignments,encode
from .neighborhood import flank_sum


@dataclass(frozen=True)
class CTCF:
    matrix: np.ndarray
    scale: float
    logB: float
    logU: float
    radius: int

    def __post_init__(self):
        if (self.matrix.ndim != 2 or self.matrix.shape[1] != 4 or not len(self.matrix)
                or not np.isfinite(self.matrix).all()):
            raise ValueError('Expected a finite position matrix in ACGT order')
        if not (np.isfinite([self.scale,self.logB,self.logU]).all()
                and self.scale>0 and self.logB<self.logU
                and isinstance(self.radius,(int,np.integer))
                and self.radius>=(len(self.matrix)-1)/2):
            raise ValueError('Invalid response parameters')

    @classmethod
    def load(cls,folder=PROJECT_ROOT/'results_summary'/'ctcf'):
        folder = Path(folder)
        p = json.loads((folder/'model.json').read_text())
        mat = np.loadtxt(folder/'learned_matrix.csv',delimiter=',',skiprows=1,usecols=(1,2,3,4))
        return cls(mat,p['scale'],p['logB'],p['logU'],p['radius'])

    def signal(self,v):
        return self.scale*(np.log1p(v*np.exp(-self.logB))-np.log1p(v*np.exp(-self.logU)))

    def scan(self,sequence,parts=False):
        """All L by 4 ordered log ratios, in ACGT order. The reference entries equal zero."""
        seq = encode([sequence.upper()])[0]
        L,w = len(seq),len(self.matrix)
        affinity = np.exp(alignments(seq[None],self.matrix)[0])
        f = flank_sum(affinity.sum(axis=1),L,w,self.radius)
        mass = np.zeros((L,4))
        for o,m in enumerate((self.matrix,self.matrix[::-1,::-1])):
            for j,row in enumerate(m):
                sl = slice(j,L-w+1+j)
                ratio = np.exp(row[None,:]-row[:,None])
                mass[sl] += affinity[:,o,None]*ratio[seq[sl]]
        logsignal = self.signal(f[:,None]+mass)
        y = logsignal-logsignal[np.arange(L),seq,None]
        if not parts:
            return y
        raw = self.signal(mass)
        return y,raw-raw[np.arange(L),seq,None],mass,f

    def half_affinity(self, ref, alt):
        """Flanking affinity at which the focal log contrast is halved.

        Works with nonnegative scalar or vector affinity inputs. At equal
        masses the local score vanishes and the threshold is undefined.
        The positive root is evaluated without subtracting close values.
        """
        r, a = np.broadcast_arrays(np.asarray(ref, float), np.asarray(alt, float))
        if not np.isfinite([r, a]).all() or np.any(np.minimum(r, a) < 0):
            raise ValueError('Focal affinities must be finite and nonnegative')
        b, u = np.exp([self.logB, self.logU])
        # Rescale before forming products to avoid squaring large inputs.
        scale = np.maximum(u, np.maximum(r, a))
        b, u, r0, a0 = b/scale, u/scale, r/scale, a/scale
        c = b + u + r0 + a0
        g = np.sqrt((u+r0)*(b+a0)) * np.sqrt((u+a0)*(b+r0))
        root = (2*g / (np.sqrt(c*c + 4*g) + c)) * scale
        return np.where(r == a, np.nan, root)

    def cutoff_affinity(self, ref, alt, cutoff):
        """Shared affinity at a target magnitude strictly between zero and |D|.

        The target and focal affinities may be scalars or broadcastable arrays.
        Evaluate the positive right side of Eq. (7) as an exponential ratio.
        This avoids subtracting nearly equal products when cutoff approaches |D|.
        """
        r,a,tau = np.broadcast_arrays(*(np.asarray(x,dtype=np.longdouble)
                                        for x in (ref,alt,cutoff)))
        if not np.isfinite([r,a,tau]).all() or np.any(np.minimum(r,a)<0) or np.any(tau<=0):
            raise ValueError('Expected nonnegative affinities and a positive finite cutoff')
        b,u = np.exp(np.array([self.logB,self.logU],dtype=np.longdouble))
        low,high = np.minimum(r,a), np.maximum(r,a)
        scale = np.maximum(u,high)
        b,u,low,high = b/scale,u/scale,low/scale,high/scale
        p = (b+low)*(u+high)
        t = b+u+low+high
        magnitude = self.scale*np.log1p((u-b)*(high-low)/p)
        if np.any(tau>=magnitude):
            raise ValueError('The focal score must strictly exceed the cutoff')
        target = p*np.expm1((magnitude-tau)/self.scale)/(-np.expm1(-tau/self.scale))
        root = 2*target/(t+np.sqrt(t*t+4*target))
        return np.asarray(root*scale,dtype=float)[()]

    def explain(self, sequence, pos, alt):
        """Find the largest flanking placement and its contribution.

        The midpoint is in bp relative to the variant on the supplied strand.
        The first start and then the forward strand resolve exact ties.
        """
        from .affinity import site_scores
        seq = encode([sequence.upper()])
        alt = alt.upper()
        if not 0 <= pos < seq.shape[1] or alt not in tuple(ABC) or sequence[pos].upper() == alt:
            raise ValueError('Expected a valid position and one distinct alternate base')
        x, xa, dist, hit = site_scores(seq, np.array([ABC.index(alt)]), self.matrix, pos)
        r = np.exp(x[0, hit]).sum()
        a = np.exp(xa[0]).sum()
        flank = abs(dist) <= self.radius
        flank[hit] = False
        w = np.exp(x[0, flank])
        cut = float(self.half_affinity(r, a))
        defined = np.isfinite(cut) and abs(self.signal(a)-self.signal(r)) > 1e-10
        if w.size:
            start, strand = np.unravel_index(w.argmax(), w.shape)
            offset = float(dist[flank][start])
            orient = '+-'[strand]
            best = float(w[start, strand])
        else:
            offset = orient = None
            best = 0.
        return dict(flank_over_half=w.sum()/cut if defined else None,
                    strongest_over_half=best/cut if defined else None,
                    strongest_midpoint=offset, strongest_strand=orient)

    def predict(self,sequence,pos,alt):
        """Return log odds, corresponding fraction, local contrast and fractional attenuation."""
        s, alt = sequence.upper(), alt.upper()
        if not 0<=pos<len(s) or alt not in tuple(ABC) or s[pos]==alt:
            raise ValueError('Expected a position within the window and a distinct ACGT alternate')
        y,d,_,_ = self.scan(s,parts=True)
        j = ABC.index(alt)
        score,local = y[pos,j],d[pos,j]
        return dict(log_odds=score,alt_fraction=expit(score),focal_log_odds=local,
                    attenuation=1-abs(score/local) if abs(local)>1e-10 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('observations',type=Path)
    ap.add_argument('predictions',type=Path)
    ap.add_argument('--top-k',type=int,help='Return the exact first K variants by absolute score')
    ap.add_argument('--explain', action='store_true',
                    help='Report the strongest flank and affinity relative to the half-contrast threshold')
    args = ap.parse_args()
    model = CTCF.load()
    with args.observations.open() as f,args.predictions.open('x',newline='') as g:
        cols = ['id','log_odds','alt_fraction','focal_log_odds','attenuation']
        if args.explain:
            cols.extend(('flank_over_half','strongest_over_half','strongest_midpoint','strongest_strand'))
        def extra(item):
            return model.explain(item['sequence'], int(item['pos']), item['alt']) if args.explain else {}
        w = csv.DictWriter(g,fieldnames=cols,delimiter='\t',lineterminator='\n')
        w.writeheader()
        reader = csv.DictReader(f,delimiter='\t')
        if args.top_k is not None:
            from .ranking import shortlist
            rows = list(reader)
            found = shortlist(model,[q['sequence'] for q in rows],[int(q['pos']) for q in rows],
                              [q['alt'] for q in rows],args.top_k)
            for i,z,d in zip(found.index,found.log_odds,found.focal):
                w.writerow(dict(id=rows[i]['id'],log_odds=z,alt_fraction=expit(z),focal_log_odds=d,
                                attenuation=1-abs(z/d) if abs(d)>1e-10 else None,**extra(rows[i])))
            return
        for item in reader:
            pred = model.predict(item['sequence'],int(item['pos']),item['alt'].upper())
            w.writerow(dict(id=item['id'],**pred,**extra(item)))


if __name__=='__main__':
    main()
