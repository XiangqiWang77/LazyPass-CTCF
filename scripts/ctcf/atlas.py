"""Aggregate plots for CTCF variant, motif and tissue comparisons.

Inputs are held-out predictions, reference sequences and EN-TEx experiment
counts. Only summary profiles, mean changes and correlations are saved.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

from lazypass.affinity import ABC, alignments, encode, site_scores
from lazypass.ctcf import CTCF
from .bootstrap import groups
from .inputs import CACHE, OUT
from .metrics import dump
from .tissues import KEY, records


def separated_sites(d, model, pos=255):
    """Find the strongest shared placement with the same tie rule as CTCF.explain."""
    w = len(model.matrix)
    half = w//2
    assert w % 2 == 1
    p = model.radius + half
    seq = encode(d.seq_ref.to_list())[:,pos-p:pos+p+1]
    alt = encode(d.alt.to_list()).ravel()
    x, xa, offset, focal = site_scores(seq, alt, model.matrix, p)
    flank = abs(offset) <= model.radius
    flank[focal] = False
    aff = np.exp(x[:,flank])
    idx = aff.reshape(len(d),-1).argmax(axis=1)
    start = np.flatnonzero(flank)[idx//2]
    strand = idx%2
    r = np.exp(x[:,focal]).sum(axis=(1,2))
    a = np.exp(xa).sum(axis=(1,2))
    cutoff = model.half_affinity(r,a)
    distance = offset[start].astype(int)
    take = (aff.max(axis=(1,2)) >= cutoff) & (abs(distance) > (w-1)+half)
    return seq[take], alt[take], start[take], strand[take], distance[take], take


def affinity_tracks(x, a, model, reverse):
    """Per-base response to the sum of affinities of all placements covering it.

    The changed and unchanged chromosomes are oriented alike. Reversing
    genomic coordinates here puts the flanking match to the right of the SNV.
    """
    w = len(model.matrix)
    p = x.shape[1]//2
    def track(seq):
        per_start = np.exp(alignments(seq,model.matrix)).sum(axis=2)
        # Direct convolution uses the same set of complete placements at the edges.
        v = np.stack([np.convolve(z, np.ones(w)) for z in per_start])
        return model.signal(v)
    ref, alt = track(x), track(a)
    prefer = alt[:,p] > ref[:,p]
    fav = np.where(prefer[:,None],alt,ref)
    other = np.where(prefer[:,None],ref,alt)
    fav[reverse] = fav[reverse,::-1]
    other[reverse] = other[reverse,::-1]
    np.testing.assert_allclose(fav[:,abs(np.arange(x.shape[1])-p)>=w],
                               other[:,abs(np.arange(x.shape[1])-p)>=w],atol=1e-12)
    return fav, other


def substitutions(seq, alt, start, strand, model):
    """Fully rescan the windows at each of the four bases of a shared motif.

    For each oriented motif column the original-base assignment contributes
    zero. All other placements affected by that base are updated as well.
    """
    n, length = seq.shape
    w = len(model.matrix)
    p = length//2
    assert np.all((start+w-1 < p-(w-1)) | (start > p+(w-1)))
    assert length == 2*(model.radius+w//2)+1
    idx = np.arange(n)

    def signal(v):
        return model.signal(np.exp(alignments(v,model.matrix)).sum(axis=(1,2)))

    partner = seq.copy()
    partner[:,p] = alt
    baseline = signal(partner)-signal(seq)
    fav, other = affinity_tracks(seq,partner,model,start+w//2<p)
    focal = fav[:,p]-other[:,p]
    assert np.all(focal>0)
    matrix = np.empty((n,w,4))
    original = np.empty((n,w),dtype=int)
    for j in range(w):
        at = start + np.where(strand==0,j,w-1-j)
        old = seq[idx,at]
        original[:,j] = np.where(strand==0,old,3-old)
        # Assemble four copies of each reference and change its partner at the SNV.
        variants = np.repeat(seq, 4, axis=0)
        variants[np.arange(n*4),np.repeat(at,4)] = np.where(
            strand[:,None]==0,np.arange(4),3-np.arange(4)).ravel()
        ref = signal(variants)
        variants[:,p] = np.repeat(alt,4)
        new = (signal(variants)-ref).reshape(n,4)
        np.testing.assert_allclose(new[idx,original[:,j]],baseline,atol=1e-12)
        assert np.all(np.abs(new) <= focal[:,None]+1e-11)
        assert np.all(baseline[:,None]*new >= -1e-12)
        matrix[:,j] = (abs(new)-abs(baseline[:,None]))/focal[:,None]
    return original, matrix, baseline, fav, other


def profiles(frame):
    model = CTCF.load()
    tracks, changes, peaks = [], [], []
    windows = []
    for key, panel in groups(frame).items():
        if key not in ('both','alleledb'):
            continue
        focus = panel[panel.local.abs()>=.4]
        ss,alt,start,strand,dist,keep = separated_sites(focus,model)
        old, delta, base, fav, other = substitutions(ss,alt,start,strand,model)
        np.testing.assert_allclose(base, focus.lp[keep].to_numpy(),atol=1.e-10)
        mid = ss.shape[1]//2
        np.testing.assert_allclose(fav[:,mid]-other[:,mid],focus.local.abs()[keep],atol=1.e-10)
        windows.append((abs(dist),old,delta,fav,other))
        print(key,len(old),'disjoint strong neighbors',flush=True)

    all_sites = tuple(np.concatenate(part) for part in zip(*windows))
    for name,(pos,old,delta,fav,other) in zip(('both','alleledb','pooled'),[*windows,all_sites]):
        for j in range(old.shape[1]):
            mean = delta[:,j].mean(axis=0)
            if name=='pooled':
                counts = np.bincount(old[:,j],minlength=4)
                peaks.append(dict(column=j+1,n=len(old),**dict(zip(ABC,counts))))
            changes.append(dict(set=name,column=j+1,n=len(old),**dict(zip(ABC,mean)),
                                other_mean=delta[:,j].sum()/(3*len(old))))
        if name=='pooled':
            for first, last in [(28,49),(50,74),(75,100)]:
                s=(pos>=first)&(pos<=last)
                for j in range(-40,mid+1):
                    tracks.append(dict(first=first,last=last,n=int(s.sum()),offset=j,
                                   favored=fav[s,mid+j].mean(),other=other[s,mid+j].mean()))
    dump(tracks,'motif_tracks')
    dump(changes,'flank_substitutions')
    dump(peaks,'flank_bases')


def odds_order(alt, ref, direction=1):
    """Represent log-ratio order exactly, including ties after orienting alleles.

    The log is strictly increasing. Compare the positive odds as rationals,
    so reciprocal odds with opposite directions receive the same rank.
    Spearman correlation reranks each tissue on the shared variants.
    """
    alt,ref,direction=np.broadcast_arrays(alt,ref,direction)
    fractions=[]
    for a,r,d in zip(alt.ravel(),ref.ravel(),direction.ravel()):
        if d<0:
            a,r=r,a
        fractions.append(Fraction(2*int(a)+1,2*int(r)+1) if d else Fraction(1))
    order={v:i for i,v in enumerate(sorted(set(fractions)))}
    return np.array([order[v] for v in fractions]).reshape(alt.shape)


def tissue_similarity(frame, labels, observations):
    """Compare the same tissue pairs within strong and weak focal strata.

    Each variant has one log allele ratio per tissue after pooling donors.
    Spearman correlations use the intersection of covered variants and
    ranks are recomputed within that intersection.
    """
    eligible = frame[frame.split.isin(['test','reserve'])][KEY+['local']]
    x = observations.merge(eligible,on=KEY,how='inner',validate='many_to_one')
    by_tissue=x.groupby(KEY+['tissue','local'],as_index=False)[['cr','ca']].sum()
    by_tissue['ratio']=odds_order(by_tissue.ca,by_tissue.cr)
    by_tissue['favored']=odds_order(by_tissue.ca,by_tissue.cr,by_tissue.local)
    out=[]
    for depth in (10,20):
        v=by_tissue[by_tissue.cr+by_tissue.ca>=depth]
        for group,mask in [('strong',v.local.abs()>=.4),('weak',v.local.abs()<.4)]:
            t=v[mask]
            fields = {}
            for attr in ['ratio','favored']:
                wide=t.pivot(index=KEY,columns='tissue',values=attr)[labels]
                fields[attr]=wide.corr(method='spearman',min_periods=20).to_numpy()
            present=wide.notna().to_numpy(dtype=int)
            shared=present.T@present
            for i,j in zip(*np.triu_indices(len(labels),1)):
                out.append(dict(depth=depth,group=group,first=labels[i],second=labels[j],
                                n=shared[i,j],spearman=fields['ratio'][i,j],
                                oriented=fields['favored'][i,j]))
    pairs=pd.DataFrame(out)
    for depth in (10,20):
        t=pairs[pairs.depth==depth]
        for key in ['spearman','oriented']:
            r=t.pivot(index=['first','second'],columns='group',values=key).dropna()
            print(depth,key,len(r),'comparable pairs; median',r.median().to_dict(),
                  'stronger',int((r.strong>r.weak).sum()),flush=True)
    dump(out,'tissue_similarity')


def main():
    cols = KEY+['seq_ref','split','local','lp']
    frame=pd.read_parquet(CACHE/'study.parquet',columns=cols)
    profiles(frame)
    names=pd.read_csv(OUT/'tissue_detail.csv').tissue.sort_values().tolist()
    tissue_similarity(frame,names,records())


if __name__=='__main__':
    main()
