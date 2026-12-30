"""End-to-end checks of the released CTCF scanner and paired inference."""
import csv
import sys
import numpy as np
import pandas as pd
import pytest

from lazypass.ctcf import CTCF, main as score_tsv
from lazypass.affinity import ABC, encode
from scripts.ctcf.bootstrap import Blocks, endpoint, eligible
from scripts.ctcf.specificity import rank_match
from scripts.ctcf.timing import runner
from scripts.ctcf.unique import copies


def literal(model, x, p):
    m = len(model.matrix)
    total = 0.
    for start in range(len(x)-m+1):
        if abs(start + (m-1)/2 - p) > model.radius:
            continue
        part = x[start:start+m]
        total += sum(np.exp(sum(row[b] for row,b in zip(model.matrix, strand)))
                     for strand in (part, 3-part[::-1]))
    return model.scale*np.log((1+total/np.exp(model.logB))/(1+total/np.exp(model.logU)))


@pytest.mark.parametrize('width,length,radius', [(4,31,4),(7,39,6),(19,255,100)])
def test_public_scanner(width, length, radius):
    rng = np.random.default_rng(length)
    model = CTCF.load() if width==19 else CTCF(rng.normal(size=(width,4)), .6, -3., 4., radius)
    s = ''.join(rng.choice(list(ABC),size=length))
    seq = encode([s])[0]
    y,d,u,f = model.scan(s, parts=True)
    r = ''.join(ABC[b] for b in 3-seq[::-1])
    np.testing.assert_allclose(y,model.scan(r)[::-1,::-1],atol=1e-10)
    np.testing.assert_array_equal(y[np.arange(length),seq],0.)
    for i in range(3):
        np.testing.assert_allclose(runner(model,seq[None],i)()[0],y,atol=1e-10)
    for p in [0,1,length//2,length-1]:
        true = literal(model,seq,p)
        for j,b in enumerate(ABC):
            alt = seq.copy()
            alt[p] = j
            assert y[p,j] == pytest.approx(literal(model,alt,p)-true, abs=1e-10)
            rev = model.scan(s[:p]+b+s[p+1:])[p]
            np.testing.assert_allclose(y[p],rev+y[p,j],atol=1e-10)
            if j==seq[p] or abs(d[p,j])<=1e-9:
                continue
            l,h = sorted(u[p,[j,seq[p]]])
            def bound(v):
                return np.prod([(v+x)/(v+x+f[p]) for x in np.exp([model.logB,model.logU])])
            assert bound(l)-1e-6 <= y[p,j]/d[p,j] <= bound(h)+1e-6


def test_scan_tsv(monkeypatch,tmp_path):
    model = CTCF.load()
    seq = 'GTTCA'*20+'GTACCGCTAGGTGGGGGTA'+'GTTCA'*20
    source,target = tmp_path/'input.tsv',tmp_path/'out.tsv'
    source.write_text('id\tsequence\tpos\talt\nexample\t'+seq+'\t109\ta\n')
    monkeypatch.setattr(sys,'argv',['ctcf',str(source),str(target)])
    score_tsv()
    with target.open() as f:
        row, = csv.DictReader(f,delimiter='\t')
    assert row['id']=='example'
    expected = model.predict(seq,109,'A')
    assert float(row['log_odds'])==expected['log_odds']<0
    assert 0 < float(row['alt_fraction']) < .5
    assert 0 <= float(row['attenuation']) <= 1
    with pytest.raises(FileExistsError):
        score_tsv()
    with pytest.raises(ValueError):
        model.predict(seq,109,'G')


def test_recomputed_budget_and_moments():
    # Use unequal block sizes, ties, replicated and partially selected variants.
    rng = np.random.default_rng(7)
    d = pd.DataFrame({'chrom':['chr1']*9+['chr2']*9, 'pos0':[0,4,6,10,12,15,18,21,25]*2})
    b = Blocks(d,width=10,reps=48)
    z = rng.integers(-3,4,len(d))
    x = rng.normal(size=(len(d),2))
    t = rng.normal(size=len(d))
    w = rng.uniform(.2,1.,len(d))
    design = np.c_[np.ones(len(x)),x]
    budgets = [.01,.1,.32,.5,1.]
    pred = b.top(z,{'frac':t>0, 'mean':t},budgets)
    corr = b.corr(x,t,w)
    coef = b.linear(design,t,w)
    for k,mul in enumerate(b.draws):
        idx = np.repeat(np.arange(len(d)),mul[b.bid])
        assert len(idx)==b.m[k]
        ranked = idx[np.argsort(-abs(z[idx]),kind='stable')]
        for i,a in enumerate(budgets):
            v = t[ranked[:int(np.ceil(len(idx)*a))]]
            assert pred['frac'][k,i] == pytest.approx(np.mean(v>0))
            assert pred['mean'][k,i] == pytest.approx(v.mean())
        A = design[idx]*np.sqrt(w[idx,None])
        y = t[idx]*np.sqrt(w[idx])
        np.testing.assert_allclose(coef[k],np.linalg.lstsq(A,y,rcond=None)[0],atol=1e-9)
        for i in range(2):
            a = np.cov(x[idx,i],t[idx],aweights=w[idx])
            assert corr[k,i] == pytest.approx(a[0,1]/np.sqrt(a[0,0]*a[1,1]))


def test_allele_directions_and_marginals():
    d = pd.DataFrame({'total_cover':[20,21,100,100,19], 'fdrp_bh_alt':[.05,.1,.01,.2,.02],
                      'fdrp_bh_ref':[.06,.05,.01,.2,.2]})
    a,b = endpoint(eligible(d,'adastra'),'adastra')
    np.testing.assert_array_equal(a,[1,-1,0,0])
    np.testing.assert_array_equal(b,[True,True,False,False])
    marg = np.array([1.,5.,2.,3.])
    q = rank_match(marg,np.array([.7,.7,.4,.8]))
    np.testing.assert_array_equal(q,[2.,3.,1.,5.])


def test_primary_contigs_and_both_orientations(tmp_path):
    s = ''.join(np.random.default_rng(17).choice(list(ABC),size=51))
    rc = s[::-1].translate(str.maketrans('ACGT','TGCA'))
    center = s[10:-10]
    source = tmp_path/'example.fa'
    source.write_text('>chr10\n'+s[:26]+'\n'+s[26:].lower()+'N'+center+
                      '\n>chrM mitochondrion\n'+rc+'\n>chr10_alt\n'+s+'\n')
    result = copies([s,'A'*51],source)
    np.testing.assert_array_equal(result,[[3,2],[0,0]])


@pytest.mark.parametrize('radius,width',[(6,5),(4,4),(2,5),(100,19)])
def test_pruned_sort_stable_ties_and_context(radius,width):
    from lazypass.ranking import shortlist
    rng = np.random.default_rng(width)
    m = CTCF.load() if width==19 else CTCF(rng.normal(size=(width,4)), .4, -4., 3., radius)
    s = [''.join(rng.choice(list(ABC),size=231)) for _ in range(93)]
    pos = [int(rng.integers(110,121)) for _ in s]
    alt = [ABC[(ABC.index(x[p])+1)%4] for x,p in zip(s,pos)]
    # Include repeated rows at both ends to test stable order under ties.
    s,pos,alt = (v[:5]+v+v[:5] for v in (s,pos,alt))
    score = np.array([m.predict(x,p,b)['log_odds'] for x,p,b in zip(s,pos,alt)])
    for k in (1,10,30,100,len(score)):
        full = shortlist(m,s,pos,alt,k,prune=False,batch=17)
        a = shortlist(m,s,pos,alt,k,batch=8)
        np.testing.assert_array_equal(a.index,full.index)
        np.testing.assert_array_equal(a.log_odds,full.log_odds)
        np.testing.assert_allclose(a.log_odds,score[a.index],atol=1e-10)
        assert k<=a.evaluated<=len(s)
    with pytest.raises(ValueError):
        shortlist(m,s,[0]*len(s),alt,1)
    with pytest.raises(ValueError):
        shortlist(m,s,pos,alt,0)
    with pytest.raises(ValueError):
        shortlist(m,s,pos,[q[p] for q,p in zip(s,pos)],1)
