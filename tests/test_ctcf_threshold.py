"""Independent mathematical and end-user checks for the CTCF threshold."""
import csv
from dataclasses import replace
import sys

import numpy as np
import pytest
from scipy.optimize import brentq

from lazypass.ctcf import CTCF, main
from scripts.ctcf.matching import match


def contrast(model, low, high, flank):
    """Independent expression using one log1p instead of two log differences."""
    b, u = np.exp([model.logB, model.logU])
    ratio = (u-b)*(high-low)/((b+low+flank)*(u+high+flank))
    return model.scale*np.log1p(ratio)


def test_half_affinity_against_independent_root():
    rng = np.random.default_rng(764)
    m = CTCF.load()
    low = np.exp(rng.uniform(-33, 1, 256))
    high = low*np.exp(rng.uniform(0.000001, 18, 256))
    low[0] = 0
    high[1] = np.nextafter(low[1], np.inf)
    cut = m.half_affinity(low, high)
    np.testing.assert_allclose(cut, m.half_affinity(high, low), rtol=3e-15)
    d = contrast(m, low, high, 0)
    np.testing.assert_allclose(contrast(m, low, high, cut)/d, .5, rtol=2e-14)
    assert np.all(contrast(m, low, high, cut*.999) > .5*d)
    assert np.all(contrast(m, low, high, cut*1.001) < .5*d)
    # Solve for log F purely from the ratio of signals.
    roots = []
    for a, b, full in zip(low, high, d):
        def loss(t):
            return contrast(m, a, b, np.exp(t))/full - .5
        roots.append(np.exp(brentq(loss, -70, 70, xtol=1e-13)))
    np.testing.assert_allclose(cut, roots, rtol=2e-12)


def test_threshold_invariant_to_units_and_signal_scale():
    m = CTCF.load()
    v = np.array([0, 1.e-7, .0001, 1., 100.])
    a = np.array([1.e-6, 1.e-4, 1.e-4, .2, 0.])
    root = m.half_affinity(v,a)
    assert np.isnan(root[2]) and np.isnan(m.half_affinity(0,0))
    assert np.isfinite(m.half_affinity(1e245,1e255))
    for log_unit in (-200, -20, 0, 25, 150):
        scaled = replace(m, scale=m.scale*7, logB=m.logB+log_unit, logU=m.logU+log_unit)
        unit = np.exp(log_unit)
        new = scaled.half_affinity(v*unit, a*unit)
        np.testing.assert_allclose(new/unit, root, rtol=1e-13, equal_nan=True)
    for bad in (-1., np.inf, np.nan):
        with pytest.raises(ValueError):
            m.half_affinity([0.,bad], 1.)


def test_threshold_invalid_parameters():
    m = CTCF.load()
    for changes in [dict(matrix=np.empty((0,4))), dict(matrix=np.array(7)),
                    dict(radius=8), dict(scale=np.inf), dict(logU=m.logB)]:
        with pytest.raises(ValueError):
            replace(m, **changes)


def examples():
    s = ''.join(np.random.default_rng(746).choice(list('ACGT'),size=251))
    first = s[:116]+'GTACCGCTAGGTGGGGGTA'+s[135:]
    return first, first[:178]+'GTACCACTAGGTGTCAGAA'+first[197:]


def test_example_and_involution():
    m = CTCF.load()
    seq1, seq2 = examples()
    assert seq1[107:144] == seq2[107:144]
    pred = [m.predict(s,125,'a') for s in (seq1,seq2)]
    assert pred[0]['focal_log_odds'] == pred[1]['focal_log_odds']
    for p,v in zip(pred,[.894,.560]):
        assert 1 - p['alt_fraction'] == pytest.approx(v,abs=.0005)
    low = m.explain(seq1,125,'A')
    high = m.explain(seq2,125,'A')
    assert low['flank_over_half'] < 1 < high['strongest_over_half']
    assert high['flank_over_half'] >= high['strongest_over_half']
    assert high['strongest_midpoint']==62
    rev = seq2.translate(str.maketrans('ACGT','TGCA'))[::-1]
    rc = m.explain(rev,125,'T')
    assert rc['strongest_midpoint']==-62
    assert rc['strongest_strand']!=high['strongest_strand']
    assert rc['flank_over_half']==pytest.approx(high['flank_over_half'])
    other = m.explain(seq2[:125]+'A'+seq2[126:],125,'G')
    assert other['strongest_over_half']==pytest.approx(high['strongest_over_half'])
    small = m.explain(seq1[116:135],9,'A')
    assert small['flank_over_half']==small['strongest_over_half']==0.
    assert small['strongest_midpoint'] is small['strongest_strand'] is None
    flat = replace(m,matrix=np.zeros_like(m.matrix))
    assert flat.explain(seq2,125,'A')['flank_over_half'] is None
    for p, alt in [(125,'G'),(125,'N'),(125,'AG'),(-1,'A')]:
        with pytest.raises(ValueError):
            m.explain(seq2,p,alt)


@pytest.mark.parametrize('limit', [None, 1, 2])
def test_explained_tsv(monkeypatch,tmp_path,limit):
    ctx = examples()
    obs = tmp_path/'observations.tsv'
    out = tmp_path/'predictions.tsv'
    obs.write_text('id\tsequence\tpos\talt\n'+''.join(
        f'{i}\t{s.lower()}\t125\ta\n' for i,s in enumerate(ctx)))
    args = [str(obs),str(out),'--explain']
    if limit:
        args += ['--top-k', str(limit)]
    monkeypatch.setattr(sys,'argv',['ctcf']+args)
    main()
    with out.open() as f:
        result = list(csv.DictReader(f, delimiter='\t'))
    assert len(result)==(limit or 2)
    model = CTCF.load()
    for i, row in enumerate(result):
        assert row['id']==str(i)
        direct = model.predict(ctx[i],125,'A')
        for col, val in direct.items():
            assert float(row[col])==pytest.approx(val,abs=1.e-10)
        assert (float(row['attenuation'])>=.5)==(float(row['flank_over_half'])>=1)


def test_match_maximum_cardinality_before_minimum_distance():
    # Greedy would let case 0 take control 2, leaving case 1 unmatched.
    x = np.arange(6)
    group = x < 2
    focal = np.array([.50,.41,.50,.59,-.41,.41])
    pos = x*1000
    pos[5] = pos[1]+509  # overlaps case 1, so cannot rescue a greedy assignment
    eligible = (~group) & (x != 5)
    def solve(candidates=eligible,depth=None,gc=None):
        return match(x*0,pos,focal,np.full(6,100) if depth is None else depth,
                     np.full(6,.4) if gc is None else gc,group,candidates)
    high, low = solve()
    np.testing.assert_array_equal(high,[0,1])
    np.testing.assert_array_equal(low,[3,2])
    # Across the GC or depth limit the remaining solution maximizes size.
    assert len(solve(depth=np.array([100,100,200,201,100,100]))[0])==1
    assert len(solve(gc=np.array([.4,.4,.45,.451,.4,.4]))[0])==1
    assert not len(solve(x<0)[0])
    with pytest.raises(ValueError):
        solve(group)
    # Identical locus separation is disallowed even with identical covariates.
    high, low = solve(x==5)
    assert 1 not in high
    pos[5] += 1
    np.testing.assert_array_equal(solve(x==5)[0],[1])


def test_cut_for_an_arbitrary_list_is_distinct_from_the_half_contrast():
    from scripts.ctcf.placement import fixed_cutoff
    m = CTCF.load()
    r = np.array([1e-7, 1e-3, .01, .2])
    a = np.array([1e-5, 1e-6, .02, .1])
    h = np.maximum(r,a)
    l = np.minimum(r,a)
    local = contrast(m,l,h,0.)
    half = m.half_affinity(r,a)
    for fraction in [.01,.4,.5,.85,.9999]:
        tau = local*fraction
        x = fixed_cutoff(m,r,a,tau)
        np.testing.assert_allclose(contrast(m,l,h,x),tau,rtol=3e-14)
        if fraction==.5:
            np.testing.assert_allclose(x,half,rtol=1e-13)
        else:
            assert np.all((x<half)==(fraction>.5))
    for invalid in [np.inf,0.,-1.,np.max(local)+1]:
        with pytest.raises(ValueError):
            fixed_cutoff(m,r,a,invalid)


def test_cutoff_near_focal_agrees_with_high_precision_equation_seven():
    from decimal import Decimal, localcontext
    m=CTCF.load()
    # Compute the direct exponential equation using 75-digit decimal arithmetic.
    with localcontext() as ctx:
        ctx.prec=75
        b,u=Decimal(m.logB).exp(),Decimal(m.logU).exp()
        alpha=Decimal(m.scale)
        for x,y in [(0.,1.e-8),(1.e-7,1.e-4),(.001,.1),(2.,4.)]:
            low,high=Decimal(x),Decimal(y)
            p=(b+low)*(u+high)
            q=(u+low)*(b+high)
            t=b+u+low+high
            d=alpha*(q/p).ln()
            for margin in [1.e-4,1.e-8,1.e-12]:
                tau=float(d)*(1-margin)
                z=(q-p)/((Decimal(tau)/alpha).exp()-1)-p
                expected=float(((t*t+4*z).sqrt()-t)/2)
                v=m.cutoff_affinity(x,y,tau)
                # The precision of long double varies across platforms.
                rtol=12*float(np.finfo(np.longdouble).eps)/margin+1.e-14
                assert v==pytest.approx(expected,rel=rtol,abs=0.)
                assert v==m.cutoff_affinity(y,x,tau)


def test_cutoff_broadcasting_and_invalid_masses():
    m=CTCF.load()
    r=np.array([[1.e-8],[1.e-7]])
    a=np.array([[1.e-4,1.e-5,1.e-3]])
    targets=np.array([.001,.1,.5])
    v=m.cutoff_affinity(r,a,targets)
    assert v.shape==(2,3)
    np.testing.assert_allclose(m.signal(a+v)-m.signal(r+v),np.tile(targets,(2,1)),atol=2.e-14)
    for f,g,t in [(1,1,.1),(-1,2,.1),(np.nan,1,.1),(0,np.inf,.1),(0,1,np.nan),(0,1,0)]:
        with pytest.raises(ValueError):
            m.cutoff_affinity(f,g,t)
