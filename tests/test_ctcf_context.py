"""Numerical checks of sequence profiles, count displays and tissue comparisons."""
from itertools import combinations, permutations
from math import comb

import numpy as np
import pandas as pd
import pytest

from lazypass import PROJECT_ROOT
from lazypass.ctcf import CTCF
from scripts.ctcf import atlas, graphics, recurrence, tables, verify
from scripts.ctcf.bootstrap import interval
from scripts.ctcf.ink import data, get
from scripts.ctcf.tissue_controls import balanced_sets, distinct_donors


def test_bootstrap_excludes_original_statistic_and_undefined_resamples():
    r = interval([912., 1., np.nan, 2., np.inf, 3.])
    assert r['valid']==3 and r['value']==912.
    assert r['se']==pytest.approx(1.)
    assert np.isnan(interval([1.,2.])['se'])
    # A constant paired difference has zero uncertainty regardless of marginal variation.
    draws = np.array([0.,4.,8.,10.])
    assert interval(draws-(draws-1))['se']==0


def test_read_share_bins_keep_reflected_boundaries_together():
    favored = np.array([0,19,20,39,40,50,60,61,80,81,100])
    n = np.full(len(favored),100)
    weight = np.arange(1,len(favored)+1)
    f = graphics.counts_by_bin(favored,n-favored,weight)
    np.testing.assert_array_equal(f,[3,7,18,17,21])
    np.testing.assert_array_equal(f,graphics.counts_by_bin(n-favored,favored,weight)[::-1])
    for a,b in [(0,0), (-1,2), (1,-1)]:
        with pytest.raises(ValueError):
            graphics.counts_by_bin(np.array([a]),np.array([b]),np.ones(1))


def test_middle_bins_and_two_read_means_from_joint_counts():
    hist, means = data('count_frequencies'), data('placement_groups')
    for key,expected in [('both',[91,23]),('alleledb',[154,78])]:
        for name,central in zip(('low','high'),expected):
            v=hist[(hist['set']==key)&(hist.group==name)]
            fav,oth,num=v[['favored','other','sites']].to_numpy().T
            bins=graphics.counts_by_bin(fav,oth,num)
            assert bins[2]==central
            assert bins.sum()==get(means,set=key,group=name).n


def test_saturation_map_against_independent_full_scans_and_reverse_complement():
    examples=pd.read_csv(PROJECT_ROOT/'examples'/'ctcf.tsv',sep='\t')
    s=examples.loc[1,'sequence']
    rc=s.translate(str.maketrans('ACGT','TGCA'))[::-1]
    ref=pd.DataFrame({'seq_ref':[examples.loc[0,'sequence'],s,rc], 'alt':['A','A','T']})
    m=CTCF.load()
    p=int(examples.loc[1,'pos'])
    seq,alt,start,strand,distance,keep=atlas.separated_sites(ref,m,pos=p)
    np.testing.assert_array_equal(keep,[False,True,True])
    np.testing.assert_array_equal(distance,[62,-62])
    np.testing.assert_array_equal(strand,[0,1])
    word,delta,base,fav,other=atlas.substitutions(seq,alt,start,strand,m)
    for result in [word,delta,base,fav,other]:
        np.testing.assert_allclose(result[0],result[1],atol=1.e-11)
    np.testing.assert_allclose(fav[:, :91],other[:, :91],atol=1.e-11)
    np.testing.assert_allclose(fav[:,128:],other[:,128:],atol=1.e-11)
    assert np.all(fav[:,109]>other[:,109])
    before=m.predict(s,p,'A')
    assert base[0]==pytest.approx(before['log_odds'])
    assert fav[0,109]-other[0,109]==pytest.approx(abs(before['focal_log_odds']))
    for j in range(19):
        pos=p+62-9+j
        assert 'ACGT'[word[0,j]]==s[pos]
        for code,b in enumerate('ACGT'):
            new=m.predict(s[:pos]+b+s[pos+1:],p,'A')
            assert new['focal_log_odds']==pytest.approx(before['focal_log_odds'],abs=1.e-11)
            expected=(abs(new['log_odds'])-abs(before['log_odds']))/abs(before['focal_log_odds'])
            assert delta[0,j,code]==pytest.approx(expected,abs=1.e-10)


def test_exact_cutoff_counts_at_the_empirical_threshold_and_monotonicity():
    cut,counts=data('placement_cutoff'),data('cutoff_profile')
    for key,z in counts.groupby('set'):
        r=get(cut,set=key,budget=.01)
        a=get(z,at_cutoff=1)
        assert a.threshold==pytest.approx(r.cutoff)
        assert a.removed==a.focal==r.removed
        assert a.without==r.necessary
        assert a.one==r.removed-r.sufficient
        assert a.full==0
        assert (np.diff(z.threshold)>0).all()
        for label in ['full','one','without','focal']:
            assert z[label].is_monotonic_decreasing
            assert z.iloc[0][label]==r.removed
            assert z.iloc[-1][label]==0
            assert (z.focal>=z[label]).all() and (z[label]>=z.full).all()


def test_precision_recall_and_list_membership_agree_at_every_budget():
    pr,top=data('curve'),data('top')
    take=top[top['set'].isin(graphics.DATA)&top.model.isin(['local','ratio','lp'])]
    assert len(take)==3*3*5
    for r in take.itertuples():
        row=get(pr,set=r.set,model=r.model,k=r.selected)
        assert row.n_correct==r.correct
        assert row.precision==pytest.approx(r.correct/r.selected)
        assert row.recall==pytest.approx(r.correct/r.positive)


def test_number_of_qualifying_tissue_pairs_by_enumeration():
    for n in range(2,11):
        for h in range(n+1):
            flags=[1]*h+[0]*(n-h)
            positive=sum(a*b for a,b in combinations(flags,2))
            assert recurrence.two_successes(h,n)==pytest.approx(positive/comb(n,2))
    for a,b in [(1,1),(2,-1),(5,4),(0.5,3),(np.inf,10)]:
        with pytest.raises(ValueError):
            recurrence.two_successes(a,b)


def test_recurrence_weights_variants_equally_and_pools_counts_before_thresholding():
    meta,obs=[],[]
    for i in range(12):
        snv=dict(chrom='chr10',pos0=2_000_000*i,reference='C',alt='G')
        sign=1 if i%2 else -1
        hi=i>=6
        meta.append(dict(**snv,local=sign*.4,lp=sign*(.2 if hi else .4),split='test'))
        # Three sites have two tissues and three have more. All have the same weight.
        n=4 if i%6<3 else 2
        for j in range(n):
            winner=-sign if hi and j==0 else sign
            for k in range(2):
                a,b=(4,1) if winner==1 else (1,4)
                obs.append(dict(**snv,tissue=str(j),ca=a,cr=b,donor=k,isolated=True))
    counts=[]
    table=pd.DataFrame(recurrence.within_variants(pd.DataFrame(meta),pd.DataFrame(obs),counts=counts))
    r=get(table,group='all',depth=10,minimum=2,metric='directional')
    assert r.n0==r.n1==6
    assert r.low==1 and r.high==.25
    assert r.value==pytest.approx(-.75)
    assert get(table,group='all',depth=10,minimum=2,metric='either').value==0
    high=pd.DataFrame(counts).query('group=="all" & flank=="high"')
    assert high[['tissues','sites','directional','either']].values.tolist()==[[2,3,0,3],[4,3,9,18]]


def test_grouped_pair_counts_restore_equal_site_weights_and_enforce_feasible_totals():
    # One eligible pair at two tissues and six at four tissues. Each SNV has one vote.
    rows=[dict(group='all', depth='10', flank='high', sites='1', tissues='2', directional='1'),
          dict(group='all', depth='10', flank='high', sites='1', tissues='4', directional='0')]
    opts=dict(group='all', depth=10, flank='high', metric='directional')
    assert verify.reconstruct_pairs(rows, minimum=2, **opts)==(2,.5)
    assert verify.reconstruct_pairs(rows, minimum=3, **opts)==(1,0.)
    for bad in ([], rows+rows, [dict(rows[0],directional='2')], [dict(rows[1],sites='0')]):
        with pytest.raises(ValueError):
            verify.reconstruct_pairs(bad, minimum=2, **opts)


def test_equal_depth_probability_against_all_subsamples():
    for depth in (10,20):
        n=depth+2
        prob=recurrence.standardized(np.arange(n+1),n,depth)
        for k in range(n+1):
            reads=[1]*k+[0]*(n-k)
            hits=0
            for subset in combinations(reads,depth):
                count=sum(subset)
                hits+=int(np.log((count+.5)/(depth-count+.5))>=.4)
            assert prob[k]==pytest.approx(hits/comb(n,depth),abs=1.e-12)
    for f,n,d in [(2,4,10),(2,10,7),(3.5,20,20),(12,11,10)]:
        with pytest.raises(ValueError):
            recurrence.standardized(f,n,d)


def test_pair_mean_product_matches_direct_tissue_pair_average():
    p=np.array([.19,0.,1.,.78,.92,.44])
    for n in range(2,len(p)+1):
        expected=np.mean([a*b for a,b in combinations(p[:n],2)])
        assert recurrence.mean_product(p[:n].sum(),(p[:n]**2).sum(),n)==pytest.approx(expected)
    with pytest.raises(ValueError):
        recurrence.mean_product(.5,.25,1)
    raw=data('tissue_recurrence')
    a=get(raw,metric='standardized',minimum=2,depth=20,group='all')
    assert np.round([a.low,a.high,a.value,a.se],3).tolist()==[.497,.226,-.271,.074]


def test_depth_matching_prefers_cardinality_and_respects_both_tissues():
    # The first strong site has two possible partners. The second has only one.
    d=np.array([[20,20],[12,12],[20,20],[40,40],[19,48],[12,12]])
    score=np.array([.4,.6,.2,.1,.2,-.1])
    a,b=balanced_sets(d,score)
    assert set(zip(a,b))=={(0,3),(1,2)}
    assert all(len(v)==0 for v in balanced_sets(d,np.ones(len(d))))


def test_donor_selection_enforces_distinct_identity_and_lexicographic_ties():
    a=np.array([[10,12,55,10],[11,20,40,13],[10,10,10,10],[0,0,0,0]])
    b=np.array([[41,45,65,12],[18,55,20,20],[10,10,10,10],[0,0,0,0]])
    low,ii,jj=distinct_donors(a,b)
    for k in range(len(a)):
        rank=lambda t: (min(a[k,t[0]],b[k,t[1]]),a[k,t[0]]+b[k,t[1]])
        pair=max(permutations(range(a.shape[1]),2),key=rank)
        assert pair==(ii[k],jj[k])
        assert low[k]==rank(pair)[0]


def test_oriented_odds_preserve_exact_ties_for_swapped_alleles():
    # 3:7 occurs once directly, again reciprocally and once as 9:21.
    a=[1,3,4,0,5,8,2]
    b=[3,1,10,20,1,0,2]
    direction=[1,-1,1,1,1,0,1]
    np.testing.assert_equal(atlas.odds_order(a,b,direction),[1,1,1,0,3,2,2])
    np.testing.assert_equal(atlas.odds_order(b,a,-np.array(direction)),[1,1,1,0,3,2,2])


def test_clustered_triangles_use_the_identical_tissue_pairs_in_opposite_order():
    names,tree,z=graphics.tissue_matrix()
    t=data('tissue_similarity').query('depth==10')
    s=t.pivot(index=['first','second'],columns='group',values='spearman').dropna()
    assert len(s)==335 and len(names)==28
    assert len(tree['leaves'])==28
    assert np.isnan(z.diagonal()).all()
    assert np.array_equal(np.isnan(z),np.isnan(z.T))
    for (a,b),row in s.iterrows():
        i,j=sorted((names.index(a),names.index(b)))
        assert z[i,j]==row.strong and z[j,i]==row.weak


def test_tables_and_offline_checks_use_the_released_aggregates(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(tables,'TABLES',tmp_path)
    tables.main()
    tabs=list(tmp_path.glob('*.tex'))
    for t in tabs:
        content=t.read_text()
        assert '95\\%' not in content and '\\withci{' not in content
    assert '\\withse{' in (tmp_path/'tissue_pairs.tex').read_text()
    assert '\\keyvalue{0.813}' in (tmp_path/'concordance.tex').read_text()
    assert r'3,501 & 288 & 1\% & 36 & 29' in (tmp_path/'recurrence.tex').read_text()
    verify.main()
    out=capsys.readouterr().out
    for s in ['129/130 sites','54.9%','334/335 higher','265/265 higher','46.0%','23.5%']:
        assert s in out
