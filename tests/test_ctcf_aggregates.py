"""Cross-check the released numerical summaries without loading biological records."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import pytest

from lazypass import PROJECT_ROOT
from lazypass.ctcf import CTCF

OUT = PROJECT_ROOT / 'results_summary' / 'ctcf'


@lru_cache
def table(name):
    return pd.read_csv(OUT/(name+'.csv'))


def one(name, **filters):
    data = table(name)
    for key, value in filters.items():
        data = data[data[key] == value]
    assert len(data) == 1, (name, filters)
    return data.iloc[0]


def test_training_parameters_from_validation_selection():
    fixed = table('validation')
    grid = fixed[fixed.model.str.endswith(('_cap','_base'))]
    assert len(grid) == 4*5*2
    choice = grid.loc[grid.nll.idxmin(),'model']
    assert choice == 'H11_100_cap'
    refit = table('matrix_validation')
    refit = refit[refit.model.str.startswith(choice+'_')]
    params = json.loads((OUT/'model.json').read_text())
    assert refit.loc[refit.nll.idxmin(),'penalty'] == params['penalty'] == 10
    model = CTCF.load()
    start = table('learned_matrix')[['start_'+b for b in 'ACGT']].to_numpy()
    np.testing.assert_allclose((model.matrix-start).sum(axis=1), 0, atol=1e-10)
    assert params['max_score'] == pytest.approx(model.scale*(model.logU-model.logB))
    for name in ['combined_weights.json','deepallele_mixtures.json']:
        for coefs in json.loads((OUT/name).read_text()).values():
            assert list(coefs.values()) == [0.5, 0.5]


@pytest.mark.parametrize('panel,counts',[('both',(270,42,40,20,14)),('alleledb',(817,131,126,110,76))])
def test_placement_groups_match_histograms_and_pairs(panel,counts):
    total, high, single, pairs, lower = counts
    for key,n,index in [('low',total-high,0), ('high',high,1)]:
        t = one('placement_groups',set=panel,group=key)
        observed = one('attenuation_means',set=panel,high=index,metric='fraction',cut=.4,half=.5)
        assert t.n == observed.n == n
        assert t.value == pytest.approx(observed.value)
    h = table('placement_histogram')
    h = h[h['set']==panel]
    assert h.n.sum()==high and h.loc[h.start>=0,'n'].sum()==single
    assert one('placement_fractions',set=panel,contrast='sufficient').positive==single
    a = one('matched_pairs',set=panel,group='all',metric='share')
    assert a.lower+a.higher+a.tied == a.pairs == pairs and a.lower==lower
    assert a.high-a.low == pytest.approx(a.difference)
    z = table('matched_shares')
    z = z[z['set']==panel]
    assert z.pairs.sum()==pairs
    # At the displayed precision, the side of the diagonal is preserved.
    assert z.loc[z.high < z.low, 'pairs'].sum() == a.lower
    assert z.loc[z.high == z.low, 'pairs'].sum() == a.tied
    for side in ['high','low']:
        assert abs(np.average(z[side],weights=z.pairs)-100*a[side])<=.005
    for key,bound in [('abs_focal',.1), ('log2_depth',1.), ('gc',.05)]:
        distance = one('matched_pairs',set=panel,group='all',metric=key)
        assert distance.max_distance <= bound + 1.e-10


@pytest.mark.parametrize('panel,hits,flanks',[('both',57,112),('alleledb',173,246),('adastra',77,453)])
def test_ranking_conservation(panel,hits,flanks):
    for budget in (.005,.01,.02,.05,.10):
        a = one('top',set=panel,model='lp',budget=budget)
        t = one('pruning',set=panel,fraction=budget)
        assert a.n==t.n and t.k==a.selected==int(np.ceil(a.n*budget))
        assert a.ref+a.alt==t.k and a.ref_right+a.alt_right==a.correct
        assert t.k<=t.flanks<=t.n and t.max_error<4.e-15
        assert a.correct/t.k == pytest.approx(a.value)
        cut = one('placement_cutoff',set=panel,budget=budget)
        assert cut.k == t.k and cut.cutoff == pytest.approx(t.threshold, abs=1e-11)
        assert cut.focal_cutoff >= cut.cutoff
        assert cut.separated <= cut.sufficient <= cut.removed
        assert cut.both <= min(cut.sufficient, cut.necessary)
        if budget==.01:
            b = one('top',set=panel,model='local',budget=budget)
            j = one('overlap',set=panel,left='lp',right='local')
            assert t.flanks==flanks and hits==a.correct
            assert cut.removed==j.k-j.shared
            assert cut.new_correct==j.a_only and cut.removed_correct==j.b_only
            if panel=='alleledb':
                assert (cut.removed, cut.sufficient, cut.separated, cut.halved) == (24,24,23,21)
            assert j.k==t.k and hits-b.correct==j.a_only-j.b_only
            assert 0<=j.a_only<=j.k-j.shared and 0<=j.b_only<=j.k-j.shared
            assert one('placement_rank',set=panel,model='lp').correct==hits


def test_tissue_and_external_validation_panels():
    sites = table('tissue_detail')
    keep = sites[(sites.n0>=5)&(sites.n1>=5)]
    assert len(keep)==28
    assert (keep.mean0>keep.mean1).sum()==27
    ranked = table('tissue_rank')
    top = one('tissue_hits',set='both',model='lp',min_depth=20,budget=.01)
    assert top.correct == ranked.iloc[0].right == 29
    assert ranked.n.sum()==top.n==3501
    assert top.k==36 and ranked.iloc[1].right==42
    validation = table('screen/validation')
    assert validation.n.eq(52765).all() and validation.selected.eq(528).all()
    assert dict(zip(validation.model, validation.correct)) == {
        'archive':97,'fixed':136,'local':154,'lp':159,
        'ratio':155,'diff':192,'ratio_plus':177,'diff_plus':189}
