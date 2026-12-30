"""Reconstruct the empirical plots and test the arithmetic behind bold entries."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from lazypass import PROJECT_ROOT
from scripts.ctcf.read_pairs import unlike
from scripts.ctcf import tables, verify


def test_every_unordered_pair_has_one_vote():
    for n in range(2,21):
        for k in range(n+1):
            reads = [0]*(n-k)+[1]*k
            expected = np.mean([i!=j for i,j in combinations(reads,2)])
            assert unlike(k,n)==pytest.approx(expected)
            assert unlike(n-k,n)==pytest.approx(expected)
    for k,n in ((0,1), (1,0), (-1,8), (11,10), (5.1,10), (0,np.nan)):
        with pytest.raises(ValueError):
            unlike(k,n)


def test_subsampling_preserves_the_mean_pair_fraction():
    # Average over every 4-read subsample, without any fitted probability model.
    for k in range(9):
        reads = [1]*k+[0]*(8-k)
        a = np.mean([unlike(sum(x),4) for x in combinations(reads,4)])
        assert a==pytest.approx(unlike(k,8))


def test_offline_audit(capsys):
    verify.main()
    text = capsys.readouterr().out
    for s in ('89.4%', '56.0%', '67.2%', '53.2%', '75.6%', '56.9%', '38.4%',
              '44.9%', '27.5%', '43.7%', '14 of 20 pairs', '76 of 110 pairs',
              '165 to 173 of 195'):
        assert s in text


def read(name):
    return pd.read_csv(PROJECT_ROOT/'results_summary'/'ctcf'/f'{name}.csv')


def test_score_grid_reconstructs_each_side_of_the_cutoff():
    df = read('membership_grid')
    assert df.width.eq(.025).all()
    assert (df.n>=df.successes).all()
    assert np.array_equal(df.xbin<0,df.group.eq('in'))
    assert np.array_equal(df.ybin<0,df.group.eq('out'))
    for label,grid in df.groupby('set'):
        t = read('placement_cutoff')
        v = t[(t['set']==label)&t.budget.eq(.01)].iloc[0]
        x, y = grid.mean_focal, grid.mean_full
        # A mean of valid score pairs has to satisfy the score bound itself.
        assert (x >= 0).all() and (y >= 0).all()
        assert (y <= x+1e-11).all()
        for val, idx, cut in [(x, grid.xbin, v.focal_cutoff), (y, grid.ybin, v.cutoff)]:
            lo = cut+idx*grid.width
            assert (val >= lo-1e-11).all() and (val < lo+grid.width+1e-11).all()
            assert np.array_equal(val >= cut-1e-11, idx >= 0)
        assert grid.n.sum()==v.k+v.removed
        assert x.max()<2.77 and y.max()<2.77


@pytest.mark.parametrize('key', ['both','alleledb'])
def test_distance_and_dose_in_the_observed_plots(key):
    xy=read('match_distance_reads')
    tab=read('placement_groups')
    dose=read('placement_dose')
    freq=read('count_frequencies')
    pairs=read('read_pairs')
    def check(df):
        return df[df['set']==key]
    xy,tab,dose,freq,pairs=map(check,[xy,tab,dose,freq,pairs])
    assert xy.distance.between(10,100).all()
    assert xy.percent.between(0,100).all()
    for label,q in [('single',xy), ('separated',xy[xy.distance>=28])]:
        rec = tab[tab.group.eq(label)].iloc[0]
        assert q.n.sum()==rec.n
        assert abs(np.average(q.percent,weights=q.n)-100*rec.value)<=.5
    for label,mask in [('low',dose.left<0), ('high',dose.left>=0)]:
        vals=dose[mask]
        rec=tab[tab.group.eq(label)].iloc[0]
        counts=freq[freq.group.eq(label)]
        assert vals.n.sum()==rec.n==counts.sites.sum()
        assert np.average(vals.value,weights=vals.n)==pytest.approx(rec.value)
        for depth in [10,20]:
            d=counts[(counts.favored+counts.other)>=depth]
            m=unlike(d.favored,d.favored+d.other)
            p=pairs[pairs.group.eq(label)&pairs.depth.eq(depth)].iloc[0]
            assert d.sites.sum()==p.n
            assert np.average(m,weights=d.sites)==pytest.approx(p.value)
    assert (pairs.valid==2000).all()


def test_bold_is_driven_by_the_two_primary_metrics(tmp_path,monkeypatch):
    monkeypatch.setattr(tables,'TABLES',tmp_path)
    tables.quantitative()
    table=(tmp_path/'quantitative.tex').read_text()
    scores=read('scores')
    for family, models in tables.FAMILIES:
        part=table.split(r'\blockrow{'+family+'}')[1].split(r'\blockrow')[0]
        for key in ['both','alleledb']:
            s=scores[(scores['set']==key)&scores.model.isin(models)]
            for metric,extrema,d in [('wr',max,3),('nll',min,4)]:
                values=s[s.metric.eq(metric)].set_index('model').value
                best=f'{extrema(values):.{d}f}'
                for model in models:
                    row=next(t for t in part.splitlines() if tables.LABELS[model]+' &' in t)
                    val=f'{values[model]:.{d}f}'
                    assert (r'\keyvalue{'+val+'}' in row) == (val==best)
    assert tables.best([2,3,3])==['2',r'\keyvalue{3}',r'\keyvalue{3}']
    assert tables.best([4,1,3],lower=True)==['4',r'\keyvalue{1}','3']
