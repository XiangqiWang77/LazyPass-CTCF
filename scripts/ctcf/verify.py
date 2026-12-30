"""Offline checks of the fitted model and the released count frequencies.

Run from the repository root with python -m scripts.ctcf.verify.
The audit uses only NumPy, SciPy and the standard library. It writes no files.
"""
from __future__ import annotations

import csv

import numpy as np

from lazypass import PROJECT_ROOT
from lazypass.ctcf import CTCF
from lazypass.ranking import shortlist


def load(name):
    path = PROJECT_ROOT/'results_summary'/'ctcf'/f'{name}.csv'
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def records(rows, **fields):
    return [r for r in rows if all(r[k] == str(v) for k,v in fields.items())]


def unique(rows, **fields):
    selected = records(rows, **fields)
    if len(selected) != 1:
        raise ValueError(f'Expected one row for {fields}, found {len(selected)}')
    return selected[0]


def counts():
    joint = load('count_frequencies')
    stats = load('placement_groups')
    pairs = load('read_pairs')
    print('Read fractions reconstructed from pooled count frequencies')
    print('Panel      Group     Sites    Favored    Unlike reads')
    for key, name in [('both','EN-TEx'),('alleledb','AlleleDB')]:
        checks = []
        for group in ('low','high'):
            rows = records(joint,set=key,group=group)
            a,b,freq = np.array([[int(r[k]) for k in ('favored','other','sites')]
                                  for r in rows], dtype=float).T
            n = a+b
            # For integer counts, count cross-allele pairs among all unordered pairs.
            frac = np.average(a/n,weights=freq)
            prob = np.average(a*b/(n*(n-1)/2),weights=freq)
            summary = unique(stats,set=key,group=group)
            check = unique(pairs,set=key,depth=10,group=group)
            np.testing.assert_equal(freq.sum(),int(summary['n']))
            np.testing.assert_equal(freq.sum(),int(check['n']))
            np.testing.assert_allclose([frac,prob],[float(summary['value']),float(check['value'])],
                                       rtol=0,atol=1e-11)
            checks.append(prob)
            print(f'{name:10} {group:8} {freq.sum():6.0f} {frac:10.1%} {prob:13.1%}')
        contrast = unique(pairs,set=key,depth=10,group='change')
        np.testing.assert_allclose(checks[1]-checks[0],float(contrast['value']),atol=1e-11)


def scores():
    model = CTCF.load()
    with (PROJECT_ROOT/'examples'/'ctcf.tsv').open(newline='') as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    focal = []
    print('Synthetic G to A comparison')
    print('Context       Predicted G    Focal log odds   Full log odds    F / F_half')
    for row in rows:
        s,p,alt = row['sequence'],int(row['pos']),row['alt']
        pred = model.predict(s,p,alt)
        exp = model.explain(s,p,alt)
        _,_,mass,shared = model.scan(s,parts=True)
        a,b = mass[p,2],mass[p,0]
        half = float(model.half_affinity(a,b))
        direct = model.signal(b+half)-model.signal(a+half)
        np.testing.assert_allclose(direct,pred['focal_log_odds']/2,atol=1e-12)
        np.testing.assert_allclose(exp['flank_over_half'],shared[p]/half,rtol=1e-10)
        focal.append(pred['focal_log_odds'])
        print(f"{row['id']:12} {1-pred['alt_fraction']:12.1%} {focal[-1]:17.4f} "
              f"{pred['log_odds']:15.4f} {exp['flank_over_half']:13.4f}")
    np.testing.assert_allclose(focal[0],focal[1],rtol=1e-12)
    # Both examples have the same focal alleles. The full score resolves the tie.
    # Put the weaker full score first to check that input order cannot determine it.
    seq = [row['sequence'] for row in rows[::-1]]
    args = (model,seq,[int(r['pos']) for r in rows[::-1]], [r['alt'] for r in rows[::-1]],1)
    a = shortlist(*args)
    b = shortlist(*args,prune=False)
    np.testing.assert_array_equal(a.index,b.index)
    np.testing.assert_array_equal(a.index,[1])
    np.testing.assert_allclose(a.log_odds,b.log_odds)
    print('Halving equation and exact top-1 ranking verified.')


def matched():
    """Check the direction and mean change in each set of pairs in Fig. 4."""
    grid, stats = load('matched_shares'), load('matched_pairs')
    print('Matched sites with lower favored read share at the sufficient match')
    for key, name in [('both','EN-TEx'),('alleledb','AlleleDB')]:
        rows = records(grid,set=key)
        low,high,n = np.array([[float(r[k]) for k in ('low','high','pairs')]
                               for r in rows]).T
        summary = unique(stats,set=key,group='all',metric='share')
        nlower, ntied = n[high<low].sum(), n[high==low].sum()
        np.testing.assert_array_equal([nlower,ntied,n.sum()],
            [int(summary[k]) for k in ('lower','tied','pairs')])
        # Each coordinate in the released table was rounded to 0.01 percentage point.
        change = np.average(high-low, weights=n)
        np.testing.assert_allclose(change,100*float(summary['difference']),rtol=0,atol=.01)
        print(f"{name:10} {int(nlower)} of {int(n.sum())} pairs  "
              f"({change:+.1f} percentage points on average)")


def lists():
    grid, top, cut = [load(f) for f in ('membership_grid','top','placement_cutoff')]
    print('Directional hits among the selected variants')
    for key, name in [('both','EN-TEx'),('alleledb','AlleleDB'),('adastra','ADASTRA')]:
        s = unique(cut,set=key,budget='0.01')
        u = unique(top,set=key,model='lp',budget='0.01')
        v = unique(top,set=key,model='local',budget='0.01')
        for r in records(grid,set=key):
            x, y = float(r['mean_focal']), float(r['mean_full'])
            if not 0 <= y <= x+1e-11:
                raise ValueError(f'Invalid score bound in {key}')
            kept_focal = x >= float(s['focal_cutoff'])-1e-11
            kept_full = y >= float(s['cutoff'])-1e-11
            np.testing.assert_array_equal([kept_focal, kept_full],
                                          [r['group']!='in', r['group']!='out'])
        def totals(category):
            rows = records(grid,set=key,group=category)
            return np.array([sum(int(r[f]) for r in rows) for f in ('n','successes')])
        same, added, removed = [totals(g) for g in ('kept','in','out')]
        np.testing.assert_array_equal(same + added, [int(u['selected']),int(u['correct'])])
        np.testing.assert_array_equal(same + removed, [int(v['selected']),int(v['correct'])])
        np.testing.assert_array_equal(removed, [int(s['removed']),int(s['removed_correct'])])
        np.testing.assert_array_equal(added, [int(s['removed']),int(s['new_correct'])])
        print(f"{name:10} {v['correct']} to {u['correct']} of {u['selected']} "
              f"({removed[1]} removed, {added[1]} added)")


def main():
    scores()
    print()
    counts()
    print()
    matched()
    print()
    lists()


if __name__ == '__main__':
    main()
