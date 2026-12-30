"""Offline checks of the fitted model and the released count frequencies.

Run from the repository root with python -m scripts.ctcf.verify.
The audit uses only NumPy, SciPy and the standard library. It writes no files.
"""
from __future__ import annotations

import csv
from math import comb, fsum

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
        root = model.cutoff_affinity(a,b,1.)
        np.testing.assert_allclose(abs(model.signal(a+root)-model.signal(b+root)),1.,atol=1e-12)
        np.testing.assert_equal(shared[p]>root,abs(pred['log_odds'])<1.)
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
    profiles = load('cutoff_profile')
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
        counts_at_cut = unique(profiles,set=key,at_cutoff=1)
        np.testing.assert_allclose(float(counts_at_cut['threshold']),float(s['cutoff']),atol=1e-11)
        np.testing.assert_array_equal([int(counts_at_cut[k]) for k in ['focal','one','without','full']],
                                      [removed[0],removed[0]-int(s['sufficient']),int(s['necessary']),0])
        print(f"{name:10} {v['correct']} to {u['correct']} of {u['selected']} "
              f"({removed[1]} removed, {added[1]} added)")


def motif():
    """Check the three distance profiles, base tallies and weighted substitution means."""
    profiles, bases, changes = map(load, ('motif_tracks','flank_bases','flank_substitutions'))
    distances = load('match_distance_reads')
    sizes = [sum(int(r['n']) for r in records(distances,set=k) if int(r['distance'])>=28)
             for k in ('both','alleledb')]
    np.testing.assert_equal(sizes, [30,100])
    for a,b in [(28,49),(50,74),(75,100)]:
        n = sum(int(r['n']) for r in distances if a<=int(r['distance'])<=b)
        track = records(profiles,first=a,last=b)
        np.testing.assert_equal([int(r['offset']) for r in track], list(range(-40,110)))
        for r in track:
            np.testing.assert_equal(int(r['n']), n)
            if abs(int(r['offset']))>=19:
                np.testing.assert_allclose(float(r['favored']),float(r['other']),atol=1e-11)
            elif int(r['offset'])==0 and float(r['favored'])-float(r['other']) < .4:
                raise ValueError('Weak focal variant in the strong-site mean profile')
    response = []
    np.testing.assert_equal(len(bases),19)
    for j in range(1,20):
        r = unique(bases,column=j)
        np.testing.assert_equal(sum(int(r[k]) for k in 'ACGT'),sum(sizes))
        parts = [unique(changes,column=j,set=key) for key in ('both','alleledb','pooled')]
        np.testing.assert_equal([int(q['n']) for q in parts],sizes+[sum(sizes)])
        arr = np.array([[float(q[k]) for k in 'ACGT'] for q in parts])
        np.testing.assert_allclose(np.average(arr[:2],axis=0,weights=sizes),arr[2],atol=1e-11)
        # Exactly one of four assignments at a site leaves the native base unchanged.
        obs = np.array([float(q['other_mean']) for q in parts])
        np.testing.assert_allclose(arr.sum(axis=1)/3,obs,atol=1e-11)
        response.append(obs)
    response = np.array(response)
    np.testing.assert_equal(np.argsort(-response,axis=0)[:3]+1, [[10,10,10],[13,13,13],[5,5,5]])
    j = int(response[:,2].argmax())+1
    print(f"Shared motif column {j}: G at {unique(bases,column=j)['G']}/{sum(sizes)} sites, "
          f"mean change {response[j-1,2]:.1%} of the focal contrast.")


def reconstruct_pairs(rows, *, group, depth, minimum, metric, flank):
    """Average within-site probabilities from unordered pairs binned by coverage."""
    selected = records(rows, group=group, depth=depth, flank=flank)
    freq = {}
    for r in selected:
        m, count = int(r['tissues']), int(r['sites'])
        if m < 2 or count < 1 or m in freq:
            raise ValueError('Expected one positive site count per coverage bin')
        total = float(r[metric]) if metric == 'standardized' else int(r[metric])
        pairs = comb(m, 2)
        if not 0 <= total <= pairs*count:
            raise ValueError('Number of qualifying pairs is outside the feasible range')
        freq[m] = (count, total/pairs)
    keep = [freq[m] for m in freq if m >= int(minimum)]
    n = sum(count for count, _ in keep)
    if not n:
        raise ValueError('No eligible sites')
    return n, fsum(p for _, p in keep)/n


def concordance():
    """Reconstruct pairwise summaries and check the variant-level comparisons."""
    rows = load('tissue_similarity')
    comparisons = {}
    for depth in (10,20):
        for field in ('spearman','oriented'):
            pair = {}
            for v in records(rows,depth=depth):
                label = v['first'],v['second']
                if int(v['n'])<20:
                    np.testing.assert_equal(v[field],'')
                    continue
                pair.setdefault(label,{})[v['group']] = float(v[field])
            np.testing.assert_equal(len(pair),378)
            comparisons[f'{field}@{depth}'] = [[d['weak'],d['strong']] for d in pair.values()
                                                if len(d)==2]
    controls = load('tissue_controls')
    for method in ('matched','different'):
        v = records(controls,method=method)
        if method=='matched':
            np.testing.assert_equal([r['n_weak'] for r in v],[r['n_strong'] for r in v])
        comparisons[method] = [[float(r['weak']),float(r['strong'])] for r in v]
    print('Tissue pairs, medians for weak and strong focal effects')
    for method,values in comparisons.items():
        a,b = np.array(values).T
        higher = int((b>a).sum())
        if not np.all(np.abs(values)<=1):
            raise ValueError('Correlation outside [-1,1]')
        print(f'{method:14} {np.median(a):.3f}   {np.median(b):.3f}   {higher}/{len(a)} higher')
    details = load('tissue_detail')
    np.testing.assert_equal(sum(float(d['mean1'])<float(d['mean0']) for d in details),27)
    shares = load('tissue_share')
    print('Probability that two tissues both have a strong effect in the predicted direction')
    pair_counts = load('tissue_pair_counts')
    for d in load('tissue_recurrence'):
        fields = {k:d[k] for k in ('group','depth','minimum','metric')}
        for i, flank in enumerate(('low','high')):
            n, prob = reconstruct_pairs(pair_counts, **fields, flank=flank)
            np.testing.assert_equal(n, int(d[f'n{i}']))
            np.testing.assert_allclose(prob, float(d[flank]), rtol=0, atol=1e-11)
        low, high = float(d['low']),float(d['high'])
        np.testing.assert_allclose(high-low,float(d['value']),atol=1e-11)
        if d['depth']=='10':
            r = unique(shares,set='both',group=d['group'],min_tissues=d['minimum'])
            np.testing.assert_equal([d['n0'],d['n1']],[r['n0'],r['n1']])
        if d['group']=='all' and d['minimum']=='2' and d['metric'] in ('directional','standardized'):
            setting='Minimum' if d['metric']=='directional' else 'Fixed'
            print(f"{setting} depth {d['depth']}: {low:.1%} ({d['n0']} SNVs) and "
                  f"{high:.1%} ({d['n1']} SNVs)")


def main():
    scores()
    print()
    counts()
    print()
    matched()
    print()
    lists()
    print()
    motif()
    print()
    concordance()


if __name__ == '__main__':
    main()
