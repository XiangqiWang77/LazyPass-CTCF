"""Recompute headline results from the released summaries with NumPy and Python."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from math import ceil, fsum, sqrt
from pathlib import Path

import numpy as np

from lazypass.constants import BASES, RC_BASE, SNV_CLASSES
from lazypass.readout import (PENALTIES, WEIGHTS, Readout, flip_features,
                              ridge_path, summarize)

ROOT = WEIGHTS.parent


def rows(name, root=ROOT):
    with (Path(root) / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b, label):
    np.testing.assert_allclose(float(a), float(b), rtol=1e-8, atol=1e-9,
                               err_msg=str(label))


def recalculate(parts):
    """Combine raw moments before centering, including across substitutions."""
    def total(key):
        return fsum(float(row[key]) for row in parts)
    w, y, yy, z, zz, yz = [total('sum_' + key) for key in ('w','y','yy','z','zz','yz')]
    wr = (yz - y*z/w) / sqrt((yy - y*y/w) * (zz - z*z/w))
    return int(total('n')), wr, (yy + zz - 2*yz) / w


def accuracy():
    combined = defaultdict(list)
    for r in rows('moments'):
        combined[r['panel'], r['model']].append(r)
        if r['panel'] in ('test', 'reserve'):
            combined['both', r['model']].append(r)
    references = rows('accuracy') + [r for r in rows('run_accuracy')
                                     if r['panel']=='replicate' and r['subgroup']=='all']
    stats = {}
    for r in references:
        key = r['panel'], r['model']
        parts = combined[key]
        require(len(parts) > 0 and key not in stats, key)
        n, corr, error = recalculate(parts)
        require(n == int(r['n']), key)
        close(corr, r['wr'], key)
        close(error, r['mse'], key)
        stats[key] = corr, error
    require(combined.keys() == stats.keys(), 'Inconsistent score tables')
    for item in rows('comparisons'):
        p = item['panel']
        a, b = (stats[p, item[k]] for k in ('model','against'))
        close(a[0]-b[0], item['delta'], p)
        close(a[1]-b[1], item['loss_delta'], p)
    for p in ('val','both','replicate','outside','alleledb'):
        r, loss = stats[p,'tied']
        print(f'{p:>11}    weighted r = {r:.6f}    weighted MSE = {loss:.6f}')
    print(f'{len(stats)} model and panel combinations checked against weighted moments')
    return stats


def selection():
    paths = defaultdict(list)
    for r in rows('validation'):
        paths[r['encoder'], r['model']].append(r)
    for key, path in paths.items():
        np.testing.assert_allclose([float(t['penalty']) for t in path], PENALTIES)
        winners = [row for row in path if int(row['best'])]
        require(len(winners) == 1, key)
        close(winners[0]['mse'], min(float(row['mse']) for row in path), key)
    choice = next(t for t in paths['extended','tied'] if int(t['best']))
    close(choice['penalty'], json.loads(WEIGHTS.read_text())['penalty'], 'Selected penalty')
    for r in rows('iterations'):
        key = r['selection']
        curve = [t for t in rows('iteration_paths') if t['updates'] == r['updates']]
        require(len(curve) == len(PENALTIES), 'Incomplete iteration comparison')
        best = min(curve, key=lambda t:float(t[key]))
        close(best[key], r['validation'], 'Iteration selection')
        close(best['penalty'], r['penalty'], 'Iteration penalty')
    print(f"{len(paths)} ridge paths checked, primary validation penalty = {choice['penalty']}")


def contrasts():
    for source, axis, n in [('encoders','encoder',6),('folds','fold',5),('refits','panel',4)]:
        scores = defaultdict(dict)
        for row in rows(source):
            if source == 'encoders' and row['panel'] != 'test':
                continue
            if source == 'refits' and not row['panel'].startswith('donor_'):
                continue
            scores[row[axis]][row['model']] = float(row['wr'])
        require(len(scores) == n, source)
        for tag, r in scores.items():
            require(r['separate'] > r['offset'], (tag, 'shared slope'))
            if source != 'refits':
                require(r['separate'] > r['reference'], (tag, 'reference slope'))
    print('Direction checked for 6 frozen encoders, 5 chromosome groups and 4 donor holdouts')


def counts():
    groups = ('both','replicate','outside','alleledb')
    totals = {r['panel']:int(r['neg2']) for r in rows('panels')}
    for table in ('runs','recurrence'):
        for row in rows(table):
            if int(row['matched']):
                continue
            e, n, a, b = (int(row[k]) for k in ('exposed','n','cases','others'))
            close(a/e, row['rate'], table)
            close(b/(n-e), row['base'], table)
            close(a/e-b/(n-e), row['difference'], table)
            p = row['panel']
            if p in groups and row['comparison']=='alt_run' and float(row['threshold'])==2:
                require(totals[p] == a+b, p)
                print(f'{p:>11}    long = {a}/{e}    short = {b}/{n-e}')
    for r in rows('yield'):
        k, n, events = (int(r[k]) for k in ('k','n','events'))
        label = r['panel'], r['target'], r['model']
        require(k == ceil(n/100), label)
        close(float(r['cases'])/k, r['precision'], label)
        close(float(r['cases'])/events, r['recall'], label)
        if r['target'] == 'pooled':
            require(events == totals[r['panel']], label)


def context_and_budget():
    groups = defaultdict(list)
    for row in rows('orders'):
        groups[row['encoder'],row['reference']].append(row)
    require(len(groups)==7*4,'Reference-base groups')
    modal = defaultdict(int)
    for (encoder,ref),part in groups.items():
        require(len(part)==6 and len({r['increasing'] for r in part})==6,(encoder,ref))
        require(all(set(r['increasing'])==set(BASES)-{ref} for r in part), ref)
        sizes = [int(r['count']) for r in part]
        require(min(sizes)>0 and {int(r['total']) for r in part}=={sum(sizes)},ref)
        modal[encoder] += max(sizes)
    within = defaultdict(dict)
    for r in rows('within_class'):
        within[r['encoder']][r['model'].removeprefix('tied_')] = float(r['within'])
    for name,v in within.items():
        require(v['tied' if name=='extended' else 'separate'] > max(v['offset'],v['reference']),name)
    for name,expected in within['extended'].items():
        key = 'tied' if name=='tied' else 'tied_'+name
        groups = defaultdict(list)
        for row in rows('moments'):
            if row['panel'] in ('test','reserve') and row['model']==key:
                groups[row['substitution']].append(row)
        if len(groups)!=12:
            raise ValueError('Missing substitution groups')
        centered = np.zeros(3)
        for parts in groups.values():
            w,y,yy,z,zz,yz = [fsum(float(t['sum_'+s]) for t in parts)
                                for s in ('w','y','yy','z','zz','yz')]
            centered += [yz-y*z/w, yy-y*y/w, zz-z*z/w]
        close(centered[0]/sqrt(centered[1]*centered[2]),expected,('within',key))
    print(f"Best fixed order by reference agrees at {modal['extended']:,} of 10,038 sites")
    singles = {t['panel']:t for t in rows('overlap')
               if float(t['fraction'])==.01 and t['method']=='union'}
    entries = rows('budget')
    joint = {r['panel']:r for r in entries if r['model']=='union'}
    require(len(joint)==4,'Review panels')
    for r in entries:
        name = r['panel']
        k = int(r['budget'])
        hits = float(r['cases'])
        close(r['precision'],hits/k,name)
        close(r['delta'],float(joint[name]['precision'])-hits/k,name)
        close(hits,float(r['long_cases'])+float(r['short_cases']),name)
        require(k==int(joint[name]['budget']),name)
    for name,row in joint.items():
        if name in singles:
            require(row['budget']==singles[name]['n'] and row['cases']==singles[name]['events'],name)
        print(f"{name:>11}    combined list = {row['cases']}/{row['budget']}")
    rc = rows('strand_check')[0]
    require(int(rc['scores'])==1530*int(rc['windows']),'Strand counts')
    require(0 <= float(rc['mean_abs']) <= float(rc['rms']) <= float(rc['max_abs']), 'Strand errors')


def pretraining():
    all_fits = rows('initializations')
    report = rows('pretraining')
    require(len(all_fits)==30 and len(report)==6,'Architecture controls')
    for row in report:
        panel, model = row['panel'],row['model']
        primary = next(t for t in rows('accuracy')
                       if t['panel']==panel and t['model']==model)
        controls = [t for t in all_fits if t['panel']==panel and t['model']==model]
        scores = np.array([float(t['wr']) for t in controls])
        require({int(t['seed']) for t in controls} == set(range(42,47)),model)
        require(all(t['n']==primary['n'] for t in controls),panel)
        close(primary['wr'],row['pretrained'],model)
        close(scores.mean(),row['initialized'],model)
        close(scores.std(ddof=1),row['seed_sd'],model)
        close(float(primary['wr'])-scores.mean(),row['gap'],model)
        for t in controls:
            close(float(t['wr'])+float(t['gap']),primary['wr'],model)
        if model=='tied':
            print(f"{panel:>11}    initialized mean r = {scores.mean():.6f}"
                  f"    pretrained r = {float(primary['wr']):.6f}")


def initialization_lists():
    """Link ranked predictions to each fitted control and the pooled event counts."""
    records = rows('initialization_lists')
    contrasts = rows('initialization_contrasts')
    fits = rows('initializations')
    for panel in ('both', 'alleledb'):
        subset = [r for r in records if r['panel'] == panel]
        require(sorted(int(r['seed']) for r in subset) == [0,42,43,44,45,46], panel)
        pre = next(r for r in subset if r['encoder'] == 'pretrained')
        pooled = next(r for r in rows('yield') if r['panel'] == panel
                      and r['model'] == 'tied' and r['target'] == 'pooled')
        union = next(r for r in rows('budget') if r['panel'] == panel and r['model'] == 'union')
        for key in ('k', 'n', 'cases', 'ap'):
            close(pre[key], pooled[key], key)
        close(pre['union_hits'], union['cases'], panel)
        close(pre['union_n'], union['budget'], panel)
        for r in subset:
            k, hits = int(r['k']), int(r['cases'])
            require(k == ceil(int(r['n'])/100) and k == int(pre['k']), 'Review budget')
            require(int(r['long_cases']) + int(r['short_cases']) == hits, 'Stratified hits')
            require(0 <= int(r['shared_events']) <= min(hits, int(pre['cases']), int(r['shared'])),
                    'Common hits')
            require(0 <= int(r['shared']) <= k and hits <= k, 'List size')
            if r is not pre:
                fit = next(v for v in fits if v['seed'] == r['seed']
                           and v['panel'] == panel and v['model'] == 'tied')
                close(fit['wr'], r['wr'], panel)
        measures = {
            'overall': lambda v: float(v['wr']),
            'measured_minus_mean': lambda v: float(v['wr']) - float(v['three']),
            'precision': lambda v: int(v['cases']) / int(v['k']),
            'long': lambda v: float(v['long_wr']),
            'short': lambda v: float(v['short_wr']),
        }
        for key, calc in measures.items():
            row = next(r for r in contrasts if r['panel'] == panel and r['metric'] == key)
            values = np.array([calc(r) for r in subset if r is not pre])
            close(values.mean(), row['initialized'], key)
            close(values.std(ddof=1), row['seed_sd'], key)
            close(calc(pre), row['pretrained'], key)
            close(calc(pre) - values.mean(), row['difference'], key)
        print(f"{panel:>11}    checked {len(subset)} one-percent lists and {len(measures)} contrasts")


def timing():
    ratios = []
    for row in rows('timing'):
        close(float(row['paired_ms'])/float(row['one_ms']), row['ratio'], 'Time ratio')
        ratios.append(float(row['ratio']))
    require(len(ratios)==32, 'Window count')
    print(f'Median of {len(ratios)} paired-to-single timing ratios = {np.median(ratios):.2f}')
    fit = rows('fit_timing')
    require(len(fit)==json.loads((ROOT/'cpu.json').read_text())['repeats'],'CPU repetitions')
    timing = [np.median([float(r[k]) for r in fit]) for k in ('fixed_s','path_s','updates_s')]
    require(all(v>0 for v in timing),'CPU times')
    print('CPU seconds for fixed penalty, full path and added updates',
          ', '.join(f'{x:.2f}' for x in timing))


def implementation():
    """Cross-check two formulations on generated data and all 1,530 valid outputs."""
    rng = np.random.default_rng(765)
    x = rng.normal(size=(90,12))
    w = rng.uniform(1,8,size=len(x))
    y = rng.normal(size=len(x))
    c = np.arange(len(x)) % 6
    beta, intercept = ridge_path(x,c,y,w,[2.5])
    for j in range(6):
        idx = c == j
        design = np.column_stack([x[idx],np.ones(idx.sum())])
        gram = (design.T*w[idx]) @ design + np.diag([2.5]*x.shape[1]+[0.])
        solution = np.linalg.solve(gram, design.T @ (w[idx]*y[idx]))
        np.testing.assert_allclose(solution, np.r_[beta[j,:,0],intercept[j,0]], atol=1e-11)
    head = Readout.load()
    ref = ''.join(rng.choice(BASES, 510))
    features = summarize(rng.normal(size=(len(ref),512)))
    scores = head.scan(ref,features)
    rc = ''.join(RC_BASE[b] for b in ref[::-1])
    other = head.scan(rc,flip_features(features[::-1]))
    np.testing.assert_allclose(other[::-1,::-1], scores, atol=1e-11)
    for j, code in enumerate(SNV_CLASSES):
        mask = np.asarray(list(ref)) == code[0]
        individual = head.predict(features[mask],np.full(mask.sum(),j))
        np.testing.assert_allclose(individual,scores[mask,BASES.index(code[-1])],atol=1e-11)
    np.testing.assert_array_equal(scores[np.arange(len(ref)),[BASES.index(b) for b in ref]],0)
    print('Independent ridge solve, both strands and 1,530 synthetic substitutions checked')


def main():
    implementation()
    selection()
    accuracy()
    contrasts()
    counts()
    context_and_budget()
    pretraining()
    initialization_lists()
    timing()
    print('All readout checks passed')


if __name__ == '__main__':
    main()
