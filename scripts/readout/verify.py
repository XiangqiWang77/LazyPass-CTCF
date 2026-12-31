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
    print(f"{len(paths)} ridge paths checked, Original LazyPass penalty = {choice['penalty']}")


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
    print(f'Table S19    Median of {len(ratios)} paired / original LazyPass timing ratios = {np.median(ratios):.2f}')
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


def conditioned():
    """Check the fixed features, all ridge selections and the score on each strand."""
    from lazypass.context import CTContext, FILE
    head=CTContext.load()
    config=json.loads(FILE.read_text())
    require(len(head.weight)+len(head.bias)==540,'CTCF degrees of freedom')
    group=defaultdict(list)
    for r in rows('context_validation'):
        group[r['model']].append(r)
    require(len(group)==8,'CTCF designs')
    for name,entries in group.items():
        np.testing.assert_allclose([float(t['penalty']) for t in entries],PENALTIES,rtol=1e-9)
        best=min(entries,key=lambda t:float(t['mse']))
        require([best]==[t for t in entries if int(t['selected'])],name)
        if name=='context':
            close(best['penalty'],config['penalty'],'Chosen penalty')
            require(int(best['width'])==len(head.weight),name)
    audit=rows('context_equations')[0]
    require(int(audit['n'])==31580 and int(audit['n_fit'])==28398,'Equation sample')
    require(float(audit['score_error'])<1e-7 and float(audit['residual'])<1e-8,'Ridge solve')
    direct,=rows('context_direct')
    require(int(direct['rank'])==540 and int(direct['fit'])==int(audit['n_fit'])
            and int(direct['n'])==int(audit['n']),'Weighted least-squares rows')
    require(0<=float(direct['rms_error'])<=float(direct['max_error'])<1e-7,
            'Independent singular value decomposition')
    rng=np.random.default_rng(51)
    seq=''.join(rng.choice(BASES,510))
    feature=summarize(rng.standard_normal((510,512)))
    score=head.scan(seq,feature)
    rc=''.join(RC_BASE[b] for b in seq[::-1])
    mate=head.scan(rc,flip_features(feature[::-1]))
    np.testing.assert_allclose(score,mate[::-1,::-1],atol=2e-11,rtol=0)
    np.testing.assert_array_equal(score[np.arange(510),[BASES.index(s) for s in seq]],0)
    print(f"LazyPass-CTCF penalty = {config['penalty']:.6g}. Six offsets, 534 slopes and eight validation paths checked.")


def check_scores(stem, metrics, contrasts):
    """Regenerate the weighted estimates and check each average predictor."""
    result={}
    groups=defaultdict(dict)
    for r in rows('context_'+stem+'moments'):
        dest=groups[r['panel'],r['model']]
        require(r['pair'] not in dest,'Duplicate group')
        dest[r['pair']]=r
    means={'neural_pair':('cnn','deep'),'fixed_cnn':('fixed','cnn'),
           'plus_cnn':('context','cnn'),'plus_deep':('context','deep'),'fixed_deep':('fixed','deep')}
    # Both the sum of scores and its mixed moment with y are linear.
    for (p,m),values in groups.items():
        if m in means:
            a,b=means[m]
            for pair,r in values.items():
                for k in ('sum_z','sum_yz'):
                    avg=(float(groups[p,a][pair][k])+float(groups[p,b][pair][k]))/2
                    close(avg,r[k],(p,m,pair,k))
    for r in rows('context_'+metrics):
        key=r['panel'],r['model']
        parts=list(groups.pop(key).values())
        require(len(parts)==6,key)
        q=[dict(p,n=p['sum_n']) for p in parts]
        n,wr,mse=recalculate(q)
        require(n==int(r['n']),key)
        close(wr,r['wr'],key)
        close(mse,r['mse'],key)
        result[key]=wr,mse
    require(not groups,'Incomplete moment accounting')
    for source in contrasts:
        for v in rows('context_'+source):
            a=result[v['panel'],v['model']]
            b=result[v['panel'],v['against']]
            close(a[0]-b[0],v['delta'],source)
            close(a[1]-b[1],v['loss_delta'],source)
    return result


def primary_moments():
    result=check_scores('','accuracy',('differences','mixtures'))
    for t in rows('context_pretraining'):
        q=[float(x['wr']) for x in rows('context_seeds') if x['panel']==t['panel']]
        require(len(q)==5,'Random feature fits')
        close(np.mean(q),t['random_mean'],'Mean of random starts')
        z=result[t['panel'],'context'][0]
        close(z-np.mean(q),t['gap'],'Pretraining difference')
        close(z-result[t['panel'],'fixed'][0],t['gap_fixed'],'Sequence control')
    networks=defaultdict(dict)
    for n in rows('context_networks'):
        networks[n['stage'],n['panel'],n['model']][n['fit']]=n
    for (stage,panel,model),fits in networks.items():
        require(len(fits)==7,(stage,panel,model))
        name=model
        if stage=='repeat' and panel in ('both','alleledb') and model in ('cnn','deep'):
            name=model+'_repeat'
        for i,k in enumerate(('wr','mse')):
            close(np.mean([float(v[k]) for j,v in fits.items() if j.isdigit()]),fits['mean'][k],name)
            close(fits['ensemble'][k],result[panel,name][i],name)
    return result


def new_moments():
    result=primary_moments()
    large=check_scores('size_','size',('size_changes',))
    require(len(large)==13 and all(p=='expanded' for p,m in large),'Training-size controls')
    for model in ('context','fixed','tied','refcnn','cnn','deep','plus_cnn'):
        require(('expanded',model) in large,model)
    group=rows('context_size_networks')
    require(len(group)==21,'Expanded network fits')
    for model in ('cnn','deep','refcnn'):
        fits={r['fit']:r for r in group if r['model']==model}
        require(len(fits)==7 and sum(k.isdigit() for k in fits)==5,model)
        for i,k in enumerate(('wr','mse')):
            close(np.mean([float(v[k]) for j,v in fits.items() if j.isdigit()]),fits['mean'][k],model)
            close(fits['ensemble'][k],large['expanded',model][i],model)
    print(f'{len(result)+len(large)} model and panel combinations checked from six groups of moments each')
    return result | large


def head_checks():
    paths = defaultdict(list)
    for row in rows('context_head_path'):
        paths[row['size'],row['scaling'],int(row['seed'])].append(row)
    fits = rows('context_head_fit')
    require(len(fits)==4, 'Two training sizes and two feature scales')
    for size,n in (('primary',28398),('expanded',64349)):
        group = [v for v in fits if v['size']==size]
        require({v['scaling'] for v in group}=={'original','standardized'},size)
        best = min(group,key=lambda r:float(r['val_mse']))
        for v in group:
            require(int(v['selected'])==int(v==best),'Network scale by validation')
            require(int(v['parameters'])==541*64+65 and int(v['ntrain'])==n
                    and int(v['nval'])==3182, 'Nonlinear layer dimensions')
            minima = []
            for seed in range(42,47):
                track = paths.pop((size,v['scaling'],seed))
                require([int(u['epoch']) for u in track]==list(range(1,51)),'All validation epochs')
                idx = int(np.argmin([float(u['val_mse']) for u in track]))
                require([i for i,u in enumerate(track) if int(u['best_epoch'])]==[idx], 'Best epoch')
                minima.append(float(track[idx]['val_mse']))
            require(float(v['val_mse'])<=np.mean(minima)+1.e-9, 'MSE for the average prediction')
    require(not paths,'Unused validation series')
    result = check_scores('head_','head_scores',('head_changes',))
    ref = {(u['panel'],u['model']):u for name in ('context_accuracy','context_size')
           for u in rows(name)}
    parts = {(r['panel'],r['pair'],r['model']):r for r in rows('context_head_moments')}
    require(len(result)==5*7 and len(parts)==5*7*6,'Nonlinear controls')
    for p in ('both','replicate','additional','alleledb','expanded'):
        for k,j in [('wr',0),('mse',1)]:
            close(result[p,'context'][j],ref[p,'context'][k],(p,k,'same design'))
        for pair in SNV_CLASSES[:6]:
            for k in ('sum_z','sum_yz'):
                avg=np.mean([float(parts[p,pair,'nonlinear'+str(s)][k]) for s in range(42,47)])
                close(avg,parts[p,pair,'nonlinear'][k],(p,pair,k))
    ranks=rows('context_head_ranking')
    require(len(ranks)==20,'Five review budgets in four panels')
    for r in ranks:
        require(r['model']=='nonlinear','Matched last layer')
        close(float(r['cases'])/int(r['budget']),r['precision'],r['panel'])
        close(float(r['cases'])/int(r['total']),r['recall'],r['panel'])
    pooled,=[r for r in rows('context_head_recurrence') if r['target']=='pooled']
    same,=[r for r in ranks if r['panel']=='both' and float(r['fraction'])==.01]
    for k in ('cases','precision','recall','ap','precision_se'):
        close(pooled[k],same[k],k)
    print('Nonlinear layer checked across both sample sizes, 20 validation curves and five comparisons')
    return result


def new_biology():
    # Match the signed means and the two correlation panels by H11 magnitude.
    directions={(r['panel'],int(r['level'])):r for r in rows('context_direction')}
    corr={(r['panel'],r['category'],r['model']):r for r in rows('context_strata')}
    for r in rows('context_contrasts'):
        p,k=r['panel'],r['category']
        if k not in ('large motif','small motif'):
            continue
        levels=(-3,3) if k=='large motif' else (0,)
        n=sum(int(directions[p,b]['n']) for b in levels)
        lhs,rhs=[corr[p,k,r[key]] for key in ('model','against')]
        require(n==int(lhs['n'])==int(rhs['n'])==int(r['n']),(p,k,'SNVs'))
        close(float(lhs['wr'])-float(rhs['wr']),r['delta'],(p,k,'correlation'))
        close(float(lhs['mse'])-float(rhs['mse']),r['loss_delta'],(p,k,'MSE'))
    for p in ('both','replicate'):
        def contrast(group):
            a,b=[float(corr[p,group,m]['wr']) for m in ('tied','context')]
            return f'{a:.3f} to {b:.3f}'
        name='Test chromosomes' if p=='both' else 'Disjoint windows'
        print(f"Fig. 2    {name}    Large changes {contrast('large motif')}, "
              f"stable {contrast('small motif')}")
    for panel in ('both','replicate','additional','alleledb'):
        a=[r for r in rows('context_direction') if r['panel']==panel]
        b=[r for r in rows('context_lengths') if r['panel']==panel]
        j=[r for r in rows('context_joint') if r['panel']==panel]
        n=sum(int(r['n']) for r in a)
        neg=sum(int(r['negative']) for r in a)
        require(len(a)==7 and len(b)==8 and len(j)==6,panel)
        require(sum(int(t['n']) for t in j)==sum(int(t['n']) for t in b)==n,panel)
        require(sum(int(t['negative']) for t in j)==neg,panel)
        require(sum(int(t['long']) for t in a)==sum(int(t['n']) for t in b if int(t['level'])>=5),panel)
        lists=[r for r in rows('context_lists') if r['panel']==panel]
        for m in ('tied','motif','context'):
            shortlist=[r for r in lists if int(r[m])]
            k=ceil(n*.01)
            require(sum(int(r['n']) for r in shortlist)==k,panel)
            hits=sum(int(r['cases']) for r in shortlist)
            r,=[r for r in rows('context_ranking') if r['panel']==panel and
                r['model']==m and float(r['fraction'])==.01]
            close(hits,r['cases'],m)
            close(hits/k,r['precision'],m)
            close(hits/neg,r['recall'],m)
            check,=[v for v in rows('context_yield') if v['model']==m and
                    v['panel']==panel and int(v['budget'])==200]
            result,=[v for v in rows('context_200') if v['model']==m and v['panel']==panel]
            close(check['cases'],result['hits'],m)
    for r in rows('context_recurrence')+rows('context_head_recurrence'):
        close(float(r['cases'])/int(r['k']),r['precision'],r['model'])
        close(float(r['cases'])/int(r['events']),r['recall'],r['model'])
    for metric,n in [('motif',19),('gap',21)]:
        a=rows('context_'+metric+'_profile')
        require(len(a)==n*4,metric)
        totals=defaultdict(int)
        for r in a:
            totals[r['position']]+=int(r['reference_count'])
        require(len(totals)==n and len(set(totals.values()))==1,metric)
        for r in a:
            require(totals[r['position']]==int(r['reference_count'])+int(r['valid']),metric)
    m=rows('context_map_check')[0]
    require(int(m['scores'])==10038*1530 and float(m['agreement'])>.999,'Map study')
    a=rows('context_timing')
    require(len(a)==32,'Timed maps')
    for v in a:
        require(int(v['length'])==510 and int(v['batch'])==128,'Map size')
        close(float(v['paired_ms'])/float(v['context_ms']),v['ratio'],'Latency ratio')
    def median(k):
        return float(np.median([float(v[k]) for v in a]))
    print(f"Table S30    Median for 1,530 edits with LazyPass-CTCF = {median('context_ms'):.1f} ms")
    print(f"Paired encoding = {median('paired_ms')/1000:.2f} s. Median paired / LazyPass-CTCF = {median('ratio'):.1f}.")
    grid=rows('context_positions')
    paired={(x['design'],x['position']):x for x in rows('positions')}
    require(len(grid)==len(paired)==15,'Position experiments')
    for r in grid:
        p=r['design'],r['position']
        old=paired.pop(p)
        require(all(r[k]==old[k] for k in ['n','windows','multi','variants_shared']),p)
        require(int(r['windows'])-int(r['multi'])+int(r['variants_shared'])==int(r['n']),p)
        if p==('shift','255'):
            close(r['agreement'],1.,p)
            close(r['mae'],0.,p)
    print('Direction, run lengths, budgets, recurrence, sequence profiles, tiling and timing checked')


def map_preferences():
    """Relate the displayed H11 profile to the three edits at every aligned placement."""
    from lazypass.context import CTContext
    matrix=CTContext.load().matrices['H11']
    mass=np.exp(matrix-matrix.max(1,keepdims=True))
    freq=mass/mass.sum(1,keepdims=True)
    info=2+(freq*np.log2(freq)).sum(1)
    stats=rows('context_motif_profile')
    means=np.full((19,4),np.nan)
    for r in stats:
        require(int(r['valid'])>0 and 4*int(r['n'])-int(r['unique']) in range(4),'Motif sample')
        means[int(r['position'])-1,BASES.index(r['base'])]=float(r['mean'])
    require(np.isfinite(means).all(),'All motif replacements')
    same=(means.argmax(axis=1)==matrix.argmax(axis=1)).sum()
    selective=np.sort(np.argsort(-info)[:3])+1
    wide=np.sort(np.argsort(-np.ptp(means,axis=1))[:3])+1
    np.testing.assert_array_equal(selective,wide)
    require(same==18 and selective.tolist()==[5,10,13],'Preferred bases')
    rank={r['statistic']:r for r in rows('context_gap_rank')}
    close(float(rank['C']['mean'])-float(rank['others']['mean']),rank['gap']['mean'],'Gap mean')
    profile={int(r['position']):r for r in rows('context_gap_profile') if r['base']=='C'}
    missing={j for j,r in profile.items() if int(r['valid'])==0}
    require(missing=={-2,-1,1,2},'Invariant C positions in run alignment')
    for j,row in profile.items():
        if j not in missing:
            q=[float(row[k]) for k in ('lower','median','upper')]
            require(q[0]<=q[1]<=q[2],('Gap profile quartiles',j))
    require(profile[0]['valid']==rank['C']['n'],'Run-completing substitutions')
    # Profile means are calculated in float32. The block sums use float64.
    np.testing.assert_allclose(float(profile[0]['mean']),float(rank['C']['mean']),rtol=2e-7)
    flanks=[float(r['median']) for j,r in profile.items() if j and j not in missing]
    print(f"Fig. 7    Median at gap {float(profile[0]['median']):.3f}, "
          f"flanks {min(flanks):.3f} to {max(flanks):.3f}")
    print(f'{same}/19 preferred bases recovered. Largest score ranges at {list(map(int,wide))}')


def direction_checks():
    panels=('both','replicate','additional','alleledb')
    a={(r['panel'],r['group'],r['model']):r for r in rows('context_alternatives')}
    require(len(a)==48,'Four panels and four sets per panel')
    for r in rows('context_alternative_changes'):
        key=r['panel'],r['group']
        c=a[key+(r['model'],)]
        d=a[key+(r['against'],)]
        close(float(c['wr'])-float(d['wr']),r['delta'],key)
        close(float(c['mse'])-float(d['mse']),r['loss_delta'],key)
    for r in rows('context_accuracy'):
        if r['panel'] in panels and r['model']=='context':
            check=a[r['panel'],'all','context']
            for item in ['wr','mse']:
                close(check[item],r[item],item)
    tissue=rows('context_tissue_direction')
    require(len(tissue)==24,'Tissue subsets')
    tally={}
    for r in tissue:
        n=int(r['n'])
        key=r['panel'],int(r['minimum']),r['group'],r['direction']
        require(int(r['agree'])+int(r['tied'])+int(r['opposite'])==n,key)
        close(int(r['agree'])/n,r['fraction'],key)
        tally[key]=n
    for p in panels[:3]:
        for vote in ['gain','loss']:
            for k in [2,5]:
                require(tally[p,k,'all',vote]>=tally[p,k,'short',vote],(p,k,vote))
            for part in ['all','short']:
                require(tally[p,2,part,vote]>=tally[p,5,part,vote],(p,part,vote))
    events=defaultdict(int)
    for r in rows('context_joint'):
        p=r['panel']
        events[p,'positive']+=int(r['positive'])
        events[p,'magnitude']+=int(r['positive'])+int(r['negative'])
    tail=rows('context_tails')+rows('context_head_tails')
    require(len(tail)==72,'Both tail checks for every model and panel')
    per={(r['panel'],r['task'],r['model']):r for r in tail}
    for r in tail:
        key=r['panel'],r['task']
        ref=per[key+('context',)]
        hits,k=float(r['cases']),int(r['budget'])
        require(0<=float(r['directional'])<=hits<=k and k==ceil(.01*int(r['n'])),key)
        close(events[key],r['total'],key)
        close(hits/k,r['precision'],key)
        close(hits/events[key],r['recall'],key)
        close(float(ref['precision'])-float(r['precision']),r['delta'],key)
    print('Alternate identities, tissue-level votes and both tails checked')


def matched_checks():
    data=rows('context_matched')
    require(len(data)==36,'Matched data by assay, analysis group and set')
    tab={(r['panel'],r['assay'],r['group']):r for r in data}
    for key,r in tab.items():
        n,pairs=int(r['n']),int(r['pairs'])
        require(0<n<=pairs and 0<int(r['blocks'])<=n,key)
        for c in ('ctcf','control'):
            close(float(r['sum_'+c])/n,r[c],key)
            require(0<=float(r[c])<=1 and float(r[c+'_se'])>=0,key)
        close(float(r['ctcf'])-float(r['control']),r['delta'],key)
    for panel in ('both','replicate','additional'):
        for assay in ('ATAC','DNase'):
            for tag in ('n','pairs','sum_ctcf','sum_control'):
                gain,loss,both=[float(tab[panel,assay,k][tag]) for k in ('gain','loss','motif')]
                close(gain+loss,both,(panel,assay,tag))
            require(int(tab[panel,assay,'long']['n'])>=int(tab[panel,assay,'long_weak']['n']),
                    'Long-run exclusion')
            n=sum(int(tab[panel,assay,g]['n']) for g in ('motif','long','other'))
            all_sites=sum(int(x['n']) for x in rows('context_joint') if x['panel']==panel)
            require(n<=all_sites,'Matched subset')
    print('Matched CTCF percentages, orientation groups and paired differences checked')


def print_comparison(baselines, hidden):
    """Report the recomputed estimates with the names and sample sizes used in the paper."""
    print('\nTables 1 and S25    EN-TEx test    10,038 variants')
    print(f'{"Predictor":<29}{"28,398 training":>20}{"64,349 training":>21}')
    print(f'{"":<29}{"weighted r     MSE":>20}{"weighted r     MSE":>21}')
    for key,label in [
        ('tied', 'Original LazyPass'), ('fixed', 'Motifs + runs'),
        ('refcnn', 'Reference CNN'), ('nonlinear', 'Nonlinear layer'),
        ('context', 'LazyPass-CTCF'), ('deep', 'DeepAllele'), ('cnn', 'Paired CNN'),
        ('neural_pair', 'CNN + DeepAllele'), ('fixed_deep', 'Motifs + runs + DeepAllele'),
        ('fixed_cnn', 'Motifs + runs + CNN'), ('plus_deep', 'LP-CTCF + DeepAllele'),
        ('plus_cnn', 'LP-CTCF + paired CNN')]:
        values = hidden if key=='nonlinear' else baselines
        row = [f'{label:<29}']
        for panel in ('both','expanded'):
            r,mse = values[panel,key]
            row.append(f'{r:12.5f}{mse:8.4f}')
        print(' '.join(row))
    print('Neural predictions average five fits. The final five rows combine two predictors with equal weights.')
    print('\nTable S23    LazyPass-CTCF trained on 28,398 variants')
    for panel,label in [('replicate','Disjoint training regions'),('additional','Disjoint chr. 8 and 9'),
                        ('alleledb','AlleleDB')]:
        print(f"{label:<29} weighted r = {baselines[panel,'context'][0]:.5f}")


def main():
    print('Original LazyPass and supplementary controls')
    implementation()
    selection()
    accuracy()
    contrasts()
    counts()
    context_and_budget()
    pretraining()
    initialization_lists()
    timing()
    print('\nLazyPass-CTCF and matched predictors')
    conditioned()
    baselines = new_moments()
    hidden = head_checks()
    print_comparison(baselines,hidden)
    new_biology()
    map_preferences()
    direction_checks()
    matched_checks()
    print('All readout checks passed')


if __name__ == '__main__':
    main()
