"""Check the two DeepAllele readouts and all individual CNN training seeds.

The two readouts share a checkpoint chosen by validation loss. The mean
with the motif uses equal weights on log ratios without post-processing.
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .inputs import CACHE, OUT, fingerprint, count_inputs
from .study import SEEDS as SMALL
from .bootstrap import Blocks, eligible, endpoint, groups, interval

LARGE = (1, 2, 3, 4, 5)


def scores(d):
    sig = fingerprint(d)
    keep = d.split.ne('train').to_numpy()
    families = ['ratio', 'diff']
    metadata = []
    for seed in LARGE:
        prefix = CACHE / f'deepallele_{seed}'
        meta = json.loads(prefix.with_suffix('.json').read_text())
        loss = np.asarray(meta.pop('validation_mse'))
        assert np.argmin(loss) + 1 == meta['best_epoch'] and len(loss) == meta['epochs']
        metadata.append(dict(**meta, min_mse=loss.min()))
        with np.load(prefix.with_suffix('.npz')) as h:
            assert sig == str(h['sig']) and meta['seed'] == seed
            for name in families:
                assert h[name].shape == (keep.sum(),) and np.isfinite(h[name]).all()
                d[f'{name}{seed}'] = np.nan
                d.loc[keep, f'{name}{seed}'] = h[name]
    pd.DataFrame(metadata).to_csv(OUT / 'deepallele_fits.csv', index=False, float_format='%.12g')
    mixture = {}
    for name in families:
        d[name] = np.mean([d[f'{name}{i}'] for i in LARGE], axis=0)
        key = name + '_plus'
        d[key] = (d['lp'] + d[name]) / 2
        mixture[key] = {'lp': 0.5, name: 0.5}
    (OUT / 'deepallele_mixtures.json').write_text(json.dumps(mixture, indent=2) + '\n')
    np.savez(CACHE / 'deep_scores.npz', sig=sig,
             **{k: d[k].to_numpy() for k in [*families, *mixture]})
    models = [f'{name}{i}' for name in families for i in LARGE]
    models += [f'cnn{i}' for i in SMALL] + families + list(mixture) + ['cnn', 'lp', 'cnn_plus']
    assert np.isfinite(d.loc[keep, models].to_numpy()).all()
    return models


def results(d, models, rho):
    records, comparisons = [], []
    for label, part in {'val': d[d.split.eq('val')], **groups(d)}.items():
        pool = eligible(part, label)
        y, hit = endpoint(pool, label)
        b = Blocks(pool)
        if label != 'adastra':
            metrics = Blocks(part).metric(part, models, rho)
        else:
            metrics = {}
        k = int(np.ceil(len(pool) * .01))
        top = {}
        for j, name in enumerate(models):
            z = pool[name].to_numpy()
            ids = np.argsort(-abs(z), kind='stable')[:k]
            right = hit & (z * y > 0)
            top[name] = b.top(z, dict(correct=right), [.01])['correct'][:, 0]
            assert np.isclose(top[name][0] * k, np.sum(right[ids]))
            r = dict(set=label, model=name, n=len(part), eligible=len(pool), k=k,
                     hits=hit[ids].sum(), correct=right[ids].sum())
            if metrics:
                r['spearman'] = spearmanr(part.y, part[name]).statistic
            for metric, arr in {**metrics, 'precision': top[name][:, None]}.items():
                q = interval(arr[:, j if metric != 'precision' else 0])
                for field, x in q.items():
                    r[metric if field == 'value' else metric + '_' + field] = x
            records.append(r)
        for name in ('ratio', 'diff', 'ratio_plus', 'diff_plus'):
            for other in ('lp', 'cnn'):
                for metric, arr in {**metrics, 'precision': np.array(list(top.values())).T}.items():
                    delta = arr[:, models.index(name)] - arr[:, models.index(other)]
                    comparisons.append(dict(set=label, left=name, right=other,
                                            metric=metric, **interval(delta)))
    for rows, name in [(records, 'deepallele'), (comparisons, 'deepallele_contrasts')]:
        pd.DataFrame(rows).to_csv(OUT / (name + '.csv'), index=False, float_format='%.12g')


def main():
    d = pd.read_parquet(CACHE / 'study.parquet')
    _, _, rho, _, _ = count_inputs(d)
    models = scores(d)
    results(d, models, rho)


if __name__ == '__main__':
    main()
