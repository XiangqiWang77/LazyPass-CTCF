"""Additional CTCF evaluations. All predictors keep the same training and tuning rows."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from lazypass.constants import revcomp
from .fit import CACHE, counts, sign_inputs

ROOT = CACHE / 'confirm'
KEY = ['chrom', 'pos0', 'ref', 'alt']
COLS = KEY + ['c_ref', 'c_alt', 'seq_ref', 'snv_idx', 'split']


def independent(source, candidates):
    from scripts.ctcf.data import distance_to
    strings = set(source.seq_ref)
    return ((distance_to(source, candidates) >= 510)
            & ~candidates.seq_ref.isin(strings).to_numpy()
            & ~candidates.seq_ref.map(revcomp).isin(strings).to_numpy())


def prepare():
    from scripts.ctcf.data import all_entex, reference_windows, finish

    ROOT.mkdir(parents=True, exist_ok=True)
    pool = all_entex()
    base = counts()
    source = base[base.split.isin(['train', 'val'])]
    more = pd.read_parquet(CACHE / 'extra.parquet')
    replicate = more[independent(source, more)].copy()
    replicate['split'] = 'replicate'
    assert len(replicate) == 24141
    remaining = pool[pool.chrom.isin(['chr8', 'chr9'])].merge(
        source[KEY], on=KEY, how='left', indicator=True, validate='one_to_one')
    remaining = remaining[remaining._merge == 'left_only'].drop(columns='_merge')
    reserve = finish(reference_windows(remaining.sort_values(KEY)))
    reserve = reserve[independent(source, reserve)].copy()
    reserve['split'] = 'additional'
    print('Unused on validation chromosomes', len(remaining), 'disjoint', len(reserve))
    assert not pd.concat([source, replicate, reserve], ignore_index=True).duplicated(KEY).any()
    for name, sub in [('replicate', replicate), ('additional', reserve)]:
        sub[COLS].to_parquet(ROOT/(name+'.parquet'), index=False)
    print('Samples prepared', len(frame()))


def frame():
    d = counts()[COLS]
    return pd.concat([d, pd.read_parquet(ROOT/'replicate.parquet'),
                      pd.read_parquet(ROOT/'additional.parquet')], ignore_index=True)


def expanded_frame():
    """Repeat the existing training-size comparison on the original EN-TEx test chromosomes."""
    x = counts()[COLS]
    x = x[x.split != 'alleledb'].copy()
    e = pd.read_parquet(CACHE/'extra.parquet')[COLS].copy()
    e['split'] = 'train'
    u = pd.concat([x,e],ignore_index=True)
    assert u.split.eq('train').sum() == 64349 and not u.duplicated(KEY).any()
    assert set(u.loc[u.split=='train','chrom']).isdisjoint(u.loc[u.split!='train','chrom'])
    return u


def encode_extra(batch=128):
    import torch
    from scripts.ctcf.gpu import ids
    from .scan import Scanner

    d = pd.read_parquet(ROOT/'additional.parquet')
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        scanner = Scanner()
        x = ids(scanner.tok, d.seq_ref.to_list())
        y = torch.cat([scanner.reference(q)[:,255].half().cpu() for q in x.split(batch)])
    assert y.shape == (len(d),1024) and torch.isfinite(y).all()
    np.savez(ROOT/'additional.npz', signature=sign_inputs(d), x=y.numpy())
    print('Frozen vectors for added validation-chromosome loci',len(d))


def paired_extra(batch=128):
    """Apply the original paired ridge to disjoint SNVs without changing its fit."""
    import torch
    from .scan import Scanner, ids
    from .extract import inputs
    from lazypass.readout import predict_path
    torch.backends.cuda.matmul.allow_tf32=False
    with np.load(CACHE/'extended.npz') as z:
        assert str(z['signature'])==sign_inputs(counts())
        weight,bias=z['paired_w'],z['paired_b']
    with torch.inference_mode():
        scanner=Scanner()
        for name in ('replicate','additional'):
            d=pd.read_parquet(ROOT/(name+'.parquet'))
            vec=[]
            for allele in ('ref','alt'):
                a=ids(scanner.tok,inputs(d,allele))
                vec.append(torch.cat([scanner.reference(t)[:,255].cpu()
                                      for t in a.split(batch)]).numpy().astype(float))
            x=np.column_stack([vec[0],vec[1]-vec[0]])
            pred=predict_path(x,d.snv_idx.to_numpy(),weight,bias)
            assert pred.shape==(len(d),) and np.isfinite(pred).all()
            np.savez(ROOT/(name+'_paired.npz'),signature=sign_inputs(d),paired=pred)
            print('Paired control',name,len(pred),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('steps', nargs='+', choices=('prepare','encode','paired','cnn','ref_cnn','deep','more_ref_cnn','more_cnn','more_deep'))
    for name in p.parse_args().steps:
        if name == 'prepare':
            prepare()
        elif name == 'encode':
            encode_extra()
        elif name=='paired':
            paired_extra()
        else:
            more = name.startswith('more_')
            out = ROOT/'expanded' if more else ROOT
            out.mkdir(exist_ok=True, parents=True)
            d = expanded_frame() if more else frame()
            if name.endswith('cnn'):
                from scripts.ctcf.gpu import train
                kind = 'ref_cnn' if name.endswith('ref_cnn') else 'deepallele'
                train(d, sign_inputs(d), False, root=out, model_type=kind)
            else:
                from scripts.ctcf.deepallele import main as train_deep, SEEDS
                train_deep(SEEDS, data=d, root=out)


if __name__ == '__main__':
    main()
