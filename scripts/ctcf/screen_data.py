"""Secondary validation on chromosomes 8 and 9 only (supplement, section S7)."""
from __future__ import annotations

from hashlib import sha256
import io
import json
import numpy as np
import pandas as pd

from .data import all_entex, reference_windows, finish, ABC, KEYS
from .inputs import CACHE, OUT
from .calls import fetch

BASE = CACHE / 'extra_validation'
DEST = OUT / 'screen'
TUNE = {'chr8', 'chr9'}
FIT = {'chr'+str(i) for i in (2, 4, 6, 10, 12, 14, 16, 18, 20, 21, 22)}


def signature(d):
    cols = KEYS+['seq_ref', 'cohort', 'part', 'c_ref', 'c_alt', 'outcome']
    return sha256(pd.util.hash_pandas_object(d[cols], index=False).values.tobytes()).hexdigest()


def read_frame():
    d = pd.read_parquet(BASE/'development.parquet')
    assert d.loc[d.part.eq('fit'), 'chrom'].isin(FIT).all()
    assert d.loc[d.part.eq('tune'), 'chrom'].isin(TUNE).all()
    assert d.loc[d.cohort.eq('calls'), 'part'].eq('tune').all()
    return d


def validation_calls():
    """Keep ADASTRA labels only for the two validation chromosomes."""
    with fetch().open() as f:
        header = next(f)
        buf = io.StringIO(header + ''.join(row for row in f if row.split('\t',1)[0] in TUNE))
    cols = ['#chr','start','ref','alt','total_cover','motif_fc','fdrp_bh_ref','fdrp_bh_alt']
    raw = pd.read_csv(buf, sep='\t', usecols=cols).rename(columns={'#chr':'chrom','start':'pos0'})
    keep = (~raw.duplicated(['chrom','pos0'],keep=False) & raw.ref.isin(list(ABC)) &
            raw.alt.isin(list(ABC)) & raw.ref.ne(raw.alt) & raw.total_cover.ge(20))
    ad = finish(reference_windows(raw[keep]))
    assert ad[['fdrp_bh_alt', 'fdrp_bh_ref']].notna().all().all()
    ad['outcome'] = ad.fdrp_bh_alt.le(.05).astype(int)-ad.fdrp_bh_ref.le(.05).astype(int)
    ad['cohort'], ad['part'] = 'calls', 'tune'
    return ad[KEYS+['seq_ref','cohort','part','outcome','motif_fc','total_cover']]


def build():
    BASE.mkdir(parents=True,exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    en = all_entex()
    en = finish(reference_windows(en[en.chrom.isin(FIT | TUNE)]))
    en['cohort'] = 'entex'
    en['part'] = np.where(en.chrom.isin(TUNE), 'tune', 'fit')
    en = en[KEYS+['seq_ref','cohort','part','c_ref','c_alt']]
    d = pd.concat([en, validation_calls()],ignore_index=True)
    # Check that no validation reference is identical to a training window on either strand.
    def canonical(s):
        return min(s, s.translate(str.maketrans('ACGT','TGCA'))[::-1])
    word = d.seq_ref.map(canonical)
    assert not set(word[d.part=='fit']).intersection(word[d.part=='tune'])
    info = {f'{a}_{b}':int(len(v)) for (a,b),v in d.groupby(['cohort','part'])}
    info['directional_calls'] = int(d.outcome.abs().sum())
    (DEST/'design.json').write_text(json.dumps(info,indent=2)+'\n')
    d.to_parquet(BASE/'development.parquet',index=False)
    assert signature(d)==signature(read_frame())
    print(info,flush=True)


if __name__=='__main__':
    build()
