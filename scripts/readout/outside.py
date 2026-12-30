"""CTCF sites outside the annotation panel. Keep all sequence windows local."""
from __future__ import annotations
import pandas as pd
from scripts.ctcf.tissues import records, KEY
from scripts.ctcf.data import finish, distance_to, reference_windows
from scripts.ctcf.inputs import panel
from .fit import CACHE


def prepare():
    # Match the archived disjoint-site check. Exclude windows touching any
    # existing study site, including the auxiliary call archive.
    data = panel()
    t = records().groupby(KEY,as_index=False)[['cr','ca']].sum()
    t = t[t.cr+t.ca>=10]
    t = t[distance_to(data,t)>=510].rename(columns={'reference':'ref','cr':'c_ref','ca':'c_alt'})
    print('Windows before reference check',len(t),flush=True)
    z = reference_windows(t)
    z = z[~z.seq_ref.isin(data.seq_ref)].reset_index(drop=True)
    z['split'] = 'outside'
    z = finish(z)
    assert len(z)==34194
    CACHE.mkdir(exist_ok=True)
    z.to_parquet(CACHE/'outside.parquet',index=False)
    print('Disjoint CTCF windows',len(z),flush=True)


if __name__=='__main__':
    prepare()
