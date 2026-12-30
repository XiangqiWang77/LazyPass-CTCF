"""New counts and panels. Never write individual variants to the tracked tree."""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from pyfaidx import Fasta
from pyliftover import LiftOver

from lazypass import PROJECT_ROOT, DATA_ROOT
from lazypass.constants import SNV_TO_IDX, RC_BASE

CACHE = PROJECT_ROOT / 'paper/cache/ctcf'
OUT = PROJECT_ROOT / 'results_summary/ctcf'
AL = CACHE / 'alledb'
SOURCE = DATA_ROOT / 'curated/entex_CTCF.parquet'
TEST = {'chr10','chr20','chr21','chr22'}
AUTOSOMES = {f'chr{k}' for k in range(1,23)}
ABC = 'ACGT'
KEYS = ['chrom','pos0','ref','alt']
DONOR_COLUMNS = [f'{allele}{i}' for i in range(1,5) for allele in ('ref','alt')]
CHECKSUMS = {
    'accB.tgz': '66adf75cc7174dee788e0fc4524486ad103bfe3699094645e6aff67ef062743d',
    'ASB.tgz': 'da0119bd244a42bbde7ab2171bb1e24e758051978c0f28867234abe2dc76e637',
    'hg19ToHg38.over.chain.gz': '3830230bea2d5850e61b088edb25ec667eeb08df555a53ec3ac25c2a3542302d',
}


def get_db():
    """Verify source bytes before treating downloaded tables as data."""
    AL.mkdir(parents=True, exist_ok=True)
    for filename, expected in CHECKSUMS.items():
        fn = AL / filename
        if not fn.exists():
            if filename.endswith('tgz'):
                url = ('http://archive.gersteinlab.org/proj/alleledb/download/'
                       f'{filename[:-4]}.auto.v2.1.aug16.txt.tgz')
            else:
                url = 'https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/' + filename
            buf = urlopen(Request(url), timeout=120).read()
            if sha256(buf).hexdigest() != expected:
                raise ValueError(f'Unexpected download at {url}')
            fn.write_bytes(buf)
        if sha256(fn.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Incorrect file {fn}')


def reference_windows(df):
    fa = Fasta(str(DATA_ROOT/'genomes/hg38.fa'), rebuild=False)
    def get(c,p,r):
        if p < 255 or p+255>len(fa[c]):
            return None
        seq = str(fa[c][p-255:p+255]).upper()
        if seq[255] != r or set(seq)-set(ABC):
            return None
        return seq
    df = df.copy()
    df['seq_ref'] = [get(c,p,r) for c,p,r in df[KEYS[:3]].itertuples(index=False,name=None)]
    fa.close()
    return df[df.seq_ref.notna()].reset_index(drop=True)


def distance_to(source, target):
    """Closest absolute distance in bases to any source coordinate, by chromosome."""
    dist = np.full(len(target),10**9, dtype=np.int64)
    for c, idx in target.groupby('chrom').indices.items():
        x = np.sort(source.loc[source.chrom==c,'pos0'].to_numpy())
        if len(x):
            y = target.pos0.to_numpy()[idx]
            j = np.searchsorted(x,y)
            dist[idx] = np.minimum(abs(x[j.clip(0,len(x)-1)]-y), abs(x[(j-1).clip(0,len(x)-1)]-y))
    return dist


def alleledb(original):
    get_db()
    db = []
    for kind in ['accB','ASB']:
        with tarfile.open(AL / f'{kind}.tgz') as f:
            raw = pd.read_csv(f.extractfile(f'{kind}.auto.v2.1.aug16.txt'),sep='\t',
                              usecols=range(10), low_memory=False)
        x = raw.iloc[:,3]
        t = raw.loc[x.str.startswith('CTCF_') & raw.chr.isin(AUTOSOMES)].copy()
        t['donor'] = x[t.index].str.split('_').str[1]
        t['call'] = (kind=='ASB')
        db.append(t.drop(columns=[raw.columns[3]]))
    data = pd.concat(db, ignore_index=True)
    info = {'accessible_rows':len(db[0]), 'called_rows':len(db[1]), 'donors':int(data.donor.nunique())}
    data = data[data.ref.isin(list(ABC)) & data.alt.isin(list(ABC)) & data.ref.ne(data.alt)].copy()
    cols = ['chr','start','ref','alt','donor']
    dup = data.duplicated(cols,keep=False)
    # The accessible archive includes called rows. Do not count them twice.
    if dup.any():
        assert (data[dup].groupby(cols)[list('c'+b for b in ABC)].nunique()==1).all().all()
    data = data.drop_duplicates(cols,keep='last')
    info['unique_donor_snvs'] = len(data)
    count = data[['c'+b for b in ABC]].to_numpy(dtype=np.int64)
    for a in ['ref','alt']:
        data['c_'+a] = count[np.arange(len(data)), data[a].map(ABC.index).to_numpy()]
    data['ref_call'] = data['call'] & (data.c_ref > data.c_alt)
    data['alt_call'] = data['call'] & (data.c_alt > data.c_ref)
    data = data.rename(columns={'chr':'chrom','start':'pos0'})
    agg = data.groupby(KEYS, as_index=False).agg(c_ref=('c_ref','sum'),c_alt=('c_alt','sum'),
                                                called=('call','any'), donors=('donor','nunique'),
                                                ref_call=('ref_call','any'), alt_call=('alt_call','any'))
    info['hg19_unique'] = len(agg)
    agg = agg[agg.c_ref+agg.c_alt>=10].copy()
    info['ge10'] = len(agg)
    lift = LiftOver(str(AL / 'hg19ToHg38.over.chain.gz'))
    def convert(c,p,r,a):
        m = lift.convert_coordinate(c,int(p))
        if not m or len(m)!=1 or m[0][0]!=c:
            return None
        _,q,st,_ = m[0]
        return (q,r,a) if st=='+' else (q,RC_BASE[r],RC_BASE[a])
    dest = [convert(*row) for row in agg[KEYS].itertuples(index=False,name=None)]
    agg = agg[[d is not None for d in dest]].copy()
    agg[['pos0','ref','alt']] = pd.DataFrame([d for d in dest if d is not None],index=agg.index)
    info['single_samechr'] = len(agg)
    agg = agg[~agg.duplicated(['chrom','pos0'],keep=False)].copy()
    info['biallelic'] = len(agg)
    agg = reference_windows(agg)
    info['hg38_verified'] = len(agg)
    agg.to_parquet(CACHE/'all_db.parquet',index=False)
    agg['d_fit'] = distance_to(original[original.split.isin(['train', 'val'])],agg)
    agg['d_all'] = distance_to(original,agg)
    info['no_overlap_fit'] = int((agg.d_fit>=510).sum())
    agg = agg[agg.d_all>=510].reset_index(drop=True)
    info['no_overlap_all'] = len(agg)
    info['published_calls'] = int(agg.called.sum())
    info['conflicting_calls'] = int((agg.alt_call & agg.ref_call).sum())
    agg['split'] = 'alleledb'
    return agg, info


def all_entex():
    """Pool original CTCF observations across donors at annotated autosomal variants."""
    covered = set()
    with gzip.open(DATA_ROOT/'entex/SNPs_motif_cCRE.txt.gz','rt') as f:
        for line in f:
            t = line.rstrip().split('\t')
            if len(t)>=5 and 'CTCF' in t[4] and t[0] in AUTOSOMES:
                covered.add((t[0],int(t[1])))
    counter = {}
    with (DATA_ROOT/'entex/hetSNVs_default_AS.tsv').open() as f:
        header = next(f).strip().split('\t')
        assert header[9:14] == ['assay','cA','cC','cG','cT']
        for line in f:
            if '\tTF-ChIP-seq_CTCF\t' not in line:
                continue
            t = line.split('\t')
            c,p = t[0],int(t[1])
            if (c,p) not in covered or t[9]!='TF-ChIP-seq_CTCF':
                continue
            r,b,d = (x.upper() for x in t[3:6])
            if r not in {b,d} or b==d or not {r,b,d}.issubset(set(ABC)):
                continue
            a = b if r==d else d
            cr,ca = [int(t[10+ABC.index(x)]) for x in (r,a)]
            if cr+ca==0:
                continue
            donor = int(t[7].split('-')[1])-1
            assert 0<=donor<4
            pair = counter.setdefault((c,p,r,a),[0]*8)
            pair[2*donor] += cr
            pair[2*donor+1] += ca
    t = pd.DataFrame([(*k,*v) for k,v in counter.items()],columns=KEYS+DONOR_COLUMNS)
    t['c_ref'] = t[DONOR_COLUMNS[::2]].sum(axis=1)
    t['c_alt'] = t[DONOR_COLUMNS[1::2]].sum(axis=1)
    t = t[t.c_ref+t.c_alt>=10].copy()
    assert len(t)==81618
    return t


def recover_entex():
    """Rebuild CTCF counts from original per-experiment data, including the unsampled loci."""
    t = all_entex()
    # CTCF was the first assay sampled by the earlier multi-assay workflow.
    order = t.sort_values(KEYS).reset_index(drop=True)
    take = np.sort(np.random.default_rng(2026).choice(len(order),36000,replace=False))
    selected = reference_windows(order.iloc[take])
    assert len(selected)==36000
    selected['split'] = np.select([selected.chrom.isin(TEST),selected.chrom.isin(['chr8','chr9'])],
                                  ['test','val'],default='train')
    selected['c_ref_d4'],selected['c_alt_d4'] = selected.ref4,selected.alt4
    original = selected[KEYS+['seq_ref','c_ref','c_alt','c_ref_d4','c_alt_d4','split']+DONOR_COLUMNS].copy()
    if SOURCE.exists():
        archive = pd.read_parquet(SOURCE,columns=list(original.columns[:-8]))
        pd.testing.assert_frame_equal(archive.reset_index(drop=True),original.iloc[:,:-8],
                                      check_dtype=False, check_categorical=False)
    info = {'n_entex_ge10':len(t),'reproduced':len(original)}
    t = t[t.chrom.isin(TEST)]
    info['test_pool'] = len(t)
    unseen = t.merge(original[KEYS],how='left',indicator=True,on=KEYS)
    unseen = unseen[unseen['_merge']=='left_only'].drop(columns='_merge')
    info['unused'] = len(unseen)
    unseen = reference_windows(unseen)
    unseen['d_all'] = distance_to(original,unseen)
    unseen['split'] = 'reserve'
    info['reserve'] = len(unseen)
    info['test_distinct_positions'] = int(t[['chrom','pos0']].drop_duplicates().shape[0])
    info['nonoverlap_reserve'] = int((unseen.d_all>=510).sum())
    return original, unseen, info


def finish(df):
    x = df.copy()
    x['snv_idx'] = [SNV_TO_IDX[r+'>'+a] for r,a in zip(x.ref,x.alt)]
    assert all(s[255]==r and len(s)==510 for s,r in zip(x.seq_ref,x.ref))
    assert not x.duplicated(KEYS).any()
    assert x.chrom.isin(AUTOSOMES).all()
    assert (x.ref!=x.alt).all()
    return x.reset_index(drop=True)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    orig,extra,info = recover_entex()
    print('EN-TEx', info, flush=True)
    full = pd.concat([orig,extra],ignore_index=True)
    db,alinfo = alleledb(full)
    print('AlleleDB', alinfo, flush=True)
    assert not set(full.seq_ref).intersection(db.seq_ref)
    d = finish(pd.concat([full,db],ignore_index=True))
    info['alleledb'] = alinfo
    info['splits'] = d.split.value_counts().to_dict()
    d.to_parquet(CACHE/'counts.parquet',index=False)
    (OUT/'curation.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
