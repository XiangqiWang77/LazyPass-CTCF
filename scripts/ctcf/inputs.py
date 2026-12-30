"""Common CTCF inputs, public motif download checks and sample tracking."""
from __future__ import annotations

from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from lazypass import PROJECT_ROOT as ROOT, DATA_ROOT
from lazypass.affinity import encode, summarize_sites
from lazypass.solver import estimate_beta_binomial_rho, smoothed_log_ratio, beta_binomial_depth_weights

CACHE = ROOT/'paper/cache/ctcf'
OUT = ROOT/'results_summary/ctcf'
ABC = 'ACGT'
FILES = {
    'MA0139.1.jaspar':('https://jaspar.elixir.no/api/v1/matrix/MA0139.1.jaspar',
                        '620a615d5b2c106e80c2e2cb41fac72c0d516e1c186c54e61295e5752dcebd83'),
    'MC12715.json':('https://prod-gateway.motifcentral.org/cellx/api/web/utility/fit/12715',
                    'a41e6ad191831d654bb6bbbbfd922b4d5465c65000be52eea9da5c941db10dae'),
    'hoc.tgz':('https://hocomoco11.autosome.org/final_bundle/hocomoco11/core/HUMAN/mono/'
               'HOCOMOCOv11_core_pwm_HUMAN_mono.tar.gz',
               'a890a5206b770b3d13ed7a095c7e3a2277990052ad5bf2c7de0f11bf49b38461')}


def download(name):
    target = CACHE/name
    url,expected = FILES[name]
    if not target.exists():
        buf = urlopen(url,timeout=120).read()
        if sha256(buf).hexdigest()!=expected:
            raise ValueError('Source changed: '+url)
        target.write_bytes(buf)
    if sha256(target.read_bytes()).hexdigest()!=expected:
        raise ValueError('Incorrect file: '+str(target))
    return target


def matrices():
    # Same base order and log scale on the two strands. Smooth each base by
    # 1/2 read. Removing a row maximum changes only the affinity unit.
    m = DATA_ROOT/'jaspar/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt'
    p = m.read_text().split('MOTIF MA0139.2 CTCF\n')[1].split('URL')[0].splitlines()
    j2 = np.log(np.loadtxt(StringIO('\n'.join(p[1:]))) * 913 + .5)
    j1 = np.log(np.array([list(map(float,re.findall(r'\d+',line))) for line in
                          download('MA0139.1.jaspar').read_text().splitlines()[1:] if '[' in line]).T+.5)
    mc = json.loads(download('MC12715.json').read_text())
    assert mc['modelSettings']['letterOrder']=='ACGT'
    assert mc['modelSettings']['bindingModes'][-1]['dinucleotideDistance']==0
    mb = np.array(mc['coefficients']['bindingModes'][-1]['mononucleotide']).reshape(-1,4)
    with tarfile.open(download('hoc.tgz')) as f:
        hc = np.loadtxt(f.extractfile('pwm/CTCF_HUMAN.H11MO.0.A.pwm'),skiprows=1)
    assert j2.shape==(15,4) and j1.shape==(19,4) and mb.shape==(18,4)
    return {k:m-m.max(1,keepdims=True) for k,m in zip(['J15','J19','MC','H11'],[j2,j1,mb,hc])}


def panel():
    return pd.concat([pd.read_parquet(CACHE/(f+'.parquet')) for f in ['counts','calls']],ignore_index=True)


def fingerprint(frame):
    cols = ['chrom','pos0','alt','seq_ref','split','c_ref','c_alt']
    return sha256(frame[cols].to_csv(index=False).encode()).hexdigest()


def augmented():
    """Attach the additional DeepAllele readouts to the common locked predictions."""
    df = pd.read_parquet(CACHE/'study.parquet')
    with np.load(CACHE/'deep_scores.npz') as scores:
        if str(scores['sig']) != fingerprint(df):
            raise ValueError('Predictions belong to a different set or ordering of sites')
        for name in ('ratio', 'diff', 'ratio_plus', 'diff_plus'):
            df[name] = scores[name]
    return df


def count_inputs(d):
    tr = d.split.eq('train').to_numpy()
    cr,ca = (d[f'c_{w}'].to_numpy(dtype=float) for w in ['ref','alt'])
    rho = estimate_beta_binomial_rho(cr[tr],ca[tr])
    return cr,ca,rho,smoothed_log_ratio(cr,ca),beta_binomial_depth_weights(cr,ca,rho)


def features(d,sig):
    mats = matrices()
    seqs = encode(d.seq_ref.tolist())
    alt = encode(d.alt.tolist()).ravel()
    for k,m in mats.items():
        f = CACHE/f'motif_{k}.npz'
        if f.exists():
            with np.load(f) as a:
                if str(a['sig'])==sig and np.array_equal(m,a['m']):
                    continue
        print('Scanning',k,len(m),flush=True)
        v = summarize_sites(seqs,alt,m,255)
        np.savez(f,sig=sig,m=m,**v)


def read_motif(k,sig):
    with np.load(CACHE/f'motif_{k}.npz') as a:
        assert str(a['sig'])==sig
        return {key:a[key] for key in a if key not in ('sig','m')}


def read_gpu(k,sig):
    meta = json.loads((CACHE/f'{k}.json').read_text())
    if meta['signature']!=sig:
        raise ValueError('Mismatched sample order')
    return np.load(CACHE/f'{k}.npy',mmap_mode='r')


if __name__=='__main__':
    frame = panel()
    features(frame,fingerprint(frame))
