"""Check exact genomic copy counts. This is a sequence repetitiveness proxy."""
import os
from pathlib import Path
import subprocess
import tempfile
from io import BytesIO
import numpy as np
import pandas as pd

from lazypass import DATA_ROOT
from .inputs import panel, CACHE, fingerprint


def copies(queries,fasta):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(__file__).with_name('copy_count.cpp')
        exe = Path(folder)/'copy_count'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17',str(source),'-o',str(exe)],check=True)
        p = subprocess.run([str(exe),str(fasta)],check=True,input=('\n'.join(queries)+'\n').encode(),
                            stdout=subprocess.PIPE)
        return np.loadtxt(BytesIO(p.stdout),dtype=np.int64,ndmin=2)


if __name__=='__main__':
    d = panel()
    ref = d.seq_ref.str[230:281].tolist()
    alt = [s[:25]+a+s[26:] for s,a in zip(ref,d.alt)]
    query = list(dict.fromkeys(ref+alt))
    print('Checking',len(query),'distinct query strings',flush=True)
    c = copies(query,DATA_ROOT/'genomes/hg38.fa')
    assert (c[:,0]>=c[:,1]).all()
    lookup = {v:k for k,v in enumerate(query)}
    out = np.stack([c[[lookup[q] for q in values]] for values in [ref,alt]],axis=1)
    assert out[:,0].min()>=1
    np.savez(CACHE/'uniqueness.npz',sig=fingerprint(d),n=out)
    print('Repeated 31 and 51 bp words',(out[:,0]>1).sum(0),flush=True)
