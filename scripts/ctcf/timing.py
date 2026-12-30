"""Benchmark three matched, exact computations in one CPU process."""
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd

from lazypass.affinity import encode
from lazypass.ctcf import CTCF
from .inputs import OUT,CACHE
from .metrics import dump


@lru_cache(maxsize=1)
def benchmark_fn():
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/'scan.so'
        compiler=os.environ.get('CC','cc')
        cmd = [compiler,'-std=c11','-O3','-shared','-fPIC',str(Path(__file__).with_name('scan.c')),
               '-lm','-o',str(lib)]
        subprocess.run(cmd,check=True)
        fn=ctypes.CDLL(str(lib)).run_scan
        i=ctypes.c_int
        x=np.ctypeslib.ndpointer(dtype=np.int8,flags='C_CONTIGUOUS')
        v=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        fn.argtypes=[i,x,v,i,i,i,i,v,v]
        fn.restype=None
        return fn


def runner(model,x,method):
    n,L=x.shape
    m=len(model.matrix)
    assert 0<n and 0<m<=L<=10000 and m<=128 and method in (0,1,2)
    assert 4*n*L<2**31 and model.matrix.shape==(m,4) and 0<=x.min()<=x.max()<=3
    parms=np.array([model.scale,model.logB,model.logU],dtype=float)
    v=np.empty((n,L,4))
    mat=np.ascontiguousarray(model.matrix,float)
    x=np.ascontiguousarray(x,np.int8)
    f=benchmark_fn()
    def compute():
        f(method,x,mat,n,L,m,model.radius,parms,v)
        return v
    return compute


def main():
    model=CTCF.load()
    d=pd.read_parquet(CACHE/'counts.parquet',columns=['seq_ref','split'])
    d=d[d.split.isin(['test','reserve'])]
    rng=np.random.default_rng(719)
    seq=d.seq_ref.to_numpy()[rng.choice(len(d),128,replace=False)]
    rows=[]
    meta={'n':len(seq),'repeats':7,'seed':719,'platform':platform.machine(),
          'compiler':subprocess.check_output([os.environ.get('CC','cc'),'--version'],text=True).splitlines()[0]}
    if Path('/proc/cpuinfo').exists():
        meta['cpu']=next((l.split(':',1)[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                         if l.startswith('model name')),platform.processor())
    for L in (64,128,256,510):
        s=[q[255-L//2:255+L//2] for q in seq]
        x=encode(s)
        fn=[runner(model,x,k) for k in range(3)]
        expected=np.stack([model.scan(q) for q in s])
        err=[]
        for func in fn:
            v=func()
            err.append(float(np.max(abs(v-expected))))
            np.testing.assert_allclose(v,expected,atol=1e-7,rtol=1e-7)
        for t in range(7):
            for j in rng.permutation(3):
                start=time.perf_counter_ns()
                fn[j]()
                elapsed=(time.perf_counter_ns()-start)*1e-6
                rows.append(dict(length=L,n=len(s),scan=3*L,method=['direct','cached','update'][j],
                                 trial=t,ms=elapsed/len(s),max_error=err[j]))
        print(L,err,flush=True)
    print(pd.DataFrame(rows).groupby(['length','method']).ms.median())
    dump(rows,'scan_timing')
    (OUT/'scan_hardware.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
