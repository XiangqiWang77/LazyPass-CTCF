"""Measure closed-form fitting on cached features with a single CPU thread."""
from __future__ import annotations

import json
import os
from time import perf_counter
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from lazypass.readout import canonical, targets
from .fit import dataset, OUT, CACHE, select, refine, sign_inputs
from .metrics import dump


def direct(x,c,y,w,tr,penalty):
    width = x.shape[1]
    slopes = np.empty((6,width))
    offsets = np.empty(6)
    for j in range(6):
        use = tr & (c==j)
        d = np.column_stack((x[use],np.ones(use.sum())))
        a = d.T*w[use]
        gram = a @ d
        gram[np.arange(width),np.arange(width)] += penalty
        rhs = a @ y[use]
        v = solve(gram,rhs,assume_a='pos',check_finite=False)
        slopes[j],offsets[j] = v[:-1],v[-1]
    return slopes,offsets


def main():
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key)!='1':
            raise ValueError('Set '+key+'=1 before starting Python')
    d,features = dataset()
    x,c = canonical(features('ref'),d.snv_idx.to_numpy())
    tr,va = [d.split.eq(k).to_numpy() for k in ('train','val')]
    r,a = d.c_ref.to_numpy(float),d.c_alt.to_numpy(float)
    with np.load(CACHE/'extended.npz') as z:
        if str(z['signature'])!=sign_inputs(d):
            raise ValueError('Inconsistent inputs')
        rho = float(z['rho'])
        baseline = z['tied_w'][:6]
        updated = z['tied_steps_w'][:6]
    y,w = targets(r,a,rho)
    meta = dict(blas_threads=1,numpy=np.__version__,warmups=1,repeats=7,precision='float64')
    if Path('/proc/cpuinfo').exists():
        text = Path('/proc/cpuinfo').read_text().splitlines()
        meta['cpu'] = next((t.partition(':')[2].strip() for t in text if t.startswith('model name')),'')
    print(meta,flush=True)
    rows=[]
    for i in range(8):
        start = perf_counter()
        b,k,penalty,_,_ = select(x,c,y,w,tr,va)
        path = perf_counter()-start
        start = perf_counter()
        u,offsets = direct(x,c,y,w,tr,penalty)
        fixed = perf_counter()-start
        start = perf_counter()
        m,_ = refine(b,k,x,c,tr,r,a,rho,penalty)
        steps = perf_counter()-start
        np.testing.assert_allclose(u,b,atol=1e-10)
        np.testing.assert_allclose(offsets,k,atol=1e-10)
        np.testing.assert_allclose(b,baseline,atol=1e-9)
        np.testing.assert_allclose(m,updated,atol=1e-8)
        if i:
            rows.append(dict(repeat=i,fixed_s=fixed,path_s=path,updates_s=steps))
        print(i,fixed,path,steps,flush=True)
    dump(rows,'fit_timing')
    (OUT/'cpu.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('medians',{k:np.median([r[k] for r in rows]) for k in ('fixed_s','path_s','updates_s')})


if __name__=='__main__':
    main()
