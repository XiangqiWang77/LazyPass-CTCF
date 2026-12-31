"""Single-thread CPU timing for the ridge path and the allele-specific descriptors."""
from __future__ import annotations
import json
import os
import platform
import time

import numpy as np
from lazypass.context import CTContext, map_terms
from lazypass.readout import PENALTIES, targets
from .context_fit import common, design, fit_one, load_parameters, normalized
from .fit import OUT, counts
from .metrics import dump


def main():
    if any(os.environ.get(key)!='1' for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')):
        raise RuntimeError('Use a single thread for OpenBLAS, MKL and OpenMP')
    d,h=common(('train','val'))
    tr,va=[d.split.eq(key).to_numpy() for key in ('train','val')]
    params=load_parameters()
    y,w=targets(d.c_ref,d.c_alt,float(params['rho']))
    v,x,_=normalized(h,tr)
    rows=[]
    for model in ('fixed','context'):
        inputs=design(model,v,x,h['gates'])
        for repeat in range(8):
            start=time.perf_counter()
            a,b,penalty,_,_=fit_one(inputs,y,w,h['group'],tr,va)
            sec=time.perf_counter()-start
            np.testing.assert_allclose(a,params[model+'_w'],atol=1e-8)
            np.testing.assert_allclose(b,params[model+'_b'],atol=1e-8)
            if repeat:
                rows.append(dict(model=model,ntrain=int(tr.sum()),nval=int(va.sum()),
                            inputs=inputs.shape[1],lambdas=len(PENALTIES),penalty=penalty,
                            repeat=repeat,seconds=sec))
        print(model,'seconds',np.median([r['seconds'] for r in rows[-7:]]))
    dump(rows,'context_fit_timing')

    head=CTContext.load()
    d=counts()
    seq=d.seq_ref[d.split.isin(['test','reserve'])].reset_index(drop=True)
    sample=np.random.default_rng(719).choice(len(seq),32,False)
    rows=[]
    for j,i in enumerate(sample):
        s=seq.iat[i]
        map_terms(s,head.matrices)
        start=time.perf_counter()
        for _ in range(5):
            map_terms(s,head.matrices)
        ms=(time.perf_counter()-start)*1000/5
        rows.append(dict(repeat=j+1,length=len(s),descriptors_ms=ms))
    dump(rows,'context_descriptor_timing')
    print('descriptor milliseconds',np.median([a['descriptors_ms'] for a in rows]))
    cpu=platform.processor()
    if os.path.isfile('/proc/cpuinfo'):
        with open('/proc/cpuinfo') as f:
            cpu=next((l.split(':',1)[1].strip() for l in f if l.startswith('model name')),cpu)
    (OUT/'context_cpu.json').write_text(json.dumps(dict(cpu=cpu,threads=1,
        numpy=np.__version__,python=platform.python_version()),indent=2)+'\n')


if __name__=='__main__':
    main()
