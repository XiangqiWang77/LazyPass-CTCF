"""Matched dense-map timings and center checks on the held-out chromosomes.

Only aggregate summaries and time measurements go to the results directory.
Inputs are tokenized before timing. All three methods must return scores to
the host. The two single-scan readouts share the same reference encoder.
"""
from __future__ import annotations
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from lazypass.context import CTContext
from .alternatives import codes
from .confirm import ROOT
from .fit import OUT, counts, sign_inputs
from .metrics import dump
from .scan import Scanner, ids, paired_map

SEED = 719


def time_maps(scanner, d, batch, windows, repeat=5):
    head = CTContext.load()
    paired = paired_map(scanner,batch)
    which = np.random.default_rng(SEED).choice(len(d),windows,False)
    seq = d.seq_ref.iloc[which].to_list()
    ref = codes(seq)
    tokens = ids(scanner.tok,seq)
    def score(method,i):
        x = tokens[i:i+1]
        if method == 'original':
            return scanner.dense(x)[0].cpu().numpy()
        if method == 'context':
            return head.scan(seq[i],scanner.reference(x)[0].cpu().numpy())
        if method == 'paired':
            return paired(x).cpu().numpy()
        raise ValueError(method)

    names = ['original','context','paired']
    for k in names:
        for _ in range(1 if k=='paired' else 3):
            score(k,0)

    rows = []
    order = np.random.default_rng(SEED+1)
    for i in range(windows):
        results, ms = {}, {}
        for k in order.permutation(names):
            n = 1 if k=='paired' else repeat
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(n):
                out = score(k,i)
            torch.cuda.synchronize()
            ms[k] = (time.perf_counter()-start)*1000/n
            assert out.shape == (510,4) and np.isfinite(out).all()
            assert np.all(out[np.arange(510),ref[i]]==0)
            results[k] = out[np.arange(4)!=ref[i,:,None]]
        rows.append(dict(repeat=i+1,length=510,batch=batch,reps=repeat,
                         original_ms=ms['original'],context_ms=ms['context'],paired_ms=ms['paired'],
                         ratio=ms['paired']/ms['context'],
                         r_original=np.corrcoef(results['original'],results['paired'])[0,1],
                         r_context=np.corrcoef(results['context'],results['paired'])[0,1]))
        print('time',i+1,'ms',*(f'{ms[k]:.1f}' for k in names),flush=True)
    dump(rows,'context_timing')
    print(pd.DataFrame(rows).median())
    (OUT/'context_device.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),cuda=torch.version.cuda,seed=SEED,
        ordering_seed=SEED+1,host_output=True),indent=2)+'\n')


def dense(scanner, d, batch):
    """All scores plus comparison with the independent site-specific implementation."""
    head = CTContext.load()
    seq = d.seq_ref.to_list()
    tokens = ids(scanner.tok,seq)
    scores = np.empty((len(d),510,4),np.float32)
    for j in range(0,len(d),batch):
        h = scanner.reference(tokens[j:j+batch]).cpu().numpy()
        for i,q in enumerate(h):
            scores[j+i] = head.scan(seq[j+i],q)
        if j%(batch*10)==0:
            print('scanned',j+len(h),flush=True)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(np.take_along_axis(scores,codes(seq)[:,:,None],axis=2),0.)
    ref = counts()
    ref = ref[ref.split.isin(['test','reserve','alleledb'])]
    with np.load(ROOT/'original_scores.npz') as z:
        assert str(z['signature'])==sign_inputs(ref)
        observed = z['context'][ref.split.ne('alleledb').to_numpy()]
    center = scores[np.arange(len(d)),255,['ACGT'.index(a) for a in d.alt]]
    delta = center-observed
    check = dict(panel='both',n=len(d),scores=1530*len(d),mae=np.mean(abs(delta)),
                 max_error=max(abs(delta)),agreement=np.corrcoef(observed,center)[0,1])
    print('center',check,flush=True)
    np.savez(ROOT/'maps.npz',maps=scores,signature=sign_inputs(d))
    if check['agreement']<.999:
        raise ValueError('Investigate center agreement')
    dump([check],'context_map_check')


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--windows',type=int,default=32)
    p.add_argument('--tasks',nargs='+',choices=['time','dense'],default=['time','dense'])
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    scanner = Scanner()
    d = counts()
    d = d[d.split.isin(['test','reserve'])].reset_index(drop=True)
    assert len(d)==10038
    print('GPU:',torch.cuda.get_device_name(),flush=True)
    if 'time' in a.tasks:
        time_maps(scanner,d,a.batch,a.windows)
    if 'dense' in a.tasks:
        dense(scanner,d,a.batch)


if __name__=='__main__':
    main()
