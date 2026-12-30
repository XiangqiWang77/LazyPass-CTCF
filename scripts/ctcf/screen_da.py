"""Fit the released DeepAllele network to chromosome-matched EN-TEx counts.

A separate run from the retrospective count study. The same author code
and training settings are used with the new chromosome partition.
"""
from __future__ import annotations
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from lazypass.affinity import encode
from .deepallele import network, infer, SEEDS, COMMIT
from .screen_data import BASE, DEST, read_frame, signature


def tensors(df, device='cuda'):
    # Store paired one-hot windows in single bytes until the forward pass.
    encoded = encode(df.seq_ref.to_list())
    alt = encode(df.alt.to_list()).ravel()
    assert np.all(encoded[:,255] != alt)
    x = torch.as_tensor(encoded, device=device)
    a = torch.as_tensor(alt.copy(), device=device)
    hot = torch.eye(4, dtype=torch.uint8, device=device)
    out = torch.empty(len(df), 510, 4, 2, dtype=torch.uint8, device=device)
    for j in range(0, len(x), 8192):
        ix = slice(j, j+8192)
        u = hot[x[ix].long()]
        out[ix, :, :, 0] = u
        u[:, 255] = hot[a[ix].long()]
        out[ix, :, :, 1] = u
    return out


def run(df, seeds):
    tic = time.perf_counter()
    sig = signature(df)
    print('Reading input', len(df), sig, flush=True)
    en = df.cohort.eq('entex')
    tr, va, target = [torch.as_tensor(np.flatnonzero(mask),device='cuda') for mask in
                      (en & df.part.eq('fit'), en & df.part.eq('tune'), ~en)]
    cr, ca = [np.log1p(df[k].to_numpy(float)) for k in ('c_ref','c_alt')]
    y = torch.as_tensor(np.c_[cr, ca, cr-ca], device='cuda', dtype=torch.float32)
    assert torch.isfinite(y[tr]).all() and torch.isfinite(y[va]).all()
    x = tensors(df)
    print('Prepared', len(tr), len(va), len(target), round(time.perf_counter()-tic,1),'s',flush=True)
    for seed in seeds:
        stem = BASE/f'da{seed}'
        if stem.with_suffix('.npz').exists():
            with np.load(stem.with_suffix('.npz')) as record:
                assert str(record['sig']) == sig
            continue
        torch.manual_seed(seed)
        model = network().cuda()
        optimizers, schedulers = model.configure_optimizers()
        opt = optimizers[0]
        assert schedulers[0]['interval'] == 'step'
        scheduler = schedulers[0]['scheduler']
        start, best = time.perf_counter(), np.inf
        history = []
        for epoch in range(1,101):
            model.train()
            for ix in tr[torch.randperm(len(tr), device='cuda')].split(32):
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(x.index_select(0,ix).float()), y.index_select(0,ix))
                loss.backward()
                opt.step()
                scheduler.step()
            val = F.mse_loss(infer(model,x,va),y.index_select(0,va)).item()
            if not np.isfinite(val):
                raise FloatingPointError('Validation loss diverged')
            history.append(val)
            if val < best:
                best = val
                epoch0 = epoch
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(seed,epoch,'mse',round(val,5),'best',epoch0,'seconds',
                  round(time.perf_counter()-start,1),flush=True)
            if epoch-epoch0 >= 4:
                break
        model.load_state_dict(state)
        estimate = infer(model,x,target,batch=192).cpu().numpy()
        assert np.isfinite(estimate).all()
        np.savez(stem.with_suffix('.tmp.npz'),sig=sig,pred=estimate)
        stem.with_suffix('.tmp.npz').replace(stem.with_suffix('.npz'))
        summary = dict(seed=seed, commit=COMMIT, epochs=epoch, best_epoch=epoch0,
                       loss=history, parameters=sum(p.numel() for p in model.parameters()),
                       device=torch.cuda.get_device_name(), torch=str(torch.__version__))
        (DEST/(stem.name+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
        print('Scored',seed,len(estimate),'elapsed',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    run(read_frame(), p.parse_args().seeds)
