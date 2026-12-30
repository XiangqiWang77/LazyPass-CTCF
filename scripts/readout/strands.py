"""Numerical strand checks of complete substitution maps on the EN-TEx test set."""
from __future__ import annotations

import argparse
import numpy as np
import torch
from .scan import Scanner, ids
from .metrics import dump
from .tiles import test_cases


@torch.inference_mode()
def run(batch=64):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Scanner()
    seq = test_cases().seq_ref.tolist()
    a = ids(model.tok,seq)
    maps = []
    for i in range(0,len(seq),batch):
        x = a[i:i+batch]
        ref = model.codes[x]
        y = model.bases[3-ref.flip(1)]
        z = model.dense(torch.cat((x,y),0))
        forward,reverse = z.chunk(2,dim=0)
        keep = ref.unsqueeze(-1) != torch.arange(4,device=x.device)
        pair = torch.stack([m[keep] for m in (forward,reverse.flip((1,2)))])
        maps.append(pair.cpu().numpy())
    u,v = np.concatenate(maps,axis=1).astype(float)
    if len(u) != 1530*len(seq) or not np.isfinite([u,v]).all():
        raise ValueError('Check score count and finiteness')
    diff = abs(u-v)
    row = dict(windows=len(seq),scores=len(u),correlation=np.corrcoef(u,v)[0,1],
               mean_abs=diff.mean(),max_abs=diff.max(),rms=np.sqrt(np.mean(diff**2)))
    print(row,flush=True)
    dump([row],'strand_check')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=int,default=64)
    run(parser.parse_args().batch)
