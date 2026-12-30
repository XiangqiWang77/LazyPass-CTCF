"""Frozen architecture control. Use the same tokenizer, config and pooling with fresh weights."""
from __future__ import annotations

import argparse
import numpy as np
from lazypass.readout import canonical, predict_path, targets
from .fit import PS, CACHE, counts, select, sign_inputs
from .metrics import Blocks, summary, dump

SEEDS = (42,43,44,45,46)


def generate(batch):
    import torch
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer
    from lazypass.backbones import BACKBONE_SPECS, detect_single_nt_offset
    from scripts.ctcf.gpu import ids, encode

    if batch<=0:
        raise ValueError('Batch size must be positive')
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = BACKBONE_SPECS[PS]
    path = str(spec.local_dir)
    tok = AutoTokenizer.from_pretrained(path,trust_remote_code=True,local_files_only=True)
    if detect_single_nt_offset(tok,spec)!=(0,0):
        raise ValueError('Check token offsets')
    d = counts()
    sig = sign_inputs(d)
    CACHE.mkdir(exist_ok=True,parents=True)
    x = ids(tok,d.seq_ref.to_list())
    print(torch.cuda.get_device_name(),len(x),'windows',flush=True)
    for seed in SEEDS:
        cfg = AutoConfig.from_pretrained(path,trust_remote_code=True,local_files_only=True)
        torch.manual_seed(seed)
        # Initialize the architecture from its configuration alone.
        model = AutoModelForMaskedLM.from_config(cfg,trust_remote_code=True)
        model = model.float().eval().requires_grad_(False).to('cuda')
        z = np.empty((len(x),1024),np.float16)
        with torch.inference_mode():
            for j in range(0,len(x),batch):
                h = encode(model,spec,x[j:j+batch])
                u = torch.cat((h[:,255],h[:,250:261].float().mean(1)),dim=1)
                z[j:j+batch] = u.half().cpu().numpy()
                if j % (128*batch)==0:
                    print(seed,j,'of',len(x),flush=True)
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite initialized features')
        dest = CACHE/f'init_{seed}.npz'
        tmp = dest.with_suffix('.part.npz')
        np.savez(tmp,signature=sig,x=z)
        tmp.replace(dest)
        print('initialized',seed,len(z),float(z[:1000].astype(float).std()),flush=True)
        del model


def evaluate():
    d = counts()
    sig = sign_inputs(d)
    c = d.snv_idx.to_numpy()
    tr,va = [d.split.eq(k).to_numpy() for k in ('train','val')]
    panels = {'both':d.split.isin(['test','reserve']).to_numpy(),
              'alleledb':d.split.eq('alleledb').to_numpy()}
    blocks = {p:Blocks(d[m]) for p,m in panels.items()}
    with np.load(CACHE/'extended.npz') as f:
        if str(f['signature'])!=sig:
            raise ValueError('Training row order')
        y,w = targets(d.c_ref,d.c_alt,float(f['rho']))
        ref = {tag:f[tag] for tag in ('tied_offset','tied_reference','tied')}
    results = []
    predictions = {}
    for seed in SEEDS:
        with np.load(CACHE/f'init_{seed}.npz') as f:
            if str(f['signature'])!=sig:
                raise ValueError('Initialized row order')
            x,t = canonical(f['x'].astype(np.float32),c)
        for mode,name in [('offset','tied_offset'),('reference','tied_reference'),('separate','tied')]:
            a,b,penalty,risk,_ = select(x,t,y,w,tr,va,mode)
            z = predict_path(x,t,a,b)
            predictions[f'{name}_{seed}'] = z
            for panel,mask in panels.items():
                block = blocks[panel]
                r = block.corr(z[mask],y[mask],w[mask])
                p = block.corr(ref[name][mask],y[mask],w[mask])
                error = np.average((z[mask]-y[mask])**2,weights=w[mask])
                results.append(dict(seed=seed,model=name,panel=panel,n=int(mask.sum()),
                            penalty=penalty,val_mse=risk.min(),mse=error,
                            **summary(r,'wr'),**summary(p-r,'gap')))
                print(seed,mode,panel,penalty,r[0],p[0]-r[0],flush=True)
    aggregates = []
    for panel,mask in panels.items():
        for model,z in ref.items():
            block = blocks[panel]
            runs = np.column_stack([predictions[f'{model}_{i}'][mask] for i in SEEDS])
            r = block.corr(runs,y[mask],w[mask])
            p = block.corr(z[mask],y[mask],w[mask])
            aggregates.append(dict(panel=panel,model=model,n=mask.sum(),seeds=len(SEEDS),
                         initialized=r[0].mean(),seed_sd=r[0].std(ddof=1),
                         pretrained=p[0],**summary(p-r.mean(1),'gap')))
    dump(results,'initializations')
    dump(aggregates,'pretraining')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=('generate','evaluate'))
    p.add_argument('--batch',type=int,default=128)
    args=p.parse_args()
    if args.task=='generate':
        generate(args.batch)
    else:
        evaluate()
