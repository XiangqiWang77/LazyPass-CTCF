"""Extract Caduceus-PS features and retrain the paired CNN on the original split.

All rows retain their stored order. Predictions and representations stay local.
Run with python -m scripts.ctcf.gpu --steps features cnn
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .inputs import CACHE, panel, fingerprint
from lazypass.backbones import load_backbone, detect_single_nt_offset, _forward_hidden_and_logits
from lazypass.baselines import train_cnn_baseline
from lazypass.constants import revcomp
from lazypass.solver import estimate_beta_binomial_rho

BACKBONE = 'caduceus-ps-131k'
SEEDS = [42,43,44,45,46]


def alt(seq,base):
    return seq[:255]+base+seq[256:]


def write_array(name,a,sig,info,root=CACHE):
    target = root/(name+'.npy')
    np.save(target.with_suffix('.part.npy'),a)
    target.with_suffix('.part.npy').replace(target)
    target.with_suffix('.json').write_text(json.dumps(
        dict(signature=sig,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
             shape=list(a.shape),**info),indent=2)+'\n')


def done(name,sig,root=CACHE):
    meta = root/(name+'.json')
    return (root/(name+'.npy')).exists() and meta.exists() and json.loads(meta.read_text())['signature']==sig


def ids(tokenizer,seqs):
    table = np.full(256,-1,np.int64)
    for b in 'ACGT':
        table[ord(b)] = tokenizer.convert_tokens_to_ids(b)
    x = table[np.frombuffer(''.join(seqs).encode(),np.uint8).reshape(len(seqs),-1)]
    assert (x>=0).all()
    return torch.as_tensor(x,device='cuda',dtype=torch.long)


def encode(model,spec,input_ids):
    hs,_ = _forward_hidden_and_logits(model,spec,input_ids)
    return hs[min(16,len(hs)-1)]


@torch.inference_mode()
def features(df,sig,batch,overwrite):
    todo = [k for k in ['ref','alt'] if overwrite or not done(k,sig)]
    if not todo:
        return
    model,tok,spec = load_backbone(BACKBONE,device='cuda')
    assert detect_single_nt_offset(tok,spec)==(0,0)
    refs = df.seq_ref.to_list()
    xb = ids(tok,refs[:8])
    assert xb.cpu().tolist()==tok(refs[:8],add_special_tokens=False)['input_ids']
    h = encode(model,spec,xb)
    hrc = encode(model,spec,ids(tok,[revcomp(s) for s in refs[:8]]))
    assert h.shape==(8,510,512)
    err = float(torch.linalg.norm(h.flip((1,2))-hrc)/torch.linalg.norm(h))
    print(f'RC relative error {err:.3g}', flush=True)
    assert err < 1e-3
    for name in todo:
        seqs = refs if name=='ref' else [alt(s,b) for s,b in zip(refs,df.alt)]
        x = ids(tok,seqs)
        z = np.empty((len(x),1024),np.float16)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0,len(x),batch):
            h = encode(model,spec,x[i:i+batch])
            v = torch.cat((h[:,255],h[:,250:261].float().mean(1)),1)
            z[i:i+batch] = v.cpu().numpy()
            if not (i//batch)%80:
                print(name,i,'of',len(x),round(time.perf_counter()-start,1),'s',flush=True)
        sec = time.perf_counter()-start
        assert np.isfinite(z).all()
        write_array(name,z,sig,dict(seconds=sec,rc_error=err,batch=batch))
        print(name,'complete',round(sec,1),flush=True)


def train(df,sig,overwrite,root=CACHE,model_type='deepallele'):
    if model_type not in ('deepallele','ref_cnn'):
        raise ValueError(model_type)
    tr = df[df.split=='train']
    va = df[df.split=='val']
    te = df[df.split!='train']
    rho = estimate_beta_binomial_rho(tr.c_ref.to_numpy(),tr.c_alt.to_numpy())
    kw = {}
    for part,sub in [('tr',tr),('val',va),('te',te)]:
        kw['seqs_ref_'+part] = sub.seq_ref.to_list()
        kw['seqs_alt_'+part] = [alt(s,b) for s,b in zip(sub.seq_ref,sub.alt)]
        kw['snv_'+part] = sub.snv_idx.to_numpy()
        if part!='te':
            for col in ['c_ref','c_alt']:
                kw[col+'_'+part] = sub[col].to_numpy()
    for seed in SEEDS:
        name = f'cnn{seed}' if model_type=='deepallele' else f'refcnn{seed}'
        if done(name,sig,root) and not overwrite:
            continue
        print(name,'start',flush=True)
        res = train_cnn_baseline(model_type=model_type,seed=seed,rho=rho,**kw)
        preds = res.pop('pred_test')
        assert np.isfinite(preds).all()
        write_array(name,preds,sig,res,root)
        print(name,res,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps',nargs='+',default=['features','cnn'],choices=['features','cnn'])
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--overwrite',action='store_true')
    a = p.parse_args()
    print('CUDA',torch.cuda.get_device_name(),flush=True)
    d = panel()
    sig = fingerprint(d)
    print('Input',len(d),sig,flush=True)
    if 'features' in a.steps:
        features(d,sig,a.batch,a.overwrite)
        torch.cuda.empty_cache()
    if 'cnn' in a.steps:
        train(d,sig,a.overwrite)


if __name__=='__main__':
    main()
