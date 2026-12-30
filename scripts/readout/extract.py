"""Recreate site-level embeddings for the common 36,000-variant CTCF panel."""
from __future__ import annotations

import argparse
import numpy as np
from lazypass import FEAT_ROOT
from .fit import ENCODERS, PS, counts, sign_inputs


def inputs(frame, allele):
    ref = frame.seq_ref.tolist()
    if any(len(x)!=510 or x[255]!=b for x,b in zip(ref,frame.ref)):
        raise ValueError('Expected aligned 510-base windows')
    if allele=='ref':
        return ref
    if allele=='alt':
        return [x[:255]+a+x[256:] for x,a in zip(ref,frame.alt)]
    raise ValueError('Choose ref or alt')


def run(name, batch=None):
    from lazypass.backbones import (load_backbone, extract_site_features_batch,
                                     detect_single_nt_offset)
    frame = counts().iloc[:36000]
    if len(frame)!=36000 or 'reserve' in set(frame.split):
        raise ValueError('Check order of common CTCF panel')
    root = FEAT_ROOT / name
    root.mkdir(parents=True,exist_ok=True)
    dest = {allele:root/f'entex_CTCF_{allele}.npz' for allele in ('ref','alt')}
    if any(p.exists() for p in dest.values()):
        raise FileExistsError(f'Use an empty feature directory for {name}')
    model,tokenizer,spec = load_backbone(name,device='cuda')
    offset = detect_single_nt_offset(tokenizer,spec)[0] if spec.tokenization=='single_nt' else None
    layers = (8,12,16) if name==PS else (ENCODERS[name],)
    batch = spec.default_batch_size if batch is None else batch
    if batch <= 0:
        raise ValueError('Choose a positive batch size')
    for allele,path in dest.items():
        seq = inputs(frame,allele)
        keys = [f'L{i}_{part}' for i in layers for part in ('center','w5')]
        values = {key:[] for key in keys}
        for start in range(0,len(seq),batch):
            chunk = seq[start:start+batch]
            features = extract_site_features_batch(model,tokenizer,spec,chunk,255,
                            windows=(5,),device='cuda',single_nt_offset=offset)
            for key in keys:
                values[key].append(features[key].astype(np.float16))
        data = {key:np.concatenate(parts) for key,parts in values.items()}
        if not all(np.isfinite(a).all() and a.shape[0]==len(frame) for a in data.values()):
            raise ValueError('Check encoder output')
        tmp = path.with_suffix('.part.npz')
        np.savez(tmp,signature=sign_inputs(frame),**data)
        tmp.replace(path)
        print(name,allele,len(frame),keys,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('encoder', choices=ENCODERS)
    p.add_argument('--batch',type=int)
    args = p.parse_args()
    run(args.encoder,args.batch)
