"""Dense CTCF substitution maps and timing on a local Caduceus-PS checkpoint."""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from lazypass.backbones import load_backbone, detect_single_nt_offset
from lazypass.constants import SNV_CLASSES
from lazypass.readout import Readout
from scripts.ctcf.gpu import ids, encode
from .fit import CACHE, OUT, PS, counts, sign_inputs


def pool(h):
    # Clip the mean at the window boundary, with the same arithmetic at the center.
    f = torch.nn.functional.avg_pool1d(h.float().transpose(1,2), 11, stride=1, padding=5,
                                        count_include_pad=False).transpose(1,2)
    return torch.cat((h,f),-1).half().float()


def parameters(w,b):
    return torch.tensor(w,device='cuda',dtype=torch.float32).T.contiguous(),torch.tensor(
        b,device='cuda',dtype=torch.float32)


class Scanner:
    def __init__(self):
        self.encoder,self.tok,self.spec = load_backbone(PS,device='cuda')
        assert detect_single_nt_offset(self.tok,self.spec)==(0,0)
        self.encoder.eval()
        head = Readout.load()
        self.W,self.bias = parameters(head.weight,head.bias)
        self.bases = torch.tensor([self.tok.convert_tokens_to_ids(x) for x in 'ACGT'],
                                  device='cuda',dtype=torch.long)
        self.codes = torch.full((int(self.bases.max())+1,),-1,device='cuda',dtype=torch.long)
        self.codes[self.bases] = torch.arange(4,device='cuda')
        self.columns = torch.tensor([[SNV_CLASSES.index(a+'>'+b) if a!=b else 12 for b in 'ACGT']
                                    for a in 'ACGT'],device='cuda')

    def reference(self,x):
        h = encode(self.encoder,self.spec,x)
        return pool(h)

    def dense(self,x):
        z = self.reference(x)
        y = torch.nn.functional.pad(z@self.W+self.bias,(0,1))
        return torch.gather(y,2,self.columns[self.codes[x]])


def scans(scanner,d,batch):
    """Return dense maps for every held-out EN-TEx and external count window."""
    index = np.flatnonzero(d.split.isin(['test','reserve','alleledb']))
    seq = d.seq_ref.iloc[index].to_list()
    x = ids(scanner.tok,seq)
    pred = []
    for j in range(0,len(x),batch):
        pred.append(scanner.dense(x[j:j+batch]).cpu().numpy())
    z = np.concatenate(pred)
    assert z.shape==(len(index),510,4) and np.isfinite(z).all()
    with np.load(CACHE/'extended.npz') as f:
        assert str(f['signature'])==sign_inputs(d)
        target = f['tied'][index]
    val = z[np.arange(len(index)),255,['ACGT'.index(a) for a in d.alt.iloc[index]]]
    err = val-target
    print('Center check',len(index),'MAE',np.abs(err).mean(),'max',abs(err).max(),
          'correlation',np.corrcoef(target,val)[0,1],flush=True)
    np.savez(CACHE/'maps.npz',index=index,maps=z,center_error=err,signature=sign_inputs(d))


def paired_map(scanner,batch):
    """Build a dense paired encoder scorer with the fit and indices resident on GPU."""
    with np.load(CACHE/'extended.npz') as z:
        w,b = parameters(z['paired_w'],z['paired_b'])
    positions = torch.arange(510,device='cuda').repeat_interleave(3)
    row = torch.arange(len(positions),device='cuda')
    def direct(xt):
        r = scanner.reference(xt)[0,positions]
        ref = scanner.codes[xt[0]]
        sub = (ref[positions]+row%3+1)%4
        idx = scanner.columns[ref[positions],sub]
        mutants = xt.expand(len(positions),-1).clone()
        mutants[row,positions] = scanner.bases[sub]
        zz = []
        for j in range(0,len(positions),batch):
            u = scanner.reference(mutants[j:j+batch])
            zz.append(u[row[:len(u)],positions[j:j+batch]])
        inputs = torch.cat((r,torch.cat(zz)-r),dim=-1)
        out = torch.zeros(510,4,device='cuda')
        out[positions,sub] = (inputs@w+b)[row,idx]
        return out
    return direct


def speed(scanner,d,batch,n):
    """Whole-window wall time with synchronized outputs, choosing test windows by seed."""
    ii = np.random.default_rng(719).choice(np.flatnonzero(d.split.isin(('test','reserve'))),n,False)
    x = ids(scanner.tok,d.seq_ref.iloc[ii].to_list())
    direct = paired_map(scanner,batch)
    for _ in range(3):
        scanner.dense(x[:1])
    direct(x[:1])
    results = []
    pairs = []
    for j in range(n):
        window = x[j:j+1]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            a = scanner.dense(window)[0]
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)/5
        start = time.perf_counter()
        full = direct(window)
        torch.cuda.synchronize()
        sec = time.perf_counter()-start
        arrays = torch.stack((a,full)).cpu().numpy()
        pairs.append(arrays)
        keep = np.arange(4)!=scanner.codes[window[0]].cpu().numpy()[:,None]
        r = np.corrcoef(arrays[:,keep])[0,1]
        results.append(dict(repeat=j+1,length=510,batch=batch,one_ms=1000*elapsed,
                            paired_ms=1000*sec,ratio=sec/elapsed,correlation=r))
        print('timing',j+1,round(sec,3),round(sec/elapsed,1),round(r,4),flush=True)
    np.savez(CACHE/'time_maps.npz',scores=np.stack(pairs),index=ii)
    pd.DataFrame(results).to_csv(OUT/'timing.csv',index=False,float_format='%.12g')


def extra(scanner,batch,tag='extra'):
    d = pd.read_parquet(CACHE/f'{tag}.parquet')
    x = ids(scanner.tok,d.seq_ref.to_list())
    out = []
    for j in range(0,len(x),batch):
        h = encode(scanner.encoder,scanner.spec,x[j:j+batch])
        out.append(torch.cat((h[:,255],h[:,250:261].float().mean(1)),1).half().cpu().numpy())
    np.savez(CACHE/f'{tag}_feats.npz',x=np.concatenate(out),signature=sign_inputs(d))
    print('Additional features',tag,len(x),flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--windows',type=int,default=32)
    ap.add_argument('--tasks',nargs='+',choices=['speed','scans','extra','outside'],default=['speed','scans','extra','outside'])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    g = Scanner()
    d = counts()
    device = torch.cuda.get_device_name()
    print(device,len(d),a,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    for task in a.tasks:
        if task=='speed':
            speed(g,d,a.batch,a.windows)
            (OUT/'device.json').write_text(json.dumps(dict(gpu=device,torch=str(torch.__version__),
                                                cuda=torch.version.cuda,seed=719),indent=2)+'\n')
        if task=='scans':
            scans(g,d,a.batch)
        if task in ('extra','outside'):
            extra(g,a.batch,task)


if __name__=='__main__':
    main()
