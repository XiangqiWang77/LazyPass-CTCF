"""Run the released DeepAllele multi-output network on the EN-TEx split.

Use the original model and optimizer definitions, with a small PyTorch loop
instead of the original data loaders, trainers and experiment trackers.
No copy of the third-party source or training examples is distributed.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from lazypass import DATA_ROOT
from lazypass.affinity import encode
from .inputs import panel, CACHE, fingerprint

REPO = DATA_ROOT/'vendor'/'DeepAllele-public'
COMMIT = '012fa53a4159c738e320fbdd594cc79085fefc05'
HASH = {'model.py':'9d6327655fcafb9a62fe919709dc3adcfde0206ad5037aaf64c3a1efc201a633',
        'nn.py':'089a9e4ee3ff1fe9287c72d8a7cc2699bb758f2eb50565ecef30602143433f7f'}
SEEDS = (1,2,3,4,5)


class ModelBase(torch.nn.Module):
    """The external module uses Lightning only for configuration and logging.

    Training and validation are explicit here. Retain constructor parameters
    for the architecture's hparams lookups without importing a trainer.
    """
    def save_hyperparameters(self):
        if not hasattr(self,'hparams'):
            self.hparams = SimpleNamespace()
        fr = inspect.currentframe().f_back
        for name in fr.f_code.co_varnames[:fr.f_code.co_argcount]:
            if name != 'self':
                setattr(self.hparams, name, fr.f_locals[name])


def network():
    for name, sig in HASH.items():
        if sha256((REPO/'DeepAllele'/name).read_bytes()).hexdigest()!=sig:
            raise ValueError(f'Use DeepAllele-public revision {COMMIT}')
    config = ModuleType('pytorch_lightning')
    config.LightningModule = ModelBase
    old = sys.modules.get('pytorch_lightning')
    sys.modules['pytorch_lightning'] = config
    sys.path.insert(0,str(REPO))
    try:
        from DeepAllele import model
        if Path(model.__file__).resolve() != (REPO/'DeepAllele/model.py').resolve():
            raise ValueError('Unexpected DeepAllele source')
    finally:
        sys.path.pop(0)
        if old is None:
            sys.modules.pop('pytorch_lightning',None)
        else:
            sys.modules['pytorch_lightning'] = old
    # ChIP settings in scripts/ModelTraining/run_chip_models.sh and
    # unified_models.py, with input length changed to the common 510 bp.
    return model.SeparateMultiHeadResidualCNN(kernel_number=512,kernel_length=15,kernel_size=5,
             pooling_size=2,conv_layers=6,conv_repeat=1,hidden_size=512,dropout=.2,
             h_layers=2,input_length=510*2,filter_number=256,pooling_type='avg',
             learning_rate=1e-4,scheduler='cycle')


def inputs(frame,device):
    x = encode(frame.seq_ref.to_list())
    q = x.copy()
    q[:,255] = encode(frame.alt.to_list()).ravel()
    assert np.all(q[:,255]!=x[:,255])
    xs = np.eye(4,dtype=np.int8)[np.stack([x,q],axis=2)].transpose(0,1,3,2)
    cr,ca = [np.log1p(frame[k].to_numpy(dtype=float)) for k in ['c_ref','c_alt']]
    y = np.stack([cr,ca,cr-ca],axis=1).astype('float32')
    assert np.isfinite(y[frame.split.isin(['train','val'])]).all()
    return torch.as_tensor(xs.copy(),device=device),torch.as_tensor(y,device=device)


@torch.no_grad()
def infer(net,x,ids,batch=96):
    net.eval()
    return torch.cat([net(x.index_select(0,q).float()) for q in ids.split(batch)])


def main(seeds, data=None, root=CACHE):
    assert torch.cuda.is_available()
    d = panel() if data is None else data
    sig = fingerprint(d)
    xt,y = inputs(d,'cuda')
    tr,va,te = [torch.as_tensor(np.flatnonzero(k),device='cuda') for k in
                (d.split.eq('train'),d.split.eq('val'),d.split.ne('train'))]
    print('Training',len(tr),'validation',len(va),'all nontraining',len(te),sig,flush=True)
    for seed in seeds:
        prefix = root/f'deepallele_{seed}'
        if prefix.with_suffix('.npz').exists():
            with np.load(prefix.with_suffix('.npz')) as prev:
                assert str(prev['sig'])==sig
            continue
        torch.manual_seed(seed)
        net = network().cuda()
        opt_groups, schedule_groups = net.configure_optimizers()
        opt = opt_groups[0]
        scheduler = schedule_groups[0]['scheduler']
        assert schedule_groups[0]['interval']=='step'
        best = np.inf
        history = []
        start = time.perf_counter()
        for epoch in range(1,101):
            tick = time.perf_counter()
            net.train()
            perm = tr.index_select(0,torch.randperm(len(tr),device='cuda'))
            for batch in perm.split(32):
                opt.zero_grad(set_to_none=True)
                hat = net(xt.index_select(0,batch).float())
                loss = F.mse_loss(hat,y.index_select(0,batch))
                loss.backward()
                opt.step()
                scheduler.step()
            yh = infer(net,xt,va)
            val = F.mse_loss(yh,y.index_select(0,va)).item()
            if not np.isfinite(val):
                raise FloatingPointError('Nonfinite validation loss')
            if val<best:
                best = val
                saved = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                best_epoch = epoch
            history.append(val)
            print('seed',seed,'epoch',epoch,'val',round(val,6),'seconds',
                  round(time.perf_counter()-tick,2),flush=True)
            if epoch-best_epoch>=4:
                break
        net.load_state_dict(saved)
        yp = infer(net,xt,te).cpu().numpy()
        assert np.isfinite(yp).all()
        info = dict(commit=COMMIT,seed=seed,epochs=epoch,best_epoch=best_epoch,
                    parameters=sum(p.numel() for p in net.parameters()),validation_mse=history,
                    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    total_sec=time.perf_counter()-start)
        # The author's ratio head predicts log(1+ref) minus log(1+alt).
        # Reverse the sign to put both scores in alternate-to-reference order.
        prefix.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
        np.savez(prefix.with_suffix('.tmp.npz'),sig=sig,ratio=-yp[:,2],diff=yp[:,1]-yp[:,0])
        prefix.with_suffix('.tmp.npz').replace(prefix.with_suffix('.npz'))
        print('finished',seed,'best epoch',best_epoch,'parameters',info['parameters'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    main(parser.parse_args().seeds)
