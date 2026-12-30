"""Estimate an additive CTCF matrix from training counts by penalized likelihood.

The optional C accelerator evaluates exactly the same sums as the independent
Python scan. Only matrix fitting uses it. Compiled objects stay in a temporary
directory. The Python scan and paper renderer do not need a C toolchain.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from lazypass.affinity import count_gradient,encode
from lazypass.solver import beta_binomial_logpmf
from .inputs import CACHE,OUT,panel,fingerprint,count_inputs,matrices
from .fixed import cor


@lru_cache(maxsize=1)
def accelerator():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/'sums.so'
        compiler = os.environ.get('CC','cc')
        src = str(Path(__file__).with_name('derivative.c'))
        cmd = [compiler,'-std=c11','-O3','-shared','-fPIC',src,'-lm','-o',str(lib)]
        result = subprocess.run(cmd+['-fopenmp'],capture_output=True)
        if result.returncode:
            subprocess.run(cmd,check=True)
        fn = ctypes.CDLL(str(lib)).affinity_sums
        i8 = np.ctypeslib.ndpointer(dtype=np.int8,flags='C_CONTIGUOUS')
        f64 = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        fn.argtypes = [i8,i8,f64]+[ctypes.c_int]*6+[f64]
        fn.restype = None
        return fn


def sufficient(x,alt,matrix,p=255,radius=100):
    """Oriented sums over the two overlapping sets and the common flanks."""
    n,L = x.shape
    w = len(matrix)
    if matrix.shape!=(w,4) or not 0<w<=min(128,L) or not 0<=p<L or radius<0:
        raise ValueError('Invalid matrix, position or radius')
    if alt.shape!=(n,) or n*(4*w+1)*3>=2**31 or n*L>=2**31:
        raise ValueError('Invalid dimensions. Use smaller batches')
    if min(x.min(),alt.min())<0 or max(x.max(),alt.max())>3:
        raise ValueError('Only ACGT codes 0 through 3 are supported')
    # Radius zero means all and only starts whose span covers p.
    r = (w-1)/2 if radius==0 else radius
    if r<(w-1)/2:
        raise ValueError('Radius would exclude some overlapping starts')
    lo = max(0,int(np.ceil(p-r-(w-1)/2)))
    hi = min(int(np.floor(p+r-(w-1)/2))+1,L-w+1)
    out = np.zeros((n,3,4*w+1))
    accelerator()(np.ascontiguousarray(x,np.int8),np.ascontiguousarray(alt,np.int8),
                  np.ascontiguousarray(matrix,np.float64),n,L,w,p,lo,hi,out)
    return out


def contrast(theta,stats,cap=True):
    """Return log odds and derivatives with respect to response and matrix parameters."""
    scale,lb = theta[:2]
    b = np.exp(lb)
    r = stats[:,0]+stats[:,2]
    a = stats[:,1]+stats[:,2]
    rr,aa = r[:,0],a[:,0]
    v = np.log(b+aa)-np.log(b+rr)
    gr,ga = 1/(b+rr),1/(b+aa)
    grad = [v.copy(),b*(ga-gr)]
    if cap:
        u = np.exp(lb+theta[2])
        v -= np.log(u+aa)-np.log(u+rr)
        gu = u*(1/(u+rr)-1/(u+aa))
        grad = [v,grad[1]+gu,gu]
        ga -= 1/(u+aa)
        gr -= 1/(u+rr)
    gm = ga[:,None]*a[:,1:]-gr[:,None]*r[:,1:]
    return scale*v,np.column_stack([grad[0],scale*np.stack(grad[1:],axis=1),scale*gm])


def objective(theta,prior,penalty,x,alt,cr,ca,rho,radius=100,cap=True,p=255):
    k = 3 if cap else 2
    delta = theta[k:].reshape(prior.shape)
    delta = delta-delta.mean(axis=1,keepdims=True)
    z,j = contrast(theta,sufficient(x,alt,prior+delta,p,radius),cap)
    q = z.clip(-12.,12.)
    nll = -beta_binomial_logpmf(ca,ca+cr,expit(q),rho).sum()
    g = count_gradient(q,cr,ca,rho)*(np.abs(z)<12.)
    grad = -g@j
    dm = grad[k:].reshape(prior.shape)
    dm -= dm.mean(axis=1,keepdims=True)
    dm += penalty*delta
    return nll+.5*penalty*np.sum(delta*delta),grad


def optimize(prior,penalty,x,alt,cr,ca,rho,radius,cap,init):
    k = 3 if cap else 2
    limits = [(.001,5.),(-40.,3.)]+([(.05,50.)] if cap else [])+[(None,None)]*prior.size
    res = minimize(objective,init,jac=True,method='L-BFGS-B',bounds=limits,
                   args=(prior,penalty,x,alt,cr,ca,rho,radius,cap),
                   options={'maxiter':350,'ftol':1e-12,'gtol':1e-6,'maxcor':35,'maxls':40})
    if not res.success:
        raise RuntimeError(res.message)
    delta = res.x[k:].reshape(prior.shape)
    delta -= delta.mean(axis=1,keepdims=True)
    return res.x,res.nit,float(res.fun)


def experiment(key='H11',radius=100,cap=True,penalties=(100.,10.,1.)):
    d = panel()
    sig = fingerprint(d)
    prior = matrices()[key]
    x,alt = encode(d.seq_ref.tolist()),encode(d.alt.tolist()).ravel()
    tr,va = [d.split.eq(k).to_numpy() for k in ('train','val')]
    cr,ca,rho,y,w = count_inputs(d)
    label = f"{key}_{radius}_"+("cap" if cap else "base")
    h = json.loads((OUT/'motif_fits.json').read_text())[label]
    init = np.r_[h,np.zeros(prior.size)]
    trainx,trainalt = x[tr],alt[tr]
    for penalty in penalties:
        name = f'{label}_{penalty:g}'
        dest = CACHE/f'adapt_{name}.npz'
        if dest.exists():
            with np.load(dest) as t:
                assert str(t['sig'])==sig
                init = t['theta']
            continue
        start = time.perf_counter()
        init,it,ll = optimize(prior,penalty,trainx,trainalt,cr[tr],ca[tr],rho,radius,cap,init)
        mat = prior+init[len(h):].reshape(prior.shape)
        s = sufficient(x,alt,mat,255,radius)
        z = contrast(init,s,cap)[0]
        loss = -beta_binomial_logpmf(ca[va],cr[va]+ca[va],expit(z[va]),rho).mean()
        r = cor(z[va],y[va],w[va])
        print(name,'validation',round(r,6),round(loss,6),init[:len(h)],it,
              'steps',round(time.perf_counter()-start,2),'s',flush=True)
        np.savez(dest,theta=init,matrix=mat,z=z,mass=s[:,:,0],iterations=it,
                 penalty=penalty,sig=sig,model=name,val_r=r,val_nll=loss,train_cost=ll)


if __name__=='__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--motif',default='H11',choices=['H11','MC','J15','J19'])
    ap.add_argument('--radius',type=int,default=100)
    ap.add_argument('--no-ceiling',action='store_true')
    args = ap.parse_args()
    experiment(args.motif,args.radius,not args.no_ceiling)
