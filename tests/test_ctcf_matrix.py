"""Count-likelihood optimization and exact dense scoring checks, no research data."""
import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import betabinom
from scipy.optimize._numdiff import approx_derivative

from scripts.ctcf.refit import objective,sufficient,contrast
from lazypass.neighborhood import BANDS,scan,shift,components
from lazypass.affinity import alignments,summarize_sites


@pytest.mark.parametrize('cap',[True,False])
def test_counts_against_direct_likelihood(cap):
    rng = np.random.default_rng(106)
    seq = rng.integers(4,size=(9,25))
    alt = (seq[:,12]+1)%4
    m = -rng.uniform(size=(5,4))
    cr,ca = rng.integers(0,50,size=(2,9))
    theta = np.r_[[.4,-3.,2.][:2+int(cap)],rng.normal(scale=.1,size=m.size)]
    def exact(v):
        offset = int(cap)+2
        d = v[offset:].reshape(m.shape)
        d = d-d.mean(axis=1,keepdims=True)
        xp = seq.copy()
        xp[:,12] = alt
        ls = []
        for x in [seq,xp]:
            u = alignments(x,m+d)
            a = np.exp(u).sum((1,2))
            w = v[0]*np.log(a+np.exp(v[1]))
            if cap:
                w -= v[0]*np.log(a+np.exp(v[1]+v[2]))
            ls.append(w)
        q = expit(ls[1]-ls[0])
        return -betabinom.logpmf(ca,cr+ca,19*q,19*(1-q)).sum()+.5*3*np.sum(d*d)
    nll,g = objective(theta,m,3.,seq,alt,cr,ca,.05,100,cap,12)
    assert abs(nll-exact(theta))<1e-10
    np.testing.assert_allclose(g,approx_derivative(exact,theta),atol=1e-7,rtol=1e-6)


@pytest.mark.parametrize('w',[5,6,15,18,19])
def test_dense_radii_and_native_stats(w):
    rng = np.random.default_rng(w)
    L = 430
    seq = rng.integers(4,size=L)
    m = -rng.uniform(size=(w,4))
    theta = np.array([.7,-9.,6.,.3,.1,1.,.1])
    dense,v,f = scan(seq,m,theta,True,True)
    np.testing.assert_allclose(dense,scan(3-seq[::-1],m,theta,True)[::-1,::-1],atol=1e-11)
    for p in [0,14,25,50,100,215,403,429]:
        d = abs(np.arange(L-w+1)+(w-1)/2-p)
        c = np.repeat(seq[None],4,axis=0)
        raw = sufficient(c,np.arange(4),m,p,100)
        c[:,p] = np.arange(4)
        assert np.allclose(raw[:,0,0],v[p,seq[p]])
        np.testing.assert_allclose(raw[:,1,0],v[p],atol=1e-10)
        np.testing.assert_allclose(raw[:,2,0],f[p,2],atol=1e-10)
        z = np.exp(alignments(c,m))
        no = d>(w-1)/2
        for j,radius in enumerate(BANDS):
            assert np.max(abs(z[:,no&(d<=radius)].sum((1,2))-f[p,j]))<1e-11
        num = np.exp(theta[1])+v[p]+f[p]@theta[3:]
        den = np.exp(theta[1]+theta[2])+v[p]+f[p]@theta[3:]
        score = theta[0]*np.log(num/den)
        np.testing.assert_allclose(dense[p],score-score[seq[p]],atol=1e-11)
        assert dense[p,seq[p]]==0.
        for b in range(4):
            np.testing.assert_allclose(dense[p,b]+scan(c[b],m,theta,True)[p],dense[p],atol=1e-11)


def test_monotone_kernel_jacobian_and_bound():
    rng = np.random.default_rng(440)
    x = rng.integers(4,size=(110,280))
    a = (x[:,149]+1)%4
    m = -rng.uniform(size=(19,4))
    r,v,f = components(summarize_sites(x,a,m,149))
    t = np.array([.8,-10.,4.,.3,.1,.4,.1])
    z,j = shift(t,r,v,f,True,True)
    np.testing.assert_allclose(j,approx_derivative(lambda b:shift(b,r,v,f,True),t),atol=2e-9)
    assert np.all(abs(z)<=t[0]*t[2])
    assert np.all(abs(z)<=abs(shift(t,r,v,f*0,True))+1e-12)
    q = np.minimum(r,v)
    h = np.maximum(r,v)
    b,u = np.exp(t[1]),np.exp(t[1]+t[2])
    def ratio(p):
        return (b+p)*(u+p)/((b+p+f@t[3:])*(u+p+f@t[3:]))
    raw = abs(shift(t,r,v,f*0,True))
    assert (abs(z)>=raw*ratio(q)-1e-12).all()
    assert (abs(z)<=raw*ratio(h)+1e-12).all()
