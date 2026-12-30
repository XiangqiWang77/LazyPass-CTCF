"""Algebraic checks against independent enumeration and direct linear solves."""
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit, logsumexp
from scipy.stats import betabinom

from lazypass.affinity import (alignments, count_gradient, dense_log_affinity, encode,
                               response, site_scores)
from scripts.ctcf.decay import evaluate, placements, scan
from lazypass.solver import beta_binomial_depth_weights,smoothed_log_ratio,LazyPassModel
from lazypass.constants import RC_SNV_IDX
from scripts.ctcf.probes import canonical,flip,heads,intercept_ridge,score


def literal(seq,matrix,p,theta=None,radius=None):
    w = len(matrix)
    weights = []
    for t in range(len(seq)-w+1):
        d = abs(t+(w-1)/2-p)
        if theta is None and not ((radius is None and t<=p<t+w) or
                                  (radius is not None and d<=radius)):
            continue
        fragment = seq[t:t+w]
        for strand in (fragment,3-fragment[::-1]):
            u = sum(matrix[j,b] for j,b in enumerate(strand))
            if theta is None:
                weights.append(u)
            else:
                lb,tau,lt,ll = theta
                weights.append(np.exp(-d/np.exp(ll))*expit((u-tau)/np.exp(lt)))
    return logsumexp(weights) if theta is None else np.log(np.exp(lb)+sum(weights))


@pytest.mark.parametrize('L,width',[(11,1),(9,4),(12,5),(16,16),(26,7)])
def test_enumerated_scan_and_reversal(L,width):
    rng = np.random.default_rng(9+L)
    seq = rng.integers(4,size=L)
    m = rng.normal(size=(width,4))
    theta = [-2.,-.1,.3,2.]
    z,v,f = scan(seq,m,theta,True)
    np.testing.assert_allclose(z,scan(3-seq[::-1],m,theta)[::-1,::-1],atol=1e-12)
    np.testing.assert_array_equal(z[np.arange(L),seq],0)
    for radius in [None,(width-1)/2,(width-1)/2+2,L+5]:
        a = dense_log_affinity(seq,m,radius)
        for p in range(L):
            base = literal(seq,m,p,theta)
            for b in range(4):
                other = seq.copy()
                other[p] = b
                ref = literal(other,m,p,radius=radius)
                assert abs(a[p,b]-ref)<1e-11
                if radius is None:
                    assert abs(z[p,b]-(literal(other,m,p,theta)-base))<1e-11
                    rev = scan(other,m,theta)
                    np.testing.assert_allclose(z[p,b]+rev[p],z[p],atol=1e-11)
                    terms = placements(seq[None],np.array([b]),m,p)
                    q,_,(r,alt,fl) = evaluate(theta,terms)
                    np.testing.assert_allclose([q[0],r[0],alt[0],fl[0]],
                                               [z[p,b],v[p,seq[p]],v[p,b],f[p]],atol=1e-11)


def test_count_score_and_jacobians():
    rng = np.random.default_rng(1718)
    x = rng.integers(4,size=(31,40))
    m = -rng.uniform(size=(6,4))
    ca,cr = rng.integers(100,size=(2,len(x)))
    ca[0] = cr[1] = 0
    rho = .056
    terms = placements(x,(x[:,19]+1)%4,m,19)
    theta = np.array([-2.,-3.,.2,2.])
    for use in [False,True]:
        def fn(t):
            return evaluate(t,terms,flanks=use)[0]
        z,j,(r,a,f) = evaluate(theta,terms,flanks=use,gradient=True)
        np.testing.assert_allclose(j,approx_derivative(fn,theta),atol=3e-9)
        def ll(t):
            p = expit(fn(t))
            scale = (1.-rho)/rho
            return betabinom.logpmf(ca,ca+cr,p*scale,(1.-p)*scale).sum()
        np.testing.assert_allclose(j.T@count_gradient(z,cr,ca,rho),
                                   approx_derivative(ll,theta),atol=3e-7)
        for capped in (False,True):
            k = np.array([.3,-.6,2.])[:2+int(capped)]
            fun = lambda t:response(t,np.log(r),np.log(a),capped)
            np.testing.assert_allclose(fun(k)[1],approx_derivative(lambda t:fun(t)[0],k),atol=3e-9)


def test_dilution_bounds_and_interchanged_flanks():
    rng = np.random.default_rng(999)
    seq = rng.integers(4,size=(90,61))
    mat = rng.normal(size=(7,4))
    theta = np.array([-1.,.7,-.4,2.])
    terms = placements(seq,(seq[:,30]+1)%4,mat,30)
    z,_,(r,a,f) = evaluate(theta,terms)
    empty = evaluate(theta,terms,False)[0]
    np.testing.assert_array_equal(np.sign(z),np.sign(empty))
    lo,hi = np.sort(np.array([a,r]),axis=0)+np.exp(theta[0])
    assert (abs(z)>=abs(empty)*lo/(lo+f)-1e-12).all()
    assert (abs(z)<=abs(empty)*hi/(hi+f)+1e-12).all()


def test_shared_slope_with_free_class_intercepts():
    rng = np.random.default_rng(678)
    n,d = 48,9
    x = rng.normal(size=(n,d))
    s = np.arange(n)%6
    ca,cr = rng.integers(30,size=(2,n))
    rho = .045
    y = smoothed_log_ratio(cr,ca)
    w = beta_binomial_depth_weights(cr,ca,rho)
    grid = np.logspace(-2,3,7)
    bhat,b0,lam,crit = intercept_ridge(x,s,y,w,cr,ca,rho,grid)
    A = np.c_[x,np.eye(6)[s]]
    def direct(l,which):
        a = A[which]
        v = a.T*w[which]
        penalty = np.diag([l]*d+[0.]*6)
        return np.linalg.solve(v@a+penalty,v@y[which])
    np.testing.assert_allclose(np.r_[bhat,b0],direct(lam,np.arange(n)),atol=1e-11)
    for i,l in enumerate(grid):
        eta = [A[j]@direct(l,np.arange(n)!=j) for j in range(n)]
        p = expit(np.clip(eta,-8,8))
        m = (1.-rho)/rho
        assert abs(betabinom.logpmf(ca,ca+cr,m*p,m*(1-p)).mean()+crit[i])<1e-10


def test_six_head_fit_equals_strand_augmented_fit():
    rng = np.random.default_rng(5)
    s = np.tile(np.arange(12),26)
    z = rng.normal(size=(len(s),14))
    ca,cr = rng.integers(1,50,size=(2,len(s)))
    rho = .04
    x,c = canonical(z,s,7)
    par = heads(x,c,np.ones(len(s),bool),cr,ca,rho)
    ctrl = LazyPassModel(decoupling='rc_coupled',rho=rho)
    ctrl.fit(z,s,c_ref=cr,c_alt=ca,Z_rc=flip(z,7))
    np.testing.assert_allclose(score(x,c,par),ctrl.predict(z,s,Z_rc=flip(z,7)),atol=1e-9)
    z2,c2 = canonical(flip(z,7),RC_SNV_IDX[s],7)
    np.testing.assert_allclose(score(x,c,par),score(z2,c2,par),atol=1e-12)


def test_invalid_input():
    for seqs in [['ACGTN'],['A','AC'],[]]:
        with pytest.raises(ValueError):
            encode(seqs)
    with pytest.raises(ValueError):
        scan(np.arange(4),np.zeros((6,4)),[-1,0,1,1])
