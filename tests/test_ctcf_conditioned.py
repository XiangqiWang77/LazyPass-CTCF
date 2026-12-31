"""Independent checks for the CTCF-conditioned linear predictor."""
import json

import numpy as np
import pytest

from lazypass.constants import SNV_CLASSES, revcomp
from lazypass.context import (BASES, CTContext, FILE, PROFILES, THRESHOLDS, SCALES,
                              changes, codes, all_runs, log_mass, map_terms, window_state)
from lazypass.readout import flip_features, summarize
from scripts.readout import score
from scripts.readout.context_fit import design, fit_one


def run(s,i):
    a,b=i,i
    while a>0 and s[a-1]==s[i]:
        a-=1
    while b+1<len(s) and s[b+1]==s[i]:
        b+=1
    return b-a+1


def brute(s,i,matrix,radius):
    k=len(matrix)
    amount=0.
    for j in range(len(s)-k+1):
        if abs(j+(k-1)/2-i)<=radius:
            for part in (s[j:j+k],revcomp(s[j:j+k])):
                amount+=np.exp(sum(matrix[r,BASES.index(b)] for r,b in enumerate(part)))
    return np.log(amount)


@pytest.mark.parametrize('profile',PROFILES)
def test_log_mass_matches_literal_rescans(profile):
    m=CTContext.load().matrices[profile]
    rng=np.random.default_rng(78)
    s=''.join(rng.choice(list(BASES),241))
    for radius in [(len(m)-1)/2,100]:
        f=log_mass(codes(s),m,radius)
        for i in [0,1,18,92,119,175,230,240]:
            for a,b in enumerate(BASES):
                v=brute(s[:i]+b+s[i+1:],i,m,radius)
                np.testing.assert_allclose(f[i,a],v,rtol=0,atol=2e-13)


@pytest.mark.parametrize('s',['A','CC','TCCTCCCCCCACG','CAAAATGGGGCT','A'*25+'C'+'A'*47])
def test_interrupted_tract_and_both_boundaries(s):
    direct=[[run(s[:i]+b+s[i+1:],i) for b in BASES] for i in range(len(s))]
    np.testing.assert_array_equal(all_runs(codes(s)),direct)


def test_class_and_strand_invariance():
    for j,c in enumerate(SNV_CLASSES):
        assert changes(BASES.index(c[0]),BASES.index(c[2]))==min(j,11-j)
    rng=np.random.default_rng(201)
    h=summarize(rng.normal(size=(510,512)))
    s=''.join(rng.choice(list(BASES),510))
    head=CTContext.load()
    a=head.scan(s,h)
    b=head.scan(revcomp(s),flip_features(h[::-1]))
    np.testing.assert_allclose(a,b[::-1,::-1],rtol=0,atol=1e-11)
    np.testing.assert_array_equal(a[np.arange(len(s)),codes(s)],0.)
    h[:,:512]+=1.
    np.testing.assert_array_equal(head.scan(s,h),a)


def test_single_site_rebuilt_from_matrices_and_runs():
    head=CTContext.load()
    rng=np.random.default_rng(129)
    h=rng.standard_normal((144,1024))
    s=''.join(rng.choice(list(BASES),144))
    s=s[:60]+'G'*8+'T'+'G'*5+s[74:]
    p=head.scan(s,h)
    for i,b in [(0,'A'),(1,'C'),(68,'G'),(69,'C'),(143,'T')]:
        if s[i]==b:
            continue
        alt=s[:i]+b+s[i+1:]
        v=[]
        for key in PROFILES:
            u,a=[brute(x,i,head.matrices[key],100) for x in (s,alt)]
            for t in THRESHOLDS[key]:
                v.append(np.log1p(np.exp((a-t)/SCALES[key]))-np.log1p(np.exp((u-t)/SCALES[key])))
        m=(v[0]-v[2]+v[3]-v[5])/4
        t=max(0.,min(1.,(run(alt,i)-2.)/8.))
        for x in (alt,s):
            f=[min(max(run(x,i)-k,0),3) for k in (2,5,8,11)]
            v.extend(f)
            v.extend(f if x[i] in 'GC' else [0]*4)
        z=(h[i,512:768]+h[i,768:][::-1])/2-head.center
        basis=np.r_[(np.array(v)-head.mean)/head.scale,m*z,t*z]
        c=SNV_CLASSES.index(s[i]+'>'+b)
        np.testing.assert_allclose(p[i,BASES.index(b)],head.bias[min(c,11-c)]+np.dot(basis,head.weight),
                                   atol=1e-10)


def test_one_ridge_matches_explicit_six_offset_fit():
    rng=np.random.default_rng(331)
    c=np.arange(168)%6
    x=design('context',rng.normal(size=(168,22)),rng.normal(size=(168,11)),rng.normal(size=(168,2)))
    w,y=rng.uniform(.5,5,168),rng.normal(size=168)
    train=np.arange(len(y))<120
    r,b,p,loss,_=fit_one(x,y,w,c,train,~train,penalties=np.array([.1,1.,10.]))
    a=np.column_stack([np.eye(6)[c],x])
    R=np.diag(np.r_[np.zeros(6),np.ones(x.shape[1])])
    opt=np.linalg.lstsq(np.vstack([a[train]*np.sqrt(w[train,None]),R*np.sqrt(p)]),
                np.r_[y[train]*np.sqrt(w[train]),np.zeros(a.shape[1])],rcond=None)[0]
    np.testing.assert_allclose(opt,np.r_[b,r],atol=1e-11)
    np.testing.assert_allclose(np.average((a[~train] @ opt-y[~train])**2,weights=w[~train]),loss.min())


def test_feature_replay_and_cli(tmp_path):
    rng=np.random.default_rng(234)
    s=''.join(rng.choice(list(BASES),846))
    # Include a long run spanning the retained boundary of a tile.
    s=s[:366]+'A'*30+s[396:]
    h=rng.normal(size=(len(s),1024)).astype(np.float32)
    head=CTContext.load()
    expected=np.vstack([head.scan(s[k:k+510],h[k:k+510])[a-k:b-k] for k,a,b in score.tiles(len(s))])
    np.testing.assert_allclose(score.scores(s,h,context=True),expected,atol=1e-11)
    f,g,o=tmp_path/'s.fa',tmp_path/'h.npy',tmp_path/'z.tsv'
    f.write_text('>test\n'+s+'\n')
    np.save(g,h)
    score.main(['--fasta',str(f),'--features',str(g),'--context','--out',str(o)])
    values=o.read_text().splitlines()[1:]
    assert len(values)==3*len(s)
    np.testing.assert_allclose([float(v.split()[-1]) for v in values],
        expected[np.arange(4)!=codes(s)[:,None]],rtol=1e-8,atol=1e-10)


def test_checks_and_model_roundtrip(tmp_path):
    src=json.loads(FILE.read_text())
    a=CTContext.load()
    file=tmp_path/'coeff.json'
    a.export(file,src['rho'],src['penalty'])
    assert json.loads(file.read_text())==src
    src['scale'][0]=0.
    file.write_text(json.dumps(src))
    with pytest.raises(ValueError):
        CTContext.load(file)
    with pytest.raises(ValueError):
        window_state(np.full((22,1024),np.inf))
    with pytest.raises(ValueError):
        map_terms('C'*18,a.matrices)
    with pytest.raises(ValueError):
        a.scan('ACGT',np.zeros((3,1024)))
    with pytest.raises(ValueError):
        codes('N')


def test_tiled_annotations_match_separate_rescans():
    from lazypass import PROJECT_ROOT
    z=json.loads((PROJECT_ROOT/'results_summary'/'ctcf'/'motif_fits.json').read_text())
    scale,floor,gap=z['H11_100_cap']
    def predict(x):
        return scale*np.log((1+np.exp(x-floor))/(1+np.exp(x-floor-gap)))
    rng=np.random.default_rng(777)
    h11=CTContext.load().matrices['H11']
    s=''.join(rng.choice(list(BASES),989))
    site=''.join(BASES[j] for j in h11.argmax(axis=1))
    s=s[:374]+site+s[374+len(site):]
    s=s[:597]+'TTTTGTTT'+s[605:]
    score_h11,runs=score.annotations(s)
    assert score_h11.shape==runs.shape==(len(s),4)
    for k,a,b in score.tiles(len(s)):
        wt=s[k:k+510]
        for i in (a,(a+b)//2,b-1,601):
            if not a<=i<b:
                continue
            p=i-k
            ref=predict(brute(wt,p,h11,100))
            for j, base in enumerate(BASES):
                alt=wt[:p]+base+wt[p+1:]
                assert runs[i,j]==run(alt,p)
                np.testing.assert_allclose(score_h11[i,j],predict(brute(alt,p,h11,100))-ref,
                                           rtol=0,atol=2e-12)
    with pytest.raises(ValueError):
        score.annotations('G'*18)


def test_annotations_only_append_columns(tmp_path):
    ori,ann=tmp_path/'basic.tsv',tmp_path/'annotation.tsv'
    score.main(['--synthetic','--context','--out',str(ori)])
    score.main(['--synthetic','--context','--annotate','--out',str(ann)])
    fields=[s.split('\t') for s in ann.read_text().splitlines()]
    assert fields[0][4:]==['h11_change','ref_run','alt_run']
    assert len(fields)==1531 and all(len(t)==7 for t in fields)
    assert ['\t'.join(t[:4]) for t in fields]==ori.read_text().splitlines()


def test_nonlinear_comparator_gets_identical_design():
    from scripts.readout.context_head import matrix
    from lazypass.context import changes
    rng = np.random.default_rng(697)
    state = rng.normal(size=(52,256))
    terms = rng.normal(size=(52,22))
    gates = rng.normal(size=(52,2))
    group = changes(rng.integers(4,size=52),rng.integers(4,size=52))
    head = CTContext.load()
    h = dict(terms=terms,x=state,gates=gates,group=group)
    z = matrix(h,(head.mean,head.scale,head.center))
    assert z.shape == (52,540)
    np.testing.assert_allclose(z @ np.r_[head.bias,head.weight],
                               head.evaluate(state,terms,gates,group),rtol=1e-12,atol=2e-10)


@pytest.mark.parametrize('mode',['original','standardized'])
def test_head_scaling_uses_only_training_rows(mode):
    from scripts.readout.context_head import rescale
    rng = np.random.default_rng(1294)
    z = np.column_stack([np.eye(6)[rng.integers(6,size=124)],rng.normal(size=(124,534))])
    tr = np.arange(len(z))<113
    z[:,70] = 0
    center,scale = rescale(z,tr,mode)
    altered = z.copy()
    altered[~tr] = rng.normal(size=(11,540))*1e6
    np.testing.assert_array_equal(rescale(altered,tr,mode),(center,scale))
    x = (z-center)/scale
    np.testing.assert_array_equal(x[:,:6],z[:,:6])
    assert scale[70]==1 and np.isfinite(x).all()
    if mode=='original':
        np.testing.assert_array_equal(x,z)
    else:
        np.testing.assert_allclose(x[tr,6:].mean(axis=0),0.,atol=2e-14)
        np.testing.assert_allclose(x[tr,71:].std(axis=0),1.,atol=1e-14)


def test_overlapping_windows_preserve_motif_and_run_scores():
    """Hold encoder states fixed and compare all positions, including a run spanning the overlap."""
    rng = np.random.default_rng(6104)
    seq = ''.join(rng.choice(list('ACGT'),1551))
    seq = seq[:209]+'C'*519+seq[728:]
    features = summarize(rng.standard_normal((len(seq),512)))
    tiled = score.scores(seq,features,context=True)
    whole = CTContext.load().scan(seq,features)
    np.testing.assert_allclose(tiled,whole,atol=3e-12,rtol=1e-12)
