"""Independent checks for the CTCF reference-only ridge model."""
from __future__ import annotations

import csv
import json
import numpy as np
import pandas as pd
import pytest

from lazypass.constants import SNV_CLASSES, RC_SNV_IDX, revcomp, BASES
from lazypass.readout import (WEIGHTS, Readout, targets, canonical, expand, flip_features,
                               predict_path, ridge_path, scatter, summarize)
from scripts.readout import score, verify
from scripts.readout.budget import Ordered, replay
from scripts.readout.controls import length
from scripts.readout.extract import inputs
from scripts.readout.tables import main as tables


@pytest.mark.parametrize('mode',['separate','reference','offset','pooled'])
@pytest.mark.parametrize('nclass,width',[(12,4),(6,19)])
def test_penalty_path_matches_augmented_least_squares(mode,nclass,width):
    rng = np.random.default_rng(72)
    c = np.tile(np.arange(nclass),7)
    x = rng.normal(size=(len(c),width))
    x[:,1] = x[:,0]
    x[:,2] = 2
    w = rng.uniform(.2,15,len(c))
    y = rng.normal(size=len(c))
    key = {'pooled':np.zeros_like(c),'offset':np.zeros_like(c),
           'separate':c,'reference':c//3}[mode]
    lam = [.1,1.,32.]
    beta,off = ridge_path(x,c,y,w,lam,mode)
    scores = predict_path(x,c,beta,off)
    for j,k in enumerate(lam):
        for group in np.unique(key):
            mask = key==group
            codes = c[mask] if mode!='pooled' else np.zeros(mask.sum())
            z = np.eye(len(np.unique(codes)))[np.unique(codes,return_inverse=True)[1]]
            d = np.column_stack([x[mask],z])
            penalty = np.eye(width,d.shape[1])*np.sqrt(k)
            augmented = np.vstack([d*np.sqrt(w[mask,None]),penalty])
            rhs = np.r_[y[mask]*np.sqrt(w[mask]),np.zeros(width)]
            solution = np.linalg.lstsq(augmented,rhs,rcond=None)[0]
            np.testing.assert_allclose(scores[mask,j],d @ solution,atol=1e-10)
            np.testing.assert_allclose(beta[c[mask][0],:,j],solution[:width],atol=1e-10)


def test_weighted_residuals_and_free_intercepts():
    rng = np.random.default_rng(5)
    c = np.arange(120)%6
    x = rng.normal(size=(120,9))
    y = rng.normal(size=len(x))
    weights = np.arange(len(x))+1.
    a,b = ridge_path(x,c,y,weights,1.,'reference')
    p = predict_path(x,c,a,b).ravel()
    np.testing.assert_allclose(np.bincount(c,weights=weights*(p-y)),0,atol=1e-10)
    for i in range(6):
        np.testing.assert_array_equal(a[i],a[3*(i//3)])
    rescaled = ridge_path(x,c,y+c,weights*9,9.,'reference')
    np.testing.assert_allclose(a,rescaled[0],atol=1e-10)
    np.testing.assert_allclose(b.ravel()+np.arange(6),rescaled[1].ravel(),atol=1e-10)


def test_read_target_sign_boundaries_and_shrinkage():
    a,b = np.array([0,6,10,10,1000000]),np.array([12,6,0,3,0])
    y,w = targets(b,a,.1)
    np.testing.assert_allclose(y,-targets(a,b,.1)[0])
    np.testing.assert_allclose(w,(a+b)/(1+.1*(a+b-1)))
    assert y[1]==0 and y[0]<-2 and y[2]>2 and 9.999<w[-1]<10
    np.testing.assert_array_equal(targets(b,a,0)[1],a+b)
    np.testing.assert_allclose(targets(b,a,1)[1],1.)
    for r,q,t in [([0],[0],.1),([1],[1],np.nan),([0],[1],-1),([1],[-1],.2),
                  ([1,2],[1],.1),([np.inf],[1],.1)]:
        with pytest.raises(ValueError):
            targets(r,q,t)


def test_invalid_ridge_inputs():
    x = np.eye(6)
    c = np.arange(6)
    y = np.ones(6)
    for classes,weights,grid,mode in [(c*0,y,[1],'offset'),(c,y,[0],'pooled'),
            (c,y,[np.nan],'reference'),(c,y,[],'offset'),(c+.5,y,[1],'pooled'),
            (c,y,[1],'unknown'),(c,y*0,[3],'offset')]:
        with pytest.raises(ValueError):
            ridge_path(x,classes,y,weights,grid,mode)


def test_rc_tying_keeps_both_feature_halves_and_class_identity():
    rng = np.random.default_rng(211)
    x = rng.normal(size=(12,8))
    c = np.arange(12)
    pair,types = canonical(x,c,width=4)
    np.testing.assert_array_equal(types,np.minimum(c,RC_SNV_IDX))
    w = rng.normal(size=(6,8))
    b = rng.normal(size=6)
    head = Readout(*expand(w,b,width=4))
    np.testing.assert_allclose(head.predict(x,c),predict_path(pair,types,w,b))
    np.testing.assert_allclose(head.predict(x,c),head.predict(flip_features(x,4),RC_SNV_IDX))
    np.testing.assert_array_equal(flip_features(np.arange(8),4),[3,2,1,0,7,6,5,4])
    for invalid in [-1,12,.5]:
        with pytest.raises(ValueError):
            canonical(x,np.full(len(c),invalid),4)


@pytest.mark.parametrize('radius',[0,1,5,100])
def test_clipped_means_are_position_and_strand_consistent(radius):
    h = np.random.default_rng(63).normal(size=(2,19,8))
    z = summarize(h,radius)
    want = np.stack([h[:,max(i-radius,0):i+radius+1,:].mean(1) for i in range(19)],axis=1)
    np.testing.assert_allclose(z,np.concatenate([h,want],axis=2),atol=1e-14)
    np.testing.assert_allclose(summarize(h[:,::-1,::-1],radius),
                               flip_features(z[:,::-1],width=8),atol=1e-14)


def test_dense_table_indices_are_directed():
    points = np.arange(48).reshape(4,12)+1
    matrix = scatter(points,'acgt')
    for i,a in enumerate(BASES):
        for j,b in enumerate(BASES):
            expected = 0 if a==b else points[i,SNV_CLASSES.index(a+'>'+b)]
            assert matrix[i,j]==expected
    with pytest.raises(ValueError):
        scatter(points,'ACGN')


def test_released_model_and_data_verifier(capsys):
    verify.main()
    assert 'All readout checks passed' in capsys.readouterr().out
    head = Readout.load()
    seq = 'TATGGCTC'
    x = np.random.default_rng(50).normal(size=(len(seq),1024))
    z = head.scan(revcomp(seq),flip_features(x[::-1]))
    np.testing.assert_allclose(z[::-1,::-1],head.scan(seq,x),atol=1e-11)


def test_bad_file_or_features(tmp_path):
    path = tmp_path/'test.json'
    obj = json.loads(WEIGHTS.read_text())
    for key,value in [('layer',8),('substitutions',[]),('weights',[[0.]]*12),
                      ('bias',[0.]),('bias',[np.inf]*12)]:
        path.write_text(json.dumps({**obj,key:value}))
        with pytest.raises(ValueError):
            Readout.load(path)
    with pytest.raises(ValueError):
        Readout.load().scan('AC',np.zeros((1,1024)))


@pytest.mark.parametrize('n',[510,511,642,766,767,1020,2617])
def test_tile_coverage_and_nearest_center(n):
    windows = score.tiles(n)
    assignment = np.full(n,-1)
    for start,a,b in windows:
        assert 0<=start<=a<b<=start+510<=n and (assignment[a:b]==-1).all()
        assignment[a:b] = start
    pos = np.arange(n)
    assert (assignment>=0).all()
    nearest = np.min([abs(pos-start-254.5) for start,_,_ in windows],axis=0)
    np.testing.assert_array_equal(abs(pos-assignment-254.5),nearest)
    # Interior positions retain at least 127 flanking bases in their assigned tile.
    offset = (pos-assignment)[127:-127]
    assert np.all((offset>=127)&(offset<=382))


def test_fasta_format_and_tsv_agree_with_direct_scores(tmp_path):
    source = tmp_path/'ref.fa'
    matrix = tmp_path/'x.npy'
    result = tmp_path/'scores.tsv'
    source.write_text('>ref\nacg\nttg\n')
    x = np.random.default_rng(12).normal(size=(6,1024))
    np.save(matrix,x)
    args = ['--fasta',str(source),'--features',str(matrix),'--out',str(result)]
    score.main(args)
    with result.open() as f:
        records = list(csv.DictReader(f,delimiter='\t'))
    assert len(records)==18
    seq = score.sequence(source)
    z = Readout.load().scan(seq,x)
    for r in records:
        i = int(r['position'])-1
        assert r['ref']==seq[i] and r['ref']!=r['alt']
        assert float(r['log_alt_over_ref'])==pytest.approx(z[i,BASES.index(r['alt'])])
    with pytest.raises(SystemExit):
        score.main(args)
    for content in ('', 'ACG', '>a\nACNG', '>a\nAC\n>b\nTT'):
        source.write_text(content)
        with pytest.raises(ValueError):
            score.sequence(source)
    with pytest.raises(ValueError):
        score.tiles(509)


def test_feature_extractor_alleles_and_run_boundaries():
    seq = 'A'*252+'CCCTCC'+'A'*252
    d = pd.DataFrame(dict(ref=['T'],alt=['C'],seq_ref=[seq]))
    assert inputs(d,'ref')==[seq]
    assert inputs(d,'alt')[0][252:258]=='CCCCCC'
    assert length(seq,'C')==6 and length(seq,'T')==1
    assert length('A'*510,'A')==510
    with pytest.raises(ValueError):
        inputs(d.assign(ref='G'),'ref')


def test_equal_cost_review_handles_ties_and_repeated_blocks():
    n = 200
    copies = np.ones(n,dtype=int)
    copies[0],copies[-1] = 2,0
    scores = {'tied':Ordered(np.arange(n)), 'motif':Ordered(np.roll(np.arange(n),1)),
              'tract':Ordered(np.zeros(n))}
    positive = np.arange(n)<3
    k,hits = replay(scores,copies,positive,np.arange(n)==0)
    assert k==4 and hits['union']==(4,2)
    assert hits['tract'][0]==pytest.approx(4*4/n)
    assert hits['motif_run'][0]==pytest.approx(2+2*2/(n-2))
    np.testing.assert_array_equal(scores['tract'].take(copies,3,strict=True)[:4],[2,1,0,0])


def test_table_generation_without_caches(monkeypatch,tmp_path):
    monkeypatch.setattr('scripts.readout.tables.DEST',tmp_path)
    tables()
    assert len(list(tmp_path.glob('*.tex')))>=21
    for name in ('accuracy','biology','iterations','priority','yield'):
        text = (tmp_path/(name+'.tex')).read_text()
        assert r'\keyvalue{' in text and 'nan' not in text.lower()


def test_intercept_only_alternate_choice_fixes_pairwise_gaps():
    from scripts.readout.alternatives import other_scores
    rng = np.random.default_rng(18)
    features = rng.normal(size=(240,5))
    classes = np.arange(240)%12
    bias = rng.normal(size=12)
    shared = np.repeat(rng.normal(size=(4,5)),3,axis=0)
    per_reference = Readout(shared,bias)
    z,p = other_scores(features,classes,per_reference)
    np.testing.assert_allclose(p,per_reference.predict(features,classes))
    for ref in range(4):
        idx = classes//3==ref
        diff = np.diff(z[idx],axis=1)
        expected = np.diff(bias[3*ref:3*ref+3])
        np.testing.assert_allclose(diff,np.broadcast_to(expected,diff.shape),atol=1e-13)
    slopes = np.zeros((12,5))
    slopes[:,0] = np.tile([-1.,0.,1.],4)
    q,_ = other_scores(features,classes,Readout(slopes,np.zeros(12)))
    np.testing.assert_array_equal(q.argmin(1),np.where(features[:,0]>0,0,2))


def test_within_substitution_centering_removes_offsets():
    from scripts.readout.orders import center
    rng = np.random.default_rng(7)
    c = np.arange(96)%12
    x = rng.normal(size=len(c))
    w = rng.uniform(1,8,size=len(c))
    z = center(x,c,w)
    np.testing.assert_allclose(center(x+np.arange(12)[c],c,w),z,atol=1e-13)
    np.testing.assert_allclose(np.bincount(c,weights=w*z),0,atol=1e-12)


def test_timed_direct_solve_and_ridge_path_match():
    from scripts.readout.timing import direct
    rng = np.random.default_rng(3)
    c = np.arange(180)%6
    x = rng.normal(size=(len(c),28))
    x[:,-1]=x[:,0]
    w = rng.uniform(.5,12,size=len(c))
    y = rng.normal(size=len(c))
    use = np.arange(len(c))<120
    a,b = direct(x,c,y,w,use,4.)
    h,k = ridge_path(x[use],c[use],y[use],w[use],[1.,4.,100.])
    np.testing.assert_allclose(a,h[...,1],atol=1e-11)
    np.testing.assert_allclose(b,k[...,1],atol=1e-11)
