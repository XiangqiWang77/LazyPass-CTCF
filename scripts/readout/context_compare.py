"""Portability, model multiplicity, existing fitted controls and cross-study overlap."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

from lazypass.constants import revcomp
from lazypass.context import window_state
from scripts.ctcf.inputs import panel as original, fingerprint, augmented
from .context_checks import dispersion, fit_sub
from .context_fit import common
from .confirm import ROOT, frame
from .context_eval import make_panel, refit_scores, network_rows
from .fit import CACHE, OLD, ENCODERS, PS, counts, frozen, sign_inputs
from .metrics import dump, metrics, Blocks, cohort, summary


def portability():
    """Identical design rule, preserving each model's native neighborhood width."""
    d,h = common(('train','val','test'))
    tr,va,te = [d.split.eq(s).to_numpy() for s in ('train','val','test')]
    rho = dispersion(d,tr)
    rows,changes,log = [],[],[]
    assert len(d)==36000 and te.sum()==4420 and sign_inputs(d)==sign_inputs(counts().iloc[:36000])
    for encoder,layer in ENCODERS.items():
        ref = frozen(encoder,'ref')
        state = window_state(ref) if encoder==PS else ref[:,ref.shape[1]//2:].astype(float)
        data = dict(h,x=state)
        q,meta = fit_sub(d,data,rho,tr,va,te)
        info=dict(encoder=encoder,layer=layer,width=state.shape[1])
        log.append(dict(**info,**meta['context']))
        r = metrics(rows,changes,q,['context','fixed'],info,key='context')
        print(encoder,np.round(r[0],6),meta['context'],flush=True)
    dump(rows,'context_encoders')
    dump(changes,'context_encoder_changes')
    dump(log,'context_encoder_fits')


def same_rows(a,b):
    # Appending legacy archive calls promotes the two integer count fields
    # to floating point in that file. Compare values, not their CSV formatting.
    keys=['chrom','pos0','alt','seq_ref','split','c_ref','c_alt']
    pd.testing.assert_frame_equal(a[keys].reset_index(drop=True),b[keys].reset_index(drop=True),
                                  check_dtype=False,check_categorical=False,check_exact=True)


def transfer():
    """Exclude sharing of held-out 51-mers with development and compare earlier fits."""
    d = make_panel()
    ref = original()
    study = augmented()
    assert fingerprint(study)==fingerprint(ref)
    use = ref.split.isin(['test','reserve','alleledb'])
    q = d[d.split.isin(['test','reserve','alleledb'])].copy().reset_index(drop=True)
    same_rows(q,ref[use])
    for name in ('lp','hybrid','pair_plus','cnn_plus','diff','ratio_plus','diff_plus'):
        q[name]=study.loc[use,name].to_numpy()
    source=ref[ref.split.isin(['train','val'])]
    def parts(frame,length):
        v = (length-1)//2
        return frame.seq_ref.str.slice(255-v,256+v)
    pool = cohort(q,'alleledb')
    # The same physical base remains at the center of an odd-length flanking fragment.
    short=set(parts(source,51))
    full=set(source.seq_ref)
    a=parts(pool,51)
    b=pool.seq_ref
    take=(~a.isin(short)&~a.map(revcomp).isin(short)&~b.isin(full)&~b.map(revcomp).isin(full))
    subset=pool[pool.chrom.isin(['chr10','chr20','chr21','chr22'])]
    assert len(subset)==2136
    scores,changes=[],[]
    for label,g in [('both',cohort(q,'both')),('alleledb',pool),
                    ('new_flanks',pool[take]),('new_chr',subset)]:
        names=['context','fixed','tied','motif','lp','hybrid','pair_plus','paired','cnn','deep',
               'diff','ratio_plus','diff_plus','cnn_plus','plus_cnn','plus_deep','neural_pair']
        r=metrics(scores,changes,g,names,dict(panel=label),key='context')
        print(label,len(g),np.round(r[0],5))
    dump(scores,'context_transfer')
    dump(changes,'context_transfer_changes')


def network_fits(all_models):
    data=make_panel()
    new=frame()
    old=original()
    rows=[]
    for stage,h,folder in [('original',old,OLD),('repeat',new,ROOT)]:
        if stage=='repeat' and not all_models:
            continue
        for model in (['cnn','deep'] if stage=='original' else ['cnn','deep','refcnn']):
            s=refit_scores(h,folder,model)
            keep=h.split!='train'
            for name in (('both','alleledb') if stage=='original' else
                         ('both','alleledb','replicate','additional')):
                g=cohort(data,name)
                index=h.split.isin(['test','reserve'] if name=='both' else [name])
                same_rows(h[index],g)
                z=s[index[keep].to_numpy()]
                if stage=='original':
                    np.testing.assert_allclose(g[model],z.mean(axis=1),atol=1e-10,rtol=0)
                rows.extend(network_rows(model,stage,g,z,name))
                print(stage,name,model,np.round([p['wr'] for p in rows[-7:]],6),flush=True)
    if all_models:
        dump(rows,'context_networks')
    else:
        pd.DataFrame(rows).to_csv(ROOT/'single_fits.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('steps',nargs='+',choices=['portability','transfer','original','networks'])
    for step in p.parse_args().steps:
        if step=='portability':
            portability()
        elif step=='transfer':
            transfer()
        else:
            network_fits(step=='networks')
