"""Additional typeset rows for validation, transfer and spatial calculations."""
from __future__ import annotations
import numpy as np
from .tables import (data, get, choose, fmt, N, b, est, row, write, ENC, DISPLAY,
                     DISPLAY_PANELS, comparison_scores, include_head)


def basis():
    valid=choose(data('context_validation'),selected=1)
    a=data('context_accuracy')
    out=[]
    for name in ('motifs','runs','fixed','additive','with_motif','with_run','context'):
        if name=='additive':
            out.append(r'\midrule')
        v=get(valid,model=name)
        en,al=[get(a,model=name,panel=p) for p in ('both','alleledb')]
        hit=name=='context'
        out.append(row(b(DISPLAY[name],hit),int(v.width),fmt(np.log10(v.penalty),1),
                       b(fmt(v.mse,4),hit),fmt(v.wr),est(en.wr,en.wr_se,bold=hit),
                       fmt(en.mse,4),fmt(al.wr)))
    write('basis',out)


def encoders():
    log=data('context_encoder_fits')
    f=data('context_encoder_changes')
    old=choose(data('encoders'),panel='test',model='separate')
    out=[]
    for r in log.itertuples():
        t=get(old,encoder=r.encoder)
        v=get(f,encoder=r.encoder)
        p=get(data('context_encoders'),encoder=r.encoder,model='context')
        out.append(row(ENC[r.encoder],r.layer,r.width,fmt(np.log10(r.penalty),1),fmt(r.val_r),
                       fmt(t.wr),est(p.wr,p.wr_se,bold=True),est(v.delta,v.delta_se)))
    write('conditioned_encoders',out)


def splits():
    a=data('context_holdouts')
    diffs=data('context_holdout_changes')
    rows=[]
    for i,(kind,label) in enumerate([('chromosome','Fold'),('donor','Donor'),('inner','Internal')]):
        v=choose(a,type=kind,model='context')
        if i:
            rows.append(r'\midrule')
        for u in v.itertuples():
            q=get(a,type=kind,index=u.index,model='fixed')
            comp=get(diffs,type=kind,index=u.index,against='fixed')
            rows.append(row(label+' '+str(u.index),N(u.n),N(u.blocks),
                            est(q.wr,q.wr_se,bold=q.wr>u.wr),est(u.wr,u.wr_se,bold=u.wr>q.wr),
                            est(comp.delta,comp.delta_se),fmt(u.mse,4)))
    write('ctcf_folds',rows)


def direction():
    d=data('context_direction')
    scores=data('context_strata')
    rows=[]
    for p,label in DISPLAY_PANELS.items():
        f,g=[get(d,panel=p,level=i) for i in (-3,3)]
        a,c=[get(scores,panel=p,model=m,category='large motif') for m in ['tied','context']]
        assert a.n==f.n+g.n
        rows.append(row(label,f'{N(f.below)}/{N(f.n)}',est(f.y,f.y_se,2),
                        f'{N(g.above)}/{N(g.n)}',est(g.y,g.y_se,2),
                        fmt(a.wr),b(fmt(c.wr))))
    write('direction',rows)
    x=data('context_joint')
    out=[]
    for group,lab in (('loss','Loss'),('middle','Intermediate'),('gain','Gain')):
        for run in ('short','long'):
            a=get(x,panel='both',motif=group,run=run)
            v=get(x,panel='replicate',motif=group,run=run)
            out.append(row(lab,run.title(),N(a.n),N(a.negative),N(a.positive),N(v.n),N(v.negative),N(v.positive)))
    write('joint',out)


def more_controls():
    d=data('context_transfer')
    methods=[('context',DISPLAY['context']),('fixed',DISPLAY['fixed']),('lp','Refitted motif'),
             ('hybrid','Refitted motif + reference'),('pair_plus','Refitted motif + paired'),
             ('cnn_plus','Refitted motif + CNN'),('ratio_plus','Refitted motif + DeepAllele'),
             ('diff','DeepAllele difference'),('diff_plus','Refitted motif + difference'),
             ('cnn','Paired CNN'),('deep','DeepAllele')]
    rows=[]
    for m,label in methods:
        def term(panel):
            u=get(d,panel=panel,model=m)
            return est(u.wr,u.wr_se,bold=(m=='context'))
        rows.append(row(label,*[term(p) for p in ('both','alleledb','new_flanks','new_chr')]))
    write('transfer_controls',rows)


def comparisons():
    acc=comparison_scores()
    out=[]
    for m in ['tied','motif','fixed','refcnn','nonlinear','context','paired','cnn','deep','neural_pair','fixed_deep','fixed_cnn','plus_deep','plus_cnn']:
        if m in ('paired','neural_pair'):
            out.append(r'\midrule')
        line=[b(DISPLAY[m],m=='context')]
        for p in DISPLAY_PANELS:
            v=get(acc,model=m,panel=p)
            line.append(est(v.wr,v.wr_se,bold=m=='context'))
        out.append(row(*line))
    write('crossdata',out)


def networks():
    a=data('context_networks')
    out=[]
    for i,(stage,m,label) in enumerate([('original','cnn','Paired CNN'),
          ('original','deep','DeepAllele'),('repeat','cnn','CNN repeat'),
          ('repeat','deep','DeepAllele repeat'),('repeat','refcnn','Reference CNN')]):
        if i==2:
            out.append(r'\midrule')
        line=[label]
        for p in ('both','alleledb'):
            q=choose(a,stage=stage,model=m,panel=p)
            singles=q[q.fit.str.isdigit()]
            assert len(singles)==5
            avg=get(q,fit='mean')
            ensemble=get(q,fit='ensemble')
            line.extend([fmt(singles.wr.min(),4)+'--'+fmt(singles.wr.max(),4),fmt(avg.wr,4),b(fmt(ensemble.wr,4))])
        out.append(row(*line))
    scores=data('context_head_scores')
    line=[DISPLAY['nonlinear']]
    for p in ('both','alleledb'):
        q=choose(scores,panel=p)
        singles=q[q.model.str.fullmatch('nonlinear[0-9]+')]
        assert len(singles)==5
        line.extend([fmt(singles.wr.min(),4)+'--'+fmt(singles.wr.max(),4),fmt(singles.wr.mean(),4),
                     b(fmt(get(q,model='nonlinear').wr,4))])
    out.append(row(*line))
    write('network_fits',out)


def size():
    small=choose(comparison_scores(),panel='both')
    big=comparison_scores(True)
    out=[]
    for j,models in enumerate([['motifs','runs','tied','fixed','refcnn','nonlinear','context'],['deep','cnn'],
                               ['neural_pair','fixed_deep','fixed_cnn','plus_deep','plus_cnn']]):
        if j:
            out.append(r'\midrule')
        for m in models:
            line=[b(DISPLAY[m],m=='context')]
            for q in (small,big):
                z=q[q.model.isin(models)]
                u=get(z,model=m)
                line.extend([est(u.wr,u.wr_se,bold=u.wr==z.wr.max()),
                             b(fmt(u.r),u.r==z.r.max()),b(fmt(u.mse,4),u.mse==z.mse.min())])
            out.append(row(*line))
    write('ctcf_size',out)


def maps():
    orig=data('positions')
    a=data('context_positions')
    out=[]
    for u in a.itertuples():
        v=get(orig,position=u.position,design=u.design)
        label=N(u.position+1)
        if u.design=='grid':
            label='Grid, step '+N(u.position)
            if u.position==510:
                out.append(r'\midrule')
        assert v.n==u.n and v.windows==u.windows
        out.append(row(b(label,u.position==255),N(u.windows),N(u.variants_shared),
                       fmt(v.wr),est(u.wr,u.wr_se,bold=u.position==255),fmt(u.agreement,4),fmt(u.mae,4)))
    write('ctcf_grid',out)
    d=data('context_timing')
    out=[]
    for column,label in [('original_ms','Original (ms)'),('context_ms','LazyPass-CTCF (ms)'),
                         ('paired_ms','Paired encoding (ms)'),('ratio','Paired / LazyPass-CTCF')]:
        s=d[column].quantile([0,.25,.50,.75,1.])
        out.append(row(label,*[b(fmt(v,1),k==.5) for k,v in s.items()]))
    write('ctcf_timing',out)


def direction_tests():
    acc=data('context_alternatives')
    delta=data('context_alternative_changes')
    out=[]
    for p,lab in DISPLAY_PANELS.items():
        fits=[get(acc,panel=p,model=m,group='all') for m in ['context','three','others']]
        diff=get(delta,panel=p,group='all',against='three')
        assert np.isclose(diff.delta,fits[0].wr-fits[1].wr)
        out.append(row(lab,N(fits[0].n),
                       *[est(t.wr,t.wr_se,bold=j==0) for j,t in enumerate(fits)],
                       est(diff.delta,diff.delta_se)))
    write('which_edit',out)

    d=data('context_tissue_direction')
    lines=[]
    for k in (2,5):
        if k==5:
            lines.append(r'\midrule')
        for p in ('both','replicate','additional'):
            def result(subset):
                return [get(d,panel=p,minimum=k,group=subset,direction=s) for s in ('loss','gain')]
            a,c=result('all')
            x,y=result('short')
            def count(*items):
                return N(sum(r.agree for r in items))+'/'+N(sum(r.n for r in items))
            lines.append(row(DISPLAY_PANELS[p],k,count(a),count(c),b(count(a,c)),
                             N(a.tied+c.tied),count(x,y)))
    write('tissue_vote',lines)


def other_directions():
    t=include_head('tails')
    out=[]
    methods=['tied','motif','fixed','refcnn','nonlinear','context','paired','deep','cnn']
    for m in methods:
        if m=='paired':
            out.append(r'\midrule')
        line=[b(DISPLAY[m],m=='context')]
        for task in ['positive','magnitude']:
            f=choose(t,panel='both',task=task)
            q=get(f,model=m)
            assert len(f)==len(methods) and q.budget==101
            line.extend([b(N(q.cases),f.cases.max()==q.cases),
                         est(q.precision*100,q.precision_se*100,1,q.precision==f.precision.max()),
                         b(fmt(q.ap),q.ap==f.ap.max())])
            if task=='magnitude':
                line.append(b(N(q.directional),f.directional.max()==q.directional))
        out.append(row(*line))
    write('tails',out)


def matched():
    t=data('context_matched')
    methods=['ATAC','DNase']
    groups=[('motif','Preferred allele'),('long','Long run'),('other','Other SNVs')]
    out,split=[],[]
    for p,lab in [('both','Test'),('replicate','Training regions'),('additional','Chr. 8 and 9')]:
        if p!='both':
            out.append(r'\midrule')
            split.append(r'\midrule')
        for assay in methods:
            for group,typ in groups:
                r=get(t,panel=p,assay=assay,group=group)
                out.append(row(lab,assay,typ,N(r.n),N(r.pairs),
                               fmt(100*r.ctcf,1),fmt(100*r.control,1),
                               est(100*r.delta,100*r.delta_se,1,bold=group=='motif')))
            first=[lab,assay]
            for g in ['loss','gain','long_weak']:
                r=get(t,panel=p,assay=assay,group=g)
                first += [N(r.n),est(100*r.delta,100*r.delta_se,1)]
            split.append(row(*first))
    write('matched',out)
    write('matched_split',split)


def main():
    for task in (basis,encoders,splits,direction,more_controls,comparisons,networks,size,maps,
                 direction_tests,other_directions,matched):
        task()
