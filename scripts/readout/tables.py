"""Build LaTeX table bodies from the public CTCF summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
from lazypass import PROJECT_ROOT

SOURCE=PROJECT_ROOT/'results_summary'/'readout'
DEST=PROJECT_ROOT/'paper'/'tables'/'readout'
COHORTS={'train':'Training','val':'Validation','test':'Original test',
         'reserve':'Additional test','both':'EN-TEx test','replicate':'Disjoint windows',
         'outside':'Other CTCF sites','alleledb':'AlleleDB'}
LABELS={'mean':'Substitution mean','pooled':'One pooled line','offset':'Offsets only',
        'reference':'By reference base','separate':'Twelve slopes','separate_steps':'Twelve + updates',
        'tied_offset':'Shared slope','tied_reference':'By reference base','tied':'LazyPass',
        'tied_steps':'LazyPass + updates','unweighted':'Equal training weights',
        'center':'Center only','window':'Neighborhood only','paired':'Paired encoding',
        'gc_only':'GC fraction','onehot':'Flanking bases','pentamer':'Central 5-mer',
        'tract':'Run lengths','motif':'CTCF motif','cnn':'Paired CNN','deep':'DeepAllele'}
ENC={'caduceus-ps-131k':'Caduceus-PS','caduceus-ph-131k':'Caduceus-PH',
     'hyenadna-medium-160k':'HyenaDNA','nt-v2-500m-ms':'NT-v2',
     'dnabert2-117m':'DNABERT-2','evo2-1b-base':'Evo 2'}
GROUPS=('both','replicate','outside','alleledb')
BASELINE=('tied_offset','tied_reference','tied','paired','tract','motif','deep','cnn')


def data(name):
    return pd.read_csv(SOURCE/f'{name}.csv')


def choose(d,**conditions):
    for k,v in conditions.items(): d=d[d[k]==v]
    return d


def get(d,**conditions):
    sel=choose(d,**conditions)
    if len(sel)!=1:raise ValueError((conditions,len(sel)))
    return sel.iloc[0]


def fmt(x,n=3):
    s=f'{x:.{n}f}'
    if s.startswith('-0.') and float(s)==0:return s[1:]
    return s.replace('-',r'$-$')


def N(x):
    return f'{x:,.0f}'


def b(x,on=True):
    return r'\keyvalue{'+x+'}' if on else x


def est(v,se,digits=3,bold=False):
    return r'\withse{'+b(fmt(v,digits),bold)+'}{'+fmt(se,digits)+'}'


def row(*v):
    return ' & '.join(map(str,v))+r'\\'


def write(name,lines):
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/f'{name}.tex').write_text('\n'.join(lines)+'\n')


def change(label):
    return r'$'+label.replace('>',r'\rightarrow ')+r'$'


DISPLAY={'tied':'Original LazyPass','motif':'H11 motif','runs':'Run terms','motifs':'Two motif profiles',
         'fixed':'Motifs + runs','context':'LazyPass-CTCF','paired':'Paired encoding',
         'cnn':'Paired CNN','deep':'DeepAllele','refcnn':'Reference CNN','nonlinear':'Nonlinear layer',
         'plus_cnn':'LP-CTCF + paired CNN','plus_deep':'LP-CTCF + DeepAllele',
         'neural_pair':'CNN + DeepAllele','fixed_deep':'Motifs + runs + DeepAllele',
         'fixed_cnn':'Motifs + runs + CNN','additive':'Additive context',
         'with_motif':'Motif interaction','with_run':'Run interaction','constant':'Class offsets'}
MULTIPLICITY={'nonlinear':5,'cnn':5,'refcnn':5,'deep':5,'plus_cnn':6,'plus_deep':6,'neural_pair':10,'fixed_cnn':6,'fixed_deep':6}
DISPLAY_PANELS={'both':'EN-TEx test','replicate':'Disjoint training regions',
                'additional':'Disjoint chr. 8 and 9','alleledb':'AlleleDB'}


def include_head(name):
    return pd.concat([data('context_'+name),data('context_head_'+name)],ignore_index=True)


def comparison_scores(expanded=False):
    a=data('context_size' if expanded else 'context_accuracy')
    z=choose(data('context_head_scores'),model='nonlinear')
    return pd.concat([a,z[z.panel.isin(a.panel)]],ignore_index=True)


def main_tables():
    a=comparison_scores()
    out=[]
    groups=[['tied','motif','fixed','refcnn','nonlinear','context'],['paired','deep','cnn'],
            ['neural_pair','fixed_deep','fixed_cnn','plus_deep','plus_cnn']]
    for j,group in enumerate(groups):
        if j:out.append(r'\midrule')
        def best(m,tag,col='wr'):
            z=choose(a,panel=tag)
            u=z[z.model.isin(group)][col]
            return get(z,model=m)[col]==(u.min() if col=='mse' else u.max())
        for m in group:
            t,al=[get(a,model=m,panel=k) for k in ['both','alleledb']]
            out.append(row(b(DISPLAY[m],m=='context'),MULTIPLICITY.get(m,1),
                     est(t.wr,t.wr_se,bold=best(m,'both')),b(fmt(t.r),best(m,'both','r')),
                     b(fmt(t.mse,4),best(m,'both','mse')),
                     est(al.wr,al.wr_se,bold=best(m,'alleledb'))))
    write('accuracy',out)

    a=data('runs')
    d=data('context_strata')
    out=[]
    for panel in GROUPS:
        r=get(a,panel=panel,comparison='alt_run',threshold=2,matched=0)
        m=get(a,panel=panel,comparison='alt_run',threshold=2,matched=1)
        lo,hi=[get(d,panel=panel,model='context',category=g) for g in ['short','long']]
        out.append(row(COHORTS[panel],f'{N(r.cases)}/{N(r.exposed)}',b(fmt(100*r.rate,1)),
                       f'{N(r.others)}/{N(r.n-r.exposed)}',fmt(100*r.base,2),fmt(100*m.base,2),
                       est(100*m.difference,100*m.difference_se,1),fmt(hi.wr),fmt(lo.wr)))
    write('biology',out)

    p=include_head('recurrence')
    ranks=choose(include_head('ranking'),panel='both',fraction=.005)
    out=[]
    methods=['tied','motif','fixed','refcnn','nonlinear','context','paired','deep','cnn']
    for m in methods:
        if m=='paired':out.append(r'\midrule')
        a,c=[get(p,model=m,target=k) for k in ['pooled','recurrent']]
        def high(rec,key):
            s=choose(p,target=rec.target)
            return rec[key]==s[s.model.isin(methods)][key].max()
        early=get(ranks,model=m)
        out.append(row(b(DISPLAY[m],m=='context'),
                b(N(early.cases),early.cases==ranks[ranks.model.isin(methods)].cases.max()),
                b(N(a.cases),high(a,'cases')),est(100*a.precision,100*a.precision_se,1,high(a,'precision')),
                b(fmt(a.ap),high(a,'ap')),b(N(c.cases),high(c,'cases')),
                est(100*c.precision,100*c.precision_se,1,high(c,'precision')),b(fmt(c.ap),high(c,'ap'))))
    write('priority',out)


def splits():
    rows=[]
    for t in data('panels').itertuples():
        if t.panel in ('both','alleledb'):rows.append(r'\midrule')
        rows.append(row(b(COHORTS[t.panel],t.panel=='both'),N(t.n),N(t.distinct),
                        N(t.blocks),N(t.median_depth),N(t.depth20),N(t.neg2),N(t.pos2)))
    write('splits',rows)
    rows=[]
    for t in data('normal_equations').itertuples():
        rows.append(row(change(t.pair),N(t.n_fit),N(t.n_checked),*(
              r'$%.2f\times 10^{%d}$'%(float(v.split('e')[0]),int(v.split('e')[1]))
              for v in [f'{x:.2e}' for x in [t.coefficient_error,t.residual,t.score_error]])))
    write('normal',rows)


def encoders():
    val=data('encoders')
    comp=data('encoder_contrasts')
    within=data('within_class')
    order=data('orders')
    rows=[]
    for m,title in ENC.items():
        a=choose(val,panel='test',encoder=m)
        one=get(a,model='separate')
        vals=[get(a,model=k).wr for k in ['offset','reference','separate','paired']]
        c=get(comp,encoder=m,panel='test',against='offset')
        best_fixed = choose(order,encoder=m).groupby('reference')['count'].max().sum()
        gain = (get(within,encoder=m,model='separate').within
                - get(within,encoder=m,model='offset').within)
        rows.append(row(title,N(one.layer),N(one.features),*[
                    b(fmt(x),x==max(vals[:3]) and j<3) for j,x in enumerate(vals)],
                    est(c.delta,c.delta_se),fmt(gain),fmt(100*best_fixed/one.n,1)))
    write('encoders',rows)
    rows=[]
    for m,title in ENC.items():
        a=choose(val,panel='val',encoder=m)
        scores=[get(a,model=k).wr for k in ['pooled','offset','reference','separate','paired']]
        rows.append(row(title,*[b(fmt(v),v==max(scores)) for v in scores]))
    write('backboneval',rows)


def diagnostics():
    a=data('accuracy')
    c=data('comparisons')
    t=data('validation').query("encoder=='extended' and best==1")
    rows=[]
    for j,m in enumerate(('mean','pooled','offset','reference','separate','separate_steps',
                          'tied_offset','tied_reference','tied','center','window',
                          'unweighted','tied_steps','paired','gc_only','onehot','pentamer','tract')):
        if j in (6,14):rows.append(r'\midrule')
        aa=[get(a,model=m,panel=tag) for tag in ['val','test','reserve','both']]
        if m=='mean':lam='--'
        else:
            table=t
            arg=m.removesuffix('_steps')
            if j>=14:
                table=data('control_paths').query("best==1")
                if m=='gc_only':arg='gc'
            value=get(table,model=arg).penalty
            lam=fmt(np.log10(value),1)
        gap='--'
        if m!='tied':
            z=get(c,panel='both',against=m)
            gap=est(z.delta,z.delta_se)
        rows.append(row(b(LABELS[m],m=='tied'),lam,*(b(fmt(v.wr),m=='tied') for v in aa),
                        fmt(aa[-1].mse,4),gap))
    write('ablate',rows)
    rows=[]
    a=data('substitutions')
    for i,v in enumerate(choose(a,panel='both').itertuples()):
        if i in (3,6,9):rows.append(r'\groupdivider')
        val=get(a,panel='alleledb',ref=v.ref,alt=v.alt)
        rows.append(row(change(v.ref+'>'+v.alt),N(v.n),N(v.depth),fmt(v.observed),fmt(v.pred),
                        est(v.wr,v.wr_se),N(val.n),est(val.wr,val.wr_se)))
    write('types',rows)


def refits():
    a=data('folds')
    b1=data('fold_contrasts')
    rows=[]
    for i in range(1,6):
        z=choose(a,fold=i)
        q=get(b1,fold=i,against='offset')
        rows.append(row(i,z.chromosomes.iloc[0],N(q.n),*[
                        est(v.wr,v.wr_se,bold=v.model=='separate') for v in z.itertuples()],
                        est(q.delta,q.delta_se)))
    write('folds',rows)
    a=data('donors')
    b1=data('refits')
    c=data('refit_contrasts')
    rows=[]
    for i in range(1,5):
        z=get(a,rotation=i,model='separate')
        q=get(c,panel='donor_'+str(i),against='offset')
        v=choose(b1,panel=q.panel)
        rows.append(row(i,N(z.ntrain),N(z.nval),N(z.ntest),fmt(z.rho,4),
                        *[est(t.wr,t.wr_se,bold=t.model=='separate') for t in v.itertuples()],
                        est(q.delta,q.delta_se)))
    write('donors',rows)
    rows=[]
    for tag,s,title in [('more','more','Expanded EN-TEx'),('external','external_fit','AlleleDB refit')]:
        if rows:rows.append(r'\midrule')
        select=data(s)
        for i,t in enumerate(choose(b1,panel=tag).itertuples()):
            tr=get(select,model=t.model)
            left=['Shared','Reference','Substitution','Paired'][i]
            rows.append(row(title if i==0 else '',left,N(tr.ntrain),N(tr.nval),N(t.n),fmt(np.log10(tr.penalty),1),
                            fmt(tr.val_mse,4),est(t.wr,t.wr_se,bold=tr.wr==select.wr.max())))
    write('refits',rows)


def iterations():
    rows=[]
    d=data('iterations')
    for label in ('mse','nll'):
        if rows:rows.append(r'\midrule')
        group=choose(d,selection=label).sort_values('updates')
        for t in group.itertuples():
            primary=label=='mse' and t.updates==0
            rows.append(row(b(label.upper(),primary),b(str(t.updates),primary),fmt(np.log10(t.penalty),1),
                            fmt(t.validation,5),fmt(t.mse,5),fmt(t.nll,5),
                            est(t.wr,t.wr_se,4,bold=primary),
                            '--' if primary else est(t.delta,t.delta_se,4)))
    write('iterations',rows)


def biology():
    rows=[]
    s=data('strata')
    for j,(key,label) in enumerate([
        ('depth10_19','10--19 reads'),('depth20_99','20--99 reads'),('depth100','100+ reads'),
        ('unique','Unique context'),('two_alleles','Both alleles seen'),('central',r'$|y|<2$'),
        ('distant','Distant additions'),('transition','Transition'),('transversion','Transversion'),
        ('short_alt','Short alternate run'),('long_alt','Long alternate run'),('both_short','Both short'),
        ('near_zero_motif','Weak motif contrast'),('high_motif','Large motif contrast')]):
        if j in (3,7,9,12):rows.append(r'\groupdivider')
        g=choose(s,panel='both',stratum=key)
        values=[get(g,model=m).wr for m in BASELINE]
        rows.append(row(label,N(g.n.iloc[0]),*[b(fmt(v),v==max(values)) for v in values]))
    write('strata',rows)
    rows=[]
    s=data('runs')
    for j,(key,label) in enumerate([('all','All'),('higher_depth','Depth of at least 20'),
                        ('unique','Unique 51-mer context'),('both_seen','Both alleles observed'),
                        ('isolated','No nearby heterozygote'),('to_gc','Alternate C or G'),
                        ('to_at','Alternate A or T'),('ref_run','Long run on reference'),
                        ('reverse_direction','Strong alternate skew')]):
        if j in (5,7):rows.append(r'\midrule')
        v=get(s,panel='both',comparison=key)
        rows.append(row(label,N(v.exposed),N(v.cases),fmt(v.rate*100,2),N(v.n-v.exposed),N(v.others),
                        fmt(v.base*100,2),est(v.difference*100,v.difference_se*100,2)))
    write('controls',rows)
    rows=[]
    r=data('recurrence')
    for tag,label in [('all','All'),('isolated','Isolated'),('single_donor','Single donor')]:
        if rows:rows.append(r'\midrule')
        for i,t in enumerate(choose(r,panel='both',comparison=tag).itertuples()):
            rows.append(row(label if i==0 else '',N(t.min_tissues),N(t.n),f'{N(t.cases)}/{N(t.exposed)}',
                            fmt(100*t.rate,1),f'{N(t.others)}/{N(t.n-t.exposed)}',
                            fmt(100*t.base,1),est(100*t.difference,100*t.difference_se,1)))
    write('tissues',rows)
    rows=[]
    a=data('run_accuracy')
    for key in GROUPS:
        if rows:rows.append(r'\midrule')
        for j,g in enumerate(('all','long','short')):
            v=choose(a,panel=key,subgroup=g)
            m=[get(v,model=n) for n in ['tied_offset','tied_reference','tied','tract']]
            rows.append(row(COHORTS[key] if j==0 else '',g.title(),N(v.n.iloc[0]),
                        *[est(t.wr,t.wr_se,bold=t.wr==max(u.wr for u in m)) for t in m]))
    write('context',rows)


def screening():
    q=data('yield')
    rows=[]
    for tag in GROUPS:
        if rows:rows.append(r'\midrule')
        m=choose(q,panel=tag,target='pooled')
        for j,k in enumerate(['tied_offset','tied_reference','tract','tied']):
            t=get(m,model=k)
            rows.append(row(COHORTS[tag] if j==0 else '',b(LABELS[k],k=='tied'),N(t.k),
                     fmt(t.cases,1) if t.cases%1 else N(t.cases),
                     est(t.precision*100,t.precision_se*100,1),fmt(t.recall*100,1),
                     fmt(t.ap),est(100*t.delta,100*t.delta_se,1) if k!='tied' else '--'))
    write('yield',rows)
    rows=[]
    d=data('alternative_accuracy')
    r=data('alternative_rank')
    for k in ('both','alleledb'):
        if rows:rows.append(r'\midrule')
        for i,tag in enumerate(['all','long','short']):
            a=choose(d,panel=k,subgroup=tag)
            hits=get(r,panel=k,subgroup=tag,event='negative')
            rows.append(row(COHORTS[k] if i==0 else '',tag.title(),N(a.n.iloc[0]),*[
                est(v.wr,v.wr_se,bold=v.model=='correct') for v in a.itertuples()],
                f'{N(hits.hits)}/{N(hits.n)}'))
    write('alternatives',rows)


def budget():
    labels = {**LABELS, 'union':'LazyPass and motif', 'motif_run':'Motif then runs'}
    rows = []
    d = data('budget')
    for i,panel in enumerate(GROUPS):
        if i:
            rows.append(r'\midrule')
        group = choose(d,panel=panel)
        def hits(v):
            return fmt(v,2).rstrip('0').rstrip('.') if v%1 else N(v)
        for j,t in enumerate(group.itertuples()):
            tag = t.model=='union'
            rows.append(row(COHORTS[panel] if j==0 else '',b(labels[t.model],tag),
                       N(t.budget),b(hits(t.cases),tag),hits(t.long_cases),hits(t.short_cases),
                       est(t.precision*100,t.precision_se*100,1,bold=tag),
                       '--' if tag else est(t.delta*100,t.delta_se*100,1)))
    write('budget',rows)


def timing():
    t=data('timing')
    rows=[]
    for key,lab,dig in [('one_ms','LazyPass (ms)',2),('paired_ms','Paired model (ms)',1),
                        ('ratio','Paired / LazyPass',1),('correlation','Map correlation',3)]:
        a=t[key].quantile([0.,.25,.50,.75,1.])
        rows.append(row(lab,*[b(fmt(v,dig),k==.5) for k,v in a.items()]))
    write('timing',rows)
    if (SOURCE/'positions.csv').exists():
        rows=[]
        for t in data('positions').itertuples():
            label=N(t.position+1) if t.design=='shift' else f'Grid, step {t.position}'
            if t.design=='grid' and t.position==510:rows.append(r'\midrule')
            rows.append(row(label,N(t.n),N(t.windows),N(t.variants_shared),
                            est(t.wr,t.wr_se),fmt(t.agreement,4),fmt(t.mae,4)))
        write('positions',rows)


def main():
    from . import context_tables
    for step in (main_tables,splits,encoders,diagnostics,refits,iterations,biology,screening,budget,timing,
                 context_tables.main):
        step()
    print(len(list(DEST.glob('*.tex'))),'LaTeX tables')


if __name__=='__main__':
    main()
