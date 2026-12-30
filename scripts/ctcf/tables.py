"""Read aggregate CSVs and emit publication tables in native LaTeX type."""
from __future__ import annotations

import numpy as np

from lazypass import PROJECT_ROOT
from .ink import DATA, data, get

TABLES = PROJECT_ROOT/'paper'/'tables'
SETS = ['both','alleledb']
LABELS = {'ratio':'DeepAllele','ratio_plus':'LazyPass + DeepAllele',
          'diff':'DeepAllele difference','diff_plus':'LazyPass + difference',
          'lp':'LazyPass', 'cnn':'Paired CNN', 'cnn_plus':'LazyPass + CNN',
          'H11_100_cap':'Fixed HOCOMOCO','focal':'Refitted focal model','local':'Focal score $D$',
          'published_MC':'MotifCentral + background','published_H11':'HOCOMOCO + background',
          'ref':'Reference probe','paired':'Paired probe','hybrid':'LazyPass + reference probe',
          'pair_plus':'LazyPass + paired probe', 'far':'Outer flanks','uncapped':'No upper limit',
          'alt_J15':'MA0139.2, refitted','alt_J19':'MA0139.1, refitted','alt_MC':'MotifCentral, refitted',
          'class':'Substitution mean','ridge':'Six ridge fits','shared':'One ridge fit',
          'offset':'Shared slope, six offsets','H11_shift':'Best match change',
          'H11_raw':'Focal log affinity ratio','H11_100_base':'Fixed HOCOMOCO, no upper limit',
          'MC_100_cap':'Fixed MotifCentral','ref_odd_plus':'LazyPass + antisymmetric probe',
          'H11_0_cap':'Fixed HOCOMOCO, focal only'}
FAMILIES = [
    ('Motif models', ('published_MC', 'H11_100_cap', 'focal', 'local', 'lp')),
    ('Sequence probes and networks', ('ref', 'paired', 'cnn', 'ratio')),
    ('Equal-weight averages', ('hybrid', 'pair_plus', 'cnn_plus', 'ratio_plus')),
]


def f(x,d=3,plus=False):
    q = 0. if abs(x)<.5*10**-d else x
    t = f'{abs(q):.{d}f}'
    return (r'$-$' if q<0 else ('$+$' if plus and q>0 else ''))+t


def emphasize(value, on=True):
    return r'\keyvalue{' + str(value) + '}' if on else str(value)


def best(values, lower=False, fmt=str):
    """Highlight all extrema, including ties at the displayed precision."""
    values = list(values)
    which = fmt((min if lower else max)(values))
    return [emphasize(fmt(v), fmt(v)==which) for v in values]


def estimate(r,d=3,factor=1,highlight=False):
    """Point estimate and paired bootstrap standard error on the displayed scale."""
    if not np.isfinite(r.se) or r.se<0:
        raise ValueError('Missing bootstrap standard error')
    v = emphasize(f(r.value*factor,d),highlight)
    return rf'\withse{{{v}}}{{{f(r.se*factor,d)}}}'


def nn(n):
    return f'{n:,.0f}'


def row(*a):
    return ' & '.join(str(t) for t in a)+r' \\'


def write(name,rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES/(name+'.tex')).write_text('% Generated from results_summary/ctcf by scripts.ctcf.tables\n'+
                                      '\n'.join(rows)+'\n')


def quantitative():
    metrics = data('scores').set_index(['set', 'model', 'metric'])
    rows = []
    for family, models in FAMILIES:
        if rows:
            rows.append(r'\addlinespace[1.7pt]\cmidrule{1-9}')
        rows.append(r'\blockrow{' + family + '}')
        cells = [[r'\hspace{7pt}' + LABELS[m]] for m in models]
        for panel in SETS:
            for metric, decimals in [('wr',3),('pearson',3),('spearman',3),('nll',4)]:
                v = [metrics.loc[panel, m, metric] for m in models]
                fmt = lambda x: f(x,decimals)
                extreme = (min if metric == 'nll' else max)(r.value for r in v)
                for output,r in zip(cells,v):
                    lead = metric in ('wr','nll') and fmt(r.value)==fmt(extreme)
                    output.append(estimate(r,highlight=lead) if metric=='wr'
                                  else emphasize(fmt(r.value),lead))
        rows.extend(row(*c) for c in cells)
    write('quantitative',rows)


def priority():
    top,matched = data('top'),data('matched')
    rows = []
    for key in DATA:
        v = get(top,set=key,model='lp',budget=.01)
        a = get(matched,set=key,model='lp')
        rows.append(row(DATA[key],nn(v.n),nn(v.positive),nn(v.selected),
                    nn(v['any']),f'{nn(v.ref_right)}/{nn(v.ref)}',f'{nn(v.alt_right)}/{nn(v.alt)}',
                    nn(v.correct),estimate(v,1,100,highlight=True),f(100*v.correct/v.positive,1),
                    f(a.expected_correct,1)))
    write('priority',rows)
    p,t = data('pruning'),data('pruning_timing')
    rows = []
    for key in DATA:
        r = get(p,set=key,fraction=.01)
        v = t[t['set']==key].groupby('method').ms.median()
        rows.append(row(DATA[key],nn(r.n),nn(r.k),nn(r.flanks),*best([v.full,v.pruned],lower=True,fmt=lambda x:f(x,1)),
                        f(v.full/v.pruned,1)+r'$\times$'))
    write('runtime',rows)


def selection():
    val,matrix = data('validation'),data('matrix_validation')
    sources = {'H11':'HOCOMOCO v11','MC':'MotifCentral 12715','J19':'JASPAR MA0139.1','J15':'JASPAR MA0139.2'}
    rows = []
    for k,name in sources.items():
        for i,(suffix,lbl) in enumerate([('base','Open'),('cap','Bounded')]):
            values = [get(val,model=f'{k}_{p}_{suffix}') for p in [0,25,50,100,200]]
            winner = min(values,key=lambda v:v.nll)
            rows.append(row(name if not i else '',lbl,
                            *best([z.nll for z in values],lower=True,fmt=lambda x:f(x,4)),
                            f(winner.wr)))
    write('validation',rows)
    rows = []
    for k,name in [('H11_100_cap','HOCOMOCO, 100 bp'),('H11_0_cap','HOCOMOCO, focal'),
                   ('H11_100_base','HOCOMOCO, open'),('J19_100_cap','MA0139.1, 100 bp'),
                   ('J15_100_cap','MA0139.2, 100 bp'),('MC_100_cap','MotifCentral, 100 bp')]:
        vals = [get(matrix,model=f'{k}_{p}') for p in [100,10,1]]
        rows.append(row(name,*best([r.nll for r in vals],lower=True,fmt=lambda x:f(x,4)),*[f(r.wr) for r in vals]))
    write('penalties',rows)


def partition():
    scores,top = data('scores'),data('top')
    rows = []
    for label,lbl in [('test','Original test'),('reserve','Additional'),('both','Pooled EN-TEx'),
                      ('alleledb','AlleleDB')]:
        t = get(top,model='lp',set=label,budget=.01)
        s = scores[(scores['set']==label)&(scores.metric=='wr')]
        a = get(s,model='lp')
        rows.append(row(lbl,nn(a.n),nn(a.blocks),f(get(s,model='H11_100_cap').value),
                        estimate(a),f(get(s,model='cnn').value),nn(t.n),f'{nn(t.correct)}/{nn(t.selected)}'))
    write('partitions',rows)
    sites = data('same_sites')
    rows = []
    for cut in [10,20,50]:
        t = sites[sites.depth==cut]
        def v(key,metric):
            return get(t,cohort=key,metric=metric)
        a = v('paired','observed')
        rows.append(row(cut,nn(a.n),estimate(a),*(f(v(cohort,key).value) for cohort in ['EN-TEx','AlleleDB']
                      for key in ['lp','hybrid']),estimate(v('paired','difference'))))
    write('common',rows)


def additional():
    scores = data('scores')
    rows = []
    for k in ['H11_shift','H11_raw','published_H11','H11_0_cap','H11_100_base','MC_100_cap',
              'alt_MC','alt_J19','alt_J15','uncapped','far','class','shared','offset','ridge','ref_odd_plus']:
        if k in ('class','alt_MC'):
            rows.append(r'\groupdivider')
        q = scores[scores.model==k]
        rows.append(row(LABELS[k],*(f(get(q,set=s,metric=m).value,3 if m=='wr' else 4)
                       for s in SETS for m in ['wr','nll'])))
    write('controls',rows)
    swap = data('swap')
    rows = []
    for name in ('ref','paired','hybrid','pair_plus'):
        r = [get(swap,set=k,model=name) for k in SETS]
        rows.append(row(LABELS[name],*(v for a in r for v in (f(a.mean_abs),f(100*a.opposite,1),f(a.r)))))
    write('reversal',rows)


def uncertainty():
    dif = data('contrasts').query("metric=='wr'")
    labels = [('lp','H11_100_cap','Refit minus fixed'), ('lp','local','Full minus focal'),
              ('lp','focal','Full minus retrained focal'), ('lp','cnn','Full minus paired CNN'),
              ('lp','ratio','Full minus DeepAllele'),
              ('ratio_plus','ratio','Add motif to DeepAllele'),('hybrid','lp','Add reference probe'), ('hybrid','pair_plus','Reference minus paired extension')]
    rows = []
    for k,lbl in [('both','EN-TEx'),('alleledb','AlleleDB')]:
        rows.append(r'\multicolumn{4}{@{}l}{\tgroup{'+lbl+r'}}\\')
        for a,b,name in labels:
            rows.append(row(name,*[estimate(get(dif,set=k,width=x,left=a,right=b))
                                     for x in [250000,1000000,5000000]]))
        if k=='both': rows.append(r'\groupdivider')
    write('uncertainty',rows)
    donors = data('donors')
    rows = []
    for j in range(1,5):
        a,b,c,t = [get(donors,donor=j,metric=m) for m in ('wr','local','delta','attenuation')]
        rows.append(row(j,nn(a.train),nn(a.test),f(a.rho,4),f(b.value),estimate(a),estimate(c),estimate(t,2)))
    write('donors',rows)
    robust = data('robust')
    cuts = [('unique31','Unique 31-mer'),('unique51','Unique 51-mer'),
            ('trim_1pct','Below 99th depth percentile'),('common_depth','20--99 reads, unique 51-mer'),
            ('strong_local','$|D|\\ge 0.4$'), ('weak_local','$|D|<0.4$'),
            ('reserve_disjoint','Additional, separated'),('same_chr','Four test chromosomes')]
    rows = []
    for group,label in cuts:
        values = []
        for key in SETS:
            v = robust[robust['set'].eq(key)&robust.group.eq(group)]
            if len(v)==0:
                values.extend(['---']*4)
            else:
                values.append(nn(v.n.iloc[0]))
                values.extend(f(get(v,model=k).value) for k in ('lp','refit','flanks'))
        rows.append(row(label,*values))
    write('robustness',rows)


def biology():
    fits = data('attenuation_fit')
    rows = []
    for key in SETS:
        for mode in ['plain','adjusted']:
            v = fits[fits['set'].eq(key)&fits['mode'].eq(mode)&(fits.width==1000000)]
            rows.append(row(DATA[key] if mode=='plain' else '','No' if mode=='plain' else 'Yes',
                            *(estimate(get(v,term=k),2) for k in ['local','near','outer','near_minus_outer'])))
    write('distance',rows)
    rows = []
    means = data('attenuation_means')
    change = data('attenuation_change')
    for name in SETS:
        for j,(cut,half) in enumerate([(.4,.5),(.2,.5),(.7,.5),(.4,.25),(.4,.75)]):
            args = dict(set=name,cut=cut,half=half,metric='fraction')
            low,high = [get(means,high=v,**args) for v in [0,1]]
            diff = get(change,**args)
            rows.append(row(DATA[name] if j==0 else '',f(cut,1),f'{half:.0%}'.replace('%',r'\%'),
                            int(low.n),f(low.value*100,1),int(high.n),f(high.value*100,1),estimate(diff,1,100,highlight=(j==0))))
        if name=='both': rows.append(r'\groupdivider')
    write('cutoffs',rows)
    q = data('by_allele')
    rows = []
    for name in SETS:
        for i,side in enumerate(['ref','alt','all']):
            r = get(q,set=name,side=side,term='share')
            l = get(q,set=name,side=side,term='abs_y')
            s = get(q,set=name,side=side,term='signed_y')
            rows.append(row(DATA[name] if i==0 else '', ['Ref','Alt','Both'][i],
                            nn(r.low_n),nn(r.high_n),estimate(r,1,100),estimate(l,2),estimate(s,2)))
    write('sides',rows)


def tissue_tables():
    q = data('tissue_share')
    rows = []
    for k,g in [('all','All'),('isolated','Isolated')]:
        for j,r in enumerate(q[q['set'].eq('both')&q.group.eq(k)].itertuples()):
            rows.append(row(g if j==0 else '',int(r.min_tissues),nn(r.n0),f(r.low*100,1),
                            nn(r.n1),f(r.high*100,1),estimate(r,1,100)))
    write('tissues',rows)
    h = data('tissue_hits')
    t = h[h['set'].eq('both')&h.model.eq('lp')]
    rows = []
    for r in t.itertuples():
        rows.append(row(int(r.min_depth),nn(r.n),nn(r.total_hits),f'{int(100*r.budget)}\\%',
                     nn(r.k),nn(r.correct),nn(r.one),nn(r.conflicts),estimate(r,1,100),f(r.expected,1)))
    write('recurrence',rows)
    p = data('depth_panels')
    rows = []
    bands = ['10--19','20--49','50--99',r'$\ge 100$',r'$\ge 20$']
    for i,(lo,hi) in enumerate([(10,20),(20,50),(50,100),(100,1e10),(20,1e10)]):
        q = [get(p,set=k,start=lo,end=hi) for k in ['both','outside']]
        rows.append(row(bands[i],*(v for r in q for v in [nn(r.n),nn(r.blocks),estimate(r)])))
    write('depth',rows)


def placement():
    groups = data('placement_groups')
    frac = data('placement_fractions')
    rows = []
    for panel in SETS:
        for j,(key,desc,label) in enumerate([('single','Largest sufficient','sufficient'),
                   ('both','Largest sufficient and necessary','both'),
                   ('separated','Largest sufficient and separated','separated')]):
            v = get(groups,set=panel,group=key)
            a = get(frac,set=panel,contrast=label)
            assert int(a.positive)==int(v.n)
            rows.append(row(DATA[panel] if j==0 else '',desc,
                            f'{int(a.positive)}/{int(a.n)}',estimate(a,1,100),estimate(v,1,100)))
        if panel=='both': rows.append(r'\groupdivider')
    write('placements',rows)
    scores = data('placement_ablation')
    counts = data('placement_rank')
    rows = []
    for k,lab in [('local','None'),('remainder','Except largest'),('strongest','Largest alone'),('lp','All')]:
        values = []
        for name in DATA:
            v = get(counts,set=name,model=k)
            if name!='adastra':
                s = get(scores,set=name,model=k,metric='wr')
                values.append(f(s.value,4))
            values.extend([int(v.overlap),int(v.correct)])
        rows.append([lab,*values])
    for col in (1,3,4,6,8):
        high = best([float(r[col]) for r in rows],
                    fmt=(lambda x:f(x,4)) if col in (1,4) else nn)
        for r,s in zip(rows,high):
            r[col] = s
    write('ablation',[row(*r) for r in rows])


def matching():
    q = data('matched_pairs')
    rows = []
    for name in SETS:
        for group,label in [('all','All'),('separated','Separated')]:
            v = q[(q['set']==name)&(q.group==group)]
            a = get(v,metric='share')
            rows.append(row(DATA[name] if group=='all' else '',label,
                            f'{int(a.pairs)}/{int(a.candidates)}',
                            *(f(get(v,metric=k).mean_distance,3) for k in ('abs_focal','log2_depth','gc')),
                            f(100*a.low,1),f(100*a.high,1),emphasize(f(100*a.difference,1)),
                            f'{int(a.lower)}/{int(a.pairs)}'))
    write('matched_pairs',rows)


def screens():
    q,dc = data('top'),data('top_differences')
    rows = []
    for name in DATA:
        for i,x in enumerate((.005,.01,.02,.05,.10)):
            v = q[(q['set']==name)&(q.budget==x)]
            a = get(v,model='lp')
            b = get(dc,set=name,budget=x,left='lp',right='local')
            rows.append(row(DATA[name] if i==0 else '',f'{100*x:g}\\%',nn(a.selected),
                            *best([get(v,model=k).correct for k in
                            ['local','H11_100_cap','focal','lp','hybrid','cnn','cnn_plus','ratio','ratio_plus']],fmt=nn),
                            estimate(b,1,100)))
        if name!='adastra': rows.append(r'\groupdivider')
    write('budgets',rows)
    depth = data('top_sensitivity')
    rows = []
    for cut,lab in zip([.4,np.log(2),np.log(3)],['0.4',r'$\ln 2$',r'$\ln 3$']):
        for j,n in enumerate([10,20,50,100]):
            t = depth[np.isclose(depth.threshold,cut)&depth.depth.eq(n)]
            vals = []
            for k in SETS:
                v = t[t['set'].eq(k)]
                a = get(v,model='lp')
                vals.extend([nn(a.n),nn(a.k),*best([get(v,model=m).correct
                             for m in ('local','lp','ratio')],fmt=nn)])
            rows.append(row(lab if j==0 else '',n,*vals))
        if cut<1: rows.append(r'\groupdivider')
    write('thresholds',rows)
    r = data('adastra_sensitivity')
    rows = []
    for i,(key,tag) in enumerate([('primary','All sites'),('single_copy','Unique 51-mer'),
                                 ('no_dosage','Mean BAD of 1'),('no_repeat','No repeat label'),
                                 ('multiple',r'$\ge 2$ datasets')]):
        a = r[r.group.eq(key)&r.model.eq('lp')]
        v = get(a,cutoff=.05)
        rows.append(row(tag,nn(v.n),nn(v.k),nn(v.calls),nn(v.both),
                        *(nn(get(a,cutoff=z).correct) for z in [.01,.05,.10])))
    write('adastra',rows)
    pub = data('published_calls')
    pwm = data('archive_pwm')
    equal = data('equal_depth')
    rows = []
    for k in ['published_MC','H11_100_cap','focal','local','lp','hybrid','cnn','cnn_plus','ratio','ratio_plus']:
        s = [get(pub,model=k,depth=n) for n in [10,20]]
        rows.append(row(LABELS[k],*(f(get(equal,set=name,model=k).expected,1) for name in SETS),
                        nn(s[0].correct),nn(s[1].correct),estimate(s[1],1,100)))
    write('published',rows)
    rows = []
    for r in pwm[pwm.model.eq('lp')].itertuples():
        v = get(pwm,model='archive',budget=r.budget)
        t = get(pwm,model='change',budget=r.budget)
        earlier,lp = best([v.correct,r.correct],fmt=nn)
        rows.append(row(f'{r.budget*100:g}\\%',nn(r.k),nn(v.hits),earlier,
                       nn(r.hits),lp,estimate(t,1,100)))
    write('pwm',rows)


def computing():
    df = data('scan_timing')
    rows = []
    for k,v in df.groupby('length'):
        r = v.groupby('method').ms.median()
        e = v.max_error.max()
        exp = int(np.floor(np.log10(e)))
        rows.append(row(k,nn(3*k),*best([r.direct,r.cached,r['update']],lower=True,fmt=lambda x:f(x,4)),
                       f(r.cached/r['update'],1)+r'$\times$',
                       '$'+rf'{e*10**-exp:.2f}\times 10^{{{exp}}}$'))
    write('dense',rows)
    p = data('pruning')
    rows = []
    for x,t in p.groupby('fraction'):
        a = []
        for k in DATA:
            r = get(t,set=k)
            a.extend([nn(r.k),nn(r.flanks),f(100*r.flanks/r.n,2)])
        rows.append(row(f'{x*100:g}\\%',*a))
    write('pruning',rows)


def networks():
    v = data('deepallele')
    rows = []
    for name,label,start in [('cnn','Paired CNN',42),('ratio','DeepAllele ratio',1),
                              ('diff','DeepAllele difference',1)]:
        if rows:
            rows.append(r'\groupdivider')
        for i in [*range(start,start+5),None]:
            key = name if i is None else name+str(i)
            a,b,c,d = [get(v,model=key,set=k) for k in ('val','both','alleledb','adastra')]
            values=[f(a.wr),f(b.wr),f(b.nll,4),f(c.wr),f(c.nll,4),
                    nn(b.correct),nn(c.correct),nn(d.correct)]
            rows.append(row(label if i==start else '',i if i is not None else r'\tgroup{Mean}',
                            *[emphasize(n,i is None) for n in values]))
    write('networks',rows)


def cross_tissue():
    """Group counts, tissue correlation controls and two-tissue probabilities."""
    pairs=data('read_pairs')
    rows=[]
    for name,label in [('test','Original'),('reserve','Additional'),('both','EN-TEx'),
                       ('alleledb','AlleleDB')]:
        if rows:
            rows.append(r'\groupdivider')
        for depth in (10,20):
            lo,hi,gap=[get(pairs,set=name,depth=depth,group=g) for g in ['low','high','change']]
            np.testing.assert_allclose(hi.value-lo.value,gap.value)
            rows.append(row(label if depth==10 else '',depth,nn(lo.n),estimate(lo,1,100),nn(hi.n),
                            estimate(hi,1,100),estimate(gap,1,100,depth==10 and name in SETS)))
    write('read_pairs',rows)

    raw=data('tissue_similarity')
    controls=data('tissue_controls')
    rows=[]
    def compare(title,depth,v):
        a,b=v.weak.median(),v.strong.median()
        rows.append(row(title,depth,len(v),*best([a,b],fmt=f),f((v.strong-v.weak).median()),
                        nn((v.strong>v.weak).sum())))
    for key,label in [('spearman','Pooled counts'),('oriented','Oriented to $D$')]:
        for depth in (10,20):
            d=raw[raw.depth==depth]
            v=d.pivot(index=['first','second'],columns='group',values=key).dropna()
            compare(label if depth==10 else '',depth,v)
        rows.append(r'\groupdivider')
    for name,label in [('matched','Depth and direction matched'),('different','Distinct donors')]:
        compare(label,10,controls[controls.method==name])
    write('concordance',rows)

    rec=data('tissue_recurrence')
    rows=[]
    for key,label in [('all','All'),('isolated','Isolated')]:
        if rows:
            rows.append(r'\groupdivider')
        for depth in (10,20):
            for n in (2,5):
                qa=rec[(rec.group==key)&(rec.depth==depth)&(rec.minimum==n)]
                d,v=[get(qa,metric=m) for m in ('directional','either')]
                primary=key=='all' and n==2
                for r in [d,v]:
                    np.testing.assert_allclose(r.high-r.low,r.value)
                rows.append(row(label if depth==10 and n==2 else '',depth,n,nn(d.n0),nn(d.n1),
                                f(100*d.low,1),f(100*d.high,1),estimate(d,1,100,primary),
                                f(100*v.low,1),f(100*v.high,1),estimate(v,1,100)))
    write('tissue_pairs',rows)


def main():
    quantitative()
    priority()
    selection()
    partition()
    additional()
    uncertainty()
    biology()
    tissue_tables()
    cross_tissue()
    placement()
    matching()
    screens()
    computing()
    networks()


if __name__ == '__main__':
    main()
