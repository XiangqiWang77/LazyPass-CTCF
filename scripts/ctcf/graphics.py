"""Matplotlib plates of observed read counts, motif fits and fixed test results."""
from __future__ import annotations

import argparse
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FixedLocator, NullLocator

from lazypass.ctcf import CTCF
from .ink import (AA, BLUE, BROWN, DATA, DIVERGE, GREY, ICE, NAVY, RULE, RUST, TYPE,
                  WIDTH, baseline, box, data, get, logo, mark, page, panel, save, text)

PANELS = ('both', 'alleledb')
LOW, HIGH = BLUE, RUST


def minor(ax, x=2, y=2):
    for axis, n in [(ax.xaxis,x), (ax.yaxis,y)]:
        if n:
            axis.set_minor_locator(AutoMinorLocator(n))


def symbol(c, marker, label, open_symbol=False, size=4.5):
    return Line2D([], [], marker=marker, ms=size, color=c, mfc='white' if open_symbol else c,
                  ls='none', mew=.75, label=label)


def legend(fig, handles, x, y, **kw):
    options = dict(ncol=len(handles), loc='center', handlelength=1.4)
    options.update(kw)
    return fig.legend(handles=handles, bbox_to_anchor=(x/WIDTH,1-y/(72*fig.get_figheight())),
                      **options)


def threshold_key():
    return [symbol(LOW, 'o', r'$F<F_{1/2}$', True),
            symbol(HIGH, '^', r'$F\geq F_{1/2}$')]


def read_counts(df, cohort, group):
    v = df[(df['set']==cohort) & (df['group']==group)]
    f, u, mult = v[['favored','other','sites']].to_numpy(int).T
    return f, u, mult


def counts():
    """Both axes use measured counts. Each scatter symbol is a count pair."""
    df = data('count_frequencies')
    summaries = data('attenuation_n')
    means = data('placement_groups')
    fig = page(172)
    span = 127
    # Reading the counts on both axes keeps low coverage and zeros visible.
    for j,key in enumerate(PANELS):
        x0 = 33.5+j*161
        panel(fig,x0-32,7,'ab'[j])
        text(fig,x0+span/2,7,DATA[key],ha='center',fontsize=9.5)
        ax = box(fig,x0,18,span,span)
        ax.plot([0,4.2],[0,4.2],ls=(0,(4,2)),color='#454545',lw=.72,zorder=1)
        for high,(group,c,m) in enumerate([('low',LOW,'o'),('high',HIGH,'^')]):
            f,u,mult = read_counts(df,key,group)
            ax.scatter(np.log10(u+1),np.log10(f+1),s=(7+5*high)*np.sqrt(mult),
                       facecolors=c if high else 'none',marker=m,edgecolors='white' if high else c,
                       lw=.32 if high else .54,alpha=.87 if high else .76,zorder=3+high)
        ticks = np.log10(1+np.array([0,1,10,100,1000,10000]))
        labels = ['0','1','10','100',r'$10^3$',r'$10^4$']
        ax.set(xlim=(-.13,4.15),ylim=(-.13,4.15),xticks=ticks,yticks=ticks,
               xticklabels=labels, yticklabels=labels, xlabel='Reads on other allele',
               ylabel='Reads on favored allele' if j==0 else '')
        halfway = np.log10(1+np.array([3,30,300,3000]))
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_minor_locator(FixedLocator(halfway))
        if not j:
            ax.legend(handles=threshold_key(),loc='lower right',handlelength=1.,borderaxespad=.49,
                      handletextpad=.4,fontsize=8.3)
    panel(fig,327,7,'c')
    ax = box(fig,358,18,143,127)
    yy = [0,25,50,75,100]
    ax.set(xlim=(-.55,3.78),ylim=(-4,104),xticks=[0,1,2.24,3.24],yticks=yy,
           ylabel='Favored allele reads (%)')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    baseline(ax,50)
    labels = []
    for j,key in enumerate(PANELS):
        for i,(group,c) in enumerate([('low',LOW),('high',HIGH)]):
            f,u,mult = read_counts(df,key,group)
            x = 2.24*j+i
            q = np.repeat(100*f/(f+u),mult)
            rec = get(means, set=key, group=group)
            chk = get(summaries, set=key, high=i)
            assert len(q)==int(chk.n)==int(rec.n)
            np.testing.assert_allclose(np.percentile(q,[25,50,75]),100*chk[['q25','q50','q75']].to_numpy(float))
            np.testing.assert_allclose(q.mean(),100*rec.value)
            labels.append(str(len(q)))
            # Horizontal jitter only, for display. No simulated read fractions.
            shift = np.random.default_rng(714+i+2*j).uniform(-.415,-.025,len(q))
            ax.scatter(x+shift,q,s=2.45,lw=0,color=c,alpha=.39,zorder=2)
            mid = x+.21
            # Supply the quantiles explicitly so the whisker ends are the
            # percentiles, including when they fall between observations.
            stats = dict(zip(['whislo','q1','med','q3','whishi'],
                             np.percentile(q,[5,25,50,75,95])))
            ax.bxp([stats],positions=[mid],widths=.33,showfliers=False,
                   patch_artist=True,showmeans=False,manage_ticks=False,
                   boxprops=dict(facecolor='white',edgecolor=c,linewidth=.85),
                   whiskerprops=dict(color=c,lw=.82),capprops=dict(color=c,lw=.82),
                   medianprops=dict(color=TYPE,lw=.98),zorder=3)
            ax.plot(mid,q.mean(),marker='^' if i else 'o',ls='none',mfc=c if i else 'white',
                    ms=4.9,mew=.78,mec=c,zorder=5)
        xx = 358+143*(2.24*j+1.05)/4.33
        text(fig,xx,7,DATA[key],fontsize=9.45,ha='center')
        text(fig,xx-16.5,164,'Below',fontsize=8.1,ha='center',color=LOW)
        text(fig,xx+16.5,164,'At/above',fontsize=8.1,ha='center',color=HIGH)
    ax.set_xticklabels(labels)
    text(fig,351,152,r'$n$',fontsize=8.3,ha='right')
    save(fig, 'counts')


def matrix():
    """Reference and fitted motifs on a common positional scale and validation loss."""
    m = CTCF.load()
    mat = data('learned_matrix')
    prior = mat[['start_'+k for k in AA]].to_numpy()
    change = m.matrix-prior
    fig = page(172)
    panel(fig,1,7,'a')
    panel(fig,1,104,'b')
    panel(fig,265,7,'c')
    for i,(model,tag) in enumerate([(prior,'HOCOMOCO v11'),(m.matrix,'LazyPass')]):
        ax = box(fig,31,14+43*i,216,35)
        logo(ax,model)
        ax.set_xticks(range(1,20))
        ax.set_xticklabels([])
        ax.tick_params(axis='x',length=1.75)
        ax.set_ylabel('')
        ax.text(.99,.90,tag,transform=ax.transAxes,ha='right',va='top',fontsize=8.)
    text(fig,11,54,'Information (bits)',fontsize=8.9,ha='center',rotation=90)
    ax = box(fig,31,99,216,37)
    ax.pcolormesh(np.arange(.5,20),np.arange(-.5,4),change.T,cmap=DIVERGE,
                  vmin=-1.3,vmax=1.3,edgecolors='white',lw=.35)
    ax.set(xlim=(.5,19.5),yticks=range(4),yticklabels=list(AA),ylim=(3.5,-.5),
           xticks=range(1,20))
    ax.tick_params(axis='x',length=1.95,pad=2.4)
    ax.tick_params(axis='y',length=0,pad=3)
    text(fig,30,158,'Motif position',fontsize=8.6)
    text(fig,116,158,r'$M-M_0$',ha='center',fontsize=8.7)
    x = np.linspace(-1.30,1.30,129)
    colorbar = box(fig,143,155,104,5)
    colorbar.pcolormesh(x,[0,1],((x[:-1]+x[1:])/2)[None,:],cmap=DIVERGE,
                        vmin=-1.3,vmax=1.3,edgecolors='face',lw=.01)
    colorbar.set(yticks=[],xticks=[-1,0,1])
    colorbar.tick_params(axis='x',top=False,direction='out',length=1.7,pad=.8,labelsize=7.4)
    for s in colorbar.spines.values():
        s.set_linewidth(.38)
    val = data('validation')
    ax = box(fig,310,27,188,116)
    # No interpolation between untested physical radii. The labels
    # along the category axis name the five fitted configurations.
    spec = [('H11','HOCOMOCO v11',RUST,'o',False), ('MC','MotifCentral',NAVY,'s',True),
            ('J19','MA0139.1',BLUE,'^',False),('J15','MA0139.2','#505050','D',True)]
    ticks = [0,25,50,100,200]
    for k,label,c,s,open_mark in spec[::-1]:
        values = [get(val,model=f'{k}_{z}_cap').nll for z in ticks]
        ax.plot(range(len(ticks)),values,marker=s,ms=4.3,mec=c,mew=.8,lw=1.,
                color=c,mfc='white' if open_mark else c,label=label,zorder=3)
        assert np.argmin(values)==3
    ax.set(xticks=range(5),xticklabels=['Focal','25','50','100','200'],
           xlim=(-.28,4.28),ylim=(3.947,3.964),
           yticks=[3.948,3.952,3.956,3.960,3.964],
           xlabel='Flank radius (bp)',ylabel='Validation loss (nats per variant)')
    minor(ax,None,4)
    handles, labels = ax.get_legend_handles_labels()
    legend(fig,handles[::-1],404,11,ncol=2,fontsize=8.15,handlelength=1.60,
           columnspacing=1.05,handletextpad=.45)
    save(fig,'matrix')


def attenuation():
    """Observed read fractions ordered by flank affinity, and a sign-free comparison."""
    dose, stats = data('placement_dose'), data('read_pairs')
    assert min(dose.valid.min(),stats.valid.min())>=1981
    fig = page(176)
    panel(fig,1,7,'a')
    panel(fig,265,7,'b')
    ax = box(fig,32,20,216,104)
    baseline(ax,50)
    baseline(ax,3.5,True)
    key1 = []
    for j,name in enumerate(PANELS):
        values = dose.query('set==@name').sort_values('left')
        assert np.array_equal(values.left,[-np.inf,-4,-2,-1,0,1,2,4])
        for mask,group in [(values.left<0, 'low'),(values.left>=0, 'high')]:
            assert values[mask].n.sum()==get(stats,set=name,depth=10,group=group).n
        marker, color = [('s','#343434'),('D','#187876')][j]
        # Counts line up with the two estimates inside each bin.
        text(fig,31,144+10*j,DATA[name],ha='right',color=color,fontsize=7.65)
        for ii,r in enumerate(values.itertuples()):
            text(fig,32+27*(ii+.5),144+10*j,str(r.n),ha='center',color=color,fontsize=7.8)
            mark(ax,ii+(j-.5)*.28,r.lo*100,r.value*100,r.hi*100,color,marker,
                 size=4.45,open_marker=(j==0))
        key1.append(symbol(color,marker,DATA[name],j==0))
    ax.set(xlim=(-.5,7.5),ylim=(30,91),yticks=[30,40,50,60,70,80,90],
           xticks=np.arange(.5,7),xticklabels=['1/16','1/4','1/2','1','2','4','16'],
           ylabel='Mean favored read share (%)')
    text(fig,140,167,r'Flank affinity bins, $F/F_{1/2}$',ha='center',fontsize=9.)
    ax.tick_params(axis='x',length=4.0,pad=3.)
    minor(ax,None,2)
    legend(fig,key1,140,7,fontsize=8.5)
    ax = box(fig,301,20,197,104)
    for i,(sym,c) in enumerate([(r'$F<F_{1/2}$',LOW),(r'$F\geq F_{1/2}$',HIGH)]):
        text(fig,301,144+10*i,sym,color=c,ha='right',fontsize=7.75)
    for j,k in enumerate(['test','reserve','both','alleledb']):
        for i,(name,c,m) in enumerate([('low',LOW,'o'), ('high',HIGH,'^')]):
            r = get(stats,set=k,depth=10,group=name)
            text(fig,301+(j+.5)*197/4,144+10*i,str(r.n),ha='center',color=c,fontsize=7.8)
            mark(ax,j+(i-.5)*.32,100*r.lo,100*r.value,100*r.hi,c,m,
                 open_marker=(i==0),size=5.)
    ax.set(xlim=(-.5,3.5),ylim=(20,52),xticks=range(4),
           xticklabels=['Original','Additional','Pooled','AlleleDB'],
           yticks=[20,25,30,35,40,45,50],ylabel='Both alleles in two reads (%)')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    ax.axvline(2.5,color=RULE,ls=(0,(3,3)),lw=.65)
    ax.plot([-.4,-.4,2.4,2.4],[-.326,-.347,-.347,-.326],transform=ax.get_xaxis_transform(),
            lw=.55,color='black',clip_on=False)
    text(fig,375,168,'EN-TEx',ha='center',fontsize=8.6)
    legend(fig, threshold_key(),400,7,fontsize=8.6)
    save(fig,'attenuation')


def transfer():
    """Measurements by motif distance and in pairs with similar focal effects."""
    dist = data('match_distance_reads')
    pairs, grid = data('matched_pairs'), data('matched_shares')
    fig = page(155)
    panel(fig,1,7,'a')
    ax = box(fig,32,19,165,105)
    baseline(ax,50)
    baseline(ax,28,True)
    for j,key in enumerate(PANELS):
        v = dist[dist['set']==key]
        c,m = [('#343434','s'),('#187876','D')][j]
        ax.scatter(v.distance,v.percent,marker=m,s=11*v.n,
                   facecolors=c if j else 'none',linewidths=.45 if j else .65,
                   edgecolors='white' if j else c,alpha=.84)
    ax.set(xlim=(0,105),ylim=(-5,105),xticks=[0,20,40,60,80,100],yticks=range(0,101,25),
           xlabel='Distance to strongest match (bp)',ylabel='Favored allele reads (%)')
    minor(ax)
    legend(fig,[symbol('#343434','s','EN-TEx',True),symbol('#187876','D','AlleleDB')],114,7)
    for j,key in enumerate(PANELS):
        x = 249+j*143
        panel(fig,x-33,7,'bc'[j])
        r = get(pairs,set=key,group='all',metric='share')
        text(fig,x+53,7,DATA[key]+f'   ({int(r.pairs)} pairs)',fontsize=8.65,ha='center')
        ax = box(fig,x,19,105,105)
        v = grid[grid['set']==key]
        assert v.pairs.sum()==r.pairs
        ax.plot([-7,107],[-7,107],ls=(0,(4,2)),lw=.74,color=GREY,zorder=1)
        c = ['#343434','#187876'][j]
        ax.scatter(v.low,v.high,s=v.pairs*10,marker=['s','D'][j],fc='none' if not j else c,ec=c,lw=.62,alpha=.85,zorder=3)
        ax.set(xlim=(-7,107),ylim=(-7,107),xticks=range(0,101,25),yticks=range(0,101,25),
               xlabel='Read share, low $F$ (%)',ylabel='Read share, one match (%)' if not j else '')
        minor(ax)
    save(fig,'transfer')


def screening():
    """Show both cutoffs on the scores and the empirical success curves."""
    tab, grid, curve = data('placement_cutoff'),data('membership_grid'),data('curve')
    top = data('top')
    fig = page(281)
    classes = [('kept','Retained','#555555','o'),('out','Removed',RUST,'v'),('in','Added',BLUE,'^')]
    methods = [('lp','LazyPass',NAVY,'solid'),('local','Focal $D$',RUST,(0,(4,1.7))),
               ('ratio','DeepAllele','#444444',(0,(1.25,1.1)))]
    legend(fig,[symbol(c,m,l,open_symbol=g=='kept',size=4.0) for g,l,c,m in classes],
           269,7,fontsize=8.4,columnspacing=2.5)
    for j,key in enumerate(DATA):
        x = 32+165*j
        panel(fig,x-30,20,'abc'[j])
        panel(fig,x-30,173,'def'[j])
        cuts = get(tab,set=key,budget=.01)
        text(fig,x+67,20,DATA[key]+f'   ($k={int(cuts.k)}$)',ha='center',fontsize=8.95)
        ax = box(fig,x,30,134,98)
        t = grid[grid['set']==key]
        full = get(top,set=key,model='lp',budget=.01)
        assert t[t.group!='out'].n.sum()==full.selected
        assert t[t.group!='out'].successes.sum()==full.correct
        limits = 2.77
        assert t.mean_focal.between(0,limits).all()
        assert t.mean_full.between(0,limits).all()
        assert np.all(t.mean_full <= t.mean_focal+1e-11)
        ax.plot([0,limits],[0,limits],lw=.50,color=RULE,zorder=0)
        baseline(ax,cuts.cutoff)
        baseline(ax,cuts.focal_cutoff,True)
        for group,label,c,marker in classes:
            v = t[t.group==group]
            assert v.n.sum()==(cuts.k-cuts.removed if group=='kept' else cuts.removed)
            # The centroid respects both cutoffs and the score bound.
            xx, yy = v.mean_focal, v.mean_full
            retained = group=='kept'
            ax.scatter(xx,yy,s=(4.8 if retained else 12)*np.sqrt(v.n),marker=marker,
                       fc='none' if retained else c,ec=c if retained else 'white',
                       lw=.43 if retained else .28,alpha=.83 if retained else .94,zorder=3)
        ax.set(xlim=(-.09,limits),ylim=(-.10,limits),xticks=np.arange(0,2.6,.5),
               yticks=np.arange(0,2.6,.5),xticklabels=['0','0.5','1','1.5','2','2.5'],
               yticklabels=['0','0.5','1','1.5','2','2.5'],
               xlabel=r'Focal score $|D|$',ylabel=r'Full score $|\eta|$' if j==0 else '')
        minor(ax)
        ax = box(fig,x,185,134,70)
        baseline(ax,1.,True)
        for model,label,c,ls in methods[::-1]:
            v = curve[(curve['set']==key)&(curve.model==model)]
            ax.plot(v.fraction*100,v.precision*100,color=c,ls=ls,lw=1.07 if model=='lp' else .96)
        ax.plot(100*full.selected/full.n,100*full.value,'o',color=NAVY,mec='white',mew=.57,ms=4.7)
        ax.set(xscale='log',xlim=(.5,10),xticks=[.5,1,2,5,10],xticklabels=['0.5','1','2','5','10'],
               ylim=(0,103 if j!=2 else 41),yticks=range(0,101,25) if j!=2 else range(0,41,10),
               xlabel='Variants selected (%)',ylabel='Directional hits (%)' if j==0 else '')
        ax.xaxis.set_minor_locator(NullLocator())
        minor(ax,None,2)
    legend(fig,[Line2D([],[],color=c,ls=ls,lw=1.13,label=label) for _,label,c,ls in methods],
           267,161,fontsize=8.5,columnspacing=2.5,handlelength=2.7,handletextpad=.47)
    save(fig,'screening')


def tissues():
    t = data('tissue_detail')
    t['total'] = t.n0+t.n1
    t = t.sort_values(['total','tissue'],ascending=[False,True]).reset_index(drop=True)
    rank = data('tissue_rank')
    part = data('depth_panels')
    names = {'adrenal_gland':'Adrenal gland', 'ascending_aorta':'Ascending aorta',
             'body_of_pancreas':'Pancreatic body', 'breast_epithelium':'Breast epithelium',
             'coronary_artery':'Coronary artery','esophagus_muscularis_mucosa':'Esophagus, muscle',
             'esophagus_squamous_epithelium':'Esophagus, epithelium',
             'gastrocnemius_medialis':'Medial gastrocnemius',
             'gastroesophageal_sphincter':'Gastroesophageal sphincter',
             'heart_left_ventricle':'Left ventricle', 'lower_leg_skin':'Skin, lower leg',
             'omental_fat_pad':'Omental fat', 'Peyers_patch':'Peyer’s patch',
             'prostate_gland':'Prostate', 'right_atrium_auricular_region':'Right atrial appendage',
             'right_lobe_of_liver':'Liver, right lobe', 'sigmoid_colon':'Sigmoid colon',
             'suprapubic_skin':'Skin, suprapubic', 'thyroid_gland':'Thyroid',
             'tibial_nerve':'Tibial nerve', 'transverse_colon':'Transverse colon',
             'upper_lobe_of_left_lung':'Left upper lung lobe'}
    labels = [names.get(v,v.capitalize()) for v in t.tissue]
    n = len(t)
    fig = page(287)
    panel(fig,1,7,'a')
    panel(fig,270,7,'b')
    panel(fig,270,149,'c')
    ax = box(fig,129,19,129,241)
    baseline(ax,50.,True)
    names = []
    for j,r in enumerate(t.itertuples()):
        y = n-1-j
        names.append(labels[j]+f'   ({int(r.n0)}, {int(r.n1)})')
        ax.plot([100*r.mean0,100*r.mean1],[y,y],color='#808080',lw=.75)
        ax.plot(100*r.mean0,y,'o',mfc='white',mec=LOW,ms=3.8,mew=.79)
        ax.plot(100*r.mean1,y,'^',mfc=HIGH,mec=HIGH,ms=3.65,mew=.42)
    assert n==28
    ax.set(xlim=(39,76),xticks=[40,45,50,55,60,65,70,75],ylim=(-.87,n-.13),
           xlabel='Mean favored allele reads (%)',yticks=range(n),yticklabels=names[::-1])
    ax.tick_params(axis='y',length=0,pad=4,labelsize=7.5)
    legend(fig,threshold_key(),193,7,fontsize=8.65)
    text(fig,120,7,'Tissue  (SNVs below, at/above)',ha='right',fontsize=8.0)

    ax = box(fig,337,19,161,91)
    for j,r in enumerate(rank.itertuples()):
        y = len(rank)-j-1
        mark(ax,y,r.lo*100,r.value*100,r.hi*100,NAVY,size=4.9,horizontal=True)
        ax.text(r.hi*100+3.2 if j else r.lo*100-3.2,y,f'{r.right:,}/{r.n:,}',
                ha='left' if j else 'right',va='center',fontsize=7.8)
    ax.set(xlim=(-2,102),ylim=(-.7,5.7),yticks=range(6),xticks=[0,25,50,75,100],
           yticklabels=[f'{r.first:,}–{r.last:,}' for r in rank.itertuples()][::-1],
           xlabel='Directional hits in multiple tissues (%)',ylabel='Variant rank')
    ax.tick_params(axis='y',length=0,pad=3.2)
    minor(ax,5,None)
    text(fig,417.5,7,'EN-TEx',ha='center',fontsize=9.)

    ax = box(fig,317,165,181,95)
    for i,label in enumerate(['both','outside']):
        sub = part[(part['set']==label)&~((part.start==20)&(part.end>100))]
        for j,r in enumerate(sub.itertuples()):
            mark(ax,j-.075+.15*i,r.lo,r.value,r.hi,[NAVY,RUST][i],['s','o'][i],
                 size=4.7,open_marker=(i==1))
    ax.set(xlim=(-.45,3.45),ylim=(-.015,.46),xticks=range(4),yticks=[0,.1,.2,.3,.4],
           yticklabels=['0','0.1','0.2','0.3','0.4'],xticklabels=['10–19','20–49','50–99',r'$\geq100$'],
           ylabel=r'Weighted correlation, $r_\mathrm{w}$',xlabel='Total reads per variant')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    legend(fig,[symbol(NAVY,'s','CTCF annotation'),symbol(RUST,'o','No CTCF annotation',True)],
           405,150,fontsize=8.1,columnspacing=1.08)
    save(fig,'tissues')


def flanks():
    """Observed distance frequencies and the motif-order controls."""
    df = data('placement_distance')
    controls, spec = data('decoys'),data('specificity')
    fig = page(140)
    panel(fig,1,7,'a')
    ax = box(fig,29,19,161,94)
    for j,key in enumerate(PANELS):
        h = df[df['set']==key].sort_values('first')
        mid = (h['first']+h['last']+1)/2
        val = 100*h.sufficient/h.n
        ax.bar(mid+(j-.5)*4.3,val,width=4.25,color=['white','#187876'][j],lw=.6,
               edgecolor=['#343434','#11605E'][j],label=DATA[key])
    ax.set(xlim=(8,103),ylim=(0,22),xticks=np.arange(10,101,10),
           xlabel='Distance to strongest match (bp)',yticks=[0,5,10,15,20],
           ylabel='Variants (%)')
    minor(ax,None,2)
    legend(fig,ax.get_legend_handles_labels()[0],108,7)
    for i,k in enumerate(PANELS):
        x0 = 232+138*i
        panel(fig,x0-17,7,'bc'[i])
        text(fig,x0+63,7,DATA[k],ha='center',fontsize=8.7)
        ax = box(fig,x0,19,125,94)
        values = controls[controls['set']==k].delta.to_numpy()
        assert len(values)==199
        hist, edges = np.histogram(values,np.arange(-.30,.285,.015))
        assert hist.sum()==199
        ax.bar(edges[:-1],hist,width=.015,color=ICE,edgecolor=NAVY,lw=.47,align='edge')
        r = get(spec,set=k,term='real_minus_focal')
        ax.axvline(r.value,color=RUST,lw=1.12)
        ax.text(r.value-.009 if not i else r.value+.01,35,'Fitted',color=BROWN,
                ha='right' if not i else 'left',va='center',fontsize=8.1)
        ax.set(xlim=(-.31,.29),ylim=(0,39),yticks=[0,10,20,30],xticks=[-.2,0,.2],
               xlabel='Log likelihood gain (nats)',ylabel='Shuffles' if not i else '')
        minor(ax)
    save(fig,'flanks')


FIGURES = [counts, matrix, attenuation, transfer, screening, tissues, flanks]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    names = FIGURES
    ap.add_argument('requested',nargs='*')
    args = ap.parse_args()
    if set(args.requested)-{f.__name__ for f in names}:
        ap.error('Unknown figure')
    for make in names:
        if not args.requested or make.__name__ in args.requested:
            make()


if __name__ == '__main__':
    main()
