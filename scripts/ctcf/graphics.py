"""CTCF specificity, sequence context, measured allele fractions and rankings."""
from __future__ import annotations

import argparse
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, NullLocator
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from lazypass.ctcf import CTCF
from .ink import (AA, DATA, DIVERGE, GREY, TYPE, baseline, box, data, get,
                  logo, page, panel, save, text)

PANELS = ('both', 'alleledb')
# Allele groups keep their identity across figures, as do the two count panels.
BEFORE, AFTER = '#3178B7','#DE612C'
SKY = '#88BBE0'
EN, AL = '#704599','#008477'
COHORT = dict(both=EN,alleledb=AL)
DARK, MAGENTA, GOLD = '#183B5E','#AF376B','#EFB546'
COVERS = LinearSegmentedColormap.from_list('tissue',
    ['#2E5296','#8BBFDF','#EDF7F9','#FBE7A1','#ED9746','#C63A40','#771648'],257)
EFFECT = LinearSegmentedColormap.from_list('delta',
    ['#375FAD','#92BBE4','#D2E5F7','#FAFAF9','#F9D578','#DE692C','#941D4F'],257)


def minor(ax,x=2,y=2):
    for axis,n in ((ax.xaxis,x),(ax.yaxis,y)):
        if n:
            axis.set_minor_locator(AutoMinorLocator(n))


def inkline(label,color,ls='solid',**kwargs):
    return Line2D([],[],color=color,ls=ls,lw=1.35,label=label,**kwargs)


def key(color,label,edge=None):
    return Patch(facecolor=color,edgecolor=edge or color,lw=.6,label=label)


def legend(fig,handles,x,y,**kw):
    options=dict(ncol=len(handles),loc='center',handlelength=1.45)
    options.update(kw)
    return fig.legend(handles=handles,
                      bbox_to_anchor=(x/(72*fig.get_figwidth()),1-y/(72*fig.get_figheight())),
                      **options)


def scale(fig,x,y,w,lo,hi,ticks,cmap,center=None,h=5.0):
    """Small horizontal vector color scale. The same norm is used for the cells."""
    norm=Normalize(lo,hi) if center is None else TwoSlopeNorm(center,vmin=lo,vmax=hi)
    ax=box(fig,x,y,w,h)
    v=np.linspace(lo,hi,201)
    ax.pcolormesh(v,[0,1],((v[1:]+v[:-1])/2)[None,:],norm=norm,cmap=cmap,
                  edgecolors='face',lw=.01)
    ax.set(yticks=[],xticks=ticks)
    ax.tick_params(axis='x',top=False,direction='out',length=1.7,pad=.9,labelsize=7.5)
    for s in ax.spines.values():
        s.set_linewidth(.4)
    return norm


def counts_by_bin(favored,other,sites):
    """Five symmetric intervals with exact boundary rules for integer counts."""
    n=favored+other
    if np.any(n<=0) or np.any(favored<0) or np.any(other<0):
        raise ValueError('Invalid read counts')
    index=np.select([5*favored<n, 5*favored<2*n, 5*favored<=3*n, 5*favored<=4*n],
                    [0,1,2,3],default=4)
    return np.bincount(index,weights=sites,minlength=5)


def counts():
    """What happens to allele balance at a strong shared CTCF match?"""
    df=data('count_frequencies')
    means=data('placement_groups')
    fig=page(170)
    legend(fig,[key(BEFORE,r'Below $F_{1/2}$'),key(AFTER,r'At or above $F_{1/2}$')],
           177,8.2,fontsize=8.75,columnspacing=2.6)
    holder=[]
    for j,k in enumerate(PANELS):
        x0=31+154*j
        panel(fig,x0-29,20,'ab'[j])
        ax=box(fig,x0,30,132,109)
        totals=[]
        values=[]
        for h,group in enumerate(['low','high']):
            t=df[(df['set']==k)&(df.group==group)]
            f,o,n=t[['favored','other','sites']].to_numpy(dtype=np.int64).T
            count=counts_by_bin(f,o,n)
            rec=get(means,set=k,group=group)
            assert count.sum()==int(rec.n)
            totals.append(str(int(rec.n)))
            values.append(100*np.average(f/(f+o),weights=n))
            np.testing.assert_allclose(values[-1],100*rec.value)
            center=np.arange(10,100,20)+(h-.5)*8.4
            height=100*count/count.sum()
            ax.bar(center,height,width=8.0,color=[BEFORE,AFTER][h],
                   edgecolor=['#215484','#A13F18'][h],lw=.43)
        holder.append(values)
        text(fig,x0+66,20,DATA[k]+'  ('+', '.join(totals)+')',ha='center',fontsize=9.1)
        ax.set(xlim=(0,100),ylim=(0,65),xticks=np.arange(0,101,20),yticks=np.arange(0,61,15),
               xlabel='Favored allele reads (%)',ylabel='Variants (%)' if j==0 else '')
        minor(ax,None,3)
    panel(fig,340,20,'c')
    legend(fig,[inkline(DATA[k],COHORT[k],marker=m,ms=4) for k,m in zip(PANELS,['s','D'])],
           427,8.1,columnspacing=1.1,fontsize=8.35)
    ax=box(fig,367,30,132,109)
    text(fig,433,20,'Mean read share',fontsize=9.1,ha='center')
    baseline(ax,50)
    for j,(k,values) in enumerate(zip(PANELS,holder)):
        c=COHORT[k]
        ax.plot([0,1],values,marker=['s','D'][j],ms=4.65,lw=1.28,mew=.65,
                color=c,mec=c,mfc='white' if not j else c)
        for i,v in enumerate(values):
            ax.annotate(f'{v:.1f}',(i,v),xytext=(5 if i else -5,0),textcoords='offset points',
                        va='center',ha='left' if i else 'right',fontsize=8.25,color=c)
    ax.set(xticks=[0,1],xticklabels=['Below','At/above'],xlim=(-.41,1.41),ylim=(47,80),
           yticks=[50,60,70,80],ylabel='Favored allele reads (%)',xlabel='Halving threshold')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    save(fig,'counts')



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
    scale(fig,143,155,104,-1.3,1.3,[-1,0,1],DIVERGE)
    val=data('validation')
    ax=box(fig,296,29,202,114)
    sources=[('H11','HOCOMOCO v11',BEFORE),('MC','MotifCentral',AFTER),
             ('J19','MA0139.1',AL),('J15','MA0139.2',EN)]
    for j,(code,name,c) in enumerate(sources):
        loss=np.array([get(val,model=f'{code}_{z}_cap').nll for z in [0,25,50,100,200]])
        assert np.argmin(loss)==3
        gain=1000*(loss[0]-loss[1:])
        ax.bar(np.arange(4)+(j-1.5)*.20,gain,width=.183,color=c,ec=c,lw=.42)
    ax.set(xlim=(-.53,3.53),xticks=range(4),xticklabels=['25','50','100','200'],
           xlabel='Flank radius (bp)',yticks=range(7),ylim=(0,6),
           ylabel='Validation loss reduction (10$^{-3}$ nats)')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    legend(fig,[key(c,name) for code,name,c in sources],395,12.6,ncol=2,fontsize=8.2,
           handlelength=1.5,columnspacing=1.5,handletextpad=.55)
    save(fig,'matrix')



def landscape():
    """Where does shared affinity arise and which flanking bases matter to the model?"""
    tracks=data('motif_tracks')
    seq=data('flank_bases')
    variants=data('flank_substitutions').query("set=='pooled'")
    fig=page(201)
    panel(fig,1,7,'a')
    panel(fig,265,7,'b')
    panel(fig,265,77,'c')
    legend(fig,[inkline('Favored allele',DARK),inkline('Other allele',MAGENTA,(0,(4,1.45)))],
           137,8,fontsize=8.45,columnspacing=1.4)
    for j,(lo,v) in enumerate(tracks.groupby('first')):
        yy=20+52*j
        ax=box(fig,32,yy,216,44)
        pos=v.offset.to_numpy()
        a=v.favored.to_numpy()
        b=v.other.to_numpy()
        np.testing.assert_allclose(a[abs(pos)>=19],b[abs(pos)>=19])
        ax.axvline(0,color=GREY,lw=.56,ls=(0,(2,2)))
        ax.fill_between(pos,0,np.minimum(a,b),color='#E5DDF0',lw=0)
        ax.plot(pos,a,color=DARK,lw=1.05)
        ax.plot(pos,b,color=MAGENTA,lw=1.1,ls=(0,(3,1.45)))
        ax.set(xlim=(-40,109),ylim=(0,2.85),xticks=np.arange(-40,101,20),yticks=[0,1,2])
        ax.tick_params(labelbottom=j==2,length=2.5,pad=2)
        ax.tick_params(axis='x',top=False)
        minor(ax,None,2)
        ax.text(.02,.93,f'{lo}–{v["last"].iloc[0]} bp   ($n={v.n.iloc[0]}$)',
                transform=ax.transAxes,va='top',fontsize=8.1,
                bbox=dict(facecolor='white',edgecolor='none',pad=.35))
        if j==2:
            ax.set_xlabel('Position relative to the SNV (bp)')
    text(fig,9,94,'Mean model signal, $g$',fontsize=9.,ha='center',rotation=90)
    ax=box(fig,303,20,194,41)
    logo(ax,seq[list(AA)].to_numpy(),counts=True)
    ax.set_ylabel('Bits')
    ax.set_xticks(range(1,20))
    ax.tick_params(labelbottom=False,axis='x',length=2.)
    ax.set_xticklabels([])
    text(fig,400,8,'Sequence of the shared match',ha='center',fontsize=9.2)
    text(fig,400,76,'Change in predicted contrast',ha='center',fontsize=9.2)
    ax=box(fig,303,87,194,60)
    effects=100*variants[list(AA)].to_numpy().T
    assert np.min(effects)>=-10 and np.max(effects)<=60
    norm=scale(fig,369,180,127,-10,60,[-10,0,20,40,60],EFFECT,center=0,h=5.2)
    ax.pcolormesh(np.arange(.5,20),np.arange(-.5,4),effects,cmap=EFFECT,
                  norm=norm,edgecolors='white',lw=.56)
    ax.set(xlim=(.5,19.5),ylim=(3.5,-.5),yticks=range(4),yticklabels=list(AA),
           xticks=range(1,20),xlabel='Position in shared motif',ylabel='Base')
    ax.tick_params(axis='x',length=2.,pad=2.1)
    ax.tick_params(axis='y',length=0,pad=3)
    text(fig,364,183,r'Change (% of $|D|$)',ha='right',fontsize=8.4)
    save(fig,'landscape')



def transfer():
    """Can a single match explain the halving, and how do matched variants compare?"""
    frac=data('placement_fractions')
    grid=data('matched_shares')
    pairs=data('matched_pairs')
    reads=data('read_pairs')
    fig=page(155)
    for x,l in zip((1,171,348),'abc'):
        panel(fig,x,8,l)
    ax=box(fig,38,27,118,98)
    colors=[AL,EN,GOLD]
    legend(fig,[key(c,l) for c,l in zip(colors,['Separate','Overlap','Joint only'])],
           89,9,fontsize=7.85,columnspacing=.93,handletextpad=.43,handlelength=1.1)
    for j,k in enumerate(PANELS):
        one=get(frac,set=k,contrast='sufficient')
        separate=get(frac,set=k,contrast='separated')
        counts=[separate.positive,one.positive-separate.positive,one.n-one.positive]
        start=0.
        for i,(n,c) in enumerate(zip(counts,colors)):
            end=start+100*n/one.n
            ax.bar(j,end-start,bottom=start,width=.59,color=c,edgecolor='white',lw=.64)
            if i<2:
                ax.text(j,(start+end)/2,str(int(n)),ha='center',va='center',
                        color='white',fontsize=8.35,fontweight='bold')
            else:
                ax.text(j+.34,94.8,str(int(n)),ha='left',va='center',fontsize=8.1)
            start=end
        assert abs(start-100)<1.e-8
    ax.set(xticks=[0,1],xticklabels=['EN-TEx','AlleleDB'],xlim=(-.55,1.57),ylim=(0,100),
           yticks=[0,25,50,75,100],ylabel='Variants (%)',xlabel='Predicted halving')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)

    ax=box(fig,207,27,129,98)
    baseline(ax,0,True)
    handles=[]
    for j,k in enumerate(PANELS):
        t=grid[grid['set']==k]
        x=np.sort(np.repeat((t.high-t.low).to_numpy(),t.pairs.to_numpy(dtype=int)))
        row=get(pairs,set=k,group='all',metric='share')
        assert len(x)==row.pairs and (x<0).sum()==row.lower
        assert x.min()>-80 and x.max()<60
        c=COHORT[k]
        ax.step(np.r_[-80,x,60],np.r_[0,100*np.arange(1,len(x)+1)/len(x),100],
                color=c,lw=1.22,where='post')
        handles.append(inkline(DATA[k]+f' ({len(x)})',c))
    ax.set(xlim=(-80,60),ylim=(0,103),xticks=[-80,-40,0,40],yticks=[0,25,50,75,100],
           ylabel='Cumulative pairs (%)',xlabel='Paired change (points)')
    minor(ax)
    legend(fig,handles,266,9,fontsize=7.85,handlelength=1.33,columnspacing=1.0)
    ax=box(fig,386,27,113,98)
    legend(fig,[key(BEFORE,r'$F<F_{1/2}$'),key(AFTER,r'$F\geq F_{1/2}$')],
           441,9,fontsize=8.4,columnspacing=1.2,handlelength=1.13)
    for j,k in enumerate(PANELS):
        for i,group in enumerate(('low','high')):
            y=100*get(reads,set=k,depth=10,group=group).value
            x=j+(i-.5)*.375
            ax.bar(x,y,width=.35,color=[BEFORE,AFTER][i])
            ax.text(x,y+1,f'{y:.1f}',ha='center',va='bottom',fontsize=8.)
    ax.set(xlim=(-.58,1.58),xticks=[0,1],xticklabels=['EN-TEx','AlleleDB'],
           ylim=(0,52),yticks=np.arange(0,51,10),ylabel='Unlike read pairs (%)',
           xlabel='Two reads per site')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    save(fig,'transfer')



def screening():
    """Which replacement variants yield directional hits at a fixed budget?"""
    cuts,grid,pr,top=map(data,('placement_cutoff','cutoff_profile','curve','top'))
    fig=page(256)
    panel(fig,1,8,'a')
    panel(fig,269,8,'b')
    v=grid[grid['set']=='alleledb'].sort_values('threshold')
    row=get(v,at_cutoff=1)
    variants=[('focal','Focal only',DARK,'solid'),
              ('without','Omit strongest',EN,(0,(4,1.5))),
              ('one','Add strongest only',AFTER,'solid')]
    legend(fig,[inkline(l,c,s) for _,l,c,s in variants],143,8,fontsize=8.15,columnspacing=1.14)
    ax=box(fig,32,20,221,80)
    for field,_,color,ls in variants:
        assert v[field].is_monotonic_decreasing
        ax.step(v.threshold,v[field],where='pre',lw=1.35,color=color,ls=ls)
    baseline(ax,row.threshold,True)
    ax.text(row.threshold+.035,3.05,r'$\tau=$'+f'{row.threshold:.3f}',fontsize=8.35)
    ax.set(xticks=np.arange(0,2.5,.4),xlim=(0,2.4),ylim=(-.5,25.2),
           yticks=range(0,25,6),ylabel='SNVs meeting cutoff',
           xlabel='Absolute score cutoff (AlleleDB)')
    minor(ax,2,3)
    ax=box(fig,304,20,195,80)
    legend(fig,[key(SKY,'Displaced'),key(MAGENTA,'Newly selected')],402,8,
           columnspacing=2.4,fontsize=8.4)
    labels=[]
    for i,k in enumerate(DATA):
        rec=get(cuts,set=k,budget=.01)
        labels.append(DATA[k]+f' ({int(rec.removed)})')
        for j,num in enumerate([rec.removed_correct,rec.new_correct]):
            x=i+.345*(j-.5)
            ax.bar(x,num,width=.32,color=[SKY,MAGENTA][j],lw=.5,edgecolor=['#376795','#832450'][j])
            ax.text(x,num+.45,str(int(num)),ha='center',va='bottom',fontsize=8.5)
    ax.set(xticks=range(3),xticklabels=labels,xlim=(-.58,2.58),ylim=(0,25.5),
           yticks=[0,5,10,15,20,25],ylabel='Directional hits',xlabel='Panel (replacements at 1%)')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)

    models=[('local','Focal only',DARK,(0,(3.2,1.5))),
            ('ratio','DeepAllele',AL,'solid'),('lp','LazyPass',AFTER,'solid')]
    handles=[inkline(l,c,s) for _,l,c,s in models]
    handles.append(Line2D([],[],marker='D',ls='none',mec='#853913',mfc=AFTER,
                          mew=.52,ms=4.6,label='LazyPass at 1%'))
    legend(fig,handles,262,137,columnspacing=2.,fontsize=8.5,handlelength=2.)
    for j,k in enumerate(DATA):
        x0=31+165*j
        panel(fig,x0-30,151,'cde'[j])
        ax=box(fig,x0,161,134,66)
        text(fig,x0+67,151,DATA[k],fontsize=9.2,ha='center')
        for model,_,color,ls in models:
            q=pr[(pr['set']==k)&(pr.model==model)]
            rec=get(top,set=k,model=model,budget=.01)
            q=q[q.k>=np.ceil(.005*rec.n)].sort_values('k')
            assert q.recall.is_monotonic_increasing
            np.testing.assert_allclose(q.n_correct/rec.positive,q.recall)
            np.testing.assert_allclose(q.n_correct/q.k,q.precision)
            ax.plot(100*q.recall,100*q.precision,color=color,ls=ls,lw=1.05 if model!='lp' else 1.3)
            if model=='lp':
                assert get(q,k=rec.selected).n_correct==rec.correct
                ax.plot(100*rec.recall,100*rec.value,'D',ms=4.3,mfc=color,mec='#853913',mew=.52)
        xmax=25 if k=='adastra' else 20
        ymax=40 if k=='adastra' else 100
        ax.set(xlim=(0,xmax),ylim=(0,ymax),xticks=np.arange(0,xmax+1,5),
               yticks=np.linspace(0,ymax,5),ylabel='Precision (%)' if j==0 else '',
               xlabel='Directional recall (%)')
        minor(ax,5,2)
    save(fig,'screening')


def tissue_name(t):
    names = {'adrenal_gland':'Adrenal gland', 'ascending_aorta':'Ascending aorta',
             'body_of_pancreas':'Pancreatic body', 'breast_epithelium':'Breast epithelium',
             'coronary_artery':'Coronary artery','esophagus_muscularis_mucosa':'Esophagus, muscle',
             'esophagus_squamous_epithelium':'Esophagus, epith.',
             'gastrocnemius_medialis':'Gastrocnemius',
             'gastroesophageal_sphincter':'GE sphincter',
             'heart_left_ventricle':'Left ventricle', 'lower_leg_skin':'Skin, lower leg',
             'omental_fat_pad':'Omental fat', 'Peyers_patch':'Peyer’s patch',
             'prostate_gland':'Prostate', 'right_atrium_auricular_region':'R. atrial appendage',
             'right_lobe_of_liver':'Liver, right lobe', 'sigmoid_colon':'Sigmoid colon',
             'suprapubic_skin':'Skin, suprapubic', 'thyroid_gland':'Thyroid',
             'tibial_nerve':'Tibial nerve', 'transverse_colon':'Transverse colon',
             'upper_lobe_of_left_lung':'Left upper lung lobe'}
    return names.get(t,t.capitalize())


def tissue_matrix():
    """Order tissues by weak-site concordance, then display both strata on identical pairs."""
    a=data('tissue_similarity').query('depth == 10')
    cells=a.pivot(index=['first','second'],columns='group',values='spearman')
    tissues=sorted(set(a['first'])|set(a['second']))
    n=len(tissues)
    assert n==28 and len(cells)==n*(n-1)//2
    index={v:i for i,v in enumerate(tissues)}
    weak=np.eye(n)
    strong=np.eye(n)
    for (x,y),r in cells.iterrows():
        i,j=index[x],index[y]
        weak[i,j]=weak[j,i]=r.weak
        strong[i,j]=strong[j,i]=r.strong
    assert np.isfinite(weak).all()
    cluster=linkage(squareform(1-weak),method='average',optimal_ordering=True)
    dd=dendrogram(cluster,no_plot=True)
    order=dd['leaves']
    ix=np.ix_(order,order)
    high=strong[ix]
    low=weak[ix]
    z=np.where(np.triu(np.ones_like(high),k=1),high,low)
    z[~np.isfinite(high)]=np.nan
    np.fill_diagonal(z,np.nan)
    assert np.isfinite(z).sum()==2*len(cells.dropna())
    return [tissues[i] for i in order],dd,z


def tissues():
    """Is measured CTCF imbalance concordant across tissues?"""
    tissues,tree,z=tissue_matrix()
    labels=[tissue_name(t) for t in tissues]
    rank=data('tissue_rank')
    fig=page(301)
    panel(fig,1,7,'a')
    panel(fig,315,7,'b')
    panel(fig,315,156,'c')
    x0,side,y0=85,218,42
    n=len(labels)
    text(fig,21,8,r'Lower triangle   $|D|<0.4$',fontsize=8.65)
    text(fig,175,8,r'Upper triangle   $|D|\geq 0.4$',fontsize=8.65)
    grey='#D8D8D8'
    legend(fig,[key(grey,'Excluded')],49,27,fontsize=8.2,handlelength=1.14)
    ax=box(fig,x0,17,side,23)
    for xx,yy in zip(tree['icoord'],tree['dcoord']):
        ax.plot(np.array(xx)/10.,yy,lw=.59,color='#292929')
    ax.set(xlim=(0,n),ylim=(0,1.03*max(max(y) for y in tree['dcoord'])))
    ax.set_axis_off()
    cmap=COVERS.with_extremes(bad=grey)
    ax=box(fig,x0,y0,side,side)
    norm=scale(fig,95,283,198,-.1,1,[-.1,0,.2,.4,.6,.8,1],cmap,h=5)
    assert np.nanmin(z)>=norm.vmin and np.nanmax(z)<=norm.vmax
    ax.pcolormesh(z,norm=norm,cmap=cmap,edgecolors='face',lw=.04)
    # A white square separates the two comparisons for each tissue.
    ax.bar(np.arange(n)+.5,np.ones(n),bottom=np.arange(n),width=1,
           color='white',edgecolor='white',lw=.12)
    ax.set(xlim=(0,n),ylim=(n,0),yticks=np.arange(n)+.5,yticklabels=labels,
           xticks=np.r_[.5,np.arange(3,n,4)+.5],xticklabels=[1,*range(4,n+1,4)])
    ax.tick_params(axis='x',length=1.65,direction='out',top=False,pad=1.1,labelsize=7.5)
    ax.tick_params(axis='y',right=False)
    # Number every fourth row to help the eye track the common order.
    for i in (0,*range(3,n,4)):
        text(fig,x0-79,y0+(i+.5)*side/n,str(i+1),color=GREY,fontsize=7.2,ha='center')
    ax.tick_params(axis='y',length=0,pad=3,labelsize=7.6)
    text(fig,79,286,r'Spearman $r_s$',ha='right',fontsize=8.6)

    ax=box(fig,378,173,119,96)
    for j,r in enumerate(rank.itertuples()):
        y=len(rank)-j-1
        end=100*r.value
        ax.barh(y,end,height=.65,color=EN if j==0 else '#A284BE')
        ax.text(end+2.4 if j else end-2.4,y,f'{r.right}/{r.n:,}',va='center',
                ha='left' if j else 'right',fontsize=8.,color=TYPE if j else 'white')
    ax.set(xlim=(0,100),ylim=(-.64,5.64),yticks=range(6),xticks=[0,25,50,75,100],
           yticklabels=[f'{r.first:,}–{r.last:,}' for r in rank.itertuples()][::-1],
           xlabel='Recurrent hits (%)')
    ax.tick_params(axis='y',length=0,pad=3)
    minor(ax,5,None)
    text(fig,349,156,'Rank',ha='center',fontsize=8.8)
    text(fig,438,156,'EN-TEx',ha='center',fontsize=9.)
    probs=data('tissue_recurrence')
    ax=box(fig,351,22,143,91)
    for j,depth in enumerate([10,20]):
        x=get(probs,group='all',depth=depth,minimum=2,metric='directional')
        for h,rate in enumerate([x.low,x.high]):
            z=j+.36*(h-.5)
            ax.bar(z,100*rate,width=.335,color=[BEFORE,AFTER][h])
            ax.text(z,100*rate+1,f'{100*rate:.1f}',ha='center',va='bottom',fontsize=8.1)
    ax.set(xticks=[0,1],xticklabels=[r'$\geq10$',r'$\geq20$'],xlim=(-.59,1.59),
           ylim=(0,62),yticks=range(0,61,15),ylabel='Both tissues positive (%)',
           xlabel='Reads per tissue')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,3)
    legend(fig,[key(BEFORE,r'$F<F_{1/2}$'),key(AFTER,r'$F\geq F_{1/2}$')],
           421,8,fontsize=8.4,columnspacing=1.5,handlelength=1.25)
    save(fig,'tissues')


def speed():
    """Time per window for all possible substitutions on one CPU core."""
    trials=data('scan_timing')
    fig=page(105,width=122)
    ax=box(fig,28,6,89,72)
    for key,label,col,marker in [('direct','Direct',EN,'s'),('cached','Cached',AL,'D'),
                                 ('update','Update',AFTER,'^')]:
        times=trials[trials.method==key].groupby('length').ms.median()
        ax.plot(times.index,times,color=col,marker=marker,ms=3.0,lw=1.,mew=.4)
        i=1 if key!='update' else 2
        ax.annotate(label,(times.index[i],times.iloc[i]),color=col,fontsize=7.4,
                    xytext={'direct':(-10,4),'cached':(13,-4.6),'update':(0,-6)}[key],
                    textcoords='offset points',ha='center',va='bottom' if key=='direct' else 'top')
    ax.set(xscale='log',yscale='log',xlim=(54,595),ylim=(.0027,10),
           xticks=[64,128,256,510],xticklabels=[64,128,256,510],xlabel='Window (bp)',
           yticks=[.01,.1,1,10],yticklabels=['.01','.1','1','10'])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=7.5,pad=1.6,length=2.)
    text(fig,7.35,43,'Time (ms)',fontsize=8.,rotation=90,ha='center')
    ax.xaxis.label.set_fontsize(8.)
    save(fig,'speed')


def flanks():
    """Observed distance frequencies and the motif-order controls."""
    df = data('placement_distance')
    controls, spec = data('decoys'),data('specificity')
    fig = page(144)
    panel(fig,1,7,'a')
    ax = box(fig,29,19,161,94)
    for j,key in enumerate(PANELS):
        h = df[df['set']==key].sort_values('first')
        mid = (h['first']+h['last']+1)/2
        val = 100*h.sufficient/h.n
        ax.bar(mid+(j-.5)*4.3,val,width=4.25,color=[EN,AL][j],lw=.6,
               edgecolor=['#493154','#11605E'][j],label=DATA[key])
    ax.set(xlim=(8,103),ylim=(0,22),xticks=np.arange(10,101,10),
           xlabel='Distance to strongest match (bp)',yticks=[0,5,10,15,20],
           ylabel='Variants (%)')
    minor(ax,None,2)
    legend(fig,ax.get_legend_handles_labels()[0],108,8)
    for i,k in enumerate(PANELS):
        x0 = 233+138*i
        panel(fig,x0-22,7,'bc'[i])
        text(fig,x0+63,7,DATA[k],ha='center',fontsize=8.7)
        ax = box(fig,x0,19,125,94)
        values = controls[controls['set']==k].delta.to_numpy()
        assert len(values)==199
        hist, edges = np.histogram(values,np.arange(-.30,.285,.015))
        assert hist.sum()==199
        ax.bar(edges[:-1],hist,width=.015,color=SKY,edgecolor=DARK,lw=.47,align='edge')
        r = get(spec,set=k,term='real_minus_focal')
        ax.axvline(r.value,color=MAGENTA,lw=1.12)
        ax.text(r.value-.009 if not i else r.value+.01,35,'Fitted',color=MAGENTA,
                ha='right' if not i else 'left',va='center',fontsize=8.1)
        ax.set(xlim=(-.31,.29),ylim=(0,39),yticks=[0,10,20,30],xticks=[-.2,0,.2],
               xlabel='Log likelihood gain (nats)',ylabel='Shuffles' if not i else '')
        minor(ax)
    save(fig,'flanks')


def attenuation():
    """Do the two studies agree on sensitive bases and observed allele fractions?"""
    pos=data('flank_substitutions')
    dose=data('placement_dose')
    fig=page(170)
    panel(fig,1,8,'a')
    panel(fig,259,8,'b')
    legend(fig,[inkline('EN-TEx (30)',EN),inkline('AlleleDB (100)',AL,(0,(4,1.7)))],
           138,8,fontsize=8.35)
    ax=box(fig,32,22,211,117)
    for code,ls in zip(PANELS,['solid',(0,(4,1.7))]):
        v=pos[pos['set']==code]
        ax.plot(v.column,100*v.other_mean,color=COHORT[code],ls=ls,lw=1.37)
    ax.set(xlim=(.5,19.5),ylim=(0,71),xticks=np.arange(1,20),yticks=np.arange(0,61,15),
           ylabel=r'Change (% of $|D|$)',xlabel='Position in shared motif')
    ax.tick_params(axis='x',length=2.2,pad=2.25)
    minor(ax,None,3)
    agg=pos[pos['set']=='pooled'].nlargest(3,'other_mean')
    for j in agg.column:
        mx=pos[pos.column==j].other_mean.max()
        ax.text(j,100*mx+1.6,str(int(j)),ha='center',va='bottom',fontsize=8.35)
    ax=box(fig,303,22,193,99)
    legend(fig,[key(COHORT[k],DATA[k]) for k in PANELS],395,8,fontsize=8.35)
    baseline(ax,3.5,True)
    for i,k in enumerate(PANELS):
        v=dose[dose['set']==k].sort_values('left')
        assert np.array_equal(v.left,[-np.inf,-4,-2,-1,0,1,2,4])
        ax.bar(np.arange(8)+(i-.5)*.37,100*v.value,width=.348,color=COHORT[k])
        text(fig,300,138+10*i,DATA[k],ha='right',color=COHORT[k],fontsize=7.6)
        for j,r in enumerate(v.itertuples()):
            text(fig,303+193/8*(j+.5),138+10*i,str(r.n),ha='center',
                 color=COHORT[k],fontsize=7.9)
    ax.axhline(50,color='#3A3A3A',lw=.64,ls=(0,(3,2)))
    ax.set(xlim=(-.5,7.5),ylim=(0,84),yticks=np.arange(0,81,20),xticks=np.arange(.5,7),
           xticklabels=['1/16','1/4','1/2','1','2','4','16'],ylabel='Favored reads (%)')
    ax.tick_params(axis='x',pad=1.55,length=3.)
    minor(ax,None,2)
    text(fig,400,162,r'Shared affinity, $F/F_{1/2}$',fontsize=8.9,ha='center')
    save(fig,'attenuation')


def concordance():
    """Observed attenuation by tissue, across-tissue ranks and annotation dependence."""
    a=data('tissue_detail')
    a['delta']=100.*(a.mean1-a.mean0)
    a=a.sort_values('delta',ascending=False)
    pair=data('tissue_similarity').query('depth==10')
    corr=pair.pivot(index=['first','second'],columns='group',values='spearman').dropna()
    part=data('depth_panels')
    fig=page(290)
    panel(fig,1,7,'a')
    panel(fig,276,7,'b')
    panel(fig,276,150,'c')
    labels=[tissue_name(r.tissue)+f'  ({r.n0}, {r.n1})' for r in a.itertuples()]
    text(fig,109,8,'Tissue  (below, at/above)',ha='right',fontsize=8.4)
    text(fig,191,8,'Mean favored read share',ha='center',fontsize=8.9)
    ax=box(fig,114,19,146,241)
    ax.barh(np.arange(len(a)),a.delta,color=np.where(a.delta<0,AFTER,BEFORE),height=.77)
    ax.axvline(0,color='#444444',lw=.66)
    ax.set(xlim=(-23,11),ylim=(-.73,len(a)-.27),yticks=np.arange(len(a)),yticklabels=labels,
           xticks=[-20,-15,-10,-5,0,5,10],xlabel='At/above minus below (points)')
    ax.tick_params(axis='y',length=0,pad=3.4,labelsize=7.55)
    minor(ax,5,None)
    ax=box(fig,319,20,178,90)
    for group,col in [('weak','#518CC8'),('strong','#C44B48')]:
        vals=corr[group]
        assert np.all(vals.between(0,1))
        edges=np.linspace(0,1,21)
        ax.hist(vals,bins=edges,color=col,edgecolor='white',lw=.5)
    ax.set(xlim=(0,1),xticks=np.arange(0,1.1,.2),yticks=np.arange(0,141,35),ylim=(0,140),
           xlabel=r'Spearman $r_s$ across tissues',ylabel='Tissue pairs')
    minor(ax,2,None)
    legend(fig,[key('#518CC8',r'$|D|<0.4$'),key('#C44B48',r'$|D|\geq0.4$')],
           405,8,fontsize=8.65,columnspacing=1.65)
    ax=box(fig,319,166,178,94)
    for i,label in enumerate(['both','outside']):
        sub=part[(part['set']==label)&~((part.start==20)&(part.end>100))]
        ax.plot(range(4),sub.value,color=[DARK,AFTER][i],ls=['solid','dashed'][i],lw=1.35,
                marker=['s','^'][i],ms=4.65,mew=.9,mfc=[DARK,'white'][i])
    ax.set(xlim=(-.43,3.43),ylim=(0,.4),xticks=range(4),yticks=[0,.1,.2,.3,.4],
           yticklabels=['0','0.1','0.2','0.3','0.4'],xticklabels=['10–19','20–49','50–99',r'$\geq100$'],
           ylabel=r'Weighted correlation, $r_\mathrm{w}$',xlabel='Total reads per variant')
    ax.tick_params(axis='x',length=0)
    minor(ax,None,2)
    legend(fig,[inkline('CTCF annotation',DARK,marker='s',ms=3.45),
                inkline('Outside',AFTER,'dashed',marker='^',ms=4.,mfc='white')],
           405,150,fontsize=8.35,columnspacing=1.2,handlelength=1.92)
    save(fig,'concordance')


FIGURES = [counts, matrix, landscape, transfer, screening, tissues, speed, flanks,
           attenuation, concordance]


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
