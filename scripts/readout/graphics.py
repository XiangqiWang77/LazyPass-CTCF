"""Vector artwork built only from shipped aggregate tables, in printing points."""
from __future__ import annotations
import argparse
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from .ink import (np, pd, plt, INK, BLUE, NAVY, CYAN, ICE, GOLD, AMBER, ORANGE,
                  RUST, BROWN, RULE, GREY, PALE, BASE, AA, WIDTH,
                  page, box, text, panel, data, get, logo, save, baseline)

NAMES={'caduceus-ps-131k':'Caduceus-PS','caduceus-ph-131k':'Caduceus-PH',
       'hyenadna-medium-160k':'HyenaDNA','nt-v2-500m-ms':'NT-v2',
       'dnabert2-117m':'DNABERT-2','evo2-1b-base':'Evo 2'}
G = {'both':'Held-out chromosomes','replicate':'Disjoint windows',
     'outside':'Other CTCF sites','alleledb':'AlleleDB'}
HEAD = ('tied_offset','tied_reference','tied')
MODELS = ('offset','reference','separate')
LONG = ('Shared slope','By reference base','By substitution')
COLORS=(BLUE,AMBER,RUST)
MARKS=('o','s','D')
RATES=LinearSegmentedColormap.from_list('strength',['#F3FAFD',ICE,CYAN,BLUE,NAVY],257)
WARM=LinearSegmentedColormap.from_list('density',['white',GOLD,AMBER,RUST,BROWN],257)
RX=r'Weighted correlation, $r_{\mathrm{w}}$'


def title(fig,x,y,letter,head):
    panel(fig,x,y,letter)
    text(fig,x+14,y+.15,head,fontsize=9.35,fontweight='bold')


def key(fig,x,y,color,label,marker=None,ls='-',lw=1.3,size=7.85,span=14):
    ax=box(fig,x,y-4,span,8,True)
    ax.plot([.5,span-.5],[4,4],color=color,lw=lw,ls=ls)
    if marker:
        ax.plot(span/2,4,marker,ms=4.6,mec='white',mew=.45,mfc=color)
    text(fig,x+span+3,y,label,fontsize=size)


def glyph(ax,x,y,color,j=0,ms=5.7):
    ax.plot(x,y,ls='none',marker=MARKS[j%3],mfc=color,mec='white',mew=.6,
            ms=ms if j==0 else ms*.92,zorder=4,clip_on=False)


def matrix(ax,z,labels,order,*,limit=.41):
    ax.pcolormesh(np.arange(z.shape[1]+1)-.5,np.arange(z.shape[0]+1)-.5,z,
                  vmin=0.,vmax=limit,cmap=RATES,edgecolor='none')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    for i,row in enumerate(z):
        for j,v in enumerate(row):
            if np.isfinite(v):
                ax.text(j,i,labels(i,j,v),ha='center',va='center',fontsize=7.6,
                        color=('white' if v>limit*.65 else INK),fontweight='bold')
            else:
                ax.text(j,i,'–',ha='center',va='center',color=RULE,fontsize=10)
    ax.set(xticks=range(len(order)),xticklabels=order,yticks=range(len(order)),yticklabels=order)
    ax.set_xticks(np.arange(.5,len(order)),minor=True)
    ax.set_yticks(np.arange(.5,len(order)),minor=True)
    ax.grid(True,which='minor',color='white',lw=1.2)
    ax.tick_params(which='both',length=0,pad=3.5)
    for tick in ax.get_xticklabels()+ax.get_yticklabels():
        tick.set_fontweight('bold')
        tick.set_fontsize(9.)
    for s in ax.spines.values():s.set_visible(False)


def motif():
    """Illustrate base preference with the actual fixed matrix used for fitting."""
    import json
    from lazypass.context import FILE
    profile=np.array(json.loads(FILE.read_text())['matrices']['H11'])
    fig=page(75,122)
    ax=box(fig,20,6,99,42)
    logo(ax,profile)
    ax.set(xticks=[1,5,10,15,19],xlabel='Motif position')
    ax.tick_params(labelsize=7.25,length=2.25,top=False,right=False)
    ax.set_ylabel('Bits',fontsize=7.6,labelpad=1)
    ax.set_xlabel('Motif position',fontsize=7.75,labelpad=1.6)
    for side in ['right','top']:
        ax.spines[side].set_visible(False)
    save(fig,'motif')


def specificity():
    """Compare model predictions with the same data on two interpretable axes."""
    fig=page(177)
    title(fig,0,9,'a','Change in the CTCF motif')
    title(fig,261,9,'b','Length of the alternate run')
    for x,name,c,m,ls in [(98,'Observed',INK,'o','-'),(191,'Original LazyPass',BLUE,'s','--'),
                          (319,'LazyPass-CTCF',RUST,'D','-')]:
        key(fig,x,26,c,name,m,ls,size=8.)
    aa=data('context_direction').query("panel=='both'").sort_values('level')
    bb=data('context_lengths').query("panel=='both'").sort_values('level')
    for i,(x,d) in enumerate([(39,aa),(297,bb)]):
        ax=box(fig,x,48,200,96)
        ax.set(ylim=(-1.8,1.0),yticks=[-1.5,-1,-.5,0,.5,1],
               yticklabels=['−1.5','−1','−0.5','0','0.5','1'],
               ylabel='Mean log (ALT / REF)',xticks=d.level)
        if i==0:
            ax.set(xlim=(-3.48,3.48),xticklabels=['Large','Mid','Small','Stable','Small','Mid','Large'],
                   xlabel='← Weaker motif          Stronger motif →')
        else:
            ax.set(xlim=(-.46,7.46),xticklabels=['1','2','3','4','5','6–7','8–9','10+'],
                   xlabel='Identical bases after substitution')
        ax.tick_params(axis='x',pad=4.,labelsize=7.35)
        baseline(ax)
        for u in d.itertuples():
            ax.text(u.level,1.045,f'{u.n:,}',fontsize=7.15,color=GREY,
                    ha='center',va='bottom',transform=ax.get_xaxis_transform())
        ax.text(-.045,1.045,'n',ha='right',va='bottom',fontsize=7.55,fontstyle='italic',
                color=GREY,transform=ax.transAxes)
        r=d.level.to_numpy()
        ax.plot(r,d.tied,'s--',color=BLUE,ms=4.6,mec=BLUE,mfc='white',mew=1,lw=1.25)
        ax.plot(r+.068,d.context,marker='D',color=RUST,mfc=ORANGE,mec=RUST,ms=4.7,mew=.67,lw=1.55)
        ax.errorbar(r-.068,d.y,yerr=d.y_se,color=INK,lw=1.03,elinewidth=.9,capsize=2.45,
                    marker='o',ms=4.1,mec=INK,mfc=INK,mew=.8,zorder=5)
    save(fig,'specificity')


def fitting():
    fig=page(167)
    title(fig,0,9,'a','Penalty selection')
    title(fig,208,9,'b','Six frozen genome models')
    val=data('validation').query("encoder=='extended' and model=='tied'")
    trial=data('context_validation')
    ax=box(fig,39,34,147,102)
    for j,(s,label,col,marker,ls) in enumerate([
            (val,'Original',BLUE,'s','--'),
            (trial[trial.model=='fixed'],'Motifs + runs',AMBER,'^','-.'),
            (trial[trial.model=='context'],'LazyPass-CTCF',RUST,'D','-')]):
        x=np.log10(s.penalty.to_numpy())
        y=s.mse.to_numpy()
        ax.plot(x,y,lw=1.4,color=col,ls=ls,label=label)
        k=y.argmin()
        ax.plot(x[k],y[k],marker=marker,ms=5.2,mec=col if j<2 else BROWN,
                mfc='white' if j<2 else RUST,mew=1.,zorder=4)
    ax.set(xlim=(-2.35,9.35),xticks=[-2,0,2,4,6,8],ylim=(.41,.525),
           yticks=[.42,.44,.46,.48,.5,.52],ylabel='Validation MSE',xlabel=r'Ridge penalty, $\log_{10}\lambda$')
    ax.legend(loc='upper center',bbox_to_anchor=(.62,.976),ncol=1,fontsize=7.1,handlelength=1.9,
              labelspacing=.32,borderaxespad=.2)
    a=data('encoders').query("panel=='test'")
    e=data('context_encoders').query("model=='context'")
    for j,(left,lab) in enumerate([(213,'Shared'),(281,'Substitution'),(367,'CTCF features')]):
        key(fig,left,26,(NAVY,BLUE,RUST)[j],lab,MARKS[j],ls='none',span=9,size=7.65)
    ax=box(fig,278,40,218,96)
    order=list(NAMES)
    for i,enc in enumerate(order):
        v=[get(a,encoder=enc,model=m).wr for m in ('offset','separate')]
        v.append(get(e,encoder=enc).wr)
        ax.plot([v[0],v[-1]],[i,i],color=RULE,lw=1.18,zorder=1)
        for j,p in enumerate(v):
            glyph(ax,p,i,(NAVY,BLUE,RUST)[j],j,ms=6.45)
        ax.text(v[2]+.013,i,f'{v[2]:.3f}',va='center',ha='left',fontsize=7.45,color=BROWN)
    ax.set(xlim=(0,.423),ylim=(5.6,-.6),xticks=[0,.1,.2,.3,.4],yticks=range(6),
           yticklabels=[NAMES[s] for s in order],xlabel='Weighted correlation')
    ax.tick_params(axis='y',length=0,pad=4.)
    save(fig,'fitting')


def stability():
    fig=page(174)
    d=data('context_changes').query("panel=='both'")
    for i,(left,model,label) in enumerate([(28,'tied','Original LazyPass'),(172,'context','LazyPass-CTCF')]):
        title(fig,left-28,9,'ab'[i],label)
        a=box(fig,left,28,110,110)
        u=d[d.model==model].set_index('substitution').wr
        z=np.array([[np.nan if x==y else u[x+'>'+y] for y in AA] for x in AA])
        matrix(a,z,lambda i,j,v:f'{v:.2f}',list(AA),limit=.55)
        a.set(xlabel='Alternate base',ylabel='Reference base')
    cax=box(fig,292,48,6.5,90)
    fig.colorbar(plt.cm.ScalarMappable(Normalize(0,.55),RATES),cax=cax,
                 ticks=[0,.1,.2,.3,.4,.5]).solids.set_rasterized(False)
    cax.tick_params(labelsize=7.2,length=2.25,pad=2.)
    text(fig,296,36,r'$r_{\rm w}$',ha='center',fontsize=8.6)
    title(fig,327,9,'c','Effect of frozen features')
    s=data('context_holdout_changes').query("against=='fixed' and type!='rotation'")
    s=s[s.type.isin(['chromosome','donor'])]
    ax=box(fig,368,28,124,110)
    labels=[]
    baseline(ax,vertical=True)
    ax.axhline(4.5,lw=.75,color=RULE,ls=':')
    for i,row in enumerate(s.itertuples()):
        donor=row.type=='donor'
        c=RUST if donor else BLUE
        ax.errorbar(row.delta,i,xerr=row.delta_se,color=c,elinewidth=1.07,
                    marker='D' if donor else 'o',mew=.87,ms=4.15,capsize=2.3)
        labels.append(('Donor ' if donor else 'Fold ')+str(row.index))
    ax.set(xlim=(-.017,.037),ylim=(8.6,-.6),xticks=[-.01,0,.01,.02,.03],
           xticklabels=['−.01','0','.01','.02','.03'],yticks=range(len(labels)),
           yticklabels=labels,xlabel=r'Change in $r_{\rm w}$')
    ax.tick_params(axis='y',length=0,pad=3,labelsize=7.1)
    save(fig,'stability')


def flanks():
    fig=page(200)
    d=data('flanks')
    for col,(left,group,s) in enumerate([(37,'A>C',r'A$\rightarrow$C and T$\rightarrow$G'),
                                     (296,'C>G',r'C$\rightarrow$G and G$\rightarrow$C')]):
        q=d[d.pair==group]
        t=q[q.group=='lowest'].sort_values('position')
        title(fig,left-35,9.5,'ab'[col],s)
        text(fig,left+204,9.5,f'{t.n.iloc[0]:,} of {q.n.max():,} SNVs',ha='right',color=GREY)
        ax=box(fig,left,24,202,45)
        logo(ax,t[list(AA)].to_numpy(),counts=True,probability=True)
        ax.tick_params(left=True,right=False)
        for a in ax.spines.values():a.set_visible(False)
        ax=box(fig,left,80,202,74)
        ax.set(xlim=(-10.55,10.55),xticks=[-10,-5,0,5,10],
               xlabel='Position relative to SNV (bp)',ylim=(0,100),yticks=[0,25,50,75,100],
               ylabel=group[-1]+' frequency (%)')
        ax.axvspan(-.5,.5,fc=PALE,ec='none',zorder=-3)
        for j,(label,color,ls) in enumerate([('all',GREY,(0,(3,2))),('lowest',RUST,'-'),('skewed',BLUE,'-')]):
            a=q[q.group==label]
            for mask in (a.position<0,a.position>0):
                f=a[mask]
                ax.plot(f.position,100*f[group[-1]]/f.n,ls=ls,color=color,lw=1.13,
                        marker=[None,'D','o'][j],mew=.35,mec='white',ms=3.05)
    for x,c,s,mark,ls in [(79,GREY,'All tested SNVs',None,'--'),(186,RUST,'Lowest 10% of scores','D','-'),
                           (304,BLUE,'Strong reference skew','o','-')]:
        key(fig,x,192,c,s,mark,ls)
    save(fig,'flanks')


def step(ax,z,group,color,ls):
    t=z[(z.group==group)&(z.measure=='y')]
    ax.step(t.threshold,t.fraction*100,where='post',lw=1.32,color=color,ls=ls)


def runs():
    fig=page(176)
    title(fig,1,9.5,'a','Alternate run length')
    title(fig,162,9.5,'b','Read ratios')
    title(fig,301,9.5,'c','ATAC-seq')
    title(fig,417,9.5,'d','DNase-seq')
    a=data('run_length')
    ax=box(fig,33,41,119,103)
    for j,(tag,c,mk) in enumerate([('both',RUST,'D'),('replicate',BLUE,'o')]):
        z=a[(a.allele=='alt')&(a.panel==tag)]
        pos=np.arange(len(z))-.08+j*.16
        ax.errorbar(pos,z.neg_fraction*100,yerr=z.neg_fraction_se*100,
                    marker=mk,ms=4.6,mec='white',mew=.3,lw=1.14,elinewidth=.74,
                    color=c,capsize=2.1,capthick=.75)
    ax.set(xlim=(-.52,7.62),ylim=(-2,50),xticks=range(8),yticks=[0,10,20,30,40,50],
           xticklabels=['1','2','3','4','5','6–7','8–9','≥10'],
           xlabel='Identical bases in a row',ylabel='Strong reference skew (%)')
    ax.tick_params(axis='x',labelsize=7.05)
    key(fig,10,26,RUST,'Test','D')
    key(fig,56,26,BLUE,'Disjoint windows','o')
    ec=data('distribution')
    ax=box(fig,196,41,94,103)
    z=ec[ec.panel=='both']
    for cat,c,ls in [('short',NAVY,'--'),('long',ORANGE,'-')]:
        step(ax,z,cat,c,ls)
    ax.axvline(-2,color=GREY,lw=.8,ls=':')
    ax.set(xlim=(-5,2.5),ylim=(-2,103),xticks=[-4,-2,0,2],yticks=[0,25,50,75,100],
           xlabel='Log (ALT / REF)',ylabel='Cumulative fraction (%)')
    key(fig,168,26,NAVY,'1–5 bases',ls='--')
    key(fig,230,26,ORANGE,'6+ bases')
    tab=data('context_matched')
    key(fig,332,26,ORANGE,'CTCF','D',ls='none',size=8.)
    key(fig,396,26,BLUE,'Accessibility','o',ls='none',size=8.)
    groups=['loss','gain','long']
    for j,assay in enumerate(['ATAC','DNase']):
        ax=box(fig,342+84*j,41,74,103)
        ax.axvline(50.,lw=.78,ls=':',color=GREY)
        for i,group in enumerate(groups):
            t=get(tab,assay=assay,panel='both',group=group)
            frac=100*np.array([t.ctcf,t.control])
            if group=='gain':
                frac=100-frac
            ax.plot(frac,[i,i],color=GREY,lw=1.0,zorder=2)
            ax.plot(frac[1],i,marker='o',ms=5.5,mfc=BLUE,mew=.5,mec='white',ls='none')
            ax.plot(frac[0],i,marker='D',ms=5.1,mfc=ORANGE,mew=.35,mec='white',ls='none')
        ax.set(xlim=(31,74),ylim=(2.5,-.5),yticks=range(3),xticks=[35,50,65],
               yticklabels=['Motif loss','Motif gain','Long run'] if j==0 else [])
        ax.tick_params(axis='y',labelsize=7.55,pad=2,length=0)
        ax.tick_params(axis='x',labelsize=7.7)
    text(fig,420,167,'Reference reads (%)',ha='center',fontweight='bold',fontsize=8.4)
    save(fig,'runs')


def shortlists():
    """Scaled overlap, empirical read-ratio violins and cumulative true positives."""
    from matplotlib.patches import Circle
    fig=page(165)
    v=data('overlap')
    k=get(v,panel='both',fraction=.01,method='both')
    title(fig,0,9,'a',f'Two lists of {k.budget:,.0f} SNVs')
    title(fig,156,9,'b','Read imbalance')
    title(fig,310,9,'c','Yield at a fixed review budget')
    x=np.linspace(0.,1.,10001)
    f=2*(np.arccos(x)-x*np.sqrt(1-x*x))/np.pi
    radius=34
    offset=radius*x[np.argmin(abs(f-k.n/k.budget))]
    ax=box(fig,0,19,146,138,True)
    for i,(name,c,col) in enumerate([('tied',NAVY,CYAN),('motif',BROWN,GOLD)]):
        s=get(v,panel='both',fraction=.01,method=name)
        p=73+(-1 if not i else 1)*offset
        ax.add_patch(Circle((p,63),radius,fc=col,ec='none',alpha=.36))
        ax.add_patch(Circle((p,63),radius,fc='none',ec=c,lw=1.03))
        ax.text(p,57,f'{s.n-k.n:.0f}',fontsize=12.4,fontweight='bold',ha='center',va='center',color=c)
        ax.text(p,71,'unique',fontsize=8.,ha='center',va='center',color=c)
        ax.text(p,110,['Original','Motif'][i],color=c,fontsize=8.5,fontweight='bold',
                ha='center',va='center')
        ax.text(p,123,f'{s.long:.0f} long runs',fontsize=7.75,ha='center',va='center')
    ax.plot([73,73],[18,61],lw=.85,color=GREY)
    ax.text(73,8,f'{k.n:.0f} shared',ha='center',va='center',fontsize=8.35,fontweight='bold')
    z=data('context_density').query("panel=='both'")
    a=box(fig,184,29,115,106)
    baseline(a,-2.)
    for i,(model,c,col) in enumerate([('tied',NAVY,CYAN),('motif',BROWN,GOLD),('context',BROWN,ORANGE)]):
        r=z[z.model==model].sort_values('x')
        y,den=r.x.to_numpy(),r.density.to_numpy()
        lo,hi=np.where(den>1e-4)[0][[0,-1]]
        y,den=y[max(0,lo-1):hi+2],den[max(0,lo-1):hi+2]
        w=.424*den/den.max()
        a.fill_betweenx(y,i-w,i+w,facecolor=col,edgecolor=c,lw=.82,alpha=.90)
        row=r.iloc[0]
        a.plot([i]*2,[row.q1,row.q3],lw=2.,color=INK)
        a.plot(i,row['median'],'o',ms=4.3,mec=INK,mew=.68,mfc='white')
    a.set(xlim=(-.59,2.59),ylim=(-6.65,6.65),xticks=[0,1,2],xticklabels=['Original','Motif','LP-CTCF'],
          ylabel='Log (ALT / REF)',yticks=[-6,-4,-2,0,2,4,6])
    a.tick_params(axis='x',labelsize=7.5,pad=4.)
    q=data('context_yield').query("panel=='both' and budget%25==0")
    ax=box(fig,342,48,150,87)
    for m,label,c,ls,x,y,marker in [('tied','Original',BLUE,'--',343,26,'s'),
             ('motif','Motif',AMBER,'-.',418,26,'^'),
             ('context','LP-CTCF',RUST,'-',343,38,'D'),
             ('cnn','Paired CNN',NAVY,':',418,38,'o')]:
        d=q[q.model==m].sort_values('budget')
        ax.plot(d.budget,d.cases,color=c,lw=1.42,ls=ls,marker=marker,ms=3.8,mec='white',
                mew=.4,markevery=(3,4),zorder=5 if m=='context' else 3)
        key(fig,x,y,c,label,marker,ls=ls,size=7.5,span=14)
    ax.set(xlim=(0,511),xticks=np.arange(0,501,100),ylim=(0,60),yticks=[0,15,30,45,60],
           xlabel='SNVs reviewed',ylabel='Strong skews found')
    save(fig,'shortlists')


def dense():
    """Strand-aligned mutagenesis maps. Both panels use the same score scale."""
    fig=page(187)
    panels=[('context_motif_profile',33,200,'CTCF motif','Motif position'),
            ('context_gap_profile',266,198,'Interrupted C or G run','Distance from interruption (bp)')]
    cmap=LinearSegmentedColormap.from_list('edits',
            [INK,NAVY,BLUE,CYAN,ICE,'white',GOLD,AMBER,ORANGE,RUST,BROWN],257)
    cmap.set_bad('#D2D6D9')
    for i,(name,left,width,label,xtitle) in enumerate(panels):
        d=data(name)
        freq=d.pivot(index='position',columns='base',values='reference_count')[list(AA)]
        n=int(freq.sum(axis=1).iloc[0])
        title(fig,left-31,9,'ab'[i],label)
        text(fig,left+width-(16 if not i else 1),9,f'n = {n:,}',color=GREY,ha='right',fontsize=7.65)
        ax=box(fig,left,24,width,48)
        logo(ax,freq.to_numpy(),counts=True,probability=True)
        ax.tick_params(right=False)
        for side in ['top','right']:
            ax.spines[side].set_visible(False)
        a=d.pivot(index='base',columns='position',values='mean').loc[list(AA)]
        ax=box(fig,left,85,width,70)
        heat=ax.pcolormesh(np.arange(len(freq)+1)-.5,np.arange(5)-.5,a.to_numpy(),
                           cmap=cmap,vmin=-1.75,vmax=1.75,edgecolor='white',linewidth=.33)
        ax.invert_yaxis()
        t,l=([0,5,10,15,20],['−10','−5','0','5','10']) if i else ([0,4,9,14,18],['1','5','10','15','19'])
        ax.set(xticks=t,xticklabels=l,yticks=range(4),yticklabels=list(AA),
               ylabel='Alternate base',xlabel=xtitle)
        ax.tick_params(length=0,which='both',pad=3.05)
        if i:
            ax.add_patch(Rectangle((9.5,.5),1.,1.,fill=False,lw=1.18,ec=RUST))
        for s in ax.spines.values():
            s.set_linewidth(.67)
    cax=box(fig,471,85,5.8,70)
    fig.colorbar(heat,cax=cax,ticks=[-1.5,-.75,0,.75,1.5]).solids.set_rasterized(False)
    cax.tick_params(labelsize=7.1,pad=2,length=2.1)
    cax.set_yticklabels(['−1.5','−0.75','0','0.75','1.5'])
    text(fig,483,76,'Score',fontsize=7.35,ha='center')
    save(fig,'dense')


def speed():
    """Median wall times and ranges for complete maps of the same windows."""
    fig=page(100,122)
    data_ms=data('context_timing')
    ax=box(fig,39,12,77,60)
    names=['original','context','paired']
    colors=[BLUE,ORANGE,NAVY]
    for i,(model,c) in enumerate(zip(names,colors)):
        ms=data_ms[model+'_ms'].to_numpy()
        med=float(np.median(ms))
        ax.hlines(i,ms.min(),ms.max(),lw=1.05,color=c)
        ax.plot(med,i,marker=('s','D','o')[i],ms=5.0,mec='none',mfc=c,ls='none',zorder=4)
        ax.text(med*(.55 if i==2 else 1.83),i,f'{med:,.0f}' if med>=100 else f'{med:.1f}',
                ha='right' if i==2 else 'left',va='center',fontsize=7.35,color=c,fontweight='bold')
    ax.set(xscale='log',xlim=(7,8200),ylim=(2.55,-.55),yticks=range(3),
           yticklabels=['Original','LP-CTCF','Paired'],xticks=[10,100,1000],xticklabels=['10','100','1,000'])
    ax.tick_params(axis='x',labelsize=7.3)
    ax.tick_params(axis='y',length=0,pad=2.,labelsize=7.1)
    ax.minorticks_off()
    ax.set_xlabel('Time (ms)',fontsize=7.7)
    save(fig,'speed')


def sensitivity():
    fig=page(177)
    title(fig,1,9.5,'a','Choice of layer')
    title(fig,162,9.5,'b','Effect of pretraining')
    title(fig,349,9.5,'c','Test chromosomes')
    layers=data('layers')
    init=data('pretraining')
    left=box(fig,33,42,110,102)
    middle=box(fig,197,42,109,102)
    for j,keyname in enumerate(MODELS):
        key(fig,(18,100,206)[j],26,COLORS[j],('Shared','By reference','By substitution')[j],
            MARKS[j],span=12,size=8.25)
        part=layers[layers.model==keyname]
        params=dict(lw=1.3,color=COLORS[j],marker=MARKS[j],mec='white',mew=.5,ms=5.2)
        left.plot(part.layer,part.wr,**params)
        row=get(init,panel='both',model=('tied_offset','tied_reference','tied')[j])
        xx=np.array([0.,1.])+(j-1)*.056
        middle.plot(xx,[row.initialized,row.pretrained],**params)
        middle.errorbar(xx[0],row.initialized,yerr=row.seed_sd,capsize=2.1,
                        lw=.9,color=COLORS[j],fmt='none')
    for ax in [left,middle]:
        ax.set(ylim=(-.022,.207),yticks=[0,.05,.1,.15,.2],ylabel=RX)
        baseline(ax)
    left.set(xlim=(7,17),xticks=[8,12,16],xlabel='Caduceus-PS layer')
    middle.set(xlim=(-.25,1.25),xticks=[0,1],xticklabels=['Random','Pretrained'],xlabel='Frozen weights')
    middle.tick_params(axis='x',labelsize=8.1)
    f=data('fold_contrasts').query("against=='offset'")
    ax=box(fig,380,42,113,102)
    for i,r in enumerate(f.itertuples()):
        ax.errorbar(r.delta,i,xerr=r.delta_se,color=BLUE,lw=1.05,capsize=2.8,capthick=.9)
        glyph(ax,r.delta,i,NAVY,2,6.)
    baseline(ax,vertical=True)
    ax.set(xlim=(-.018,.194),ylim=(4.55,-.55),xticks=[0,.05,.1,.15],
           yticks=range(5),yticklabels=f.chromosomes,xlabel=r'Gain in $r_{\mathrm{w}}$')
    ax.tick_params(axis='y',length=0,pad=4.,labelsize=8.05)
    text(fig,436,26,'Change minus shared',ha='center',fontsize=8.3,color=GREY)
    save(fig,'sensitivity')


def thresholds():
    fig=page(159)
    t=data('runs')
    for i,tag in enumerate(('both','replicate','outside','alleledb')):
        x=1+i*126
        title(fig,x,9.55,'abcd'[i],['EN-TEx test','Disjoint windows','Other CTCF sites','AlleleDB'][i])
        a=t[(t.panel==tag)&(t.comparison=='alt_run')&(t.matched==0)].sort_values('threshold')
        ax=box(fig,x+(29 if i else 32),37,90,92)
        for j,(col,c) in enumerate([('base',BLUE),('rate',RUST)]):
            ax.errorbar(-a.threshold,100*a[col],yerr=100*a[col+'_se'],lw=1.2,capsize=2.1,
                        elinewidth=.76,marker=['o','D'][j],mec='white',mew=.35,ms=4.35,color=c)
        ax.set(xlim=(-3.2,-.8),xticks=[-3,-2,-1],ylim=(-1,30),yticks=[0,10,20,30],
               xlabel='Log ratio cutoff',ylabel='SNVs at or below cutoff (%)' if i==0 else '')
        ax.axvline(-2,ls=(0,(2,3)),color=RULE,lw=.65,zorder=-2)
    key(fig,172,24,BLUE,'1–5 bases','o')
    key(fig,267,24,RUST,'6+ bases','D')
    save(fig,'thresholds')


def budgets():
    fig=page(168)
    d=data('context_ranking')
    for j,(model,lab,c,x,ma) in enumerate([('context','LP-CTCF',RUST,91,'D'),
                        ('motif','CTCF motif',BLUE,174,'o'),('deep','DeepAllele',NAVY,257,'s'),
                        ('cnn','Paired CNN',AMBER,337,'^')]):
        key(fig,x,26,c,lab,ma)
    for i,(p,m,h) in enumerate([('both','precision','EN-TEx precision'),('both','recall','EN-TEx recall'),
                                   ('alleledb','precision','AlleleDB precision'),('alleledb','recall','AlleleDB recall')]):
        x=1+i*126
        title(fig,x,9.5,'abcd'[i],h)
        ax=box(fig,x+30,39,89,98)
        for j,(model,c,ma) in enumerate([('cnn',AMBER,'^'),('deep',NAVY,'s'),('motif',BLUE,'o'),('context',RUST,'D')]):
            f=d[(d.model==model)&(d.panel==p)].sort_values('fraction')
            ax.plot(f.fraction*100,f[m]*100,lw=1.18,color=c,marker=ma,ms=4.4,mec='white',mew=.43,
                    ls=['-','--','-.','-'][j])
        ax.set(xscale='log',xlim=(.39,12.1),xticks=[.5,1,2,5,10],xticklabels=['0.5','1','2','5','10'],
               ylim=(-1,72),yticks=[0,20,40,60],xlabel='Reviewed (%)',ylabel=m.title()+' (%)')
        ax.minorticks_off()
    save(fig,'budgets')


FIGURES=(motif,specificity,fitting,stability,runs,shortlists,dense,speed,sensitivity,thresholds,budgets,flanks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('figures',nargs='*')
    selected=p.parse_args().figures
    draw={f.__name__:f for f in FIGURES}
    for name in selected or draw:
        if name not in draw:p.error('Unknown plot '+name)
        draw[name]()
