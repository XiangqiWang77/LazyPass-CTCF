"""Vector artwork built only from shipped aggregate tables, in printing points."""
from __future__ import annotations
import argparse
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from .ink import (np, plt, INK, BLUE, NAVY, CYAN, ICE, GOLD, AMBER, ORANGE,
                  RUST, BROWN, RULE, GREY, PALE, AA, WIDTH,
                  page, box, text, panel, data, get, logo, save, baseline)

NAMES={'caduceus-ps-131k':'Caduceus-PS','caduceus-ph-131k':'Caduceus-PH',
       'hyenadna-medium-160k':'HyenaDNA','nt-v2-500m-ms':'NT-v2',
       'dnabert2-117m':'DNABERT-2','evo2-1b-base':'Evo 2'}
MODELS = ('offset','reference','separate')
COLORS=(BLUE,AMBER,RUST)
MARKS=('o','s','D')
RATES=LinearSegmentedColormap.from_list('strength',['#F3FAFD',ICE,CYAN,BLUE,NAVY],257)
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


def h11():
    """The fixed H11 profile used by the fitted model."""
    import json
    from lazypass.context import FILE
    return np.asarray(json.loads(FILE.read_text())['matrices']['H11'])


def workflow():
    """Show which side of the frozen encoder receives the alternate bases.

    Letters come from H11, not a test genome. The output cells indicate
    available replacements, not fitted values or measured read ratios.
    """
    timing=data('context_timing')
    length,=timing.length.unique()
    n=3*length
    consensus=''.join(AA[i] for i in h11().argmax(axis=1))
    seq=consensus[1:11]
    site=3
    ref=seq[site]
    alts=[b for b in AA if b!=ref]
    height=150
    fig=page(height)
    ax=box(fig,0,0,WIDTH,height,True)
    def label(x,y,s,fs=8.2,c=INK,bold=False,ha='center',**kw):
        ax.text(x,y,s,color=c,va='center',ha=ha,fontsize=fs,
                fontweight='bold' if bold else 'normal',**kw)
    def line(xs,ys,c=INK,lw=.9,ls='-'):
        ax.plot(xs,ys,color=c,lw=lw,ls=ls,solid_capstyle='butt')
    def arrow(x,y,end,c=INK,lw=1.1):
        line([x,end-4.5],[y,y],c,lw)
        ax.fill([end-5,end,end-5],[y-2.3,y,y+2.3],c,ec='none')
    def tile(x,y,w,h,fill,edge='none',lw=.65):
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=fill,edgecolor=edge,lw=lw))
    def letters(y,base):
        for j,b in enumerate(seq):
            x=35+j*8.25
            focal=j==site
            if focal:
                tile(x,y,8.1,9.6,NAVY if base==ref else RUST)
            label(x,y,base if focal else b,9,'white' if focal else NAVY,True,
                  fontfamily='DejaVu Sans Mono')
        for x in (25,119):
            label(x,y-1,'…',8.3,GREY)
    # Align the reference and all three substitutions at the fifth H11 position.
    title(fig,0,9,'A','Paired encoding')
    title(fig,0,84,'B','LazyPass-CTCF')
    line([1,394],[72.5,72.5],RULE,.55)
    for x,s in ((192,'Frozen Caduceus-PS'),(319,'Ridge regression inputs'),(460,'Scored edits')):
        label(x,9,s,9.0,INK,True)
    tracks=[24,37,48.5,60]
    for j,(y,b) in enumerate(zip(tracks,[ref]+alts)):
        letters(y,b)
        arrow(127,y,147,NAVY if j==0 else RUST,.94)
    label(18,24,'REF',7.6,NAVY,True,'right')
    label(18,48.5,'ALT',7.6,BROWN,True,'right')
    letters(104,ref)
    label(18,104,'REF',7.6,NAVY,True,'right')
    arrow(127,104,147,NAVY)
    # Count input sequences independently of how the hardware batches them.
    for y,h,value,unit in [(42,46,n+1,'sequences'),(104,38,1,'sequence')]:
        tile(192,y,86,h,PALE,NAVY,.9)
        label(192,y-5,f'{value:,}',13,NAVY,True)
        label(192,y+7.4,unit,8.2,NAVY)
        arrow(239,y,259,NAVY)
    # Both brackets denote inputs to one fitted layer per method.
    label(320,29,'REF vector',8.65,NAVY)
    label(320,55,'ALT vector − REF vector',8.35,BROWN)
    label(320,104,'Local REF vector',8.65,NAVY)
    x=35+site*8.25
    line([x,x],[110,120],RUST,1.)
    line([x-11,x+11],[120,120],RUST,1.)
    for dx,b in zip([-11,0,11],alts):
        line([x+dx,x+dx],[120,127],RUST,1.)
        tile(x+dx,132.5,9.4,10,RUST)
        label(x+dx,132.5,b,9,'white',True,fontfamily='DejaVu Sans Mono')
    arrow(x+20,132.5,259,RUST)
    label(172,141,'Three edits at each base',7.85,BROWN)
    label(320,132.5,'Motif change and run length',8.,BROWN)
    line([383,391,391],[29,29,55],NAVY)
    line([383,391],[55,55],NAVY)
    line([383,391,391],[104,104,132.5],NAVY)
    line([383,391],[132.5,132.5],NAVY)
    for y,end in ((42,74),(118,92)):
        line([391,398,398],[y,y,end],INK,1.)
        arrow(398,end,407,INK,1.)
    line([412,409,409,412],[65,65,101,101],INK,.87)
    # A common output index, with the corresponding reference cell omitted.
    label(459,29,f'{n:,} scores',10.4,INK,True)
    label(459,41,f'{length} bases × 3',8.35,GREY)
    for j,letter in enumerate(seq):
        x=426+7.95*j
        label(x,59,letter,7.7,NAVY,True)
        for k,b in enumerate(AA):
            y=69.5+9*k
            if j==0:
                label(416.5,y,b,7.8,INK,True)
            if letter!=b:
                tile(x,y,7.2,8.1,CYAN if j!=site else ORANGE)
            else:
                tile(x,y,7.2,8.1,'white',RULE,.45)
    line([422,501],[64,64],NAVY,.48)
    for y,c,stroke,s in ((114,ORANGE,'none','Edits shown'),(126,CYAN,'none','Other edits'),(138,'white',RULE,'No change')):
        tile(428,y,6.6,6.6,c,stroke)
        label(435,y,s,7.6,INK,ha='left')
    save(fig,'workflow')


def motif():
    """Illustrate base preference with the actual fixed matrix used for fitting."""
    profile=h11()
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
    """Separate loss and gain estimates and show discrimination in a second set."""
    d=data('context_direction')
    s=data('context_strata')
    fig=page(158)
    title(fig,0,9,'a','Read imbalance by motif change')
    group=[get(d,panel='both',level=j) for j in (-3,3)]
    for r,x,c,name in zip(group,[8,125],[BLUE,ORANGE],['Motif loss','Motif gain']):
        key(fig,x,25,c,f'{name}  (n = {int(r.n)})',size=7.95,span=12,lw=5.)
    ax=box(fig,75,38,157,88)
    ax.axvline(0,color=INK,lw=.77)
    for j,r in enumerate(group):
        col=(BLUE,ORANGE)[j]
        for i,m in enumerate(['tied','context','y']):
            v=r[m]
            ypos=i+(j-.5)*.34
            ax.barh(ypos,v,height=.255,color=col,zorder=3)
            ax.text(v+np.sign(v)*.05,ypos,f'{v:+.2f}'.replace('-','−'),
                    va='center',ha='left' if v>0 else 'right',fontsize=7.8,
                    color=(NAVY,BROWN)[j])
    ax.set(ylim=(2.48,-.48),xlim=(-1.56,1.26),yticks=range(3),
           yticklabels=['Original LazyPass','LazyPass-CTCF','Observed'],
           xticks=[-1,-.5,0,.5,1],xticklabels=['−1','−0.5','0','0.5','1'],
           xlabel='Mean log (ALT / REF)')
    ax.tick_params(axis='y',pad=4,length=0,labelsize=7.65)
    ax.axhline(1.51,color=RULE,ls=(0,(2.5,2.5)),lw=.75,zorder=-1)
    title(fig,246,9,'b','Test chromosomes')
    title(fig,389,9,'c','Disjoint windows')
    for x,c,m,l in [(275,RUST,'D','Large change'),(392,NAVY,'o','Stable motif')]:
        key(fig,x,25,c,l,m,size=7.95,span=18,ls='-' if m=='D' else '--')
    for j,(p,left) in enumerate([('both',285),('replicate',398)]):
        ax=box(fig,left,38,102,88)
        for category,c,marker in [('small motif',NAVY,'o'),('large motif',RUST,'D')]:
            u=[get(s,panel=p,model=m,category=category).wr for m in ('tied','context')]
            ax.plot([0,1],u,marker=marker,color=c,mec='white',mew=.45,
                    ms=5.35,lw=1.6 if marker=='D' else 1.18,ls='-' if marker=='D' else (0,(3,2)))
            for k,v in enumerate(u):
                dy=(.014 if marker=='o' else -.014) if k==0 else 0
                ax.text(k+.128*(2*k-1),v+dy,f'{v:.3f}',ha='left' if k else 'right',
                        va='center',color=c,fontsize=7.5)
        ax.set(xlim=(-.815,1.815),ylim=(0,.84),yticks=[0,.2,.4,.6,.8],
               xticks=[0,1],xticklabels=['Original','LP-CTCF'])
        ax.tick_params(axis='x',pad=3.2,labelsize=7.45)
        if j==0:
            ax.set(ylabel='Weighted correlation')
        else:
            ax.tick_params(labelleft=False)
    text(fig,392,149,'Prediction model',fontweight='bold',ha='center',fontsize=8.35)
    save(fig,'specificity')


def fitting():
    fig=page(167)
    title(fig,0,9,'a','Penalty selection')
    title(fig,208,9,'b','Six frozen genome models')
    val=data('validation').query("encoder=='extended' and model=='tied'")
    trial=data('context_validation').query("model=='context'")
    ax=box(fig,39,40,147,96)
    series=[(val,'Original',BLUE,'s','--'),(trial,'LP-CTCF',RUST,'D','-')]
    for j,(s,label,col,marker,ls) in enumerate(series):
        x=np.log10(s.penalty.to_numpy())
        y=s.mse.to_numpy()
        k=y.argmin()
        key(fig,[41,120][j],26,col,label,marker,ls=ls,size=7.65)
        ax.plot(x,y,lw=1.45,color=col,ls=ls)
        ax.plot(x[k],y[k],marker=marker,ms=5.6,mec='white',mfc=col,mew=.55,zorder=4)
        chosen=f'{s.penalty.iloc[k]:.3g}'
        ax.annotate(r'$\lambda$ = '+chosen,(x[k],y[k]),xytext=(6,16 if j==0 else 12),
                    va='center',ha='left',fontsize=7.7,color=(NAVY,BROWN)[j],
                    textcoords='offset points',
                    arrowprops=dict(arrowstyle='-',shrinkA=1,shrinkB=3.8,color=col,lw=.72))
    ax.set(xlim=(-2.35,9.35),xticks=[-2,0,2,4,6,8],ylim=(.41,.525),
           yticks=[.42,.44,.46,.48,.5,.52],ylabel='Validation MSE',xlabel=r'Ridge penalty, $\log_{10}\lambda$')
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
    title(fig,162,9.5,'b','REF-skewed tail')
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
    ax.axvline(-2,color=GREY,lw=.8,ls=':',zorder=0)
    for cat,c,ls in [('short',NAVY,'--'),('long',ORANGE,'-')]:
        step(ax,z,cat,c,ls)
        rate=100*get(z,group=cat,threshold=-2,measure='y').fraction
        ax.plot(-2,rate,'o',ms=4.9,mec='white',mew=.4,mfc=c)
        ax.text(-2.19,rate+1.5,f'{rate:.1f}%',ha='right',va='bottom',fontsize=7.8,
                fontweight='bold',color=NAVY if cat=='short' else BROWN)
    ax.set(xlim=(-5.25,-.84),ylim=(-.6,25),xticks=[-5,-4,-3,-2,-1],yticks=[0,5,10,15,20,25],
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


def dense():
    """Compare motif preferences with the footprint of filling a run interruption."""
    fig=page(210)
    motif=data('context_motif_profile')
    gap=data('context_gap_profile')
    panels=[(motif,33,184,'CTCF motif'),(gap,295,203,'Interrupted C or G run')]
    for i,(d,left,width,label) in enumerate(panels):
        freq=d.pivot(index='position',columns='base',values='reference_count')[list(AA)]
        n=int(freq.sum(axis=1).iloc[0])
        title(fig,left-31,9,'ab'[i],label)
        text(fig,left+width,9,f'n = {n:,}',color=GREY,ha='right',fontsize=7.65)
        ax=box(fig,left,24,width,49)
        logo(ax,freq.to_numpy(),counts=True,probability=True)
        ax.tick_params(right=False)
        for side in ['top','right']:
            ax.spines[side].set_visible(False)

    # At each motif position each row averages edits to the same new letter.
    cmap=LinearSegmentedColormap.from_list('edits',
            [INK,NAVY,BLUE,CYAN,ICE,'white',GOLD,AMBER,ORANGE,RUST,BROWN],257)
    mat=motif.pivot(index='base',columns='position',values='mean').loc[list(AA)]
    ax=box(fig,33,88,184,90)
    heat=ax.pcolormesh(np.arange(mat.shape[1]+1)+.5,np.arange(5)-.5,mat.to_numpy(),
                       cmap=cmap,vmin=-1.75,vmax=1.75,edgecolor='white',linewidth=.33)
    ax.invert_yaxis()
    ax.set(xticks=[1,5,10,15,19],yticks=range(4),yticklabels=list(AA),
           ylabel='Alternate base',xlabel='Motif position')
    ax.tick_params(length=0,which='both',pad=3.05)
    for spine in ax.spines.values():
        spine.set_linewidth(.67)
    cax=box(fig,224,88,6,90)
    fig.colorbar(heat,cax=cax,ticks=[-1.5,-.75,0,.75,1.5]).solids.set_rasterized(False)
    cax.tick_params(labelsize=7.1,pad=2,length=2.1)
    cax.set_yticklabels(['−1.5','−0.75','0','0.75','1.5'])
    text(fig,235,78,'Mean score',fontsize=7.3,ha='center',fontweight='bold')

    # Discrete footprints. Break both quantile bands at structurally missing C edits.
    v=gap[gap.base=='C'].sort_values('position')
    ax=box(fig,295,88,203,90)
    for j in v[v.valid==0].position:
        ax.axvspan(j-.5,j+.5,color='#EEF1F3',linewidth=0,zorder=-2)
    valid=v[v.valid>0]
    segments=(valid.position.diff()!=1).cumsum()
    for _,f in valid.groupby(segments):
        fill,stroke=(AMBER,BROWN) if 0 in f.position.values else (ICE,NAVY)
        edges=np.r_[f.position.to_numpy()-.5,f.position.iloc[-1]+.5]
        ax.stairs(f.lower,edges,baseline=f.upper.to_numpy(),fill=True,color=fill,lw=0)
        ax.stairs(f['median'],edges,baseline=None,lw=1.65,color=stroke)
    center=get(v,position=0)
    ax.set(xticks=[-10,-5,0,5,10],xlim=(-10.5,10.5),ylim=(-.94,.03),
           ylabel='Score for a change to C',xlabel='Distance from interruption (bp)',
           yticks=[-.8,-.6,-.4,-.2,0],yticklabels=['−0.8','−0.6','−0.4','−0.2','0'])
    ax.tick_params(axis='x',top=False)
    ax.text(2.95,-.51,'Fills the run',va='center',fontsize=8.1,fontweight='bold',color=BROWN)
    ax.text(2.95,-.642,f"{center['median']:.3f}".replace('-','−'),va='center',color=BROWN)
    ax.plot([.57,2.35],[center['median']]*2,color=BROWN,lw=.8)
    ax.plot([-9.55,-8.1],[-.52]*2,color=NAVY,lw=1.46)
    ax.text(-7.6,-.52,'Median',va='center',fontsize=7.65,color=INK)
    ax.add_patch(Rectangle((-9.55,-.715),1.45,.094,fc=ICE,ec='none'))
    ax.text(-7.6,-.668,'Middle 50%',va='center',fontsize=7.65,color=INK)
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


FIGURES=(workflow,specificity,motif,fitting,stability,runs,dense,speed,sensitivity,thresholds,budgets,flanks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('figures',nargs='*')
    selected=p.parse_args().figures
    draw={f.__name__:f for f in FIGURES}
    for name in selected or draw:
        if name not in draw:p.error('Unknown plot '+name)
        draw[name]()
