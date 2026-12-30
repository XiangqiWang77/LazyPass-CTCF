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
    text(fig,x+16,y+.15,head,fontsize=9.8,fontweight='bold')


def key(fig,x,y,color,label,marker=None,ls='-',lw=1.3,size=8.4,span=14):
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
                ax.text(j,i,labels(i,j,v),ha='center',va='center',fontsize=8.35,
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


def specificity():
    fig=page(180)
    title(fig,1,9.5,'a','How much does the choice of slope matter?')
    for j,(x,label) in enumerate(zip([16,99,193],LONG)):
        key(fig,x,27,COLORS[j],label,MARKS[j],ls='none',span=7)
    ax=box(fig,79,39,207,112)
    enc=data('encoders')
    enc=enc[enc.panel=='test']
    order=sorted(NAMES,key=lambda s:get(enc,encoder=s,model='separate').wr,reverse=True)
    for i,name in enumerate(order):
        vals=[get(enc,encoder=name,model=m).wr for m in MODELS]
        ax.plot([min(vals),max(vals)],[i,i],lw=1.45,color=RULE,zorder=1)
        for j,x in enumerate(vals):
            if min(abs(x-v) for k,v in enumerate(vals) if k!=j)<.004:
                y=i+(-.115 if j==0 else .115)
            else:y=i
            glyph(ax,x,y,COLORS[j],j,ms=6.3)
        ax.text(max(vals)+.0072,i,f'{vals[-1]:.3f}',va='center',fontsize=8.25,color=BROWN)
    ax.set(xlim=(.025,.202),ylim=(5.6,-.6),xticks=np.arange(.04,.201,.04),
           yticks=range(6),yticklabels=[NAMES[s] for s in order],xlabel=RX)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.grid(axis='x',color=PALE,lw=.8,zorder=0)
    ax.set_axisbelow(True)
    title(fig,312,9.5,'b','Which changes carry a signal?')
    s=data('substitutions')
    m=s[s.panel=='both'].pivot(index='ref',columns='alt',values='wr').loc[list(AA),list(AA)]
    ax=box(fig,346,29,122,122)
    matrix(ax,m.to_numpy(),lambda i,j,v:f'{v:.3f}',list(AA))
    ax.set(xlabel='Alternate base',ylabel='Reference base')
    text(fig,487,50,r'$r_{\mathrm{w}}$',ha='center',fontsize=9.7)
    a=box(fig,481,61,6.5,66)
    fig.colorbar(plt.cm.ScalarMappable(Normalize(0,.41),RATES),cax=a,ticks=[0,.2,.4]).solids.set_rasterized(False)
    a.tick_params(length=2.4,labelsize=7.6,pad=2.3)
    a.set_yticklabels(['0','0.2','0.4'])
    save(fig,'specificity')


def fitting():
    fig=page(166)
    title(fig,1,9.5,'a','Selecting the penalty')
    title(fig,171,9.5,'b','Training set size')
    title(fig,343,9.5,'c','Held-out donors')
    val=data('validation').query("encoder=='extended'")
    for j,(x,label) in enumerate(zip([83,194,308],LONG)):
        key(fig,x,27,COLORS[j],label,MARKS[j],span=17)
    ax=box(fig,39,41,116,96)
    for j,m in enumerate(HEAD):
        a=val[val.model==m].sort_values('penalty')
        x=np.log10(a.penalty.to_numpy())
        y=a.mse.to_numpy()
        ax.plot(x,y,color=COLORS[j],lw=1.26,ls=['--','-.','-'][j])
        k=y.argmin()
        glyph(ax,x[k],y[k],COLORS[j],j,6.1)
    ax.set(xlim=(-2.25,9.15),xticks=[-2,0,2,4,6,8],ylim=(.467,.519),
           yticks=[.47,.48,.49,.50,.51],ylabel='Validation error',xlabel=r'Ridge penalty, $\log_{10}\lambda$')
    a=data('sizes')
    s=a.groupby('ntrain').wr.agg(['mean','std']).reset_index()
    v=get(data('accuracy'),panel='both',model='tied').wr
    q=get(data('more'),model='separate')
    ax=box(fig,213,41,113,96)
    ax.plot(np.log10([*s.ntrain,28398,q.ntrain]),[*s['mean'],v,q.wr],lw=1.12,color=RUST)
    ax.errorbar(np.log10(s.ntrain),s['mean'],yerr=s['std'],color=RUST,fmt='none',capsize=2.1,
                capthick=.72,lw=.8)
    glyph(ax,np.log10([*s.ntrain,28398,q.ntrain]),[*s['mean'],v,q.wr],RUST,2,5.2)
    ax.set(xlim=(2.88,4.93),xticks=np.log10([1000,2500,5000,10000,25000,64000]),
           xticklabels=['1','2.5','5','10','25','64'],ylim=(-.014,.265),yticks=[0,.05,.1,.15,.2,.25],
           ylabel=RX,xlabel='Training SNVs (thousands)')
    baseline(ax)
    ax=box(fig,383,41,113,96)
    t=data('refits')
    for i in range(4):
        u=t[t.panel=='donor_'+str(i+1)]
        v=[get(u,model=m) for m in ('offset','separate')]
        ax.plot([i-.095,i+.095],[k.wr for k in v],color=RULE,lw=1.1)
        for j,k,p in [(0,v[0],i-.095),(2,v[1],i+.095)]:
            ax.errorbar(p,k.wr,yerr=k.wr_se,ls='none',capsize=2.6,capthick=.75,
                        lw=.82,color=COLORS[j])
            glyph(ax,p,k.wr,COLORS[j],j,5.7)
    ax.set(xlim=(-.57,3.57),ylim=(-.014,.265),yticks=[0,.05,.1,.15,.2,.25],xticks=range(4),
           xticklabels=['1','2','3','4'],xlabel='Donor omitted from fitting',ylabel=RX)
    baseline(ax)
    save(fig,'fitting')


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
    title(fig,178,9.5,'b','Observed imbalance')
    title(fig,349,9.5,'c','Across tissues')
    a=data('run_length')
    ax=box(fig,34,41,127,103)
    for j,(tag,c,mk) in enumerate([('both',RUST,'D'),('replicate',BLUE,'o')]):
        z=a[(a.allele=='alt')&(a.panel==tag)]
        pos=np.arange(len(z))-.08+j*.16
        ax.errorbar(pos,z.neg_fraction*100,yerr=z.neg_fraction_se*100,
                    marker=mk,ms=4.6,mec='white',mew=.3,lw=1.14,elinewidth=.74,
                    color=c,capsize=2.1,capthick=.75)
    ax.set(xlim=(-.52,7.62),ylim=(-2,50),xticks=range(8),yticks=[0,10,20,30,40,50],
           xticklabels=['1','2','3','4','5','6–7','8–9','10+'],
           xlabel='Identical bases in a row',ylabel='Strong reference skew (%)')
    ax.tick_params(axis='x',labelsize=7.65)
    key(fig,21,26,RUST,'Test','D')
    key(fig,66,26,BLUE,'Disjoint windows','o')
    ec=data('distribution')
    ax=box(fig,211,41,113,103)
    z=ec[ec.panel=='both']
    for cat,c,ls in [('short',NAVY,'--'),('long',ORANGE,'-')]:
        step(ax,z,cat,c,ls)
    ax.axvline(-2,color=GREY,lw=.8,ls=':')
    ax.set(xlim=(-5,2.5),ylim=(-2,103),xticks=[-4,-2,0,2],yticks=[0,25,50,75,100],
           xlabel='Log (alternate / reference)',ylabel='Cumulative fraction (%)')
    key(fig,198,26,NAVY,'1–5 bases',ls='--')
    key(fig,262,26,ORANGE,'6+ bases')
    tab=data('recurrence')
    t=get(tab,panel='both',comparison='all',min_tissues=2)
    a=box(fig,389,41,104,103)
    nums=[(t.others,t.n-t.exposed,t.base_se),(t.cases,t.exposed,t.rate_se)]
    for i,(val,n,se) in enumerate(nums):
        height=100*val/n
        color=[NAVY,ORANGE][i]
        a.bar(i,height,width=.55,color=color,alpha=.91)
        a.errorbar(i,height,yerr=se*100,lw=.85,capsize=3,color=INK,fmt='none')
        a.text(i,height+se*100+1,f'{height:.1f}%',ha='center',va='bottom',
               color=color,fontsize=8.7,fontweight='bold')
        a.text(i,-4.1,f'{val:,.0f}/{n:,.0f}',ha='center',va='top',fontsize=8.2)
    a.set(ylim=(0,27),xlim=(-.58,1.58),xticks=[0,1],xticklabels=['1–5','6+'],
          yticks=[0,5,10,15,20,25],ylabel='Skew in at least two tissues (%)')
    text(fig,439,26,f'{t.n:,.0f} SNVs in multiple tissues',ha='center',fontsize=8.3)
    save(fig,'runs')


def dense():
    fig=page(183)
    title(fig,1,9.5,'a','Which change completes an interrupted run?')
    d=data('gap_profile')
    freq=d.pivot(index='position',columns='base',values='reference_count')[list(AA)]
    ax=box(fig,36,27,235,49)
    logo(ax,freq.to_numpy(),counts=True,probability=True)
    ax.tick_params(right=False)
    for side in ax.spines.values():side.set_visible(False)
    m=d.pivot(index='base',columns='position',values='mean').loc[list(AA)]
    ax=box(fig,36,87,235,61)
    cmap=LinearSegmentedColormap.from_list('logratio',[INK,NAVY,BLUE,CYAN,ICE,'white'],256)
    cmap.set_bad('#E7EBEE')
    heat=ax.pcolormesh(np.arange(22)-.5,np.arange(5)-.5,m.to_numpy(),
                       cmap=cmap,vmin=-.32,vmax=0.,edgecolor='white',linewidth=.32)
    ax.invert_yaxis()
    ax.set(xticks=[0,5,10,15,20],xticklabels=['−10','−5','0','5','10'],
           yticks=range(4),yticklabels=list(AA),ylabel='Alternate base',xlabel='Position relative to the interruption (bp)')
    ax.set_xticks(np.arange(.5,20),minor=True)
    ax.set_yticks(np.arange(.5,3),minor=True)
    ax.tick_params(length=0,which='both')
    ax.grid(which='minor',color='white',lw=.44)
    ax.add_patch(Rectangle((9.5,.5),1.,1.,fill=False,lw=1.16,ec=RUST))
    for a in ax.spines.values():a.set_visible(False)
    cax=box(fig,279,88,5.4,60)
    fig.colorbar(heat,cax=cax,ticks=[-.3,-.2,-.1,0]).solids.set_rasterized(False)
    cax.tick_params(labelsize=7.55,pad=2,length=2)
    text(fig,291,77,'Score',fontsize=8.1,ha='center')
    title(fig,323,9.5,'b','Does position matter?')
    q=data('positions').query("design=='shift'").sort_values('position')
    ax=box(fig,365,35,128,113)
    ax.fill_between(q.position,q.wr-q.wr_se,q.wr+q.wr_se,lw=0,color=ICE)
    ax.plot(q.position,q.wr,color=NAVY,lw=1.12,marker='o',ms=3.35,mew=.35,mec='white')
    ax.plot(255,get(q,position=255).wr,'D',color=RUST,ms=5.4,mec='white',mew=.47)
    ax.set(xlim=(-14,523),xticks=[0,128,255,381,509],xticklabels=['1','129','256','382','510'],
           ylabel=RX,xlabel='Position of the measured SNV',ylim=(.068,.235),yticks=[.08,.12,.16,.20])
    save(fig,'dense')


def speed():
    """Small in-column inset, using the 32 paired elapsed-time measurements."""
    fig=page(95,122)
    a=data('timing')
    ax=box(fig,27,16.5,89,53.5)
    p=np.sort(a.correlation.to_numpy())
    ax.step(np.r_[.69,p,1.],np.arange(len(p)+2).clip(max=len(p))/len(p)*100,
            where='post',color=BLUE,lw=1.32)
    ax.plot(np.median(p),50,marker='D',color=RUST,mec='white',ms=4.6,mew=.35)
    ax.set(xlim=(.7,1),ylim=(-3,104),xticks=[.7,.8,.9,1.],yticks=[0,50,100],
           ylabel='Windows (%)',xlabel='Map correlation')
    ax.text(.71,84,f'Median {np.median(p):.2f}',fontsize=7.6,color=BROWN)
    text(fig,62,7,f'{3*a.length.iloc[0]:,} scores per window',ha='center',fontsize=8.25,fontweight='bold')
    ax.tick_params(labelsize=7.35)
    save(fig,'speed')


def shortlists():
    """Scaled Euler diagram, best motif alignments and empirical outcome distributions."""
    from matplotlib.patches import Circle
    fig=page(167)
    v=data('overlap')
    k=get(v,panel='both',fraction=.01,method='both')
    title(fig,1,9.5,'a',f'Two lists of {k.budget:,.0f} variants')
    title(fig,168,9.5,'b','CTCF motif alignments')
    title(fig,363,9.5,'c','Observed read ratios')
    # Two equal disks. Solve for the distance that gives the observed intersection.
    x=np.linspace(0.,1.,10001)
    f=2*(np.arccos(x)-x*np.sqrt(1-x*x))/np.pi
    radius=36
    offset=radius*x[np.argmin(abs(f-k.n/k.budget))]
    ax=box(fig,0,20,156,138,True)
    for i,(name,c,col) in enumerate([('tied',RUST,AMBER),('motif',NAVY,CYAN)]):
        s=get(v,panel='both',fraction=.01,method=name)
        p=78+(-1 if not i else 1)*offset
        ax.add_patch(Circle((p,64),radius,fc=col,ec='none',alpha=.29))
        ax.add_patch(Circle((p,64),radius,fc='none',ec=c,lw=1.))
        ax.text(p,58,f'{s.n-k.n:.0f}',fontsize=13.1,fontweight='bold',ha='center',va='center',color=c)
        ax.text(p,71,'unique',fontsize=8.45,ha='center',va='center',color=c)
        ax.text(p,114,['LazyPass','CTCF motif'][i],color=c,fontsize=9,fontweight='bold',
                ha='center',va='center')
        ax.text(p,127,f'{s.long:.0f} long runs',fontsize=8.4,ha='center',va='center')
    ax.plot([78,78],[18,62],lw=.69,color=GREY)
    ax.text(78,10,f'{k.n:.0f} shared',ha='center',va='center',fontsize=9,fontweight='bold')
    g=data('site_logos')
    z=data('site_density')
    a=box(fig,392,31,103,108)
    baseline(a,-2)
    for i,(key,c,col) in enumerate([('tied',RUST,AMBER),('motif',NAVY,CYAN)]):
        ax=box(fig,195,35+62*i,149,42)
        v=g[(g.panel=='both')&(g.method==key)]
        logo(ax,v[list(AA)].to_numpy(),counts=True)
        text(fig,269,26+62*i,['LazyPass list','Motif list'][i],ha='center',color=c,fontsize=8.8)
        if i:ax.set(xticks=[1,5,10,15,19],xlabel='CTCF motif position')
        r=z[(z.panel=='both')&(z.method==key)&(z.variable=='ratio')]
        y,den=r.x.to_numpy(),r.density.to_numpy()
        lo,hi=np.where(den>1e-4)[0][[0,-1]]
        y,den=y[lo-1:hi+2],den[lo-1:hi+2]
        w=.411*den/den.max()
        a.fill_betweenx(y,i-w,i+w,facecolor=col,edgecolor=c,lw=.8,alpha=.89)
        row=r.iloc[0]
        a.plot([i]*2,[row.q1,row.q3],lw=2.,color=INK)
        a.plot(i,row['median'],'o',ms=4.35,mec=INK,mew=.6,mfc='white')
    a.set(xlim=(-.62,1.62),ylim=(-6.7,6.7),xticks=[0,1],xticklabels=['LazyPass','Motif'],
          ylabel='Log (alternate / reference)',yticks=[-6,-4,-2,0,2,4,6])
    save(fig,'shortlists')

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
    d=data('ranking')
    for j,(model,lab,c,x,ma) in enumerate([('tied','LazyPass',RUST,99,'D'),
                        ('motif','CTCF motif',BLUE,174,'o'),('deep','DeepAllele',NAVY,257,'s'),
                        ('cnn','Paired CNN',AMBER,337,'^')]):
        key(fig,x,26,c,lab,ma)
    for i,(p,m,h) in enumerate([('both','precision','EN-TEx precision'),('both','recall','EN-TEx recall'),
                                   ('alleledb','precision','AlleleDB precision'),('alleledb','recall','AlleleDB recall')]):
        x=1+i*126
        title(fig,x,9.5,'abcd'[i],h)
        ax=box(fig,x+30,39,89,98)
        for j,(model,c,ma) in enumerate([('cnn',AMBER,'^'),('deep',NAVY,'s'),('motif',BLUE,'o'),('tied',RUST,'D')]):
            f=d[(d.model==model)&(d.panel==p)].sort_values('fraction')
            ax.plot(f.fraction*100,f[m]*100,lw=1.18,color=c,marker=ma,ms=4.4,mec='white',mew=.43,
                    ls=['-','--','-.','-'][j])
        ax.set(xscale='log',xlim=(.39,12.1),xticks=[.5,1,2,5,10],xticklabels=['0.5','1','2','5','10'],
               ylim=(-1,72),yticks=[0,20,40,60],xlabel='Reviewed (%)',ylabel=m.title()+' (%)')
        ax.minorticks_off()
    save(fig,'budgets')


FIGURES=(specificity,fitting,flanks,runs,shortlists,dense,speed,sensitivity,thresholds,budgets,)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('figures',nargs='*')
    selected=p.parse_args().figures
    draw={f.__name__:f for f in FIGURES}
    for name in selected or draw:
        if name not in draw:p.error('Unknown plot '+name)
        draw[name]()
