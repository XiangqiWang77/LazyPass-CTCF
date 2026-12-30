"""Physical units, typesetting and drawing primitives for the manuscript."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

from lazypass import PROJECT_ROOT

RESULTS = PROJECT_ROOT/'results_summary'/'ctcf'
ART = PROJECT_ROOT/'figures'/'paper'
WIDTH = 178*72/25.4
INK, NAVY, BLUE, CYAN, ICE = '#0B2A3A', '#1E4B6B', '#2D71A7', '#6EC1D8', '#B7E3F1'
GOLD, AMBER, ORANGE, RUST, BROWN = '#F7C948', '#F59E2C', '#E36A1C', '#C54D21', '#8C3A1A'
TYPE, SECONDARY, GREY, RULE, PALE = '#111111', '#444444', '#777777', '#B5B5B5', '#F2F2F2'
DIVERGE = LinearSegmentedColormap.from_list(
    'change',[NAVY,BLUE,ICE,'white','#FFE2A2',ORANGE,BROWN],257)
DATA = {'both':'EN-TEx', 'alleledb':'AlleleDB', 'adastra':'ADASTRA'}
FC = dict(both=BLUE, alleledb=RUST, adastra=NAVY)
AA = 'ACGT'
BASE = dict(A='#227F55', C='#205D9C', G='#D38A03', T='#BE4233')

# STIX is distributed with Matplotlib. The same face can be embedded on
# Linux, macOS and Windows without relying on a local Times installation.
mpl.rcParams.update({
    'font.family':'STIXGeneral', 'font.size':8.5, 'font.weight':'normal',
    'mathtext.fontset':'stix', 'pdf.fonttype':42, 'ps.fonttype':42,
    'pdf.compression':8, 'text.color':TYPE, 'axes.labelcolor':TYPE,
    'axes.spines.top':True, 'axes.spines.right':True, 'axes.linewidth':.72,
    'axes.edgecolor':'black','axes.labelsize':9.,'axes.labelpad':2.2,
    'axes.titleweight':'normal', 'axes.titlesize':9.1, 'axes.titlepad':4,
    'xtick.top':True,'ytick.right':True,'xtick.direction':'in','ytick.direction':'in',
    'xtick.labelsize':8.05,'ytick.labelsize':8.05,'xtick.major.pad':2.8,'ytick.major.pad':2.8,
    'xtick.major.size':3.35,'ytick.major.size':3.35,'xtick.major.width':.66,'ytick.major.width':.66,
    'xtick.color':'black','ytick.color':'black','xtick.minor.visible':False,'ytick.minor.visible':False,
    'xtick.minor.size':1.85,'ytick.minor.size':1.85,'xtick.minor.width':.52,'ytick.minor.width':.52,
    'lines.solid_capstyle':'round','lines.linewidth':1.,'lines.markersize':3.8,
    'legend.frameon':False,'legend.fontsize':8.0,'legend.handlelength':1.9,
    'legend.handletextpad':.5,'legend.columnspacing':1.4,'legend.borderaxespad':.2,
    'legend.borderpad':.2,'legend.labelspacing':.27,
    'figure.facecolor':'white','savefig.facecolor':'white',
    'path.simplify':False, 'svg.fonttype':'none'
})


def data(key):
    return pd.read_csv(RESULTS/f'{key}.csv')


def get(df, **conditions):
    a = df
    for k, v in conditions.items():
        a = a[a[k] == v]
    if len(a) != 1:
        raise ValueError(f'{conditions} returned {len(a)} rows.')
    return a.iloc[0]


def page(h):
    return plt.figure(figsize=(WIDTH/72,h/72),dpi=144)


def box(fig,x,y,w,h,empty=False):
    """Axes bounds in points from the upper left corner of the printed page."""
    H = fig.get_figheight()*72
    ax = fig.add_axes([x/WIDTH,1-(y+h)/H,w/WIDTH,h/H])
    if empty:
        ax.set(xlim=(0,w),ylim=(h,0))
        ax.set_axis_off()
    return ax


def text(fig,x,y,t,**kw):
    options = dict(va='center',ha='left')
    options.update(kw)
    return fig.text(x/WIDTH,1-y/(fig.get_figheight()*72),t,**options)


def panel(fig,x,y,letter):
    text(fig,x,max(y,9.6),'('+letter+')',fontsize=11.2,fontweight='bold',color='black')


def baseline(ax,val=0.,vertical=False):
    f = ax.axvline if vertical else ax.axhline
    f(val,color=GREY,lw=.62,ls=(0,(3.1,2.6)),zorder=0)


def mark(ax,x,lo,y,hi,color,marker='o',size=4.,horizontal=False,open_marker=False):
    """Show a point estimate and its actual lower/upper limits even for asymmetric intervals."""
    a,b = ([lo,hi],[x,x]) if not horizontal else ([x,x],[lo,hi])
    ax.plot(b,a,color=color,lw=.92,zorder=3)
    ax.plot(b,a,marker='|' if horizontal else '_',ls='none',ms=3.7,mew=.78,
            color=color,zorder=3)
    ax.plot(*((x,y) if not horizontal else (y,x)),marker=marker,lw=0,
            color=color,mfc='white' if open_marker else color,ms=size,
            mew=.8 if open_marker else .45,mec=color if open_marker else 'white',zorder=4)


def logo(ax,matrix):
    """Stack letters scaled to their information content under a uniform background."""
    e = np.exp(matrix-matrix.max(axis=1,keepdims=True))
    p = e/e.sum(axis=1,keepdims=True)
    bits = p*(2+np.sum(p*np.log2(p),axis=1,keepdims=True))
    font = FontProperties(family='DejaVu Sans',weight='bold')
    paths = {b:TextPath((0,0),b,prop=font,size=1.) for b in AA}
    for j,row in enumerate(bits,1):
        h = 0.
        for k in np.argsort(row):
            b = AA[k]
            if row[k]>.003:
                path = paths[b]
                bb = path.get_extents()
                trans = Affine2D().translate(-bb.x0,-bb.y0).scale(.93/bb.width,row[k]/bb.height)
                trans = trans.translate(j-.465,h)
                ax.add_patch(PathPatch(path,fc=BASE[b],lw=0,transform=trans+ax.transData))
            h += row[k]
    ax.set(xlim=(.5,len(matrix)+.5),ylim=(0,2),yticks=[0,1,2],ylabel='Bits',xticks=[])
    ax.tick_params(axis='y',pad=2.5)


def save(fig,name,folder=ART):
    folder.mkdir(exist_ok=True,parents=True)
    meta = {'Creator':'Matplotlib', 'Title':name.replace('_',' ').capitalize(),
            'CreationDate':None,'ModDate':None}
    fig.savefig(folder/f'{name}.pdf',metadata=meta)
    fig.savefig(folder/f'{name}.png',dpi=360)
    if dest:=os.environ.get('LP_PREVIEW'):
        Path(dest).mkdir(parents=True,exist_ok=True)
        fig.savefig(Path(dest)/f'{name}.png',dpi=168)
    plt.close(fig)
    print(f'{name}.pdf',flush=True)
