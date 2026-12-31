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

RESULTS = PROJECT_ROOT/'results_summary'/'readout'
ART = PROJECT_ROOT/'figures'/'readout'
WIDTH = 178*72/25.4
# Keep the print palette in one place. Cool values encode the first condition,
# warm values the second. Comparable plots use the same pair throughout.
INK, NAVY, BLUE, CYAN, ICE = '#0B2A3A', '#1E4B6B', '#3180A8', '#6EC1D8', '#B7E3F1'
GOLD, AMBER, ORANGE, RUST, BROWN = '#F7C948', '#F59E2C', '#E36A1C', '#D35B1D', '#8C3A1A'
TYPE, SECONDARY, GREY, RULE, PALE = '#151B20', '#3E5F7A', '#3E5F7A', '#8EA1B3', '#E6F5FB'
DIVERGE = LinearSegmentedColormap.from_list(
    'change', [NAVY, BLUE, ICE, 'white', GOLD, ORANGE, BROWN], 257)
DATA = {'both':'EN-TEx', 'alleledb':'AlleleDB', 'adastra':'ADASTRA'}
FC = dict(both=BLUE, alleledb=RUST, adastra=NAVY)
AA = 'ACGT'
BASE = dict(A=BLUE, C=NAVY, G=AMBER, T=BROWN)

# Origin-style boxed axes, inward ticks, high-contrast lettering and open white fields.
# DejaVu Sans ships with Matplotlib, so the PDF and raster export use the same metrics.
mpl.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':8.05, 'font.weight':'normal',
    'mathtext.fontset':'dejavusans', 'pdf.fonttype':42, 'ps.fonttype':42,
    'pdf.compression':8, 'text.color':TYPE, 'axes.labelcolor':TYPE,
    'axes.spines.top':True, 'axes.spines.right':True, 'axes.linewidth':.92,
    'axes.edgecolor':TYPE,'axes.labelsize':8.35,'axes.labelweight':'bold','axes.labelpad':2.6,
    'axes.titleweight':'bold', 'axes.titlesize':9.1, 'axes.titlepad':4,
    'xtick.top':True,'ytick.right':True,'xtick.direction':'in','ytick.direction':'in',
    'xtick.labelsize':7.55,'ytick.labelsize':7.55,'xtick.major.pad':2.8,'ytick.major.pad':2.8,
    'xtick.major.size':3.1,'ytick.major.size':3.1,'xtick.major.width':.84,'ytick.major.width':.84,
    'xtick.color':TYPE,'ytick.color':TYPE,'xtick.minor.visible':False,'ytick.minor.visible':False,
    'xtick.minor.size':1.85,'ytick.minor.size':1.85,'xtick.minor.width':.52,'ytick.minor.width':.52,
    'lines.solid_capstyle':'round','lines.linewidth':1.3,'lines.markersize':3.8,
    'legend.frameon':False,'legend.fontsize':8.0,'legend.handlelength':1.65,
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


def page(h,width=WIDTH):
    return plt.figure(figsize=(width/72,h/72),dpi=144)


def box(fig,x,y,w,h,empty=False):
    """Axes bounds in points from the upper left corner of the printed page."""
    H = fig.get_figheight()*72
    W = fig.get_figwidth()*72
    ax = fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    if empty:
        ax.set(xlim=(0,w),ylim=(h,0))
        ax.set_axis_off()
    return ax


def text(fig,x,y,t,**kw):
    options = dict(va='center',ha='left')
    options.update(kw)
    return fig.text(x/(72*fig.get_figwidth()),1-y/(fig.get_figheight()*72),t,**options)


def panel(fig,x,y,letter):
    text(fig,x,max(y,9.6),letter.upper(),fontsize=11.1,fontweight='bold',color=TYPE)


def baseline(ax,val=0.,vertical=False):
    f = ax.axvline if vertical else ax.axhline
    f(val,color=GREY,lw=.62,ls=(0,(3.1,2.6)),zorder=0)


def logo(ax,matrix,*,counts=False,probability=False):
    """Stack letters by frequency, or by information under a uniform background."""
    e = matrix if counts else np.exp(matrix-matrix.max(axis=1,keepdims=True))
    p = e/e.sum(axis=1,keepdims=True)
    logs = np.log2(p, out=np.zeros_like(p), where=p>0)
    bits = p if probability else p*(2+np.sum(p*logs,axis=1,keepdims=True))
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
    if probability:
        ax.set(ylim=(0,1),yticks=[0,.5,1],yticklabels=['0','50','100'],ylabel='Bases (%)')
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
