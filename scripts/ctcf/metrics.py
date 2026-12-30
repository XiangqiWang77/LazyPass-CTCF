"""Aggregate fixed predictions and interval estimates. No model selection here."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy.special import expit
from sklearn.metrics import average_precision_score
from lazypass.solver import beta_binomial_logpmf
from .inputs import augmented, CACHE,OUT,count_inputs
from .bootstrap import Blocks,eligible,endpoint,groups,interval
from .study import SEEDS

DEEP = ['ratio','diff','ratio_plus','diff_plus']
PRIMARY = DEEP + ['published_MC','published_H11','H11_100_cap','focal','local','far','lp','ref','paired','hybrid','pair_plus','cnn','cnn_plus']
EXTRA = ['published_MC_100','published_H11_100','class','shared','offset','ridge','MC_0_base','MC_100_base','MC_100_cap','J15_100_cap',
         'J19_100_cap','H11_shift','H11_raw','H11_0_cap','H11_100_base','uncapped',
         'ref_odd','ref_even','paired_odd','paired_even','ref_odd_plus',
         'paired_odd_plus','alt_J15','alt_J19','alt_MC','d25','d50','d200']+[f'cnn{i}' for i in SEEDS]
PAIRS = [('lp', name) for name in DEEP]+[('ratio_plus','ratio'),('diff_plus','diff')]+[('lp',b) for b in ['published_H11','published_MC','H11_100_cap','H11_100_base','focal','local','far','ref',
                          'paired','cnn','MC_100_base','MC_100_cap','uncapped','alt_J15','alt_MC','alt_J19']]+[
         ('hybrid','lp'),('hybrid','pair_plus'),('hybrid','cnn'),('hybrid','cnn_plus'),
         ('cnn_plus','cnn'),('ref_odd_plus','lp'),('cnn_plus','lp'),('pair_plus','lp'),
         ('ridge','offset'),('offset','shared'),('ref','ridge'),('paired','ref')]
TOP = DEEP + ['lp','published_H11','published_MC','H11_100_cap','focal','local','far','ref','paired','hybrid','pair_plus','cnn','cnn_plus',
       'MC_100_base','uncapped']
BUDGETS = [.005,.01,.02,.05,.1]
WIDTHS = [1_000_000,250_000,5_000_000]


def dump(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')


def predictive(d,rho):
    metrics,deltas,swaps = [],[],[]
    for label,frame in groups(d).items():
        if label=='adastra':
            continue
        for width in WIDTHS:
            primary = width==WIDTHS[0]
            models = PRIMARY+EXTRA if primary else PRIMARY
            b = Blocks(frame,width)
            scores = b.metric(frame,models,rho)
            for metric,vals in scores.items():
                if primary:
                    for i,key in enumerate(models):
                        rec = dict(set=label,metric=metric,model=key,n=len(frame),blocks=b.size,
                                   **interval(vals[:,i]))
                        metrics.append(rec)
                for left,right in PAIRS:
                    if left in models and right in models:
                        deltas.append(dict(set=label,width=width,blocks=b.size,metric=metric,
                                       left=left,right=right,**interval(vals[:,models.index(left)]-
                                                                      vals[:,models.index(right)])))
            del scores,b
        for key in PRIMARY+EXTRA:
            v = frame[key].to_numpy()
            row = dict(set=label,model=key,metric='spearman',n=len(frame),
                       value=spearmanr(v,frame.y.to_numpy()).statistic)
            metrics.append(row)
        for key in ['ref','paired','hybrid','pair_plus']:
            x,rev = frame[key].to_numpy(),frame[key+'_swap'].to_numpy()
            swaps.append(dict(set=label,model=key,mean_abs=np.mean(abs(x+rev)),
                              opposite=np.mean(x*rev<0),same_sign=np.sum(x*rev>0),
                              total=len(x),r=np.corrcoef(x,-rev)[0,1]))
        print('Prediction intervals',label,flush=True)
    dump(metrics,'scores')
    dump(deltas,'contrasts')
    dump(swaps,'swap')


def ranking(d):
    rows,pairs,overlaps,sensitivity,curve,global_perf = [],[],[],[],[],[]
    for label,frame in groups(d).items():
        u = eligible(frame,label)
        obs,target = endpoint(u,label)
        b = Blocks(u)
        prevalence = b.total(target)/b.m
        tscore,chosen = {},{}
        for name in TOP:
            p = u[name].to_numpy()
            order = np.argsort(-abs(p),kind='stable')
            right = target&(p*obs>0)
            pos,neg = (p>0),(p<0)
            vals = b.top(p,dict(correct=right,any=target),BUDGETS)
            tscore[name] = vals['correct']
            incl = np.ceil(len(p)*np.array(BUDGETS)).astype(int)
            chosen[name] = set(order[:incl[1]])
            global_perf.append(dict(set=label,model=name,n=len(u),positive=target.sum(),
                                    ap=average_precision_score(target,abs(p)),direction=right[target].mean(),
                                    recall_alt=pos[target&(obs>0)].mean(),recall_ref=neg[target&(obs<0)].mean()))
            for j,(f,k) in enumerate(zip(BUDGETS,incl)):
                ix = order[:k]
                row = dict(set=label,model=name,budget=f,n=len(u),selected=k,positive=target.sum(),
                           prevalence=prevalence[0],correct=int(right[ix].sum()),any=int(target[ix].sum()),
                           ref=int(neg[ix].sum()),alt=int(pos[ix].sum()),
                           ref_right=int((right[ix]&neg[ix]).sum()),alt_right=int((right[ix]&pos[ix]).sum()),
                           recall=right[ix].sum()/target.sum(),**interval(vals['correct'][:,j]))
                assert abs(row['correct']/k-row['value'])<=1e-9
                row.update({'any_'+t:k0 for t,k0 in interval(vals['any'][:,j]).items()})
                row.update({'lift_'+t:k0 for t,k0 in interval(vals['any'][:,j]/prevalence).items()})
                rows.append(row)
            cutoffs = np.unique(np.r_[np.ceil(len(p)*np.geomspace(.002,.2,140)),incl].astype(int))
            totals = np.cumsum(right[order])
            for k in cutoffs:
                curve.append(dict(set=label,model=name,k=k,fraction=k/len(p),
                                  n_correct=int(totals[k-1]),precision=totals[k-1]/k,
                                  recall=totals[k-1]/target.sum()))
        for left,right in PAIRS:
            if left in TOP and right in TOP:
                for j,f in enumerate(BUDGETS):
                    pairs.append(dict(set=label,budget=f,left=left,right=right,
                                   **interval(tscore[left][:,j]-tscore[right][:,j])))
                a,c = chosen[left],chosen[right]
                overlaps.append(dict(set=label,left=left,right=right,k=len(a),shared=len(a&c),
                                     a_only=sum(target[i] and obs[i]*u[left].iat[i]>0 for i in a-c),
                                     b_only=sum(target[i] and obs[i]*u[right].iat[i]>0 for i in c-a)))
        for depth in [10,20,50,100]:
            v = eligible(frame,label,depth)
            for threshold in ([.4] if label=='adastra' else [.4,np.log(2.),np.log(3.)]):
                observed,hit = endpoint(v,label,threshold)
                for name in TOP+[f'cnn{i}' for i in SEEDS]:
                    p = v[name].to_numpy()
                    k = int(np.ceil(len(v)*.01))
                    ix = np.argsort(-abs(p),kind='stable')[:k]
                    sensitivity.append(dict(set=label,depth=depth,threshold=threshold,model=name,
                                    n=len(v),positive=int(hit.sum()),k=k,hit=int(hit[ix].sum()),
                                    correct=int((hit[ix]&(p[ix]*observed[ix]>0)).sum())))
        print('Ranking intervals',label,flush=True)
    for table,filename in [(rows,'top'),(pairs,'top_differences'),(overlaps,'overlap'),
                           (sensitivity,'top_sensitivity'),(curve,'curve'),(global_perf,'global_ranking')]:
        dump(table,filename)


def matched_baseline(d):
    """Same predicted side, substitution and depth stratum as each selection.

    Exact conditional expectation over draws without replacement in each
    stratum. Null uses the entire eligible panel, including the observed list.
    """
    rows = []
    for key,m in groups(d).items():
        v = eligible(m,key)
        n = (v.total_cover if key=='adastra' else v.n).to_numpy()
        classes = v.snv_idx.to_numpy()
        cat = 12*np.searchsorted([30,50,100,200,500,1000],n,side='right')+classes
        obs,target = endpoint(v,key)
        counts = np.bincount(cat)
        for name in DEEP + ['lp','hybrid','ref','H11_100_cap','cnn']:
            p = v[name].to_numpy()
            ix = np.argsort(-abs(p),kind='stable')[:int(np.ceil(.01*len(v)))]
            expected = 0.
            for sign in [-1,1]:
                chosen = ix[p[ix]*sign>0]
                hits = np.bincount(cat,weights=target&(obs*sign>0))
                expected += np.sum(hits[cat[chosen]]/counts[cat[chosen]])
            anyhit = np.bincount(cat,weights=target)
            rows.append(dict(set=key,model=name,k=len(ix),correct=(target[ix]&(obs[ix]*p[ix]>0)).sum(),
                             expected_correct=expected,any=target[ix].sum(),
                             expected_any=np.sum(anyhit[cat[ix]]/counts[cat[ix]])))
    dump(rows,'matched')


def published_calls(d):
    """Use donor-level AlleleDB calls without applying our effect threshold."""
    t = d[d.split.eq('alleledb')]
    rows = []
    for depth in (10,20):
        v = eligible(t,'alleledb',depth)
        x = v.alt_call.astype(int).to_numpy()
        y = v.ref_call.astype(int).to_numpy()
        call = x-y
        k = int(np.ceil(.01*len(v)))
        b = Blocks(v)
        for name in TOP:
            p = v[name].to_numpy()
            ix = np.argsort(-abs(p),kind='stable')[:k]
            rates = b.top(p,{'right':call*p>0,'hit':call!=0},[.01])
            rows.append(dict(model=name,depth=depth,n=len(v),unambiguous=(call!=0).sum(),
                             conflicting=(x*y).sum(),k=k,any=(call[ix]!=0).sum(),
                             correct=(call[ix]*p[ix]>0).sum(),**interval(rates['right'][:,0])))
    dump(rows,'published_calls')


if __name__=='__main__':
    frame = augmented()
    rho = count_inputs(frame)[2]
    predictive(frame,rho)
    ranking(frame)
    matched_baseline(frame)
    published_calls(frame)
