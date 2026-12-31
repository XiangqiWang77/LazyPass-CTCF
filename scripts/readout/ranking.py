"""Reference-favoring tails, evaluated at fixed budgets with fractional ties."""
from __future__ import annotations
import numpy as np
from .metrics import dump

BUDGETS=(.005,.01,.02,.05,.1)


def rank_stats(score,hit,other):
    """Sort increasing. Count tied values at the budget by their average yield."""
    z,inv,n=np.unique(np.asarray(score),return_inverse=True,return_counts=True)
    if not np.isfinite(z).all():raise ValueError('Ranked scores must be finite')
    count=np.bincount(inv,weights=np.asarray(hit,float))
    reverse=np.bincount(inv,weights=np.asarray(other,float))
    k=n.cumsum()
    pos=count.cumsum()
    ap=(count*(pos/k)).sum()/pos[-1]
    for f in BUDGETS:
        target=int(np.ceil(len(inv)*f))
        cases=np.interp(target,np.r_[0,k],np.r_[0,pos])
        contrary=np.interp(target,np.r_[0,k],np.r_[0,reverse.cumsum()])
        yield dict(n=len(inv),total=pos[-1],fraction=f,budget=target,cases=cases,
                   opposite=contrary,precision=cases/target,recall=cases/pos[-1],
                   enrichment=cases/target*len(inv)/pos[-1],ap=ap)


def main():
    from .biology import pools
    rates,distributions=[],[]
    for tag,t in pools(True):
        if tag=='train':continue
        low=t.y<=-2
        high=t.y>=2
        for name in ['tied_offset','tied_reference','tied','paired','tract','cnn','deep','motif']:
            if name not in t or t[name].isna().any():continue
            for row in rank_stats(t[name],low,high):
                rates.append(dict(panel=tag,model=name,**row))
        # Equal-frequency groups of out-of-sample predictions for display.
        order=t.sort_values('tied',kind='stable')
        for label,s in [('lowest',order.iloc[:int(np.ceil(len(t)*.01))]),('all',order),
                         ('long',t[t.run_alt>=6]),('short',t[t.run_alt<6])]:
            for name in ['tied','y']:
                for a in np.arange(-6,4.01,.05):
                    distributions.append(dict(panel=tag,group=label,n=len(s),measure=name,
                                               threshold=a,fraction=(s[name]<=a+1e-12).mean()))
    dump(rates,'ranking')
    dump(distributions,'distribution')


if __name__=='__main__':
    main()
