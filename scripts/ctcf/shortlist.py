"""Time the full and bound-based rankers on already-loaded input strings."""
from __future__ import annotations
from time import perf_counter_ns
import numpy as np
import pandas as pd
from lazypass.ctcf import CTCF
from lazypass.ranking import shortlist
from .bootstrap import groups, eligible
from .metrics import dump, BUDGETS
from .inputs import CACHE


def evaluate(d):
    model = CTCF.load()
    rng = np.random.default_rng(86431)
    out,times = [],[]
    for key,t in groups(d).items():
        if key not in ('both','alleledb','adastra'):
            continue
        u = eligible(t,key)
        focal,score = u.local.to_numpy(),u.lp.to_numpy()
        args = model,u.seq_ref.to_list(),[255]*len(u),u.alt.to_list()
        ordered = np.argsort(-np.abs(score),kind='stable')
        for q in BUDGETS:
            k = int(np.ceil(q*len(u)))
            idx = ordered[:k]
            res = shortlist(*args,k)
            np.testing.assert_array_equal(idx,res.index)
            np.testing.assert_allclose(res.log_odds,score[idx],atol=1e-10)
            np.testing.assert_allclose(res.focal,focal[idx],atol=1e-10)
            assert abs(res.threshold - abs(score[idx[-1]]))<1e-10
            possible = np.sum(abs(focal)>=abs(score[idx[-1]]))
            out.append(dict(set=key,n=len(u),fraction=q,k=k,candidates=possible,flanks=res.evaluated,
                            threshold=res.threshold,max_error=abs(score[idx]-res.log_odds).max()))
        k = int(np.ceil(.01*len(u)))
        baseline = shortlist(*args,len(u),prune=False)
        np.testing.assert_array_equal(baseline.index,ordered)
        np.testing.assert_allclose(baseline.log_odds,score[ordered],atol=1e-10)
        for i in range(7):
            for mode in rng.permutation([False,True]):
                t0 = perf_counter_ns()
                a = shortlist(*args,k,prune=mode)
                dt = (perf_counter_ns()-t0)*1e-6
                np.testing.assert_array_equal(a.index,ordered[:k])
                np.testing.assert_array_equal(a.log_odds,baseline.log_odds[:k])
                times.append(dict(set=key,n=len(u),k=k,trial=i,method='pruned' if mode else 'full',
                                  ms=dt,flanks=a.evaluated))
        print(key,len(u),'verified',flush=True)
    dump(out,'pruning')
    dump(times,'pruning_timing')


if __name__ == '__main__':
    evaluate(pd.read_parquet(CACHE/'study.parquet'))
