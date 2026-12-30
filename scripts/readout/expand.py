"""Additional training loci, disjoint by chromosome from any EN-TEx test sequence."""
from __future__ import annotations
from scripts.ctcf.data import all_entex, KEYS, TEST, finish, reference_windows
from .fit import counts, CACHE


def main():
    existing=counts()
    base=existing[existing.split=='train']
    pool=all_entex()
    pool=pool[~pool.chrom.isin(TEST|{'chr8','chr9'})].sort_values(KEYS)
    extra=pool.merge(base[KEYS],on=KEYS,how='left',indicator=True,validate='one_to_one')
    extra=extra[extra._merge=='left_only'].drop(columns='_merge')
    add=finish(reference_windows(extra))
    add['split']='extra'
    assert set(add.chrom).isdisjoint(set(existing.loc[existing.split.isin(['test','reserve','val']),'chrom']))
    assert not set(add.seq_ref).intersection(existing[existing.split.isin(['test','reserve','val'])].seq_ref)
    print('Training chromosomes',len(pool),'initial',len(base),'additional checked',len(add))
    CACHE.mkdir(exist_ok=True)
    add.to_parquet(CACHE/'extra.parquet',index=False)


if __name__=='__main__':
    main()
