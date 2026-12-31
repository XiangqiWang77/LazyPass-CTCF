"""Matched read fractions at EN-TEx CTCF sites. No model is fitted to these counts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lazypass import DATA_ROOT
from scripts.ctcf.tissues import KEY
from .metrics import Blocks, cohort, dump, summary

LINK = KEY + ['donor', 'tissue']
ASSAYS = {'TF-ChIP-seq_CTCF': 'CTCF', 'ATAC-seq': 'ATAC', 'DNase-seq': 'DNase'}
SETS = ('both', 'replicate', 'additional')


def records(file, sites, assays):
    """Keep only donor-tissue pairs that can be joined to the CTCF panel."""
    ids = {a.encode(): ASSAYS[a] for a in assays}
    positions = {(chrom.encode(), str(int(pos)).encode()) for chrom, pos, _, _ in sites}
    rows = []
    with file.open('rb') as stream:
        names = next(stream).decode().rstrip().split('\t')
        if names[7:14] != ['donor', 'tissue', 'assay', 'cA', 'cC', 'cG', 'cT']:
            raise ValueError('Different allele count format')
        for line in stream:
            chrom, pos, _ = line.split(b'\t', 2)
            if (chrom, pos) not in positions:
                continue
            v = line.rstrip().split(b'\t')
            if v[9] not in ids:
                continue
            ref, h1, h2 = (s.upper().decode() for s in v[3:6])
            if h1 == h2 or ref not in {h1, h2}:
                continue
            alt = h1 if ref == h2 else h2
            key = chrom.decode(), int(pos), ref, alt
            if key not in sites:
                continue
            cr, ca = (int(v[10 + 'ACGT'.index(b)]) for b in (ref, alt))
            rows.append((*key, v[7].decode(), v[8].decode(), ids[v[9]], cr, ca))
    data = pd.DataFrame(rows, columns=LINK + ['assay', 'cr', 'ca'])
    return data.groupby(LINK + ['assay'], as_index=False)[['cr', 'ca']].sum()


def matching(d, assay, depth=10):
    """Average equally over shared donor-tissue pairs, then over variants."""
    data = d[d.cr + d.ca >= depth].copy()
    data['frac'] = data.cr / (data.cr + data.ca)
    def sample(name):
        return data.loc[data.assay == name, LINK + ['frac']].rename(columns={'frac': name})
    z = sample('CTCF').merge(sample(assay), on=LINK, validate='one_to_one')
    return z.groupby(KEY, as_index=False).agg(
        pairs=('CTCF', 'size'), chip=('CTCF', 'mean'), control=(assay, 'mean'))


def summarize(pair, name, assay):
    long = pair.run_alt >= 6
    loss, gain = pair.motif <= -.4, pair.motif >= .4
    groups = {'motif': (loss | gain) & ~long, 'loss': loss & ~long, 'gain': gain & ~long,
              'long': long, 'long_weak': long & ~(loss | gain),
              'other': ~long & ~(loss | gain)}
    assert (groups['motif'].astype(int) + long + groups['other'] == 1).all()
    for group, keep in groups.items():
        q = pair[keep]
        if q.empty:
            raise ValueError((name, assay, group))
        # A large gain favors ALT. In every other group report the REF fraction.
        flip = q.motif.ge(.4).to_numpy() if group in ('motif', 'gain') else np.zeros(len(q), bool)
        v = q[['chip', 'control']].to_numpy()
        p = np.where(flip[:, None], 1-v, v)
        b = Blocks(q)
        a, c = (b.total(p) / b.m[:, None]).T
        yield dict(panel=name, assay=assay, group=group, n=len(q), blocks=b.size,
                   pairs=int(q.pairs.sum()), sum_ctcf=p[:, 0].sum(), sum_control=p[:, 1].sum(),
                   **summary(a, 'ctcf'), **summary(c, 'control'), **summary(a-c, 'delta'))


def main():
    from .context_eval import make_panel
    data = make_panel()
    keys = []
    for p in SETS:
        sl = cohort(data, p)[['chrom', 'pos0', 'ref', 'alt', 'c_ref', 'c_alt', 'motif', 'run_alt']]
        keys.append(sl.rename(columns={'ref': 'reference'}).assign(panel=p))
    q = pd.concat(keys, ignore_index=True)
    sites = set(q[KEY].itertuples(index=False, name=None))
    assert len(sites) == len(q) == 10038 + 24141 + 2756
    folder = DATA_ROOT / 'entex'
    first = records(folder / 'hetSNVs_default_AS.tsv', sites, ['TF-ChIP-seq_CTCF', 'ATAC-seq'])
    check = first[first.assay == 'CTCF'].groupby(KEY, as_index=False)[['cr', 'ca']].sum()
    check = q.merge(check, on=KEY, validate='one_to_one')
    assert len(check) == len(q)
    np.testing.assert_array_equal(check[['cr', 'ca']].to_numpy(), check[['c_ref', 'c_alt']].to_numpy())
    print('All measured CTCF counts verified', len(check), flush=True)
    other = records(folder / 'hetSNVs_default_AS_DNase.tsv', sites, ['DNase-seq'])
    counts = pd.concat([first, other], ignore_index=True)
    out = []
    for assay in ('ATAC', 'DNase'):
        matched = q.merge(matching(counts, assay), on=KEY, validate='one_to_one')
        for p in SETS:
            g = matched[matched.panel == p]
            print(p, assay, len(g), 'CTCF sites matched', flush=True)
            out.extend(summarize(g, p, assay))
    dump(out, 'context_matched')


if __name__ == '__main__':
    main()
