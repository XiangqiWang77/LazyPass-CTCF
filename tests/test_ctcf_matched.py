"""Local read-fraction tests using only synthetic observations."""
import numpy as np
import pandas as pd

from scripts.readout.context_matched import LINK, matching, records, summarize


def test_sum_before_depth_filter_and_match_on_tissue_and_donor(tmp_path):
    labels = ['chr', 'ref_start', 'ref_end', 'ref_allele', 'hap1_allele', 'hap2_allele',
              'experiment_accession', 'donor', 'tissue', 'assay', 'cA', 'cC', 'cG', 'cT']
    entries = [
        # Only the sum of the first two experiments meets the depth cutoff.
        ['d1', 'a', 'TF-ChIP-seq_CTCF', 6, 0, 0, 0],
        ['d1', 'a', 'TF-ChIP-seq_CTCF', 4, 0, 0, 0],
        ['d1', 'a', 'ATAC-seq', 9, 0, 1, 0],
        ['d2', 'a', 'TF-ChIP-seq_CTCF', 0, 0, 90, 0],
        ['d2', 'a', 'ATAC-seq', 1, 0, 9, 0],
        ['d1', 'b', 'ATAC-seq', 0, 0, 10, 0],
        ['d2', 'b', 'TF-ChIP-seq_CTCF', 0, 0, 19, 0],
        ['d1', 'c', 'TF-ChIP-seq_CTCF', 10, 0, 0, 0],
        ['d1', 'c', 'ATAC-seq', 9, 0, 0, 0],
    ]
    table = [['chr2', 7, 8, 'A', 'G', 'A', i] + row for i, row in enumerate(entries)]
    table += [['chr2', 7, 8, 'A', 'T', 'A', 11] + entries[0]]
    file = tmp_path / 'reads.txt'
    pd.DataFrame(table, columns=labels).to_csv(file, sep='\t', index=False)
    d = records(file, {('chr2', 7, 'A', 'G')}, ['TF-ChIP-seq_CTCF', 'ATAC-seq'])
    assert not d.duplicated(LINK + ['assay']).any()
    r = matching(d, 'ATAC')
    assert len(r) == 1 and r.pairs.item() == 2
    np.testing.assert_allclose(r[['chip', 'control']], [[.5, .5]])


def test_orient_motif_gain_and_retain_reference_direction_at_runs():
    data = pd.DataFrame([
        [1, 1, -.4, 3, .8, .6], [2, 9, .4, 5, .4, .7], [3, 1, .5, 6, .8, .7],
        [4, 1, .3, 6, .9, .8], [5, 1, -.1, 2, .6, .45],
    ], columns=['pos0', 'pairs', 'motif', 'run_alt', 'chip', 'control'])
    data['chrom'] = 'chr2'
    got = {r['group']: r for r in summarize(data, 'test', 'ATAC')}
    assert got['motif']['pairs'] == 10 and got['motif']['n'] == 2
    assert got['long_weak']['n'] == 1 and got['other']['n'] == 1
    np.testing.assert_allclose([got[k]['ctcf'] for k in ['motif','loss','gain','long','other']],
                               [.7, .8, .6, .85, .6])
    np.testing.assert_allclose([got[k]['delta'] for k in ['motif','loss','gain','long','other']],
                               [.25, .2, .3, .1, .15])
