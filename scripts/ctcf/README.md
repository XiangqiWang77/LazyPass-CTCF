# Earlier CTCF motif analysis

The current [LazyPass analysis](../readout/README.md) fits a ridge readout on frozen genome model features. This directory supplies its count panels, feature extraction and comparison models. The rest of this guide records the earlier motif experiments.

[Example and results guide](../../README.md) · [Aggregate results](../../results_summary/ctcf/) · [Plots](graphics.py) · [Table generator](tables.py)

The earlier study asks when a shared CTCF match changes the prioritization of heterozygous variants. The fitted model and all figure inputs are included. The [scorer](../../lazypass/ctcf.py), [ranking algorithm](../../lazypass/ranking.py), and [example](../../examples/ctcf.tsv) work offline with NumPy and SciPy.

## Verify the distributed results

Run `python -m scripts.ctcf.verify` to check the two synthetic sequences and recompute read fractions, substitution averages, tissue comparisons and 1% list changes from the aggregate tables. It needs NumPy and SciPy only.

From the repository root, use a Python 3.11 environment with C11 and C++17 compilers. Set `CC` and `CXX` if the defaults `cc` and `c++` are unsuitable. The CTCF tests use synthetic and aggregate data.

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_ctcf_*.py
```

The tests check the matrix likelihood gradient, strand and allele symmetries, numerical roots of the half-contrast equation, direct versus cached scoring, tied lists, pair assignment, repeated genomic blocks and consistency across aggregate tables.

## Source data for retraining

These files are needed only to reconstruct the observations or repeat fitting. Work in a fresh checkout if preserving the distributed results. Run resource-intensive steps on an allocated compute node. The scripts place study records and model caches in `paper/cache/ctcf` and summaries in `results_summary/ctcf`. Reuse a cache only with its original input files, model and split.

| Local path under `assets/` | Input |
|---|---|
| `datasets/entex/hetSNVs_default_AS.tsv` and `datasets/entex/SNPs_motif_cCRE.txt.gz` | EN-TEx allele counts and cCRE annotation as described in Section S2 |
| `datasets/genomes/hg38.fa` and `hg38.fa.fai` | Indexed UCSC hg38 reference |
| `datasets/jaspar/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt` | JASPAR release with MA0139.2 |
| `datasets/vendor/DeepAllele-public/` | Author source at `012fa53a4159c738e320fbdd594cc79085fefc05`. The adapter checks both Python source hashes |
| `checkpoints/caduceus-ps-131k/` | Local Caduceus-PS 131k checkpoint and tokenizer |

For a fully offline run, also place the following inputs under `paper/cache/ctcf/`. The loaders verify checksums. When missing, the data loaders attempt to retrieve the corresponding source files. The plotting and scoring commands never call those loaders.

* `alledb/accB.tgz`, `alledb/ASB.tgz` and `alledb/hg19ToHg38.over.chain.gz` are the AlleleDB autosomal v2.1 archives and UCSC chain in [data.py](data.py).
* `CTCF_HUMAN.tsv` is the CTCF table from ADASTRA Mabel 6.1, Zenodo record 14174114. See [calls.py](calls.py).
* `MA0139.1.jaspar`, `MC12715.json` and `hoc.tgz` are the JASPAR matrix, MotifCentral fit 12715 and HOCOMOCO v11 human core PWM archive in [inputs.py](inputs.py).

The analysis environment included NumPy 2.2.6, SciPy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1, pyarrow 27.0.0, pyfaidx 0.9.4 and pyliftover 0.4.1. Neural runs used PyTorch 2.9.1 with CUDA 12.8, transformers 4.49.0, einops 0.8.2, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. GPU results may vary across hardware and libraries.

## Analysis order

The EN-TEx split uses training chromosomes 1–7 and 11–19, validation chromosomes 8 and 9 and test chromosomes 10, 20, 21 and 22. The 5,618 additional test variants share donors and chromosomes with the original 4,420. The external count and call panels exclude overlapping windows. Sections S1 and S2 specify selection and exclusions.

First reconstruct the panels, fit the training-count responses and compare the fixed matrices, distances and penalties on validation data.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for task in data calls inputs fixed background distance local
do
    python -m scripts.ctcf."$task" || exit 1
done
for prior in H11 MC J15 J19
do
    python -m scripts.ctcf.refit --motif "$prior" || exit 1
done
python -m scripts.ctcf.refit --radius 0
python -m scripts.ctcf.refit --no-ceiling
```

Repeat the sequence controls on a GPU. The compact paired CNN and published DeepAllele architecture use distinct trainers. Only [deepallele.py](deepallele.py) loads the published architecture for the primary comparison.

```bash
python -m scripts.ctcf.gpu --steps features cnn
python -m scripts.ctcf.deepallele
```

Continue on the CPU. The probe fits use the stored features. Stage `study` assembles the original scores. Stage `deep_metrics` adds both DeepAllele outputs. All plus signs in the tables denote fixed means of two log scores. The motif model and all neural models can be evaluated independently.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.ctcf.probes
python -m scripts.ctcf.probes --paired
for task in study deep_metrics metrics expanded unique robust spatial specificity replicate tissues placement matching read_pairs atlas tissue_controls recurrence timing shortlist
do
    python -m scripts.ctcf."$task" || exit 1
done
```

The final paragraph of Section S7 uses another split for validation only. The training chromosomes are listed there. The filtered ADASTRA outcome table for this analysis contains only chromosomes 8 and 9. The first and third commands below use a CPU. The second trains five models on a GPU.

```bash
python -m scripts.ctcf.screen_data
python -m scripts.ctcf.screen_da
python -m scripts.ctcf.screen_features --refit
```

Run `python scripts/13_paper_figures.py` to rebuild all figures and table bodies. The [LaTeX macros](../../paper/table_style.tex) accompany the exported rows. Timing numbers reflect the recorded machine. Aggregate regression checks refer to the released run.

## Reading the summaries

* `both` combines the original and additional EN-TEx test observations. `test` and `reserve` are separate sorts. `alleledb` and `adastra` are external groups.
* `lp` uses the fitted matrix with 100 bp flanks. `local` removes the flanks with parameters fixed. `focal` refits the matrix without flanks. `ratio` and `diff` are the two published-network outputs in alternate-to-reference order. `hybrid` averages LazyPass and the reference probe.
* `count_frequencies.csv` tabulates how many sites have each pair of pooled allele counts, by panel and threshold group. Each site has equal weight in `read_pairs.csv`. The group splits use the trained model and the two-read endpoint is invariant under allele exchange. The depth-20 rows repeat this descriptive analysis using the higher minimum depth.
* `match_distance_reads.csv` groups the read fraction to the nearest percentage point and keeps the absolute distance of a sufficient match. `matched_shares.csv` tabulates the two fractions in each matched comparison to 0.01 percentage point. This precision preserves the direction of every difference in the reported panels.
* `membership_grid.csv` groups scores into bins of width 0.025 beginning at the focal and full cutoffs. Negative bin numbers are below the respective cutoff. The offline check uses these counts to reconstruct both lists. Figure 5a uses `cutoff_profile.csv` for the displaced variants, marking the exact full-score cutoff with `at_cutoff=1`. Selection uses unrounded scores.
* [Sequence and tissue profiles](atlas.py) reconstruct the strongest separated placement per variant. `motif_tracks.csv` reports the mean signal over windows by distance. `flank_bases.csv` holds base counts, and `flank_substitutions.csv` gives mean changes as a fraction of the focal contrast. The four assignments include the unchanged base. The `other_mean` column averages the three alternatives.
* `tissue_similarity.csv` reports rank correlations over shared covered variants. Exact ratios $(2k+1)/(2(n-k)+1)$ preserve ties after orienting the counts to the favored allele. `tissue_controls.csv` compares matched sets and distinct donors. `tissue_pair_counts.csv` groups qualifying and expected pairs by the number of covered tissues per variant. The offline check divides the pair counts in each group by the number of possible pairs per site, then averages over sites. `tissue_recurrence.csv` averages the probability of a directional or unsigned event in two tissues over variants, including a fixed-depth calculation with hypergeometric sampling. See [controls](tissue_controls.py) and [recurrence](recurrence.py).
* `wr` is depth-weighted Pearson correlation. `nll` is the mean negative log count probability. `top.csv` distinguishes all magnitude or call hits from directionally correct successes. The first observation in each bootstrap calculation is the original sample, followed by 2,000 resamples of occupied blocks. In tables with uncertainty, parentheses give the sample standard deviation of the finite resampled statistics (`se`). Earlier `lo` and `hi` fields are retained for compatibility with previous aggregate files.
* [Initial scope](analysis_plan.md), [comparison decisions](comparisons.md), [tissue analysis](tissues.md) and [placement analysis](placement.md) document the retrospective development of these comparisons.
