# LazyPass-CTCF

Code and aggregate results for **LazyPass predicts when a nearby CTCF motif attenuates allelic imbalance**.

A variant changes the CTCF alignments that cross it. Nearby matches still contribute to the predicted signal on both alleles. LazyPass reports which allele is favored, the expected size of the imbalance and the strongest neighboring match relative to the affinity needed to halve that contrast.

## Check the main results

From a Python 3.11 environment with NumPy and SciPy, run the following commands on a CPU.

```bash
git clone https://github.com/XiangqiWang77/LazyPass-CTCF.git
cd LazyPass-CTCF
python -m pip install numpy scipy
python -m scripts.ctcf.verify
```

The [offline check](scripts/ctcf/verify.py) runs the fitted model on two **synthetic** examples, verifies the half-contrast calculation and compares the bounded ranking with exhaustive scoring. It then reconstructs these measurements from the [read-count frequency table](results_summary/ctcf/count_frequencies.csv).

| Held-out variants with a strong focal effect | SNVs | Favored-allele reads | Two distinct reads with different alleles |
|---|---:|---:|---:|
| EN-TEx, below threshold | 228 | 67.2% | 38.4% |
| EN-TEx, at or above | 42 | 53.2% | 44.9% |
| AlleleDB, below threshold | 686 | 75.6% | 27.5% |
| AlleleDB, at or above | 131 | 56.9% | 43.7% |

Each site receives equal weight. The two-read calculation ignores which allele the model favors. For $k$ alternate reads among $n$ total reads, the fraction of unordered read pairs carrying different alleles is $2k(n-k)/(n(n-1))$.

In [matched pairs](results_summary/ctcf/matched_shares.csv), the site with a sufficient flanking match had a smaller share of reads on the favored allele in **14 of 20** EN-TEx pairs and **76 of 110** AlleleDB pairs. The check reconstructs those totals and the mean differences of −16.3 and −14.4 percentage points.

The check also verifies the score bound and reconstructs changes to the first 1% of the rankings using [grouped score counts](results_summary/ctcf/membership_grid.csv). For example, 24 of 195 AlleleDB selections changed. The 24 incoming variants contributed 21 directional hits and the 24 outgoing variants contributed 13. The full list contained 173 hits compared with 165 using focal scores alone.

[Neighbor profiles](results_summary/ctcf/motif_tracks.csv) summarize the model signal at 130 held-out variants with one sufficient, separate CTCF match. In motif orientation, 129 shared matches carried G at position 10. The model's largest mean response to alternative bases occurred at this position, 54.9% of the focal contrast.

Across 335 comparable EN-TEx tissue pairs, median Spearman correlation of the measured log ratio was 0.813 at strong focal sites and 0.194 at weaker sites. Among 220 strong focal variants, two distinct tissues both showed a directional effect of at least 0.4 log units with probability 46.0% below the halving threshold and 23.5% at or above it. The [tissue calculations](scripts/ctcf/recurrence.py) give each variant equal weight. The offline check reconstructs these probabilities from [grouped tissue-pair counts](results_summary/ctcf/tissue_pair_counts.csv). For sites covered in $m$ tissues, divide the number of qualifying pairs by $m(m-1)/2$. Sum across coverage groups and divide by the total number of sites.

## Score two sequences

```bash
python -m lazypass.ctcf examples/ctcf.tsv predictions.tsv --explain
python -m lazypass.ctcf examples/ctcf.tsv first.tsv --top-k 1 --explain
```

Use new output filenames on each run. Both rows in [the example](examples/ctcf.tsv) specify the same G to A change. The focal log odds are −2.139 in both. Adding a second CTCF match 62 bases away changes the predicted G read share from 89.4% to 56.0%.

The input is a tab-separated file with a header and columns `id`, `sequence`, `pos` and `alt`. Give the reference sequence in ACGT, the zero-based variant index within it and one different alternate base. The full fitted model needs 109 bases on each side. A 219-base window with the variant at index 109 is sufficient. For shorter contexts, the ordinary scan uses complete motif placements only. Top-k mode requires full context.

* Positive `log_odds` favors the alternate. `alt_fraction` gives its predicted fraction among reads supporting either allele.
* `focal_log_odds` uses only the overlapping placements. `attenuation` is the fraction of the absolute focal log ratio lost when shared matches are included.
* With `--explain`, `flank_over_half` compares total shared affinity to the amount needed to halve the contrast. If `strongest_over_half` is at least 1, the largest single flanking placement suffices. Its signed midpoint offset and orientation refer to the supplied strand. Ratios are blank for negligible focal contrasts.
* `--top-k` returns the K highest absolute scores in descending order. Input order resolves ties. A bound on the focal score skips unnecessary flank scans.

For a dense map, `CTCF.load().scan(sequence)` in [lazypass.ctcf](lazypass/ctcf.py) returns an array with one row per position and four columns in ACGT order. The reference entries are zero.

For a particular variant, `score, focal, mass, flank = model.scan(sequence, parts=True)` exposes the terms in Eqs. (3) and (4), where `model = CTCF.load()`. Use the reference and alternate entries from `mass[pos]` as `ref` and `alt`. The call `model.half_affinity(ref, alt)` gives the shared affinity that halves the focal contrast. For a target `tau` between zero and the absolute focal score, `model.cutoff_affinity(ref, alt, tau)` gives the threshold in Eq. (7).

## Find a result

| Article | Analysis or code | Inputs and estimates |
|---|---|---|
| Equations 1–9 | [Scoring](lazypass/ctcf.py), [exact ranking](lazypass/ranking.py), [cutoff tests](tests/test_ctcf_threshold.py) | [Fitted motif](results_summary/ctcf/learned_matrix.csv), [parameters](results_summary/ctcf/model.json) |
| Figure 1 | [Observed counts](scripts/ctcf/read_pairs.py) | [Joint frequencies](results_summary/ctcf/count_frequencies.csv) |
| Figure 2 | [Training](scripts/ctcf/refit.py) | [Fixed motifs](results_summary/ctcf/validation.csv), [penalties](results_summary/ctcf/matrix_validation.csv) |
| Figure 3 | [Model profiles and substitutions](scripts/ctcf/atlas.py) | [Tracks](results_summary/ctcf/motif_tracks.csv), [logo counts](results_summary/ctcf/flank_bases.csv), [base changes](results_summary/ctcf/flank_substitutions.csv) |
| Figure 4 | [Matched variants](scripts/ctcf/matching.py), [allele balance](scripts/ctcf/read_pairs.py) | [Separation](results_summary/ctcf/placement_fractions.csv), [pairs](results_summary/ctcf/matched_shares.csv), [two reads](results_summary/ctcf/read_pairs.csv) |
| Table 1 | [Prediction accuracy](scripts/ctcf/metrics.py) | [Scores](results_summary/ctcf/scores.csv), [paired contrasts](results_summary/ctcf/contrasts.csv) |
| Figure 5 and Table 2 | [Shortlist changes](scripts/ctcf/placement.py) | [Score profiles](results_summary/ctcf/cutoff_profile.csv), [precision and recall](results_summary/ctcf/curve.csv), [cutoffs](results_summary/ctcf/placement_cutoff.csv), [rankings](results_summary/ctcf/top.csv) |
| Figure 6 | [Rank correlations](scripts/ctcf/atlas.py), [recurrence](scripts/ctcf/recurrence.py), [donor controls](scripts/ctcf/tissue_controls.py) | [Pairs](results_summary/ctcf/tissue_similarity.csv), [recurrence](results_summary/ctcf/tissue_recurrence.csv), [flags](results_summary/ctcf/tissue_rank.csv), [controls](results_summary/ctcf/tissue_controls.csv) |
| Figure 7 | [Timing](scripts/ctcf/timing.py) | [Direct, cached and update trials](results_summary/ctcf/scan_timing.csv) |
| Table 3 | [Shortlist timing](scripts/ctcf/shortlist.py) | [Work](results_summary/ctcf/pruning.csv), [times](results_summary/ctcf/pruning_timing.csv) |
| Figure S1 | [Motif-order controls](scripts/ctcf/specificity.py) | [Shuffles](results_summary/ctcf/decoys.csv), [positions](results_summary/ctcf/placement_distance.csv) |
| Figure S2 | [Flanking sensitivity](scripts/ctcf/atlas.py) | [Substitution means](results_summary/ctcf/flank_substitutions.csv), [affinity bins](results_summary/ctcf/placement_dose.csv) |
| Figure S3 | [Tissue analysis](scripts/ctcf/tissues.py) | [Tissue differences](results_summary/ctcf/tissue_detail.csv), [depth groups](results_summary/ctcf/depth_panels.csv) |

## Rebuild the figures and run the tests

```bash
python -m pip install -r requirements.txt
python scripts/13_paper_figures.py
python -m pytest -q
```

The plotting command writes ten vector PDF figures and 360 dpi PNG previews in `figures/paper/` and 32 LaTeX table bodies in `paper/tables/`. The tests require C11 and C++17 compilers for the exact-scan checks. The two example sequences, tests and plot inputs are included. The checks and plotting commands run offline on a CPU after installing the dependencies.

The [full analysis guide](scripts/ctcf/README.md) describes how to obtain the original inputs, refit the model and run the comparisons. It also explains the chromosome split, the external panels and the development of the analyses. Retraining requires the source datasets and separate checkpoints. This repository distributes aggregate measurements without locus identifiers or donor genotypes.
