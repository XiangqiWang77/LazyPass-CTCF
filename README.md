# LazyPass for CTCF ChIP-seq

LazyPass predicts the natural log of the alternate-to-reference read ratio in CTCF ChIP-seq. A negative score favors reference reads. A frozen genome language model reads each reference window once. A weighted ridge regression fits the entire output layer.

The original model assigns different weights to each substitution. **LazyPass-CTCF** gives that layer two more measurements of a proposed change. Does it strengthen or weaken a CTCF motif? How many identical bases will occur in a row after the edit? Two projections of the frozen sequence vector adjust the responses to these measurements.

[CTCF layer](lazypass/context.py) · [CTCF weights and motifs](results_summary/readout/context.json) · [Original weights](results_summary/readout/coefficients.json) · [Results](results_summary/readout/) · [Reproduction guide](scripts/readout/README.md)

## Verify the results on a CPU

Run from the repository root with Python 3.11 and NumPy. The verification and format check work offline. They use the included coefficients and aggregate statistics.

```bash
python -m pip install numpy
python -m scripts.readout.verify
python -m scripts.readout.score --context --annotate --synthetic --out predictions.tsv
```

The verifier labels the original and CTCF-specific layers separately. It prints the two training-size comparisons from Tables 1 and S25 along with the timing results. It reconstructs weighted correlations and mean squared errors from [six sums per group](results_summary/readout/context_moments.csv). It checks validation penalties, ranking counts, model comparisons, timing ratios, a separate linear solve and both DNA strands. The format check creates 1,530 rows using generated features. The optional `--annotate` flag appends the H11 motif change and both run lengths to each prediction. The [scoring guide](scripts/readout/README.md#score-a-sequence) covers real reference DNA with a local Caduceus-PS checkpoint or feature file.

## What changed in prediction?

The primary test uses 10,038 SNVs on chromosomes 10, 20, 21 and 22. Each entry is a depth-weighted Pearson correlation with measured log ratios. All methods use the same training and validation variants. The AlleleDB column transfers the EN-TEx fits to 29,261 other sites.

| Predictor | EN-TEx | AlleleDB |
|---|---:|---:|
| Original LazyPass | 0.175 | 0.028 |
| H11 motif | 0.222 | 0.270 |
| Motifs and run lengths | 0.311 | 0.282 |
| Reference CNN, five fits | 0.237 | 0.067 |
| Nonlinear layer, five fits | 0.316 | 0.284 |
| **LazyPass-CTCF** | **0.321** | **0.281** |
| Both alleles encoded by the frozen model | 0.185 | 0.023 |
| DeepAllele, five fits | 0.281 | 0.324 |
| Paired CNN, five fits | 0.327 | 0.269 |
| Mean of paired CNN and DeepAllele | 0.337 | 0.318 |
| Mean of the 22-term ridge and DeepAllele | 0.333 | 0.322 |
| Mean of the 22-term ridge and the paired CNN | 0.339 | 0.296 |
| Mean of LazyPass-CTCF and DeepAllele | 0.337 | 0.319 |
| Mean of LazyPass-CTCF and paired CNN | 0.343 | 0.296 |

The last five rows average predictions from two methods with equal weights and require both alleles. The five paired CNN fits on EN-TEx averaged 0.316 individually. Averaging the predictions before computing the correlation gives 0.327. The [seed-level comparison](results_summary/readout/context_networks.csv) gives both summaries and the reruns. [Models and errors](results_summary/readout/context_accuracy.csv), [paired differences](results_summary/readout/context_differences.csv) and [fixed feature blocks](results_summary/readout/context_validation.csv) provide the underlying numbers.

All rows above use **28,398 training SNVs**. With [identical inputs](results_summary/readout/context_head_scores.csv), a single 540-parameter ridge layer reached 0.3206 on the EN-TEx test set and five 64-unit neural layers averaged at prediction time reached 0.3165. The [paired difference](results_summary/readout/context_head_changes.csv) was 0.0041 with a block standard error of 0.0046. The [larger fit](results_summary/readout/context_size.csv) uses **64,349 training SNVs** and the same validation and test chromosomes. The [expanded network fits](results_summary/readout/context_size_networks.csv) include individual seed results. At this size LazyPass-CTCF reached 0.322, the reference CNN 0.260 and the paired CNN 0.346. Combining DeepAllele with the paired CNN gave the highest weighted correlation (0.362). Combining it with LazyPass-CTCF gave the lowest weighted MSE (0.3860). The [paired comparisons](results_summary/readout/context_size_changes.csv) include block standard errors.

## Which sequence changes stand out?

Among 128 large H11 motif losses, 110 favored reference reads. Among 83 large gains, 63 favored alternate reads. On these 211 variants the [weighted correlation](results_summary/readout/context_strata.csv) rose from 0.065 to 0.708. Across 487 large changes in disjoint windows it rose from 0.118 to 0.759. The [directional analysis](results_summary/readout/context_direction.csv) includes four sets of variants. [Across six models](results_summary/readout/context_encoders.csv), applying the same CTCF feature construction gave 0.342 to 0.355 on the common 4,420-variant subset.

In the [matched assay analysis](results_summary/readout/context_matched.csv), the CTCF-preferred allele at large motif changes outside long runs accounted for 65.9% of reads on average in CTCF ChIP-seq and 56.9% in ATAC-seq (131 sites). For 167 sites paired with DNase-seq the two means were 65.9% and 60.7%. We paired observations within a site, donor and tissue, then averaged fractions over pairs within each site and over sites.

An alternate run is the stretch of identical bases that includes the new base. Strong reference skew means a smoothed log ratio at or below −2. The [run analysis](results_summary/readout/runs.csv) compares runs of six or more bases with shorter runs.

| CTCF evaluation | Long runs | Short runs |
|---|---:|---:|
| EN-TEx test | 25 / 163 | 127 / 9,875 |
| Additional EN-TEx windows disjoint from fitting | 76 / 416 | 220 / 23,725 |
| AlleleDB | 26 / 378 | 904 / 28,883 |

Ranking by absolute score found [41 sites with strong imbalance in either direction](results_summary/readout/context_tails.csv) among the first 101 SNVs, all with the observed direction. The lowest 101 LazyPass-CTCF scores included **36** strongly skewed variants. With the same budget, the original model found 29 and the paired CNN found 35. The [ranking table](results_summary/readout/context_ranking.csv) gives five budgets. The [tissue analysis](results_summary/readout/context_recurrence.csv) checks whether skew recurs in at least two tissues.

## How much context is needed?

Scoring the full 510-base window returns 1,530 substitutions. For a longer sequence the supplied interface uses a 256-base step and selects the nearest center. On the test chromosomes, [these tiled scores](results_summary/readout/context_positions.csv) had correlation 0.9994 with individually centered scores and weighted correlation 0.320 with the measured log ratios. On one NVIDIA RTX 5000 Ada GPU, the median time per map was 17.8 ms for LazyPass-CTCF and 4.75 s for a separate ridge predictor encoding both alleles with the same frozen model. The [matched timings](results_summary/readout/context_timing.csv) include returning predictions to host memory.

## Recreate the figures and tables

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/13_paper_figures.py
```

To draw the pipeline comparison and the motif results alone, run `python scripts/13_paper_figures.py workflow specificity`. The script writes vector PDFs and PNGs to `figures/readout/` and LaTeX rows to `paper/tables/readout/`. Tests and graphics run independently of the raw study files and pretrained encoders. The [guide](scripts/readout/README.md) lists the original inputs and training commands. Earlier CTCF motif work remains under `scripts/ctcf/`, including the shared count loaders and comparator code. The CTCF extension uses the files beginning with `context` in [the analysis code](scripts/readout/) and [the aggregate results](results_summary/readout/). Individual read counts, genomes and pretrained checkpoints stay local.
