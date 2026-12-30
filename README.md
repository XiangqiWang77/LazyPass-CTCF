# LazyPass for CTCF ChIP-seq

A frozen genome language model encodes the reference DNA once. LazyPass fits a linear output for each directed base substitution by weighted ridge regression. The score predicts the natural log of the alternate-to-reference read ratio. Negative scores favor the reference.

[Final layer](lazypass/readout.py) · [Trained weights](results_summary/readout/coefficients.json) · [Aggregate results](results_summary/readout/) · [Reproduction guide](scripts/readout/README.md)

## Verify the results on a CPU

Run from the repository root with Python 3.11 and NumPy. The verification and format check work offline. They use the included coefficients and aggregate statistics.

```bash
python -m pip install numpy
python -m scripts.readout.verify
python -m scripts.readout.score --synthetic --out predictions.tsv
```

The verifier reconstructs weighted correlations and mean squared errors from [six sums per group](results_summary/readout/moments.csv). It checks validation penalties, ranking counts, model comparisons, timing ratios, a separate linear solve and both DNA strands. The format check creates 1,530 rows using generated features. The [scoring guide](scripts/readout/README.md#score-a-sequence) covers real reference DNA with a local Caduceus-PS checkpoint or feature file.

## What changes when the last layer knows the alternate base?

The common test set has 4,420 variants on chromosomes 10, 20, 21 and 22. All three designs allow a separate intercept per substitution. The entries are weighted correlations with measured log ratios. Each fit selects its penalty on chromosomes 8 and 9.

| Frozen encoder | One shared slope | Slope by reference base | Slope by substitution |
|---|---:|---:|---:|
| Caduceus-PS | 0.049 | 0.086 | **0.154** |
| Caduceus-PH | 0.067 | 0.100 | **0.156** |
| HyenaDNA | 0.070 | 0.089 | **0.128** |
| NT-v2 | 0.089 | 0.107 | **0.173** |
| DNABERT-2 | 0.040 | 0.059 | **0.077** |
| Evo 2 | 0.054 | 0.055 | **0.064** |

The [full comparison](results_summary/readout/encoders.csv) includes standard errors and paired encoding. For dense scans we use the strand symmetry of Caduceus-PS. Six fitted readouts expand into 12 directed substitutions. On the full 10,038-variant EN-TEx test set the resulting weighted correlation is **0.175**. With [five random initializations of the same frozen architecture](results_summary/readout/pretraining.csv), the average correlation rises from 0.118 for a shared slope to 0.178 for separate slopes. Direct transfer of the pretrained LazyPass model to 29,261 AlleleDB variants gives **0.028**. See [accuracy](results_summary/readout/accuracy.csv) and [paired contrasts](results_summary/readout/comparisons.csv).

## Which observations recur?

Strong reference skew means a smoothed log ratio at or below −2. An alternate run is the stretch of identical bases that includes the substituted base. The [context analysis](results_summary/readout/runs.csv) compares runs of at least six bases with shorter runs.

| CTCF evaluation | Long runs | Short runs |
|---|---:|---:|
| EN-TEx test | 25 / 163 | 127 / 9,875 |
| Additional EN-TEx windows disjoint from fitting | 76 / 416 | 220 / 23,725 |
| AlleleDB | 26 / 378 | 904 / 28,883 |

The 101 lowest-scoring EN-TEx variants included **29** with strong reference skew. The [five frozen controls](results_summary/readout/initialization_lists.csv) found 24 to 26 in lists of the same size. Their shared hits with the pretrained readout ranged from 24 to 25. See [paired differences and standard errors](results_summary/readout/initialization_contrasts.csv).

At a fixed budget of 200 EN-TEx variants, the union of the top one percent from LazyPass and a CTCF motif ranking contained 48 strongly skewed observations. The first 200 LazyPass scores contained 33 and the first 200 motif scores contained 27. [Equal-size comparisons](results_summary/readout/budget.csv) also report additional windows and AlleleDB.

## Recreate the figures and tables

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/13_paper_figures.py
```

The script writes vector PDFs and PNGs to `figures/readout/` and LaTeX rows to `paper/tables/readout/`. Tests and graphics run independently of the raw study files and pretrained encoders. The [guide](scripts/readout/README.md) lists the original inputs and training commands. Earlier CTCF motif work remains under `scripts/ctcf/`, including the shared count loaders and comparator code. The current method, trained coefficients and figure inputs are under `readout/` in the respective directories.
