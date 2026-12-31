# Reproducing the CTCF readout

Run commands from the repository root. [readout.py](../../lazypass/readout.py) contains the closed-form solver and original readout. [context.py](../../lazypass/context.py) implements the motif and run measurements and the CTCF-specific linear layer. [context.json](../../results_summary/readout/context.json) holds its 540 fitted coefficients, normalization constants, two fixed matrices, training dispersion and penalty. [coefficients.json](../../results_summary/readout/coefficients.json) holds the original substitution weights. All aggregate inputs for the figures are in [results_summary/readout](../../results_summary/readout/).

## Check the results offline

Python 3.11 and NumPy suffice for these two commands.

```bash
python -m scripts.readout.verify
python -m scripts.readout.score --context --synthetic --out predictions.tsv
```

The first command checks the model, aggregate moments, selections and counts. The second checks the TSV format using random features and DNA. For a real sequence the features must come from the matching reference and encoder.

The verifier checks both [CTCF-specific moments](../../results_summary/readout/context_moments.csv) and the corresponding sums for the training-size comparison. For the original readout it sums the six columns in [moments.csv](../../results_summary/readout/moments.csv) within each model and evaluation set. Each term is weighted. With $C_{yz}=S_{yz}-S_yS_z/S_w$, the reported correlation is $C_{yz}/\sqrt{C_{yy}C_{zz}}$ and the weighted squared error is $(S_{yy}+S_{zz}-2S_{yz})/S_w$. For the full EN-TEx test set it pools the sums for `test` and `reserve` before centering. Standard errors use 2,000 paired resamples of one-megabase blocks in the local analysis and are included in the summary tables.

## Score a sequence

Use a single FASTA record containing only A, C, G and T. The GPU route requires a local Caduceus-PS model with its tokenizer and trusted implementation under `assets/checkpoints/caduceus-ps-131k/`. It reads 510 bases at a time. For longer sequences the stride is 256 bases, with the final window ending at the last base. Each position uses the window with the nearest center. The first and last positions have one-sided context. For an internal region, include at least 127 flanking bases on either side and supply at least 510 bases in total. With that padding, every position of interest has the full motif search radius plus the nine bases needed to complete a 19-base match. Retain the rows for the region of interest and subtract the left padding length to recover positions within that region.

```bash
python -m scripts.readout.score --context --fasta region.fa --out scores.tsv --save-features features.npy
```

To reuse a feature file on a CPU with NumPy, run

```bash
python -m scripts.readout.score --context --fasta region.fa --features features.npy --out rescored.tsv
```

Use `--context` for LazyPass-CTCF. Omit that flag to use original LazyPass. The two predictions can use the same saved reference features. The CTCF calculation reads the letters from each full tile before retaining its assigned positions. The array has one row per base and 1,024 columns. The first 512 are the Caduceus-PS layer 16 channels and the last 512 are their means over the same position and up to five bases on either side. For the CPU interface `summarize(hidden)` constructs this array from a single window of base-aligned hidden states. The GPU extraction rounds the pooled features through float16. The FASTA and features must have the same orientation and order. Outputs use one-based positions relative to the FASTA. The three alternate bases per row of the score matrix are written as three TSV records in A, C, G, T order with the reference omitted. Existing output files are protected.

Add `--annotate` to either scoring command to append three columns to the standard four-column TSV. This step uses only the sequence letters. It preserves the predicted log ratio and reuses the same tile boundaries. The scan benchmark times prediction through the transfer to host memory, before optional annotation and TSV writing.

| Annotation | Interpretation |
|---|---|
| `h11_change` | Signed change in the fitted H11 motif-only score. Positive favors ALT. The study groups changes of magnitude at least 0.4 as large. |
| `ref_run` | Length of the identical-base run through the reference position. |
| `alt_run` | Length of the run through the newly substituted base. Six or more places the edit in the long-run group. |

The annotation uses the [three H11 response parameters](../../results_summary/ctcf/motif_fits.json) fitted on the training data. The ridge predictor uses its own six contrasts. A run is counted within the 510-base input and includes the focal base.

A negative score favors reference reads. The fitted outcome is $\log[(A+0.5)/(R+0.5)]$ with alternate and reference counts $A$ and $R$. The ratio measures ChIP-seq read imbalance. Binding and read alignment can both contribute.

## Fit and scan

[fit.py](fit.py) fixes the reference embeddings, estimates dispersion on training counts and fits a 23-value ridge path. Within a substitution group the intercept is free. Center the features and responses by their weighted means. With centered inputs $X,u$ and diagonal weights $W$, the slope is

$$
\widehat{\beta}=(X^\top W X+\lambda I)^{-1}X^\top W u.
$$

The implementation factors the smaller Gram matrix once per slope group. The model minimizes validation weighted mean squared error across all substitutions. Original LazyPass uses penalty 100. Six complementary pairs share parameters. Reversing the channels separately in both halves of each slope produces a matrix with 12 output columns. A position reads the three columns matching its reference base. [iterations.py](iterations.py) evaluates the count-likelihood comparison separately.

[context_fit.py](context_fit.py) computes six CTCF motif changes and 16 run terms. The six complementary pairs each have one free offset. All rows share 534 penalized coefficients, one for each standardized measurement and 256 for each interaction between a fixed scalar and the centered neighborhood vector. The two scalars are a signed motif change and the clipped length of the alternate run. They are fixed before fitting. Within-pair centering eliminates the offsets, so one eigendecomposition suffices for all 23 values of the penalty. Chromosomes 8 and 9 selected 0.316227766 for this layer. [Validation paths](../../results_summary/readout/context_validation.csv) give all candidate losses. [Independent numerical checks](../../results_summary/readout/context_equations.csv) use an augmented design with six explicit offsets.

## Rebuild all plots

Use the pinned figure environment in the repository. In the reviewer checkout use `python -m pip install -r requirements.txt`. The author checkout uses `paper/requirements.txt` for plots and PDF checks. The local test suite also uses pytest and scikit-learn.

```bash
python scripts/13_paper_figures.py
python -m pytest -q tests/test_ctcf_ridge.py tests/test_ctcf_conditioned.py
```

[graphics.py](graphics.py) and [ink.py](ink.py) draw twelve figures in Matplotlib with boxed axes, inward ticks and the same blue and amber palette. [tables.py](tables.py) and [context_tables.py](context_tables.py) build the main and supplementary tables. To recreate the pipeline comparison and the two contrasts in motif prediction, use `python scripts/13_paper_figures.py workflow specificity`. The H11 consensus supplies the letters in the diagram. The number of paired inputs counts full DNA sequences, including the reference. Panel 2A uses the signed H11 extremes in `context_direction.csv`. Panels 2B and 2C plot `wr` for the small and large motif groups in `context_strata.csv`. Figure 7B reads the C rows of `context_gap_profile.csv` and omits positions with no eligible change. The shaded bands span empirical quartiles. All commands in this section work without the original study data or model checkpoints.

## Repeat the original experiments

Use a separate working copy to preserve the distributed results. On a cluster, run these steps on allocated compute nodes. Model inputs and all variant-level data stay in the local directories `assets/` and `paper/cache/ctcf/`. The CTCF data loaders and the sequence-specific controls are shared with earlier experiments.

The analysis used NumPy 2.2.6, SciPy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1, pyarrow 27.0.0, pyfaidx 0.9.4, pyliftover 0.4.1 and a C++17 compiler. Neural experiments used PyTorch 2.9.1, CUDA 12.8, transformers 4.49.0, einops 0.8.2, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. Each checkpoint also requires its local model implementation and dependencies. Hardware and arithmetic affect timings and the last digits of scores.

### Local inputs

| Under `assets/` | Contents |
|---|---|
| `datasets/entex/hetSNVs_default_AS.tsv` and `datasets/entex/SNPs_motif_cCRE.txt.gz` | EN-TEx CTCF and ATAC-seq counts and cCRE annotation |
| `datasets/entex/hetSNVs_default_AS_DNase.tsv` | EN-TEx DNase-seq counts for the paired comparisons at CTCF sites |
| `datasets/genomes/hg38.fa` and `hg38.fa.fai` | Indexed human reference |
| `datasets/jaspar/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt` | Matrix archive for the fixed-motif comparisons |
| `datasets/vendor/DeepAllele-public/` | ChIP model source at `012fa53a4159c738e320fbdd594cc79085fefc05`. The adapter checks its source hashes |
| `checkpoints/<encoder>/` | Local checkpoint with its tokenizer, using the six names below |

For an offline reconstruction also place the following source files under `paper/cache/ctcf/`. The shared data loaders verify checksums and may request missing sources during reconstruction.

* `alledb/accB.tgz`, `alledb/ASB.tgz` and `alledb/hg19ToHg38.over.chain.gz` supply the AlleleDB v2.1 count files and coordinate mapping in [data.py](../ctcf/data.py).
* `CTCF_HUMAN.tsv` is the CTCF member of ADASTRA Mabel 6.1, Zenodo record 14174114. The [archive loader](../ctcf/calls.py) preserves the historical feature-cache order and the excluded intervals in the outside-panel comparison. These calls contribute no training responses.
* `MA0139.1.jaspar`, `MC12715.json` and `hoc.tgz` are the archives used by the [fixed-matrix loader](../ctcf/inputs.py). The H11 control uses HOCOMOCO v11 human CTCF. The CTCF layer uses that matrix together with MotifCentral 12715.

### Build the count and sequence panels on a CPU

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for step in data calls inputs fixed unique
do
    python -m scripts.ctcf."$step" || exit 1
done
python -m scripts.readout.outside
python -m scripts.readout.expand
python -m scripts.readout.tiles prepare
python -m scripts.readout.confirm prepare
```

The [data loader](../ctcf/data.py) pools counts by chromosome, zero-based coordinate and alleles. A sample of 36,000 variants is drawn with seed 2026. Training uses chromosomes 1–7 and 11–19. Validation uses 8 and 9. The shared test set uses 10, 20, 21 and 22. The full test adds 5,618 unsampled variants on the same four chromosomes. The extra pool on training chromosomes is used in two separate analyses. The disjoint-window analysis fixes the original weights and excludes any overlap or exact sequence match in either orientation with fitting and validation windows. The training-size analysis fits a new model on all 64,349 training SNVs.

### Extract features and fit sequence controls on a GPU

```bash
python -m scripts.ctcf.gpu --steps features cnn
python -m scripts.readout.pretraining generate
python -m scripts.ctcf.deepallele
for encoder in caduceus-ps-131k caduceus-ph-131k hyenadna-medium-160k nt-v2-500m-ms dnabert2-117m evo2-1b-base
do
    python -m scripts.readout.extract "$encoder" || exit 1
done
```

[pretraining.py](pretraining.py) initializes the Caduceus-PS architecture from its configuration with five seeds, keeping each model frozen for the same comparison. [extract.py](extract.py) writes center and neighborhood features for the original 36,000 variants to `assets/features/<encoder>/`. Use an empty feature directory when rebuilding these files. The ranking check in [initialization_lists.py](initialization_lists.py) reuses the penalty selected for each initialization and compares the same test variants. The shared GPU module supplies a second Caduceus-PS extraction for the complete count panels. The second allele is encoded for the paired benchmark.

### Fit the closed-form models on a CPU

```bash
python -m scripts.readout.fit extended export
python -m scripts.readout.timing
python -m scripts.readout.fit caduceus-ps-131k caduceus-ph-131k hyenadna-medium-160k nt-v2-500m-ms dnabert2-117m evo2-1b-base
python -m scripts.readout.controls
python -m scripts.readout.iterations
python -m scripts.readout.rotations
python -m scripts.readout.orders
python -m scripts.readout.pretraining evaluate
python -m scripts.readout.initialization_lists
```

[timing.py](timing.py) measures fitting from cached features with one CPU thread. It separately measures the full path with validation, a direct solve at fixed penalty, and the optional likelihood updates. The validation file repeats the selected correlation and total fit time for the whole path on each candidate row.

### Run full scans on a GPU

```bash
python -m scripts.readout.scan
python -m scripts.readout.tiles scan
python -m scripts.readout.strands
```

The [timing comparison](scan.py) uses 32 randomly sampled 510-base test windows with tokenized inputs already on one NVIDIA H200. It measures two separately trained predictors. The paired model uses the reference vector and the edited-minus-reference difference. [strands.py](strands.py) independently encodes both orientations of all test windows.

### Aggregate and check on a CPU

```bash
python -m scripts.readout.tiles evaluate
python -m scripts.readout.sensitivity size extra donors external
for step in evaluate biology alternatives ranking lists audit budget
do
    python -m scripts.readout."$step" || exit 1
done
```

The [model comparisons](evaluate.py) report weighted and ordinary correlations and weighted squared error. [biology.py](biology.py) handles alternate runs, matched controls and recurrence across tissues. [audit.py](audit.py) builds the public sufficient statistics and reranks block resamples. [budget.py](budget.py) compares identically sized lists after accounting for overlap. Negative log ratios flag reference skew. A hit in the review analysis has a log ratio at or below −2.

## Refit and check LazyPass-CTCF

Start from the caches built above. All steps work in the same local checkout. Individual-level outputs stay in `paper/cache/ctcf/readout/confirm/`. The primary fit uses only the 28,398 training and 3,182 validation SNVs. Development compared feature choices on these chromosomes. The earlier run-length observation motivated the extension. Keep the fitted coefficients unchanged for the four evaluation sets.

### CPU fitting

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.readout.context_fit fit original replicate outside
python -m scripts.readout.context_checks direct holdouts random expand
python -m scripts.readout.context_head fit
python -m scripts.readout.context_compare portability
python -m scripts.readout.context_time
python -m scripts.readout.context_tiles prepare
```

The direct check uses a second formulation of the regression, computing a singular value decomposition of the tall weighted matrix with penalty rows. [Its results](../../results_summary/readout/context_direct.csv) include the numerical rank and score error. The [expansion](context_checks.py) fits an independent model on all 64,349 annotated training-chromosome sites. Its evaluation uses only the four test chromosomes. The smaller model supplies all predictions for the disjoint sets. The [portability check](context_compare.py) repeats the same construction on the native neighborhood features of six encoders.

The [nonlinear last-layer control](context_head.py) runs on one CPU thread with PyTorch. It takes the 534 features and six offsets as inputs. For each of two training sizes it fits 64 hidden units on both the original design and standardized inputs. The [validation curves](../../results_summary/readout/context_head_path.csv) contain 50 epochs for each of five seeds. The [fit summary](../../results_summary/readout/context_head_fit.csv) records the scale chosen by validation MSE of the ensemble. Evaluation confirms that multiplying this input matrix by the ridge coefficients recreates its original test scores, then compares the two readouts on the same rows.

### Additional GPU runs

```bash
python -m scripts.readout.confirm encode cnn deep
python -m scripts.readout.context_scan
python -m scripts.readout.confirm paired ref_cnn
python -m scripts.readout.context_tiles scan evaluate
python -m scripts.readout.confirm more_cnn more_deep more_ref_cnn
```

The first command extracts features for additional SNVs on chromosomes 8 and 9 and repeats five fits each of the paired CNN and DeepAllele. The paired encoding control reuses the original ridge weights. The new reference CNN has a single input and 12 outputs. The last command trains all three neural architectures at the larger training size. The [timing script](context_scan.py) warms up each scorer, randomizes order within each of 32 windows and returns every map to host memory. [Tiling](context_tiles.py) compares 13 SNV positions and two strides using the same labeled sites. The 256-base step gives a weighted correlation of 0.320 with measured log ratios and an ordinary correlation of 0.9994 with individually centered scores. The first and last bases in isolated windows have less sequence context. For an internal region, supply flanking DNA and use calls from the middle of its tiles.

### Earlier fitted motif controls

For the transfer sensitivity table, reconstruct the earlier motif and count-likelihood predictors on a CPU. The [earlier workflow](../ctcf/README.md#analysis-order) describes the inputs. With the core caches above in place, run

```bash
for stage in background distance local
do
    python -m scripts.ctcf."$stage" || exit 1
done
for prior in H11 MC J15 J19
do
    python -m scripts.ctcf.refit --motif "$prior" || exit 1
done
python -m scripts.ctcf.refit --radius 0
python -m scripts.ctcf.refit --no-ceiling
python -m scripts.ctcf.probes
python -m scripts.ctcf.probes --paired
python -m scripts.ctcf.study
python -m scripts.ctcf.deep_metrics
```

### CPU evaluation

```bash
python -m scripts.readout.context_fit additional
python -m scripts.readout.context_head evaluate
python -m scripts.readout.context_eval --stage all
python -m scripts.readout.context_checks size
python -m scripts.readout.context_compare networks transfer
python -m scripts.readout.context_biology breakdown dense paired recurrence
python -m scripts.readout.context_direction alternatives tissue tails
python -m scripts.readout.context_matched
python -m scripts.readout.verify
python scripts/13_paper_figures.py
```

The [larger fit](../../results_summary/readout/context_size.csv) keeps the 10,038 EN-TEx test sites fixed. Its [network scores](../../results_summary/readout/context_size_networks.csv) distinguish a single run, the mean of five correlations and the correlation of the averaged predictions. The [same-input comparison](../../results_summary/readout/context_head_scores.csv) covers both training sizes, both disjoint panels and AlleleDB. The nonlinear layer's review lists, recurrent events and direction checks are in the tables beginning with `context_head_`.

The [paired-assay analysis](context_matched.py) reconstructs CTCF counts from the source files and joins an accessibility measurement on the same alleles, position, donor and tissue. Each assay requires ten or more reads in a matched pair. Equal-weight averages over pairs within a site and then over sites give [the reported fractions](../../results_summary/readout/context_matched.csv). At large motif changes in short runs we measure the preferred allele. For the other groups the numerator counts reference reads. The paired-assay plot displays the reference fraction throughout by reversing the fraction for motif gains. Accessibility counts enter only this descriptive comparison.

In the public tables, `both` pools the 4,420 common and 5,618 additional test sites. `replicate` identifies 24,141 windows disjoint from the development windows on the training chromosomes. `additional` identifies 2,756 disjoint sites on the validation chromosomes. `alleledb` contains 29,261 eligible CTCF variants outside the primary EN-TEx windows. The model identifiers `tied`, `fixed` and `context` denote original LazyPass, the 22-term sequence model and LazyPass-CTCF. `paired` uses both Caduceus-PS encodings. `refcnn`, `cnn` and `deep` denote the reference CNN, the paired CNN and DeepAllele. For transfer, the same model is applied to all sites.
