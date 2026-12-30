# Reproducing the CTCF readout

The scripts run from the repository root. [readout.py](../../lazypass/readout.py) contains the closed-form fit and scan. [coefficients.json](../../results_summary/readout/coefficients.json) stores the deployed head, the substitution order, the training dispersion and the chosen penalty. All aggregate inputs for the figures are in [results_summary/readout](../../results_summary/readout/).

## Check the results offline

Python 3.11 and NumPy suffice for these two commands.

```bash
python -m scripts.readout.verify
python -m scripts.readout.score --synthetic --out predictions.tsv
```

The first command checks the model, aggregate moments, selections and counts. The second checks the TSV format using random features and DNA. For a real sequence the features must come from the matching reference and encoder.

The verifier first sums the six columns in [moments.csv](../../results_summary/readout/moments.csv) within each model and evaluation set. Each term is weighted. With $C_{yz}=S_{yz}-S_yS_z/S_w$, the reported correlation is $C_{yz}/\sqrt{C_{yy}C_{zz}}$ and the weighted squared error is $(S_{yy}+S_{zz}-2S_{yz})/S_w$. For the full EN-TEx test set it pools the sums for `test` and `reserve` before centering. Standard errors use 2,000 paired resamples of one-megabase blocks in the local analysis and are included in the summary tables.

## Score a sequence

Use a single FASTA record containing only A, C, G and T. The GPU route requires a local Caduceus-PS model with its tokenizer and trusted implementation under `assets/checkpoints/caduceus-ps-131k/`. It reads 510 bases at a time. For longer sequences the stride is 256 bases, with the final window ending at the last base. Each position uses the window with the nearest center. The first and last positions have one-sided context. For scoring an internal region, include flanking sequence where available.

```bash
python -m scripts.readout.score --fasta region.fa --out scores.tsv --save-features features.npy
```

To reuse a feature file on a CPU with NumPy, run

```bash
python -m scripts.readout.score --fasta region.fa --features features.npy --out rescored.tsv
```

The array has one row per base and 1,024 columns. The first 512 are the Caduceus-PS layer 16 channels and the last 512 are their means over the same position and up to five bases on either side. For the CPU interface `summarize(hidden)` constructs this array from a single window of base-aligned hidden states. The GPU extraction rounds the pooled features through float16. The FASTA and features must have the same orientation and order. Outputs use one-based positions relative to the FASTA. The three alternate bases per row of the score matrix are written as three TSV records in A, C, G, T order with the reference omitted. Existing output files are protected.

A negative score favors reference reads. The fitted outcome is $\log[(A+0.5)/(R+0.5)]$ with alternate and reference counts $A$ and $R$. The ratio measures ChIP-seq read imbalance. Binding and read alignment can both contribute.

## Fit and scan

[fit.py](fit.py) fixes the reference embeddings, estimates dispersion on training counts and fits a 23-value ridge path. Within a substitution group the intercept is free. Center the features and responses by their weighted means. With centered inputs $X,u$ and diagonal weights $W$, the slope is

$$
\widehat{\beta}=(X^\top W X+\lambda I)^{-1}X^\top W u.
$$

The implementation factors the smaller Gram matrix once per slope group. The model minimizes validation weighted mean squared error across all substitutions. The selected penalty is 100. Six complementary pairs share parameters. Reversing the channels separately in both halves of each slope produces a matrix with 12 output columns. A position reads the three columns matching its reference base. [iterations.py](iterations.py) evaluates the count-likelihood comparison separately.

## Rebuild all plots

Use the pinned figure environment in the repository. In the reviewer checkout use `python -m pip install -r requirements.txt`. The author checkout uses `paper/requirements.txt` for plots and PDF checks. The local test suite also uses pytest and scikit-learn.

```bash
python scripts/13_paper_figures.py
python -m pytest -q tests/test_ctcf_ridge.py
```

[graphics.py](graphics.py) and [ink.py](ink.py) draw ten figures in Matplotlib. [tables.py](tables.py) writes 22 table bodies. To build a subset, use `python scripts/13_paper_figures.py specificity runs tables`. All commands in this section work without the original study data or model checkpoints.

## Repeat the original experiments

Use a separate working copy to preserve the distributed results. On a cluster, run these steps on allocated compute nodes. Model inputs and all variant-level data stay in the local directories `assets/` and `paper/cache/ctcf/`. The CTCF data loaders and the sequence-specific controls are shared with earlier experiments.

The analysis used NumPy 2.2.6, SciPy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1, pyarrow 27.0.0, pyfaidx 0.9.4, pyliftover 0.4.1 and a C++17 compiler. Neural experiments used PyTorch 2.9.1, CUDA 12.8, transformers 4.49.0, einops 0.8.2, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0. Each checkpoint also requires its local model implementation and dependencies. Hardware and arithmetic affect timings and the last digits of scores.

### Local inputs

| Under `assets/` | Contents |
|---|---|
| `datasets/entex/hetSNVs_default_AS.tsv` and `datasets/entex/SNPs_motif_cCRE.txt.gz` | EN-TEx read counts and cCRE annotation |
| `datasets/genomes/hg38.fa` and `hg38.fa.fai` | Indexed human reference |
| `datasets/jaspar/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt` | Matrix archive for the fixed-motif comparisons |
| `datasets/vendor/DeepAllele-public/` | ChIP model source at `012fa53a4159c738e320fbdd594cc79085fefc05`. The adapter checks its source hashes |
| `checkpoints/<encoder>/` | Local checkpoint with its tokenizer, using the six names below |

For an offline reconstruction also place the following source files under `paper/cache/ctcf/`. The shared data loaders verify checksums and may request missing sources during reconstruction.

* `alledb/accB.tgz`, `alledb/ASB.tgz` and `alledb/hg19ToHg38.over.chain.gz` supply the AlleleDB v2.1 count files and coordinate mapping in [data.py](../ctcf/data.py).
* `CTCF_HUMAN.tsv` is the CTCF member of ADASTRA Mabel 6.1, Zenodo record 14174114. The [archive loader](../ctcf/calls.py) preserves the historical feature-cache order and the excluded intervals in the outside-panel comparison. These calls contribute no training responses.
* `MA0139.1.jaspar`, `MC12715.json` and `hoc.tgz` are the archives used by the [fixed-matrix loader](../ctcf/inputs.py). The main motif score uses HOCOMOCO v11 human CTCF.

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
for step in evaluate biology alternatives ranking lists audit budget verify
do
    python -m scripts.readout."$step" || exit 1
done
python scripts/13_paper_figures.py
```

The [model comparisons](evaluate.py) report weighted and ordinary correlations and weighted squared error. [biology.py](biology.py) handles alternate runs, matched controls and recurrence across tissues. [audit.py](audit.py) builds the public sufficient statistics and reranks block resamples. [budget.py](budget.py) compares identically sized lists after accounting for overlap. Negative log ratios flag reference skew. A hit in the review analysis has a log ratio at or below −2.
