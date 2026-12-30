# Scope of the CTCF reanalysis

This design was written during the December revision, after the original six-assay
benchmark. The original EN-TEx split, including the CTCF deficit of the frozen
model, was already known. This is a retrospective analysis, without preregistration.

* Restrict the question to prioritizing **observed heterozygous human CTCF SNVs**
  by measured ChIP read imbalance in a finite follow-up list. Hold the encoder
  fixed at Caduceus-PS. No claims about disease, causal binding, chromatin loops,
  gene expression, regulatory effects in general or systematic discovery of motifs.
* Keep the existing EN-TEx training, validation and test chromosomes. Use only
  training and validation for learning, choosing weights or recalibration. Check
  the original test results against an additional panel from the unused fraction
  of the same four test chromosomes. The second panel has shared donors and may
  have adjacent loci. For transport, use all accessible autosomal AlleleDB CTCF
  sites, with variants near EN-TEx training/validation windows excluded. Check an
  exact-site exclusion against the complete EN-TEx panel and, separately, restriction
  to the same four test chromosomes. Use released counts, never a motif-derived
  annotation as a measurement. If available use the ADASTRA collection as a
  robustness analysis of independent calls, without assuming disjoint studies.
* Test a factor-specific motif contribution using JASPAR MA0139.2 and both
  orientations. Include a calibrated cumulative-affinity baseline with background,
  the original single-reference and paired 12-head probes with strand matching,
  naive substitution and shared-slope controls, and the paired CNN. Inspect the
  incremental value of the frozen representation beyond the motif, even if negative.
  Compare both orientations of allelic preference. Check directions and the
  behavior under reverse complementation and swapping reference and alternate.
* Primary quantitative comparison is the paired change in depth-weighted
  Pearson correlation against the calibrated motif predictor. Also report unweighted
  metrics, count likelihood under a common training dispersion, and a ranking
  assessment. Primary budget is the first 1% by absolute predicted log odds,
  rounding up. Primary screening endpoint uses the existing strong-imbalance
  definition (depth >= 20, absolute half-count log ratio >= 0.4), ranking among
  sites with sufficient depth. Count successes only for the correct direction.
  Show ordinary hit rates without the direction condition, baseline prevalence,
  other budgets and a more stringent effect threshold as sensitivity analyses.
  Include comparisons controlling for read depth and substitution class.
* Use paired, non-overlapping 1 Mb genomic-block resampling with at least 2,000
  draws and recompute the top list within each draw. Check 250 kb and 5 Mb
  sensitivity. Locus resampling describes precision conditional on fitted models.
  Do not present observations within a block, different model seeds, alternative
  thresholds or related assays as independent replications.
* Distinguish reference encoding, a closed-form motif update, a learned correction
  and sequence re-encoding. Check any exact update against explicit rescoring.
  Use numerical validation of equations, actual timed full windows and clearly
  marked analytical operation counts. Report whether a simpler method suffices.
  Add further checks as needed and describe them separately from these objectives.
