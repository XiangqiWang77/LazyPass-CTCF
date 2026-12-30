# Comparison definitions after inspecting validation scores

The four motif sources and five radii were compared on EN-TEx chromosomes 8
and 9. HOCOMOCO v11 with a 100 bp radius and a bounded response had the
lowest validation count loss. Refitting its matrix with a sum-likelihood
penalty of 10 gave the lowest validation loss among 1, 10 and 100. Keep that
fit as the exact, motif-based predictor. The validation set is small and the
selected radius is an algorithmic choice. Compare against the same fixed
HOCOMOCO matrix with both calibration parameters and neighborhood matched,
against its uncapped version, and against the best refitted focal-only
model. The learned matrix choices from other prior sources and other distance
functions are sensitivity analyses. Use the two nonnegative validation
coefficients for a separate embedding extension. Keep a paired-encoding
extension for comparison and report both increments over the motif alone.
The comparisons are retrospective. The previous broad benchmark already
established the original test results for the neural and linear controls.

For a biological check of the common flanking contribution, hold the fitted
matrix and calibration fixed. Remove all non-overlapping starts to obtain D.
Add the starts within 100 bp to obtain eta. For a spatial control, substitute
starts in the outer 100 to 200 bp band with the number of matches normalized
for band length. Fit a descriptive test-panel regression of measured log
ratios on D, eta minus D, and the outer-band analogue minus D. Use paired
block resampling. For magnitude comparisons use loci with |D| at least 0.4
and stratify by whether predicted attenuation reaches one half. Display
whether the observed ratio favors the allele assigned more focal affinity.
Retain the depth and direction definitions in analysis_plan.md. Report
ADASTRA separately using exactly one allele passing a 5% adjusted-P cutoff
for its direction check. Treat the pooled calls as a distinct endpoint.

## Simplification after the initial comparisons

An earlier version estimated two neural combination coefficients on
validation counts. For the reported comparisons we removed that fit and
use the arithmetic mean of the two unmodified log scores for all such
pairs. We retained all single-model comparisons. This change followed
inspection of earlier results and is descriptive. The validation data
select motifs, response families, penalties and training checkpoints.

The secondary check in Section S7 uses fresh EN-TEx count fits and reports
only the two validation chromosomes of ADASTRA. It has no call-trained
classification stage. Experimental classifiers were considered during
development and are outside the reported scoring method. The secondary
split does not contribute to any primary test estimate.
