# Additional tissue analyses

The pooled counts, the two external panels, the screening results and the first
manuscript draft were available before this check. Hold all fitted parameters
and primary outcomes fixed. Work only with EN-TEx CTCF records on the four
test chromosomes. These are alternative summaries of the same observations.

* Repeat the directional read-share comparison by tissue with total depth
  at least 10 within the tissue. Pool donors within tissue, then average the
  tissue fractions at a variant with equal weights. Compare the same focal
  groups. Restrict separately to observations with no other assayed heterozygous
  position in the 219 bp scoring span in the contributing donor.
* On variants with at least 20 reads in at least two tissues (at least one
  qualifying experiment per tissue), rank once by sequence and take the top
  1%. Look for EN-TEx imbalance_significance flags in at least two different
  tissues concordant with the prediction and none in the opposite direction
  in qualifying experiments. Record opposite-direction and one-tissue events.
  Use the focal-only list, fixed matrix and CNN as comparators. Match random
  selections on substitution, coverage and number of tissues. Give each
  variant one vote. Check 10 and 30 reads and the 5% list as sensitivity.
* Characterize the CTCF annotation filter by applying the frozen motif score
  to additional EN-TEx SNVs without the annotation and whose test windows
  are disjoint from all three prior study panels. This is a sensitivity check
  on the scope of the screen, not a new independent cohort.
