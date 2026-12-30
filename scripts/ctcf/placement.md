# Which matches account for a large attenuation?

This is an exploratory decomposition of the fitted CTCF predictor after the
read-share analysis, tissue summary and neural comparisons. Freeze the model,
the two count panels, the focal criterion (absolute D at least 0.4), and the
50% attenuation threshold. Let F50 be the shared affinity that halves the
absolute log contrast. For each panel distinguish three groups.

1. Total F below F50.
2. Total F at least F50, with every individual flanking placement below F50.
3. At least one individual flanking placement sufficient to reach F50.

An individual placement has a start and a strand. Record the fraction of
large-attenuation variants in group 3, the number for which removing just the
largest placement would take the total back below the threshold, and mean
read share of the focal-favored allele in all groups. Show the distribution
of flanking affinity on a scale relative to F50. Check sensitivity to summing
both strands at each start and distinguish the arithmetic contribution of a
placement from evidence for a physical binding event. Use the same occupied
1-Mb block bootstrap. Do not tune on these analyses.

## Matching after the single-placement analysis

The pooled and single-placement findings above motivate a concrete pairing
example. Use one-to-one matching without replacement for |D| >= 0.4. Compare
one sufficient placement against total affinity below F50. Require the same
favored allele (ref or alt), disjoint windows, absolute D difference <= 0.10,
read-depth ratio <= 2 and GC fraction difference <= 0.05. Maximize the
number of pairs, then minimize squared distance scaled by these three
limits. Choose the pairing without using allelic fractions. Report
unmatched counts, within-pair differences in covariates, and observed read
shares descriptively. For a sensitivity check require the largest placement
to lie wholly outside the union of the variant-spanning motifs. Leave all
model parameters and the original analyses unchanged.

## Fixed list cutoff

After constructing the original lists, also examine which displaced
variants fell below the last selected absolute score through one match
alone. Hold that score fixed, independently of the halving threshold.
Evaluate the strongest match alone, the sum without this match and the
separation check above at all five original budgets. Record both the
incoming and displaced success counts for a check against the ordinary
ranking output. The calculation changes no scores or lists.
