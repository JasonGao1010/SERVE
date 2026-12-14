# Spatial ranking before optimization

## Question and fixed comparison

Can signed appearance support, separately calibrated physical evidence,
joint normal matches and spatial propagation recover the high-precision
ranking lost by the normal variation initialization? Measure one candidate
at zero optimizer steps. Retain the historical Reliability 207 parent.
No diagnostic variant may replace the candidate after seeing Dev scores.

Use the same 315 STU fit frames, 88 audited CUDAL training frames and 512
templates as the mixed variation initialization. Reuse its frozen STU
measurement statistics only. Recompute CUDAL measurements. Estimate robust
scales from 4,096 uniform inliers on each of the 35 **fit** frames ending
in 4. Use every fifth such frame to set the softplus origin. Exclude nearby
and same-instance references for these scores and the fit objective.
Keep the 35 separate probe frames ending in 9 for diagnostics. Check direct
and combined gradients on the first eight full fit scans in seed 207 order,
including normal semantic errors and untyped inliers. Stop on invalid
scores, gradients, changed parameters or deployment mismatch.

Use the immutable 32-frame calibration and all fixed Dev-192 returns.
Pair with the mixed variation and predictive evidence starts, Direct Field
and Reliability 207. Report 1,000 paired sequence draws, strict coverage,
positive-wise AP differences by historical detection budget and false
positives at fixed recalls. The historical trained models have different
supervision and exposure. Comparisons describe recovery, not attribution.

Replay the same scores with independent A and G, removing the marginal G,
joint verifier, appearance radius, ambiguity, spatial operations, region
readout, template dependence or repeatability correction. Break A/G
pairing by cycling reference geometry, or cycle typed category labels
while keeping untyped references fixed. For the high-confidence subset
use native maximum softmax at least 0.9 and the global strict cutoffs.
Use one GPU job at a time. Budget roughly two minutes for enrollment and
normal checks, three to five minutes for evaluation and a further five to
ten minutes for replay and paired summaries. Stop before any training.

## Numerical correction before reading Dev metrics

The eight backward checks of `fd01d41` showed that the geometry matrix
accounted for a median 98.635% of the squared total gradient norm. On
STU fit data the smallest singular value of the standardized outer-ring
covariance was 1.51e-13 and the next was 0.787. RMS normalization forces
the three diagonal moments to sum to one on nondegenerate rings.
Double-precision least squares fitted float32 rounding noise in this
direction. In the mixed model the predictor norm was 6,118.19 and the
standardized trace accounted for 99.999992% of its squared norm.

Retain that full evaluation as a numerical diagnostic under
`ranking-unconstrained`. Use the original observation precision to discard
the unresolved direction, and repeat the same checks and complete
evaluation. Also pack only valid adjacent rank contrasts and remove the
part of each auxiliary gradient opposing the direct normal risk on the
same parameter tensor. Record both directions. These last two changes
affect future derivatives, with zero initial contrast and no update.
No score coefficient, threshold, sample or candidate choice depends on
Dev outcomes. Use the corrected version for the predeclared paired replay.
