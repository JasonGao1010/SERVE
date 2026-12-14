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

## What was inherited

The [historical scorer](https://github.com/JasonGao1010/SERVE/blob/d358769/train.py#L1261-L1387)
has an unbounded signed appearance path, fourth-neighbor support, range
scaling, median and maximum propagation, independently bounded physical
and verification evidence, and a region readout. The [current model](README.md)
restores those roles. It uses the host's public native features and
two-view logits. The learned historical metric, view-specific hidden
features, template parameters, trained verifier and teacher are absent.
Exact historical predictions are therefore not an initialization
invariant. The matched controls test how much of the capability returns.

## Normal-only checks

The corrected model at `76442d2` has 76,550 parameters across 16 tensors.
The 512 templates contain 141 registered pairs and 371 singletons, with
32 untyped references across both strata. Both numerical versions had
identical ordered bank coordinates, source identities, typed labels,
measurement moments and range calibration. Only the inner-ring residual
changed among the six sets of fit quantiles. Its q99 moved by 0.000046.

Full-scan backward checks covered 888,073 eligible normal returns in
order 206/150, 206/35, 206/160, 206/15, 206/74, 41/1156, 206/106 and
40/377. This includes 68,613 known mistakes and 6,398 untyped inliers.
All eligible scores had positive direct loss derivative, including
mistakes, and every ineligible final score had derivative zero. The
minimum positive derivative was 6.72e-8. The first unmasked scan agreed
bit for bit between the training forward path and deployment. Training
additionally withholds same-instance and nearby references. No optimizer
was created. All parameter values were checked against their initial
copies after differentiation.

| Check across the eight scans | Original | Corrected |
| --- | ---: | ---: |
| Shape regression Frobenius norm | 6,118.19 | 1.759 |
| Median combined gradient norm before clipping | 64.586 | 6.570 |
| Maximum combined gradient norm | 215.955 | 14.441 |
| Median geometry encoder share of squared norm | 98.635% | 0.035% |
| Lowest edge-gradient cosine with the direct objective | -0.684 | 0.791 |
| Negative edge-gradient cosines | 4 | 0 |

Without the auxiliary gradient correction the corrected model would still
have four negative cosines. Projection is per tensor before clipping and
adaptive optimizer scaling. The main score objective is itself a proxy.
The check cannot establish that an optimizer step will reduce normal risk,
preserve unknown scores or improve AP.

All 16 tensors received nonzero gradients directly from the final score
risk on all eight scans. Median direct gradient norms were 4.894 for
appearance, 4.004 for logits, 1.207 for template offsets, 0.157 for
geometry, 0.160 for context, 0.021 for propagation and 0.008 for the
region gate. Active template coordinates ranged from 63,536 to 67,840
of 68,608 per scan. Appearance and logits now carry most of the combined
gradient. Reachability alone does not demonstrate a balanced optimizer
or a useful learned geometry branch.

The 35 interleaved normal deployment probes can share nearby objects
with enrollment. The 4,255,716 eligible normals had mean risk 0.07816
and mean top-0.1% risk 1.55298. The loss origin was 3.12436.

| Normal group | Points | Highest 0.1% | Above loss origin |
| --- | ---: | ---: | ---: |
| Correct mapped class | 3,929,188 | 1,967 | 15,851 |
| Wrong mapped class | 216,175 | 1,801 | 11,129 |
| Untyped | 110,353 | 488 | 5,476 |

Known errors account for 5.08% of probe normals and 42.32% of the tail.
Their empirical tail rate is 16.64 times the rate for correctly predicted
inliers. Class composition and observation difficulty can confound this
contrast. Dev itself has binary labels and cannot supply this breakdown.

## Complete Dev-192 results

Both versions used zero optimizer steps. The immutable evaluator verified
native logits, semantics and slots against Reliability 207 for every scan.
There were 18,904,679 eligible points including 8,450 unknown points
across 14 sequences. The final three columns count detected points and
distinct scan instances at empirical inlier FPR ceilings. The comparator
uses strict exceedance, with one inlier tie per corrected cutoff.

| Model | AP % | AUROC % | FPR95 % | 0.01% | 0.1% | 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed variation | 1.856 | 90.989 | 33.570 | 199 / 11 | 1,099 / 53 | 2,520 / 151 |
| Predictive evidence | 7.232 | 97.413 | 14.077 | 441 / 32 | 2,443 / 119 | 5,515 / 206 |
| Original numerical diagnostic | 9.849333 | 96.718 | 16.655 | 787 / 40 | 2,236 / 83 | 5,077 / 145 |
| **Corrected spatial ranking** | **9.849326** | **96.718** | **16.655** | **787 / 40** | **2,236 / 83** | **5,077 / 145** |
| Direct Field | 48.310 | 98.787 | 5.840 | 3,771 / 134 | 5,316 / 160 | 7,260 / 219 |
| Reliability 207 | 52.076 | 98.636 | 7.132 | 3,990 / 131 | 5,660 / 169 | 7,072 / 225 |

The following intervals are 2.5th and 97.5th percentiles of 1,000
paired sequence resamples, seed 206. Differences are corrected spatial
ranking minus comparison in percentage points. Scan wins and losses
measure individual scan AP. They do not weight scans as pooled AP does.

| Comparison | AP delta [interval] | Strict recall delta [interval] | Scan wins / ties / losses |
| --- | ---: | ---: | ---: |
| Mixed variation | +7.993 [1.966, 14.792] | +6.959 [0.188, 11.527] | 128 / 0 / 64 |
| Predictive evidence | +2.617 [-6.666, 10.043] | +4.095 [-6.146, 9.398] | 46 / 0 / 146 |
| Numerical diagnostic | -0.000007 [-0.000070, 0.000053] | 0 [0, 0] | 22 / 138 / 32 |
| Direct Field | -38.461 [-50.388, -27.507] | -35.314 [-54.293, -24.224] | 9 / 1 / 182 |
| Reliability 207 | -42.227 [-54.279, -30.503] | -37.905 [-57.632, -26.162] | 6 / 1 / 185 |

The improvement over variation survives paired resampling. The comparison
with predictive evidence is uncertain and involves lower scan AP on 146
scans and fewer hits at the two wider budgets. Median scan AP is 0.994%
for the corrected model, with a mean of 12.553%. The numerical correction
resolves a gradient defect while leaving most initial rankings intact.
Historical Dev exposure, sequence overlap and repeated design decisions
limit interpretation of these intervals.

### Where the AP deficit occurs

For each positive, compute precision at its own score, including every
tie, and divide by 8,450. The resulting contributions sum to official AP.
Partition the same positives by their first detection in Reliability 207.

| Historical detection budget | Points | Reliability AP contribution | Corrected contribution | Difference |
| --- | ---: | ---: | ---: | ---: |
| 0.01% | 3,990 | 40.825 | 8.097 | -32.728 |
| 0.1% only | 1,670 | 9.070 | 1.124 | -7.947 |
| 1% only | 1,412 | 1.966 | 0.526 | -1.440 |
| Missed at all three | 1,378 | 0.215 | 0.103 | -0.112 |

The first group accounts for 77.5% of the AP deficit. At 50% recall the
corrected model has 112,583 false positives, compared with 769,143 for
variation, 68,342 for predictive evidence and 2,478 for Reliability 207.
The shortfall extends across the ranking and cannot be fixed by changing
an alarm threshold.

At the strict budget, 753 historical points and 37 historical instances
remain. The corrected model loses 3,237 points and 94 instances and adds
34 points and three instances. Against Direct Field it retains 744 points
and 37 instances, loses 3,027 points and 97 instances and adds 43 points
and three instances. The three new scan identities against both are
1179649, 5373955 and 10289156. None of the five missed by Reliability
207 relative to Direct Field returns. Full exchange lists are in the
local paired comparison. A single point suffices for a scan-instance hit.

### Calibration and errors

The fixed 32-frame calibration provided 2,304,711 inliers. Its higher
q99 was 2.426070, with opposite-half FPRs of 0.921% and 1.077%. On Dev
this threshold yields 214,914 false alarms (1.137%) and 5,283 detections.
The separate empirical ceilings allow 1,889, 18,896 and 188,962 false
alarms. Of the 1,889 strict false alarms, native predictions include
684 building, 246 sidewalk, 244 other-ground, 219 road and 152 person.
These groupings describe native predictions, not the true class of the
inliers. No operating point is chosen from this breakdown.

## Matched mechanism tests

The replay reproduced every raw primary score bit for bit before masking
or float32 conversion, together with original slots and native outputs.
Each row uses the same eligible points, reference parameters and fit
scales. AP differences below are **intervention minus full model**, with
paired sequence intervals. Thresholds use each row's full-Dev strict
ceiling. No diagnostic was selected as a deployment result.

| Intervention | AP % | AP delta [interval] | Strict points / instances |
| --- | ---: | ---: | ---: |
| Full model | 9.849 | 0 | 787 / 40 |
| Appearance with local order statistics only | 11.140 | +1.291 [-0.467, 2.400] | 668 / 16 |
| Independent physical evidence only | 0.121 | -9.729 [-18.959, -2.536] | 0 / 0 |
| Remove marginal G, retain joint G | 10.353 | +0.504 [0.078, 0.805] | 802 / 34 |
| Remove joint verification | 11.106 | +1.257 [-0.568, 2.412] | 701 / 19 |
| Remove fourth-neighbor radius | 10.719 | +0.870 [-2.257, 1.976] | 836 / 31 |
| Remove signed ambiguity | 3.583 | -6.267 [-11.083, -1.486] | 307 / 29 |
| Remove spatial score propagation and region correction | 8.060 | -1.790 [-3.386, -0.434] | 641 / 48 |
| Remove region correction alone | 9.868 | +0.018 [-0.033, 0.046] | 790 / 40 |
| Remove explicit reference evidence | 10.926 | +1.077 [-2.276, 2.086] | 793 / 17 |
| Cycle reference geometry | 9.479 | -0.370 [-1.026, 0.554] | 709 / 28 |
| Cycle only typed labels | 10.611 | +0.761 [-0.704, 2.270] | 747 / 24 |
| Remove repeatability adjustment | 10.069 | +0.220 [-0.005, 0.489] | 789 / 42 |

Signed ambiguity and spatial propagation recover useful ranking. The
latter increases strict point hits by 146 while reducing instance coverage
by eight. The geometry-only score uses all 1,889 false alarms with a
single cutoff tie and zero hits. Its marginal contribution hurts pooled
AP in this particular combination, although removing it costs six strict
instances. The joint comparison still sees geometry in that intervention.
The readout without explicit reference evidence keeps ambiguity, physical prediction error,
fitted scale parameters and spatial processing. Its interval and the two
permutation intervals cross zero. The joint verifier and real reference
pairing have no established pooled AP advantage here. These are conditional
interventions with shared calibration and multiple comparisons.

All 512 templates win at least once. The nearest joint distance exceeds
its fit q99 on 552 unknown points and 99,293 inliers. Among those, 144
unknowns and 38,292 inliers still have both marginal distances at or
below their respective q99. The full model catches 13 of those 144 at
the strict budget while alarming on 19 such normals. Rejecting every
stored witness at a fitted distance is possible. It does not imply that
a true category is absent from the known vocabulary.

### Confident host predictions

With maximum native softmax at least 0.9, 1,911 points are still unknown
and 15,131,019 are normal. AP in this subset uses only its own ranking.
Hit and false alarm counts use each variant's full-population cutoff.

| Score | Subset AP % | Hits | False alarms |
| --- | ---: | ---: | ---: |
| Full | 2.210 | 44 | 208 |
| Appearance | 1.948 | 38 | 161 |
| Geometry | 0.037 | 0 | 820 |
| Without marginal G | 2.054 | 49 | 213 |

The selected parent detects 185 of those unknown points at its strict
cutoff with 194 false alarms. The small conditional AP difference between
the full and no-marginal-G rows has no separate uncertainty estimate.
A reliable physical rescue of confident unknown objects is unproven.

## Cost and decision

Reused STU measurements originally took 262.7 s. The corrected mixed
enrollment took 86.2 s including CUDAL measurement. With gradient and
probe checks the run took 127.4 s and peaked at 2.74 GB of CUDA tensors.
Official evaluation took 185.7 s including 36.6 s calibration and 138.7 s
Dev prediction, with a 1.11 GB peak. The original numerical diagnostic
took 127.2 s for initialization and checks and 184.9 s for evaluation.
Paired comparison took about 12 s including interpreter startup. The
control replay took 278.4 s, or 356.3 s including diagnostics, with
1.18 GB peak CUDA allocation and 5,367,888 KiB peak resident memory.

**This zero-update research result falls short of the strong initialization
requirement.** Keep Reliability 207 as the historical parent. No training
was started. The largest remaining question is how to give true physical
support and joint matches the selectivity needed to recover high-ranked
unknowns without triggering common or misclassified normal surfaces.
The present normal-only loss has no demonstrated AP improvement under
optimization. No reserved or hidden frames were used.

Local evidence is in `assets/runs/ranking/{initial.pt,check.json,cohorts.json}`
and `assets/runs/ranking-dev/{result.json,comparisons.json,scores.npy,point-signatures.json}`.
The two `ranking-unconstrained` directories preserve the original diagnostic.
