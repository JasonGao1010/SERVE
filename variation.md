# Normal variation study

Does the position along a registered pair of observations inferred from
appearance help explain geometry on a third scan, and conversely? Compare the
true endpoints against reversed G, midpoint, either endpoint, and matched
same-class, same-range last-scan donors. A projection fitted on its own target
is a descriptive lower bound. For the revisit study, only normal STU 206 fit frames estimate scales,
neighborhood relations, candidate references and repeat statistics. Use every
eligible fit point for moments, keep up to 16 singleton and 32 correspondence
candidates per observed label per scan and triple respectively. Measure transfer
on the 11 disjoint triples of probe frames, with the remaining two used in the
full 35-frame pointwise check. Report the number of consistent directions across
triples. The host saw this drive. Registration selects stable surfaces and uses
coordinates and labels, so it cannot establish OOD performance.

Preserve paired endpoints as the static control. If the joint constraint does
not generalize to measured intermediate observations, keep the discrete states
and test interpolation only as an ablation. Compare A, G, independent matches,
shared endpoints, shared position, reversed geometry and spatial conditioning
on complete Dev-192, with fixed host and unchanged official evaluation. Include
an STU-only comparison and separately audited external normal augmentation.
Fixed budget for this study is zero optimizer steps. Stop before joint
optimization. No candidate is promoted on normal evidence. The previous
shared-CDF initialization took 209 s and evaluation took 192 s. Allow additional
time for neighborhood measurements, registration and each complete comparison.

## Which historical mechanisms were tested

The [original inference path](https://github.com/JasonGao1010/SERVE/blob/6469daa/train.py#L2154-L2210)
combines multiple measured sources of support. The
[Reliability 207 scorer](https://github.com/JasonGao1010/SERVE/blob/d358769/train.py#L1261-L1387)
preserves separate evidence and learns how the neighborhood and region
affect a point. The mixed detector changes several of these operations
together. Its performance gap cannot identify a single missing cause.

| Historical computation | Scientific question | Current test and limitation |
| --- | --- | --- |
| Appearance ambiguity, two-view reference displacement, range and scan normalization | Is appearance unusual for the observation conditions? | Full native coordinates and learned precision retain the raw signal. One squared distance treats departures in either direction symmetrically. Alternate hidden views are unavailable. |
| Separate physical reference distance and measured support over multiple scales | Can geometry reject a persuasive but physically implausible semantic explanation? | Independent XYZ rings and the G-only control test local support. Fixed-rank moments lose detailed connectivity and object extent. |
| Four joint references checked against neighboring context and measured agreement | Does joint correspondence resolve ambiguity beyond the marginal matches? | The measured state, shared position and reversed-G comparisons control reference capacity. All 512 references are scored exhaustively. |
| Rank-based spatial pooling, learned edge weights and regional evidence | Is the unexplained evidence coherent across a physical object? | The present model gates neighbor descriptors before scoring. It does not test agreement among neighboring residuals or predict a whole object. |
| Inherited response, training-time retrieval and regional protections | How much comes from the existing detector? | These dependencies were excluded. Historical scores and checkpoints enter evaluation comparisons only. |

An [earlier controlled experiment](https://github.com/JasonGao1010/SERVE/blob/7ca54ad/docs/templates.md)
reported a shared-reference AP difference of -0.008 points
[-0.245, 0.372] versus independent matches. Replacing contextual evidence
in the retained verifier cost 2.789 points [1.506, 5.653] after scale
matching. These results motivate separate controls for correspondence
and context. They do not transfer numerically to a different detector.

## Primary decision after the normal study

Of 66,676 registered probe centers, 64,988 admitted matched donors.
Pooled A-to-G transfer error was 0.348858 vs 0.366405 reversed but
0.305671 at the midpoint. G-to-A was 0.150184 vs 0.155680 reversed and
0.135598 at the midpoint. The midpoint won both directions on all 11 triples.
Shared projection residual was 0.394577 vs 0.398031 reversed (10/11).
Treat interpolation as diagnostic. Use spatial, discrete observed endpoints
as the primary model. Compare 512 reference slots on STU only and with the
88 CUDAL training frames chosen independently by per-class coverage within
each sequence. Keep the fitted references and parameters fixed across decision
controls. Retain all mapped and unmapped STU inliers for fitting. Do not
supply development scores or historical detectors as targets.

## Paired readout checks

The two fitted models use the complete immutable evaluation separately.
For the mixed model, share one extra host replay across all decision
interventions. Verify each raw score vector and native signature against
the primary evaluation before using any control. Reuse the official point
calculator, tie-aware cutoffs and sequence draws on all Dev-192 returns.
These comparisons have no separate calibration or deployment selection.

Hold slots, bank, scales and parameters fixed. Compare A and G separately,
unconstrained continuous A/G matches, one pair with independent positions,
one shared position, and only measured endpoints. Reverse G within pairs
to preserve the marginals. Compare spatial and nonspatial decisions for
discrete and continuous states. Also remove repeat-based reliability from
the primary, without changing state selection. Count changed scores, hits
and strict identities. Summarize which witnesses and residual components
account for false alarms and misses. Evaluate visibility with a nearer-ray
proxy only. These are diagnostic comparisons after the primary was measured.

## Coverage and label sensitivity on normal probes

Post hoc failure analysis uses only STU 206 probe labels. Report known
classification mistakes independently from correct and untyped inliers.
Compare strict tails under shared, independent, reversed and spatial
decisions. Swap the two leading logit channels of the query while keeping
its feature, physical descriptor and neighborhood fixed. This intervention
tests class sensitivity only. Measure how often a nonadjacent
true-class explanation excluding known same-instance references lies inside the fit-derived loss
boundary and how often a false class also does. The boundary is not an
alarm threshold.

For the primary high-score tail, test whether the original STU candidate
pool has much better disjoint true-class explanations than the 512 selected
pairs. Use the same mixed-model scale and zero-update precision, excluding
the same frame block and same labeled instance throughout. This checks
coverage loss on selected normal points only. It cannot estimate how adding
more templates affects anomalies or the full ranking.

## What was fitted

The primary mixed model and STU-only control have 12,015 trainable
parameters each. Every one of the six parameter tensors had a finite,
nonzero gradient in the score and was reached by the loss across three
real backward checks (frames 96, 297 and 286). All parameters stayed
unchanged. Reconstructing the mixed score from its winning A, G and
context costs on probe frame 9 gave a maximum error of 1.46e-13.
Re-encoding four interleaved beam subsets on this frame changed the
median absolute score by 0.329 and correlation with the full scan was
0.622. This checks sensitivity to thinning on one scan only.

The normal study took 262.7 s and peaked at 1.76 GB of CUDA tensors.
It retained 110,027 STU candidate pairs including 37,673 registered
triples. Training triples used consecutive scans. The probes are ten
frames apart. Probe matches were dominated by building (34,458) and
vegetation (13,780), with just 328 poles and 18 people. World-space
reciprocal three-way nearest matches used a 0.15 m radius and a 0.8
nearest-to-runner-up ratio. A repeated return need not be the same
material point. Replacing the last scan with another patch of the same
raw label and meter range bin preserves that endpoint multiset. Errors
below are mean squared residuals per standardized coordinate, pooled
over the 64,988 donor-matched rows. Self-projection and donor projection
choose a position using the target itself. True projection had lower
residuals than donor projection in both blocks on all 11 triples.

| Target | First | Last | Midpoint | Position from other block | Reversed | Self-projection | Donor projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G | 0.496918 | 0.479509 | 0.305671 | 0.348858 | 0.366405 | 0.256595 | 0.365581 |
| A | 0.194897 | 0.201398 | 0.135598 | 0.150184 | 0.155680 | 0.116973 | 0.146669 |

### Panoptic-CUDAL

Use the [released training split](https://omnomnom.vision.rwth-aachen.de/data/panoptic-cudal/CUDAL_README.md)
with sequences 30, 31, 32, 36, 40 and 41. This includes sequence 32.
The [paper](https://arxiv.org/html/2503.16378v2#S3) describes fewer
training sequences. Validation sequence 34 was excluded. Follow the
[SemanticKITTI mapping](https://github.com/PRBonn/semantic-kitti-api/blob/master/config/semantic-kitti.yaml)
for outliers. In particular CUDAL code 1 is ignored while STU code 1
is a binary inlier. Only mapped fine labels between 2.5 and 50 m are
eligible externally. This is a taxonomy-based filter. It cannot certify
the correctness of every annotation.

The audit read all 14,688 training frames and counted 1,230,694,762
eligible returns. Sequence 30 had 26 double exports. The second half
was retained after matching XYZ, packed labels and integer intensity
readings under the two source scales. No exact normalized scan matched
the allowed STU manifests. That test cannot exclude shared locations.
Of 143 sequence-local instance numbers, 42 appeared with multiple mapped
classes. External IDs support within-frame edges only. A shared ID
across frames is insufficient to establish correspondence.

Select the highest-count frame per available class in each sequence,
then deduplicate the list. These 88 frames change the moments, spatial
fit and template allocation together. Their effect cannot be attributed
only to adding two missing categories. Neither motorcycle nor motorcyclist
was present in eligible external points. There were just 72 bicycles.

| Selected references | STU only | With CUDAL |
| --- | ---: | ---: |
| Typed classes represented | 17 | 19 |
| Untyped templates | 66 | 74 |
| Paired states | 119 | 107 |
| Unique endpoint returns | 629 | 619 |
| External templates | 0 | 67 |
| Person | 52 | 26 |
| Pole | 21 | 17 |
| Bicycle | 49 | 42 |
| Bicyclist | 0 | 14 |
| Parking | 0 | 1 |

All 2,048 serialized endpoint entries were checked against measured
source slots, labels and instances. The 42 mixed bicycle templates still
represent a single STU instance. For 81 of the 438 typed mixed templates,
the first endpoint's host winner differed from the true class.

## Complete Dev-192 results

All 18,904,679 eligible points, including 8,450 positives, have identical
slot and native-output signatures across the two formal initializations
and three controls. AP, AUROC and FPR95 are percentages. Budget columns
give detected points / scan-instances at inlier FPR ceilings. A hit can
be a single return. Historical training and exposure differ across models.

| Model | AP | AUROC | FPR95 | 0.01% | 0.1% | 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed, observed states | 1.8559 | 90.989 | 33.570 | 199 / 11 | 1099 / 53 | 2520 / 151 |
| STU only | 1.8678 | 91.859 | 32.274 | 207 / 9 | 887 / 43 | 2918 / 162 |
| Reliability 207 | 52.0761 | 98.636 | 7.132 | 3990 / 131 | 5660 / 169 | 7072 / 225 |
| Direct Field | 48.3105 | 98.787 | 5.840 | 3771 / 134 | 5316 / 160 | 7260 / 219 |
| Predictive Evidence | 7.2322 | 97.413 | 14.077 | 441 / 32 | 2443 / 119 | 5515 / 206 |

The point and instance columns below give retained / gained / lost at
the strict cutoff. Deltas are mixed minus comparison in percentage
points, with 95% paired percentile intervals from 1,000 draws over
14 sequences (seed 206). Adaptive development use, sequence overlap
and historical full-validation exposure limit generalization claims.

| Comparison | AP delta | Strict recall delta | Points | Scan-instances |
| --- | ---: | ---: | ---: | ---: |
| Reliability 207 | -50.220 [-59.259, -34.701] | -44.864 [-61.021, -35.382] | 153 / 46 / 3837 | 11 / 0 / 120 |
| Direct Field | -46.455 [-55.148, -31.596] | -42.272 [-57.722, -33.227] | 159 / 40 / 3612 | 11 / 0 / 123 |
| Predictive Evidence | -5.376 [-11.054, -2.035] | -2.864 [-9.639, +1.558] | 1 / 198 / 440 | 2 / 9 / 30 |
| STU only | -0.012 [-0.233, +0.358] | -0.095 [-0.410, +0.462] | 161 / 38 / 46 | 7 / 4 / 2 |

Both new models used 1,889, 18,896 and 188,962 false alarms, with
strict exceedance and one normal tie per cutoff. The mixed model
recovered none of the five original Direct Field scan-instances that
Reliability 207 missed. Local `variation-dev/comparisons.json` lists
the identities at all budgets, with IDs encoded as
`(scan_index + 1) * 65536 + instance`. Retaining just one strict
point in common with Predictive Evidence shows very different
rankings, despite poor absolute performance in both.

The sampled 201 calibration pool has 2,304,711 points. The higher
99th percentile rule transferred as follows. This is a separate
diagnostic from the empirical Dev-192 FPR ceilings.

| Fit | Threshold | Opposite-half FPR (%) | Dev false alarms / hits | Check (s) | Calibration (s) | Dev prediction (s) | Evaluation total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed, observed states | 6.34397 | 1.062 / 0.925 | 8760 / 755 | 95.3 | 34.4 | 127.1 | 172.4 |
| STU only | 6.95004 | 0.965 / 1.035 | 19862 / 913 | 42.0 | 34.1 | 129.4 | 174.5 |

Checks include analytic initialization (55.7 s mixed, 2.4 s STU only)
after the shared STU study. Both evaluations peaked at 1.11 GB of
CUDA tensors on the RTX 5080 Laptop GPU. Peak RSS was about 4.09 GB.
Dev prediction includes the frozen host and averages 0.662 s per
mixed-model scan.

### Fixed-weight diagnostics

All 192 primary score vectors agreed bitwise before conversion to
float32, masking or thresholding. The extra replay took 228.2 s,
311.6 s including metrics, with 1.15 GB peak CUDA allocation. Each
row uses the same 512 templates and fitted coefficients. The single
modality controls use continuous segments. The independent control
allows both reference and position to differ. Separate positions
share the reference. The primary, full, spatial_reversed, static_reversed and static_constant
rows include context. The latter two modify the primary.

| Decision | AP | AUROC | FPR95 | 0.01% | 0.1% | 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `appearance` | 0.0379 | 46.747 | 89.751 | 0 / 0 | 0 / 0 | 0 / 0 |
| `geometry` | 0.1307 | 78.321 | 56.497 | 5 / 5 | 63 / 18 | 435 / 71 |
| `independent` | 0.1003 | 75.042 | 65.551 | 0 / 0 | 15 / 9 | 277 / 45 |
| `separate_position` | 0.1125 | 79.429 | 49.910 | 0 / 0 | 0 / 0 | 139 / 34 |
| `static` | 0.1114 | 79.279 | 50.510 | 0 / 0 | 0 / 0 | 140 / 34 |
| `shared` | 0.1119 | 79.306 | 50.844 | 0 / 0 | 0 / 0 | 140 / 34 |
| `reversed` | 0.1087 | 78.899 | 50.732 | 0 / 0 | 0 / 0 | 136 / 34 |
| `full` | 1.8094 | 90.921 | 33.655 | 200 / 10 | 1058 / 54 | 2500 / 149 |
| `spatial_reversed` | 1.7894 | 90.684 | 33.903 | 200 / 10 | 1051 / 54 | 2470 / 148 |
| `static_reversed` | 1.8263 | 90.759 | 33.942 | 201 / 11 | 1091 / 53 | 2488 / 149 |
| `static_constant` | 1.6511 | 91.129 | 33.163 | 193 / 12 | 998 / 51 | 2451 / 151 |
| `spatial_static` (primary) | 1.8559 | 90.989 | 33.570 | 199 / 11 | 1099 / 53 | 2520 / 151 |

* Adding context to measured endpoints yields +1.744 AP points
  [0.189, 4.415]. Both decisions remain far below Predictive Evidence.
* Real pairing against reversing G at the primary endpoints yields
  +0.030 AP points [0.005, 0.071], with two fewer strict hits.
  Position sharing against separate positions on the same A/G pair
  yields -0.00062 [-0.00133, 0.00006]. Using continuous positions
  with context changes AP by -0.046 [-0.143, 0.030] versus primary.
* Conditioning on measurement quality yields +0.205 AP points
  [0.014, 0.464] versus unit precision, with one fewer strict instance.

These intervals describe multiple correlated comparisons on one
development population. They offer no basis for promoting any control.

### Error localization

| Subset | OOD points | Mixed hits / FP | STU-only hits / FP | Reliability 207 hits / FP |
| --- | ---: | ---: | ---: | ---: |
| confident | 1911 | 1 / 104 | 2 / 224 | 185 / 194 |
| boundary | 4336 | 174 / 716 | 188 / 863 | 2622 / 1285 |
| sparse | 556 | 31 / 213 | 34 / 312 | 170 / 254 |
| nearer_ray | 178 | 0 / 292 | 0 / 424 | 78 / 421 |
| range_m_2.5-10 | 6595 | 80 / 1268 | 65 / 1121 | 3333 / 1566 |
| range_m_10-20 | 1540 | 119 / 456 | 141 / 503 | 642 / 189 |
| range_m_20-35 | 305 | 0 / 137 | 1 / 221 | 15 / 83 |
| range_m_35-50 | 10 | 0 / 28 | 0 / 44 | 0 / 51 |

Subsets overlap. Confidence is maximum host probability at least 0.9.
Boundary indicates another predicted class among eight nearest other
returns within one meter. Sparse means at most two measured returns in
a 0.35 m cell. The nearer-ray proxy requires a return over one meter
closer among the nine closest unit directions within half a degree.
No true occlusion labels or normal fine labels are inferred on Dev-192.

At the global strict budget 1,330 of 1,889 false alarms have native
prediction person. Forcing equal FP counts within the predicted pole
class (27 alarms) still yields only 4 of 3,974 OOD points versus 444
for Reliability 207. In predicted person the counts at four alarms
are 0 and 111 of 1,016. A monotone within-class score recalibration
cannot resolve this ranking gap.

Across strict hits, context accounts for 79.6% of summed score.
It also accounts for 76.0% among false alarms, versus 6.5% on the
other normal points. Of the 8,251 missed OOD points, 3,454 select an
untyped reference. These are descriptive attributions. Removing
untyped references would deny legitimate inliers support. It would
also change the scoring hypothesis. No such intervention was used.

### Normal classification errors

All 4,255,716 normal probes contribute to this diagnostic. Tail counts
use the 425 highest scores pooled across the 35 frames for each decision.
This descriptive cutoff differs from sampled STU 201 calibration.
The costs below use the fit-derived loss boundary of 1.43875 and
exclude adjacent scans and same-class source instances. Typed costs for
unmapped examples are undefined. The two support events can overlap.

| Group | Points | Mixed tail | STU-only tail | Mixed without context | Eligible own class | Own supported | Competing class supported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correct prediction | 3,929,188 | 165 | 119 | 330 | 3,884,785 | 2,872,119 | 274,594 |
| Known-class mistake | 216,175 | 217 | 287 | 80 | 214,068 | 19,803 | 68,359 |
| No fine mapping | 110,353 | 43 | 19 | 15 | – | – | – |

The observed tail rate for a mapped mistake is 23.9 times the rate for
a correct classification. At the training boundary 9.25% of eligible
mistakes receive support from the true class, compared with 73.93% of
correct predictions. A competing typed class supports 31.93% of the
mistakes. A compatible wrong-class reference can still yield the right
binary decision. Optimizing accuracy of the template label alone would
fail to address the binary goal.

Swapping the two leading query logits with all other inputs fixed
changed the score by a median absolute 0.06939 on correct points and
0.01251 on mistakes. The mixed tail still included 217 mistakes after
the swap. That count does not imply identical point membership.
Out of 382 typed high-score points, 370 had eligible own-class
references. Adding the full STU candidate pool reduced their median
own-class cost from 21.316 to 10.308. Only 12 entered the training
support range, up from zero. This post hoc subset was selected for
large residuals. It reveals a coverage limitation and cannot forecast
the AP of a larger bank. The diagnostic took 49.4 s.

### Grouped fit check

After observing weak initialization, measure potential optimism in
normal-support diagnostics. Refit selection, channel scales, edge
coefficients, reliability and loss boundary without each held group.
Use five contiguous blocks of 70 STU frame indices. Also withhold the
adjacent ten-index blocks on each side of a test group. Compare STU-only
and mixed fitting on exactly the same held STU singleton candidates.
Hold out each of the six entire CUDAL source sequences in the mixed
case. Exclude any same-class source instance from support. Report
coverage and loss-boundary support for correct and misclassified
mappings separately. This is an internal fit check, with no change to
either final checkpoint or the official evaluation.

Recomputing the 35 STU blocks reproduced the original candidate
identities, descriptors, counts and three-frame records exactly.
The grouped check took 301.7 s and peaked at 1.76 GB of CUDA tensors.
The table pools 72,354 stratified STU singletons (including 5,040
untyped inliers) or 15,725 external singletons. Each denominator counts
typed queries that retain an eligible true-class reference. The final
column measures a strict win against the best other typed class.
Each fold estimates its own loss boundary. These proportions are
neither population FPRs nor an evaluation of OOD generalization.

| Held group and fit | Native prediction | Eligible / typed | True class supported | Competing class supported | True class wins |
| --- | --- | ---: | ---: | ---: | ---: |
| STU, STU only | Correct | 60,587 / 63,132 | 53.54% | 0.62% | 95.46% |
| STU, STU only | Wrong | 4,065 / 4,182 | 5.14% | 14.29% | 24.38% |
| STU, mixed | Correct | 61,886 / 63,132 | 55.66% | 8.85% | 90.89% |
| STU, mixed | Wrong | 4,083 / 4,182 | 8.23% | 19.57% | 22.24% |
| CUDAL, mixed | Correct | 10,087 / 10,087 | 49.08% | 12.06% | 87.31% |
| CUDAL, mixed | Wrong | 5,638 / 5,638 | 15.24% | 37.37% | 17.05% |

Mapped mistakes had lower true-class support than correct predictions
in every STU block and every held CUDAL sequence. These groups may
differ in class composition, sparsity and observation difficulty.
This comparison does not identify a causal effect of misclassification.

## Decision

Keep the historical models intact. The proposed initialization fails
the practical objective and has no formal training run. Measured
revisits carry information about local normal variation, but one common
linear position failed to predict the other evidence block better than
the midpoint. Spatial context helps this detector and dominates many
false alarms. Exhaustive retrieval excludes a shortlist miss among
enrolled templates. The larger-pool diagnostic shows lost coverage,
yet most measured hard inliers remain unsupported by their true class.

The next discriminating question is whether a neighborhood predicts
the observed center's **physical and semantic evidence together** on
known mistakes. Compare a center withheld from the context estimator
against matched donor neighborhoods, keeping the center, reference bank
and marginal distances fixed. Check whether genuine context rescues
known mistakes and improves ranking inside the same native predictions.
Reject a mechanism that only changes class-level alarm allocation.
A host feature can already encode neighbors, so this test must control
for that information. No such model was trained in this study.

The ignored local evidence is under `assets/runs/`. The study uses
`cudal-audit/result.json`, `variation-study/study.json`,
`variation{,-stu}/check.json`, `variation{,-stu}-dev/result.json`,
`variation-dev/comparisons.json` and the mixed `variation/` diagnostics
`cohorts.json`, `coverage.json` and `cross-fit.json`. A single-scan export
matched all 102,321 eligible scores of the first development frame.
Rebuilding the STU-only fit reproduced the entire checkpoint state,
including ordered sources and loss reference, element for element.
