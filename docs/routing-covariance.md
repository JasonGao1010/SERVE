# Where a fixed-route template contrast enters the verifier

The seed-206 contrast fit keeps the inherited point query, four ordered reference identities, context weights, and uniform set weights. Each point receives a different four-component response correction. We examined the ten sequence-206 normal probe scans and the 22,504 stored source returns only. The question is whether the direction of each correction relative to its **own** routing weights changes the deployed verifier and agrees with independently measured normal evidence.

## Exact intervention on four candidates

Write the context weights as $w_m$, base surprise as $s_m^0$, and the learned, centered change as $d_m$. The uniform mean input to the verifier is fixed. Its other pooled input moves by

$$
U=\sum_m (w_m-1/4)d_m
  =\|w-\tfrac14\mathbf{1}\|_2\,\|d\|_2\cos\theta
  =4\,\operatorname{Cov}_m(w_m,d_m).
$$

The covariance uses the uniform four-element population denominator. The two norms bound the opportunity for a change. Their cosine specifies its direction and fraction of that bound. A large correction can have little effect when the weights are nearly uniform or the correction is nearly orthogonal to them.

For each point we enumerated all 24 reassignments of its four corrections to the original identities. Every original surprise remains attached to its own identity. Each alternative preserves the four correction values, uniform response mean and both routing distributions. The equally weighted permutation mean of $U$ is zero, and its second moment is $\|w-\tfrac14\mathbf{1}\|_2^2\|d\|_2^2/3$. Sorting the two centered vectors together or in opposite orders gives the attainable maximum or minimum. Each identity, both extrema and the second moment were checked numerically. We ran every assignment through the frozen nonlinear verifier at its original query and through the calibrated, clipped local verification channel. A nonlinear readout can have a nonzero permutation-average change even though its input change averages to zero.

The original assignment reproduced the trained raw verifier to $1.91\times10^{-6}$ and its calibrated channel to $4.18\times10^{-7}$. The CPU replay matched every archived anchor active/inactive decision. The small mean residual from FP32 response construction was at most $2.87\times10^{-6}$. For the counterfactuals we centered in FP64 and held the uniform mean exactly at the anchor value. This analysis measures the local verification channel directly. The detector also combines other channels and propagates spatial evidence before assigning its final point score.

## Direction, magnitude and clipping

Ordinary results use the probability sample, with each frame weighted by its number of eligible points. Overlapping tail and spatial strata use exact inverse probabilities of inclusion in the sampled union. The same point, magnitude and candidates enter both sides of each comparison. Intervals use all 3,125 paired resamples of five adjacent two-probe-frame blocks within this drive. Counts in tables are retained rows. Scores and shares are design-weighted.

| Original source stratum | Retained points | Mean signed $U$ | Mean $\lvert U\rvert$, actual / permutation | Mean raw verifier change | Mean calibrated change, actual / permutation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 10,240 | −0.00368 | 0.20765 / 0.17730 | −0.00335 | +0.00012 / +0.00001 |
| High final score | 3,652 | +0.78626 | 1.36538 / 1.02173 | +0.14566 | +0.00335 / +0.00078 |
| Verification active | 3,151 | +0.13811 | 0.36522 / 0.31887 | +0.03863 | +0.01602 / +0.00241 |
| Active and high | 747 | +0.43121 | 0.78049 / 0.61413 | +0.09691 | +0.03203 / +0.00229 |
| Mapped class boundary | 791 | +0.26560 | 0.59913 / 0.48757 | +0.06218 | +0.00052 / +0.00009 |
| Testable mapped non-boundary | 18,173 | −0.02752 | 0.18297 / 0.15901 | −0.00887 | +0.00005 / +0.00001 |

On 22,503 of 22,504 points the actual weighted change and actual raw verifier change were both resolved above $2\times10^{-6}$. Their signs agreed on all 22,503. The derivative of the raw verifier with respect to this pooled input at the anchor was positive on all retained points. Among the four original clipping strata, all 3,228 resolved calibrated changes also had the sign of $U$. Holding the uniform mean does permit normal surprise to rise. On active/high normals the actual calibrated change exceeds the permutation-average change by +0.02974 [+0.01367, +0.04995]. The learned assignment lowered the term on 32.15% of this population and raised it on 51.52%.

Sorting the 24 possible weighted changes at each point yielded 517,443 adjacent comparisons separated by more than the replay tolerance. The raw readout reversed none of those rankings beyond tolerance. Its local first-order approximation had mean absolute error 0.00073 on ordinary points and 0.00875 on active/high points, compared with mean absolute raw changes of 0.05232 and 0.22255. The directional result is empirical over these observed inputs and perturbations.

The absolute changes expose two limits. Ordinary points have a mean opportunity (product of norms) of 0.3552, compared with 2.0385 on high-score points. The corresponding mean signed cosine changes from −0.1488 to +0.2781. Much of the raw effect then disappears at calibration. Across the ordinary sample, 38 of 10,240 terms changed beyond replay tolerance, and only 0.44% by design weight allowed any resolved difference between assignments. In the active/high stratum, 626 of 747 actual terms changed, and 89.48% by design weight allowed a difference across assignments. Spatial location also matters. Near a mapped class boundary, the absolute weighted-input change averages 0.599 against 0.183 elsewhere in the annotated, testable population. The effect on calibrated scores remains small in both groups. The [cohort definitions](tail-cohort.md) measure a boundary by the labels of actual nearby points.

| Anchor coordinate before clipping | Retained points | Actual term moved, retained | Any assignment can reduce term | Any assignment can raise term |
| --- | ---: | ---: | ---: | ---: |
| Below −0.1 | 18,228 | 15 | 0.00% | 0.02% |
| From −0.1 through zero | 1,125 | 243 | 0.00% | 57.18% |
| Between zero and one, open interval | 2,953 | 2,952 | 100.00% | 100.00% |
| At or above one | 198 | 18 | 33.95% | 0.00% |

On the high-score stratum the average percentile of the actual raw change among its 24 assignments was 64.27% (midrank, half-credit for tolerance ties). On the ordinary panel it was 43.02%. These values separate preferential alignment from the larger response magnitudes observed in the tail.

## Is the template direction corroborated on another scan?

For each corroborated previous-scan patch, we evaluated the earlier physical-profile kernel on the actual peer measurement, once per original identity. A higher kernel value supplies a relative physical target. For peers with a mapped class represented in enrollment, we also tested the target given by the kernel times the independently enrolled class probability. These are two measured definitions of compatibility. Neither identifies the true template identity of the scatterer. No peer value enters the source prediction. The older anchor was exposed to some partner frames in this drive, as detailed in the [cohort lifetime exposure audit](tail-cohort.md).

For each of six pairs we ask whether the better-supported template has lower surprise. The exact permutation control evaluates the **resulting order**, including the frozen anchor surprises, after reassigning the same corrections in all 24 ways. The table uses pairs whose measured target difference exceeds 0.1 on the zero-to-one target scale to distinguish clearly separated supports. The local JSON also reports every resolved pair (difference above $10^{-6}$). Ratios weight sampled pairs by the inclusion probability of their source, and temporal resampling keeps all comparisons at a point together.

| Independent target and population | Centers / separated pairs | Parent accuracy | Permutation-average accuracy | Learned assignment | Learned minus permutation, pp [block interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physical, all corroborated | 3,865 / 12,547 | 47.82% | 49.84% | 64.75% | +14.91 [+12.94, +17.43] |
| Physical, strict reciprocal distance margin | 1,774 / 5,773 | 49.03% | 50.98% | 64.12% | +13.14 [+11.60, +15.08] |
| Physical, verification active | 500 / 1,588 | 54.69% | 54.82% | 62.35% | +7.53 [+2.33, +10.92] |
| Physical, high final score | 612 / 2,058 | 42.98% | 44.03% | 42.56% | −1.47 [−3.92, +1.17] |
| Mapped class × physical, all available | 3,376 / 11,504 | 48.58% | 50.65% | 66.65% | +16.00 [+14.13, +18.15] |
| Mapped class × physical, high final score | 242 / 979 | 45.36% | 46.50% | 52.78% | +6.28 [+3.64, +8.19] |

Across every resolved physical pair, including the weakly separated ones, accuracy was 48.44% for the anchor, 49.55% for the permutation average and 57.22% for the actual contrast (5,048 centers, 30,077 pairs). For separated physical pairs 6,441 sampled pairs started incorrectly ordered and 6,106 started correctly ordered. The actual correction repaired 36.02% of the former and spoiled 3.89% of the latter after design weighting. Among high-score pairs those rates were 10.43% and 14.81%. The overall improvement in physical ordering survives stricter reciprocal correspondence and the fixed-magnitude permutation control. The high-score physical result does not establish the same advantage there. Adding the registered peer class changes the estimand and leaves a smaller, selected high-score population with a measurable ordering gain.

A physically corroborated relative correction can therefore be present even when the absolute local alarm rises or stays clipped at zero. A new claim about anomaly rankings or across-scene generalization requires its own evaluation. The time-block intervals describe this normal probe cohort only.

## Reproduction

Run `python tests/routing_covariance.py` in the project environment. It reads the existing anchor, seed-206 contrast checkpoint, normal cohort and the normal records required for the registered and mapped-boundary checks. The CPU-only run took 6.20 s after imports with 1.20 GB peak resident memory. The output is `assets/runs/response-contrast/routing-covariance.json`.
