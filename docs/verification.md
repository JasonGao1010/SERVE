# Stage 2 unified verification

The question is whether one normal-trained predictor can replace the three existing mismatch measurements while retaining the practical benefit of additive SERVE. The comparison uses the frozen two-view model, the same three normal banks, the same four retrieved joint IDs and the same A/G/D scores. Every score uses the existing same-class median over the query and up to eight neighbors within one meter.

## What each verifier observes

| Verifier | Normal relationship | Information its score can expose |
| --- | --- | --- |
| E | A 40-dimensional vector describes semantic probabilities and occupied face-neighbor fractions at 0.75 m and 2.25 m. A fitted affine map predicts 48 normalized appearance and 64 normalized geometry coordinates. | The squared error can be large when the center features disagree with surrounding scene composition, even when the retrieved ID set is common. |
| C | A network predicts probabilities over 512 joint reference IDs from the same neighborhood and range. It compares the probability of retrieving any of the four IDs against their probability under a range-band prior. | A center may retrieve nearby references that are uncommon in this context. C uses the identities and can distinguish equally distant matches. |
| L | A two-view shallow encoder assigns the observation to a learned local shape mode. A fitted table relates modes to range band and reference identity. C supplies the relative weights for the four references. | A locally unusual shape can disagree with otherwise plausible references. Removing C's scalar from the sum still leaves the C network in the L computation. |

The original detector applies a separate normal-tail calibration to each measurement. The additive parent preserves their simultaneous responses. The frozen G score has its own cross-scale feature residual, distinct from E. That residual and the orbit geometry adapter stay in every comparison.

## Shared normal prediction

Each fitting observation contributes the concatenated, unit-normalized appearance and geometry features as the 112-dimensional target. The inputs are the mean of the four retrieved bank rows in the frozen 128-dimensional joint metric and the 40 neighborhood coordinates used by E. One affine map predicts the target. Centered variance-scaled ridge regularization of 0.001 leaves the intercept unpenalized. The fit accumulates sufficient statistics for 1,433,600 fixed queries from STU 206 frames 0–349. There are 18,928 coefficients including the intercept. The squared residual sums deviations across both target blocks. It receives no E, C or L value as an input or per-query training target.

The context shuffle exchanges neighborhood descriptors within the same scan, predicted class and physical range band. The template shuffle exchanges mean template descriptors in the same strata. Both keep each query's original retrieval and D score and use the same fitted weights. These interventions measure sensitivity of this predictor to assigning the correct descriptor. A separately fitted template-only map with 14,448 coefficients measures the effect of omitting explicit context entirely. Reference IDs themselves derive from the target features, so template-only prediction can reconstruct information already present in the query. Contextualized backbone outputs also share a receptive field.

Each readout uses a monotone empirical rank map fitted on the same 32 STU 201 temporal strata. A residual receives the E+C+L contribution at the corresponding normal percentile. The calibration target uses native float32 channel addition. The archival additive comparator promotes the channels to float64 before summing. This preserves the parent's normal contribution scale, including its zero mass and upper tail. The scores can have different anomaly ranks and spatial correlations. Each shuffled control gets its own calibration. The experiment uses archived E/C/L during calibration to establish a common scale and as evaluation controls. The candidate score on a new return requires only frozen representations, joint templates, neighborhood observations, the affine map and the normal calibration map.

All comparisons concern the fixed 192 development scans from 14 sequences. The reference population contains 18,896,229 eligible inliers and 8,450 category-outlier returns. Each empirical alarm budget uses a strict threshold with ties excluded. A scan-instance is covered when any eligible outlier return with that scan's nonzero instance ID exceeds the threshold. A normal boundary return has a different host-predicted class among its eight closest neighbors within one meter. This proxy measures responses near predicted boundaries. Independent fine-label semantic-error rates are unavailable.

## Development results

| Readout | AP (%) | AUROC (%) | FPR95 (%) | Returns at 0.01% / 0.1% / 1% | Covered scan-instances at the same ceilings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original SERVE | 45.6691 | 98.8034 | 5.3612 | 3,556 / 5,380 / 7,462 | 105 / 149 / 220 |
| Additive SERVE | 48.2351 | 98.8069 | 5.3561 | 3,783 / 5,404 / 7,463 | 117 / 158 / 221 |
| Unified, genuine inputs | 35.1664 | 98.7215 | 6.0560 | 2,466 / 5,058 / 7,226 | 89 / 147 / 212 |
| Unified, shuffled context | 36.3152 | 98.7194 | 6.0563 | 2,640 / 5,143 / 7,240 | 99 / 141 / 213 |
| Unified, shuffled template descriptors | 38.5853 | 98.7483 | 5.9066 | 2,777 / 5,240 / 7,304 | 95 / 145 / 206 |
| Template only | 32.5435 | 98.6989 | 6.1338 | 2,397 / 4,673 / 7,182 | 80 / 134 / 214 |

There are 8,450 eligible outlier returns and 273 eligible scan-instances with nonzero IDs. For guided minus additive AP, the paired 95% sequence-bootstrap interval is [−20.51, −8.04] points. Against the historical original it is [−16.63, −6.27]. Each of 1,000 draws resamples the same 14 sequences for both scores. All candidates use the complete matched fitting queries and seed 206. The sole deterministic full fit gives no estimate of between-fit sampling variance.

| Inlier FPR ceiling | Additive / guided false alarms | Cutoff ties, additive / guided | New / lost outliers vs additive | Introduced / removed inlier alarms | Boundary alarms, additive / guided |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.01% | 1,889 / 1,889 | 1 / 2 | 119 / 1,436 | 841 / 841 | 1,087 / 1,073 |
| 0.1% | 18,896 / 18,896 | 1 / 1 | 139 / 485 | 4,961 / 4,961 | 7,916 / 8,148 |
| 1% | 188,962 / 188,962 | 1 / 10 | 18 / 255 | 28,613 / 28,613 | 97,665 / 101,045 |

The boundary cohort contains 1,707,557 eligible inliers. At the strictest budget, additive SERVE detected 2,404 of the 2,993 outliers with multiple active E/C/L channels. The shared predictor detected 1,396. It also recovered 111 of 1,911 high-confidence outliers, versus 206 for additive. At the 1% ceiling, additive versus guided recovered 2,691 versus 2,670 of 2,723 appearance-only outliers, 539 versus 481 of 724 geometry-only, and all 3,828 in the both-detected cohort. Recovery in the both-missed cohort fell from 405 to 247 of 1,175. High-confidence recovery fell from 1,336 to 1,202. These cohorts are defined at the original A/G controls’ 1% ceilings.

Alternating sampled normal calibration strata transferred at 0.617% and 1.363% FPR for additive and 0.662% and 1.300% for guided. The calibration used 2,304,711 eligible normal returns. The complete 682-scan calibration was outside this comparison. The AP and strict-budget losses persisted after matching the distribution of the verifier contribution on sampled normals.

## Which relationships helped?

Including context improved guided AP over the separately fitted template-only control by 2.62 points (paired 95% interval +0.76 to +5.29). Shuffling compatible contexts in the fitted model raised AP by 1.15 points (−0.41 to +2.52). Shuffling the template descriptors raised AP by 3.42 points (+1.01 to +6.30). The aligned predictor therefore provides no evidence that the **correct** neighborhood or template relationship improves anomaly ranking over the matched shuffled control. Template-only reconstruction is particularly vulnerable to predicting the center from identities selected using the center itself.

On 273,824 fixed normal returns from the 32 calibration scans, true versus shuffled context produced mean squared feature-vector errors of 0.103050 versus 0.114143. With whole 0.75 m center cells removed before encoding either view of the context, the errors were 0.106504 versus 0.119697. Center targets, original IDs and fitted weights stayed fixed. This diagnostic isolates direct access to those returns in the context branch. It still permits information from other observations of the same physical surface.

| Additive readout with one score removed | AP (%) | AUROC (%) | FPR95 (%) | Paired 95% interval for AP change | Outliers at 0.01% / 0.1% / 1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| E removed | 46.9722 | 98.7489 | 5.9801 | [-4.03, +0.36] | 3,656 / 5,393 / 7,337 |
| C removed | 45.9075 | 98.8161 | 5.2693 | [-4.17, -0.98] | 3,562 / 5,406 / 7,492 |
| L removed | 48.1291 | 98.8099 | 5.3119 | [-0.50, +0.06] | 3,769 / 5,406 / 7,467 |

These conditional ablations hold the other scores, their calibration and spatial treatment fixed. They describe the decision value of each score in the existing sum. In particular, removing the C score preserves its weighting of L.

## Execution and reproducibility

The unified comparison took 624.70 s including initialization and process exit. Within the run, fitting took 196.68 s, calibration 67.17 s and development scoring 317.26 s. The remaining 38.41 s covered pooled evaluation, uncertainty and reporting. Peak RSS was 4,833,180 KiB and peak allocated CUDA memory was 1,644,698,624 bytes. All four comparisons shared one frozen encoding per scan. The experiment streamed feature tensors and retained only pooled evaluation arrays, weights and calibration tables.

On three normal scans (103762, 109376, 123518 observed returns), per-scan median local-head times in seconds were 0.121/0.290, 0.144/0.383, 0.162/0.389 (additive/guided). Each timing starts after the common encoder and retrieval, uses a warm-up and three synchronized repeats, and excludes shared spatial aggregation. The guided path removes the separate feature predictor, 512-way conditional network and local shape encoder, mode assignment and range/identity pairing tables from verification. Its benchmark includes the CPU template lookup, neighborhood design, affine prediction and calibrated rank lookup. The shared encoder still constructs shallow features and the archive model still loads all parameters. End-to-end deployment acceleration was not established.

The guided map has 18,928 fitted coefficients. Its uncompressed comparison calibration requires 27,656,532 bytes for residual ranks and the normal contribution distribution. The original E affine map has 4,592 coefficients, C has 35,968 network parameters and L has 13,368 encoder parameters, besides its fitted centroids, calibration, reference-frequency and pairing tables. Every experiment still uses the frozen two-view LitePT encoder, its geometry adapter, three original banks, four joint IDs and the original spatial operator. No cross-backbone measurement was made.

The frozen producer revision is `251444f`, the candidate is `bf65ee2`, and diagnostics are from `1479865`. The first control replay summed native float32 E/C/L before promoting the local score. The exact Stage 1 replay changed 2,706 of 18,904,679 final float32 scores, with maximum absolute change 9.54e-07. It reproduced the archived official metrics and changed zero alarm identities at all three ceilings. All paired AP changes against additive above use the corrected comparator. The candidate calibration and outputs were identical across this comparator check.

## Retained architectures and Stage 3 recommendation

**Retain full additive SERVE as the performance parent. Retain E+C as the simplicity contender.** The measured marginal benefit of L depends on the operating point. At 0.01% FPR it helps recover 27 anomaly returns and costs 13 relative to E+C. E+C covers 117 of 273 scan-instances there, the same count as additive. At 0.1% both cover 158. At 1% E+C covers 222 and additive covers 221. The 95% paired interval for E+C minus additive AP is −0.50 to +0.06 points. The interval versus original SERVE is +1.11 to +4.30. This supports retaining the architectural tradeoff. No non-inferiority margin was specified.

| FPR ceiling | E+C false alarms / cutoff ties | E+C new / lost outlier returns vs additive | Inlier alarms introduced / removed | E+C detected among 2,993 simultaneous mismatches | E+C normal boundary alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.01% | 1,889 / 1 | 13 / 27 | 30 / 30 | 2,406 | 1,090 |
| 0.1% | 18,896 / 1 | 5 / 3 | 124 / 124 | 2,747 | 7,894 |
| 1% | 188,956 / 14 | 7 / 3 | 2,405 / 2,411 | 2,964 | 98,494 |

At 1%, E+C detected 2,692 appearance-only, 540 geometry-only, 3,828 both-detected, 407 both-missed and 1,335 high-confidence outliers. Alternating sampled 201 calibration strata transferred at 0.629% and 1.352%. Removing C's contribution cost 221 strict-budget returns despite improving the 1% point. Removing E cost 127 strict-budget returns and 126 at 1%. Preserving E and C therefore has a practical basis in this population. L adds finer evidence at the strict threshold, with a smaller observed effect on aggregate rankings.

The live E+C implementation at `7dce633` drops the trained shape encoder (13,368 parameters), shape centers, range/mode priors and 4 × 512 × 76 conditional pairing table after checkpoint loading. It skips both shallow capture hooks, shape-mode assignment, the C-derived weights for pairing and L's calibration. It introduces zero fitted parameters. It retains the E affine map, C network and prior, and the original frozen A/G/D path. Both E+C and full additive reproduced the corresponding replayed scores and original semantic labels elementwise on all observed returns in the first, middle and last Dev-192 scans. The prediction CLI also matched all 131,072 original slots on the first scan, including empty slots. The full-population metrics use the paired frozen evidence.

With the same prevoxelized scans, warm median prediction times for additive versus E+C were 1.821/1.812, 1.501/1.430 and 1.625/1.657 seconds. Two timed repeats per model followed one warm-up. These measurements show a structural reduction without a consistent end-to-end speedup. The diagnostics took 111.11 seconds including startup, and the E+C confirmation took 91.44 seconds. The unified run wrote 461,349,905 bytes including its directory. Host E retained over 42 GB free.

**Stop the full reconstruction route here.** True context reduced normal feature error even with center cells masked, in all 32 sampled calibration scans. Lower normal error did not yield better outlier ranking. The matched template shuffle, the strict-budget loss and the reduced detection of simultaneous mismatches all argue against the proposed single residual. Other unified mechanisms remain untested.

For a separately authorized Stage 3 comparison, hold E+C fixed as the simpler verifier and full additive fixed as the performance reference. Test whether a changed template assignment preserves the identity information used by C, the simultaneous-mismatch cohort and strict-budget scan-instance coverage. Keep the existing banks as the control. Stage 2 provides one-host development evidence only.
