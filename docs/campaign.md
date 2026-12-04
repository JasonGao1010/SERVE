# Progressive readout campaign

## Population and provenance

Dev-192 contains 18,896,229 eligible inliers and 8,450 eligible anomalies in 14 sequences. Its manifest identity is `d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf`. All metrics and anomaly diagnostics below use these frames. The other 1,768 eligible frames overlap historical SERVE development at the sequence level. They remain reserved for the separately authorized final evaluation alongside the complete validation population.

The original checkpoint is `64e0d3a97a625627c3d55308f35ef30676e21dfdf8f24becde8c663821d22b41`. Retained source 3af591b identifies the historical method. Revision 251444f identifies the frozen evidence-producing implementation and b5d2cf9 ran the new population. The model prefix through the inference helpers matches the recorded producer digest. Candidate revisions are listed separately in results.tsv. The runtime used Python 3.13.12, PyTorch 2.12.0+cu130, cuDNN 92000, torch-scatter 2.1.2, NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.8.0. The vendor sources are unchanged from the producer revision.

## Original SERVE

| Readout | AP (%) | AUROC (%) | FPR95 (%) | Detected anomalies at 1% FPR ceiling | Nonzero scan-instances hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Appearance | 30.86 | 98.26 | 8.66 | 6,551 | 161 |
| Geometry | 2.04 | 91.42 | 100.00 | 4,552 | 144 |
| Appearance + geometry | 40.34 | 98.62 | 6.87 | 7,158 | 170 |
| SERVE | 45.67 | 98.80 | 5.36 | 7,462 | 220 |

The scan-instance denominator is 273. Each instance counts once per scan when at least one of its eligible anomaly returns exceeds the cutoff. Actual inlier alarm counts in table order were 188,961, 188,962, 188,961 and 188,962. Geometry has a large zero-score tie, which explains the jump to 100% FPR at the official strict 95% recall crossing. The original detector's median ranges were 6.48 m among recovered returns and 8.03 m among missed returns. Both are point-weighted.

Two or three of E, C and L were simultaneously positive on 2,993 of 8,450 anomalies and 34,130 of 18,896,229 development inliers. This observation motivates testing the information lost when SERVE keeps only the largest of the three. The frequencies alone do not identify the best readout.

The anchor took 569.69 s wall time including startup and official evaluation, reached 3,590,272 KiB peak RSS and wrote 3,565,752,658 bytes including pooled scores and labels. Its independent ranking implementation matched all three official metrics. Rebuilding the same-class, eight-neighbor, one-meter median from original coordinates reproduced every cached score on all 192 scans, including the ignored returns. The pooled score and binary target arrays matched the official slots elementwise. Preparing reusable neighbor indices and eligible row positions took 71.91 s, used 1,155,372 KiB peak RSS and wrote 881,851,000 bytes.

## Matched hypotheses

The diagonal and full covariance fits use the same normal returns, standardization, covariance ridge of 0.001, six input coordinates and spatial support. The score splits squared Mahalanobis distance into a marginal A/G term and a local D/E/C/L term conditional on A/G. Only the local term passes through the original spatial median. The diagonal control has zero cross-channel regression coefficients. The full model estimates 15 additional off-diagonal covariance entries. The upper-residual control discards negative raw residuals before whitening. The continuous-input control replaces the four local calibrated coordinates with their pre-clipping measurements while retaining A/G.

The separate distillation experiment fits three nonnegative coefficients to reproduce max(E,C,L) on normal fitting returns. Its unit-coefficient additive control uses the same inputs. Both preserve D, A/G and spatial support. Performance on the original normal target measures fidelity. Detection quality is measured independently on Dev-192.

For paired uncertainty, 1,000 draws resample the 14 sequences with replacement. AP is recomputed from pooled weighted return counts at all distinct positive thresholds in each draw. The recall intervals use the matched operating cutoffs from the original development population. These percentile intervals describe variation across these sequences. The fitting stability check uses two matched half-sample draws within each of the 350 fitting frames. All weights, location and scale estimates use only normal returns.

Normal evidence preparation used 1,433,600 eligible fitting returns across all 350 STU 206 frames and retained all 2,304,711 eligible calibration returns from 32 time strata in STU 201. It took 872.74 s, used 2,876,996 KiB peak RSS and wrote 485,094,468 bytes. Repeating untapped inference on the first and last Dev-192 scans reproduced all 125,458 and 103,283 observed scores respectively. These checks used the same GPU serially as the formal inference jobs.

The fractions of fitting values exactly zero for A/G/D/E/C/L were 0.004%, 97.13%, 98.84%, 98.99%, 99.61% and 99.76%. Their fractions exactly one were 0%, 0.59%, 0.66%, 0.41%, 0.086% and 0.0035%. A has an unbounded score and its one-count has no saturation interpretation. The standardized normal covariance eigenvalues ranged from 0.675 to 1.603. In the independent fit a unit increase from the normal mean corresponds to about 1.16 standard deviations in A and 55.1 in L. Squaring these standardized discrepancies gives rare normal verifier events much greater influence than their bounded contribution in SERVE. Only 1,489 of 1,433,600 fitting queries had multiple positive E/C/L channels.

The normal-rank control fits an empirical marginal to each continuous-input channel and converts smoothed midranks to Gaussian coordinates, preserving ties. Each covariance pair receives the same transformed values and neighborhoods. The cap control compares the unbounded verifier sum with min(1, E+C+L), which restores the original one-unit verifier budget while allowing simultaneous weak responses to accumulate.

## Development comparisons

| Experiment / score | AP (%) | AUROC (%) | FPR95 (%) | At 1% FPR, detected / 8,450 | New / lost versus SERVE | Paired 95% interval for AP change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| calibrated / independent | 1.75 | 97.10 | 6.04 | 3,901 | 12 / 3573 | [-53.47, -26.95] |
| calibrated / joint | 1.55 | 97.13 | 6.08 | 3,217 | 12 / 4257 | [-53.78, -27.03] |
| upper / independent | 1.76 | 97.73 | 6.03 | 3,908 | 12 / 3566 | [-53.47, -26.94] |
| upper / joint | 1.54 | 97.46 | 6.06 | 3,199 | 12 / 4275 | [-53.79, -27.03] |
| continuous / independent | 31.55 | 97.85 | 5.80 | 6,808 | 178 / 832 | [-18.48, -6.48] |
| continuous / joint | 18.77 | 97.63 | 7.48 | 6,128 | 171 / 1505 | [-31.80, -18.67] |
| continuous-upper / independent | 31.37 | 97.99 | 5.52 | 6,831 | 178 / 809 | [-18.65, -6.29] |
| continuous-upper / joint | 18.55 | 97.59 | 7.31 | 6,164 | 186 / 1484 | [-31.67, -18.49] |
| rank / independent | 28.28 | 97.67 | 6.70 | 6,702 | 199 / 959 | [-21.71, -9.10] |
| rank / joint | 7.38 | 96.62 | 14.80 | 5,304 | 131 / 2289 | [-45.55, -24.70] |
| half206 / independent | 1.75 | 97.10 | 6.03 | 3,925 | 12 / 3549 | [-53.48, -26.95] |
| half206 / joint | 1.55 | 97.13 | 6.08 | 3,226 | 12 / 4248 | [-53.79, -27.03] |
| half207 / independent | 1.75 | 97.10 | 6.03 | 3,910 | 12 / 3564 | [-53.48, -26.95] |
| half207 / joint | 1.55 | 97.12 | 6.08 | 3,221 | 12 / 4253 | [-53.79, -27.03] |
| distilled / sum | 48.24 | 98.81 | 5.36 | 7,463 | 15 / 14 | [+1.38, +4.53] |
| distilled / distilled | 48.11 | 98.81 | 5.35 | 7,470 | 14 / 6 | [+1.40, +3.94] |
| cap / sum | 48.24 | 98.81 | 5.36 | 7,463 | 15 / 14 | [+1.38, +4.53] |
| cap / capped | 45.61 | 98.80 | 5.35 | 7,459 | 1 / 4 | [-0.16, -0.01] |
| distilled-half / sum | 48.24 | 98.81 | 5.36 | 7,463 | 15 / 14 | [+1.38, +4.53] |
| distilled-half / distilled | 48.11 | 98.81 | 5.35 | 7,470 | 14 / 6 | [+1.40, +3.95] |

## Decisions

**Retain the unit sum as the simplest development contender.** The change replaces the competition among E, C and L with addition. It allows simultaneous verifier responses to contribute more than one unit. Restoring a one-unit cap lowers AP from 48.24 to 45.61. The paired interval for capped minus uncapped AP is −4.64 to −1.45 points. This isolates the importance of allowing strong simultaneous responses to accumulate for this detector. The unbounded sum therefore merits retention even though adding weak sub-unit responses under the original cap gave no improvement.

| Inlier FPR ceiling | Original detected | Sum detected | Capped sum detected | Original / sum / capped false alarms |
| --- | ---: | ---: | ---: | ---: |
| 0.01% | 3,556 | 3,783 | 3,558 | 1,889 / 1,889 / 1,889 |
| 0.1% | 5,380 | 5,404 | 5,378 | 18,895 / 18,896 / 18,895 |
| 1% | 7,462 | 7,463 | 7,459 | 188,962 / 188,962 / 188,962 |

At 1% the sum exchanged 3,608 false-positive identities while holding their count constant. It gained 15 anomaly returns and lost 14. The paired interval for the recall change at these fixed cutoffs was −0.13 to +0.37 percentage points. At 0.01% the sum recovered 227 additional anomaly returns at exactly the same 1,889 inlier alarms. The improvement is most relevant to a low-alarm operating regime. Using each readout's sampled 201 cutoff instead, original SERVE recovered 6,982 with 97,695 development alarms. The sum recovered 6,993 with 99,112 alarms. Across alternating calibration strata the sum's cutoff transferred at 0.617% and 1.363% FPR, close to the original 0.611% and 1.376%. Threshold transfer remains a practical source of variation.

The original recovered 2,694/2,723 appearance-only, 542/724 geometry-only, 3,828/3,828 both-detected and 398/1,175 both-missed anomaly returns at the 1% ceiling. The corresponding counts for the sum were 2,691, 539, 3,828 and 405. The original detected 1,338/1,911 high-confidence unknowns and the sum detected 1,336. These cohorts qualify the scope of the AP improvement.

**Retain the normal-only linear distillation as a learned comparator.** The E/C/L coefficients were 0.941, 0.753 and 0.971. The normal inner-target RMSE was 0.0158. On Dev-192 it reached 48.11 AP, with a paired difference versus the unit sum of −0.60 to +0.10 AP points. It recovered eight more returns than SERVE at the 1% ceiling, exchanging 2,222 inlier alarm identities. Its sampled 201 cutoff yielded 6,991 detections and 98,217 development alarms. With half the normal fitting queries its coefficients were 0.940, 0.755 and 0.966, its AP changed by 0.004 points and the 1% anomaly recovery count stayed at 7,470. The no-fit sum has lower fitting cost and the highest observed AP. The learned contender's small differences in operating points do not resolve a general ranking between them.

**Discard Gaussian joint scoring as a replacement on this evidence.** Compared with its independent control, the calibrated joint fit lost 684 detections and added zero at matched 1% FPR. On continuous verifier inputs the corresponding counts were 725 lost and 45 gained. Paired AP differences for joint minus independent were −0.44 to −0.08 points on calibrated inputs and −20.48 to −5.95 on continuous inputs. Keeping only upward residuals did little to alter the conclusion. Empirical normal marginals required 111,119,968 bytes of rank tables and the joint score still underperformed its marginal control. The two half-sample repetitions retained the calibrated ordering. These results give evidence against using conditional Gaussian surprise here. Concordant high verifier values can help detection even when a covariance model explains them away as mutually predictable.

**Scope and next experiment.** The sum removes the winner-take-all rule and its shared ceiling. It adds zero parameters. The learned comparator adds three scalar coefficients. Both still require all upstream verifier measurements, the individual channel calibrations and clipping, frozen two-view LitePT features, original normal banks, four reference IDs, physical bands and same-class spatial median. Only the four local clipping operations were bypassed in the continuous-input scoring control. The frozen producer still generated all archive evidence. No backbone-specific dependency or measured end-to-end inference cost was removed.

For a separately authorized Stage 2, keep the unit sum and original detector as fixed controls. Ask whether a single normal-trained, template-conditioned verifier preserves high simultaneous mismatch across feature residual, reference support and shape. Compare true context against shuffled compatible contexts while holding retrieved IDs, distances, center features, capacity and spatial support fixed. Inspect recovery at the strict alarm budget alongside alarms on normal boundaries. An improvement explained equally well by the shuffled control would argue against contextual verification as the mechanism. Evaluate backbone reuse in its later stage. All present results concern one frozen host and the selected development population.

## Throughput and reproducibility

Ten CPU comparison commands took 37.38–69.72 s wall time each, including two candidate scores, original anchor metrics, sampled calibration and 1,000 paired sequence resamples. The first calibrated comparison used 0.8 s for fitting, 19.5 s for loading and development scoring, 2.9 s for calibration scoring and 17.1 s for metrics and uncertainty. Its process took 45.21 s including startup and peaked at 2,589,828 KiB RSS. The three one-time caches total about 4.93 GB. Windows E had 43,230,859,264 bytes free after the runs.

The experiment ledger gives exact commands, phase times, peak memory and the local result JSON for each candidate. Each pair shares one measured process, so paired rows share their wall time. Repeated unit-sum controls share the same scientific prediction. For half207, the process started at 04:04:47 on revision 29e033d. Its older logger captured the then-current HEAD at exit. The ledger records the actual launch revision. Subsequent runs capture revision at startup. The archive checkpoint and native host semantic predictions were preserved throughout.

The subsequent [Stage 2 verification report](verification.md) records the controlled full replacement, leave-one-score-out diagnostics and live E+C contender.
