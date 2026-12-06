# Normal template coverage before optimization

Of the 512 templates per marginal bank, **346 inherited appearance templates, 288 independent appearance templates and 360 raw geometry templates** qualified for individual radii and spreads. This was measured on real STU sequence 206 using the frozen semantic host and zero optimizer updates. Geometry had identical assignments and scale estimates under both initializations.

| Bank | Individual scale | Pooled (1–19 scans) | Pooled (zero scans) | Median scans winning a template | Returns assigned to individually scaled modes |
|---|---:|---:|---:|---:|---:|
| Transferred first-view appearance | 346/512 (67.58%) | 166 | 0 | 25 | 41,295/46,080 (89.62%) |
| Independent PCA appearance | 288/512 (56.25%) | 221 | 3 | 21 | 37,135/46,080 (80.59%) |
| Raw geometry | 360/512 (70.31%) | 151 | 1 | 26.5 | 41,277/46,080 (89.58%) |

Individual estimation requires at least 20 distinct scale scans contributing a nearest-anchor observation to the mode and a positive within-mode IQR. Every mode reaching 20 scans met the IQR condition. All 512 identities in each bank won at least one enrollment return. Scan scarcity accounts for every pooled scale in this measurement. Pooling is concentrated in some typed modes. For example, none of the 13 truck-source or 10 traffic-sign-source appearance templates in the transferred bank met the 20-scan condition. These are the annotated classes of the exemplars. Every query could match any template.

## Population and reproduction

Start with the 315 eligible fit scans from sequence 206, frames 0–349 excluding those ending in nine. For frame number $i$, the temporal block is $b=\lfloor i/10\rfloor$. Enrollment uses $b\bmod 7=0$ and scale measurement uses $b\bmod 7=1$. Each group contains 45 scans, with disjoint scan identities and scan-file digests. The scans can contain repeated observations of the same physical scene.

Use the fixed 4,096 binary-inlier queries from `prepare.normal_queries` in original return order. From these select 1,024 without replacement and sort them, using NumPy's default generator seeded with `[206, frame, 1]`. This gives 46,080 returns per group. Enrollment includes 1,064 unmapped inliers and the scale fold includes 842. Only mapped labels organize typed exemplar quotas. Both populations contribute to support measurement.

The appearance-transfer computation uses the accepted connected-surface model's frozen first-view appearance transform. The independent variant fits its appearance PCA on the enrollment observations and applies it to both groups. Use `SupportSystem.enroll` to choose class-stratified observed exemplars and `fit_marginal_scales` to assign scale returns by raw Euclidean distance. A separate SciPy float64 distance computation and NumPy grouping reproduced every per-template return count and distinct-scan count for all three banks.

## What deployed retrieval changes

Calibration assigns a return to its nearest raw anchor. Deployment chooses the smallest distance excess standardized by each template's own radius and spread. Applying those fitted scales to the same 46,080 scale-fold returns changed the winning identity for 23,898 appearance returns (51.86%) and 35,352 geometry returns (76.72%) under appearance transfer. The standardized winners used 502 appearance modes and 379 geometry modes. One geometry mode won 7,612 returns. These in-fold numbers describe how fitted tolerances redistribute matches. Held-out coverage and anomaly ranking require separate measurements.

The per-mode counts, distinct scan counts, exemplar source frame and row, scale reason, radius and spread are retained locally in `assets/runs/support-coverage/coverage.json`. Future fits record deployed winning modes, their scan coverage and positive deficits at the beginning and end of optimization on the same 64 fixed queries per existing probe scan (2,240 total), and on all 143,360 probe queries at the end. This coverage check accessed the enrollment and scale scans only. Dev-192, optimizer updates and candidate AP remain pending.

## Objective gradients before the first update

A separate zero-update check used the weighted-event candidate, appearance transfer, seed 206, all five coefficients equal to one, and the two 45-scan fit groups above. Before examining their returns, we selected 16 of the 225 optimizer-fold scans at zero-based positions $\lfloor224j/15\rfloor$ for $j=0,\ldots,15$. Their sequence-206 frame IDs were 20, 35, 52, 68, 105, 122, 138, 175, 192, 208, 245, 262, 278, 315, 332 and 348. Each contributed eight queries from its fixed 4,096 using the same sorted without-replacement procedure above with sample size eight. The resulting batch included 120 mapped and eight unmapped inliers. All 128 had surrounding context.

| Objective | Raw loss | Gradient norm over all trainable parameters |
|---|---:|---:|
| Mapped-class discrimination | 0.16656 | 0.41048 |
| Absolute coverage | 0.12621 | 0.32692 |
| Reference relations | 16.65187 | 3.16877 |
| Smooth full support | 0.17244 | 2.73956 |
| Metric preservation | 0 | 0 |

The relation loss comprised 6.24262 for appearance-to-geometry, 6.25885 for geometry-to-appearance and 4.15039 for the surrounding context. The two largest gradient norms belonged to relation and full support. Discrimination and coverage had the most negative cosine over all parameters (−0.12435), reaching −0.48089 within the appearance metric. Within shared A/T/G interaction, relation and full support had gradient norms 2.90228 and 2.32500 with cosine +0.05672. Preservation had zero loss and gradient at the initial anchored metric.

For the batch-mean smooth full-support loss, direct derivatives reached all 512 selected joint logits (norm 0.001400) across all 128 returns and were zero on all 65,024 unselected logits. The derivative with respect to the center A/T/G projection had norm 0.00004056 and was nonzero on all 128 returns. For the sum of deployed scores, seven returns had a nonzero derivative through the joint logits, exactly the seven with a positive context deficit. These observations establish a working continuous path inside the hard shortlist on this batch. Parameter displacement was zero by design. Actual AdamW updates, gradient balance later in learning and anomaly-ranking effects require measurements during an authorized run.
