# Difficult normal returns and independent surface evidence

## Observation and sampling

The frozen physical-anchor deployment state (47.98068% in its previously reported Dev-192 evaluation) scored every observed slot in 52 complete normal sequence-206 scans. The cohort collector reads only normal training records. Twelve enrollment source scans came from blocks beginning at 0, 70 and 140, at offsets 2, 4, 6 and 8. Thirty optimizer source scans came from the fifteen optimizer-role blocks before frame 210 at offsets 3 and 6. Ten read-only probe source scans were frames 219, 229, …, 309. Their whole ten-frame blocks are disjoint from this fit and enrollment. The host and earlier research had exposure to drive 206. Enrollment, fit and probe here describe the new fit under a historically exposed anchor.

The three frame sets used by this new relational experiment are disjoint even after including both partner scans for every fit and probe source. The frozen anchor has a longer observation history. None of the ten new probe **source** scans was an enrollment, optimizer or validation scan (including triple partners) in its earlier physical fit. However, the targets at 218 and 288 and the closure witnesses at 217 and 287 were among the 45 normal frames used to enroll its physical profiles. The corresponding probe sources 219 and 289 supply 1,046 of the 5,048 held patch matches, including 817 of the 4,354 with a mapped partner annotation. Whether the exact same return slots contributed to the earlier profile averages was not checked. The previous physical study also used 307 and 308 in its read-only validation triple beginning at 306; they are the new closure and partner scans for source 309. These are specific historical exposures in a within-drive comparison. The new class profiles and optimizer use no frames or partners from the new probe split.

| Role | Full source scans | Eligible normal points | Ordinary sample | Total retained | Retained with a three-scan patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enrollment | 12 | 1,455,211 | 12,288 | 12,288 | Not tested |
| Fit | 30 | 3,644,980 | 30,720 | 66,281 | 14,432 |
| Read-only probe | 10 | 1,192,631 | 10,240 | 22,504 | 5,048 |

On enrollment scans every eligible mapped return contributes its annotated category to each of its four ordered identities. All 512 identities received at least one mapped observation. The 19-category histogram counts one entry per mapped return in the global table and four in the identity table. Unmapped normal points remain eligible for physical evidence.

Every frame contributes 1,024 uniformly sampled eligible points without replacement. This ordinary sample has inclusion probability $1024/N_f$ for its frame. Fit and probe also sample without replacement from overlapping strata. The source of the selection is the frozen point score, its calibrated verification contribution, observed measurements or known normal semantics. For an annotated host mistake, the existing single-frame category label participates in sampling. The second and third scan measurements are consulted only after sample selection. The ordinary draw and each stratum draw are independent design draws. For a point belonging to strata $S$, its union inclusion probability is

$$
1-(1-1024/N_f)\prod_{s\in S}\left(1-\frac{\min(k_s,N_{fs})}{N_{fs}}\right).
$$

Here $k_s$ is the fixed sample cap and $N_{fs}$ the number of eligible points in that frame/stratum. Targets and aggregate measures based on all retained points should account for this sampling scheme if they describe a natural population. Stratum counts below describe unreweighted, genuine sampled observations unless the population column is specified.

| Source stratum | Definition on eligible returns | Fit/probe cap per frame |
| --- | --- | ---: |
| Active | Calibrated verification contribution above zero | 384 |
| Near boundary | Verification input in [−0.1, 0] immediately before the inherited clamp | 192 |
| Final high | Final point score at or above that frame's observed 99th percentile | 256 |
| A/G disagreement | One marginal at or above its frame's 95th percentile and the other strictly below its median | 128 |
| Sparse | At most two returns in the 0.35 m cell | 96 |
| Rough | 1.4 m cell perpendicular RMS spread at or above that frame's 95th percentile | 96 |
| Ambiguous | Maximum host probability below 0.75 | 96 |
| Rare host prediction | Predicted class has less than 1% of mapped enrollment returns | 96 |
| Host error | Mapped normal annotation differs from host prediction | 96 |

Enrollment has only the ordinary sample. The fit/probe rarity criterion uses the complete enrollment frequency table. On the ten probe scans 4,659 verification terms were active and 11,930 points fell into the final high tail. Their intersection contains 891 points, **19.12% of active points and 7.47% of high-score points**. On fit scans the corresponding counts were 12,617 active, 36,462 high and 3,115 in both. On probe scans 22,208 points had a rare host prediction, while only 7,155 points had a mapped rare true class. The selected union contains 754 such true rare-class points, including 38 host errors and 21 errors where the host predicted a common class. The ordinary probe sample contains 64 true rare-class points, two of them host errors. Fit covers 61,419 true rare-class source points, including 4,116 in the retained sample, 330 of them host errors and 169 predicted as common. The full counts of actual rare-class host errors were not captured; the corresponding probe design-weighted estimates are about 462 host errors and 330 predicted as common. Rare true classes with other rare predictions are kept distinct from a common-class assignment.

## Which difficult points have independent physical evidence?

For each selected source return at $t$, project the complete scans at $t,t-1,t-2$ into their common world frame using their recorded poses. All three pairwise nearest-neighbor matches must be reciprocal, agree on the same triangle and be within 0.15 m. Each partner center must be a normal eligible return. On both source/partner pairs, at least six of the nearest twelve returns from each side must lie within 0.5 m of their own center. At least two thirds of each retained patch must have a counterpart in the other patch within 0.12 m. This supplies separate full-scan count and continuous physical measurements from $t-1$. Both partner slots and the source slot are recorded. Category equality and local planarity play no role in choosing pairs. Mapped annotation agreement therefore checks an independent aspect of the proposed correspondence.

As a stricter diagnostic, require the nearest distance to be less than 0.8 times the runner-up distance in all six directed matches. Then test whether all three surfaces and all three edges pass the earlier sixteen-neighbor plane/normal and orthogonal-offset criteria. The 'outside plane test' column below counts strictly matched patches that fail at least one such criterion. It does not compare two entire correspondence pipelines, since the old witness study had a different candidate population. Physical overlap indicates a consistent local patch, not guaranteed identity of an individual material scatterer. Static-world poses, sparse returns, moving objects, sampling and occlusion constrain all these numbers.

| Read-only probe stratum | Eligible population | Retained | Three-scan patch | Strictly matched | Strict outside plane test | Mapped class agrees / comparable strict pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary probability sample | 1,192,631 | 10,240 | 2,751 | 1,212 | 281 | 1,169 / 1,171 |
| Verifier active | 4,659 | 3,151 | 617 | 291 | 120 | 183 / 183 |
| Near boundary | 1,318 | 1,125 | 201 | 88 | 32 | 62 / 62 |
| Final high | 11,930 | 3,652 | 715 | 338 | 260 | 138 / 144 |
| Active and final high | 891 | 747 | 134 | 77 | 57 | 27 / 27 |
| A/G disagreement | 67,609 | 1,941 | 499 | 193 | 33 | 193 / 193 |
| Sparse | 124,096 | 3,974 | 278 | 169 | 144 | 151 / 151 |
| Rough | 60,241 | 2,226 | 426 | 240 | 204 | 163 / 163 |
| Host error | 44,386 | 3,157 | 495 | 206 | 151 | 197 / 205 |
| Rare annotated category | 7,155 | 754 | 149 | 84 | 77 | 83 / 84 |

The fit sample includes 1,887 matched patches on verifier-active points, 1,545 in the final high tail and 435 in their intersection. Of 1,850 fit patch matches on annotated host errors with two mapped labels, 1,822 retained the same annotated class. On probe the corresponding count is 473 of 493. A scarce repeat or ambiguous geometry does not erase a valid single-scan class label. These are feasibility and coverage findings. They establish neither physical ground truth for all hard points nor the effect of any training objective on anomaly ranking.

## Boundaries and prior-scan visibility

On all eligible probe returns, 1,142,682 had a mapped source annotation and at least three mapped points among their eight nearest neighbors within 0.5 m. For 15,875 of those centers, at least two such neighbors had a different mapped class. This is an observed semantic boundary at the stated resolution.

We separately projected every source point into the preceding LiDAR view. Requiring three prior rays within 0.20° gave only 636 eligible tests over all probe scans (12 had three foreground returns). Two fit scans had median third-nearest ray separation near 0.31° and 90th-percentile eighth-nearest separation below 0.57°. An additional test required eight prior rays within 0.60°, surrounding the projected direction in its tangent plane. All eight ranges had to be at least 0.5 m shorter than the projected source depth, with a range spread at most 0.5 m. Among 1,152,887 probe points with angular support, 5,594 met this coherent foreground condition. Of 3,974 retained sparse points, 91 had this evidence; of 3,151 retained verifier-active points, 20 did. The 9 cases in the retained active/high intersection had no corroborated previous-scan patch. A foreground surface in neighboring measured rays is evidence compatible with occlusion. It cannot prove what an unmeasured ray would have hit, or establish occlusion as the cause of a point's score.

## Which normal categories could the early source scans supply?

After the held shortlist diagnostic identified an unsupported other-vehicle class, we checked the source annotations alone. This inventory reads the 189 permitted fit-role scans before frame 210. It excludes the 21 probe frames in that interval, later normal returns, calibration, and anomaly development scans. It reproduces all 19 enrollment class counts of the original extraction exactly.

Entries are eligible annotated returns / frames containing at least one such return. The last two rows distinguish eligible binary inliers without a mapped host category from ignored in-range returns with zero labels. The latter were excluded from all fit counts.

| Category | Enrollment used (12) | Enrollment unused (15) | Scale (27) | Optimizer used (30) | Optimizer unused (105) |
| --- | ---: | ---: | ---: | ---: | ---: |
| car | 42,720 / 12 | 52,780 / 15 | 99,272 / 27 | 111,990 / 30 | 392,376 / 105 |
| bicycle | 3 / 3 | 1 / 1 | 1 / 1 | 12 / 4 | 56 / 25 |
| motorcycle | 275 / 11 | 324 / 14 | 537 / 24 | 553 / 22 | 1,920 / 77 |
| truck | 10,629 / 12 | 12,694 / 15 | 24,694 / 27 | 19,504 / 30 | 68,881 / 105 |
| other-vehicle | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| person | 1,118 / 12 | 1,545 / 15 | 2,561 / 27 | 2,666 / 30 | 9,508 / 105 |
| bicyclist | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| motorcyclist | 87 / 5 | 93 / 7 | 138 / 8 | 251 / 10 | 962 / 34 |
| road | 296,992 / 12 | 372,754 / 15 | 644,816 / 27 | 640,717 / 30 | 2,249,218 / 105 |
| parking | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| sidewalk | 17,307 / 12 | 22,166 / 15 | 36,039 / 27 | 42,633 / 30 | 149,146 / 105 |
| other-ground | 1,117 / 12 | 1,361 / 15 | 2,383 / 27 | 2,430 / 30 | 8,505 / 104 |
| building | 566,064 / 12 | 707,267 / 15 | 1,279,300 / 27 | 1,459,875 / 30 | 5,112,092 / 105 |
| fence | 98,687 / 12 | 124,908 / 15 | 211,955 / 27 | 239,509 / 30 | 842,545 / 105 |
| vegetation | 318,099 / 12 | 393,426 / 15 | 741,943 / 27 | 790,851 / 30 | 2,763,186 / 105 |
| trunk | 54,524 / 12 | 69,043 / 15 | 126,935 / 27 | 164,771 / 30 | 573,648 / 105 |
| terrain | 24,520 / 12 | 29,792 / 15 | 59,258 / 27 | 42,608 / 30 | 152,170 / 105 |
| pole | 8,103 / 12 | 10,190 / 15 | 19,066 / 27 | 22,120 / 30 | 76,671 / 105 |
| traffic-sign | 5,226 / 12 | 6,501 / 15 | 13,955 / 27 | 13,883 / 30 | 50,869 / 105 |
| unmapped-inlier | 9,740 / 12 | 11,900 / 15 | 25,337 / 27 | 90,607 / 30 | 315,797 / 105 |
| ignored in-range (excluded) | 2,514 / 12 | 3,240 / 15 | 9,951 / 27 | 12,227 / 30 | 42,518 / 105 |

All 22,972,676 eligible early-source returns lacked a mapped other-vehicle target. Bicyclist and parking were also absent; bicycle did occur, sparsely. Unused frames within the permitted early enrollment role cannot repair these three categorical gaps. The aggregate includes 453,381 unmapped binary inliers, whose category identity is unknown. This result bounds what these annotations can supervise; it cannot establish visual absence of the underlying objects. The full per-frame category vectors are retained locally in `label-coverage.json`.

## Reproduction

Run from the project CUDA environment with a fresh output directory. Collection took 122.5 s and peak GPU allocation was 1.04 GiB. The cohort file contains 101,073 selected source identities. Model inputs always come from complete scans. The CPU summary rereads only normal records for independent checks on the probe correspondences and visibility.

```bash
python tail.py assets/runs/normal-tail-reproduction
python tail.py assets/runs/normal-tail-reproduction --summary
python tail.py assets/runs/normal-tail-reproduction --label-coverage
```

A paired readout check replays every eligible normal point at the same source slots. Both models use the anchored parent's per-scan normal q99 and strict exceedance for alarm decisions. The high/high-only and active/high subgroup denominators use the cohort's inclusive q99 selection, including ties. The optional calibration report supplies the parent's normal sequence-201 q99 and model identity; the procedure requires no anomaly labels. It records entries and exits for the calibrated verifier and final alarm set, and validates all sampled parent scores against the original cohort.

```bash
python tail.py assets/runs/normal-tail --readout-check TRAINED.pt --report PAIRED-NORMAL.json --calibration-report assets/runs/compatibility-anchored-dev/result.json
```
