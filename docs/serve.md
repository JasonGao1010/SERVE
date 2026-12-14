# What the recovered SERVE detector can distinguish

## Full validation replay

The reconstructed paper program at [6469daa](https://github.com/JasonGao1010/SERVE/tree/6469daaf) scored all 1,965 STU validation scans in native order, including empty slots. The unchanged evaluation protocol retained 1,960 scans, 193,792,470 inliers and 87,499 unknown returns. Five scans had fewer than five eligible unknowns.

| Source | AP (%) | AUROC (%) | FPR95 (%) | FPR95 threshold |
| --- | ---: | ---: | ---: | ---: |
| [Archived full run](https://github.com/JasonGao1010/SERVE/blob/6469daaf/reference/result.json) | 50.51238473269822 | 99.09401732344057 | 3.548394837013017 | 1.9731273651123047 |
| Reconstructed detector | 50.51238473269822 | 99.09401732344057 | 3.548394837013017 | 1.9731273651123047 |

All four stored numbers compare equal. Independent inclusive ranks gave identical AP and an AUROC difference below 2×10⁻¹⁴ percentage points. The archived checkpoint digest starts with `64e0d3a9`. The reconstructed final state starts with `4f5215d2`. Two independent reconstructions agreed on all 359 memory-stage tensors and all 380 final tensors. The complete detector runs without the original serialized bytes. Exact metrics alone would not establish per-return equality to the original export.

The scoring loop took 3,598.7 s after warmup and peaked at 1.63 GB of allocated GPU memory. The official and independent metric pass took 85.5 s with 11.88 GiB peak process RSS. Local outputs are `assets/runs/serve/{prediction.json,scores.npy,metrics.json}`. The hidden test AP in the manuscript belongs to the original submission only.

## Experiment

Read the [score definition](../idea.md) alongside the [32 fixed-weight readouts](../assets/ablation.tsv). We used an untouched paper forward for the archived verification scan, then the historical instrumented forward at `d0cfb62` to capture evidence on Dev-192. Dev is an exposed set of 192 scans from 14 drives. It contains 18,896,229 eligible known points, 8,450 unknowns and 273 nonzero unknown (file, instance) pairs. A hit on one eligible unknown point counts as a scan-instance hit. A physical obstacle observed for several frames counts more than once.

The trace took 373.8 s after warmup and peaked at 1.64 GB allocated GPU memory. A separate CPU replay reconstructed both appearance constituents, the two geometry excesses, each joint excess, spatial pooling and final float32 scores for **all actual returns** before the STU mask. Every recovered score agreed exactly. All retrieval sets had four distinct in-range IDs. The CPU analysis took 57.0 s and 5.20 GiB peak RSS with five workers. The official calculator and positive-rank estimator agreed, as did the [historical development results](https://github.com/JasonGao1010/SERVE/blob/5146044/docs/learning.md).

| Pooled AP | AUROC | FPR95 | FPR95 threshold |
|---:|---:|---:|---:|
| 45.669073% | 98.803448% | 5.361234% | 1.663029 |

The descriptive ceilings below use the largest feasible number of false positives without splitting ties. The separate threshold of 3.386043 came from historical normal calibration. No cutoff from labeled validation was fitted into a detector.

| Operating point | Threshold | False alarms | Unknown hits | Scan-instances |
|---|---:|---:|---:|---:|
| 0.01% FPR ceiling | 6.089169 | 1,889 | 3,556 | 105 |
| 0.1% | 4.821823 | 18,895 | 5,380 | 149 |
| 1% | 2.877345 | 188,962 | 7,462 | 220 |
| Paper normal cutoff | 3.386043 | 97,695 | 6,982 | 203 |

The TSV uses denominators 10000, 1000 and 100 for the three descriptive ceilings. Each readout gets its own cutoff. Gains and losses compare its alert set to the original. Differences and 95% percentile intervals use 1,000 paired whole-drive draws with seed 206. We recompute pooled AP and the 0.01% cutoff in every draw. We validated the grouped computation against literal repeated drives, including tied cutoffs. Intervals are descriptive. Multiple contrasts, a small number of drives, shared training history and past selection on this population limit inference.

## What changes when a score is removed?

Each row holds the representation and other evidence fixed. Removing an outer score leaves its feature in other computations. For example, geometry still contributes to D after removing G. Rows labelled D+… retain A and G and use the same spatial aggregation.

| Readout | AP (%) | AP change interval (pp) | Strict point hits | Strict instance hits |
|---|---:|---:|---:|---:|
| Full | 45.67 | — | 3,556 | 105 |
| A | 30.86 | [−21.58, −10.65] | 2,039 | 48 |
| A+G | 40.34 | [−9.38, −3.10] | 3,009 | 81 |
| D only | 42.67 | [−5.95, −1.31] | 3,115 | 90 |
| D+E | 45.84 | [−0.29, 0.92] | 3,551 | 108 |
| D+C | 46.87 | [−1.31, 2.64] | 3,649 | 101 |
| D+L | 42.71 | [−5.79, −1.30] | 3,126 | 90 |
| Remove ambiguity from A | 28.12 | [−21.52, −9.91] | 1,828 | 47 |
| Remove paired radius from A | 41.14 | [−10.59, −1.10] | 2,809 | 88 |
| Remove geometry bank excess | 42.10 | [−5.13, −1.00] | 3,052 | 95 |
| Remove fine-scale excess | 45.75 | [−0.81, 0.60] | 3,589 | 108 |
| Remove A median | 47.24 | [0.56, 1.96] | 3,608 | 109 |
| Remove A maximum | 43.28 | [−3.33, −1.70] | 3,444 | 109 |
| Remove scan normalization | 37.87 | [−12.15, −2.61] | 2,722 | 83 |
| Remove joint median M | 45.30 | [−0.99, −0.07] | 3,459 | 107 |
| Remove M's class restriction | 45.66 | [−0.56, 0.30] | 3,537 | 102 |

**Appearance determines the extreme ranks.** Ambiguity alone scored 3.16 AP on this population and aligned paired radius 11.96. The complete A branch reached 30.86. Both constituents affect the deployed readout. The large difference from raw scores also requires attention to range, neighborhood and scan calibration. The earlier pilot's middle-frame sample had a very different ambiguity AP.

**Geometry retrieves additional objects.** Adding G to the complete system without it gained 597 unknown hits and lost 198. It gained 12 scan-instances and lost five. Nearest geometry support mattered even with all the joint evidence present. Removing the cross-scale excess gained 106 points but lost 73, including one previously covered object. That control does not prove that the fine-scale predictor is dispensable. Removing it changes the tail, and the AP interval crosses zero.

**A stronger C in isolation can coexist with little incremental gain.** Adding C to D gave 4.19 AP points on Dev. Switching from D+C to the full system recovered ten scan-instances and lost six at the strict budget, with 261 point gains and 354 losses. With E and L already present, removing C exchanged 49 gains for 50 losses. Removing L alone exchanged ten gains for twelve losses and changed no covered object at this budget. Before pooling, both E and C were simultaneously active on 1,937 of the 3,556 correct alarms and 585 of the 1,889 false alarms. The max discards the magnitude of the smaller response. This motivates measuring the information in simultaneous responses after accounting for their dependence.

**Pooling has competing effects.** Removing the A median improved this exposed sample's AP and exchanged 185 strict gains for 133 losses. Its strict recall interval included zero. Removing both A spatial operators reduced AP by 3.07 points. Removing M lost 202 hits and gained 105, yet recovered two extra objects. A single choice of spatial neighborhood need not suit outlier suppression, filling small holes and retaining a thin object. These interventions motivate learning spatial support from normal observations. They do not select a new operator.

## A structural limit at a fixed cutoff

The score satisfies $S\le A+G+2\le A+3$. At the same cutoff, a point whose upper bound is at most that value cannot be rescued by any change that preserves the corresponding terms and caps. We evaluated the upper bound at the exported float32 precision. The threshold of a newly calibrated detector can shift.

| Operating point | Missed unknowns | Unreachable with A fixed | Unreachable with A and G fixed |
|---|---:|---:|---:|
| 0.01% | 4,894 | 2,841 | 3,783 |
| 0.1% | 3,070 | 899 | 1,417 |
| 1% | 988 | 19 | 178 |
| Normal cutoff | 1,468 | 83 | 413 |

G, D and M each have a large tie at their respective maximum. At the strict ceiling each standalone score yields **zero** alarms. Splitting that tie to fill a budget would misstate the detector. This is compatible with large conditional utility of a channel in the full score.

The host's largest class probability was at least 0.95 on 829 unknowns. Just 43 were strict hits. For 748, even A+3 could not exceed the original strict cutoff. Holding A and G fixed increased that count to 763. Among the 823 high-confidence unknowns with shared drive, size and range strata, strict recall was 5.22%. The 5,677 other unknowns in those same 30 strata had 29.62% recall after reweighting to the high-confidence distribution. Confidence enters the detector through related features. Conditioning on it is descriptive and cannot establish a causal mechanism. The underlying labels may also differ in object type. Raw inlier code 40 alone accounts for 18,734,185 points. Do not count those returns as validated road-class predictions.

Only 6/61 instances with one to four eligible points were detected at the strict ceiling. The corresponding figures were 28/111 for five to 19, 54/80 for 20 to 99 and 17/21 for 100 or more. All 315 unknown points at 20 m or farther were missed at this ceiling. Those observations represent very few independent obstacles. Range, return density, obstacle type and drive are confounded.

## Concrete counterexamples

Selection used the largest scan-instance in each specified outcome group. All readouts have their own strict budget.

- **A close, confident miss.** At 125/000131, instance 1 has 335 eligible unknown points and median range 4.81 m. None crossed the full strict cutoff. Even the strongest point, slot 125382, had A = 3.064, G = 1, M = 1. Its host predicted pole with probability 0.977. The median center error excess was one and the median reference surprise excess was zero. A large nearby object can defeat both proximity and context heuristics.
- **Recovery beyond distance.** At 145/000319, instance 1 has 49 points. D alone found none, D+C found 17, D+E found 28 and the full detector found 27. This is evidence of overlapping ways to recover the object. It cannot establish a unique effect of reference identity.
- **Loss at a matched false-alarm budget.** At 125/000146, instance 1 has 286 points. D alone found 13, D+C lost them all and the full model retained two. Adding a nonnegative channel can move the cutoff and suppress a previous hit in the ranking.

The local measurements, exchanges and case data live in `assets/runs/serve/{ablation,diagnostics,limits}.json`. Reproduce them with `python study.py ablate` and `python study.py diagnose`. The complete-validation archive and the separate normal calibration should be read alongside this development study.

## Are the fixed neighborhoods homogeneous on real normals?

The measurement in `python study.py spatial` uses every mapped, in-range center in 49 sequence-206 diagnostic scans and the original nearest-neighbor ordering. It excludes unmapped endpoints. Two mapped classes always define distinct labeled regions. For matching thing categories, compare positive instance IDs. For matching stuff categories the available relation is only semantic. Of 186,395 mapped thing centers, 186,386 had instance IDs. Labels provide no direct physical surface identity for stuff.

| Footprint | Directed pairs | Between regions | Centers with mixing | At least half foreign including self |
| --- | ---: | ---: | ---: | ---: |
| 1 m | 45,949,950 | 520,965 (1.134%) | 195,353 (3.371%) | 30,067 (0.519%) |
| 0.25 m | 39,397,506 | 294,243 (0.747%) | 124,594 (2.150%) | 19,680 (0.340%) |

At 1 m, 520,866 boundaries are between categories and 99 between identified instances of one category. At 0.25 m all observed crossings are between categories. The studied centers total 5,795,525. Among 1 m pairs with a larger radial than tangential separation, 1.706% cross regions, compared with 1.011% among the remaining pairs. At 0.25 m the rates are 1.038% and 0.689%. These are overlapping directed edges from one sequence. Radial separation alone would admit many incorrect conclusions about slanted surfaces.

The count above measures potential mixing. Different regions need not supply different scores. A change in neighborhood purity need not improve detection. See [the proposed test](../program.md) and local `assets/runs/atg/spatial.json`. The counting pass used one CPU for 30.2 seconds plus startup.
