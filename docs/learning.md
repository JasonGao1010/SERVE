# R1 · Learning to integrate frozen evidence

**Retain the learned marginal-threshold core for R2 comparisons and full additive SERVE as the performance reference.** At 1,889 false alarms, two marginal fits recovered 3,848 and 3,834 of 8,450 unknown returns; additive recovered 3,783. Corresponding scan-instance counts were 117 and 118 versus 117 of 273. AP rose from 48.2351 to 48.4633 and 48.3061 on this population. Both paired AP intervals include zero. Strict recall differences were +0.77 and +0.60 percentage points, with paired 95% intervals [−0.19, +1.85] and [−0.35, +1.63] after recalculating each resampled population's strict cutoff. The two runs respectively gained 123/104 and lost 58/53 returns relative to additive. Both covered fewer instances at the 0.1% and 1% ceilings. These are operating-point tradeoffs on repeatedly examined development data.

The retained core has 1,412 parameters and learns four nonlinear evidence transformations using real normal spatial observations. The fully interacting core remains an extensible rule-inclusive architecture, with separated-channel learning as a matched control. The maximum AP of 48.5991 belongs to the longer joint fit at seed 206. Its seed-207 counterpart reached 48.2375 and both reduced 1% recovery. No learned candidate established a general performance advantage across sequences, seeds and alarm budgets.

## Scientific contrasts

The frozen host provides appearance A, geometry G, distance to joint normal support D, feature prediction error E, contextual reference surprise C and shape surprise L. Full additive SERVE adds A and G to the same-class spatial median of D+E+C+L. Each of the four local channels has a lower threshold and an upper cap. A zero loses severity below threshold, a one loses severity above the cap, and aggregation loses neighbor identities and the ordering of component responses. R1 starts at this interface. It leaves the three upstream verifiers and banks fixed.

**Conditional prediction.** A shared two-hidden-layer SiLU network receives a query indicating which of E/C/L to predict. For each query, it sees A/G/D and the other two verifier responses. The continuous variant adds all four pre-clipping measurements while masking the target's own raw measurement. The targets are actual responses on normal returns. Predictability from the remaining channels measures a normal statistical association. It does not distinguish shared physical causes from the existing coupling of C and L. The zero-initialized output makes both deployment alternatives identical to additive. The gated alternative subtracts the dot product of observed and predicted responses from their sum. The centered alternative subtracts the predicted sum. Both retain D and the original spatial median.

**Teacher transfer.** Train the same query network to predict the three verifier contributions from continuous measurements, A/G and D with all three calibrated teacher outputs hidden. Replace those outputs at inference and add the three predictions. This tests whether normal-only learning can absorb a real part of the readout. Its initial replacement predicts zero. Exact additive initialization applies to the residual models. Distillation has to learn its approximation. A capacity-matched marginal control restricts each query to its corresponding raw measurement. The true teacher calibrations are univariate; comparing the two students tests whether cross-channel features help or provide a shortcut. Clamping the learned outputs to the valid teacher range is a matched extrapolation diagnostic.

**Spatially supervised integration.** The cached fitting score supplies a second normal-only signal. Subtract A+G and the point's original D+max(E,C,L) from the original final score to isolate the signed change observed under same-class spatial corroboration. The original final score was stored as float32, with small rounding errors in this difference. Of the 1,433,600 fitting and probe observations, 23,448 have absolute correction above 0.001. Keeping the full additive skip retains the original simultaneous contributions. This training signal transfers the correction for the original maximum to the sum, an assumption tested on development. No neighbor labels enter the loss.

The spatial network reads A/G and the four continuous mismatches in their original threshold and width coordinates. All four local contributions can be recovered from these coordinates by clamping to [0,1]. The unrestricted model predicts a residual from all six inputs. The structured model predicts four input-dependent threshold shifts and sums the changes after clamping. Its saturation limits the effect of moderate shifts on extreme measurements. Each has two hidden layers and a zero-initialized final projection. The unrestricted model's four output coordinates are summed and thus equivalent to one linear output on the shared hidden representation. Controls score the learned local contribution with or without the original spatial median, including a pointwise additive control without training. The aggregated and pointwise readouts share all fitted weights.

## Protocol

Every tenth scan ending in 9 among STU 206 frames 0–349 is reserved for normal diagnostics. Updates draw uniformly with replacement from 1,290,240 fixed normal queries on the other 315 scans. The 35 probe scans contain 143,360 queries and share the driving sequence. Each 16,384-step fit processes 67,108,864 samples, equivalent to 52.01 training passes. The batches contain 4,096 returns; AdamW uses learning rate 0.001 and weight decay 0.0001. Runs at the same seed use the same minibatch stream. Probe MSE is computed across all held-out queries. Feature variance and covariance effective rank use the first 4,096 held-out observations. Head computations use float32, with native precision for the legacy readout.

The original 14-sequence Dev-192 manifest and point ordering are fixed. The 1,000 paired sequence resamples condition on the fitted weights and this exposed development population. No updates or threshold fitting use development labels. Calibration transfer uses alternating strata of the 32 sampled STU 201 scans (2,304,711 eligible points). Operating-point tables use strict empirical FPR ceilings, separate from normal calibration transfer. The historical fine-label exposure prevents an independent semantic-error FPR estimate. No second backbone or reserved evaluation is part of R1.

All candidate result JSON files include full-precision metrics, three cutoffs and ties, operating-point exchanges against original/additive/E+C, cohorts, calibration transfer, optimization traces, costs and peak memory. Checkpoint files under the same local run directories preserve the learned cores. Each result distinguishes the consumer Git revision from the frozen upstream producer at 251444f. Phase I retains the original, linear learned, E+C and affine reconstruction implementations.

## Which observations can identify a correction?

The held-out conditional network with continuous inputs predicted E/C more accurately than the clipped-input fit. Despite that, its gated score detected only 2,125 simultaneous-mismatch unknowns at the strict ceiling, down from 2,404 for additive. The clipped gated score detected 2,183. Two normal-predictable verifiers can respond together on a genuine unfamiliar object. Discounting their predictable component suppressed detections precisely where Phase I found useful accumulation.

The joint teacher student reduced held-out E/C/L MSE from 0.005875/0.001683/0.000252 to 0.000015/0.000005/0.000011. A student that only saw each target's own raw measurement reached 0.000009/0.000003/0.000003. The paired AP interval for joint minus marginal transfer was −0.148 to +0.154 points. This establishes normal-only transfer of the calibrations to small neural heads. The separable teacher provides no target requiring a joint explanation.

For the spatial objective, a matched marginal network uses identical layer shapes and four output shifts. Each shift sees only its own continuous measurement. In the seed-206 fit the joint network achieved lower held-out spatial-correction MSE (0.002115 versus 0.002216), while the marginal network recovered more unknown returns at the strict ceiling. Different score exchanges under the three alarm budgets are reported below. Probe MSE alone cannot select the detector.

The spatial error also varies with physical observation density. On 143,360 held-out normal returns, the seed-206 joint model's MSE ranged from 0.00122 in the densest spacing quartile to 0.00432 in the sparsest (35,840 observations per quartile). Their counts with any active local evidence were 545 and 1,378. The mix of active evidence changes with density, so these numbers alone cannot isolate density as the cause. A matched eight-input model observes log(1 + range in meters) and log(1 + distance in meters to the eighth other return) in addition to the six evidence coordinates. The blind model masks both normalized quality inputs, using the same weights at initialization, model width, training samples and optimizer stream. A donor diagnostic permutes the paired quality measurements within each scan before scoring with the genuine model. This intervention breaks point-to-quality alignment and can create unusual evidence–quality combinations. Both it and the masked refit are needed to interpret the outcome.

All these heads retain the same frozen A/G computation, reference banks, original four reference identities, context, error and shape measurements. The threshold cores consume continuous quantities and express the four output calibrations inside one trainable function. The live adapter still invokes the archival measurement producer, which also calculates its legacy channel outputs. The readout reuses a single host forward pass. Saved parameter counts measure the added core; they cannot establish removal of upstream verifier computation or a cross-host benefit.

On the 35 held-out normal scans, the seed-206 marginal model reduced mean D/E/C/L contributions by 0.067/0.127/0.137/0.114 on observations strictly between zero and one (762/823/428/334 returns). Among originally saturated returns the means fell by 0.013/0.201/0.307/0.668 (1,010/612/152/1 returns). L's single saturated example gives no stable estimate. This learner largely attenuated active responses under normal spatial supervision. At the strict development budget, the marginal head recovered 37 fewer multiple-mismatch unknown returns and 102 more outside that cohort than additive. Its net gain therefore cannot be attributed to learning stronger simultaneous-mismatch responses.

The genuine quality model reduced held-out normal MSE from 0.002131 (blind) to 0.002056. Its AP was 0.397 points below the matched blind fit. The paired interval for genuine minus blind was −0.722 to +0.165. Giving the same fitted model a within-scan donor quality pair increased AP by 0.255 (paired interval +0.017 to +0.439). The genuine values helped predict ordinary normal spatial smoothing, without evidence that their alignment selected better unknown detections. This finding is specific to range, local spacing and this objective.

Increasing the joint core's budget from 16,384 to 65,536 updates produced 268,435,456 sample draws (208.05 equivalent passes). At seed 206, probe MSE rose from 0.002115 to 0.002183 while development AP rose from 48.305 to 48.599. At the larger budget, seeds 206 and 207 recovered 3,805 and 3,825 strict-budget returns, but 7,418 and 7,430 at the 1% ceiling, versus 7,463 for additive. The estimated strict recall improvements versus additive had paired sequence intervals of −0.496 to +2.338 and −0.178 to +2.602 percentage points, recomputing each draw's threshold. The two seeds also differed materially in FPR95. More training changed the practical tradeoff while giving no general improvement across operating points. The 32-unit width is sufficient for these learning and transfer tests; architecture-wide or capacity-ceiling conclusions would require different evidence.

## Dev-192 detection

All three budgets are ordered 0.01%, 0.1% and 1% empirical inlier FPR. Divide the hit counts by 8,450 for recall. Coverage counts use 273 scan-instances. Intervals are paired 95% AP differences in percentage points.

| Readout | AP % | AUROC % | FPR95 % | ΔAP vs additive (95% CI) | Outlier returns | Scan-instances |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 45.6691 | 98.8034 | 5.3612 | [-4.528, -1.376] | 3556 / 5380 / 7462 | 105 / 149 / 220 |
| Additive | 48.2351 | 98.8069 | 5.3561 | Reference | 3783 / 5404 / 7463 | 117 / 158 / 221 |
| E+C | 48.1291 | 98.8099 | 5.3119 | [-0.503, +0.063] | 3769 / 5406 / 7467 | 117 / 158 / 222 |
| Linear learned | 48.1053 | 98.8096 | 5.3530 | [-0.595, +0.100] | 3728 / 5424 / 7470 | 116 / 155 / 221 |
| Conditional, clipped | 47.1305 | 98.8018 | 5.3845 | [-3.264, -0.071] | 3689 / 5424 / 7454 | 106 / 152 / 221 |
| Conditional, clipped, centered | 47.5262 | 98.7999 | 5.3062 | [-2.135, -0.014] | 3708 / 5389 / 7450 | 108 / 153 / 221 |
| Conditional, continuous | 46.4705 | 98.7953 | 5.3697 | [-3.988, -0.433] | 3653 / 5384 / 7442 | 102 / 149 / 218 |
| Conditional, continuous, centered | 46.5604 | 98.7794 | 5.6033 | [-2.895, -0.461] | 3597 / 5316 / 7435 | 109 / 152 / 215 |
| Raw teacher transfer | 48.1457 | 98.8077 | 5.4046 | [-0.311, +0.049] | 3753 / 5413 / 7468 | 116 / 156 / 221 |
| Marginal transfer | 48.1325 | 98.8063 | 5.4060 | [-0.188, -0.060] | 3775 / 5407 / 7463 | 117 / 157 / 221 |
| Marginal transfer, bounded | 48.1386 | 98.8065 | 5.3810 | [-0.179, -0.054] | 3773 / 5405 / 7463 | 117 / 157 / 221 |
| Spatial, unrestricted | 48.4231 | 98.7989 | 5.6957 | [-0.507, +0.577] | 3770 / 5433 / 7451 | 114 / 155 / 216 |
| Spatial, unrestricted, point | 47.8536 | 98.8084 | 5.6485 | [-1.558, +0.182] | 3648 / 5454 / 7454 | 121 / 158 / 217 |
| Spatial, unrestricted, pointwise additive | 47.6017 | 98.8175 | 5.4531 | [-1.199, -0.334] | 3622 / 5442 / 7466 | 122 / 163 / 223 |
| Joint thresholds | 48.3046 | 98.7973 | 5.3865 | [-0.472, +0.319] | 3781 / 5382 / 7429 | 117 / 157 / 216 |
| Joint thresholds, point | 47.7857 | 98.8067 | 5.2698 | [-1.239, -0.097] | 3700 / 5409 / 7448 | 123 / 159 / 219 |
| Marginal thresholds | 48.4633 | 98.8075 | 5.2800 | [-0.506, +0.613] | 3848 / 5399 / 7465 | 117 / 157 / 220 |
| Joint thresholds, 4× | 48.5991 | 98.7892 | 5.6392 | [-0.331, +0.846] | 3805 / 5387 / 7418 | 118 / 158 / 215 |
| Joint thresholds, 4× seed 207 | 48.2375 | 98.7971 | 5.2860 | [-0.647, +0.798] | 3825 / 5352 / 7430 | 116 / 155 / 216 |
| Quality masked | 48.2839 | 98.7978 | 5.3953 | [-0.577, +0.440] | 3773 / 5395 / 7443 | 116 / 155 / 217 |
| Quality observed | 47.8871 | 98.7886 | 5.7309 | [-0.712, +0.041] | 3742 / 5352 / 7432 | 114 / 156 / 216 |
| Quality observed, donor | 48.1423 | 98.7999 | 5.4268 | [-0.440, +0.191] | 3763 / 5394 / 7444 | 117 / 156 / 215 |
| Marginal thresholds, seed 207 | 48.3061 | 98.8040 | 5.3084 | [-0.575, +0.630] | 3834 / 5380 / 7461 | 118 / 157 / 220 |

## Operating-point exchanges

New/lost counts use additive SERVE as the reference at each method’s own strict cutoff. A tie is an inlier exactly at the cutoff and remains outside the alarm set.

| Readout | False alarms | Cutoff ties | New/lost returns at each ceiling | New/lost scan-instances |
| --- | --- | --- | --- | --- |
| Original | 1889 / 18895 / 188962 | 1 / 2 / 1 | 137/364 / 52/76 / 14/15 | 2/14 / 0/9 / 1/2 |
| Additive | 1889 / 18896 / 188962 | 1 / 1 / 1 | 0/0 / 0/0 / 0/0 | 0/0 / 0/0 / 0/0 |
| E+C | 1889 / 18896 / 188956 | 1 / 1 / 14 | 13/27 / 5/3 / 7/3 | 1/1 / 0/0 / 1/0 |
| Linear learned | 1888 / 18896 / 188962 | 2 / 1 / 2 | 35/90 / 36/16 / 10/3 | 1/2 / 0/3 / 1/1 |
| Conditional, clipped | 1889 / 18896 / 188962 | 1 / 2 / 1 | 160/254 / 70/50 / 6/15 | 3/14 / 1/7 / 1/1 |
| Conditional, clipped, centered | 1889 / 18895 / 188958 | 1 / 2 / 5 | 100/175 / 40/55 / 24/37 | 1/10 / 2/7 / 1/1 |
| Conditional, continuous | 1889 / 18896 / 188962 | 1 / 1 / 1 | 213/343 / 122/142 / 25/46 | 2/17 / 2/11 / 1/4 |
| Conditional, continuous, centered | 1889 / 18896 / 188961 | 1 / 1 / 2 | 113/299 / 85/173 / 42/70 | 3/11 / 2/8 / 1/7 |
| Raw teacher transfer | 1889 / 18895 / 188962 | 1 / 2 / 1 | 17/47 / 17/8 / 7/2 | 0/1 / 0/2 / 1/1 |
| Marginal transfer | 1889 / 18896 / 188962 | 1 / 1 / 1 | 10/18 / 7/4 / 1/1 | 0/0 / 0/1 / 0/0 |
| Marginal transfer, bounded | 1889 / 18895 / 188961 | 1 / 3 / 4 | 10/20 / 5/4 / 1/1 | 0/0 / 0/1 / 0/0 |
| Spatial, unrestricted | 1889 / 18896 / 188961 | 1 / 1 / 4 | 50/63 / 64/35 / 33/45 | 0/3 / 2/5 / 0/5 |
| Spatial, unrestricted, point | 1889 / 18896 / 188962 | 1 / 1 / 1 | 122/257 / 163/113 / 69/78 | 6/2 / 6/6 / 3/7 |
| Spatial, unrestricted, pointwise additive | 1888 / 18896 / 188961 | 2 / 1 / 2 | 113/274 / 161/123 / 68/65 | 7/2 / 8/3 / 5/3 |
| Joint thresholds | 1888 / 18896 / 188962 | 2 / 1 / 1 | 54/56 / 44/66 / 37/71 | 2/2 / 1/2 / 0/5 |
| Joint thresholds, point | 1889 / 18896 / 188962 | 1 / 1 / 1 | 137/220 / 155/150 / 68/83 | 7/1 / 5/4 / 3/5 |
| Marginal thresholds | 1889 / 18896 / 188962 | 1 / 4 / 1 | 123/58 / 51/56 / 33/31 | 2/2 / 2/3 / 0/1 |
| Joint thresholds, 4× | 1888 / 18895 / 188962 | 9 / 2 / 1 | 64/42 / 51/68 / 36/81 | 3/2 / 2/2 / 0/6 |
| Joint thresholds, 4× seed 207 | 1889 / 18896 / 188960 | 5 / 2 / 5 | 83/41 / 53/105 / 36/69 | 2/3 / 1/4 / 0/5 |
| Quality masked | 1889 / 18896 / 188962 | 1 / 2 / 1 | 69/79 / 51/60 / 37/57 | 3/4 / 1/4 / 0/4 |
| Quality observed | 1889 / 18896 / 188962 | 1 / 1 / 2 | 38/79 / 38/90 / 34/65 | 1/4 / 1/3 / 0/5 |
| Quality observed, donor | 1889 / 18896 / 188959 | 2 / 1 / 7 | 55/75 / 52/62 / 37/56 | 2/2 / 1/3 / 0/6 |
| Marginal thresholds, seed 207 | 1889 / 18896 / 188959 | 1 / 1 / 7 | 104/53 / 42/66 / 33/35 | 3/2 / 2/3 / 0/1 |

## Cohorts and normal calibration

Multiple means at least two positive E/C/L responses (2,993 unknown returns). Confidence ≥0.9 selects 1,911. A-only, G-only, both and neither use frozen A/G 1% ceilings; denominators are 2,723, 724, 3,828 and 1,175.

| Readout | Multiple hits | High-confidence hits | A-only / G-only / both / neither at 1% | Opposite 201 strata FPR % |
| --- | --- | --- | --- | --- |
| Original | 2079 / 2679 / 2949 | 188 / 396 / 1338 | 2694 / 542 / 3828 / 398 | See Phase I |
| Additive | 2404 / 2748 / 2964 | 206 / 400 / 1336 | 2691 / 539 / 3828 / 405 | 0.617 / 1.363 |
| E+C | 2406 / 2747 / 2964 | 204 / 403 / 1335 | 2692 / 540 / 3828 / 407 | 0.629 / 1.352 |
| Linear learned | 2325 / 2740 / 2963 | 193 / 403 / 1339 | 2694 / 540 / 3828 / 408 | 0.621 / 1.364 |
| Conditional, clipped | 2183 / 2709 / 2952 | 190 / 407 / 1335 | 2692 / 539 / 3828 / 395 | 0.612 / 1.373 |
| Conditional, clipped, centered | 2261 / 2720 / 2950 | 187 / 399 / 1333 | 2701 / 544 / 3828 / 377 | 0.622 / 1.362 |
| Conditional, continuous | 2125 / 2644 / 2938 | 184 / 403 / 1340 | 2702 / 541 / 3828 / 371 | 0.609 / 1.384 |
| Conditional, continuous, centered | 2177 / 2669 / 2940 | 186 / 387 / 1355 | 2701 / 550 / 3828 / 356 | 0.658 / 1.371 |
| Raw teacher transfer | 2372 / 2746 / 2964 | 199 / 401 / 1335 | 2692 / 537 / 3828 / 411 | 0.614 / 1.364 |
| Marginal transfer | 2395 / 2746 / 2964 | 205 / 401 / 1335 | 2692 / 538 / 3828 / 405 | 0.616 / 1.363 |
| Marginal transfer, bounded | 2393 / 2746 / 2964 | 205 / 400 / 1335 | 2692 / 538 / 3828 / 405 | 0.617 / 1.363 |
| Spatial, unrestricted | 2361 / 2734 / 2949 | 196 / 408 / 1346 | 2703 / 545 / 3828 / 375 | 0.613 / 1.384 |
| Spatial, unrestricted, point | 2350 / 2781 / 2964 | 182 / 418 / 1340 | 2699 / 546 / 3828 / 381 | 0.610 / 1.380 |
| Spatial, unrestricted, pointwise additive | 2395 / 2804 / 2985 | 189 / 407 / 1316 | 2681 / 538 / 3828 / 419 | 0.616 / 1.363 |
| Joint thresholds | 2383 / 2740 / 2944 | 196 / 392 / 1335 | 2705 / 540 / 3828 / 356 | 0.634 / 1.363 |
| Joint thresholds, point | 2398 / 2788 / 2967 | 191 / 400 / 1334 | 2702 / 540 / 3828 / 378 | 0.625 / 1.359 |
| Marginal thresholds | 2367 / 2730 / 2956 | 207 / 390 / 1346 | 2703 / 546 / 3828 / 388 | 0.629 / 1.365 |
| Joint thresholds, 4× | 2402 / 2743 / 2946 | 203 / 389 / 1326 | 2705 / 540 / 3828 / 345 | 0.641 / 1.362 |
| Joint thresholds, 4× seed 207 | 2410 / 2731 / 2948 | 206 / 378 / 1329 | 2707 / 541 / 3828 / 354 | 0.639 / 1.355 |
| Quality masked | 2364 / 2740 / 2952 | 193 / 392 / 1340 | 2704 / 542 / 3828 / 369 | 0.635 / 1.361 |
| Quality observed | 2366 / 2735 / 2939 | 201 / 386 / 1348 | 2703 / 548 / 3828 / 353 | 0.656 / 1.349 |
| Quality observed, donor | 2375 / 2739 / 2946 | 204 / 391 / 1343 | 2703 / 547 / 3828 / 366 | 0.658 / 1.354 |
| Marginal thresholds, seed 207 | 2378 / 2735 / 2955 | 205 / 385 / 1344 | 2703 / 546 / 3828 / 384 | 0.638 / 1.362 |

## Measured costs and optimization

Preparation includes reading and verifying fit evidence and initialization checks. Fit time includes diagnostic checkpoints. Development scoring includes data verification and common control readouts. Pooled evaluation includes official metrics and paired resampling. Memory columns give process peak RSS and allocated CUDA memory in MiB; these are full experiment costs. Cached head timings include device transfers. Early runs timed from tensor conversion; later runs also include assembly of the input matrix, so use the live timing comparison for deployment. Probe MSE targets differ across the conditional, teacher-transfer and spatial tasks.

| Fit | Seed | Updates | Parameters | Equivalent passes | Prep / fit / sampled cal / Dev scoring / metrics (s) | RAM / GPU MiB | Cached head ms/scan | Final normal probe MSE | Feature rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Conditional, clipped | 206 | 16384 | 1409 | 52.01 | 1.65 / 14.47 / 4.74 / 46.30 / 36.82 | 4018 / 185 | 1.95 | 0.005322/0.001615/0.000249 | 3.96 |
| Conditional, continuous | 206 | 16384 | 1537 | 52.01 | 1.79 / 14.64 / 5.13 / 50.96 / 38.20 | 4220 / 200 | 2.25 | 0.004779/0.001565/0.000250 | 8.88 |
| Raw teacher transfer | 206 | 16384 | 1537 | 52.01 | 1.78 / 14.56 / 3.98 / 42.12 / 31.36 | 4156 / 200 | 2.35 | 0.000015/0.000005/0.000011 | 4.36 |
| Marginal transfer | 206 | 16384 | 1537 | 52.01 | 1.84 / 15.00 / 7.18 / 55.69 / 49.18 | 4308 / 200 | 11.41 | 0.000009/0.000003/0.000003 | 2.66 |
| Spatial, unrestricted | 206 | 16384 | 1412 | 52.01 | 1.89 / 13.98 / 3.86 / 42.35 / 48.28 | 4403 / 105 | 1.31 | 0.002234 | 6.91 |
| Joint thresholds | 206 | 16384 | 1412 | 52.01 | 1.86 / 14.76 / 3.76 / 40.32 / 46.45 | 4027 / 105 | 1.34 | 0.002115 | 3.87 |
| Marginal thresholds | 206 | 16384 | 1412 | 52.01 | 1.96 / 17.82 / 5.87 / 47.68 / 52.86 | 4124 / 206 | 7.51 | 0.002216 | 1.99 |
| Joint thresholds, 4× | 206 | 65536 | 1412 | 208.05 | 1.83 / 58.02 / 6.15 / 47.59 / 53.70 | 4120 / 105 | 6.97 | 0.002183 | 3.60 |
| Joint thresholds, 4× seed 207 | 207 | 65536 | 1412 | 208.05 | 1.95 / 63.11 / 5.99 / 50.68 / 53.07 | 4111 / 105 | 7.56 | 0.002169 | 7.89 |
| Quality masked | 206 | 16384 | 1476 | 52.01 | 14.51 / 14.77 / 6.88 / 41.66 / 46.77 | 4062 / 116 | 11.20 | 0.002131 | 3.39 |
| Quality observed | 206 | 16384 | 1476 | 52.01 | 13.73 / 15.78 / 9.70 / 56.31 / 61.51 | 4233 / 116 | 11.47 | 0.002056 | 4.37 |
| Marginal thresholds, seed 207 | 207 | 16384 | 1412 | 52.01 | 1.82 / 16.38 / 5.77 / 47.05 / 52.14 | 4132 / 206 | 7.52 | 0.002219 | 2.20 |

## Initialization, deployment and resource verification

Zeroing the final learned projection reproduced every native additive local term and all four clipped channels on all 22,825,494 observed returns from the 192 scans, prior to eligibility filtering. The shared spatial median and A/G addition therefore give the same initialized detector. The complete-score initialization check on a full sampled calibration frame was also elementwise exact. A small real-normal overfit probe reduced spatial and structured MSE from 0.003833 to 0.002507 and 0.002357, with nonzero gradients in the hidden layer.

On development scans 0, 96 and 191, the live additive model and four learned readouts matched the cached final scores and frozen semantic predictions elementwise on all observed returns. The marginal-threshold and quality models also matched the first scan in full native-slot order, including empty slots, through the single-scan prediction path. Warm timings use identical prevoxelized observations, one warm-up and two synchronized repeats in alternating order. The small timing sample gives no consistent end-to-end acceleration.

| Readout | Scan 0, s | Scan 96, s | Scan 191, s |
| --- | ---: | ---: | ---: |
| Additive | 1.783 | 1.480 | 1.655 |
| Teacher transfer | 1.796 | 1.486 | 1.699 |
| Joint thresholds | 1.776 | 1.517 | 1.609 |
| Marginal thresholds | 1.758 | 1.493 | 1.643 |
| Physical quality | 1.794 | 1.452 | 1.686 |

The 12 formal fits used 273.29 seconds of measured optimization and 1,538.66 seconds including shared controls, preparation, scoring and evaluation inside the commands. On the RTX 5080 Laptop GPU the maximum peak allocated by a cached experiment was 206.5 MiB. The maximum cached-run RSS was 4,403 MiB. The host exposed 24 CPU cores, 23 GiB RAM and 16 GiB swap. E had 42,589,458,432 free bytes at preflight. Each formal GPU experiment ran sequentially. Weights and detailed local results remain under assets/runs/. No full-validation or hidden evaluation was run.

## R2 recommendation and boundary

Preserve the learned marginal core, joint core, transfer student, additive and E+C as comparison points. The scalar interface supports nonlinear knowledge transfer and reproducible changes to strict-budget ranking. Its available normal targets favor prediction of ordinary agreement or smoothing. The fitted output heads still inherit all upstream verifier computations; reconstructing a calibration from its raw scalar supplies little evidence for learning cross-modal or template relations.

For R2, test one upstream relationship while reusing the trained readout: can a query-conditioned verifier use the actual retrieved reference identities and neighboring observations to distinguish an unusual but supported surface from an unsupported one? Feed individual reference descriptors, distances, semantic and physical features before clipping. Compare genuine identities and neighborhoods with compatible within-scan donors and a capacity-matched identity-blind learner. Preserve the same spatial support, normal fitting queries, optimization exposure and matched budget comparisons. An improvement attributable to real template interactions should survive the separable learned control and deteriorate when the correct relationship is broken. Track simultaneous mismatches and instance exchanges explicitly. Phase I's retained C advantage provides a positive relationship to test, while the negative reconstruction control demonstrates the risk of predicting a query through its own retrieval. No R2 implementation or evaluation was initiated.
