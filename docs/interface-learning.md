# R4 · A shared semantic and physical interface

## Populations and frozen hosts

The reference implementation is f7373ed. Normal fitting uses 4,096 identified returns per frame on 350 STU 206 scans. Every tenth scan is held out, leaving 1,290,240 training and 143,360 probe queries. Calibration uses the existing 32 time strata of 201. All anomaly comparisons use the same 192 development scans. The R3 teacher has historical upstream exposure to both 206 and 201. The normal probe measures enhancement generalization within this sequence. Independent ID-Wrong FPR remains unavailable.

LitePT supplies 72 native-view decoded features lifted by its original voxel inverse. Its frozen semantic head still uses return details and the lower-ambiguity selection across two views. Every fitting slot is checked against the rich cache. SqueezeSeg supplies 64 decoder channels immediately before its native spatial classifier. It uses the author SemanticKITTI weights, 64 × 2,048 projection, range/XYZ/remission normalization and native nearest-pixel inverse. CRF and kNN postprocessing are off in the checkpoint. Every STU fine label maps to the corresponding original SemanticKITTI known class. SqueezeSeg also retains its native ignore output. The binary detector uses every eligible return, including errors and ignore predictions.

On normal 206/000000 the official file parser and the in-memory host produced elementwise identical projected inputs and inverse-projected classes. All 123,181 returns received outputs, corresponding to 60,687 distinct pixels. The checkpoint clips angles outside [−25°, +3°] to the image boundary, affecting 49,585 returns. Raw remission had median 0.2011, 99th percentile 0.8986 and maximum 1.6226. The parser consumed the original values. Correct semantic predictions numbered 58,147/120,376 on singleton fine labels. This single scan establishes mapping behavior and identifies substantial sensor/host mismatch. [Author network and projection source](https://github.com/PRBonn/lidar-bonnetal/tree/99b827f0228ff0e997473ac8e2cecbaa4af7d7c7/train)

## Learning question

Can a normal-trained module recognize insufficient normal support when its only live inputs are frozen point-aligned features and actual XYZI observations? The two R3 parents provide their effective 512 template keys and their own pointwise normal targets before spatial filtering, A + G + learned local support. Neither anomaly labels nor category errors supply fitting targets. The historical nearest reference ID is an auxiliary normal label. Using the same LitePT teachers for both hosts tests transfer with privileged training information. It does not establish that a new host can acquire those identities without that teacher.

Every reference has a centroid in the new host's standardized coordinates, fitted on the fixed training queries assigned its historical ID. The point adapter maps host features into 64 channels. A shared point MLP processes the center and four nearest other returns with relative XYZ, remission, query height in meters and range. Max pooling preserves permutation invariance over these five tokens. The geometry branch uses raw observations and an exact spatial search independent of the host.

The two queries jointly select four candidate identities using a key inner product and absolute squared appearance distance. A shared nonlinear compatibility function sees each query's product with and difference from that candidate, and its absolute distance. The final MLP sees separate semantic and physical queries, the attention-weighted and unweighted compatibility and the smallest candidate distance. Joint optimization uses MSE on the normal teacher score plus 0.1 times cross-entropy on the observed nearest identity. Transfer-only removes the auxiliary supervision. This mechanism generalizes the R3 two-query design to a learned shortlist. The rich teacher cache is used only for supervision, historical controls and cohort analysis.

The independent score averages the two separately trained modality predictors. The blind control uses rank keys for verification while retaining selected distances. The unguided control uses rank keys and erases candidate distances before readout, keeping the same MLP capacity and auxiliary training. Fixed keys isolate updating inherited descriptor coordinates within this family. Donor interventions replace the recipient's four candidate IDs or its entire raw patch within scan, native predicted class and range band. They preserve recipients, fit and decision rule. Sampled 201 thresholds are established separately for each score. Direct negative maximum compatibility uses the same jointly trained selector. Its objective is identification of the nearest normal template.

The LitePT host-specific appearance control consumes the cached normalized 48-channel historical appearance embedding in place of decoded features, with identical physical observations. The two transitional replacements each refit one historical marginal from its corresponding modality and retain the other marginal and the original R3 local verification. These historical comparisons still execute or replay legacy computations. The common-core scorer runs directly on a scan.

The initial 4,096-update fits use 1,024 queries per update and approximately 3.25 passes. On the LitePT normal probe, auxiliary identity supervision improved rank-one agreement from 3.09% to 53.84% while teacher MSE changed from 0.0978 to 0.0989. Before reading any development results, we specified a longer matched comparison. One control trains the original joint core for 8,192 steps. Two alternatives use separate normal appearance and geometry radii. Each radius uses a 5%-shrunken within-identity correlation matrix in its own coordinates. The geometry radius describes absolute local offsets, query height, remission and range. Both alternatives rank shared identities using the mean radius and learned queries. The latent readout supplies this radius only through the MLP. The explicit readout also adds the smallest shortlisted mean radius with a positive learned coefficient. The second seed repeats the explicit readout. Untrained marginal and shared-identity radius scores use exactly the same normal statistics.

The first completed LitePT comparison found a 6.68 AP advantage for the unguided control over the joint model at seed 206. The joint model also varied by 7.76 AP between seeds. To resolve whether the guidance contrast repeats, fit the missing unguided control at seed 207 on each host and repeat the genuine versus donor interventions at this seed. Test one source of the gap to R3 by applying the archived same-class spatial median to the whole standalone score using each host's own native predictions. This is a diagnostic postprocessing comparison. It differs from R3, where the spatial operator acts only on the local term. Hold all other hyperparameters fixed and stop after this confirmation.

## Fixed Dev-192 detection

All rows use 18,904,679 eligible returns, including 8,450 positives from 14 sequences. Each host column reports AP / AUROC / FPR95 in percent. The last column gives strict-budget recovered returns and nonzero scan-instances, LitePT then SqueezeSeg. Each row uses at most 1,889 false alarms. The ledger distinguishes training and evaluation revisions.

| Model or score | LitePT | SqueezeSeg | Strict returns / instances |
| --- | ---: | ---: | ---: |
| Native MSP | 0.404 / 87.669 / 37.569 | 0.035 / 35.910 / 93.725 | 36 / 23 · 7 / 2 |
| Native energy | 1.182 / 94.865 / 21.387 | 0.158 / 52.788 / 92.050 | 59 / 15 · 9 / 4 |
| Standardized appearance radius | 0.092 / 75.831 / 56.127 | 0.051 / 53.319 / 94.133 | 0 / 0 · 0 / 0 |
| Whitened appearance radius | 0.178 / 85.408 / 37.512 | 0.082 / 65.914 / 82.492 | 0 / 0 · 0 / 0 |
| Whitened physical radius | 0.055 / 59.891 / 81.035 | 0.055 / 59.891 / 81.035 | 0 / 0 · 0 / 0 |
| Shared-ID mean radius | 0.206 / 86.201 / 35.905 | 0.082 / 66.748 / 79.828 | 0 / 0 · 0 / 0 |
| Negative maximum ranking logit | 0.164 / 81.905 / 55.245 | 0.072 / 66.239 / 79.802 | 0 / 0 · 0 / 0 |
| Appearance only | 22.463 / 98.343 / 8.719 | 0.183 / 85.711 / 35.971 | 1451 / 104 · 8 / 4 |
| Geometry only | 0.242 / 88.590 / 32.962 | 0.322 / 91.060 / 27.039 | 0 / 0 · 0 / 0 |
| Independent average | 9.977 / 98.659 / 7.067 | 0.264 / 90.849 / 20.640 | 39 / 14 · 0 / 0 |
| Joint 206 | 29.532 / 98.573 / 7.191 | 0.267 / 88.944 / 29.677 | 2191 / 83 · 10 / 5 |
| Joint 207 | 37.294 / 98.553 / 7.484 | 0.261 / 89.690 / 28.054 | 2954 / 119 · 1 / 1 |
| Joint 206, donor IDs | 26.614 / 98.640 / 6.694 | 0.243 / 86.799 / 34.291 | 1965 / 95 · 8 / 5 |
| Joint 206, donor raw patch | 23.850 / 98.521 / 7.062 | 0.157 / 82.084 / 48.294 | 1677 / 96 · 4 / 3 |
| Fixed keys | 31.134 / 98.569 / 7.139 | 0.242 / 88.643 / 29.821 | 2216 / 82 · 10 / 6 |
| Rank keys with distance | 33.563 / 98.544 / 7.534 | 0.267 / 89.137 / 28.832 | 2330 / 98 · 11 / 6 |
| Unguided | 36.216 / 98.547 / 7.698 | 0.250 / 88.791 / 29.509 | 2480 / 107 · 9 / 6 |
| Teacher score only | 34.939 / 98.556 / 7.596 | 0.225 / 88.142 / 31.119 | 2615 / 91 · 1 / 1 |
| Longer joint | 32.203 / 98.618 / 6.758 | 0.283 / 89.660 / 28.196 | 2390 / 82 · 3 / 2 |
| Two radii in MLP | 32.945 / 98.617 / 6.995 | 0.251 / 88.702 / 30.774 | 2408 / 82 · 5 / 3 |
| Explicit absolute support 206 | 27.723 / 98.716 / 5.803 | 0.280 / 89.519 / 29.263 | 1936 / 74 · 5 / 2 |
| Explicit absolute support 207 | 28.576 / 98.523 / 6.193 | 0.279 / 89.706 / 30.452 | 1998 / 83 · 1 / 1 |
| Host-specific appearance | 33.145 / 98.260 / 10.110 | — | 2233 / 105 · — |
| Replace R3 appearance marginal | 46.122 / 98.555 / 6.980 | — | 2909 / 130 · — |
| Replace R3 geometry marginal | 47.434 / 98.561 / 7.748 | — | 3568 / 119 · — |

### Operating points and calibration

Each operating-point cell reports detected unknown returns / hit scan-instances. The denominators are 8,450 and 273. Calibration reports the sampled 201 higher q99, opposite-stratum FPRs in percent, and false alarms / detections when transferring the sampled threshold to Dev-192. All cutoffs use strict exceedance.

| Host and readout | 0.01% FPR | 0.1% FPR | 1% FPR | q99 | Opposite FPRs | Dev alarms / hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lite additive | 3783 / 117 | 5404 / 158 | 7463 / 221 | 3.3997 | 0.617 / 1.363 | 99,112 / 6,993 |
| lite r3-206 | 3878 / 121 | 5415 / 159 | 7476 / 220 | 3.3387 | 0.626 / 1.365 | 98,378 / 6,974 |
| lite r3-207 | 3863 / 120 | 5411 / 159 | 7464 / 220 | 3.3189 | 0.651 / 1.358 | 100,642 / 6,980 |
| lite joint-206 | 2191 / 83 | 4211 / 158 | 7064 / 232 | 3.6147 | 0.942 / 1.052 | 150,792 / 6,863 |
| lite joint-207 | 2954 / 119 | 4702 / 170 | 7042 / 231 | 3.5659 | 0.859 / 1.163 | 177,859 / 7,004 |
| lite unguided-206 | 2480 / 107 | 5104 / 170 | 7131 / 232 | 3.4347 | 0.898 / 1.096 | 198,784 / 7,164 |
| lite absolute-206 | 1936 / 74 | 4612 / 160 | 7281 / 241 | 3.4930 | 0.906 / 1.101 | 159,657 / 7,161 |
| lite absolute-207 | 1998 / 83 | 4162 / 159 | 7090 / 235 | 3.7233 | 0.939 / 1.063 | 166,633 / 6,994 |
| squeeze joint-206 | 10 / 5 | 113 / 22 | 736 / 57 | 2.4051 | 1.079 / 0.919 | 249,426 / 920 |
| squeeze joint-207 | 1 / 1 | 56 / 20 | 598 / 71 | 2.2992 | 1.062 / 0.942 | 198,489 / 627 |
| squeeze unguided-206 | 9 / 6 | 88 / 22 | 705 / 59 | 2.3630 | 1.097 / 0.907 | 254,298 / 884 |
| squeeze absolute-206 | 5 / 2 | 98 / 19 | 734 / 76 | 2.4719 | 1.053 / 0.948 | 168,214 / 676 |
| squeeze absolute-207 | 1 / 1 | 76 / 17 | 690 / 94 | 2.4630 | 1.025 / 0.976 | 161,451 / 602 |

### Which returns change?

Historical A-only / G-only / both / neither cohorts use each frozen SERVE marginal's 1% ceiling. The host-specific cohorts use separately trained modality alarms at 0.01%. Counts are strict-budget detections. Simultaneous mismatch means at least two positive legacy E/C/L values.

| Host and seed | Legacy A / G / both / neither | Host appearance / geometry / both / neither | Native confidence ≥0.9 | Simultaneous mismatch |
| --- | ---: | ---: | ---: | ---: |
| lite available | 2723 / 724 / 3828 / 1175 | 1451 / 0 / 0 / 6999 | 1911 | 2993 |
| lite joint-206 | 669 / 34 / 1483 / 5 | 1172 / 0 / 0 / 1019 | 197 | 1079 |
| lite joint-207 | 943 / 68 / 1921 / 22 | 1176 / 0 / 0 / 1778 | 286 | 1518 |
| lite unguided-206 | 731 / 41 / 1701 / 7 | 1173 / 0 / 0 / 1307 | 233 | 1123 |
| squeeze available | 2723 / 724 / 3828 / 1175 | 8 / 0 / 0 / 8442 | 3453 | 2993 |
| squeeze joint-206 | 5 / 0 / 5 / 0 | 0 / 0 / 0 / 10 | 3 | 3 |
| squeeze joint-207 | 0 / 0 / 1 / 0 | 0 / 0 / 0 / 1 | 0 | 0 |
| squeeze unguided-206 | 4 / 1 / 4 / 0 | 0 / 0 / 0 / 9 | 1 | 0 |

| Host, joint 206 versus comparator | Strict new / lost returns | New / lost instances | Paired AP difference [95% interval] |
| --- | ---: | ---: | ---: |
| lite vs r3-206 | 672 / 2359 | 9 / 47 | -20.45 [-34.75, -11.55] |
| lite vs additive | 708 / 2300 | 12 / 46 | -18.70 [-32.03, -10.46] |
| lite vs msp | 2177 / 22 | 68 / 8 | +29.13 [+11.77, +43.17] |
| lite vs independent | 2156 / 4 | 70 / 1 | +19.55 [+7.74, +26.27] |
| lite vs donor | 420 / 194 | 1 / 13 | +2.92 [+1.32, +3.72] |
| squeeze vs r3-206 | 4 / 3872 | 0 / 116 | -49.72 [-59.01, -32.94] |
| squeeze vs additive | 4 / 3777 | 0 / 112 | -47.97 [-58.11, -29.77] |
| squeeze vs msp | 10 / 7 | 4 / 1 | +0.23 [+0.08, +0.58] |
| squeeze vs independent | 10 / 0 | 5 / 0 | +0.00 [-0.03, +0.12] |
| squeeze vs donor | 3 / 1 | 1 / 1 | +0.02 [+0.02, +0.03] |

## Interpretation across hosts

On LitePT, joint seed 206 added 7.07 AP over appearance alone (paired 95% sequence interval +2.45 to +10.84). A compatible donor patch reduced AP by 5.68 (+2.00 to +7.63 genuine minus donor), and donor IDs reduced it by 2.92 (+1.32 to +3.72). With its own genuine patch the joint fit hit 1,019 strict positives missed by both separate modality alarms. Geometry alone hit none at this ceiling. These comparisons support use of geometry conditional on appearance. They leave open which raw patch attributes matter, including range, height and remission. Treating the joint gain alone as proof of two independent detectors recovering distinct obstacles would overstate the evidence.

On SqueezeSeg, joint seed 206 improved by 0.084 AP over appearance (+0.022 to +0.239), while its contrast to geometry alone was −0.054 (−0.155 to +0.175). Its strict recovery was 10 unknown returns in five instances; seed 207 hit one return in one instance. The shared core improved AP over native MSP on both hosts, but its improvement over the independently trained average was 19.56 points on LitePT and approximately zero on SqueezeSeg. The paired difference between these effects was 19.55 (+7.76 to +26.19) using identical sequence draws. A new host can fit the interface, and genuine relationships affect scores on both, but useful strict-budget detection did not transfer.

The projector assigned 22,825,494 observed development returns to 11,800,979 distinct scan-pixels in total. Of those returns, 8,923,776 were outside the native vertical field, and none received the native ignore prediction. All 8,450 eligible positives were within the angular field. Of these, 1,682 shared a pixel whose retained depth belonged to another return. Four of seed 206's ten strict hits were in this group. Projection coverage therefore matters, but direct clipping of positives cannot explain the cross-host gap. Other possible explanations include native semantics, the teacher's host-specific identity vocabulary, receptive field, projection-induced mixing and LitePT's prior STU adaptation. This experiment changes these factors together.

The normal objective and deployment criterion also separate. Extending joint training improved nearest-ID accuracy from 53.84% to 59.44% on LitePT and 16.59% to 19.09% on SqueezeSeg. Learned score transfer on the second host remained substantially less accurate (extended probe MSE 0.3466 versus 0.0931). Explicit positive support relative to latent support changed AP by −5.22 on LitePT (−6.99 to −1.66) and +0.029 on SqueezeSeg (+0.010 to +0.053). Negative maximum ranking compatibility performed poorly on both. The shared mechanism can distinguish normal identities without producing an effective absolute anomaly score from the largest identity logit.

Replacing only R3's G on LitePT reduced AP by 2.55 (−4.59 to −1.51) and lost 436 strict hits while gaining 126. Replacing only A reduced AP by 3.86 (−5.65 to +1.45) and lost 1,210 strict hits while gaining 241. The latter reached 130 instances versus 121 for R3 despite losing 969 net returns. Fitting the numerical value of a normal marginal does not recover its ordering on unknowns. The 48-channel historical appearance control reached 33.15 AP with the new geometry; using the 72-channel native decoder reached 29.53 under the same training budget. These results keep both retained R3 parents and fixed-key controls scientifically relevant.

## Runtime and dependencies

Both host-native paths supply complete original-slot scores. Direct file inference for the joint and explicit-support checkpoints agreed elementwise with the evaluation path at development indices 0, 96 and 191 on both hosts, including zeros at empty slots. The original LitePT classes matched the retained semantic cache for all evaluated returns. The shared scorer needs a host adapter, a four-neighbor XYZ search, a trainable raw-point MLP, learned template keys, an appearance centroid table, four selected identities and a learned readout. Its live path omits the legacy appearance, geometry and joint nearest-bank searches, enc0 and enc1–3 geometry taps, orbit correction, E/C/L networks and A/G/D/E/C/L score construction. The 512-way learned selection remains a dense search. Explicit-support fits additionally use fitted modality transforms and centroids. Final thresholding still needs normal calibration. Teacher targets and historical IDs remain fitting dependencies.

LitePT still runs both semantic views to preserve the deployed class. Its anomaly adapter uses the first view's decoder features. The native semantic head still computes its return-detail embedding. SqueezeSeg runs one range-image forward and inverse projects both logits and pre-classifier features. It has no LitePT weight dependency at inference. Both transfer learners used privileged LitePT information during fitting. The original spatial median is absent from the standalone pointwise scores in the first comparison.

On 192 development scans, synchronized median runtime for the native host plus raw patch extraction and one joint readout was 0.381 s/scan for LitePT (10th–90th percentile 0.356–0.591 s) and 0.119 s/scan for SqueezeSeg (0.113–0.126 s). Timings start with an in-memory XYZI array and include both LitePT semantic views. R3's earlier measurements used three prevoxelized scans and a different timing boundary. These measurements do not identify a matched speedup over R3. The entire first comparison took 611 s / 463 s, including pooled metrics and bootstraps. Peak RSS was 6.77 / 6.37 GiB, and peak CUDA allocations were 1.27 / 0.68 GB. The new 350-shard fit cache occupies 979,371,751 bytes including its normal projection probe. No persistent development feature cache was needed.

The full measurements, operating cutoffs, tie counts, sequence intervals, per-identity exchanges and calibration transfer are in the two local result files and sequence-draw archives under `assets/runs/r4-lite` and `assets/runs/r4-squeeze`. The checked-in ledger retains scalar detection results, commands, revisions and checkpoint identities.
