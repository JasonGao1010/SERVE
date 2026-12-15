# ATGFormer experiments

## What is inherited at zero updates?

**Keep the initializer.** The [deployed model at eb7fb31](https://github.com/JasonGao1010/SERVE/blob/eb7fb31/train.py) reads a 3,438,051-byte checkpoint plus the frozen STU-adapted host. The conversion copies 47 sensor tensors, checks all host weights, reverses joint whitening to recover the paired rows and sets the learned query weights. The initial network has 139,986 parameters including 1,890 for spatial relations. The extension outputs start at zero. The reference fitting code, inactive objectives, training examples and previous anomaly scores are absent from inference.

The raw path revoxelized both views, ran the encoder, computed all support queries, evaluated the two new directional forecasts and used the expected order statistics. Neither a stored reference vector nor an alternate detector supplied any point's score. The original prediction files were read only by the comparator. Detailed results are in `assets/runs/atg/parity.json`.

| Comparison against the recovered detector | Population | Differences |
| --- | ---: | ---: |
| Exported float32 bit patterns in native order | 257,556,480 slots, 1,965 scans | 0 |
| Scores on actual returns | 233,568,926 returns | 0 |
| Alerts above 3.386042833328247 | 2,782,873 alerts before the evaluation mask | 0 |
| Raw and calibrated measurements on Dev-192 | 22,825,494 actual returns | 0 |
| Four ordered joint reference IDs per Dev return | 91,301,976 IDs | 0 |
| Change in opposite-set log mass before learning | Both directions on every Dev return | 0 |

All point scores being identical implies identical threshold ties and the [same pooled validation result](serve.md#full-validation-replay), including 50.512385% AP. This establishes numerical inheritance. A performance gain requires a comparison after learning. The 2,782,873 pre-mask alerts above are distinct from true and false positives on eligible labeled returns.

The audit took 4,187.7 s in the loop and peaked at 1.84 GB of allocated GPU memory. This includes comparisons, writing the additive control and caching 192 scans. The 3,598.7 s reference pass performed less work. The ratio of wall times cannot measure the cost of the learned attention alone.

### Independent submission comparison

The original exporter checked the historical model digest `64e0d3a9…` and recorded nine significant digits per float32 score. We verified the original ZIP and acquisition manifest against the retained checksums. On the middle scan of every one of the 51 test sequences, the converted model matched **all 6,684,672 exported bit patterns**, including 6,189,454 actual returns. The comparison loop took 127.5 s. The local record in `assets/runs/atg/submission.json` contains the selected file names and discrepancy counts. These 51 scans are a sample of the original submission. No hidden labels or performance measures were queried, and no fitted candidate used these scans.

### Spatial arithmetic

The probability-weighted median and maximum matched exhaustive averaging over all 256 neighbor masks on an arithmetic fixture to maximum absolute error 4.45×10⁻¹⁶. At the two deterministic initial masks, appearance, interaction and final scores agreed exactly with the stored measurements on all 125,458 actual points in 125/000003. The full raw-path comparison above followed. Only the real runs count as detection evidence.

## Normal observations and calibration

Collection took 612.3 s including startup, with a peak of 1.67 GB of allocated GPU memory. The 392 training frames supplied 802,816 centers. Separate sampling supplied 100,352 diagnostic, 123,641 selection and 65,536 normal transfer centers. All subsequent forecasts use the same extracted observations.

**Failed calibration check before training.** The first check recovered all E and C quantiles but disagreed on three of four L quantiles by up to 4.96×10⁻⁷. The original local-shape fitter built posterior weights separately on each frame. Its scene and regression fitters processed all 17,953 rows together. Applying the 8,192-row deployment layout to all three predictions changed 7,733 individual L values relative to framewise evaluation, with maximum difference 1.91×10⁻⁶. Restoring the original calibration layouts reproduced all 12 quantiles exactly. The deployment computation and validation predictions were unaffected. We retained exact comparisons, used the corresponding historical layout for both learned arms and kept all optimizer steps downstream of the check.

### Is the pairing informative even within one known class?

We compared the fraction of overlapping top-four identities from the appearance and geometry parts of the same 512-entry memory. The comparator uses every different return with matching scan, predicted class, range band and mapped class. Singleton strata contribute to neither side. The computation agreed with exhaustive enumeration on a small arithmetic example. These percentages are measured on real normal returns.

| Sample | Eligible | Same point | Different point | Difference (pp) | No common row on the same point |
| --- | ---: | ---: | ---: | ---: | ---: |
| STU 206 diagnostic | 99,157 | 22.31% | 9.65% | +12.66 | 39.37% |
| STU 201 selection | 122,429 | 15.08% | 10.39% | +4.69 | 57.45% |
| CUDAL 34 transfer | 64,910 | 13.51% | 9.78% | +3.73 | 59.20% |

Without the true category restriction, the corresponding gaps were 13.03, 5.09 and 4.27 pp. With the restriction, exact top-one agreement occurred on only 14.14%, 8.15% and 6.90% respectively. The entire joint set was disjoint from the union of the two marginal sets on 0.71%, 1.12% and 1.09% of all sampled points respectively. A link beyond coarse category and range can coexist with frequent disagreement on normal returns. These comparisons cannot isolate the effect of the common encoder or establish a specific learned representation. Local record in `assets/runs/atg/associations.json`.

## Experiments 1 and 2 on real normals

Both networks were trained at [34b1f20](https://github.com/JasonGao1010/SERVE/blob/34b1f20/train.py). Each selected update 8,192 from the prespecified four choices on 201 normal data. The directional objectives and the region objectives had separate optimizers and did not use validation results.

| Update | Seven-term forecast loss | Region Brier score | Single-edge control Brier |
| ---: | ---: | ---: | ---: |
| 0 | 23.51861 | 0.023103 | 0.023103 |
| 1,024 | 22.19507 | 0.010717 | 0.010906 |
| 4,096 | 21.77260 | 0.010318 | 0.010574 |
| 8,192 | 21.75904 | 0.010298 | 0.010642 |

The zero-step forecast here already has marginal identity frequencies from the 392 normal training frames. It still has zero directional change. The historical initializer before that step had a seven-term loss of 24.80888 on 201. The training loop and controls took 44.8 s for the forecasts and 23.2 s for regions, with peak allocations of 2.29 GB and 1.78 GB respectively. End-to-end command times were 53.0 and 28.9 s. Local records in `assets/runs/atg/paired/{normal,strata}.json` and `assets/runs/atg/regions/normal.json`.

### Do the observed counterparts help?

Values are paired changes in log loss in nats. Negative means better. “Identity” averages four separate target log probabilities. “Set” measures the probability of their union. Both tests held the target identities fixed. The control trained its own query against a common rearrangement of the visible keys, with every context logit shared. Masking the withheld center block after fitting left the four corresponding loss vectors exactly unchanged. Masking the visible block changed the predictions.

| Sample and direction | Identity vs context | Set vs context | Identity vs permuted | Set vs permuted |
| --- | ---: | ---: | ---: | ---: |
| STU 206 G → A | −0.0389 | −0.0646 | −0.0369 | −0.0574 |
| STU 206 A → G | −0.1164 | −0.1674 | −0.0925 | −0.1242 |
| STU 201 G → A | −0.0277 | −0.0608 | −0.0392 | −0.0665 |
| STU 201 A → G | −0.0979 | −0.1698 | −0.0999 | −0.1504 |
| CUDAL 34 G → A | +0.0030 | −0.0404 | −0.0003 | −0.0339 |
| CUDAL 34 A → G | −0.0750 | −0.1590 | −0.0656 | −0.1324 |

The 95% paired four-frame block intervals for the set differences versus permuted keys were [−0.0752, −0.0586] and [−0.1744, −0.1305] on 201, and [−0.0401, −0.0281] and [−0.1497, −0.1155] on 34, in table order. On 34 the G → A identity differences included zero for both controls. Each sample is a single drive. The diagnostics share a drive with the fitting data, and the selection data chose the training step. These observations establish predictive information in this setting, with weak evidence for transfer of one of the identity objectives.

Replacing the visible feature by a real donor from the same frame, range band and predicted category raised G → A and A → G identity losses by 0.0261 and 0.1602 on 201. For the rearranged control these costs were only 0.0013 and 0.0180. The encoder may expose correlated signals, so the observed dependence has several explanations. No mismatched input was a training example or an anomaly target.

### Which computations changed?

On 201 the mean squared center error fell from 0.2111 to 0.1665. Joint-set log loss fell from 2.1557 to 2.0440 and local shape loss from 1.7899 to 1.7760. After fitting, removing the face message raised the three values to 0.2614, 2.7894 and 1.8644. Removing the learned memory projections instead gave 1.4097, 2.1099 and 1.7751. The large center error reflects co-adaptation with the fitted regression. A post-fit deletion cannot quantify the advantage over a fully retrained model without those rows. Local shape likelihood changed very little with the row projections.

### Who gets high evidence on normal points?

| Sample | Rows | At least one E/C/L active before → after | U active | Additional U only |
| --- | ---: | ---: | ---: | ---: |
| STU 201 all | 123,641 | 2.40% → 2.27% | 0.80% | 0.72% |
| Correct closed-set prediction | 109,133 | 1.88% → 1.83% | 0.50% | 0.46% |
| Wrong known category | 14,508 | 6.29% → 5.60% | 3.08% | 2.67% |
| Thing categories | 2,410 | 13.94% → 13.90% | 8.22% | 7.68% |
| Known boundary | 4,511 | 5.74% → 5.08% | 2.73% | 2.46% |
| At most two neighbors within 1 m | 824 | 14.32% → 5.46% | 0.61% | 0.36% |
| No face at either scale | 26 | 42.31% → 42.31% | 0% | 0% |
| CUDAL 34 all | 65,536 | 3.31% → 3.31% | 0.91% | 0.79% |

These groups overlap. All entries precede spatial pooling and the final threshold. In the 201 thing categories the A → G set and identity losses were **worse** than context by 0.0686 and 0.2932. G → A improved by 0.1652 and 0.0895. U was active on 198 of these 2,410 points, of which 185 had no other active E/C/L term. Only 3,201 diagnostic points and 747 transfer points were things. On CUDAL 34 the L term was active on 22.76% of the thing sample, including points with other active branches. The local table was fitted on STU. Aggregate gains do not imply that both directions or the historical table are reliable for every normal observation.

### Which neighbors does attention include?

The model saw 6,365,231 determined directed pairs, 72,290 of which crossed a labeled region. The two outputs predict the same target starting from different masks. They converge to almost the same estimate.

| Sample | Valid pairs | Prior Brier | Single-edge Brier | Attention Brier | Across regions, A / M | Within region, A / M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STU 206 diagnostic | 795,754 | 0.018570 | 0.009300 | 0.009017 | .796 / .795 | .990 / .990 |
| STU 201 selection | 967,021 | 0.023103 | 0.010642 | 0.010298 | .834 / .834 | .988 / .988 |
| CUDAL 34 transfer | 517,137 | 0.032449 | 0.011896 | 0.011544 | .865 / .867 | .984 / .985 |

On 201 the original A and M masks retained 1.000 and 0.694 of cross-region neighbors and 1.000 and 0.974 of within-region neighbors. Attention suppresses some foreign returns in A but admits more of them in M. The high overall probability of belonging to the same region is credible given the observed prevalence. A lower Brier score can therefore coexist with weaker boundary isolation. On 34 the same tradeoff appears. Most of the improvement over the hard priors is also available from a single pair.

## Detection controls for experiments 1 and 2

On 32 full held-out normal STU scans, the original threshold was recovered exactly. Each readout used its own strict exceedance of the 99th percentile on 2,304,711 normal returns. CUDAL used those STU thresholds unchanged. The 32 CUDAL scans contained 2,828,996 mapped normals from 13 represented categories, with 741,190 closed-set classification errors. All of them count as negatives. Dev results below use 14 validation drives and are exposed. AP and FPR95 are in percent.

| Readout | Threshold | CUDAL alarms | CUDAL FPR | CUDAL macro FPR | Dev AP | Dev FPR95 | Strict hits / instances | Dev normal cutoff TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 3.38604 | 1,160 | 0.04100% | 0.4619% | 45.6691 | 5.3612 | 3,556 / 105 | 6,982 / 97,695 |
| additive | 3.39970 | 1,363 | 0.04818% | 0.4810% | 48.2351 | 5.3561 | 3,783 / 117 | 6,993 / 99,112 |
| context-max | 3.39426 | 1,225 | 0.04330% | 0.2987% | 47.3671 | 5.3140 | 3,573 / 105 | 6,960 / 94,121 |
| paired-max | 3.50334 | 1,359 | 0.04804% | 0.2757% | 46.1624 | 5.5619 | 3,475 / 101 | 6,859 / 89,605 |
| context | 3.41131 | 1,393 | 0.04924% | 0.3169% | 49.6953 | 5.3307 | 3,760 / 114 | 6,963 / 94,825 |
| permuted | 3.44928 | 1,593 | 0.05631% | 0.5003% | 48.7414 | 5.4460 | 3,681 / 114 | 6,952 / 100,543 |
| paired | 3.51715 | 1,538 | 0.05437% | 0.2913% | 48.6228 | 5.5787 | 3,719 / 114 | 6,883 / 90,651 |
| fixed-region | 3.38901 | 1,317 | 0.04655% | 0.5104% | 48.2784 | 5.2916 | 3,763 / 112 | 7,009 / 97,903 |
| appearance-region | 3.51565 | 1,557 | 0.05504% | 0.2941% | 48.4973 | 5.4627 | 3,716 / 114 | 6,880 / 90,272 |
| joint-region | 3.50552 | 1,469 | 0.05193% | 0.3149% | 49.0389 | 5.6146 | 3,709 / 109 | 6,879 / 90,081 |
| individual | 3.50875 | 1,481 | 0.05235% | 0.3167% | 48.9096 | 5.4333 | 3,710 / 110 | 6,874 / 89,412 |
| regions | 3.50594 | 1,480 | 0.05232% | 0.3160% | 48.9640 | 5.4180 | 3,702 / 110 | 6,872 / 89,400 |

Here “context” keeps the fitted E/C/L predictors without U, “paired” includes U, and “max” retains the original competition. “Fixed-region” evaluates learned membership on the fixed additive sensor scores. “Appearance-region” and “joint-region” intervene on each propagation path separately for the paired detector. “Individual” uses the same edge stream without input from its neighboring edges. “Regions” uses all learned memberships.

- **Composition.** The fixed sum gained 2.566 AP points over the paper [1.376, 4.528], and exchanged 364 gains for 137 losses on strict points. It recovered 14 additional scan-instances and lost two. This is a strong non-learned control.
- **Learning the scene.** With the original competition the fitted context gained 1.698 AP points [0.377, 4.247] over the paper, while strict object count stayed at 105 with four gains and four losses. Under addition the gain versus the fixed sum was 1.460 [−0.318, 4.479]. It exchanged 166 strict gains for 189 losses and three extra objects for six lost. The identity of the readout matters to the inferred gain.
- **Directional comparison.** Adding U to the same learned sum cost 1.073 AP points [−1.964, −0.463] with 78 strict gains and 119 losses. With competition it cost 1.205 [−2.313, −0.596]. The aligned minus rearranged detection change was −0.119 [−0.757, 0.955]. The gain on the normal correspondence task does not establish a new detection ability. The unmodified paired model still improved 2.954 AP points over the paper [1.108, 6.619].
- **Learning the neighborhood.** Region attention added 0.341 AP points over the paired detector [0.041, 0.877], gaining one strict object and losing five. Its gain over the single-edge control was only 0.054 [−0.002, 0.106]. Relative to the fixed sum, the full region model gained 0.729 [−1.105, 3.941] with two additional objects and nine lost. The strict instance recall interval for that change was [−5.29, −0.52] pp. Its 3.295 AP gain over the paper [1.480, 7.098] includes both composition and learned components. Of the original 829 confident unknowns, 46 were strict hits in each learned primary, compared with 43 in the paper.
- **Normal transfer.** Against 1,160 CUDAL alarms for the paper detector, the paired and region detectors raised 1,538 and 1,480. Vegetation alone accounts for 830, 1,068 and 1,038 respectively. The lower macro false-alarm rates are sensitive to the 265-point other-vehicle category, with 14, eight and nine alarms. On wrong known predictions, alarm rates were 0.1469%, 0.1870% and 0.1803% respectively. The initial analysis offers no general transfer gain.

The comparison took 440.6 s including normal calibration, transfer and 12 readouts. Each initial and fixed-sum score agreed with the native exports on every development return. One additional test initially built a checkpoint inside a PyTorch inference context. With the same inputs and tensors that changed the face message and 1,126 region scores in 125/000003, maximum score difference 5.72×10⁻⁶. The original evaluation and production entry points had constructed weights outside that context. The loader now creates ordinary parameters even when called during inference. Both construction paths recovered all 125,458 actual scores for each tested reduction and the saved primary predictions. Checks against the live full files follow separately.

Local records in `assets/runs/atg/paired/{calibration,transfer,dev}.json`. The summary intervals are 1,000 paired drive resamples, without multiplicity correction. Development AP did not choose the trained checkpoints or final thresholds.

## Full validation of the first two experiments

The [native implementation at 0a9622d](https://github.com/JasonGao1010/SERVE/blob/0a9622d/train.py) and the official evaluator used 1,960 eligible scans across 19 drives. The population includes 193,792,470 inliers, 87,499 unknown returns and 2,992 nonzero scan-instance identities. The columns labelled by a percentage use strict inlier ceilings. AP, AUROC and FPR95 are percentages. The last column uses separate thresholds determined on the same STU 201 normal scans. The context controls were specified after development analysis, before the full pass.

| Model | AP | AUROC | FPR95 | 0.01% hits / objects | 0.1% | 1% | Normal cutoff TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 50.5124 | 99.0940 | 3.5484 | 38,202 / 1,098 | 58,932 / 1,671 | 78,375 / 2,391 | 74,459 / 991,452 |
| additive | 52.0774 | 99.0981 | 3.5534 | 38,796 / 1,154 | 59,400 / 1,748 | 78,511 / 2,401 | 74,801 / 1,007,399 |
| context-max | 51.0433 | 99.0759 | 3.7492 | 37,906 / 1,074 | 59,657 / 1,675 | 78,311 / 2,351 | 74,226 / 952,174 |
| context | 52.6764 | 99.0786 | 3.7674 | 39,070 / 1,143 | 60,245 / 1,743 | 78,378 / 2,360 | 74,497 / 963,319 |
| paired | 51.4045 | 99.0630 | 3.9243 | 38,061 / 1,121 | 59,538 / 1,718 | 78,189 / 2,351 | 73,781 / 921,989 |
| regions | 51.5150 | 99.0819 | 3.7701 | 38,087 / 1,075 | 59,650 / 1,667 | 78,243 / 2,312 | 73,821 / 909,723 |

Differences are percentage points with 95% paired intervals from 1,000 whole-drive resamples. Each draw recomputes AP and the strict cutoff. The last two columns count identity exchanges in the original sample. Positive differences favor the first row of each comparison. Exposed validation and multiple contrasts limit inference.

| Contrast | AP change | Strict point recall change | Strict object recall change | Points gained / lost | Objects gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| additive vs paper | 1.57 [0.55, 2.32] | 0.68 [−2.53, 2.81] | 1.87 [−0.30, 4.43] | 2742 / 2148 | 105 / 49 |
| context-max vs paper | 0.53 [−0.14, 1.87] | −0.34 [−1.22, 1.09] | −0.80 [−1.81, 0.16] | 1165 / 1461 | 27 / 51 |
| context vs additive | 0.60 [−0.36, 2.31] | 0.31 [−0.99, 2.63] | −0.37 [−1.73, 1.04] | 2096 / 1822 | 52 / 63 |
| context vs paper | 2.16 [0.85, 3.87] | 0.99 [−1.06, 2.63] | 1.50 [−0.47, 3.61] | 3225 / 2357 | 111 / 66 |
| context vs context-max | 1.63 [0.64, 2.45] | 1.33 [−1.17, 3.43] | 2.31 [0.29, 4.37] | 2500 / 1336 | 94 / 25 |
| paired vs context | −1.27 [−2.10, −0.48] | −1.15 [−1.99, −0.23] | −0.74 [−1.69, 0.48] | 674 / 1683 | 26 / 48 |
| paired vs additive | −0.67 [−2.09, 1.11] | −0.84 [−2.62, 1.62] | −1.10 [−2.22, 0.20] | 1669 / 2404 | 40 / 73 |
| paired vs paper | 0.89 [−0.98, 2.88] | −0.16 [−2.82, 2.18] | 0.77 [−1.19, 3.17] | 3128 / 3269 | 106 / 83 |
| regions vs paired | 0.11 [−0.07, 0.31] | 0.03 [−0.15, 0.29] | −1.54 [−2.32, −0.81] | 1088 / 1062 | 19 / 65 |
| regions vs additive | −0.56 [−2.02, 1.31] | −0.81 [−2.54, 1.62] | −2.64 [−3.88, −1.33] | 2129 / 2838 | 45 / 124 |
| regions vs paper | 1.00 [−0.95, 2.99] | −0.13 [−2.79, 2.15] | −0.77 [−2.78, 1.40] | 3265 / 3380 | 92 / 115 |

**Keep the fixed sum and learned context as controls.** The fixed sum alone accounts for 1.57 of the 2.16 AP points separating the learned context from the paper. The learned part has a 0.60 point estimate against the fixed sum, with an interval spanning zero. It also loses eleven net strict objects and increases FPR95 by 0.214 points relative to the sum. Under original competition, learning costs 24 net strict objects. Neither comparison establishes that the trained forecast dominates the original detector.

**Discard the separate directional excess as a proposed improvement.** Adding U to exactly the same learned context loses 1.27 AP points, 1,009 net strict points and 22 net strict objects. Normal cross-prediction improves while detection worsens. Treating the two directional forecasts as additional independent evidence is unsupported.

**Discard the direct region substitution as a proposed improvement.** The small AP gain over the paired model is inconclusive. Region attention exchanges 19 newly covered objects for 65 losses. Lower region error on normals does not guarantee protection of small unknowns. Both fitted checkpoints remain available as fixed comparisons. No training parameter or operating threshold is selected on these contrasts.

The first scoring process ended after a synchronized save at 750 files. The checkpoint, program, environment and partial lengths were checked. The same command resumed there, with another 1,215 files and no changes to the scores or weights already written. The two measured loops took 1,695.2 and 2,683.8 seconds, with peak allocated GPU memory 1.84 GB. The five independent official evaluations took 78–93 seconds each. Inclusive ranks independently matched AP and AUROC to within $10^{-9}$ in each case. The 133.9 s joint comparison verified every cached eligible paired and region score plus the two context controls on the 192 scans. The paper threshold reproduced 74,459 true and 991,452 false positives. Local record in `assets/runs/atg/paired/full.json`.

## Can one normal reference explain several observations?

The [categorical study at f71c637](https://github.com/JasonGao1010/SERVE/blob/f71c637/templates.py) fits A and G observation probabilities over 512 marginal indices and a distribution over 68 local codes for each range and template. Empirical Bayes concentrations were 39.59, 48.21 and 9.69 respectively on STU 206. The training centers included 22,738 cars and 374 people. Bicycle and motorcycle support was just nine and 65. No bicyclist or parking point occurred in the training sample. This matters to whether a class-specific effect is estimable.

The first two contrasts below are shared minus independent log loss using the same marginals. “Single pair” averages the log loss of each of the 16 index pairs. “Set” compares log loss for their union. The two context levels use the range band alone or add the modal surrounding class at each face scale. Independent probabilities use the same fitted tables in the same context. Mean changes in nats with 95% intervals from resampling four-frame blocks.

| Sample | Single pair, band | Set, band | Single pair, two scales | Set, two scales |
| --- | ---: | ---: | ---: | ---: |
| STU 206 diagnostic | −1.784 | −1.867 | −0.530 [−0.579, −0.493] | −0.578 [−0.635, −0.536] |
| STU 201 selection | −1.370 | −1.554 | −0.226 [−0.286, −0.172] | −0.343 [−0.405, −0.290] |
| CUDAL 34 transfer | −1.376 | −1.598 | −0.179 [−0.237, −0.125] | −0.293 [−0.341, −0.247] |

The stronger context removes much of the apparent dependence. On the 201 thing subset the set change remained −0.749 [−0.972, −0.607] with both face scales. The CUDAL wrong-host subset gave a single-pair change of −0.049 [−0.116, 0.011] and set change of −0.190 [−0.244, −0.139]. The type of target matters. Neither calculation conditions on the complete neural predictor yet.

### A withheld third measurement

Each column reports the negative log probability of the actual local code using the *same* two-scale context and table. A and G update the context forecast by the measured mass of each marginal set on each row. J restricts that forecast to the retrieved joint set. No local code is used to compute the weights.

| Sample | Context | + A | + G | + A,G | + J | + J,A,G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STU 206 | 2.0294 | 1.6716 | 1.5858 | 1.4691 | 1.4804 | 1.4101 |
| STU 201 | 2.0229 | 1.8665 | 1.7226 | 1.7063 | 1.7934 | 1.7301 |
| CUDAL 34 | 2.6358 | 2.5372 | 2.4332 | 2.4171 | 2.4990 | 2.4675 |

With G already present, the additional gain from A was 0.0163 nats [0.0010, 0.0354] on 201 and 0.0161 [0.0060, 0.0253] on 34. Within J, updating by both A and G improved the prediction by 0.0633 [0.0577, 0.0678] and 0.0315 [0.0211, 0.0424]. For the CUDAL thing subset the latter change was uncertain. With only a range prior, adding both events to predict shape on those 747 points increased loss by 0.238 [−1.879, 0.855]. Even with context, restricting the two-event forecast to J has opposite effects on the fitting drive and on the two other drives. Limiting the weights to four matches can discard useful shape hypotheses.

**Keep the normal mechanism for a neural test.** Coupling is predictive under matched marginals, and the pair helps forecast a separate local observation. Both statements concern normal data and shared encoder measurements. They do not establish new outlier evidence. CPU time was 25.4 s including startup, peak RSS 1,238,572 KiB, no GPU. Both comparisons and all six conditional local probabilities matched explicit enumeration on an arithmetic fixture to within 10⁻¹³. Local record in `assets/runs/atg/shared.json`.

## Does a shared template predict another scan's surface geometry?

The measured local code and retrieved features share the original encoder. We ran a separate [surface measurement](../revisits.py) using only the categorical count study to forecast a physical observation on a later scan. This tests whether the original information has predictive content outside that encoder. No additional view enters deployment or gradient fitting. See [the observation protocol](../program.md#independent-surface-measurements-on-normal-scans).

### File overlap and pose direction

On four preliminary adjacent pairs in each sequence, the median nearest measured distance was lower after applying the relative pose than with no motion or the inverse motion. All three released calibration matrices are identity and the rotations are orthonormal within 10⁻¹⁰. On CUDAL 34, a near-zero median distance prompted a direct test on all 2,828,996 mapped source observations. At each offset, every match within 0.1 mm had exactly equal remission. This is strong evidence of overlapping observations in the files. It does not determine how the files were produced.

| Offset in CUDAL files | Aligned returns within 0.1 mm |
| ---: | ---: |
| 1 | 1,883,239 |
| 2 | 921,888 |
| 3 | 326 |
| 5 | 0 |

Use offset five for CUDAL surface measurements. The earlier standalone transfer evaluation used 32 source frames spaced 78 or 79 files apart and did not compare adjacent observations. At offset one the corresponding counts were zero in all 22,674,025 STU 206 and 4,633,918 STU 201 mapped source returns in these pairs. The absence of exact repeats does not guarantee independent measurement noise.

### Normal registration and forecasts

| Sample | File pairs | Sampled centers | Mutual matches | Static labels and instances | Both moments measurable |
| --- | ---: | ---: | ---: | ---: | ---: |
| STU 206 fit | 192 | 393,216 | 192,277 | 191,472 | 190,911 |
| STU 201 | 64 | 123,641 | 54,260 | 53,857 | 53,574 |
| CUDAL 34 | 32 | 65,536 | 19,748 | 19,663 | 19,594 |

The target is a second moment of unit displacements to nearby returns. The measurement is expressed in the earlier sensor's radial, tangential and vertical basis. Lower squared Frobenius error means a better prediction of later sampled support. The oracle conditions on a true static raw class and a range band. The count forecasts use their two surrounding modes and range. A, G and J indicate the additional observations used to update the same row probabilities. The direct persistence baseline simply predicts the current moment again.

| Prediction | STU 201 | CUDAL 34 |
| --- | ---: | ---: |
| Range | .18060 | .22043 |
| Known class and range | .11804 | .12040 |
| Context | .11758 | .11963 |
| Context + A | .11402 | .11540 |
| Context + G | .11044 | .11101 |
| Context + A,G | .11029 | .11235 |
| Context + J | .11173 | .11442 |
| Context + J,A,G | .11097 | .11405 |
| Current moment | .04852 | .07402 |

Relative to context, using the marginal sets decreased error by .00729 [.00572, .00865] on STU 201 and .00727 [.00665, .00789] on CUDAL. Given G, the change from A was −.00016 [−.00058, .00028] and +.00134 [.00081, .00177] respectively. Conditioning the original J posterior on both sets decreased error by .00076 and .00037. A claim that both streams help in every physical prediction would be too strong.

Within fixed raw class, file and metre bins, we exchanged the later targets for distant observations at 42,550 and 16,068 endpoints. The two baseline means conditional only on those controls had unchanged error to numerical precision. The change for the shared A,G prediction was +.00489 [.00396, .00596] and +.00534 [.00450, .00635]. For the measured current moment it was +.14806 [.13968, .15682] and +.12623 [.11961, .13245]. Direct geometry contains much more location-specific information in this test than the shortlists preserve. Repeating that geometry can also repeat sampling artifacts. It is neither an anomaly score nor evidence that adding a raw surface penalty will improve detection.

All intervals resample four source-frame blocks. Cases are restricted to stable, labeled surfaces. The 71.2 s CPU run used one thread and 1,323,472 KiB peak RSS. The numerical checks independently reconstructed five later moments on 206/000001 to within 4.53×10⁻¹⁵ and verified reciprocal indices against full distance vectors. Local record in `assets/runs/atg/revisits.json`, command `python study.py revisits`.

## Which neighbors improve a later geometry prediction?

[Protocol](../program.md#which-local-surface-observations-should-be-combined) and [estimator](https://github.com/JasonGao1010/SERVE/blob/03ea134/train.py). The 190,911 fit centers, 53,574 STU 201 centers and 19,594 CUDAL 34 centers are the same registered measurements as in the preceding study. Squared Frobenius errors use genuine later returns. Boundaries have at least one valid donor from a different known region. There were 1,598 and 683 such centers respectively. The two thing subsets have 1,120 and 291 centers.

| Estimate from the source | 201 | 201 boundary | 201 thing | 34 | 34 boundary | 34 thing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured center | .04852 | .05734 | .05632 | .07402 | .06162 | .05848 |
| Equal with center | .04879 | .07359 | .05678 | .06206 | .06253 | .04703 |
| Fitted common logit | .03993 | .05155 | .04694 | .05782 | .05080 | .04604 |
| Physical edges | .03919 | .04897 | .04521 | .05764 | .04959 | .04456 |
| Physical and direction tensors | .03861 | .04763 | .04490 | .05734 | .04899 | .04432 |
| Full attention | .03860 | .04747 | .04494 | .05736 | .04912 | .04438 |
| Equal donors at the fitted mass | .03910 | .05346 | .04577 | .05689 | .05086 | .04470 |
| Cycled donors at the fitted mass | .03913 | .05269 | .04574 | .05701 | .05089 | .04417 |

**Strength and destination have different transfer behavior.** The full estimator lowered average error relative to a fitted constant on both 201 and 34 by .00133 [.00118, .00147] and .00046 [.00019, .00070]. At unchanged off-center mass, the gain over uniform assignment on 201 was .00050 [.00037, .00063]. On 34 the same contrast reversed, a loss of .00047 [.00010, .00087]. Rotating weights among valid edges gave the same sign reversal. The full estimator predicted 58.7% and 62.2% average off-center mass respectively. At labeled boundaries 31.6% and 29.8% of determined donors were outside the center's region. They received 22.4% and 23.8% of the assigned off-center mass on determined edges. Assigning weights to individual donors helped on that subset on both drives, but those centers constitute only 3.0% and 3.5% of all pairs.

The extra eight encoded features reduced error by .000016 [.000009, .000023] on 201 and increased it by .000014 [−.000007, .000033] on 34. Most of the evidence for adaptive geometry filtering can therefore be obtained directly from the raw scan. The off-center mass intervention retains a value predicted with the full inputs. It is not an independently refitted restricted model.

The first attempt stopped before fitting when the overlap report compared integer lag keys with the strings read from JSON. After correcting the key type all per-file counts and overlap totals matched. Sparse and whole-scan fields matched for all 925 paired centers in 206/000001. Explicit quadratic forms, cyclic weights, finite differences and direct center errors were checked. Run `python study.py surface` after the previous diagnostic. The complete command took 118.3 s, one CPU thread and 2,576,364 KiB peak RSS. The fitted coefficients and held contrasts are local in `assets/runs/atg/surface.json`.

## Experiment 3 on real normals

[Architecture](../assets/posterior.png) and [implementation](https://github.com/JasonGao1010/SERVE/blob/1cadcfb/train.py). The shared model has 88,980 trainable parameters, down from 139,986. Its state occupies 3,314,676 bytes including the two 512 by 512 frequency tables, up from 1,442,060. Fewer trainable parameters do not imply a smaller memory. At zero updates all twelve calibration values at 17,953 normal centers matched. In 76.7 seconds the actual raw forward on 125/000003 and the cached sensor measurements on all 192 Dev scans recovered the original branch values, four ordered joint IDs, 22,825,494 point scores and 268,038 pre-mask alarms. The additive intervention on the same zero state was also bit-exact. The broader 1,965-file zero-update identity check above applies to the original ATGFormer conversion.

### Can residual dependence survive a neural scene forecast?

Holding the count-based observation tables fixed, replace the two neighborhood modes by the scene probabilities learned in experiment 1. Both controls use the same probabilities. Changes in nats with descriptive four-frame block intervals, with lower values favored.

| Sample | Shared minus independent pair | Set | Local shape using A and G vs G | Local shape inside J with vs without A and G |
| --- | ---: | ---: | ---: | ---: |
| STU 206 diagnostic | −.2010 [−.2148, −.1885] | −.2573 [−.2732, −.2440] | −.0541 [−.0571, −.0505] | −.0373 [−.0399, −.0348] |
| STU 201 selection | −.1058 [−.1521, −.0634] | −.2009 [−.2520, −.1585] | −.0075 [−.0211, .0048] | −.0432 [−.0458, −.0400] |
| CUDAL 34 transfer | −.0385 [−.0760, −.0007] | −.1385 [−.1685, −.1102] | +.0226 [.0136, .0321] | −.0123 [−.0197, −.0042] |

There is still predictive structure after the stronger scene forecast. The restrictions on that claim matter. Using A in addition to G hurts the unrestricted shape prediction on 34. A and G still help choose weights among the four retrieved rows. A correct forecast of a set can coexist with mistakes among members of that set.

### Joint optimization

Each arm saw 802,816 training centers and exactly the same batch draws. The selected update is **4,096** by the minimum of the five-term STU 201 shared objective. The independent arm is measured at this update too. Selection values apply to an objective whose units combine squared errors and log losses. They cannot be compared with the seven-term directional objective.

| Updates | Shared | Independent | Center squared error | Reference set loss | Shape loss | Region Brier |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 18.5751 | 18.5751 | .2111 | 2.1557 | 1.7899 | .02310 |
| 1,024 | 14.3101 | 14.4551 | .1682 | 2.1197 | 1.7115 | .01055 |
| 4,096 | 14.2887 | 14.3342 | .1659 | 2.0312 | 1.7001 | .00994 |
| 8,192 | 14.3383 | 14.3919 | .1674 | 2.0327 | 1.7080 | .00992 |

The shared gradients reached the scene stem through each of the five tasks. The paired and shape losses reached both observation matrices. The edge loss reached the projected template message and the face attention. At the selected state, changing the withheld center feature and local code left the pre-observation paired and joint losses, C and the spatial message unchanged. Removing alignment of either retrieved marginal set changed the shape likelihood. These are checks of computational access. The shared encoder can still convey information about the withheld features. Both fits took 104.1 seconds together, with peak allocated GPU memory 2.90 GB.

### Why the identity and set results disagree

Let $U$ be uniform on the sixteen index pairs, $m$ the probability mass assigned to their union by the model, and $P_S$ its distribution conditional on that union. The mean log loss on those pairs is

$$-\log m + \log 16 + \mathrm{KL}(U\Vert P_S).$$

The uniform weights specify a measurement convention. No physical matching between the sixteen alternatives was observed. A better prediction of the union can be outweighed by an increasingly uneven distribution within the set. These are changes at the fixed state. The product control uses exactly the same two marginals. The last column instead compares with the separately trained independent network.

| Sample | Mean pair loss | Union loss | Within-set KL | Shape loss with vs without conditioning | Pair loss vs separate fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| STU 206 diagnostic | −.15819 | −.28164 | +.12346 | −.04295 | −.10227 |
| STU 201 selection | +.04830 | −.16905 | +.21735 | −.04634 | +.03344 |
| CUDAL 34 transfer | +.15616 | −.11854 | +.27470 | −.00194 | +.09900 |
| STU 201 wrong known | +.22627 | −.05569 | +.28196 | −.04161 | +.20169 |
| CUDAL 34 wrong known | +.45157 | +.07742 | +.37415 | −.00905 | +.44529 |

**The prespecified strong coupling claim fails.** The observed pair loss increased on 201 even though set and withheld shape losses improved. At update 1,024 the change in pair loss was −.0781 on 201. Switching checkpoints to keep that favorable sign would change the decision rule. On 34, the total objective is 15.9726 for shared and 15.9007 for independent. Within things the shape effect of conditioning is −.0125 on 201 and +.0131 on 34. The distinction motivates using real reobservations to define a template prediction task. The finite, improved normal objective and calibration satisfy the separate criterion to evaluate both full detectors.

Local records under `assets/runs/atg/shared/` include `parity.json`, `neural.json` and `normal.json`.

## Experiment 3 on development and normal transfer scans

The primary readout is **shared**. The independently fitted control sees the same observations at the same update. The **uncoupled** intervention removes the center update to the shared model's template probabilities, keeping its learned weights, region memberships and branch calibration. Each model has a separate cutoff fitted on the STU operating set. The hard interventions restore deterministic region masks. The maximum control additionally restores competition among E, C and L.

The 192 development scans include 8,450 positives and 273 scan-instances. Each of the five historical anchors reproduced its native scores on every nonempty return. The new native export was also checked on all 125,458 returns in 125/000003 for shared, shared-hard, independent and uncoupled. All four matched the cached path bit for bit. The first three also matched their stored eligible scores. AP, AUROC, FPR95 and recall changes are in percentage units.

| Model | AP | AUROC | FPR95 | 0.01% hits / objects | 0.1% | 1% | Normal cutoff TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 45.6691 | 98.8034 | 5.3612 | 3,556 / 105 | 5,380 / 149 | 7,462 / 220 | 6,982 / 97,695 |
| additive | 48.2351 | 98.8069 | 5.3561 | 3,783 / 117 | 5,404 / 158 | 7,463 / 221 | 6,993 / 99,112 |
| context | 49.6953 | 98.8005 | 5.3307 | 3,760 / 114 | 5,502 / 158 | 7,443 / 217 | 6,963 / 94,825 |
| paired | 48.6228 | 98.7834 | 5.5787 | 3,719 / 114 | 5,441 / 158 | 7,404 / 216 | 6,883 / 90,651 |
| regions | 48.9640 | 98.8077 | 5.4180 | 3,702 / 110 | 5,471 / 156 | 7,437 / 208 | 6,872 / 89,400 |
| shared-hard | 49.2511 | 98.8243 | 5.2729 | 3,719 / 117 | 5,484 / 159 | 7,497 / 219 | 6,986 / 95,712 |
| shared-max | 46.4606 | 98.8203 | 5.2567 | 3,482 / 105 | 5,443 / 150 | 7,483 / 218 | 6,964 / 94,929 |
| shared | 49.4693 | 98.8638 | 5.0225 | 3,679 / 111 | 5,515 / 157 | 7,507 / 212 | 6,990 / 94,555 |
| independent-hard | 50.0976 | 98.8168 | 5.3871 | 3,726 / 115 | 5,651 / 158 | 7,483 / 218 | 6,990 / 96,647 |
| independent | 50.4202 | 98.8581 | 5.1964 | 3,724 / 113 | 5,689 / 155 | 7,501 / 212 | 6,998 / 95,321 |
| uncoupled | 50.3390 | 98.8591 | 5.1906 | 3,734 / 112 | 5,641 / 157 | 7,508 / 212 | 6,998 / 95,223 |

| Contrast | AP change | Strict point recall change | Strict object recall change | Points gained / lost | Objects gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| shared vs paper | 3.80 [1.18, 9.44] | 1.46 [−0.47, 6.09] | 2.20 [−1.96, 6.43] | 396 / 273 | 12 / 6 |
| shared vs additive | 1.23 [−1.03, 6.36] | −1.23 [−3.04, 4.07] | −2.20 [−5.43, 0.38] | 219 / 323 | 4 / 10 |
| shared vs context | −0.23 [−1.46, 2.99] | −0.96 [−2.54, 1.88] | −1.10 [−4.22, 1.59] | 212 / 293 | 5 / 8 |
| shared vs paired | 0.85 [−0.69, 4.59] | −0.47 [−1.92, 3.33] | −1.10 [−4.42, 2.06] | 251 / 291 | 6 / 9 |
| shared vs regions | 0.51 [−0.87, 3.91] | −0.27 [−1.62, 2.77] | 0.37 [−2.86, 3.30] | 207 / 230 | 6 / 5 |
| shared vs independent | −0.95 [−1.85, 1.02] | −0.53 [−1.42, 1.37] | −0.73 [−2.89, 2.02] | 77 / 122 | 2 / 4 |
| shared vs shared-hard | 0.22 [−0.05, 0.73] | −0.47 [−0.80, 0.77] | −2.20 [−3.74, 0.38] | 69 / 109 | 0 / 6 |
| shared-hard vs additive | 1.02 [−1.13, 5.68] | −0.76 [−2.53, 3.83] | 0.00 [−3.70, 2.30] | 201 / 265 | 6 / 6 |
| shared-hard vs context | −0.44 [−1.60, 2.41] | −0.49 [−2.05, 1.70] | 1.10 [−2.60, 3.16] | 185 / 226 | 6 / 3 |
| independent vs additive | 2.19 [0.54, 5.64] | −0.70 [−2.50, 3.45] | −1.47 [−4.81, 0.45] | 215 / 274 | 2 / 6 |
| shared vs uncoupled | −0.87 [−1.59, 0.86] | −0.65 [−1.47, 0.53] | −0.37 [−3.03, 1.79] | 62 / 117 | 2 / 3 |
| shared-hard vs independent-hard | −0.85 [−1.67, 0.95] | −0.08 [−1.23, 1.45] | 0.73 [−1.52, 1.92] | 105 / 112 | 3 / 1 |
| shared-max vs paper | 0.79 [−1.03, 4.25] | −0.88 [−2.60, 2.06] | 0.00 [−2.16, 1.84] | 99 / 173 | 2 / 2 |
| shared-hard vs shared-max | 2.79 [1.70, 5.24] | 2.80 [1.34, 4.66] | 4.40 [0.82, 7.89] | 337 / 100 | 13 / 1 |

**What survives the controls?** Addition instead of competition at the same shared weights gives +2.79 AP points, 237 additional strict hits and 12 additional strict objects. Against fixed addition the primary gains 1.23 AP points but loses 104 hits and six objects. At the same learned weights, conditioning on the marginal sets lowers FPR95 by 0.168 points yet loses 0.87 AP points. The AP interval spans zero. Spatial learning at fixed shared weights recovers no new strict objects and loses six, despite better normal region prediction. The small, overlapping drive sample supports a direct count of exchanges. It cannot resolve a population advantage of the learned coupling. Among 829 unknowns with host confidence at least 0.95 the primary detects 50 at the strict ceiling, compared with 43 for SERVE and 49 without the conditioning step.

The CUDAL 34 panel uses 32 scans and 2,828,996 known returns. The 741,190 mistaken host classifications remain negatives. Each entry is the alarm fraction within the indicated population using the frozen STU cutoff. The macro column averages over represented categories.

| Model | STU threshold | Alarms | All known | Macro | Host correct | Host wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 3.38604 | 1,160 | 0.04100% | 0.46190% | 0.00340% | 0.14693% |
| additive | 3.39970 | 1,363 | 0.04818% | 0.48104% | 0.00762% | 0.16244% |
| context | 3.41131 | 1,393 | 0.04924% | 0.31690% | 0.00695% | 0.16838% |
| paired | 3.51715 | 1,538 | 0.05437% | 0.29130% | 0.00728% | 0.18700% |
| regions | 3.50594 | 1,480 | 0.05232% | 0.31604% | 0.00690% | 0.18025% |
| shared-hard | 3.44050 | 1,347 | 0.04761% | 0.28032% | 0.00556% | 0.16608% |
| shared-max | 3.42663 | 1,186 | 0.04192% | 0.26658% | 0.00297% | 0.15165% |
| shared | 3.43167 | 1,294 | 0.04574% | 0.30669% | 0.00551% | 0.15907% |
| independent-hard | 3.43492 | 1,394 | 0.04928% | 0.27997% | 0.00853% | 0.16406% |
| independent | 3.42643 | 1,338 | 0.04730% | 0.30871% | 0.00805% | 0.15785% |
| uncoupled | 3.42243 | 1,372 | 0.04850% | 0.30972% | 0.00805% | 0.16244% |

The same-weight intervention changes total alarms by 78. The primary improves over the unconditioned model here but emits 134 more alarms than SERVE. Macro rates and pooled rates order these systems differently. This motivates the separately specified panel on six additional normal routes. No transfer or development scores entered selection. Calibration, transfer, matched development prediction and comparison took 405.2 seconds, with 1.92 GB peak allocated GPU memory. Local records are in `assets/runs/atg/shared/{calibration,transfer,dev}.json`.
