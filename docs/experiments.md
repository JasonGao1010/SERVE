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

## Predicting a later normal retrieval

The [observations](../program.md#how-predictable-is-the-retained-mass) use the same mutual correspondences as the surface study. We ran the frozen two-view sensor on the actual second scans and indexed the measured returns with the registered target slots. The first file of each split matched whole-scan features, local codes, marginal and joint IDs and host predictions exactly. Registration recovered all earlier per-file counts and the known-class and slot checks passed. The 206, 201 and 34 splits have 190,911, 53,574 and 19,594 matched centers respectively. The target is an observed retrieval under this sensor. An association across two scans does not imply an unchanging physical surface, uniform coverage or an independently measured semantic property.

### Which identities persist?

On training pairs the first retrieved joint ID persisted in 39.84% of observations, with 53.27% of all four IDs retained. All four survived in 19,698 pairs and none survived in 16,816. The last five columns below count pairs by the number of surviving IDs. The local code persisted in 80.96% on 201 and 66.38% on 34.

| Route | Retrieval | First unchanged | Fraction retained | Zero | One | Two | Three | Four |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 201 | A | 35.17% | 48.27% | 8,079 | 11,757 | 14,848 | 13,564 | 5,326 |
| 201 | G | 49.78% | 64.92% | 1,604 | 6,201 | 14,312 | 21,539 | 9,918 |
| 201 | J | 38.36% | 50.01% | 6,518 | 11,843 | 15,492 | 14,531 | 5,190 |
| 34 | A | 35.21% | 50.66% | 2,317 | 4,236 | 5,574 | 5,546 | 1,921 |
| 34 | G | 44.18% | 60.09% | 1,046 | 2,874 | 5,628 | 7,219 | 2,827 |
| 34 | J | 40.73% | 53.31% | 1,912 | 3,822 | 5,753 | 5,976 | 2,131 |

### What additional information does a stream supply?

Rows identify the fitting target (first or repeated retrieval) and the observations supplied to a categorical Bayesian update. The scene forecast is common to all rows within a fit. A, G and J denote the three first-scan sets. A concatenation of letters denotes the product of the corresponding likelihoods. The mixture averages the three individually normalized forecasts. Every row is tested against the same second retrieval. The losses are in nats per center, averaged over four identities for the ID column. The mass column gives the probability allocated to the *first* J. Higher mass need not be better.

| Fit and observation | 201 later ID | 34 later ID | 201 set | 34 set | 201 first shape | 34 first shape | 201 later shape | 34 later shape | 201 mass | 34 mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same-scene | 4.5131 | 4.7752 | 2.6541 | 2.7085 | 2.0831 | 2.7081 | 2.0877 | 2.6595 | 0.1268 | 0.1330 |
| same-A | 3.9690 | 4.2344 | 1.8212 | 1.8838 | 1.9079 | 2.6164 | 1.9188 | 2.5732 | 0.3182 | 0.3007 |
| same-G | 4.2513 | 4.5001 | 2.0858 | 2.1819 | 1.7962 | 2.5227 | 1.8101 | 2.5041 | 0.2227 | 0.2130 |
| same-AG | 4.0724 | 4.2551 | 1.5983 | 1.6439 | 1.7575 | 2.5117 | 1.7736 | 2.4982 | 0.4046 | 0.3894 |
| same-J | 3.8059 | 4.0147 | 1.6071 | 1.6285 | 1.8861 | 2.5960 | 1.8979 | 2.5602 | 0.4442 | 0.4205 |
| same-JA | 4.1037 | 4.2704 | 1.4667 | 1.4465 | 1.8398 | 2.5887 | 1.8539 | 2.5590 | 0.6152 | 0.5892 |
| same-JG | 4.0061 | 4.1787 | 1.4566 | 1.4888 | 1.7535 | 2.5138 | 1.7693 | 2.5035 | 0.5222 | 0.5061 |
| same-JAG | 4.3809 | 4.4975 | 1.3999 | 1.3847 | 1.7520 | 2.5304 | 1.7688 | 2.5212 | 0.6611 | 0.6438 |
| same-mix | 3.7702 | 3.9684 | 1.7123 | 1.7639 | 1.8385 | 2.5489 | 1.8516 | 2.5171 | 0.3284 | 0.3114 |
| repeat-scene | 4.5243 | 4.7789 | 2.6566 | 2.7077 | 2.0865 | 2.7092 | 2.0915 | 2.6601 | 0.1288 | 0.1323 |
| repeat-A | 4.0234 | 4.3081 | 1.9268 | 2.0111 | 1.9247 | 2.6288 | 1.9328 | 2.5794 | 0.2793 | 0.2623 |
| repeat-G | 4.2678 | 4.5052 | 2.1067 | 2.1908 | 1.8066 | 2.5312 | 1.8147 | 2.5035 | 0.2207 | 0.2082 |
| repeat-AG | 4.1018 | 4.2875 | 1.6886 | 1.7334 | 1.7701 | 2.5201 | 1.7792 | 2.4942 | 0.3596 | 0.3454 |
| repeat-J | 3.8962 | 4.1497 | 1.7993 | 1.8548 | 1.9130 | 2.6157 | 1.9207 | 2.5708 | 0.3337 | 0.3138 |
| repeat-JA | 3.9922 | 4.2277 | 1.5681 | 1.6003 | 1.8525 | 2.6010 | 1.8624 | 2.5594 | 0.4739 | 0.4494 |
| repeat-JG | 4.0341 | 4.2265 | 1.6013 | 1.6401 | 1.7663 | 2.5206 | 1.7754 | 2.4981 | 0.4131 | 0.4011 |
| repeat-JAG | 4.2384 | 4.4008 | 1.4766 | 1.4870 | 1.7550 | 2.5322 | 1.7656 | 2.5103 | 0.5276 | 0.5165 |
| repeat-mix | 3.8950 | 4.1139 | 1.8588 | 1.9249 | 1.8599 | 2.5670 | 1.8675 | 2.5260 | 0.2779 | 0.2614 |

Paired changes in individual later ID loss with 95% four-frame block intervals. More negative is better.

| Observation contrast | 201 later ID change | 34 later ID change |
| --- | ---: | ---: |
| repeat-JAG vs repeat-J | 0.3421 [0.2639, 0.4393] | 0.2511 [0.1834, 0.3251] |
| repeat-JAG vs repeat-JG | 0.2043 [0.1668, 0.2483] | 0.1743 [0.1432, 0.2088] |
| repeat-JAG vs repeat-JA | 0.2461 [0.1938, 0.3068] | 0.1730 [0.1501, 0.1967] |
| repeat-JAG vs repeat-AG | 0.1366 [0.0965, 0.1778] | 0.1133 [0.0845, 0.1406] |
| repeat-JAG vs repeat-mix | 0.3434 [0.2711, 0.4306] | 0.2869 [0.2152, 0.3647] |
| repeat-JAG vs same-JAG | −0.1425 [−0.1754, −0.1123] | −0.0967 [−0.1178, −0.0747] |
| repeat-J vs same-J | 0.0904 [0.0676, 0.1127] | 0.1350 [0.1172, 0.1540] |
| repeat-mix vs same-mix | 0.1248 [0.1087, 0.1404] | 0.1455 [0.1318, 0.1579] |
| repeat-J vs repeat-scene | −0.6281 [−0.6772, −0.5762] | −0.6293 [−0.6813, −0.5768] |
| repeat-AG vs repeat-G | −0.1661 [−0.2109, −0.1201] | −0.2177 [−0.2530, −0.1797] |
| repeat-AG vs repeat-A | 0.0784 [0.0209, 0.1423] | −0.0206 [−0.0633, 0.0207] |

Changing the target of the product fit to the later retrieval lowers its loss compared with the same-scan fit. The corresponding changes **hurt** the single J and mixture models. Both A and G hurt individual ID prediction when added to the other and J. Their product also loses to J alone and to the mixture on both drives. It allocates useful mass to the observed union but too unevenly among alternatives. The single-target effect again differs from the set effect.

For a withheld first-scan local code the product of all three improves on J by 0.1580 and 0.0835 nats on 201 and 34. The gain over JG on 201 is 0.0114 [0.0035, 0.0180], but adding A to JG **costs** 0.0116 [0.0053, 0.0178] nats on 34. The corresponding later-code changes are −0.0098 and +0.0122. These results do not justify an independence product or a uniform benefit of all three observations.

The things panels contain only 1,120 and 291 matched centers. There are 5,695 and 4,982 wrong predictions on mapped known targets. The last two columns give the increase in ID loss when exchanging second-scan targets at the same first-scan class, file and integer metre among the 42,550 and 16,068 exchangeable rows. These are diagnostics only. A large increase can coexist with poor forecasting under the true correspondence.

| Observation | 201 things | 34 things | 201 wrong | 34 wrong | 201 exchanged change | 34 exchanged change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| same-JAG | 3.4211 | 2.8020 | 5.5182 | 5.7863 | 3.0510 [2.7767, 3.3718] | 4.3931 [3.7857, 4.9599] |
| repeat-scene | 4.6329 | 3.7671 | 5.5536 | 5.6134 | 0.3116 [0.2387, 0.4162] | 1.0701 [0.8246, 1.3021] |
| repeat-J | 3.7122 | 3.1215 | 4.8842 | 5.0606 | 1.1812 [1.0545, 1.3412] | 2.1195 [1.7377, 2.4570] |
| repeat-A | 3.9057 | 3.3095 | 5.0332 | 5.2356 | 1.0438 [0.9149, 1.2110] | 1.9975 [1.6473, 2.3228] |
| repeat-G | 3.8606 | 3.0986 | 5.3263 | 5.6580 | 0.8687 [0.7760, 1.0027] | 1.7506 [1.4497, 2.0237] |
| repeat-AG | 3.5759 | 2.9472 | 5.1049 | 5.4741 | 1.6009 [1.4545, 1.7940] | 2.6779 [2.2736, 3.0526] |
| repeat-JAG | 3.4371 | 2.8271 | 5.2962 | 5.6987 | 2.4705 [2.2467, 2.7319] | 3.7273 [3.1853, 4.2281] |
| repeat-mix | 3.7040 | 3.1208 | 4.8328 | 4.9965 | 1.0037 [0.9043, 1.1382] | 1.8579 [1.5434, 2.1508] |

### What predicts the amount to retain?

The binary outcomes are the four indicators of a later ID belonging to J. The regression uses the fraction as its training target and reports mean per-indicator Brier scores. Both streams contain information about this fraction even though multiplying their categorical likelihoods fails the individual ID test.

| Retention predictors | 201 Brier | 34 Brier | 201 predicted | 34 predicted |
| --- | ---: | ---: | ---: | ---: |
| constant | 0.251059 | 0.248906 | 0.532691 | 0.532691 |
| range | 0.250185 | 0.248593 | 0.521638 | 0.526834 |
| a | 0.238565 | 0.241940 | 0.534371 | 0.553883 |
| g | 0.240791 | 0.242022 | 0.523679 | 0.526572 |
| ag | 0.234903 | 0.239002 | 0.520238 | 0.540688 |
| raw | 0.234864 | 0.238963 | 0.519898 | 0.540996 |
| surface | 0.234808 | 0.239092 | 0.519446 | 0.540553 |

Including both streams improves on A alone by 0.00366 [0.00201, 0.00529] and 0.00294 [0.00215, 0.00379]. Against G alone the improvements are 0.00589 and 0.00302. The physical filter improves over the raw moment by 0.000055 [0.000004, 0.000111] on 201 but costs 0.000129 [0.000065, 0.000186] on 34. The filtered features require additional geometry and add little to the existing learned coordinates on 201. The simpler A and G regression is the reference for the next mechanism. It still overpredicts retention on 201 by two percentage points.

The [collection and comparison](https://github.com/JasonGao1010/SERVE/tree/c9746c6) took 370.4 and 19.2 seconds. Peak GPU allocation was 1.91 GB for collection. Peak RSS was 3,285,980 and 3,154,368 KiB. Local records are in `assets/runs/atg/repeats/`. No second-scan field is needed at deployment.

## Which measurements change together?

Three quantities change across the same 264,079 registered pairs. A and G are unit vectors. The physical measurement is a unit-trace second moment of displacement directions using the same earlier radial, tangent and vertical frame for both scans. Neither the semantic descriptor nor the learned geometry descriptor is involved in the third measurement. All three share registration errors and sampling effects.

The average squared changes, in original units, differ considerably across routes.

| Sample | Matched returns | Appearance | Geometry | Directional moment |
| --- | ---: | ---: | ---: | ---: |
| 206 training | 190,911 | .04900 | .005061 | .04426 |
| 201 selection | 53,574 | .08128 | .005677 | .04852 |
| 34 transfer | 19,594 | .08516 | .006810 | .07402 |

The [log-linear test](../program.md#can-a-single-scan-predict-the-change-in-each-stream) uses R for log range, P for local edge measurements, N for the two scales of semantic cells and E for comparisons of the center with nearby returns. E in this table denotes inputs to a change regression. It is distinct from the squared feature error in SERVE. Scores use each target's 206 mean as its unit. Lower is better. Differences and paired four-file intervals compare the average descriptor score for separate fits with one fit to the average normalized change.

| Inputs | 201 A | 201 G | 201 surface | 201 separate vs shared | 34 A | 34 G | 34 surface | 34 separate vs shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 1.6588 | 1.1216 | 1.0962 | 0.0000 [0.0000, 0.0000] | 1.7381 | 1.3455 | 1.6724 | 0.0000 [0.0000, 0.0000] |
| R | 1.6292 | 1.0669 | 1.0914 | −0.0036 [−0.0079, 0.0003] | 1.6853 | 1.2504 | 1.6821 | −0.0028 [−0.0044, −0.0013] |
| RP | 1.6678 | 1.0606 | 0.9870 | −0.0127 [−0.0187, −0.0076] | 1.6916 | 1.2405 | 1.6256 | −0.0057 [−0.0079, −0.0034] |
| RN | 1.6443 | 1.1092 | 1.0207 | −0.0164 [−0.0276, −0.0084] | 1.7037 | 1.2771 | 1.5413 | −0.0111 [−0.0161, −0.0066] |
| RE | 1.5604 | 0.9941 | 1.0926 | −0.0176 [−0.0238, −0.0116] | 1.5269 | 1.1831 | 1.6606 | −0.0188 [−0.0214, −0.0160] |
| RPN | 1.6380 | 1.0805 | 0.9403 | −0.0220 [−0.0338, −0.0137] | 1.6819 | 1.2392 | 1.5398 | −0.0122 [−0.0173, −0.0074] |
| RPE | 1.5766 | 0.9824 | 0.9882 | −0.0264 [−0.0333, −0.0200] | 1.5236 | 1.1694 | 1.5934 | −0.0201 [−0.0242, −0.0159] |
| RNE | 1.5716 | 0.9917 | 1.0138 | −0.0269 [−0.0376, −0.0194] | 1.5779 | 1.1924 | 1.5329 | −0.0235 [−0.0311, −0.0166] |
| RPNE | 1.5652 | 0.9867 | 0.9423 | −0.0297 [−0.0403, −0.0223] | 1.5701 | 1.1781 | 1.5330 | −0.0241 [−0.0320, −0.0169] |

Adding center comparisons to RPN on 201 lowers the score for A by .0727 [.0386, .1036] and for G by .0938 [.0794, .1075]. The corresponding gains on 34 are .1118 and .0611. The physical score changes by +.0021 [−.0013, .0049] and −.0068 [−.0116, −.0013]. The feature comparisons capture something about changes in the learned representations beyond local measurements and neighboring predictions. This does not imply accurate prediction of physical change. The first and last predicted deciles of the full regression have observed normalized changes of 1.05 and 3.77 for A, .29 and 2.64 for G, and .19 and 2.12 for direction on 201. On 34 the respective pairs are .69 and 3.91, .40 and 3.18, .50 and 2.98.

### A failure hidden by the average score

**Discard the log-linear estimates as calibrated scales.** Two unit vectors have squared distance at most four. Two positive semidefinite unit-trace tensors have squared Frobenius distance at most two. Even on training data the full regression exceeds these bounds 169, 68 and 7 times, respectively. On 201 the counts are 149, 34 and 12 and on 34 they are 25, 3 and 0. The predicted normalized appearance mean on 201 is 187.68 against an observed 1.66. An average of log scores discounts arbitrarily large overpredictions much more than an average of the predictions themselves.

For example, at 201/000546 slot 72737, a probability near .891 in the seventh zero-based coordinate of the fine-scale neighboring class vector is more than 271 training standard deviations from its mean. The training standard deviation of that coordinate was about .0033. On its own this variable added 9.04 to the predicted log change for G in the full model. On the same file in the RN fit it added 53.58. Very rare low similarities can have similar leverage. The defect is already visible on 206 and occurs without changing the label mapping or the measured targets.

The fit at `94f21ae` used one CPU thread, 53.5 seconds and 1,648,160 KiB peak RSS. Independent means and edge spreads were checked on real inputs. A central difference on the first 925 matched observations agreed with the score gradient to within $9\times10^{-11}$. All eight fits had maximum absolute mean penalized gradient below $1.2\times10^{-6}$. The problem remains after convergence. The local record is `assets/runs/atg/repeats/changes.json`.

## Do reference histories explain changes beyond the local observations?

The [bounded study](../program.md#can-reference-history-predict-normal-changes-safely) used the same 190,911 training pairs. Each 206 regression row was assigned a measured change history computed without its entire four-pair block. Both 201 and 34 used the complete 206 table. The direct predictors H, J, A and G use empirical mean changes for the predicted host class, the four joint references, the four appearance references and the four geometry references respectively. RPNE denotes empirical mid-ranks of the previous four groups. Suffixes indicate the three-dimensional histories appended before rank transformation and fitting. Each outcome has its own regression.

| Predictor | 201 A | 201 G | 201 surface | 34 A | 34 G | 34 surface |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unit | 1.6588 | 1.1216 | 1.0962 | 1.7381 | 1.3455 | 1.6724 |
| original | 1.5652 | 0.9867 | 0.9423 | 1.5701 | 1.1781 | 1.5330 |
| projected | 1.5591 | 0.9851 | 0.9422 | 1.5687 | 1.1780 | 1.5330 |
| H | 1.6225 | 1.1471 | 1.0091 | 1.6984 | 1.3465 | 1.5367 |
| J | 1.5712 | 1.0245 | 0.9912 | 1.5746 | 1.2379 | 1.5167 |
| A | 1.5878 | 1.0478 | 0.9967 | 1.5736 | 1.3016 | 1.5244 |
| G | 1.6808 | 0.9257 | 0.9452 | 1.6676 | 1.1005 | 1.5148 |
| RPNE | 1.6336 | 0.9253 | 0.9043 | 1.5823 | 1.1479 | 1.5196 |
| RPNEH | 1.6299 | 0.9288 | 0.9065 | 1.5772 | 1.1671 | 1.5169 |
| RPNEHJ | 1.6260 | 0.9224 | 0.9044 | 1.5505 | 1.1421 | 1.5023 |
| RPNEHAG | 1.6580 | 0.9023 | 0.8928 | 1.5735 | 1.1235 | 1.5250 |
| RPNEHJA | 1.6279 | 0.9237 | 0.9038 | 1.5466 | 1.1468 | 1.5028 |
| RPNEHJG | 1.6529 | 0.9008 | 0.8937 | 1.5745 | 1.1177 | 1.5221 |
| RPNEHJAG | 1.6532 | 0.9008 | 0.8934 | 1.5676 | 1.1181 | 1.5242 |

The original scores are the standardized log-linear fits above. The projected scores cap these predictions at the geometric limits in physical units. The rank fits never needed projection on either panel. Their numerical stability does not confer calibration. On 201 RPNE predicted mean normalized A change 1.1572 versus 1.6588 observed. For G the corresponding values were 1.0988 versus 1.1216. On 34 the mean estimates were 1.1050 and 1.0076 against 1.7381 and 1.3455. Even the more stable models can substantially underestimate the magnitude of a domain shift. For A the RPNE score on 201 is worse by .0745 [.0340, .1273] than projecting the original fit. For G the difference is −.0599 [−.0748, −.0438].

**The histories have different uses.** Adding all three template histories to RPNEH improves the G score by .0280 [.0199, .0356] on 201 and .0490 [.0307, .0675] on 34. Adding G last accounts for .0229 and .0288 of improvement relative to the corresponding omission. The same last addition costs .0253 [.0152, .0372] and .0210 [.0136, .0306] in A prediction. J by itself contributes to G after host and local evidence, and to A when the other two histories are present. Adding A last gives little evidence for improving G. The physical change benefits from G on 201 and loses on 34. It is possible for a reference to predict the stability of one encoded measurement and contribute little or misleading information about another.

The full seven fits and comparisons took 117.7 seconds on one CPU thread with peak RSS 1,877,920 KiB. Per-block exclusions were checked against direct enumeration for all four key types on real endpoints. Sorted mid-ranks matched direct signed comparisons including ties. The primary implementation is `9bec1aa` and the local record is `assets/runs/atg/repeats/history.json`.

## A well fitted direction can give a poor row prediction

Do the paired rows represent current measurements on the two unit spheres? The [directional test](../program.md#can-a-normal-row-predict-the-measured-directions) compares fits defined by a present or a repeated J. Pooled keeps the original unit vectors and uses one fitted concentration per stream. Spread estimates a separate concentration per row. Learned also estimates the direction of each row under the same assignment. The latter does not update the retrieved IDs. Lower is better for log losses in nats. The first two columns are negative log densities with respect to spherical surface area. Negative values are possible and comparisons across dimensions are inappropriate. The last two columns give the gain from a single latent row over two independent rows. A positive gain is preferable. Both use the same two fitted conditional densities and the same marginal distributions for this comparison.

| Route / fit | A given row | G given row | A ID | G ID | Joint ID | Joint set | Mass on J | Shared gain | Given class |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 201 same-pooled | −57.779 | −132.343 | 23.955 | 45.325 | 53.551 | 14.801 | 0.620 | −9.944 [−10.958, −8.661] | −10.586 [−11.541, −9.397] |
| 201 same-spread | −58.552 | −131.386 | 27.315 | 66.866 | 66.782 | 19.056 | 0.478 | −21.614 [−23.586, −19.517] | −20.956 [−22.591, −19.195] |
| 201 same-learned | −58.744 | −136.187 | 30.077 | 67.733 | 68.986 | 20.603 | 0.458 | −23.039 [−26.600, −19.372] | −22.489 [−25.719, −19.076] |
| 201 repeat-pooled | −61.083 | −133.076 | 19.976 | 43.023 | 48.883 | 13.391 | 0.607 | −8.331 [−9.216, −7.195] | −8.996 [−9.827, −7.934] |
| 201 repeat-spread | −62.237 | −132.743 | 22.127 | 62.946 | 60.405 | 17.472 | 0.454 | −18.883 [−20.709, −17.009] | −18.248 [−19.770, −16.646] |
| 201 repeat-learned | −62.941 | −137.480 | 23.837 | 63.264 | 61.464 | 19.046 | 0.402 | −19.852 [−23.374, −16.264] | −19.277 [−22.473, −15.951] |
| 34 same-pooled | −44.900 | −124.473 | 32.062 | 53.310 | 61.695 | 15.576 | 0.607 | −17.520 [−19.407, −15.556] | −17.588 [−19.308, −15.802] |
| 34 same-spread | −45.844 | −128.284 | 32.458 | 72.862 | 67.116 | 17.314 | 0.484 | −32.047 [−34.744, −29.128] | −30.153 [−32.617, −27.471] |
| 34 same-learned | −43.721 | −131.046 | 36.664 | 75.646 | 69.000 | 19.282 | 0.406 | −37.153 [−41.070, −32.744] | −35.562 [−39.176, −31.447] |
| 34 repeat-pooled | −50.406 | −125.620 | 26.616 | 50.602 | 55.767 | 13.966 | 0.589 | −15.295 [−17.012, −13.528] | −15.406 [−16.948, −13.811] |
| 34 repeat-spread | −51.333 | −129.883 | 25.654 | 68.681 | 59.987 | 16.144 | 0.431 | −28.192 [−30.614, −25.576] | −26.471 [−28.569, −24.071] |
| 34 repeat-learned | −49.803 | −132.756 | 28.690 | 71.069 | 61.406 | 18.544 | 0.359 | −32.197 [−35.741, −28.195] | −30.629 [−33.795, −26.882] |

**The observed reference accounts for some measurement variation.** Training on the repeated identities consistently improves density given an actual later row compared with same-scan assignment. With the learned directions, the gains are 4.20 nats for A and 1.29 for G on 201, and 6.08 and 1.71 on 34. Estimating a new direction relative to spread alone improves G on both routes by 4.74 [2.14, 7.41] and 2.87 [1.99, 4.00]. It improves A on 201 but costs 1.53 [.95, 2.16] on 34.

**The spherical product gives bad attention weights.** Every shared-row gain is negative, even at a known true category. Every joint ID loss exceeds the corresponding appearance-only loss. Predicting all 512 rows uniformly would give $\log 512=6.2383$ nats. In the repeated learned fit, the median concentrations are 469.04 for A and 2,172.04 for G, with maxima 2,062.85 and 20,625.71. The angular model gives extremely small probability to real alternatives in the four measured IDs. This tests a density assumption and a posterior, not the existence of shared information itself. A distribution can fit each vector better at a given row yet be far too sharp to compare rows. No fitted directional density is used as an anomaly score.

The implementation at `5674a41` checked positive concentration roots against the mean projection and compared the density implementation with SciPy on real data. Maximum log-density discrepancy was below $1.5\times 10^{-11}$ in the comparison. Direct probability ratios agreed with the log-domain calculation. The full diagnostic took 59.9 seconds on one CPU thread, 1,922,116 KiB peak RSS. Local measurements including group and paired estimates are in `assets/runs/atg/repeats/directions.json`.

## Native scalar conversion

### Component checks before running the point encoder

On 125/000003, the original raw continuous measurements passed through the new value and spatial projections yielded the identical FP32 score for all 125,458 observations. The appearance coordinate differed by at most $8.89\times10^{-16}$ in FP64. Both other coordinates were exact. Independent construction of differentiable cell means, tokens and addresses from the measured probabilities agreed elementwise with both original layouts. These are tests of the implementation at fixed features.

A separate check used the first normal threshold file, 103,762 observed returns. The first spatial layer on the actual scaled appearance, G and D channels exactly reproduced the three expected local operations. For the sum of squared outputs on that scan, central differences with step $10^{-4}$ on the maximum absolute gradient element of the query matrix and the rank table were −354.070289 and 55,482.849610. Backward gave −354.070160 and 55,482.849610. These checks involve no optimizer update. The [previous field experiment](https://github.com/JasonGao1010/SERVE/blob/7a03482/docs/joint-training.md) already learned coefficients on ordered neighbors. The present test additionally permits content-dependent effects outside each initial support and uses the direct scalar loss without the prior field's score anchor.

### Native arithmetic during conversion

On 125/000003 a direct dense FP64 search took 1.72 s across the four banks, compared with 0.14 s for a matrix product with a direct difference calculation at ambiguous boundaries. Every selected address agreed for all 125,458 points. Identical keys at the boundary also preserved bank order in a numerical check. CPU cell reduction restored 32 FP32 entries in the mean face inputs that had differed by up to $2.33\times10^{-10}$ under a CUDA reduction.

**Failed first raw comparison at 844cb57.** The 171st development file, 151/000258, had three differing scores at slots 64,473, 66,504 and 67,536. The difference was one FP32 unit at 0.001527736 ($1.164\times10^{-10}$ absolute). The diagnostic had printed an integer unit because it compared bits. The appearance coordinate differed by $3.39\times10^{-16}$ at each of these points, while the other two values were zero. Isolating the two measured inputs and the range interpolation showed that the paired radius was sufficient to explain the score discrepancy. No update ran.

At e3f4068 the original FP64 partial sums, matrix products, roots, coordinate accumulation and linear interpolation order were restored without using a reference prediction in the forward or backward pass. The matrix adjoints agreed elementwise with native autograd on 100 real rows at each width. All five absolute input measurements, three spatial coordinates and scores were identical on the 118,368 returns of the failing file.

### Raw point inheritance

**Keep the two converted states.** The complete graph at e3f4068 loaded each state separately and processed all 192 development scans twice. The states differ only in the decoder value projection. Each reproduced the slots, semantic decisions, ordered reference addresses, FP32 scene measurements, FP32 exported scores and every prelabel alarm of its counterpart. The maximum absolute difference over the three FP64 spatial channels was zero. The only nonzero difference among five continuous absolute observations was $1.78\times10^{-15}$ in geometry distance. This roundoff did not propagate to the spatial channels. Unlike the earlier frozen studies, every development point traversed the live encoder.

| Converted state | Actual returns | Ordered row entries | Changed scores | Alarms before label and range filtering | Changed alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper | 22,825,494 | 91,301,976 | 0 | 268,038 | 0 |
| Fixed addition | 22,825,494 | 91,301,976 | 0 | 269,676 | 0 |

The comparisons took 404.1 seconds inside the study with peak device allocation 1,764,300,288 bytes and process peak RSS 3,146,976 KiB. `assets/runs/atg/energy/parity.json` stores the counts. There are 13,233,888 trainable parameters, of which 12,911,422 belong to the point encoder, 147,296 to reference keys and transforms, 130,096 to the scene forecast and 45,074 to the energy decoder. The two files occupy about 54.3 MB each. Construction still reads the converted initial asset and the adapted host, and the residual density calibration is fixed. This establishes a strong starting state on the exposed development sample. It does not show that the normal objective improves anomaly detection or that every inherited operation is necessary.
### Measurements that do not justify training the energy

**Discard the direct normal change link.** The [predeclared link](../program.md#test-a-learning-signal-without-anomaly-labels) fitted on 206 had positive slopes for both lost reference mass (0.07938) and physical moment change (0.16654). Neither improved held-out log scores. Lower and upper denote the measured outcomes in the bottom and top deciles of the initial energy. Gains are reductions in mean binary log loss in nats relative to true class and log range. The last two columns restrict the gain to known things and known semantic errors.

| Route and outcome | Lower | Upper | Base | With energy | Gain [95%] | Things | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 206 lost rows | 0.482584 | 0.438273 | 0.672694 | 0.672355 | 0.000340 [0.000135, 0.000554] | 0.002978 | −0.000534 |
| 206 physical | 0.023011 | 0.028257 | 0.104014 | 0.103858 | 0.000156 [0.000123, 0.000192] | 0.000188 | 0.000724 |
| 201 lost rows | 0.542973 | 0.491881 | 0.701804 | 0.702152 | −0.000348 [−0.001283, 0.000482] | 0.005928 | −0.001576 |
| 201 physical | 0.033573 | 0.021339 | 0.112056 | 0.112277 | −0.000222 [−0.000308, −0.000136] | 0.000671 | 0.000056 |
| 34 lost rows | 0.562245 | 0.521939 | 0.709473 | 0.714037 | −0.004564 [−0.006666, −0.002389] | −0.004277 | −0.016389 |
| 34 physical | 0.047235 | 0.038232 | 0.158056 | 0.158887 | −0.000831 [−0.001123, −0.000624] | −0.000067 | −0.000971 |

The gain on 1,120 known object returns in 201 was +0.00593 [0.00152, 0.01174] for row loss. On 291 such returns in 34 the estimate was −0.00428 [−0.01933, 0.00237]. A selected stratum could easily give a misleading general interpretation. Even the unadjusted training relationship does not support treating the score as a monotone probability of losing a reference. A high score can accompany a consistently unusual observation.

**Discard the semantic temperature interpretation.** No change in the predicted class occurs under these positive temperatures. The final comparison adds the initial energy to the logit margin at the same point. In 201 the extra loss was concentrated on known mistakes (0.2932 nats per mistake). In 34 those errors cost an extra 0.5898 nats apiece. Class likelihood and anomaly membership are distinct even on aligned normal returns.

| Route | Known | Unscaled | Global | Margin | Energy | Both | Gain beyond margin [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 206 | 802,816 | 0.195836 | 0.194946 | 0.190958 | 0.184333 | 0.184021 | 0.006937 [0.006185, 0.007710] |
| 201 | 123,641 | 0.458146 | 0.446686 | 0.451800 | 0.474133 | 0.474209 | −0.022410 [−0.040000, −0.007111] |
| 34 | 65,536 | 1.004636 | 0.969624 | 0.941895 | 1.093695 | 1.069361 | −0.127466 [−0.169164, −0.087967] |

The first numerical fit at fb710b2 terminated at the limited-memory iteration limit with an ill-conditioned intercept and complete class indicators. Retain the same regularized objective. At 7ea58ff the exact Hessian solver recovered gradients of $3.83\times10^{-12}$ and $4.67\times10^{-12}$ by independent autograd on the two base fits. At zero log-temperature the implementation agreed with ordinary log loss on 93,268 measured inliers. The successful study took 601.5 seconds, peak RSS 3,937,928 KiB. The native path checked first-scan identities on all 488 files and selected exactly the registered pairs for the change experiment. No detector optimization was run on either failed target. The local record is `assets/runs/atg/energy/signal.json`.

## Full validation of experiment 3

Scoring from native points at `c9746c6` took 4,343 s for the four comparisons together (1.85 GB allocated GPU peak). The immutable evaluator and the independent AP and AUROC calculations agreed on 1,960 eligible scans, 193,792,470 known returns and 87,499 unknowns. There are 2,992 nonzero scan-instances across 19 drives. Each operating point uses its own scores. Strict means the 0.01% empirical inlier ceiling with no tie splitting. The final column uses each model's earlier normal cutoff, without fixing the validation false positives.

| Model | AP | AUROC | FPR95 | 0.01% hits / objects | 0.1% | 1% | Normal cutoff TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 50.5124 | 99.0940 | 3.5484 | 38,202 / 1,098 | 58,932 / 1,671 | 78,375 / 2,391 | 74,459 / 991,452 |
| additive | 52.0774 | 99.0981 | 3.5534 | 38,796 / 1,154 | 59,400 / 1,748 | 78,511 / 2,401 | 74,801 / 1,007,399 |
| context | 52.6764 | 99.0786 | 3.7674 | 39,070 / 1,143 | 60,245 / 1,743 | 78,378 / 2,360 | 74,497 / 963,319 |
| shared | 52.2648 | 99.1279 | 3.4347 | 38,765 / 1,125 | 60,117 / 1,708 | 78,715 / 2,351 | 74,757 / 960,247 |
| independent | 53.1376 | 99.1299 | 3.4648 | 39,163 / 1,104 | 60,781 / 1,718 | 78,705 / 2,356 | 74,909 / 967,967 |
| shared-hard | 52.2101 | 99.1011 | 3.6404 | 38,780 / 1,169 | 59,934 / 1,759 | 78,590 / 2,369 | 74,686 / 972,760 |
| uncoupled | 53.0957 | 99.1322 | 3.4391 | 39,288 / 1,114 | 60,664 / 1,715 | 78,736 / 2,356 | 74,893 / 966,736 |

Only the shared and independent models were fitted. The hard neighborhood and withdrawn set update use the shared weights. Intervals are paired whole-drive 95% bootstrap intervals in percentage points on this exposed population. Exchanges count strict detections.

| Contrast | AP change | Strict point recall change | Strict object recall change | Points gained / lost | Objects gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| shared vs paper | 1.75 [0.29, 4.89] | 0.64 [−1.01, 2.72] | 0.90 [−0.70, 2.47] | 3411 / 2848 | 111 / 84 |
| shared vs additive | 0.19 [−1.40, 3.27] | −0.04 [−3.03, 3.79] | −0.97 [−2.96, 0.88] | 2907 / 2938 | 72 / 101 |
| shared vs context | −0.41 [−1.73, 1.43] | −0.35 [−2.66, 2.10] | −0.60 [−1.89, 0.49] | 2155 / 2460 | 61 / 79 |
| shared vs paired | 0.86 [−1.09, 3.22] | 0.80 [−2.11, 3.85] | 0.13 [−1.73, 1.39] | 3051 / 2347 | 84 / 80 |
| shared vs regions | 0.75 [−1.20, 3.10] | 0.77 [−2.06, 3.66] | 1.67 [0.31, 2.62] | 2540 / 1862 | 87 / 37 |
| shared vs independent | −0.87 [−2.01, 0.50] | −0.45 [−1.83, 1.18] | 0.70 [−0.14, 1.49] | 1047 / 1445 | 43 / 22 |
| shared vs shared-hard | 0.05 [−0.15, 0.26] | −0.02 [−0.19, 0.16] | −1.47 [−2.30, −0.78] | 937 / 952 | 24 / 68 |
| shared-hard vs additive | 0.13 [−1.54, 3.23] | −0.02 [−2.97, 3.84] | 0.50 [−1.14, 2.01] | 2515 / 2531 | 71 / 56 |
| shared-hard vs context | −0.47 [−1.88, 1.34] | −0.33 [−2.58, 2.03] | 0.87 [−0.17, 1.83] | 1752 / 2042 | 69 / 43 |
| independent vs additive | 1.06 [0.09, 2.94] | 0.42 [−1.24, 2.73] | −1.67 [−3.18, −0.27] | 2748 / 2381 | 48 / 98 |
| shared vs uncoupled | −0.83 [−1.82, 0.42] | −0.60 [−1.90, 0.79] | 0.37 [−0.27, 1.00] | 801 / 1324 | 32 / 21 |

We decomposed the change in pooled AP relative to SERVE by the original positive identities. The first four columns group each positive by the least permissive **SERVE** budget that detects it. They sum to the AP improvement up to rounding. Dev and the remaining scans form a second partition of the same change. These are contributions to one pooled AP, not within-stratum AP. The last columns count strict alarms at original host confidence at least 0.95, among scan-instances with 1–19 returns and among returns at least 20 m away.

| Model | AP from strict | 0.01–0.1% | 0.1–1% | Missed at 1% | Dev | Rest | Confident TP / FP | Small TP / objects | Far TP / objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 461 / 1527 | 2474 / 397 | 18 / 10 |
| additive | 0.709 | 0.623 | 0.223 | 0.010 | 0.206 | 1.359 | 493 / 1843 | 2576 / 431 | 42 / 20 |
| context | 0.652 | 1.120 | 0.382 | 0.009 | 0.247 | 1.917 | 538 / 1875 | 2568 / 412 | 38 / 17 |
| shared | 0.284 | 0.914 | 0.514 | 0.040 | 0.205 | 1.547 | 497 / 2270 | 2721 / 415 | 36 / 12 |
| independent | 0.519 | 1.403 | 0.665 | 0.039 | 0.296 | 2.330 | 525 / 2200 | 2589 / 393 | 32 / 12 |
| shared-hard | 0.420 | 0.878 | 0.379 | 0.021 | 0.202 | 1.495 | 495 / 2249 | 2728 / 438 | 38 / 13 |
| uncoupled | 0.570 | 1.344 | 0.629 | 0.040 | 0.286 | 2.297 | 532 / 2119 | 2637 / 400 | 35 / 14 |

The shared model gains 1.75 AP points against SERVE. Only 0.04 comes from returns SERVE missed at a 1% false-positive rate. Its 36 net additional confident hits cost 743 additional confident false alarms at strict matched overall budgets. At the separate normal cutoff it covers 47 fewer scan-instances than SERVE (2,159 vs 2,206). These are material constraints on a claim of preservation.

Sharing weights and forcing agreement are separable. Withdrawing the set update at fixed weights adds 0.83 AP points and 523 strict hits but loses 11 net objects. The independent fit similarly gains 0.87 points and 398 hits while losing 21 net objects against the shared fit. Neither AP interval excludes zero. The effect of learned spatial masks is clearer on strict object coverage, with 44 net losses against deterministic masks. Evidence for useful shared features does not establish a benefit from a single compulsory assignment. Keep the forecasts as controls. Discard the strong coupling claim and do not promote an intervention using these rankings.

## Controlling normal change within one scene

**Discard both measures of change as direct loss targets for the scalar.** At `c903b37` the allocation test in [the protocol](../program.md#why-does-the-repeated-observation-link-fail-outside-206) removed offsets within scan, range band and actual known class. There were 190,051, 53,365 and 19,475 matched queries in groups large enough to compare. Units are $10^{-4}$ nats per included observation. The last column compares the joint model with confidence alone (four-file 95% intervals).

| Outcome | Drive | Confidence | Energy | Both | Additional gain |
| --- | --- | ---: | ---: | ---: | ---: |
| Row replacement | 206 | 0.643 | 1.705 | 1.710 | 1.067 [0.391, 1.702] |
| | 201 | 2.079 | 1.656 | 1.475 | −0.604 [−1.762, 0.351] |
| | 34 | 6.652 | 1.908 | 1.184 | −5.468 [−6.792, −4.305] |
| Physical moment | 206 | 0.243 | 0.995 | 1.027 | 0.784 [0.561, 1.036] |
| | 201 | −0.281 | −0.470 | −0.465 | −0.185 [−0.512, 0.161] |
| | 34 | −1.011 | −0.589 | −0.429 | 0.581 [0.263, 0.916] |

The energy-only derivative of gain at uniform for row replacement was positive on each route (0.00801, 0.00708 and 0.00579). The energy coefficients in the combined training fits were 0.0440 and 0.1617 respectively. The fitted confidence slopes switched sign when energy entered. The conditional link to row replacement survived alone but did not add to confidence on either held-out panel. The energy-only weighted physical score lost even to uniform. There is no basis here for identifying variation with nonmembership. No fit of detector weights used these outcomes. Runtime 10.07 s, one thread. See `energy/conditional.json`.

## Native backward pass

On the first training scan 206/000001 (123,237 actual returns), the gradient-enabled graph and inference gave identical scores. The mean over 925 matched rows had nonzero gradients at the stem (1.789), backbone (18.558), appearance, geometry and joint keys (0.201, 0.00185, 0.000385), both spatial attention layers (3.052, 1.652) and the final projection (1.013). These are Euclidean norms for one projection of the Jacobian. The local encoder, code vectors, scene positions, rows and emission had zero norm at this initialization. Discrete lookups and initially inactive value paths limit what can learn immediately. The probe took 53.20 s inside the interpreter, with 19.18 GB peak allocated, beyond the physical GPU capacity. It applied no optimizer. The first invocation started while the local lint executable failed to resolve. The unmodified probe source was checked with the installed linter and committed at `4b12a7d` during execution.

### Bounding the two-view backward pass

The instrumented full-scan replay of the preceding probe at `8cf4bcb` peaked at 19.351 GB. Backward through the two branches requested different encoder outputs at different times. The first graph still held 10.176 GB when the second began recomputing. Collecting each view's five adjoints before recomputing it kept only one live backward graph. There is no change to the deployed operations, precision, points or stochastic settings.

On the same scan with identical checks, the peak fell to 10.785 GB allocated and 11.677 GB reserved. Elapsed time inside the instrumented pass fell from 65.93 to 8.20 s including loading, compilation and inference replay. The slots, all ordered rows, FP32 scores and final CPU and CUDA generator states matched exactly. All 273 gradient tensors were finite and passed elementwise PyTorch default tolerances. Changing accumulation order differed in 211 tensors by at most $2.69\times10^{-7}$ absolute. Repeating the new pass in a fresh process differed in seven sparse convolution gradients by at most $2.39\times10^{-7}$. This does not promise identical training trajectories. Log checkpoint changes and any sensitivity to independent trials. No earlier detector was trained with the larger allocation.

## Dependence of the scalar on known categories

**Keep the question for a direct experiment.** At `7c9e884`, on real observations from `7ea58ff`, even a permutation matched on scan, distance band and semantic correctness gives much less normalized between-class spread than the actual category labels. The first three numeric columns show the full empirical transport discrepancy. The last three show the excess over the matched reference, split into location and centered distribution shapes. Units are fractions of the within-scan score variance, averaged equally across scans. Intervals use four-file blocks.

| Drive | Observed | Shuffled | Matched | Excess | Mean component | Shape component |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 206 | 0.3138 | 0.0231 | 0.0388 | 0.2750 [0.2608, 0.2892] | 0.2592 [0.2447, 0.2728] | 0.0158 [0.0139, 0.0176] |
| 201 | 0.5040 | 0.0312 | 0.1081 | 0.3959 [0.3406, 0.4513] | 0.3722 [0.3084, 0.4320] | 0.0237 [0.0110, 0.0387] |
| 34 | 0.3112 | 0.0334 | 0.0931 | 0.2181 [0.1836, 0.2505] | 0.1581 [0.1291, 0.1883] | 0.0600 [0.0443, 0.0754] |

Each entry below gives alarms / known points, followed in parentheses by alarms on wrong semantic predictions. A dash indicates no sampled points. Each panel uses its own pooled higher 99th percentile (3.05507, 3.27879 and 1.46211). These describe the composition of the high ranks, independent of the deployed operating cutoff.

| Known category | Train 206 | Selection 201 | Transfer 34 |
| --- | ---: | ---: | ---: |
| Car | 411 / 22,738 (193) | 14 / 1,012 (6) | 8 / 676 (1) |
| Bicycle | 9 / 9 (0) | 2 / 2 (2) | — |
| Motorcycle | 65 / 65 (2) | — | — |
| Truck | 758 / 2,545 (37) | 287 / 977 (162) | 6 / 62 (1) |
| Other vehicle | 388 / 405 (2) | — | 8 / 9 (6) |
| Person | 295 / 374 (8) | 204 / 419 (6) | — |
| Bicyclist | — | — | — |
| Motorcyclist | 26 / 26 (2) | — | — |
| Road | 1835 / 137,049 (1076) | 96 / 22,869 (59) | 22 / 13,479 (18) |
| Parking | — | 8 / 1,021 (8) | — |
| Sidewalk | 112 / 12,609 (43) | 214 / 23,944 (122) | 1 / 379 (1) |
| Other ground | 18 / 615 (7) | — | 7 / 705 (7) |
| Building | 1933 / 345,508 (1124) | 71 / 22,534 (63) | 100 / 3,569 (89) |
| Fence | 497 / 53,921 (275) | 168 / 3,454 (104) | 40 / 852 (27) |
| Vegetation | 999 / 180,083 (907) | 26 / 40,236 (20) | 282 / 22,589 (241) |
| Trunk | 153 / 27,835 (86) | 9 / 1,461 (5) | 20 / 603 (16) |
| Terrain | 260 / 11,737 (107) | 110 / 4,628 (91) | 140 / 22,055 (74) |
| Pole | 245 / 4,684 (41) | 15 / 686 (9) | 18 / 419 (7) |
| Traffic sign | 24 / 2,613 (11) | 12 / 398 (10) | 3 / 139 (2) |
| All | 8,028 / 802,816 (3,921) | 1,236 / 123,641 (667) | 655 / 65,536 (490) |

On 201, 198 of 204 flagged person returns were classified correctly. On 34 vegetation accounted for the most false alarms on misclassified points and there were no sampled pedestrians. The 206 support for several categories is very small. A general shift between classes recurs across drives. The identity and severity of the most affected groups do not necessarily repeat. Neither exchangeability of individual points nor constant observation quality is plausible, so the permutations are descriptive.

A direct pairwise calculation of squared quantile distances reproduced the barycenter result and its mean component on five 206 scans to within $10^{-13}$. The derivative against a smooth function of each actual score agreed with centered finite differences to within $6\times10^{-11}$. Translation and scale directions were orthogonal to the score gradients. Reversing the order of observations preserved the gradients after undoing the permutation. A single observed class had zero penalty. A constant score was rejected. The diagnostic used one CPU thread for 20.98 s, 1,220,932 KiB peak RSS. The per-class numbers of files, errors and all controls are in `energy/coverage.json`.

## Experiment 4 on normal observations and Dev

### Can the center predict later reference identities?

At `08df7f0` the initialized retention model reproduced the 17,953 calibration slots, every ordered identity, the intermediate measurements, the scores and the 268,038 threshold alarms on the 192 development scans. That comparison used the 22,825,494 real returns in the cached observations with the live path checked on 125/000003. Before the full run all four exported comparisons reproduced the 125,458 real scores and 102,321 eligible scores of that same scan. The 104,561-parameter fit used the frozen point encoder and separate permutations of 802,816 training points and 190,911 registered observations.

Normal STU 201 selection used 123,641 mapped centers, 967,021 determined neighbor relations and 53,574 measured pairs. The last column is the release parameter, outside the six terms of the objective.

| Updates | Total | Feature | Shape | Region | Scene | Retention | Conditional | Release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10.37936 | 0.21106 | 1.78991 | 0.02310 | 4.17442 | 0.49985 | 3.68101 | 0.00000 |
| 1024 | 9.19538 | 0.16841 | 1.71140 | 0.01059 | 4.19832 | 0.27108 | 2.83558 | 0.57608 |
| 4096 | 9.07910 | 0.16733 | 1.67736 | 0.00994 | 4.20061 | 0.23837 | 2.78550 | 0.93046 |
| 8192 | 9.02420 | 0.16483 | 1.66972 | 0.00993 | 4.18292 | 0.23668 | 2.76012 | 1.27440 |

The normal criterion selected 8,192. Fitting took 76.28 s with 2.62 GB peak allocation. At the fitted weights, conditional likelihood reached both queries, shape reached both queries and the scene, and the region target reached the scene and region projection. Changing the withheld local code did not affect reference surprise, retention, region context or predicted features. Center and scene input interventions separately left the other explicit predictor unchanged. The encoder can carry indirect context.

| Normal observations | STU 201 | CUDAL 34 |
| --- | ---: | ---: |
| Matched points | 53,574 | 19,594 |
| Zero probabilities on true later IDs with the original set | 107,116 / 214,296 | 36,596 / 78,376 |
| Zero probabilities with the fitted center or product | 0 | 0 |
| Actual fraction retained | 0.50015 | 0.53307 |
| Retention estimate | 0.53729 | 0.55246 |
| Mean posterior mass on that set under the product | 0.60699 | 0.62528 |
| Retention Brier, linear | 0.23490 | 0.23900 |
| Retention Brier, fitted | 0.23668 | 0.24085 |
| ID log loss, scene | 4.18292 | 4.29617 |
| ID log loss, center with constant retention | 3.45539 | 3.43122 |
| ID log loss, fitted center | 3.42564 | 3.41503 |
| ID log loss, product | 3.88572 | 3.93258 |
| Shape log loss, original set | 1.83322 | 2.89468 |
| Shape log loss, constant retention | 1.67923 | 2.52385 |
| Shape log loss, fitted | 1.66972 | 2.51948 |

Differences subtract the second loss from the first. Negative values favor the first forecast. The 95% intervals resample four consecutive file pairs as one block. Shape uses all normal centers. ID and set comparisons use the registered pairs.

| Comparison | STU 201 | CUDAL 34 |
| --- | ---: | ---: |
| retention brier vs constant brier | −0.01438 [−0.01657, −0.01225] | −0.00805 [−0.01151, −0.00459] |
| retention brier vs linear brier | 0.00177 [0.00079, 0.00270] | 0.00185 [0.00095, 0.00281] |
| center identity vs constant identity | −0.02975 [−0.03445, −0.02521] | −0.01620 [−0.02355, −0.00896] |
| center identity vs scene identity | −0.75728 [−0.81839, −0.69283] | −0.88115 [−0.94246, −0.82019] |
| product identity vs center identity | 0.46008 [0.40773, 0.52056] | 0.51755 [0.46251, 0.57844] |
| product identity vs scene identity | −0.29719 [−0.35012, −0.23452] | −0.36359 [−0.45369, −0.28090] |
| product set vs center set | −0.00495 [−0.03578, 0.02614] | −0.01104 [−0.02901, 0.00794] |
| product set vs scene set | −0.80492 [−0.84903, −0.75465] | −0.88675 [−0.94444, −0.82991] |
| shape vs constant | −0.00951 [−0.01163, −0.00720] | −0.00437 [−0.00612, −0.00246] |
| shape vs fixed-set | −0.16350 [−0.17922, −0.14837] | −0.37519 [−0.39472, −0.35686] |

**Keep the conditional forecast evidence. Discard the product claim.** A center query can predict an individual later row better than the scene and the constant-retention model. The prior-adjusted product is considerably less accurate than the center, even when performance on the observed set looks similar. A smaller linear model predicts the retained fraction better. Much of the gain in local code prediction already occurs at constant retention. An ability to cover more plausible normal alternatives does not establish that suppressing evidence against the current set is safe.

### Does better prediction rescue strict alarms?

The following exposed development comparisons use the same 18,896,229 inliers and 8,450 unknowns on 14 drives. Detection uses the separately calibrated E, C and L distributions. The last column uses a cutoff from STU 201 on 2,304,711 normal returns.

| Model | AP | AUROC | FPR95 | 0.01% hits / objects | 0.1% | 1% | Normal cutoff TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 45.6691 | 98.8034 | 5.3612 | 3,556 / 105 | 5,380 / 149 | 7,462 / 220 | 6,982 / 97,695 |
| additive | 48.2351 | 98.8069 | 5.3561 | 3,783 / 117 | 5,404 / 158 | 7,463 / 221 | 6,993 / 99,112 |
| context | 49.6953 | 98.8005 | 5.3307 | 3,760 / 114 | 5,502 / 158 | 7,443 / 217 | 6,963 / 94,825 |
| shared | 49.4693 | 98.8638 | 5.0225 | 3,679 / 111 | 5,515 / 157 | 7,507 / 212 | 6,990 / 94,555 |
| retention-hard | 48.4078 | 98.8196 | 5.2753 | 3,433 / 109 | 5,449 / 157 | 7,452 / 216 | 6,947 / 96,347 |
| retention-max | 46.8138 | 98.8220 | 5.2382 | 3,531 / 102 | 5,426 / 152 | 7,466 / 216 | 6,965 / 93,845 |
| retention | 48.4650 | 98.8581 | 4.9921 | 3,459 / 103 | 5,480 / 153 | 7,478 / 213 | 6,943 / 94,860 |
| constant | 48.6666 | 98.8572 | 5.0009 | 3,499 / 103 | 5,489 / 153 | 7,477 / 213 | 6,944 / 94,917 |
| fixed-set | 48.8285 | 98.8585 | 4.9740 | 3,697 / 106 | 5,558 / 154 | 7,486 / 213 | 6,961 / 95,405 |

| Contrast | AP change | Strict point recall change | Strict object recall change | Points gained / lost | Objects gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| retention vs paper | 2.80 [0.55, 7.80] | −1.15 [−6.78, 3.13] | −0.73 [−6.25, 2.91] | 268 / 365 | 6 / 8 |
| retention vs additive | 0.23 [−1.93, 4.82] | −3.83 [−7.92, −0.18] | −5.13 [−10.72, −2.41] | 152 / 476 | 1 / 15 |
| retention vs context | −1.23 [−3.20, 1.49] | −3.56 [−9.56, 0.14] | −4.03 [−9.96, −0.71] | 144 / 445 | 2 / 13 |
| retention vs shared | −1.00 [−3.62, 0.21] | −2.60 [−9.79, 0.64] | −2.93 [−9.90, 0.82] | 125 / 345 | 2 / 10 |
| retention vs constant | −0.20 [−0.44, 0.06] | −0.47 [−1.80, 0.53] | 0.00 [−1.71, 1.07] | 4 / 44 | 0 / 0 |
| retention vs fixed-set | −0.36 [−1.50, 1.53] | −2.82 [−7.95, 0.18] | −1.10 [−5.29, 1.38] | 88 / 326 | 3 / 6 |
| retention vs retention-hard | 0.06 [−0.38, 0.34] | 0.31 [−0.40, 0.93] | −2.20 [−4.05, 0.31] | 117 / 91 | 0 / 6 |
| constant vs fixed-set | −0.16 [−1.15, 1.55] | −2.34 [−6.68, 0.34] | −1.10 [−5.35, 1.57] | 94 / 292 | 3 / 6 |
| retention-max vs paper | 1.14 [−0.55, 4.55] | −0.30 [−1.66, 2.39] | −1.10 [−3.58, 1.17] | 105 / 130 | 1 / 4 |
| retention-hard vs retention-max | 1.59 [0.33, 3.89] | −1.16 [−7.49, 2.57] | 2.56 [−3.85, 5.14] | 195 / 293 | 8 / 1 |

Unchanged STU cutoffs on the 2,828,996 known observations of drive 34 give the following errors. The macro rate gives equal weight to each present class.

| Model | STU threshold | Alarms | All known | Macro | Host correct | Host wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| paper | 3.38604 | 1,160 | 0.04100% | 0.46190% | 0.00340% | 0.14693% |
| additive | 3.39970 | 1,363 | 0.04818% | 0.48104% | 0.00762% | 0.16244% |
| context | 3.41131 | 1,393 | 0.04924% | 0.31690% | 0.00695% | 0.16838% |
| shared | 3.43167 | 1,294 | 0.04574% | 0.30669% | 0.00551% | 0.15907% |
| retention-hard | 3.42623 | 1,448 | 0.05118% | 0.56208% | 0.00589% | 0.17877% |
| retention-max | 3.40461 | 1,226 | 0.04334% | 0.44761% | 0.00311% | 0.15664% |
| retention | 3.42007 | 1,390 | 0.04913% | 0.55967% | 0.00570% | 0.17148% |
| constant | 3.42044 | 1,393 | 0.04924% | 0.56062% | 0.00580% | 0.17162% |
| fixed-set | 3.42469 | 1,382 | 0.04885% | 0.43284% | 0.00762% | 0.16500% |

The primary model recovers 268 strict returns and loses 365 relative to SERVE. Allowing the posterior to put weight outside the inherited set costs 238 net strict hits relative to the fixed-set comparison. Holding retention constant recovers 40 net hits while detecting the same objects. On the normal transfer panel the primary model raises 230 more false alerts than SERVE and 8 more than the fixed-set control. This supports proceeding with the registered full evaluation without promoting the new forecast to an anomaly decision. Development took 393 s elapsed including startup and calibration, with 1.92 GB peak allocation.

## Enrollment coverage of actual known returns

[Protocol 45655ff](../program.md#does-the-distribution-of-reference-points-matter) uses the 512 paired joint observations, distinct from the two marginal prototype banks. Replaying the eligible slots and labels with the historical reader reproduced the 4,096 draws and the 512 ordered selections. The original pool contained eight truck points, one other vehicle and no person. Among the final rows there were 227 building, 108 road and 95 vegetation measurements, but no truck, other vehicle or person. The full original row identities, supplement class counts and measured values are in `assets/runs/atg/energy/enrollment.json`.

Compare 68 extra measured references under three policies, keeping all original rows. Evaluate the directions only. Each entry gives the mean fourth distance and percent of queries sharing a category with their nearest joint row. “Missing” means absent from the 512 but available in the 206 training sample. “Absent” means absent even from the training sample. “Host wrong” includes only actual inliers. Random policies average eight draws.

| Inliers | Points / files | Original | Uniform | Greedy | By class |
| --- | ---: | ---: | ---: | ---: | ---: |
| 201 all | 123,641 / 64 | 0.09147 / 81.25 | 0.08834 / 81.50 | 0.08856 / 81.69 | 0.08041 / 82.06 |
| 201 missing | 1,398 / 59 | 0.48087 / 0.00 | 0.46701 / 7.85 | 0.33002 / 43.63 | 0.23124 / 52.49 |
| 201 represented | 121,222 / 64 | 0.08711 / 82.87 | 0.08408 / 83.03 | 0.08589 / 82.82 | 0.07872 / 83.09 |
| 201 absent | 1,021 / 23 | 0.07613 / 0.00 | 0.07499 / 0.00 | 0.07490 / 0.00 | 0.07507 / 0.00 |
| 201 host wrong | 14,508 / 64 | 0.14880 / 21.35 | 0.14453 / 21.42 | 0.14018 / 21.54 | 0.13311 / 19.14 |
| 34 all | 65,536 / 32 | 0.11870 / 71.26 | 0.11368 / 71.65 | 0.11724 / 71.22 | 0.10750 / 71.05 |
| 34 missing | 776 / 25 | 0.12365 / 0.00 | 0.11949 / 1.88 | 0.10651 / 4.64 | 0.09537 / 6.99 |
| 34 represented | 64,760 / 32 | 0.11864 / 72.12 | 0.11361 / 72.48 | 0.11737 / 72.02 | 0.10765 / 71.82 |
| 34 host wrong | 17,164 / 32 | 0.14840 / 23.84 | 0.14445 / 23.72 | 0.14440 / 23.62 | 0.13841 / 22.07 |

Paired differences subtract the named control from the by-class policy. Intervals resample four-file blocks within one route after averaging over draws. They do not account for new draws or between-route uncertainty.

| Inliers | Control | Fourth distance | Same origin (percentage points) |
| --- | --- | ---: | ---: |
| 201 all | uniform | −0.00792 [−0.00994, −0.00589] | 0.56 [0.19, 0.90] |
| 201 all | greedy | −0.00815 [−0.00968, −0.00642] | 0.37 [0.08, 0.62] |
| 201 missing | uniform | −0.23577 [−0.42585, −0.16526] | 44.64 [31.88, 74.84] |
| 201 missing | greedy | −0.09878 [−0.16659, −0.07097] | 8.85 [7.12, 11.21] |
| 201 host wrong | uniform | −0.01142 [−0.01381, −0.00939] | −2.28 [−3.25, −1.50] |
| 201 host wrong | greedy | −0.00707 [−0.00813, −0.00595] | −2.40 [−3.62, −1.51] |
| 34 all | uniform | −0.00618 [−0.00738, −0.00509] | −0.60 [−0.75, −0.45] |
| 34 all | greedy | −0.00974 [−0.01140, −0.00839] | −0.17 [−0.30, −0.04] |
| 34 missing | uniform | −0.02412 [−0.06742, −0.00489] | 5.11 [0.72, 15.79] |
| 34 missing | greedy | −0.01114 [−0.03030, −0.00380] | 2.35 [0.15, 7.64] |
| 34 host wrong | uniform | −0.00604 [−0.00865, −0.00427] | −1.66 [−2.11, −1.30] |
| 34 host wrong | greedy | −0.00599 [−0.00810, −0.00438] | −1.55 [−2.02, −1.09] |

The missing group in 201 includes 977 truck, 419 person and two bicycle returns. The nearest-origin standard deviation across eight draws is 10.48 points for uniform and 3.73 for by-class sampling. The analogous values on 34 are 2.41 and 0.44. Of the 776 missing observations there, 705 are other ground and 701 of these are misclassified. Rare known directions can lack examples in memory, but sharing a semantic origin is a poor universal criterion. On both routes the by-class policy shortens distances for known errors while reducing their origin agreement. The overall origin agreement also falls on 34. Adding a predicted-category filter would make precisely these cases hard to explain.

| Route | Category | Original rows | Returns | Uniform fourth | By class fourth | Uniform origin % | By class origin % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 201 | Car | 13 | 1,012 | 0.06817 | 0.06443 | 99.53 | 98.64 |
| 201 | Bicycle | 0 | 2 | 0.70593 | 0.44406 | 0.00 | 0.00 |
| 201 | Truck | 0 | 977 | 0.35325 | 0.23459 | 11.23 | 34.75 |
| 201 | Person | 0 | 419 | 0.73111 | 0.22239 | 0.00 | 94.09 |
| 201 | Road | 108 | 22,869 | 0.04857 | 0.04814 | 97.68 | 97.10 |
| 201 | Parking | 0 | 1,021 | 0.07499 | 0.07507 | 0.00 | 0.00 |
| 201 | Sidewalk | 10 | 23,944 | 0.10310 | 0.08496 | 40.52 | 42.86 |
| 201 | Building | 227 | 22,534 | 0.09736 | 0.09786 | 95.85 | 95.43 |
| 201 | Fence | 31 | 3,454 | 0.20811 | 0.20312 | 73.99 | 73.18 |
| 201 | Vegetation | 95 | 40,236 | 0.05314 | 0.05444 | 95.35 | 94.41 |
| 201 | Trunk | 17 | 1,461 | 0.10564 | 0.10115 | 50.57 | 53.33 |
| 201 | Terrain | 6 | 4,628 | 0.21602 | 0.19041 | 79.40 | 80.50 |
| 201 | Pole | 4 | 686 | 0.31520 | 0.20826 | 75.95 | 72.87 |
| 201 | Traffic sign | 1 | 398 | 0.30990 | 0.18309 | 39.23 | 59.80 |
| 34 | Car | 13 | 676 | 0.07905 | 0.07533 | 98.21 | 97.58 |
| 34 | Truck | 0 | 62 | 0.49213 | 0.23970 | 23.39 | 80.04 |
| 34 | Other vehicle | 0 | 9 | 0.55114 | 0.41239 | 0.00 | 26.39 |
| 34 | Road | 108 | 13,479 | 0.05887 | 0.05877 | 96.21 | 96.06 |
| 34 | Sidewalk | 10 | 379 | 0.11814 | 0.10835 | 35.46 | 39.54 |
| 34 | Other ground | 0 | 705 | 0.08121 | 0.07863 | 0.02 | 0.32 |
| 34 | Building | 227 | 3,569 | 0.11626 | 0.11277 | 77.66 | 75.92 |
| 34 | Fence | 31 | 852 | 0.17078 | 0.16447 | 83.19 | 82.69 |
| 34 | Vegetation | 95 | 22,589 | 0.09502 | 0.09458 | 79.48 | 77.65 |
| 34 | Trunk | 17 | 603 | 0.16138 | 0.15770 | 54.39 | 60.20 |
| 34 | Terrain | 6 | 22,055 | 0.15850 | 0.14470 | 50.27 | 50.24 |
| 34 | Pole | 4 | 419 | 0.29349 | 0.21689 | 67.66 | 67.75 |
| 34 | Traffic sign | 1 | 139 | 0.30775 | 0.21944 | 29.77 | 49.55 |

On missing categories the mean nearest appearance distance changes by −0.38406 (201) and −0.02761 (34) relative to uniform. For geometry the changes are only −0.00054 and −0.00014. The joint excess over the mean of the separate minima changes by −0.02413 [−0.05333, −0.00986] and −0.00229 [−0.01021, 0.00037]. The small numerical scale of geometry in this particular comparison does not measure its contribution after whitening or in the fine-structure predictor.

**Keep the coverage result.** Both parts of the missing-category test improve against both equal-budget controls. This is evidence for investigating the allocation of template capacity inside the model. It does not show that a larger detector bank improves detection, nor that matching a class name is necessary for support. The CPU experiment took 52.81 s with one worker and 2,482,520 KiB peak RSS. Direct checks verified the greedy indices, merged order, distances and origin on a subset of real measurements.

## Influence of a measured reference on each query

[Mechanism study 372b447](../program.md#can-a-point-learn-how-much-support-a-reference-supplies) kept the same 271 fitting files (555,008 returns) after removing all files used for either supplement. All initial values matched the exact original fourth distance. A direct integral over all 580 ordered rows reproduced the reduced calculation within $10^{-13}$ on 127 real points of frame 206/1. An independent forward difference adding small positive weights at the zero boundary gave −0.411446693040 versus −0.411446693030 from autograd. All eight draws under both policies retained their original source indices after extracting the shared sampler.

Mass is averaged over supplementary rows closer than the fourth original distance. D is the mean normalized inlier discrepancy across files. The next columns are mean fourth distances over each group and the overall 99th percentile. The contrasts subtract the named comparison from the query model and use paired four-file intervals. See `energy/allocation.json` for the exact selections, coefficients, score quantiles and remaining comparisons.

| Enrollment | Route | Mass rule | Mean mass | D | All | Missing | Errors | p99 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 201 | zero | 0.00000 | 0.61869 | 0.09147 | 0.48087 | 0.14880 | 0.48201 |
| uniform | 201 | unit | 1.00000 | 0.62262 | 0.08932 | 0.47478 | 0.14574 | 0.47449 |
| uniform | 201 | shared | 0.00000 | 0.61869 | 0.09147 | 0.48087 | 0.14880 | 0.48201 |
| uniform | 201 | bias | 0.16958 | 0.61752 | 0.09119 | 0.47518 | 0.14849 | 0.47763 |
| uniform | 201 | query | 0.32947 | 0.61785 | 0.09099 | 0.47527 | 0.14838 | 0.47749 |
| uniform | 34 | zero | 0.00000 | 0.44869 | 0.11870 | 0.12365 | 0.14840 | 0.40420 |
| uniform | 34 | unit | 1.00000 | 0.44561 | 0.11544 | 0.12063 | 0.14486 | 0.39786 |
| uniform | 34 | shared | 0.00000 | 0.44869 | 0.11870 | 0.12365 | 0.14840 | 0.40420 |
| uniform | 34 | bias | 0.13270 | 0.44808 | 0.11850 | 0.12141 | 0.14829 | 0.40405 |
| uniform | 34 | query | 0.27080 | 0.44804 | 0.11837 | 0.12142 | 0.14822 | 0.40381 |
| balanced | 201 | zero | 0.00000 | 0.61869 | 0.09147 | 0.48087 | 0.14880 | 0.48201 |
| balanced | 201 | unit | 1.00000 | 0.49647 | 0.07995 | 0.24996 | 0.13399 | 0.36285 |
| balanced | 201 | shared | 1.00000 | 0.49647 | 0.07995 | 0.24996 | 0.13399 | 0.36285 |
| balanced | 201 | bias | 0.58708 | 0.57292 | 0.08387 | 0.42334 | 0.14405 | 0.42997 |
| balanced | 201 | query | 0.66679 | 0.57209 | 0.08365 | 0.42101 | 0.14369 | 0.43028 |
| balanced | 34 | zero | 0.00000 | 0.44869 | 0.11870 | 0.12365 | 0.14840 | 0.40420 |
| balanced | 34 | unit | 1.00000 | 0.41761 | 0.10957 | 0.10761 | 0.13982 | 0.33794 |
| balanced | 34 | shared | 1.00000 | 0.41761 | 0.10957 | 0.10761 | 0.13982 | 0.33794 |
| balanced | 34 | bias | 0.42224 | 0.40982 | 0.11248 | 0.11084 | 0.14431 | 0.37670 |
| balanced | 34 | query | 0.42767 | 0.41066 | 0.11252 | 0.11055 | 0.14441 | 0.37800 |

| Enrollment | Route | Subtract from query | Change in D | Change in distance on missing classes |
| --- | --- | --- | ---: | ---: |
| uniform | 201 | zero | −0.00084 [−0.00199, 0.00026] | −0.00560 [−0.00789, −0.00094] |
| uniform | 201 | unit | −0.00477 [−0.00623, −0.00315] | 0.00049 [0.00023, 0.00081] |
| uniform | 201 | shared | −0.00084 [−0.00199, 0.00026] | −0.00560 [−0.00789, −0.00094] |
| uniform | 201 | bias | 0.00033 [0.00012, 0.00059] | 0.00009 [0.00000, 0.00014] |
| uniform | 34 | zero | −0.00065 [−0.00295, 0.00184] | −0.00224 [−0.00742, 0.00000] |
| uniform | 34 | unit | 0.00243 [−0.00008, 0.00512] | 0.00079 [0.00027, 0.00242] |
| uniform | 34 | shared | −0.00065 [−0.00295, 0.00184] | −0.00224 [−0.00742, 0.00000] |
| uniform | 34 | bias | −0.00004 [−0.00036, 0.00023] | 0.00000 [−0.00000, 0.00002] |
| balanced | 201 | zero | −0.04661 [−0.05744, −0.03481] | −0.05986 [−0.07134, −0.03601] |
| balanced | 201 | unit | 0.07561 [0.04688, 0.10589] | 0.17105 [0.08168, 0.40068] |
| balanced | 201 | shared | 0.07561 [0.04688, 0.10589] | 0.17105 [0.08168, 0.40068] |
| balanced | 201 | bias | −0.00083 [−0.00172, −0.00015] | −0.00233 [−0.00470, −0.00088] |
| balanced | 34 | zero | −0.03803 [−0.04586, −0.02993] | −0.01310 [−0.03515, −0.00262] |
| balanced | 34 | unit | −0.00695 [−0.00948, −0.00472] | 0.00294 [0.00127, 0.00705] |
| balanced | 34 | shared | −0.00695 [−0.00948, −0.00472] | 0.00294 [0.00127, 0.00705] |
| balanced | 34 | bias | 0.00084 [0.00022, 0.00165] | −0.00029 [−0.00069, −0.00010] |

**Discard the claimed conditional gain.** Against a fitted bias the by-class query reduces D on 201 but increases it on 34. Using the by-class additions at unit mass already reduces D on both routes. The query model covers the missing categories on 201 much less well than that simple control. Fixing the draw matters. The uniform sample gives no comparable gain. The fits and both panels took 53.01 s with one CPU worker, 2,471,696 KiB peak RSS.

There is a loss of gradient at the boundary. The shared raw mass ends at −0.07178 under uniform sampling and 1.07018 under by-class sampling. In the latter arm 38 of 68 fitted biases are at or below zero and 16 at or above one. All four person biases are negative. The query fit gives zero effective mass to all four person entries on the person training observations. Clipping an output that already left the interval supplies no derivative there, even when a future query would have benefited. The result does not distinguish poor optimization at zero from a lack of conditional information.

### Can the four person references recover?

**Keep the boundary diagnosis. Discard the claim of added query benefit.** The [projection comparison](../program.md#can-inactive-templates-recover-from-a-first-update) at `84e7f69` used the same 271 files, source indices and initial predictions. The unchanged controls reproduced the original observations. The analytic projection was checked against numerical minimization on all 68 fitted mass vectors plus five boundary cases. Squared-distance differences were below $10^{-14}$ and applying the projection twice left the weights unchanged within the same tolerance. The repetition took 52.28 s with one CPU worker, 2,472,488 KiB peak RSS.

All four by-class person keys remained available after the change. Their mean mass on the 258 fitting person queries was 0.91569 and on the 419 person observations of 201 it was 0.91220, compared with zero on both samples before. Mass on an available reference does not imply that the attention window reached it. The active scalar reached one on the by-class keys and zero on the uniform keys. The conditional estimate was worse than the bias fit on both panels and for both draws. Redistribution by a separate query head is unsupported here. Do not add such a head to the network. The sample composition and the ability to activate references matter even when the additional query parameters do not help.

| Enrollment | Route | Mass rule | Mean mass | D | All | Missing | Errors | p99 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform | 201 | zero | 0.00000 | 0.61869 | 0.09147 | 0.48087 | 0.14880 | 0.48201 |
| uniform | 201 | unit | 1.00000 | 0.62262 | 0.08932 | 0.47478 | 0.14574 | 0.47449 |
| uniform | 201 | shared | 0.00000 | 0.61869 | 0.09147 | 0.48087 | 0.14880 | 0.48201 |
| uniform | 201 | bias | 0.17387 | 0.61751 | 0.09116 | 0.47518 | 0.14836 | 0.47731 |
| uniform | 201 | query | 0.32073 | 0.61847 | 0.09091 | 0.47570 | 0.14809 | 0.47793 |
| uniform | 34 | zero | 0.00000 | 0.44869 | 0.11870 | 0.12365 | 0.14840 | 0.40420 |
| uniform | 34 | unit | 1.00000 | 0.44561 | 0.11544 | 0.12063 | 0.14486 | 0.39786 |
| uniform | 34 | shared | 0.00000 | 0.44869 | 0.11870 | 0.12365 | 0.14840 | 0.40420 |
| uniform | 34 | bias | 0.13985 | 0.44809 | 0.11846 | 0.12141 | 0.14821 | 0.40381 |
| uniform | 34 | query | 0.27440 | 0.44832 | 0.11804 | 0.12147 | 0.14783 | 0.40234 |
| balanced | 201 | zero | 0.00000 | 0.61869 | 0.09147 | 0.48087 | 0.14880 | 0.48201 |
| balanced | 201 | unit | 1.00000 | 0.49647 | 0.07995 | 0.24996 | 0.13399 | 0.36285 |
| balanced | 201 | shared | 1.00000 | 0.49647 | 0.07995 | 0.24996 | 0.13399 | 0.36285 |
| balanced | 201 | bias | 0.71560 | 0.49871 | 0.08088 | 0.25907 | 0.13721 | 0.37162 |
| balanced | 201 | query | 0.76425 | 0.50561 | 0.08120 | 0.28341 | 0.13660 | 0.37465 |
| balanced | 34 | zero | 0.00000 | 0.44869 | 0.11870 | 0.12365 | 0.14840 | 0.40420 |
| balanced | 34 | unit | 1.00000 | 0.41761 | 0.10957 | 0.10761 | 0.13982 | 0.33794 |
| balanced | 34 | shared | 1.00000 | 0.41761 | 0.10957 | 0.10761 | 0.13982 | 0.33794 |
| balanced | 34 | bias | 0.70965 | 0.41444 | 0.11055 | 0.10829 | 0.14124 | 0.34844 |
| balanced | 34 | query | 0.69880 | 0.41843 | 0.11092 | 0.10899 | 0.14140 | 0.35059 |

| Enrollment | Route | Subtract from query | Change in D | Change in distance on missing classes |
| --- | --- | --- | ---: | ---: |
| uniform | 201 | zero | −0.00023 [−0.00125, 0.00077] | −0.00517 [−0.00728, −0.00088] |
| uniform | 201 | unit | −0.00415 [−0.00553, −0.00259] | 0.00092 [0.00044, 0.00119] |
| uniform | 201 | shared | −0.00023 [−0.00125, 0.00077] | −0.00517 [−0.00728, −0.00088] |
| uniform | 201 | bias | 0.00096 [0.00072, 0.00119] | 0.00052 [0.00009, 0.00076] |
| uniform | 34 | zero | −0.00037 [−0.00191, 0.00158] | −0.00218 [−0.00711, −0.00036] |
| uniform | 34 | unit | 0.00271 [0.00074, 0.00490] | 0.00084 [0.00029, 0.00227] |
| uniform | 34 | shared | −0.00037 [−0.00191, 0.00158] | −0.00218 [−0.00711, −0.00036] |
| uniform | 34 | bias | 0.00023 [−0.00054, 0.00111] | 0.00006 [−0.00025, 0.00037] |
| balanced | 201 | zero | −0.11308 [−0.13811, −0.09059] | −0.19746 [−0.37408, −0.13207] |
| balanced | 201 | unit | 0.00914 [0.00544, 0.01401] | 0.03346 [0.01857, 0.06877] |
| balanced | 201 | shared | 0.00914 [0.00544, 0.01401] | 0.03346 [0.01857, 0.06877] |
| balanced | 201 | bias | 0.00691 [0.00041, 0.01318] | 0.02434 [0.00892, 0.05743] |
| balanced | 34 | zero | −0.03026 [−0.03680, −0.02274] | −0.01466 [−0.03817, −0.00393] |
| balanced | 34 | unit | 0.00082 [−0.00029, 0.00197] | 0.00137 [0.00052, 0.00319] |
| balanced | 34 | shared | 0.00082 [−0.00029, 0.00197] | 0.00137 [0.00052, 0.00319] |
| balanced | 34 | bias | 0.00399 [0.00295, 0.00518] | 0.00069 [0.00016, 0.00198] |
