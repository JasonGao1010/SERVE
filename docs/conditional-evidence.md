# Conditional evidence in normal revisits and anomaly ranking

## Comparisons fixed before scoring

The predictive question is whether the strength and arrangement of the observed LiDAR returns improve prediction of a different scan after accounting for the number of measurements and the number of departures from the plane. The detection question is which evidence paths of the deployed 48.0015% AP function affect its existing ranking at fixed weights. These questions use different targets and populations.

**Normal confirmation.** Reuse only the 9,410 fit centers of the original witness study. The new read-only targets are sequence-206 frames 9, 19, 79, 89, 149, 159, 219, 229, 289 and 299. For each target at time $t$, the input is $t-1$ and the third registration witness is $t-2$. All ten ten-frame blocks were absent from the earlier two witness evaluations and their learner fit. Each input contributes six deterministic crop centers. Apply the existing closed three-scan surface check to the actual times and score second-scan annular sectors in the input sensor's axes. Earlier triangles used a later third witness. The target remains one scan after the input. Earlier projects and the frozen semantic host had exposure to sequence 206. This is a disjoint test for this predictive study within one drive.

The physical reference estimates a separate fit probability by quadrant and first-scan $(n,k)$, where $n$ is the number of available returns (at most four) and $k$ counts departures greater than 0.15 m. Confirm it against the coarse state on the new data. Use the same 16 selected neighbors throughout. A fixed secondary physical control adds just two continuous measurements to the count logit. Measure the share of returns close to the 0.15 m boundary on its lower side and how far positive departures extend past it, cap each contribution at 0.05 m, and center both features within their fit quadrant/count cell. Fit two coefficients on the original fit outcomes. This probes within-count structure with a low-parameter estimator and the same product distribution as the empirical count control.

Compare six conditional learners. M0 reads counts. M1 adds the sorted continuous departures in each sector. M2 adds raw positions and local measured geometry. M3 adds frozen appearance with ordinary joint spatial pooling. M4 introduces explicit templates sharing one set of neighbor weights and M5 allows a separate set per template. Preserve access to previously introduced evidence. All learners start at the same measured count distribution and can model full dependencies among the four binary target sectors. Integrate unmeasured sectors out of the 16-pattern distribution. The main outcome is joint log loss in nats per measured sector after 240 updates. The 960-update endpoint tests sensitivity to exposure. Compare three paired seeds with identical minibatches, marginal Brier error, threshold-adjacent sectors ($k=1$, $n=3$ or $4$), and losses across temporal blocks. Intervene on M5 by exchanging only its neighbor routing. Report the extent to which Brier differences persist within matched count cells. Held-out score differences measure predictive performance under the tested recipes, not the population conditional mutual information.

**Fixed-detector ablations.** Use the deployed unified initialization and the complete fixed Dev-192 population. Predeclare five single-site changes: remove the outer calibrated geometric summand, omit the calibrated four-reference verifier surprise, replace learned spatial aggregation of local scores by the center score, replace it by a uniform mean of the same eight neighbors, and bypass the connected-region readout. Recompute downstream score-dependent statistics and readout on each intervention. Keep the host, point identities, template retrieval and model weights fixed. Verify the reference against the recorded slot, semantic and score evidence. Compare pooled official AP, strict fixed-budget hits and scan-instance coverage on identical returns and report paired sequence uncertainty. These effects describe necessity at the current weights. The geometric and verification controls leave other uses of geometry and reference identities in the graph. No retraining or promotion follows from these ablations.

## Normal confirmation results

There were 4,362 unique centers and 16,326 measured second-scan sectors, including 4,589 departures. The missing 1,122 sectors contribute no target. In 1,499 measured sectors the first scan had exactly one departure in three or four observations. The fit rows and labels matched the original study byte for byte. An independent computation of unsigned point-to-plane distances from the stored normal vectors reproduced every confirmation count derived from the projector matrices. Two held-out sectors used the fit prevalence fallback for an unseen quadrant/count cell.

| Physical predictor (same returns and independent-sector outcome family) | Log loss | Brier | Critical-sector Brier |
| --- | ---: | ---: | ---: |
| Coarse present, absent or insufficient | 0.29549 | 0.08540 | 0.35264 |
| Observed count and departing count | 0.24830 | 0.06911 | 0.24415 |
| Count plus two continuous distance features | 0.23709 | 0.06617 | 0.23205 |

The count control, post hoc in the preceding study, here gained 0.04719 nats per measured sector against the coarse control. The continuous correction gained another 0.01121 nats. Both improvements held in all five separated time segments. The corresponding descriptive paired intervals for loss differences were [−0.05964, −0.03617] and [−0.01207, −0.01013]. For all normal intervals, average sums over seeds where applicable and enumerate all 3,125 five-segment resamples with replacement; weight each draw by its number of measured sectors. These are within-drive summaries.

For a first-scan return at unsigned distance $d$, the continuous features give a near miss below 0.15 m the weight $[(d-0.10)/0.05]_0^1$ and a departure above 0.15 m the weight $[(d-0.15)/0.05]_0^1$, respectively. Here $[\cdot]_0^1$ denotes clipping to the unit interval. Average each feature over available returns, subtract its normal-fit quadrant/count-cell mean and fit a logistic correction to the count-reference logit with a unit quadratic penalty (one half squared coefficient norm added to the summed fit loss). The two fitted coefficients were 2.32 and 6.36; no coefficients or threshold were fit on the confirmation targets. Holding the count fixed, a near miss or a larger departure predicted a higher probability of a future departure under this model.

| Learned model | 240-update joint log loss | 240-update Brier | 240-update critical Brier | 960-update joint log loss |
| --- | ---: | ---: | ---: | ---: |
| M0, counts only | 0.22968 | 0.06769 | 0.23538 | 0.23746 |
| M1, add continuous departures | 0.22842 | 0.06773 | 0.23975 | 0.23607 |
| M2, add physical arrangement and geometry | 0.24408 | 0.06956 | 0.23931 | 0.26777 |
| M3, add appearance | 0.24420 | 0.07046 | 0.24819 | 0.28283 |
| M4, templates with shared neighbor weights | 0.24575 | 0.07078 | 0.25136 | 0.28194 |
| M5, templates with separate neighbor weights | 0.24832 | 0.07155 | 0.25458 | 0.27926 |

All six can represent a joint categorical distribution over 16 sector patterns; the template versions mix four full categorical distributions. Each model has a direct path for earlier-stage features and uses 11,166–11,530 trainable parameters. M4 and M5 both have 11,372. Each seed sees the same minibatches across models and all 9,410 fit returns. Reported scores are means of three separately scored seeds. M0 also reads the counts in the *other* quadrants, so the gain over the empirical factorized count table combines cross-sector input and joint outcome modeling.

At 240 updates, M1 minus M0 was −0.00125 in joint log loss (five-segment interval [−0.00520, +0.00212]). Its marginal Brier increased by 0.00004. The squared-error component after subtracting the mean error within each quadrant/count cell fell by 0.00009, while squared cell-mean error rose by 0.00012. Thus the simple continuous physical estimator provides clearer evidence of incremental predictive utility than this learned adjacent-stage contrast. M2 and M3 did not improve the pooled endpoint. M5 minus M4 was +0.00257 (interval [+0.00056, +0.00477]); exchanging the fitted M5 routing weights among templates changed joint loss by only −0.00005. All six learned models had worse held-out joint loss at the longer exposure. These results concern a stable, locally planar correspondence cohort and a physical sector target. Richer geometry or appearance can carry useful information for other targets or for other estimators.

A fixed-weight check at the primary endpoint exchanged evidence beyond counts between paired centers. Match all four $(n,k)$ pairs and the 10 m sensor-range bin exactly, and require different 70-frame temporal segments. Use each donor once; retain the query's actual targets and visibility. This retained 2,096 of 4,362 centers and 8,143 of 16,326 measured sectors. On precisely these sectors, replacing the continuous distances at M1 raised joint loss from 0.18108 to 0.19292 and Brier from 0.05446 to 0.05679. Loss rose in every seed. The corresponding M5 exchange raised joint loss from 0.19195 to 0.20432 but also changed the geometry and appearance. The M1 result locates predictive information within identical full count vectors on the matchable subset. Pairing preserves the declared conditions but can still change surface type and conditions within a range bin.

## Fixed-detector results

The exact initialization scored 18,904,679 eligible returns, including 8,450 positives. Every one of the 192 scans matched its recorded full-resolution point-score, logit, semantic and input-slot signatures. Every eligible reference score also matched the stored pooled array elementwise. The controls reused the same observations, learned weights and frozen host in one traversal. The three detection columns give anomalous returns / scan-instances hit at empirical inlier FPR ceilings. Cutoff ties use strict exceedance. These counts measure coverage of a scan-instance by at least one return.

| Fixed-weight scoring path | Pooled AP (%) | AP change in pp, paired 95% interval | 0.01% FPR | 0.1% FPR | 1% FPR |
| --- | ---: | --- | ---: | ---: | ---: |
| Current deployment | 48.00149 | Reference | 3,728 / 133 | 5,305 / 160 | 7,263 / 219 |
| Remove final marginal G summand | 46.99448 | −1.00701 [−2.62408, +0.84968] | 3,564 / 129 | 5,125 / 168 | 6,934 / 224 |
| Remove calibrated verifier surprise | 43.29424 | −4.70725 [−10.38128, −1.63814] | 3,274 / 106 | 5,171 / 144 | 7,254 / 217 |
| Center local score in place of 8-neighbor aggregation | 47.42186 | −0.57963 [−1.35073, −0.24657] | 3,647 / 134 | 5,262 / 162 | 7,249 / 220 |
| Uniform mean of the same 8 neighbors | 48.50557 | +0.50409 [−0.44540, +1.00899] | 3,768 / 115 | 5,352 / 148 | 7,239 / 201 |
| Bypass connected-region readout | 47.70196 | −0.29953 [−0.40768, −0.06908] | 3,666 / 130 | 5,307 / 159 | 7,252 / 219 |

The strictest ceiling admitted 1,889 false alarms in each condition. Removing the verifier term lost 567 previously detected anomaly returns and gained 113. It lost 27 scan-instances and gained none. The model still had its ordered joint identities, absolute joint-distance contribution and context-residual contribution. The removed term itself depends on template matches, distances and context; this comparison does not separate their effects inside that term. The explicit marginal G intervention left geometry in the joint features, retrieval and local verification. Its pooled point estimate and recovery counts support retaining it as a control, but the AP interval includes both signs.

Removing spatial aggregation or the region readout reduced AP with paired intervals below zero. Uniform weighting yielded a higher point estimate than the learned affinities, but its AP interval includes zero. At 1,889 false alarms it found 40 more anomaly returns while losing 18 previously covered scan-instances and gaining no new ones. Consequently, counting additional returns alone would misstate the practical tradeoff. Bypassing the region independently reproduced the historical spatial parent's AP and the archived paired change. All intervals above use the official 1,000 matched 14-sequence draws. The interventions are evaluated separately and their AP effects are not additive. This is a comparison of existing fixed functions on an exposed development population.

## Implications for the architecture

The repeat experiment gives a concrete reason to preserve the measurement count and the magnitude of the continuous residual before learning a compatibility function. It measures predictive information about future *geometry*. The detector experiment gives a different reason to protect the four-reference verification response during migration: it contributes to real category-outlier ranking and sparse-alarm coverage at current weights. An architecture can preserve the physical inputs and test how they alter absolute compatibility with specific normal references, while using shared spatial pooling as a comparator. These results establish neither an anomaly-scoring rule from repeat predictability nor an advantage for giving every template its own set of neighbor weights.

If a future attention block exposes an unnormalized weight sum, its scale needs a defined meaning. Adding a point-dependent constant to all neighbor logits preserves their softmax but rescales the sum of their exponentials. The actual count, spatial coverage and a residual measured in meters already have operational definitions. The predeclared ablations did not train a new architecture or establish a new deployment baseline.

## Reproduction

Use the project CUDA environment and fresh output directories. The first command collects the new probe observations, uses only the original archive's fit rows, and runs the cumulative comparison. To replay the stored confirmation inputs, also supply `--observations assets/runs/template-witness/confirmation.npz`. The second command exercises the additive terms and downstream readouts on normal scans. The last command evaluates the predeclared controls on the fixed Dev-192 frames and verifies the saved parent identities. Use the normal-scan check before sharing a model forward pass across the five interventions.

```bash
python train.py witness assets/runs/conditional-reproduction --ladder-from assets/runs/template-witness/observations.npz
python tests/native_mechanisms.py --benchmark
python tests/native_mechanisms.py --output assets/runs/ablation-reproduction
```

The local predictive results are in `assets/runs/template-witness/ladder/result.json`. Collecting the normal observations took 22.96 s. The two-thread CPU replay including the donor comparison took 35.56 s (1.13 GiB peak process RSS). It reproduced the original paired metrics exactly. The local fixed-detector results and aligned intervention score arrays are in `assets/runs/native-mechanisms/`. Shared detector prediction took 374.71 s and the full evaluation took 406.03 s, with 3.99 GiB peak process RSS and 1.06 GiB peak allocated CUDA memory.
