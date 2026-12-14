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
