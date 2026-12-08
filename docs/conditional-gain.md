# Can source observations predict when a normal template helps?

Using a small template contribution only when its source-predicted gain was positive beat always mixing templates by 0.0100 nats per ordinary witness on ten normal probe frames and 0.0081 on four newly acquired source frames. Relative to using just the source forecast, the same rule gained 0.0102 on the first panel and 0.0032 on the later panel, with opposite signs across the four individual later frames. Predicting when to **replace** the source forecast entirely was much harder. The strength of the proposed template intervention changes the question a gain predictor can answer.

## Target and temporal roles

For a real source return, the future-to-the-predictor mark is measured in scan $t-1$. A reciprocal geometric triangle among scans $t,t-1,t-2$ and two patch-overlap checks establish correspondence. The mark contains the earlier return count bin and its mapped semantic class when available. The six count bins are 1, 2–3, 4–7, 8–15, 16–31, and 32 or more. When a semantic mapping is unavailable, the score uses the count marginal. This is a log score for the recorded marks on geometrically witnessed normal points. The likelihood of mapping or registration is omitted. Missing classes and occluded structures can have different observation probabilities.

The source forecast $p_0$ interpolates the current frozen host and spatial semantic probabilities, then multiplies by an empirical source-to-peer count-bin transition. A separate 12-frame enrollment sample contributes 12,213 ordinary mapped centers. Each center casts one joint class/count vote for each of its four retrieved reference IDs. Laws use their original sample weights and eight pooled pseudo-observations per reference. Combining the four distributions with the frozen anchor's normalized routing yields $p_T$. For a proposed action $a$, the real label for the gain regression is $g_a=\log p_a(Y)-\log p_0(Y)$. The two actions are full replacement by $p_T$ and the diluted forecast $(1-\lambda)p_0+\lambda p_T$. The fit-only scalar $\lambda$ for the full 30-frame optimizer cohort is 0.093639.

The regression learns from 7,755 ordinary registered optimizer centers. Whole 70-frame time blocks supply 2,923, 2,394 and 2,438 held-aside training targets. In each fold the other two blocks fit the semantic interpolation, count transition, and scalar dilution. The three fold dilution weights were 0.0848, 0.0956, and 0.0894. Each training target and its corresponding features use the same out-of-fold forecast. The source/partner/closure frames of the optimizer blocks are disjoint from one another and from the gain enrollment and test roles. The law for each named template comes from the same separate enrollment in every fold. All observations come from one drive, and repeated observations and four votes per center have shared information.

The predictor is weighted least squares on the untrimmed log gain. Training-standardized slopes have a fixed ridge penalty of 0.05. Inputs are normalized host entropy, total variation between forecasts, their entropy difference, maximum template-forecast variation across three enrollment-block deletions, host probability mass on classes present in enrollment, the routed mean log effective enrollment sample size per reference (using Kish weights), and routed absolute physical agreement. The physical quantity compares eight actual center measurements against each anchor reference's frozen physical profile. Each of the 0.35 m and 1.4 m cells contributes return count, horizontal spread, vertical spread and plane thickness. The actual center or peer label, peer geometry, and host-error flag are unavailable to the regression. The scoring cohort is conditioned retrospectively on successful geometric witnessing.

After training, the source-only prediction $\hat g_a(X)>0$ selects the action. Otherwise the forecast remains $p_0$. Calibration bins use optimizer-score quartiles. The ordinary panel uses inverse ordinary-sampling probabilities. Tail subgroups use inverse inclusion probabilities for the union of the targeted and ordinary draws. Host error uses the source ground truth only to define a diagnostic subgroup. Interval endpoints are paired descriptive 2.5th and 97.5th percentiles of weighted gain under exhaustive time-block resampling. They condition on the fitted model, enrollment, observation rule and sequence.

## Previously studied ten source frames

The table gives mean gain relative to always using the source forecast. A positive value means the policy assigns greater probability to the witnessed mark. The interval accompanies the conditional diluted policy. The `active` group contains points with a positive clipped verification term under the sampling anchor.

| Normal subgroup | Witnessed / mapped | Full template throughout | Full template when selected | Diluted throughout | Diluted when selected | Diluted fraction selected |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 2,751 / 2,668 | −0.3535 | −0.0084 | +0.0002 | +0.0102 [+0.0036, +0.0159] | 44.1% |
| High anchor score | 715 / 341 | −1.1086 | −0.8400 | +0.1174 | +0.1174 [+0.0118, +0.2537] | 98.3% |
| Host wrong | 495 / 493 | +0.8270 | +0.0836 | +0.2609 | +0.2508 [+0.2248, +0.2620] | 94.6% |
| Active | 617 / 407 | −0.5533 | −0.0440 | −0.0106 | −0.0048 [−0.0156, +0.0067] | 73.3% |

On ordinary points the diluted policy also gained +0.0100 [+0.0078, +0.0121] over always diluting. The earlier smooth gate based on block stability and physical agreement gained +0.0017 versus $p_0$. For the four fixed diluted-gain score bands, predicted/observed means were −0.0268/−0.0176, −0.0008/−0.0218, +0.0225/+0.0078, and +0.0760/+0.0701 nats. The calibration slope was 0.68. A predictor using only host entropy and the two forecast comparisons achieved +0.0101 ordinary policy gain. Adding enrollment and physical evidence did not improve that point estimate materially. After removing three source frames with historically exposed partners, the seven-frame ordinary conditional diluted policy gained +0.0066 [+0.0005, +0.0147], versus −0.0047 from always diluting. The ten-source set was used in previous hypothesis development. Its uncertainty calculation uses five adjacent two-frame blocks.

The ordinary full-template sign decision selected 1.27% of points, with predicted gain +0.3841 and realized gain −0.6602 [−1.7637, +0.0582]. In the high-score group it selected 39.6%, with predicted gain +0.7809 and realized gain −2.1195 [−3.2703, −0.2435]. The forecast lost probability mass from accurate source predictions. The highest-risk strata also include classes absent from the independent enrollment. Four of the nineteen mapped classes have zero examples in the sample used to construct the template laws. Of 341 mapped high-score witnesses, 57 belong to an unregistered class. In contrast, full template replacement helps host-error points on average, although the source-only sign decision selects only 13.3% of their weighted mass. Host-error membership requires a true source label.

Holding both the selected points and the dilution fraction fixed, the routed four-reference policy outscored pooled enrollment by +0.0348 [+0.0244, +0.0440] nats per ordinary query, template-free host-prediction-group enrollment by +0.0095 [+0.0069, +0.0125], and uniform weights on the same four references by +0.0020 [+0.0016, +0.0022]. These compare the forecasts available at the routed policy's decisions. Giving each alternative its own fit-only dilution produced differences of +0.0102, +0.0090 and +0.0025 respectively. The common gate was trained for the routed forecast, so this comparison does not estimate an optimally gated alternative's best possible performance. Differences between these practical predictors can include class calibration, factorization of the source model, smoother count forecasts, and which classes were registered.

## Adding a physical and enrollment requirement

Before acquiring the four later sources, we fixed one explicit conjunction. The predicted diluted gain must be positive, routed absolute physical agreement must meet the weighted optimizer median (0.705526), and routed mean log(1 + effective reference enrollment size) must meet its optimizer median (5.075151). No additional threshold was tried. The realized conditional gain in retained points tests whether the combined rule identifies points where this particular forecast improves. Policy gains average over the whole subgroup and account for coverage.

| Ten-frame subgroup | Retained / sign-positive | Weighted share of subgroup retained | Observed gain in retained / excluded positive rows | Combined policy gain over source | Combined policy minus sign-only policy |
|---|---:|---:|---:|---:|---:|
| Ordinary | 326 / 1,211 | 11.9% | +0.0120 / +0.0273 | +0.0014 | −0.0088 [−0.0148, −0.0030] |
| High anchor score | 19 / 704 | 2.3% | +0.2667 / +0.1160 | +0.0060 | −0.1114 [−0.2431, −0.0084] |
| Host wrong | 32 / 482 | 9.1% | +0.2526 / +0.2665 | +0.0231 | −0.2278 [−0.2584, −0.1916] |
| Active | 51 / 470 | 7.3% | −0.0171 / −0.0054 | −0.0012 | +0.0036 [−0.0071, +0.0140] |

The two median cuts exclude many points that benefit from a diluted template forecast. Even the retained active points lose 0.0171 [−0.0459, −0.0090] nats. The point estimate in the 19 retained high-score points is favorable with low coverage. These observations concern the measured physical agreement, effective enrollment count and the specified thresholds. Effective count measures the number and weights of enrollment votes. A reference can be well sampled overall and still lack the relevant class.

## Four later source frames under the frozen rule

Frames 319, 329, 339 and 349 were acquired after the ridge, sign threshold, enrollment medians, comparator forecasts and sampling plan were fixed. All belong to the official sequence-206 normal probe role. Enrollment, ridge coefficients and intercepts, calibration cutoffs and the final source interpolation/dilution are exactly equal across runs. These are new sources for the gain experiment on the same drive. All eight earlier partner/closure scans had appeared in the earlier physical anchor's read-only validation. There were 1,990 successful witnesses among 8,699 sampled centers, with 1,712 mapped partner classes. Intervals enumerate the 256 ordered resamples of the four source frames.

| Later subgroup | Witnessed / mapped | Full template throughout | Full template when selected | Diluted throughout | Diluted when selected | Diluted fraction selected |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,064 / 1,019 | −0.5117 | −0.0289 | −0.0050 | +0.0032 [−0.0070, +0.0130] | 67.5% |
| High anchor score | 281 / 134 | −2.5845 | −2.3939 | +0.1965 | +0.1965 [+0.1260, +0.2782] | 100% |
| Host wrong | 235 / 235 | +0.6062 | +0.1150 | +0.2264 | +0.2260 [+0.2004, +0.2591] | 98.1% |
| Active | 239 / 133 | −0.5803 | −0.0029 | +0.0798 | +0.0835 [+0.0391, +0.2339] | 81.1% |

The later ordinary conditional diluted policy gained +0.0081 [+0.0071, +0.0093] over always diluting. Relative to the source alone, the frame gains were +0.0122, −0.0047, −0.0089 and +0.0138. The previous smooth reliability gate yielded −0.0043 on these same ordinary witnesses. The full ridge predicted +0.0373 average gain for its 718 positive ordinary rows, which realized +0.0047 [−0.0103, +0.0194]. Its ordinary calibration slope fell to 0.36. The forecast-only, coverage-augmented and full predictors attained policy gains of −0.0001, +0.0019 and +0.0032 on these points. These small differences do not establish that the measured physical feature adds independent conditional information. On all later high-score points the sign condition admits the diluted action, so the two diluted policies coincide.

Among the high-score points, 60 of the 134 mapped witnesses belonged to an unenrolled class. The raw-template selector expected +1.1437 on the points it admitted and realized −4.3248 [−5.0303, −2.8496]. As in the earlier panel, many actual host errors benefit from full template replacement, but only 14.4% of this subgroup's weighted mass is admitted. On later ordinary points the same selected-point, equal-dilution comparison favored routing over host groups by +0.0158 [+0.0121, +0.0193] and over uniform reference weights by +0.0035 [+0.0022, +0.0047].

The prechosen conjunction retained 198 of 718 positive ordinary rows (18.6% of weighted ordinary points). Average observed gain was +0.00007 [−0.0160, +0.0161] in retained rows versus +0.0064 [−0.0129, +0.0268] in excluded positives. Its whole-panel gain was +0.00001. Among the 281 positive high-score points it retained 20 (8.5% weighted), with +0.0172 [−0.0733, +0.0865] realized gain versus +0.2133 [+0.1502, +0.2805] in the other 261. Requiring the two extra conditions reduced high-panel policy gain by 0.1951 [0.1272, 0.2787] nats per query. Active conditional gains also changed sign between the original and later panels, limiting any claim about stable behavior there.

## Interpretation

The conditional target measures relative predictive benefit for a specified action, base forecast and observable witness. It gives no absolute normal likelihood for a source point, and its sign alone supplies no anomaly-score direction. Full replacement can be poor even when a diluted mixture is useful. The high/host-error difference, the limited category coverage and the fit uncertainty all matter before turning a pointwise forecast preference into a learned compatibility mechanism.

Run the source-only comparison from the repository root. The checked-in predictive score routines are shared with the earlier normal witness experiment. The refactor reproduces the entire earlier result JSON byte for byte. Passing a later archive via `--held` recomputes exactly the original training and enrollment steps and scores the frozen rule on its new sources.

```bash
python tests/conditional_gain.py assets/runs/normal-tail/cohort.npz \
  assets/runs/normal-tail/predictive-report.json assets/runs/normal-tail/conditional-gain.json
python tests/conditional_gain.py assets/runs/normal-tail/cohort.npz \
  assets/runs/normal-tail/predictive-report.json assets/runs/normal-tail-later/conditional-gain.json \
  --held assets/runs/normal-tail-later/cohort.npz
```
