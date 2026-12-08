# Four candidate identities from appearance and measured geometry

Can a point whose host predicts the wrong normal class retrieve a better normal explanation using measurements that bypass its class prediction? This normal-only comparison holds the bank, four-identity budget, routing rule, targets and probe returns fixed. The inherited joint shortlist is the reference. The study changes how the other three lists are generated.

## Sources and four-seat budget

The two new retrieval routes describe the same 512 identities. On the 12 established sequence-206 enrollment scans, each of 1,455,211 eligible inliers contributes to each of its four original joint identities. Every identity has between 32 and 103,276 contributing returns. Mapped annotations form the existing 19-category profiles. Unmapped inliers also enter the appearance and geometric prototypes. Original ordered identities and geometric descriptors match the stored enrollment panel exactly; all 512 full-source annotated histograms reproduce the existing cohort counts.

- **A** is the frozen native-view LiDAR backbone feature aligned to the source return, before the appearance head, complementary view decision, category logits or posterior. Normalize each feature and each identity's mean to unit norm. The absolute appearance distance is their Euclidean chord distance. The backbone saw semantic training and receives spatial information. This route bypasses the host's class decision while retaining its learned representation.
- **G** uses the observed return count, horizontal spread, vertical spread and smallest-axis thickness in each of two occupied metric grids (0.35 and 1.4 m). The count enters as its logarithm after adding one. Enroll the per-identity mean vector and compute the standard deviation of each coordinate across all enrollment inliers. The absolute distance is root mean squared deviation after dividing each coordinate by its enrollment standard deviation. G reads source coordinates alone. Both routes inherit the identity assignments of the original joint memory during enrollment.
- **Joint** keeps the archived ordered four. **A4** and **G4** take the four nearest identities under the corresponding absolute distance, resolving ties by identity order. **A2+G2** takes the nearest two A identities and the nearest two distinct G identities left after reserving the A seats. It has four unique candidates even when the rankings agree. The original joint distances for Joint remain in the source cohort; every route retains each candidate's absolute A and G distance before normalization.

The same deployable routing rule weights the four identities by softmax of the negative weighted sum of squared A and G distances. Two nonnegative coefficients are fitted jointly on ordinary, mapped, enrolled-category optimizer points from 30 earlier scans, with equal weight across routes and each point weighted for its ordinary sampling probability. The objective is multiclass mixture log loss plus 0.0001 times squared coefficient norm. Reference class histograms use the existing enrollment smoothing. Unsupported categories contribute no optimizer labels, and there is no ground-truth-class check at inference. The class prediction mixes the four distributions. The physical readout uses the same weights to predict an eight-coordinate previous-scan measurement from the enrolled geometry means. These small readouts make the candidate comparison inspectable.

We report predictions before using the target, the best of four candidates after revealing the target, and the class-wise best across all 512 identities. For an unenrolled class the smoothed oracle can select a small identity by its prior mass. The enrolled-label breakdown therefore matters. The physical oracle picks the single candidate closest to the held peer. A mixture can interpolate and sometimes outperform its individual members on squared error. Copying the source measurement is a physical persistence baseline.

The ten normal probe sources (219 through 309, spaced by ten) and their two earlier partner frames are disjoint from enrollment and these optimizer scans. The frozen host and earlier research used the same drive. Previous physical-profile enrollment included partner/closure frames for source 219 and 289; earlier read-only physical validation included the partner/closure frames for 309. We also report a sensitivity on the other seven ordinary probe scans. The normal cohort had already been inspected in prior research. This is a fixed within-drive comparison on reused probe data. The paired target requires an independently observed three-scan reciprocal triangle and bilateral patch overlap. It establishes a corroborated surface patch, with limited coverage on moving or occluded points. The main cohort document gives the [sampling and correspondence definitions](tail-cohort.md).

## Fixed comparisons

The shared router fitted to 29,921 mapped ordinary points in ten optimizer iterations. No mapped optimizer point in this panel belonged to an unsupported enrollment category. The appearance and geometry coefficients were 6.1240 and 0.3313 on their respective squared distances. Ordinary results weight each frame's random 1,024-point draw by its inverse inclusion probability. The other strata use the union sample and its exact inverse inclusion probabilities. Counts below are retained points with the indicated target. Each comparison uses the identical points for every route. Intervals are the 2.5th and 97.5th percentiles of all five-block paired resamples of adjacent probe-frame pairs. They quantify sensitivity to the five observed temporal blocks within one drive.

| Held target and scoring rule (lower is better) | Points | Joint | A4 | G4 | A2+G2 | All-bank class oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary center, deployed class NLL | 9,957 | 0.1035 | 0.1063 | 0.7058 | 0.1085 | 0.0140 |
| Ordinary center, four-candidate oracle NLL | 9,957 | 0.0546 | 0.0571 | 0.5887 | 0.0583 | 0.0140 |
| Host error, deployed class NLL | 3,157 | 1.1744 | 1.1589 | 1.9756 | 1.1501 | 0.0182 |
| Host error, four-candidate oracle NLL | 3,157 | 0.7050 | 0.6746 | 1.5650 | 0.5730 | 0.0182 |
| High score, deployed class NLL | 1,959 | 4.1040 | 4.2617 | 5.4252 | 4.2585 | 2.6496 |
| High score, enrolled categories only, deployed NLL | 1,719 | 1.3513 | 1.4935 | 2.5730 | 1.5327 | 0.0915 |
| Verifier active, deployed class NLL | 2,493 | 0.5429 | 0.4799 | 1.2282 | 0.5049 | 0.0659 |
| Verifier active and high score, deployed class NLL | 442 | 2.5727 | 2.3823 | 2.8176 | 2.5498 | 0.4553 |
| Ordinary mapped peer, deployed class NLL | 2,668 | 0.0780 | 0.0805 | 0.5732 | 0.0846 | — |
| Host error, mapped peer, deployed class NLL | 493 | 1.0947 | 1.1475 | 1.8466 | 1.1685 | — |

On annotated host errors the mixed route reduces within-four oracle NLL by 0.1320 [0.1005, 0.1788] compared with Joint. The two-distance router recovers a smaller 0.0243 reduction [−0.0404, 0.0859]. The share of host errors corrected is 57.86% for Joint and 58.26% for A2+G2, a difference of +0.40 percentage points [−1.11, +1.88]. On ordinary mapped returns the mixed route increases deployed NLL by 0.0050 [0.0031, 0.0078]. Among host-correct points its category accuracy drops from 98.96% to 98.80%. These costs matter because a deployment does not know which host predictions are mistakes. At the high-score operating stratum the bank remains limited by missing category evidence. The enrolled-only row also favors Joint on average, with a wide A2+G2-minus-Joint interval [−0.0215, 0.4572].

On ordinary points A4, G4 and A2+G2 share 1.78, 0.40 and 1.25 of the original four identities on average. Their respective mean absolute appearance distances are 0.331, 0.596 and 0.459, compared with 0.377 for Joint. Mean standardized geometry distances are 0.653, 0.403 and 0.512, compared with 0.665. On host errors the mixed route keeps only 1.19 original identities on average. The mixed-list intervention changes the available explanations substantially.

| Held peer measurement, standardized per-coordinate MSE | Points | Joint | A4 | G4 | A2+G2 | Copy source measurement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2,751 | 0.3859 | 0.3843 | 0.2297 | 0.3222 | **0.1879** |
| Host error | 495 | 0.5766 | 0.5549 | 0.4364 | 0.5441 | **0.4128** |
| High score | 715 | 0.8655 | 0.8294 | 0.4807 | 0.8447 | **0.4009** |
| Verifier active and high score | 134 | 0.9221 | 0.9996 | 0.5892 | 1.0078 | **0.3664** |

On ordinary corroborated patches the G4 physical prediction reduces error by 0.1562 [0.1307, 0.1824] relative to Joint. The unmodified source observation is a stronger predictor with this readout. Excluding the three probe sources with historical partner exposure leaves 6,998 mapped ordinary centers and 1,885 measured peers. Ordinary NLL for Joint and A2+G2 becomes 0.0788 and 0.0838. Physical MSE is respectively 0.3808 and 0.3079, with persistence at 0.1658.

## Does the geometry have to belong to this point?

After seeing the host-error oracle advantage, we tested a simpler explanation. Introducing two different, broadly plausible identities might suffice. We kept each point's two A seats, then populated its two G seats from another uniformly sampled normal source point in the same scan. The donor must be at least 3 m away and match the five-metre range band and the fine-cell occupancy band (1–3, 4–15, or 16+). Each point received eight fixed donor draws, with replacement when fewer than eight matches existed. The actual center still supplies both absolute distances for routing. Donors were selected without labels, host predictions, scores or peer outcomes. The null conditions on two coarse physical properties and changes the remaining geometry jointly.

| Matched points | Points with eligible donor | True G deployed NLL | Donor G deployed NLL | True G oracle NLL | Donor G oracle NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 9,919 / 9,957 | 0.1085 | 0.1092 | 0.0584 | 0.0661 |
| Host error | 3,136 / 3,157 | 1.1465 | 1.1886 | 0.5736 | 0.6876 |
| High score | 1,950 / 1,959 | 4.2694 | 4.3096 | 3.6364 | 3.8227 |

For matched host errors the paired true-minus-donor change is −0.1140 [−0.1534, −0.0507] for the oracle and −0.0421 [−0.0654, −0.0181] after routing. The actual measured geometry helps decide which additional identities to retrieve on these difficult normal returns. The fixed mixed route still has uncertain deployed improvement relative to the inherited Joint route and a measured cost on ordinary returns. A deployable point-specific choice would need evidence before the category or the peer becomes known. The donor control was proposed after observing the main comparison and should be checked on new normal observations. These category and surface predictions carry no anomaly-AP estimate.

## Can the existing ambiguity flag choose the route at inference?

This exploratory panel switches from Joint to A2+G2 only when the frozen host's maximum class probability is below the original 0.75 threshold. Both lists, the router coefficients and the class profiles are unchanged. Inverse union inclusion weights let the sampled ambiguity stratum contribute to the estimate. Among 19,795 mapped probe returns, 2,417 meet the rule, an estimated 2.83% of the mapped source population after weighting. The annotation is consulted only to score predictive loss.

| Population | Retained points | Joint NLL | Switch on ambiguity, NLL | Paired change [five-block interval] |
| --- | ---: | ---: | ---: | ---: |
| Host maximum probability below 0.75 | 2,417 | 0.74801 | 0.77113 | +0.02312 [−0.00855, +0.06909] |
| All mapped probe returns | 19,795 | 0.10875 | 0.10941 | +0.00066 [−0.00025, +0.00165] |

The source-only flag gives no observed reduction in normal class NLL under this fixed router. Both point estimates favor Joint, and both intervals span zero. The population row uses the weighted union of all retained points, which gives a different estimate of the Joint baseline from the earlier random ordinary-panel row.

## Reproduction and cost

Run the following after producing the archived normal cohort:

```bash
python tests/candidate_sources.py collect
python tests/candidate_sources.py compare
python tests/candidate_sources.py donor
python tests/candidate_sources.py ambiguity
```

The normal source feature pass took 25.5 s, with 1.09 GB peak CUDA allocation and 3.07 GB peak process resident memory. CPU comparison took 7.1 s, with 1.13 GB peak resident memory, and the donor check took 0.9 s. Local results, sampled IDs and both absolute distances occupy 38 MiB under `assets/runs/candidate-sources/`. An independent full 512-identity sort and distance check reproduced all candidates on 165 probe centers; all original Joint identities across the full sample matched the cohort.

## Independent geometry within the original four

Keep every original ordered identity. Use the eight measured source coordinates to find the physically closest of the four enrolled mean profiles with the established standardized squared distance. Compare the selected identity with a uniform draw from its three alternatives and a draw from the fixed contextual route. Split exact distance ties evenly. Score the eight-coordinate squared error on a corroborated previous-scan patch and the negative log probability of its available annotated class under the selected identity's enrollment law. The quantities below are the expected loss of **one drawn identity**. A mixture forecast follows a different scoring rule. The physical oracle picks the closest enrolled prototype after seeing the peer; persistence copies the measured source geometry.

| Earlier held population | Corroborated | Physical error, selected / others / route | Peer class labels | Peer class NLL, selected / others / route |
| --- | ---: | --- | ---: | --- |
| Ordinary | 2,751 | 0.3132 / 0.5194 / 0.4411 | 2,668 | 0.0958 / 0.0930 / 0.0829 |
| Source host probability below 0.75 | 699 | 0.6186 / 0.9673 / 0.8304 | 315 | 0.8410 / 1.0935 / 0.9871 |
| Original verifier active | 617 | 0.6649 / 1.0664 / 0.9391 | 407 | 0.3178 / 0.3779 / 0.3251 |

On ordinary points the paired selected-minus-others physical error was −0.2062 (five-block interval −0.2350 to −0.1756). Even the physical oracle (0.2878) had larger error than simply copying the source (0.1879). Selecting by geometry inside the four candidates can recover a more appropriate enrolled profile while a direct measurement better predicts the return. The ordinary semantic difference was +0.0028 (−0.0070 to +0.0127). On the 315 ambiguous registered points with mapped peer labels the semantic difference was −0.2525 (−0.3172 to −0.2030). This group is defined by the host's source confidence before observing the partner. Only matches with an observed semantic target contribute to that comparison. Restricting to represented peer categories gave −0.2538 on 313 ambiguous points.

Run `python tests/candidate_sources.py within-four --cohort assets/runs/normal-tail` to reproduce. The same selector and losses were fixed for the four later probe frames before accessing them. All distances, route weights and category probabilities are computed from the first scan and enrollment. Geometry may correlate with class, range, visibility and the assignment of references in the original bank.

| Later sources | Corroborated | Physical error, selected / others / route | Peer class labels | Peer class NLL, selected / others / route |
| --- | ---: | --- | ---: | --- |
| Ordinary | 1,064 | 0.3791 / 0.5526 / 0.4805 | 1,019 | 0.1994 / 0.1994 / 0.1823 |
| Source host probability below 0.75 | 321 | 0.6246 / 0.8633 / 0.7581 | 152 | 0.7364 / 0.8502 / 0.7713 |
| Original verifier active | 239 | 0.5765 / 0.9446 / 0.8106 | 133 | 1.1477 / 1.3587 / 1.2541 |

On sources 319, 329, 339 and 349 the nearest candidate again predicted the peer geometry more accurately than its three alternatives. The ordinary difference was −0.1735 (four-frame interval −0.1888 to −0.1607), and direct source persistence again had lower error (0.2692) than even the best individual mean profile selected after seeing the peer (0.3394). The ambiguous-host semantic difference was −0.1138 (−0.2050 to +0.0104). The ordinary semantic difference was −0.00002 (−0.0288 to +0.0245). Physical proximity therefore has repeatable within-list predictive value for this physical target. Category selection has a weaker, subgroup-dependent signal. These comparisons preserve the four-candidate reference space and leave the deployed contextual weights fixed. The [temporal exposure audit](seed-confirmation.md#additional-normal-observations) identifies all earlier uses of the four partner pairs by the physical anchor. Reproduce with the same command using `--cohort assets/runs/normal-tail-later`.
