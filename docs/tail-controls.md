# Template explanations on difficult normal returns

## Which comparisons require distinguishing the four candidates?

All controls use the same four actual retrieved identities on the same returns. For identity $m$, the independently enrolled class distribution $P_m$ counts each mapped normal enrollment return once for each of its four selected identities. The enrollment has 12 frames, disjoint from the 30 fit frames and ten official probe frames. Use the production model's prevalence smoothing and never use a probe label to construct any profile. For measured class $y_i$, the per-reference target is $t_{im}=P_m(y_i)$. This target is the probability that a normal enrollment draw for a given reference has the observed class. It is an empirical, category-specific notion of normal agreement.

The simple predictors have one common logistic intercept and at most six shared slopes. The physical condition reads the original absolute log distance to the reference, the center's calibrated geometry score and its absolute physical agreement with that reference. The appearance condition adds the log odds of agreement between host class probabilities and the reference's enrolled distribution. The context condition adds two geometric-scale-specific differences between the neighboring and central semantic agreement, each weighted by occupied-face coverage. A missing neighborhood adds zero. All slopes use ordinary-fit means and scales. Fitting minimizes mean soft-target BCE plus the negative log probability of the annotated class under the four-profile mixture, with a fixed 0.001 squared-slope penalty. The mixture weights are proportional to the four predicted agreements. The production detector also learns relative routing; the controls use a uniform initial routing so that the physical comparator cannot inherit a semantic route through attention.

Sending all four predictions up or down together can improve BCE. If a center gives all four references the same probability, even one optimized per center, its centered squared error equals the variance of the four targets. Centering both predictions and targets within each query therefore tests discrimination that a common response cannot supply. Category NLL independently measures the probability assigned to the annotated class by the resulting mixture.

The ordinary fit used 29,921 mapped source returns. The hard fit kept the identical number of mapped cases per frame, replacing 12,107 ordinary cases with disjoint selected cases that had an active verifier term, lay just below activation, or scored above the frame's normal 99th percentile. Inputs never contain the query's annotated class. Natural estimates use the probability sample and its inverse inclusion probabilities. For all other cohort-wide panels the estimator uses the union of the independently sampled strata with their inverse inclusion probabilities. The 19,795 mapped held source returns contain 9,957 ordinary, 2,493 active and 1,959 high-scoring sampled cases. These panels overlap. Files also report sparse, rough, ambiguous, rare, discordant and boundary cases. Intervals are descriptive percentiles of all 3,125 resamples of five consecutive two-frame blocks in sequence 206.

| Fit / inputs | Ordinary BCE | Ordinary centered MSE | Active BCE | Active centered MSE | Active category NLL | Corroborating-scan label BCE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same response for all candidates | 0.21572 | 0.00470 | 0.46180 | 0.00746 | 0.55751 | 0.18784 |
| Distance and physical support | 0.16223 | 0.00534 | 0.26950 | 0.00840 | 0.55848 | 0.13863 |
| Add center appearance agreement | 0.13152 | 0.00370 | 0.17777 | 0.00600 | 0.53099 | 0.10996 |
| Add semantic neighborhood agreement | **0.12743** | **0.00320** | **0.17714** | **0.00477** | **0.52514** | **0.10655** |
| Same inputs, fit with hard cases | 0.12973 | 0.00326 | 0.18934 | 0.00488 | 0.53136 | 0.10955 |

Distance and physical support lowered BCE without helping distinguish the four actual category targets on the ordinary or active panels. On ordinary rows, center appearance agreement lowered centered error by 0.00164 (95% block interval −0.00223 to −0.00103); adding semantic context lowered it by a further 0.00049 (−0.00070 to −0.00029). The same sequence of improvements occurred for 4,348 held returns with mapped annotations in both the source and the independently registered previous scan. The geometric registration does not check class agreement; 4,321 of those labels agreed across scans. The temporal cases share real-world objects and do not measure transfer to a different drive.

Compared with the common response, the hard-fit predictor reduced centered error by 0.00258 on active normals (−0.00358 to −0.00035) and category NLL by 0.02616 (−0.04381 to −0.00836). Changing training exposure from ordinary to hard cases brought a tradeoff. On mapped host errors, BCE decreased by 0.08921 (−0.09888 to −0.07942). On active normals BCE increased by 0.01220 (+0.00563 to +0.02315), and on the ordinary sample it increased by 0.00230 (+0.00150 to +0.00312). The estimates concern category agreement under a fixed enrollment and observed development drive.

## Matched substitutions

For the hard-fit model, pair recipients to unique donors drawn from the ordinary sample in another two-frame block. Match the host-predicted class and 5 m range bin. Keep all four recipients' ordered distances within 0.25 of the inherited verifier's per-rank fit scale of the donor distances. Only the query needs a mapped label. The fixed-recipient intervention replaces just the four enrolled semantic profiles with a donor set having a different first identity. It preserves the actual physical inputs, including the recipient's reference-specific physical agreement. The context intervention replaces only the surrounding occupied-cell statistics and requires matching the first identity as well. These are restricted substitutions on naturally occurring observations; the matched estimates describe the feasible subsets without population extrapolation.

Among 9,197 matched returns, swapping semantic profiles at fixed targets raised BCE by 0.01620 (+0.01169 to +0.02082). Among the 725 matched active cases it raised BCE by 0.03352 (+0.02157 to +0.06755). If the intended hypotheses actually become the donor identities, the correct targets instead become the probabilities assigned to the same observed recipient class by those donor distributions. Updating the predictors to the donor profiles then *lowered* BCE by 0.02183 on the same active cases (−0.03441 to −0.01585). The direction tracks which hypotheses are being evaluated. Both the target and this input depend on the independently enrolled semantic profiles. The result tests consistency with those definitions, and does not establish intrinsic semantic meaning of the original learned keys. Swapping context on the 292 active first-identity matches changed BCE by −0.02623 (−0.05238 to +0.01145); the intervention gives no clear direction on this subset.

## Is a suitable reference missing from the shortlist or from the bank?

A follow-up prompted by the held high-score results examined the limit of reweighting the four class distributions. For any nonnegative mixture of a fixed set, the observed class cannot receive more probability than the best component gives it. This yields an oracle NLL lower bound of $-\log\max_m P_m(y_i)$. The oracle uses the true annotation and could not be used for inference.

We fixed one label-blind search rule before examining its retrieval results. Combine the center's host class probabilities with the two surrounding class distributions, weighting each neighborhood by its observed fraction of occupied faces and the center by one. Normalize the sum to a probability vector $s_i$. Rank references by $\log(s_i^\top P_m)-\tfrac12\operatorname{mean}(((B_i-\mu_m)/\sigma)^2)$, breaking ties by bank index. The physical mean and scale belong to the same measured-support kernel used in the deployed verifier. Its predictions reproduced the saved source physical priors on all original references to absolute and relative tolerance 0.000002. Search the 481 identities with actual physical enrollment; all 512 carry mapped semantic enrollment. The native absolute retrieval distances exist only for the original four and are not imputed for the others. Compare the original four, the highest four by this search and the original first three plus the best candidate outside those three. Each actual mixture uses the same source-only search scores as log weights, including when scoring the unchanged original set.

| Known-normal panel | Sampled | Host NLL | Best original four (oracle) | Best in all 512 (oracle) | Original four, scored | Searched four, scored | Keep three, search one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary source | 9,957 | 0.1363 | 0.0546 | 0.0140 | 0.0985 | 0.1271 | 0.0946 |
| Host predicted wrong class | 3,157 | 2.8929 | 0.7050 | 0.0182 | 1.2200 | 2.3228 | 1.4064 |
| Highest 1% of source scores | 1,959 | 1.9387 | 3.5069 | 2.6496 | 4.1091 | 4.8824 | 4.1037 |
| Active source verifier | 2,493 | 0.4007 | 0.4105 | 0.0659 | 0.5241 | 0.6003 | 0.4338 |
| Mapped corroborating scan | 4,354 | 0.0904 | 0.0430 | 0.0169 | 0.0784 | 0.1034 | 0.0760 |

The corroborating-scan panel uses all available registered mapped labels, including six cases without a mapped source annotation. On host errors, many better candidates exist somewhere in the bank. The fixed search guided by those host probabilities increased NLL by 1.1028 relative to the unchanged four (+1.0395 to +1.1854). High-scoring normal returns face an additional limitation. Their all-bank oracle still had larger pooled NLL than the host. The original-four oracle minus host was +1.5682 (−0.9763 to +3.2566; positive in three of five blocks). Widening retrieval is consequently insufficient for some high-scoring normal categories under these fixed profiles.

This limitation is concentrated in the enrollment labels. The mapped `other-vehicle` category had **zero** normal enrollment returns, so its largest probability across 512 profiles was about $7.1\times10^{-8}$ from smoothing. Its 240 sampled high-score returns represented 15.63% of that panel by design weights and contributed **97.09% of all-bank oracle NLL**. The bicycle category had three enrollment returns; its 30 sampled high-score returns accounted for a further 2.18%. In the host-error panel, just two sampled `other-vehicle` returns accounted for 67.37% of its much smaller 0.0182 oracle NLL. Sidewalk (23) and pole (29) contributed 10.82% and 10.61%. Bicyclist and parking also had zero enrollment but no mapped cases in these two panels. The local result contains the raw counts, weighted fractions and contributions for all 19 categories.

One-slot substitution slightly improved pooled NLL on ordinary returns (−0.0039; −0.0069 to −0.0002) and corroborating labels (−0.0024; −0.0051 to −0.0005). It worsened host errors (+0.1865; +0.1605 to +0.1992). The high-score change was −0.0055 (−0.0925 to +0.1295). These comparisons diagnose enrollment coverage and source-identifiable reference selection for a normal semantic prediction. No deployment rule was replaced. These measurements do not bound anomaly AP.

## Did every candidate at a center move together?

This separate fixed-checkpoint intervention uses all sampled held normal returns, including unmapped returns. It does not use their class labels. For each center let $s_{0m}$ and $s_{1m}$ be the inherited and trained raw surprise responses of the same four templates. Define $d=\operatorname{mean}_m(s_{1m}-s_{0m})$. The old readout receives $t_0=(\sum_m w_{0m}s_{0m},\operatorname{mean}_m s_{0m})$. The trained pair $t_1$ uses the learned routing weights and the actual mass-weighted second average. A common change supplies $t_0+(d,d)$; the remaining response and routing changes alone supply $t_1-(d,d)$. We passed these two counterfactual pairs and the two actual endpoint pairs through the same frozen query, nonlinear readout and clipped verifier calibration. The common shift can differ between centers. The residual includes within-set response differences, changes in weights and changes in the second average.

| Trained model / held panel | Old mean term | Common shift only | Specific changes only | Actual trained | Actual exit count | Actual exits reproduced by common / specific changes alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed / ordinary (10,240) | 0.00131 | 0.00103 | 0.00101 | 0.00120 | 25 | 91.68% / 31.36% |
| Mixed / originally active (3,151) | 0.32270 | 0.16637 | 0.25148 | 0.13592 | 2,149 | 90.37% / 38.94% |
| Mixed / highest source scores (3,652) | 0.04008 | 0.05168 | 0.03600 | 0.04778 | 195 | 51.23% / 53.24% |
| Ordinary / ordinary (10,240) | 0.00131 | 0.00201 | 0.00126 | 0.00200 | 19 | 94.70% / 5.30% |
| Ordinary / originally active (3,151) | 0.32270 | 0.26065 | 0.31175 | 0.23960 | 1,603 | 94.32% / 10.75% |
| Ordinary / highest source scores (3,652) | 0.04008 | 0.08822 | 0.03705 | 0.08111 | 63 | 42.96% / 31.21% |

Mean terms and the fractions of exits reproduced use the same sampling weights as the normal evaluation. Exit counts are the sampled positive-to-zero transitions under the actual trained model. The counterfactual subsets overlap, so the two percentages need not add to 100%. Of the common-only exits in the originally active panel, 1.44% of their weight for mixed training and 3.56% for ordinary training did not exit under the actual fit. The corresponding specific-only figures were 6.20% and 43.74%.

The average of the common effect measured before and after applying the residual gives a descriptive symmetric decomposition. For originally active points the mixed model's change of −0.18678 splits into −0.13595 common and −0.05084 specific. Ordinary training's −0.08310 splits into −0.06710 and −0.01600. A shared movement of the four responses was sufficient for most original exits. The mixed fit additionally shows a measurable contribution from candidate differences and routing. On the full high-score cohort, the common shift increased mean verifier activity for both fits. These measurements concern the clipped local verifier term. The final alarm depends on independent geometry, neighboring local scores and the region readout, and anomaly scores need their own evaluation.

No fit was rerun. All anchor active decisions on the held cohort matched the saved deployment decisions. The maximum absolute differences between CPU replay and saved anchor surprise, attention and calibrated term were $1.53\times10^{-5}$, $8.35\times10^{-7}$ and $9.54\times10^{-7}$. On both trained models the actual endpoint agreed exactly with the complete verifier forward call on cached inputs. Weighted term and activity means also matched the production training validation records.

## Separating response contrast from routing in the already trained verifier

The preceding two-way residual includes both response contrasts and changed routing. We crossed three factors on the two existing trained checkpoints from commit `72bdd9e`, using the same held normal observations. For each query, $u_m=s_{1m}-s_{0m}$, $\mu=\sum_m u_m/4$, and $\delta_m=u_m-\mu$. Each counterfactual uses $s^*_m=s_{0m}+a\mu+b\delta_m$, with independent binary choices $a,b$. The third choice supplies either **both original routing measures** or **both trained measures** to the two existing pools. The trained measures are captured on the actual trained response before forming any counterfactual. In particular, changing $s^*$ cannot change routing through $\log q$. This intervenes on a trained function; fitting a constrained model optimizes a different function.

Each row below is the design-weighted mean clipped local verifier term. The active and high groups overlap. All scores come from the same calibrated production readout.

| Training / held panel | Anchor | Common | Contrast | Common + contrast | Route | Common + route | Contrast + route | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed / ordinary | .00131 | .00103 | .00147 | .00107 | .00089 | .00058 | .00101 | .00120 |
| Mixed / active | .32270 | .16637 | .34922 | .17625 | .22069 | .11386 | .25148 | .13592 |
| Mixed / high | .04008 | .05168 | .04386 | .05799 | .03034 | .03455 | .03600 | .04778 |
| Ordinary / ordinary | .00131 | .00201 | .00141 | .00221 | .00123 | .00149 | .00126 | .00200 |
| Ordinary / active | .32270 | .26065 | .34274 | .27075 | .30447 | .23659 | .31175 | .23960 |
| Ordinary / high | .04008 | .08822 | .04224 | .09509 | .03575 | .07323 | .03705 | .08111 |

On originally active normals, common-only, contrast-only and route-only reproduced 90.37%, 2.64% and 46.05% of the mixed fit's actual positive-to-zero exits. The corresponding fractions for ordinary training were 94.32%, 2.56% and 15.21%. On the original raw responses, changing only the first pool's attention gave .22035 (mixed) and .30415 (ordinary), while changing only the second pool's relative mass gave .32337 and .32319. The second pool's routing had little mean effect on this cohort. The terms interact through the nonlinear readout and clipping. For instance, the mixed common-plus-routing term, .11386 on active normals, is smaller than the full term.

The sigmoid makes even a common shift capable of changing centered *probabilities*. The mixed fit's centered probability MSE on active normals fell from .02105 to .01565 from the common shift alone. To check relative responses directly, use $D_{KL}(t/\sum_m t_m\Vert\operatorname{softmax}(\operatorname{logit}q))$ on mapped centers whose class has enrollment. The mixed contrast change lowered relative KL from .07827 to .06017 on ordinary normals, .20996 to .17142 on active normals, and .64661 to .41596 on high-scoring normals. The ordinary-trained contrasts attained .06612, .17518 and .43281, respectively. A common shift changed this metric by at most $1.44\times10^{-6}$ on any observed point. Consequently, the old fits learned some relative class structure even when the isolated contrast increased the average calibrated term. The targets are the enrolled class distributions; these scores provide no anomaly ranking comparison.

Both crossed endpoints matched their actual calibrated deployment outputs exactly in the CPU replay. All centered-mean, additive reconstruction and normalized-pool shift checks had maximum absolute error below $8\times10^{-6}$. The JSON includes per-mode activity, exit recovery, measured-class NLL, relative KL and five-temporal-block descriptive intervals for changes of the mean term.

## Which real fit labels are affected by missing class enrollment?

All three classes absent from enrollment (*other-vehicle*, *bicyclist*, *parking*) also had zero mapped source returns across the permitted 189 early normal fit frames and zero source or corroborating class targets in the optimizer sample. The held sample contains 244 *other-vehicle* source labels, including 240 in the high-score panel, six ordinary and one active; 58 corroborating targets carried this label. These are overlapping panels. Neither of the other two absent classes occurred as a source or corroborating label in the held sample. Unmapped inliers remain real normal observations with unknown fine class.

A controlled omission tests the gradient consequence of treating an unavailable class as reliable negative evidence. Withhold only the 42,720 *car* class annotations from enrollment, recompute the same smoothed profiles, and keep anchor agreement logits fixed on the 955 ordinary fit cars and their four genuine references. This changes the target alone. The mean enrolled match target fell from .91788 to $4.12\times10^{-8}$. The derivative of the single-reference absolute BCE with respect to the agreement logit is $q-t$ before averaging. Its mean rose from +.04647 to +.96434, and the fraction pushing agreement down rose from 39.55% to 100%. The availability mask suppresses the unavailable semantic derivative; 213 of these real source observations have a geometrically corroborated peer that can support physical supervision. This deliberately altered enrollment demonstrates a missing-label gradient mechanism. The authentic optimizer data cannot demonstrate a trained performance benefit from masking these three absent class labels, because none of them occurs in the fit targets.

## Reproduction

Run on a completed normal-tail cohort using a fresh output path. The JSON stores all panels, fit coefficients, frame counts, per-time-block totals, matched contrasts and the classwise oracle attribution.

```bash
python tests/normal_tail_controls.py assets/runs/normal-tail/cohort.npz assets/runs/normal-tail/controls.json
for sample in mixed ordinary; do
  run=assets/runs/relation-${sample}
  python tests/verifier_shift.py assets/runs/normal-tail/cohort.npz "$run/model.pt" "$run/shift.json"
  python tests/verifier_shift.py assets/runs/normal-tail/cohort.npz "$run/model.pt" "$run/factorial.json" --factorial
done
```
