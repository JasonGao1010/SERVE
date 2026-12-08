# Absolute evidence, template contrasts and routing

## Fixed comparisons

Use the physical-anchor checkpoint and the stored enrollment, optimizer and held normal populations from the [normal-tail study](normal-tail-learning.md). Before scoring any new deployment checkpoint, specify one matched 80-update, 256-center mixed-sampling fit for each of four constraints: common-only, contrast-only, routing-only and contrast plus routing. Use draw seed 206 for the official comparison with the frozen physical anchor, the already scored unconstrained mixed fit, and the original 48.00149% deployment. Auxiliary draw seeds 207 and 208 use the same source population and normal diagnostics only. Evaluate the final fixed checkpoint of each of the four distinct mechanisms once at the official calibration and Dev-192 ceilings. No intermediate checkpoint selection or anomaly-derived target. The original anchor and unconstrained model already have complete scores. The four arms answer different questions, so report all four, including negative results.

## A normal-only test of predictive evidence

For a single-scan return, predict the class and fine-cell return-count bin of a corroborated observation in the preceding scan, before revealing either target. Use count bins 1, 2–3, 4–7, 8–15, 16–31 and 32 or more. Compare a template-free forecast using center/neighbor semantics and the observed count transition with an enrolled joint class/count forecast for the selected identities. Use independent enrollment to estimate the template laws, disjoint optimizer scans to learn mixture weights by normal predictive log loss, and untouched-by-this-fit normal probe labels to score them. Also compare pooling over the entire enrollment, uniform routing over the same four identities, inherited contextual routing, and a fitted reliability gate. Quantify enrollment sensitivity by omitting one of its three temporal blocks in turn. All retrieval, gates and uncertainty measures must use source information available before the peer observation. Keep the final discrete space identical across hypotheses. Report predictive evidence and anomaly ranking separately. Independent observations refer to scan measurements; paired observations share a physical scene.

## What normal observations identify

For four surprise responses, let $\mu=\tfrac14\sum_m(s_m-s^0_m)$ and $\delta_m=s_m-s^0_m-\mu$. Their Euclidean inner product is zero. Routing does not share this invariance automatically. For example, the log ratio of two unnormalized routing weights containing $\tanh(\gamma)\log q_m$ has derivative $\tanh(\gamma)(q_m-q_n)/a$ with respect to a common added surprise, where $q_m=\sigma((b-s_m)/a)$. Holding only the arithmetic mean or centering probabilities after a sigmoid cannot isolate these effects. The deployed constraint fixes each disabled response direction and both disabled routing distributions, including the second set average. When routing is enabled its confidence term uses the frozen anchor surprise. A weighted mean can still move while the arithmetic mean is fixed. [Training equations and actual gradients](constrained-training.md)

The data can test three interpretations of a normal explanation on the same return.

* **D, observed support.** A template declares a predictive law $p_m(W\mid X)$ for a separate patch observation $W$. Assigning more probability to what is subsequently observed earns a better log score on the same discrete outcome space. The query's measured distances and the normal population used to estimate the law determine its scale.
* **R, relative choice.** A routing distribution $\pi_m(X)$ determines which available laws contribute. Its invariance to a common logit offset prevents it from identifying absolute support by itself.
* **U, evidence sufficiency.** The estimate can be sensitive to which enrollment blocks were observed, or to the amount of physical evidence. Measure these before observing the partner and let them control reliance on the forecasts. They need not be separate anomaly detectors.

For a source-only reference law $p_0$, score the prospective mixture

$$
p(W\mid X)=(1-g(X))p_0(W\mid X)+g(X)\sum_m\pi_m(X)p_m(W\mid X).
$$

On an actual repeat, the evidence supplied by a template relative to the source is $\log[p_m(W\mid X)/p_0(W\mid X)]$. Its conditional expectation under the true repeat distribution equals the reduction in KL divergence achieved by the template. This gives a testable target for a single-scan predictor of a template's incremental support. The realized ratio itself requires the second observation. The test here fits the mixture by a proper score and measures that incremental support on normal returns; the four deployment arms above do not read partner observations. In particular, the gate measures predictive reliance, not the probability that a return is normal. Even two worlds with the same whole distribution of normal scans and repeat measurements can have opposite optimal anomaly rankings if their outlier distributions concentrate on different returns. Absolute anomaly posterior odds require additional assumptions about outliers and their frequency. [Gneiting and Raftery, logarithmic score](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf#page=7)

### Independent witness results

An empirical template forecasts a 19-class by six-count-bin distribution from 12,213 mapped enrollment sources. Allocate each point to its four actual identities, weight the probability sample by frame size, and shrink each identity histogram by eight observations toward the smoothed enrollment law. The source forecast combines host and surrounding semantics (fitted context weight 0.080) with a categorical source-to-partner count transition. Fit mixture coefficients on 7,755 ordinary corroborated optimizer points. A peer without a mapped label contributes only its observed count likelihood, obtained by summing the joint prediction over classes. The reported loss uses the same event for every competing mechanism on each point. The mixed-observation loss describes the labels available under this registration/annotation process.

For the reliability gate use the maximum total-variation change of the routed law on deleting one of the three enrollment blocks and the source's measured physical agreement. Fit one logistic gate with a 0.001 squared penalty on standardized slopes. Both measures are available on the first scan. The leave-block sensitivity describes variation across the three enrollments; it does not yield a confidence bound on the whole normal world. After seeing the initial normal results, add a simpler control grouping exactly the same enrollment points by the host's predicted class and mixing their laws by the query's host probabilities. Also inspect gates with each input alone and remove probe frames 219, 289 and 309, whose partners had appeared in the physical anchor's enrollment or validation. No additional deployment model was selected from this diagnostic.

| Held corroborated panel | Queries / mapped peer | Source alone | Simple host groups + source | Four routed templates + source | Reliability gate | Routed minus source, 95% block interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary probability sample | 2,751 / 2,668 | 0.72001 | 0.72135 | 0.71980 | 0.71828 | -0.00020 [-0.00619, +0.00656] |
| Original verifier active | 617 / 407 | 0.65410 | 0.65606 | 0.66468 | 0.66440 | +0.01059 [-0.00302, +0.02405] |
| Final high normals | 715 / 341 | 1.69446 | 1.68018 | 1.57707 | 1.58789 | -0.11739 [-0.25358, -0.01170] |
| Source host wrong | 495 / 493 | 3.43175 | 3.40101 | 3.17082 | 3.16161 | -0.26093 [-0.27135, -0.23288] |
| High, excluding previously exposed partners | 484 / 204 | 1.58199 | 1.56487 | 1.48006 | 1.48851 | -0.10193 [-0.28487, -0.00972] |
| Host wrong, excluding previously exposed partners | 280 / 280 | 3.53038 | 3.49912 | 3.27312 | 3.26116 | -0.25726 [-0.28414, -0.20291] |

All values are natural-log losses. The uniform and routed mixtures learned weights of 0.0746 and 0.0936 for the template forecast. The pooled global enrollment law received weight zero. The advantage of actual routing over host grouping on host errors was −0.23019 log units (95% temporal-block interval −0.24099 to −0.20806). On ordinary points it was −0.00155 (−0.00637 to +0.00389). Of the 0.26093 reduction over the source on host errors, about 0.0136 came from predicting physical count and 0.2473 from the mapped class conditional on count, on the all-query denominator. Both methods still face incomplete labels and correlated patches from one drive. The same gate only reduced ordinary loss by another 0.00152 versus fixed routing, and increased loss in the high-score panel. Relative to routed predictions the extra ordinary loss reduction has a within-drive block interval of −0.00261 to −0.00028. The class-count forecasts and the source control have different factorizations; the host-group control also has fewer groups and fits its own blend. The comparison establishes the incremental forecast skill of these complete predictors on the stated panels. It does not identify the unique contribution of attention or a conversion from prediction gain to anomaly score.

The ordinary enrollment sample used to build these discrete predictive laws had zero bicycles, compared with three in the complete enrollment. All blocks can lack the same class while the leave-block sensitivity remains small. In the high-score panel 57 of 341 mapped peer labels had no registration in this sample; all 57 were other-vehicle. Smoothing yields finite scores for these outcomes without supplying real class observations. The 5,048 registered probe patches are a subset of the actual normal population. For ordinary estimates use the probability sample's design weights. For each hard panel use the inverse probability of selection into the union of the original strata. Block intervals describe resampling ten held source frames as five consecutive pairs. Neither a predicted-class mistake nor a later repeated physical patch is an anomaly label.

A subsequent source-observable check used the cohort's existing host-confidence threshold (maximum class probability below 0.75). Across 699 corroborated queries, including 315 mapped peers, fixed routing improved observed-event NLL over source alone by 0.04142 (paired block change −0.05719 to −0.02351), and over the host-group alternative by 0.03747 (−0.05536 to −0.01862). This diagnostic can be identified at deployment without the source or peer category label. How to convert that forecast advantage into an anomaly-score change remains open.

## Which changes can be distinguished on actual normal returns?

On the old mixed fit, re-evaluate the same nonlinear readout for all eight combinations of the common response, centered response and the two routing distributions taken together. Switch the measured routes from their source model and freeze them for every response intervention. All-original and all-trained endpoints match their respective forwards. Among 3,151 sampled originally active normals the average clipped term was 0.32270 on the anchor, 0.16637 under the common shift alone, 0.34922 for the contrast alone, and 0.22069 for routing alone. Holding the raw mean fixed and combining contrast with routing gave 0.25148; the full update gave 0.13592. On this same normal population, an improvement in reference preference can increase the local anomaly contribution. The directions are independent as controlled inputs; their effects need not add through the nonlinear readout. The common shift can depend on the whole retrieved set. [Full factorial, relative-target KL and the two routing distributions](tail-controls.md)

For the separately trained checkpoints, active-panel pair-order accuracy (actual relative surprise versus actual independently enrolled class probabilities, target ties excluded) was 43.48% at the anchor, 43.48% for common, 46.27% for contrast, 43.48% for routing and 45.75% for contrast plus routing. There were 14,952 informative pairs across 2,492 centers. The matched full update reached 43.41% by this measure even while reducing centered sigmoid MSE. The constrained arms' zero-update deployments exactly reproduced the archived physical-anchor predictions, original slots, logits, ordered four identities, distances, all four responses and both routing distributions on all 254,513 observed points of two complete held normal scans. The ancestor's earlier 224-scan full parity is documented separately. [Constrained fits and exposure](constrained-training.md) · [Previous full parity](normal-tail-learning.md)

Mask an empirical category target if its mapped class has zero global enrollment observations. Determine source and collaborator label availability separately. An eligible geometric witness can still train physical agreement with missing category evidence. All 20,480 matched draws are the same across the arms; nine draws used the physical-only peer fallback. A category simply absent from all the optimizer's mapped targets cannot demonstrate an AP gain due to this mask. To test its direction, delete only the registration labels of the observed car class while keeping the predicted logits fixed on 955 ordinary training cars. Without masking, every one of their 3,820 reference logits would be pushed toward lower agreement, with a mean BCE derivative of +0.96434. The mask removes this semantic gradient; 213 corroborating physical observations remain. This is an imposed omission with real observations. None of the four integrations reads the actual query class at deployment. [Availability counts and sign check](tail-controls.md)

## Is the missing explanation in the four candidates?

Compare the four archived joint IDs with appearance-only, measured-geometry-only and a budget of two appearance plus two distinct geometry IDs. The modalities use different query information but refer to the same 512 identities. The geometry route uses raw metric measurements alone. Among 3,157 mapped source host errors, a true-label oracle choosing within those four improved NLL from 0.7050 to 0.5730 with the mixed candidates (paired change −0.1788 to −0.1005). Using the same deployable two-distance rule in both lists, NLL changed from 1.1744 to 1.1501 (−0.0859 to +0.0404). On ordinary mapped normals it rose from 0.1035 to 0.1085 (+0.0031 to +0.0078). The high oracle availability of a class does not establish the ability to recognize that class from these inputs.

A later matched substitution kept both appearance candidates and took the geometry candidates from a different normal point in the same scan at comparable range and fine-cell density. On 3,136 matchable host errors, real geometry improved the deployable NLL by 0.0421 compared with substituted geometry (−0.0654 to −0.0181). Conversely, blindly switching to A2+G2 at the existing host ambiguity threshold gave a higher NLL point estimate on the 2,417 mapped ambiguous normals (+0.02312, interval −0.00855 to +0.06909). This is compatible with the independent repeat-prediction finding above: using the original four to interpret an ambiguous return and replacing two of those candidates to predict its source class are different interventions and targets. [Candidate definitions, matched physical evidence and controls](candidate-sources.md)

## How to interpret the detector comparison

The same raw observations, sampled identities, update count, initialization and loss definitions enter the constrained fits. A fixed routing channel cannot receive gradients from the category-mixture likelihood, and a fixed response channel cannot receive gradients from the absolute-response term. Their effective trainable directions therefore differ as the experimental intervention requires. The archived full model also couples learned surprise into log routing mass. Its old supervision lacked the new independent physical-only fallback on nine of the shared 20,480 training exposures. The matched full control with updated eligibility has normal diagnostics but no new development AP. A difference against historical full alone cannot identify a causal effect of enabling the common response at fixed routing equations. The four matched fits include a complete contrast-by-routing factorial at fixed arithmetic mean when the anchor forms its fourth cell, plus a separate common-only update. Cross-interactions involving a learned common response are available from the fixed-weight counterfactuals, not from every possible retraining condition.

### Dev-192 results

AP differences use the original 48.00149% deployment as the paired comparator. The 95% percentile intervals use 1,000 common draws of the 14 development sequences. The last three columns give detected anomaly points / distinct scan-instances for at most the stated normal false-positive budgets. Measurements use all 18,896,229 normal points and all 8,450 anomaly points. Strict inequality excludes cutoff ties, so realized alarm counts can fall a few points below budget.

| Model | AP (%) | Difference vs original (pp) [95% interval] | AUROC (%) | FPR95 (%) | 1,889 | 18,896 | 188,962 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original deployment | 48.00149 | — | 98.78976 | 5.81064 | 3,728 / 133 | 5,305 / 160 | 7,263 / 219 |
| Frozen physical anchor | 47.98068 | — | 98.78805 | 5.81354 | 3,727 / 133 | 5,306 / 160 | 7,261 / 219 |
| Historical full relation | 46.70063 | — | 98.79481 | 5.76818 | 3,664 / 127 | 5,256 / 160 | 7,268 / 221 |
| Common | 46.36718 | -1.63431 [-2.55829, -1.13586] | 98.78999 | 5.79469 | 3,584 / 125 | 5,272 / 160 | 7,262 / 219 |
| Contrast | 48.30587 | +0.30438 [+0.09421, +0.64031] | 98.78697 | 5.81532 | 3,771 / 134 | 5,318 / 160 | 7,260 / 219 |
| Routing | 47.74340 | -0.25808 [-1.53312, +0.48086] | 98.79072 | 5.77282 | 3,717 / 126 | 5,268 / 158 | 7,267 / 220 |
| Contrast + routing | 48.12700 | +0.12551 [-0.84950, +0.64952] | 98.78952 | 5.78808 | 3,757 / 128 | 5,302 / 160 | 7,258 / 219 |

Only the contrast-only model had a positive individual AP interval against both the original deployment (+0.30438 points, above) and the physical anchor (+0.32519, +0.12411 to +0.60625). On these same 192 scans it preserved all 133 strict instances and gained one, while gaining 49 anomaly-point alarms and losing five versus the physical anchor. At the middle and wide ceilings it retained the exact instance sets; tied cutoffs at the widest setting produced 188,959 normal alarms. As a multiplicity sensitivity after seeing the point estimates, the Bonferroni 98.75% paired percentile interval across four predeclared comparisons versus the original for contrast-only was +0.00985 to +0.80633. Each such tail uses about six of the 1,000 draws. These are development-sequence intervals for one deployment training seed. They do not establish transfer to a new drive, training seed or hidden test.

At fixed arithmetic mean, learning contrast in addition to routing was associated with +0.38360 AP points compared with routing alone (+0.09623 to +0.98505). Adding routing to contrast changed AP by −0.17887 (−1.03846 to +0.28431). The descriptive AP interaction, (joint − routing) − (contrast − anchor), was +0.05840 (−0.25513 to +0.55572). The data do not identify an advantage of learning both mechanisms over learning contrast alone. Compared with the archived full mixed model, joint gained 1.42637 points (+0.97337 to +2.17342), subject to the objective and routing-coupling differences above. Sampling, optimizer, and the real independent targets are shared; the optimization directions and the metric's nonlinearity are part of this comparison.

At the strictest budget the combined model raised anomaly hits from 3,727 to 3,757 compared with the anchor, while coverage fell from 133 to 128. Six lost scan-instances had previously contributed 1, 2, 8, 2, 1 and 3 hits. Retained instances gained 46 hits in total, and a newly hit instance contributed one. In contrast, the common-only model lost eight strict instances with no newly hit instances and lost 1.61350 AP points relative to the anchor (−2.53961 to −1.12099). Increasing point recall at a fixed false-alarm rate can coexist with losing coverage of smaller or barely detected instances; the counts here identify their old hits, not their physical sizes.

### Paired replay of complete normal scans

The same 1,192,631 eligible normal returns were replayed for each fitted checkpoint. Every frozen parent score and local term on the archived sampled slots matched its original value. These counts use strict exceedance at the original cutoffs. The original sequence-201 threshold is 3.34184. The source set and thresholds differ from the Dev budget comparison.

| Model | Local verifier active | Above frozen per-frame q99 | Above frozen calibration q99 | Calibration alarms entered / left |
| --- | ---: | ---: | ---: | ---: |
| Physical anchor | 4,659 | 11,920 | 19,931 | — |
| Common | 3,424 | 11,965 | 19,982 | 168 / 117 |
| Contrast | 4,916 | 11,958 | 19,956 | 30 / 5 |
| Routing | 2,877 | 11,840 | 19,817 | 1 / 115 |
| Contrast + routing | 3,456 | 11,906 | 19,866 | 11 / 76 |

Contrast-only added 25 final normal alarms at the old calibration cutoff (30 entered and 5 left). Its AP gain therefore occurred without a general reduction of this held normal tail. At the original deployment's strict numerical Dev cutoff, it gained 45 anomaly hits with six more normal alarms before resetting the candidate threshold to match the official budget. Using each checkpoint's own sequence-201 q99 instead, the common / contrast / routing / combined models produced 106,647 / 108,648 / 108,278 / 108,477 Dev normal alarms and detected 6,829 / 6,842 / 6,837 / 6,841 anomaly returns, respectively. Official calibration and development scoring took 453–458 s per model sequentially on the same laptop GPU.

### What can move into the next model?

The strongest measured state keeps the inherited pointwise mean and both routing distributions while learning a relative correction for each of the four actual references. Its anomaly ranking and low-alarm coverage improved together on this Dev population. This supports retaining this constrained operator as a research starting point. The evaluated deployments still inherit normal retrieval identities, marginal scores, calibration and the region readout. Evidence sufficiency currently masks unavailable training targets; the predictive reliability gate and independent candidate generators were tested on normals only.

The remaining question for learning the common level is precise: can a source-observable, independently validated gain over a reference-free forecast predict **when** changing absolute support reduces false alarms at preserved instance coverage? The witness study gives one such test on ambiguous observations. The coverage census and the donor substitution show why lack of enrollment, failure to retrieve a good candidate, and failure to recognize an available one need different evidence. Independent-seed and new-scene confirmation of the contrast-only detector remain outstanding. No formal Auto Research selection was run.

## Reproduction

Use the normal dataset, project Python environment, original checkpoint and completed physical-anchor evaluation described in the [training report](constrained-training.md). Use fresh output files. For the following commands the four measured fits and their zero-update initializations have the names `assets/runs/response-{mode}` and `assets/runs/response-{mode}-init`. Training never reads Dev scores. The geometry/appearance retrieval and witness experiments do not change these four detectors.

```bash
r=assets/runs
cohort="$r/normal-tail"
python tests/predictive_evidence.py "$cohort/cohort.npz" "$cohort/predictive-report.json"
python tests/response_parity.py "$r" "$cohort/response-parity.json"
for mode in contrast-routing common contrast routing; do
  run="$r/response-$mode"
  python prepare.py evaluate "${run}-dev" --checkpoint "$run/model.pt" --parent "$r/compatibility-anchored-dev"
  python tail.py "$cohort" --readout-check "$run/model.pt" --report "$run/paired-normal.json" \
    --calibration-report "$r/compatibility-anchored-dev/result.json"
  python tests/tail_ranking.py "$r/unified-init-dev" "${run}-dev" "$run/ranking-vs-deployment.json"
done
python tests/response_comparison.py "$r" "$r/response-contrast-routing/factorial-evaluation.json"
python tests/tail_ranking.py "$r/relation-mixed-dev" "$r/response-contrast-routing-dev" \
  "$r/response-contrast-routing/ranking-vs-relation-mixed.json"
```
