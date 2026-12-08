# Training-seed confirmation of relative template response

## Comparison fixed before new development scoring

Evaluate both existing contrast-only normal fits with minibatch draw seeds 207 and 208, in that order. These are all of the auxiliary draws in the previous experiment. Their normal diagnostics were available. Both checkpoints received their first Dev-192 evaluation in this study. Use their unchanged 80-step checkpoints, fixed four-reference routing, the original evaluation program, sequence-201 calibration and the same Dev-192 points, instances, false-positive ceilings and handling of ties. Retain seed 206 (48.30587% AP) as the architecture reference and the original 48.00149% deployment as the fixed comparator. Use the frozen 47.98068% physical initialization as the secondary comparator. Never choose a checkpoint from the new scores.

Report AP for each draw, paired differences from the original, and identities gained or lost at all three fixed normal false-positive budgets. Check whether each independent draw exceeds 48.00149% and whether it retains the original 133 strict scan-instances and gains another. These are separate replication questions. Report the mean signed AP difference across the two new draws and its paired development-sequence sensitivity. Resampling the same development sequences quantifies uncertainty conditional on the fitted checkpoints. All draws share data, normal supervision and initialization. The repeated development population measures training-draw sensitivity on that population.

## Development results

The complete evaluations used the same 192 scans, 14 sequences, 18,896,229 normal points and 8,450 anomaly points. Intervals are paired 95% percentiles over 1,000 draws of the same development sequences. Both confirmation draw seeds received their entire normal-only fit before any of these new evaluations.

| Training draw | AP (%) | AP difference vs historical, pp [95% interval] | AUROC (%) | FPR95 (%) | Anomaly hits / instances at 1,889 | At 18,896 | At 188,962 |
| --- | ---: | --- | ---: | ---: | --- | --- | --- |
| Historical deployment | 48.00149 | — | 98.78976 | 5.81064 | 3,728 / 133 | 5,305 / 160 | 7,263 / 219 |
| Physical initialization | 47.98068 | — | 98.78805 | 5.81354 | 3,727 / 133 | 5,306 / 160 | 7,261 / 219 |
| 206, prior research reference | 48.30587 | +0.30438 [+0.09421, +0.64031] | 98.78697 | 5.81532 | 3,771 / 134 | 5,318 / 160 | 7,260 / 219 |
| 207, confirmation | 48.29664 | +0.29515 [+0.08182, +0.63053] | 98.78690 | 5.81655 | 3,773 / 134 | 5,317 / 160 | 7,259 / 219 |
| 208, confirmation | 48.30348 | +0.30199 [+0.10353, +0.65120] | 98.78693 | 5.81599 | 3,773 / 134 | 5,317 / 160 | 7,260 / 219 |

Across the two confirmation fits, the mean of the individual AP gains was **+0.29857 pp** [+0.09360, +0.64066]. Relative to their trained physical initialization, seed 207 gained +0.31596 pp [+0.11310, +0.56997] and seed 208 gained +0.32280 pp [+0.12666, +0.59814]. The fitted seed-206 checkpoint remains the architecture reference. The fixed historical deployment remains the protection benchmark. AP is higher at all three training draws. AUROC is slightly lower and FPR95 slightly higher on all three.

Every draw retains precisely the same 133 strict scan-instances and adds the same one, ID 9240578. After observing that identity for seed 207 we measured its minimum first-hit false-positive budget, counting all normal returns scoring at least as highly as its best anomaly point (including ties). That budget fell from 2,156 for the historical model and 2,178 for the physical initialization to 1,414 / 1,419 / 1,417 for draws 206 / 207 / 208. Relative to the historical deployment the two confirmation draws each gained 54 strict anomaly-point alarms and lost nine. Both retained the exact middle and widest instance sets. At the widest budget seed 207 lost four anomaly-point alarms and 208 lost three. Excluding cutoff ties produced 18,895 actual middle-budget normal alarms for seed 207 (three ties), and 188,959 actual wide-budget alarms for 206 (nine ties). The other reported operating points used the full budget.

At the separate sequence-201 calibration q99, draws 207 and 208 produced 108,641 / 108,651 Dev normal alarms and 6,843 / 6,842 Dev anomaly hits. The original model produced 108,064 / 6,838. Among the 1,889 strict false alarms, the largest native-predicted groups remained person (664 / 663) and pole (446 / 445). These are predictions by the frozen host. The two evaluations took 458.7 and 461.1 seconds separately, with peak allocated GPU memory 1.04 GiB and peak process RSS below 3.8 GiB. They share the host, physical initialization, bank, training observations, calibration population and repeatedly examined Dev-192. The result isolates sensitivity to optimizer draws in this experiment.

## Architecture migration from raw scans

Replay the frozen learned seed-206 checkpoint with its own implementation at `f92a324`. Compare the migrated centered operator on identical observations through its deployed prediction path. Both implementations saw 26,490,061 observed points across 32 calibration and 192 development scans, including returns excluded from the pooled metric. Every point score and all 105,960,244 ordered reference identities, per-reference distances, responses, contextual weights and relation masses matched exactly. The complete development score file was byte-identical to the archived evaluation. Every native logit, semantic prediction and point slot also matched. Strict alarms and cutoff-tie identities matched for both normal and anomalous points at every operating point. The measured AP was **48.30587%**. The paired two-path run took 795.1 seconds, with 1.40 GiB peak allocated GPU memory. The intrinsic full detector has 792,897 parameters, compared with 793,023 in the contrast checkpoint. These counts include the entire detector, while the parameter count trained in this relation study falls from 688 to 562. The [operator report](intrinsic-response.md) describes the remaining fixed absolute level, routing and FP32 arithmetic.

Starting from the same trained physical initialization, the **new operator itself** received 80 normal-only updates at draw seed 206. The independently scored checkpoint reached **48.305873375% AP**, versus 48.305873394% for the inherited learned state and 48.001488569% for the historical deployment. The paired improvement over the historical model was +0.30438 pp [+0.09421, +0.64031]. Strict, middle and wide anomaly hits / scan-instances were 3,771 / 134, 5,318 / 160 and 7,260 / 219. All alarm and cutoff-tie identities at all three budgets matched the learned research reference. Of 18,904,679 eligible scores, 187,982 differed from the old 206 fit, with maximum absolute difference $9.54\times10^{-7}$. The fitted sequence-201 q99, opposite-half FPRs and Dev calibration alarms / hits were identical. The standalone evaluation took 451.9 seconds with 1.04 GiB peak allocated GPU memory. The two trained models used the same optimizer draw and physical initialization, so this tests the architectural change under matched training. Independent draw evidence comes from the two confirmation fits above.

The centered utility provides a learnable relative template response on the deployed path. The empirical direction and its limitations are measured by [fixed-route permutation tests](routing-covariance.md). Absolute level, shortlist, marginal evidence, calibration and spatial readout still depend on inherited state. The normal witness evidence below tests when template forecasts help and supplies no identified sign for a new common anomaly-score shift. The evaluations support this operator as the architecture research starting point. They do not establish the superiority of fixed over jointly trained routing across seeds, or performance on another drive.

## Additional normal observations

Before reading the new forecasts, designate all four later probe sources in the existing sequence-206 split (319, 329, 339, 349) and the two preceding scans of each for an independent check of the conditional-gain rule. Use the original physical-anchor cohort sampler, 1,024 ordinary draws per source, the same enriched strata and three-scan registration. Keep all fitted laws, feature standardization, slopes and selection cutoffs fixed from earlier optimizer frames. The time extension uses the same drive and frozen upstream detector. Report per-frame estimates to show sensitivity to these four scenes.

For a separate normal diagnostic of physical selection, keep the original four IDs and their existing contextual route. Give the geometry selector only the eight actual measurements on the source. Within those four, compare its preferred identity against the other three using (1) standardized eight-coordinate squared error to an independently registered patch and (2) log probability of that peer's mapped category under existing enrolled profiles. Report ordinary corroborated points, ambiguous-host points and old-verifier-active points. Break equal source distances by splitting selection weight equally over exact ties. Use a control that selects the best of four from the preceding scan's measurement only as an oracle for physical error. Evaluate the original ten probe frames with their specified sampling weights. No candidate, routing or anomaly-score change follows from the diagnostic.

In the geometry experiment report the same fixed comparison on the four later probe frames as well, using their original sampling design. None of these diagnostics trains a new selector. For the intrinsic operator, evaluate the unchanged migration of the learned seed-206 state against that checkpoint's archived code and complete scores. Separately evaluate the new operator trained from the same physical initialization for 80 steps with draw seed 206, using the historical deployment as paired comparator. This second evaluation measures the learned function when the redundant directions have been removed from optimization. Do not choose an update count or seed from these results.

The additional normal source frames were reserved by the existing split. All eight earlier partner/closure frames had appeared in read-only validation of the older physical anchor (triples beginning at 316, 326, 336 and 346). The source frames, partners and closure frames are disjoint from fitting the new witness laws and gain regressions. The four sources provide a temporal transfer check for the fixed predictor on this drive.

[Cross-fitted gain estimates and transfer](conditional-gain.md) · [Geometry within the original four](candidate-sources.md#independent-geometry-within-the-original-four)

## Reproduction

Use the project environment and retained local normal-fit checkpoints. Prediction reads a single scan. Development targets enter only after scoring for evaluation.

```bash
r=assets/runs
for seed in 207 208; do
  python prepare.py evaluate "$r/response-contrast-$seed-dev" \
    --checkpoint "$r/response-contrast-$seed/model.pt" --parent "$r/compatibility-anchored-dev"
done
python tests/response_comparison.py "$r" "$r/response-contrast/seed-confirmation.json" --draws
python tail.py "$r/normal-tail-later" --extend "$r/normal-tail"
python tests/candidate_sources.py within-four --cohort "$r/normal-tail-later"
python tests/conditional_gain.py "$r/normal-tail/cohort.npz" "$r/normal-tail/predictive-report.json" \
  "$r/normal-tail-later/conditional-gain.json" --held "$r/normal-tail-later/cohort.npz"
python tests/native_parity.py --reference contrast --checkpoint "$r/intrinsic-migrated/initial.pt" \
  --output "$r/intrinsic-migrated-dev"
python prepare.py evaluate "$r/intrinsic-206-dev" --checkpoint "$r/intrinsic-206/model.pt" \
  --parent "$r/unified-init-dev"
```
