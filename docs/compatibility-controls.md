# Matched normal learning controls for the verifier

## Does a physical parameterization help on an actual revisit?

The models receive the same source LiDAR measurements, the same 19 host category probabilities and all 53 inputs to the inherited verifier. The latter include neighboring semantic and physical context, range and all four ordered absolute log distances from the deployed retrieval. The models also receive the observed and departing return counts and sorted continuous distances in each sector. The explicit condition adds the 64-dimensional inherited verifier key of each actual retrieved reference. The implicit condition processes the query and each distance through the same trainable response network, learns its own attention and pools its own weighted and unweighted response vectors. Both use all 14,688 trainable parameters. The persistent key bank is frozen in this comparison. Thus the intervention estimates the value of supplying retrieved key vectors to a trained verifier, conditional on access to the real retrieval distances.

The structured condition adds a query-dependent linear response to two source measurements per sector, the mean and RMS unsigned point-to-plane distance in meters. Both are centered within the fit quadrant/count cell and scaled by fit dispersion. The generic condition applies the same learned coefficients to two coordinates of the learned hidden representation per sector. Its network can also read the actual physical moments directly. Each design starts at identical predictions for every return. The geometric score starts at the empirical fit probability for the sector's quadrant and count pair. The category score starts at the source host's category probabilities. These are independent-sector and categorical likelihoods, respectively.

Use the 9,410 original fit centers and the 4,362 centers of the earlier confirmation cohort. The 20 input training frames and ten confirmation input frames are disjoint. This comparison reuses the previously examined confirmation set within sequence 206. Targets come from the actual next-scan slot of a closed three-scan local surface correspondence. Fitting gives equal weight to mean Bernoulli cross-entropy over measured sectors and mean categorical cross-entropy over uniquely mapped normal returns. Evaluation reports these endpoints separately. The same minibatches, 240 updates, batch size 128 and three seeds (206–208) apply to the four conditions. No anomaly labels or Dev-192 outputs enter this comparison.

| Model | Sector log loss | Category log loss | Macro recall on observed mapped categories |
| --- | ---: | ---: | ---: |
| Count baseline / frozen host | 0.24830 | 0.07461 | 91.43% |
| Implicit, generic | 0.25641 | 0.02402 | 94.87% |
| Implicit, physical | 0.24230 | 0.02231 | 93.02% |
| Retrieved keys, generic | 0.26843 | 0.03171 | 91.97% |
| Retrieved keys, physical | 0.24268 | 0.03595 | 90.55% |

Replacing learned basis coordinates with measured distance moments reduced sector loss in all five time blocks and all three seeds for both networks. The changes were −0.01411 without keys (descriptive five-block 95% interval −0.02390 to −0.00677) and −0.02574 with keys (−0.04425 to −0.01432). The matched physical estimators differed by +0.00038 for actual keys minus implicit (−0.00252 to +0.00250). Intervals enumerate all 3,125 five-block resamples, using the same draws for both arms and pooling the observed-sector denominators. Neither structured model reached the earlier 0.23709 of a two-coefficient, explicitly threshold-centered estimator on the same cohort. That earlier estimator uses a different physical basis. These results locate one component of the learning-efficiency gap: directly expressing a relevant dependence on measured distances helped at the fixed exposure.

Of 16,326 measured target sectors, 4,589 were positive. Fine-category supervision covered 9,399 fit and 4,272 confirmation centers across 11 observed categories; 2,755 confirmation returns belonged to one class. The generic implicit model reached the highest macro recall, while the structured implicit model had the lowest average categorical log loss. The latter's log loss advantage over its keyed counterpart had a five-block interval crossing zero (keyed minus implicit +0.01364, interval −0.00097 to +0.04660). Geometric correspondence selection already required agreement of fine labels where available. The categorical result describes a normal cohort enriched for stable category membership. It tests refinement of a strong source semantic prior. It cannot establish unknown-category rejection or predict detector AP.

## Can a fitted network distinguish the detector's own four compatibility targets?

The second comparison uses the exact per-reference soft targets from the deployed model's normal training. These targets measure how closely a registered future observation's physical support resembles each retrieved reference's independently enrolled physical profile. The implicit predictor receives the original query, surrounding context, the shared eight-neighbor representation, source measurements, all four absolute log distances, and the selected rank and its distance. The keyed predictor adds the actual frozen key to the first hidden representation. Both networks use each trainable coefficient, receive the same 80 minibatches of 128 centers per seed and start at a common probability of 0.5. No input carries a verifier score previously computed from the actual key. The controls fit on the frozen initial representation, while the production detector can update several representations. An additional persistence predictor substitutes the measured source support for the future support in the enrollment kernel. This physical comparator has access to reference profiles; it is useful for judging how much the underlying target varies across scans.

Across 1,286 fit centers and 956 validation centers, 271 and 153 distinct references occurred, respectively. Nine held source frames yielded eligible registered centers. The target was recomputed for every recorded center/reference using the saved future measurement and the model checkpoint's fixed enrollment state. The comparison held all records and ordered ranks fixed. Each learned control has 10,433 trainable parameters. The per-center reference error below removes the mean error across its four candidates before squaring; it specifically measures errors in distinguishing the four responses.

| Predictor on registered validation centers | Soft-target cross-entropy | Squared error | Within-center reference squared error |
| --- | ---: | ---: | ---: |
| Fit mean target by rank | 0.46777 | 0.02552 | 0.00539 |
| First-scan measurements in the enrolled profile kernel | **0.42320** | **0.01233** | **0.00195** |
| Implicit fitted network | 0.50488 | 0.02595 | 0.00564 |
| Fitted network with retrieved keys | 0.50859 | 0.02717 | 0.00546 |

Adding real keys raised overall log loss in all three seeds and in six of the nine held frames when averaged over seeds. It slightly reduced the centered squared error of the four responses. Both networks underperformed the simple rank prior in pooled log loss. The physical kernel reduced within-center squared error by 64% against the prior. The absolute mean target was 0.82952 and the mean within-center target variance was 0.00542. Adjacent validation frames belong to the same drive, and the small sample limits generalization.

The complete trained detector's validation cross-entropy fell from 1.21274 to 0.81610, leaving a substantial gap to the direct physical predictor on these same targets. The latter reuses the profile and similarity function specified by the target; it measures how well the current measurement can substitute for the next one. No category-outlier label enters that comparison. No observation about its detector AP follows from this advantage. The fitted controls additionally address how much the inherited learned key adds to a generic predictor when the metric distances already encode joint retrieval. These comparisons give the next design a concrete normal-learning target and a matched, inexpensive reference.

## Reproduction

From the repository root, use the fit and confirmation verifier features extracted by the [fixed-weight intervention study](verifier-interventions.md). The original witness data and confirmation correspondences are described in the [preceding study](conditional-evidence.md). On two CPU threads the first fit took about five seconds and the detector-target control about half a second, excluding the shared feature extraction. Independent replays exactly reproduced all scores and grouped totals.

```bash
python tests/compatibility_controls.py witness assets/runs/verifier-mechanisms assets/runs/template-witness assets/runs/verifier-mechanisms/controls.json
python tests/compatibility_controls.py detector assets/runs/compatibility/pairs.npz assets/runs/compatibility/model.pt assets/runs/verifier-mechanisms/detector-controls.json
```
