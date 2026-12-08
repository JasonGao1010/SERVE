# What does a normal template predict?

## Question and decision

Given the same center and first-scan neighbors, does selecting neighbors separately for each normal template improve prediction of a second scan? A template must commit to its mixing weight, evidence selection and component prediction before the second scan is observed. The second scan is supervision for a single-scan predictor. The experiment concerns normal returns in STU sequence 206.

The usual three-frame correspondence check already requires agreement between the two center normals. Predicting one center normal from the other would reward the enrollment rule. Use center-normal copying as a descriptive control. The primary target is surface structure in an outer annulus, beyond the fine patch used to accept correspondences. Define the same four horizontal quadrants for all templates. In each sufficiently observed quadrant, predict whether at least one quarter of the measured returns depart by more than 0.15 m from the second scan's central tangent plane. The annulus extends from 0.7 to 1.4 m. A quadrant with fewer than three returns supplies no target. Record observation coverage and sector prevalence.

Compare five predictors on matched examples, targets, training exposure and seeds. A center-only joint predictor measures how much is already available at the center, including context inside frozen host features. A predictor with separate appearance and geometry paths can use both modalities' neighborhoods but cannot learn cross-modal interactions before its additive readout. An ordinary joint spatial predictor can use those interactions without named templates. Compare templates with shared neighbor weights against the same templates with template-specific weights. Swapping only the neighbor weights between templates at evaluation tests whether evidence was useful to its assigned template.

The primary contrast is template-specific minus shared negative joint log probability per observed sector. Lower is better. Marginalize missing target sectors. Also report marginal Brier score, seed and temporal variation, and behavior on centers with high predictive uncertainty and centers with sparse observed context. Fit preprocessing and difficulty cutoffs using fit observations and evaluate on held-out temporal blocks. Compare differences on the same returns. Compare directly against the first scan's measured surface pattern, both with the learned models' neighbor budget and with the full first annulus. Report agreement between the second and third measurements on mutually visible sectors. Template usage alone measures neither specialization nor predictive value.

Use normal optimizer frames only. The 20 fit triple starts are 20, 26, 36, 43, 50, 60, 66, 93, 103, 110, 116, 123, 133, 160, 166, 176, 183, 190, 200 and 206. The ten held-out starts are 300, 306, 310, 316, 320, 326, 330, 336, 340 and 346. Each triple contains its start and the two following scans. Adjacent held-out triples in each ten-frame interval form one temporal block for descriptive paired uncertainty. The frozen semantic host previously saw sequence 206. Reserve the new predictor's held-out blocks from fitting, including preprocessing, and interpret block variation within this single drive accordingly. Compare seeds 206, 207 and 208 on the same input identities per seed at 960 optimizer updates, and record the 240-update checkpoint as a short-fit sensitivity check.

## What the objective identifies

Let the first-scan inputs be $x,c$, the observed sectors of the second scan be $y$, and the template logits be $b_m(x,c)$. The predictive likelihood is

$$
\sum_m \operatorname{softmax}(b)_m\,p_m(y\mid x,c).
$$

For any point-dependent scalar $k(x,c)$, replacing every $b_m$ by $b_m+k$ preserves every predicted probability and the entire training loss. It can change the ordering of points by their largest logit arbitrarily. Absolute normal support therefore requires a separately grounded center-to-normal compatibility measurement. A flexible conditional predictor may also predict a repeatable structure on an unknown object. The signed change in normal prediction loss has no direct conversion to anomaly AP.

The deployment comparison for a later anomaly-scoring candidate is the verified 48.0015% pooled AP initialization, including its low-false-alarm recovery. The witness study has its own predictive endpoint.

## Follow-up on direct geometric evidence

The first comparison found that direct persistence using the same 16 neighbors predicted the next scan more accurately than the learned models. This motivates a second question. Does a learned correction offer predictive information when it starts from those measured probabilities? For this follow-up reuse the original fit rows and introduce a separate held-out segment with triple starts 230, 236, 240, 246, 250, 256, 260, 266, 270 and 276. This segment was specified after interpreting the first comparison and before measuring the new models. Neither held-out segment supplies training examples.

Fit each quadrant's event probability on the training split conditional on its measured first-scan state (present, absent or insufficient observations), with Jeffreys smoothing. All three residual models start at the resulting product distribution. The ordinary joint model can correct each joint pattern. The two template models can correct the four sector logits for each component, with either shared or template-specific neighbor weights. Zero the final correction layer and compare each model's initial probability to the analytic reference. Use the original three seeds and the same 240- and 960-update exposures. The primary end point is the 960-update masked joint log loss per measured sector on the fresh segment. Separately examine marginal Brier error for sectors with exactly one departure among three or four first-scan neighbors, where changing one measurement can change the observed event. The latter comparison addresses a specific source of measurement ambiguity.

Evaluate the ordinary joint model with its original unconstrained initialization on these same fresh rows as a control for a change in the holdout population.

## First segment results

Six deterministic crop centers per triple yielded 9,410 unique fit returns (34,564 measured sectors) and 5,431 held-out returns (20,948 measured sectors, 4,372 departures). The first-scan appearance input has 19 frozen host probabilities. The nine physical inputs are range, remission, six entries of the local normal's sign-invariant projector, and its validity flag. Each quadrant contributes up to four radial-quantile returns with these same features and three relative coordinates. All predictive coordinates use the first scan's sensor axes. Registration uses the three poses. Fit and measurement use observed normal returns. The learned models see neither the following scans nor their sector visibility masks when producing probabilities.

| Predictor | 240 updates, log loss | 960 updates, log loss | 960 updates, Brier |
| --- | ---: | ---: | ---: |
| Center only | 0.44379 | 0.53387 | 0.14956 |
| Separate appearance and geometry with neighbors | 0.39580 | 0.45760 | 0.11834 |
| Ordinary joint spatial | 0.40087 | 0.46763 | 0.12732 |
| Templates, shared neighbor weights | 0.41036 | 0.44938 | 0.12355 |
| Templates, template-specific neighbor weights | 0.40293 | 0.45674 | 0.12319 |
| Same routed weights, cyclically swapped between templates | — | 0.46510 | 0.12479 |
| Sector base rates | — | 0.54155 | 0.17755 |
| Measured first sector, same 16-neighbor budget | — | 0.27929 | 0.08093 |
| Measured first sector, full first annulus | — | 0.20826 | 0.05238 |

All losses are in nats per measured sector. Brier is the mean squared error of marginal sector probabilities. Learned results are means of the three separately scored seeds. The final three rows estimate probability tables using fit rows. Controls with missing first-scan evidence have a separate state. The learned models use 7,160–7,256 parameters (7,256 for both template variants), 128 centers per update, and identical per-seed sample order. The 960-update endpoint sees all fit rows, with 122,880 draws per model and seed. All five learned models have lower mean held-out loss at 240 than at 960 updates. The longer budget was the declared endpoint.

At 960 updates, ordinary spatial prediction improved on center-only prediction in all five held-out time blocks. The mean pooled change was −0.06624. The template-specific minus shared log loss was +0.00736, with individual seed differences +0.00839, +0.01116 and +0.00253. The descriptive 95% block-resampling interval was [−0.00508, +0.01800]. This interval averages losses over seeds and enumerates all 3,125 resamples of the five temporal blocks, weighting by the number of measured sectors in each draw. These adjacent blocks come from one drive. The short endpoint favored routing by 0.00743 on average. The direction of the primary contrast depends on training exposure.

The learned template-specific weights differed: their mean pairwise total variation was 0.092–0.096, compared with zero for shared weights. Swapping just their template assignments at fixed model weights increased pooled loss by 0.00836 on average, with a small improvement for one seed. A change in the behavior of a trained model under this intervention coexists with the lack of a pooled advantage over a separately trained shared model. On high-entropy centers (top quartile cutoff in each seed's fit predictions), routed loss was lower for all three seeds, averaging 0.57253 versus 0.58725. This is a conditional result on a predictor-defined subgroup. Only nine of the 5,431 held-out centers had eight or fewer available neighbors and none had zero. This segment provides little evidence about calibration in the absence of observations.

A subsequent fixed-weight intervention hid neighbor observations on those same held-out centers. Keeping all, two radial positions per quadrant, or zero explicit neighbors gave 15.51, 7.78 and 0.00 visible neighbors per point on average. Routed marginal predictive entropy increased from 0.21055 to 0.21428 to 0.39863 nats and Brier error increased from 0.12319 to 0.12649 to 0.16200. The corresponding mean forecast event rates were 18.83%, 18.81% and 24.54%, against the same observed 20.87%. The shared-weight model showed a similar response. The center's first-scan host features still include spatial information. These are controlled interventions on a trained predictor; naturally empty neighborhoods were absent. Replaying the original study with this diagnostic reproduced all previously reported numerical results apart from elapsed times.

The first and second scans agreed on 94.36% of 20,793 jointly measured sectors, with a positive-event Jaccard of 0.763. The second and third agreed on 94.65% of 20,777 sectors, with Jaccard 0.771. Simply copying the first center normal gave a median absolute-axis error of 2.45 degrees and a 95th percentile of 8.95 degrees on the selected pairs. Persistence is a strong competitor even with identical input returns. This target provides evidence about repeatable local surface structure on registered, stable surfaces; it supplies no direct supervision for a category anomaly.

## Fresh segment results

The second segment had 5,807 centers and 22,489 scored sectors, including 3,599 departures. For the three predictor families and three seeds, zero-initialized residuals reproduced the direct physical predictor on every held-out row within an absolute error of 0.00000022 for probabilities and 0.00000111 for joint log loss. Training uses the same 9,410 returns as in the first study.

| Predictor on fresh data | 240 updates, log loss | 960 updates, log loss | 960 updates, Brier | Brier on 1,351 threshold-adjacent sectors |
| --- | ---: | ---: | ---: | ---: |
| Measured first sector, 16 neighbors | 0.22904 | 0.22904 | 0.06297 | 0.36030 |
| Ordinary joint, original initialization | 0.37671 | 0.38910 | 0.10618 | 0.27808 |
| Ordinary joint correction to measured first sector | 0.23583 | 0.30039 | 0.06659 | 0.30490 |
| Shared-template correction | 0.22162 | 0.24123 | 0.06280 | 0.27568 |
| Template-specific correction | 0.21989 | 0.24418 | 0.06156 | 0.26440 |
| Template-specific correction with swapped assignments | 0.22020 | 0.25402 | 0.06452 | 0.28424 |

The predeclared primary routed-minus-shared difference was +0.00295 nats per sector, with a descriptive five-block interval of [−0.00926, +0.01872]. After learning, both template variants had worse mean joint log loss than the initial physical predictor. Their marginal Brier scores improved slightly. Joint log loss also measures the probability assigned to the observed combination of outcomes. The two metrics can move in opposite directions.

On the threshold-adjacent sectors, the routed-minus-shared marginal Brier difference was −0.01128. The seed-averaged difference favored routing in all five temporal blocks; the descriptive block interval was [−0.01976, −0.00490]. Exchanging the template assignments increased boundary Brier by 0.01984. This subset was specified before measuring the fresh segment. These effects raise a further physical alternative: the reference table combined all positive first-scan sectors, although one and four departures carry different information about how close the measurement is to the threshold.

## Does the template recover information lost by thresholding?

To test that alternative after inspecting the residual results, use a normal-fit table for each quadrant indexed by the number of selected returns and the number departing from the plane. The inputs are the **same 16 returns** as for the learned predictors. A single departure in four and four departures in four now have different fitted probabilities. Each observed count cell uses Jeffreys smoothing, with the quadrant's fit rate as fallback for an unseen cell. Only one scored sector on the fresh segment required the fallback.

| Conditional count control | All-sector log loss | All-sector Brier | Threshold-adjacent Brier |
| --- | ---: | ---: | ---: |
| Original segment | 0.24260 | 0.06714 | 0.24815 |
| Fresh segment | 0.20135 | 0.05308 | 0.25887 |

The count control accounted for the improvement over the coarse measured reference on both segments. On the fresh boundary subset its Brier was 0.00552 lower than the routed residual's mean. The count control had the lower value in three of five blocks. This comparison was prompted by the outcomes, and both segments were visible when the count control was specified. It is a concrete competing explanation for the apparent benefit over a binary physical input. It leaves open whether template-specific evidence could improve prediction *conditional on the actual count*, and whether any such improvement would transfer to anomaly ranking.

The present study supports using actual neighborhood measurements and keeping their strength visible when testing more complex models. The swap intervention demonstrates that the routed predictors use their assignments. The primary comparison and count control do not establish a need for template-specific spatial selection on these targets. The labels describe the sampled geometry of a stable local surface. Dynamic objects, unobserved sectors and novelty of a semantic category are different questions. Template identities were latent, with no independent identity target or claim of a unique meaning.

## Reproduction

From the project environment in the Git root, use fresh output directories. The first command collects the original normal-fit and held-out triples. The second retains those fit observations, collects the follow-up evaluation triples, and reports both the residual models and the conditional count control.

```bash
python train.py witness assets/runs/witness-first
python train.py witness assets/runs/witness-followup --residual-from assets/runs/witness-first/observations.npz
```

The stored study used `assets/runs/template-witness/observations.npz` and `new-witnesses.npz`. The first fit is in `fit/result.json`, the residual comparison in `residual/result.json`, and the later count analysis in `counts.json` under the same study directory. To reproduce fits from an existing archive, pass it explicitly with `--observations`. Match the appropriate archive to the study stage. The primary CPU replay (including the missing-context diagnostic) used 30.13 s wall time and 1.07 GiB peak process RSS. The residual fit used 24.93 s and 1.03 GiB. Each used two CPU threads. Feature extraction separately uses one frozen-host pass per first scan. The ten follow-up triples took 29.37 s to collect and used 2.55 GiB peak process RSS. An independent raw-data check on two held-out triples recomputed sector measurements at 24 scan slots, agreeing on all 86 measured sector outcomes and their masks.
