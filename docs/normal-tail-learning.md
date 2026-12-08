# Normal explanations for difficult LiDAR returns

## What would count as progress?

The starting detector is the normal-trained physical-anchor checkpoint at `ddc61ca`. Its Dev-192 AP was 47.98068%, and it hit the same scan-instance identities as the 48.00149% deployment reference at all three false-alarm ceilings. Direct physical compatibility training reached 48.03099% with six fewer scan-instances at the strictest ceiling. Across the same 14 development sequences, direct minus physical-anchor AP was +0.05031 percentage points (paired 95% interval −0.74991 to +0.94350). These are separate reference functions. The current study asks whether real, independently observed evidence about a known normal category helps a retrieved reference explain an ambiguous return, and whether a verifier trained on this evidence improves the actual anomaly ranking. All normal fitting and rule choices precede the candidate's Dev-192 scoring. No development label supplies a fit target, weight, sampling criterion or decision threshold.

Mapped normal annotations can constrain which references explain a query. Template identities can correspond to multiple classes. A useful comparison is Neighbourhood Components Analysis, which learns a distance from the probability of selecting a neighbor with the query's class. A relative class-selection objective alone permits every available reference to be a poor absolute match. Here absolute observed distances and the enrolled physical profile remain observable for every retrieved identity, and the trained response is used in the deployed point score. A class-prediction advantage and a category-outlier detection advantage are separate empirical questions. [Goldberger et al., Sec. 2](https://proceedings.neurips.cc/paper_files/paper/2004/file/42fe880812925e520249e808937738d2-Paper.pdf#page=2)

## Why inspect the normal tail?

At an anomaly point's score, let $T_a$ and $F_a$ count all anomalies and normals at or above that score. With the official tie convention, average precision is the mean over actual anomalies of $T_a/(T_a+F_a)$. Moving only normal scores down holds $T_a$ fixed and can only decrease $F_a$. A learned mapping can also move anomaly scores, so a fall in normal-tail scores alone cannot establish that AP improved.

In addition to official AP and hits, fix the identities of the original model's normal returns above and below its 0.01%, 0.1% and 1% empirical inlier FPR cutoffs. For each resulting disjoint group, compare how many normal–anomaly pairs are ordered correctly under each model, giving ties half credit. These counts sum to the actual change in AUROC and are invariant to a common increasing recalibration within each model. They locate changes in ordering associated with the old normal tail. They do not assign causal effects to normal scores or anomaly scores separately. The complementary per-positive precision calculation reproduces total AP. After the mixed arm's official score was available, we also counted normal and anomaly entries and exits at each comparator's fixed numerical cutoff. This diagnostic measures score movement on the inherited scale; common recalibration can change both counts.

## What moved into the unified verifier?

The migrated checkpoint carries the trained physical-anchor state. Previously, a two-output network produced a per-template response and a relative routing logit, and a separate 51-coefficient physical correction was added only to the response. The unified output projection takes the hidden pair representation and measured reference-relative physical features as inputs. Both output rows can now use both kinds of evidence. The original two output rows and their biases migrate into this operator; the old physical weights occupy its response row and its new physical routing row starts at zero. The initial reduction order is preserved exactly.

Each retrieved identity has a soft distribution over mapped classes from independent enrollment. For that identity, compute the agreement of the center's host probabilities and surrounding class observations with its enrolled distribution, the physical agreement of the center and its measured neighborhood with its profile, two cross-modal products and its absolute distance. These seven features modulate the hidden pair representation before both outputs. The same learned relation also supplies a weight for each template in the pooled set response. At migration, its modulations are neutral and the set response recovers the original arithmetic mean. Relative routing still computes the separate contextual weighted mean. The usual calibrated, spatial and connected-region path consumes both statistics. The independent appearance and geometry distances still follow their inherited marginal paths. The new relation uses the absolute joint distance and measured geometry; it has not absorbed those two marginal readouts.

More explicitly, write $s_{im}$ for the first output (larger means greater surprise), $e_{im}$ for the routing logit, and $r_{im}$ for the pooling output of the seven-feature modulation. With location $b$ and positive scale $a$ estimated on enrollment, the deployed relation computes

$$
q_{im}=\sigma\!\left(\frac{b-s_{im}}{a}\right),\qquad
\ell_{im}=\tanh r_{im}+\tanh\gamma\,\log q_{im}.
$$

The context-conditioned appearance and geometry softmaxes receive $e_{im}+\ell_{im}$ before adding their respective context logits. The second set average uses weights proportional to $\exp\ell_{im}$. At migration both new terms in $\ell$ are zero. After training, the coefficient on $\log q$ was +0.0294 in the ordinary fit and +0.0478 in the mixed fit. A higher $q$ therefore increases a reference's weight when the other inputs are held fixed. Its influence on the final anomaly score still passes through the learned readout and spatial aggregation.

Let $p_m(c)$ denote the registered class frequencies with smoothing, and let $y_i$ be the observed mapped normal label. The per-reference target $t_{im}=p_m(y_i)$ measures the chance that a separate labeled enrollment member of that identity shares this query's category. The absolute response $q_{im}$ predicts this target on a scale estimated from separate enrollment returns. The four routing weights also form a class mixture evaluated at the actual label. On source observations with a corroborated patch and a mapped partner label, the third loss compares predicted semantic agreement times the frozen current-scan physical agreement with enrolled partner-class probability times measured partner-scan physical agreement. The product defines the target; the data do not identify this factorization. The geometric correspondence check does not require class agreement. No anomaly label enters these losses. If all four profiles lack the true class, the absolute loss pushes every template agreement down even on a known normal return. These are operational targets for normal explanations. Interpreting $q$ as the probability of an inlier would require different evidence.

For the production comparison, fit exactly two versions from the same migrated function, seed 206, Adam at 0.001, 80 batches of 256. Both arms sample mapped source rows with replacement. The ordinary arm uses its ordinary probability sample throughout. The mixed arm draws half from the same ordinary random stream and equal numbers from the active, near-boundary, high-score and discordant pools for the other half. These hard pools are the retained rows satisfying each criterion. A row can satisfy several criteria. The data, targets, trainable directions, losses and update count are shared. Compare both against the frozen parent on complete normal scans at its fixed thresholds and once each on Dev-192. Retain both final fits regardless of AP. The original 48.00149% reference is a second paired comparator. Development cutoffs are the original official false-alarm budgets. This comparison fits 688 parameters, including the 130 parameters that originally produced both the pair response and its routing logit. It does not refit the upstream encoders, bank retrieval, independent marginal score, final clipping or region readout. The cached normal fit recomputes the changed verifier from frozen full-scan inputs. Official evaluation runs the complete detector from raw scans.

## Which hard normals can a template explain?

Across ten complete held normal scans, 4,659 of 1,192,631 eligible returns activated the verifier. Of 11,930 points in their frames' final top 1%, only 891 activated it themselves. Neighboring verifier responses, the independent marginal scores and region aggregation all reach the final score. This overlap alone cannot assign the high scores to one of those paths. Among the 747 sampled points in the intersection, 134 had a three-scan geometric patch correspondence, 77 also passed the nearest-neighbor ambiguity test, and 57 of those 77 failed at least one of the earlier planar-surface conditions. The source and partner frames of this new fit are disjoint from its new probe. Four scans used to construct the inherited physical-anchor profiles reappear as partner frames for two later probe scans. Thus 1,046 of the 5,048 held patch matches have overlap at the frame level with the earlier physical enrollment. Among sampled host errors with two mapped labels and a verified patch, 473 of 493 had the same true label across scans. The model can therefore learn from some hard returns using a separate observation, including returns outside the earlier plane test. [Normal populations, geometry, visibility and label inventory](tail-cohort.md)

On 9,957 mapped ordinary probe returns, the average within-query squared error across the four category-agreement targets was 0.00470 for a single common response, 0.00534 using distances and geometry, 0.00370 after adding center appearance agreement and 0.00320 after adding semantic context. This centered metric cancels a blanket shift shared by all four predictions. The registered partner's annotation produced the same ordering of the three increasingly informative models by BCE. Matched profile substitutions at fixed distances also changed the predictions. The result supports reference-specific information in semantic evidence on this drive. It does not establish that a lower category loss improves anomaly ranking. [Matched controls and temporal-block intervals](tail-controls.md)

There are two different failure modes in searching for a normal explanation. For any mixture of enrolled class distributions, even a selector with the true class in hand has class loss at least $-\log\max_m p_m(y_i)$. On mapped high-score probe points, the oracle loss was 3.507 with the original four candidates and 2.650 with all 512. The mapped normal `other-vehicle` class accounted for 15.63% of these points by sampling weight and 97.09% of the all-bank oracle loss. A census after this diagnostic found zero annotations of that class in all 189 permitted source frames before frame 210. Re-enrolling from the unused frames of this early segment cannot supply this label. Conversely, on mapped host errors, the all-bank oracle loss was only 0.0182, compared with 0.7050 for the retrieved four. A feasible, label-free selection rule combining semantic and physical agreement worsened class loss from 1.2200 to 2.3228 on these errors. An available explanation can be hard to identify when the search repeats the host's mistake. These are restricted normal-class prediction results, with oracle labels used solely for diagnosis. [Search rule, oracle and class contributions](tail-controls.md)

## Did training change a discriminative part of the verifier?

The zero-update deployment and an independently loaded copy of the archived physical-anchor program produced equal scores on all 26,490,061 observed returns in 32 calibration and 192 development frames. All 105,960,244 ordered reference identities, their absolute distances, surprise and attention, the semantic logits and the score components matched elementwise. The saved eligible scores matched the archived anchor, including all alarms and cutoff ties at each of three false-positive ceilings. Paired replay took 780.6 s, with 1.40 GiB peak CUDA allocation. The migrated detector has 793,023 parameters; the fitted subset has 688.

Each fit received 20,480 exposures. The ordinary fit visited 14,841 distinct source points, 31 old-active exposures and 5,125 independently witnessed exposures. The mixed fit visited 15,796 distinct points, 3,036 old-active exposures and 4,378 witnessed exposures. Sampling genuine hard cases increased coverage of the detector's active region even though the number of independently matched exposures fell. Inherited pair-output weights changed by L2 0.422 and 0.459 in the ordinary and mixed arms. The formerly zero physical-routing row changed by 0.120 and 0.136. The 80 CPU updates took 0.23 s per fit on the cached tensors; data collection and end-to-end evaluation dominate total cost.

Entries below are **parent / ordinary-trained / mixed-trained**, evaluated on the same design-weighted held panels. The parent uses the same separate enrollment to convert old responses to category-agreement logits. All three columns are losses and lower is better.

| Held mapped panel | Per-template BCE | Within-four MSE | Four-profile category NLL |
| --- | ---: | ---: | ---: |
| Ordinary | 0.27081 / 0.17527 / 0.17991 | 0.00695 / 0.00531 / 0.00511 | 0.09949 / 0.09583 / 0.09939 |
| Original verifier active | 0.61953 / 0.41055 / 0.34547 | 0.02105 / 0.01249 / 0.01141 | 0.53317 / 0.51655 / 0.51594 |
| Original final top 1% | 1.67839 / 0.78503 / 0.83151 | 0.06156 / 0.05454 / 0.05370 | 4.03416 / 4.03599 / 4.07829 |
| Host predicted wrong class | 1.43711 / 1.00373 / 1.02663 | 0.05355 / 0.05645 / 0.05464 | 1.20303 / 1.22916 / 1.26745 |

On old-active returns the mixed fit improved all three losses. On the final high-scoring panel, better per-reference BCE coincided with *worse* probability assigned to the true class by the four-way mixture. Freezing the mixed model at its final weights and restoring either the old projection or the neutral modulation separately raised ordinary per-reference BCE from 0.17991 to 0.22972 or 0.20909, respectively. Both parts contributed to this prediction. On old-active returns, these same resets raised centered MSE from 0.01141 to 0.01925 or 0.01311. The products used as joint soft targets encode a specified physical-semantic agreement, without identifying the dependence between the two measurements.

An intervention isolates the common shift of all four learned responses from changes that distinguish references or reroute their evidence. For each point, shift both original aggregate inputs by the observed change in mean response across its four candidates. Replay the original nonlinear readout and clipping. In the mixed fit this common shift alone reproduced **90.37%** of actual activation exits among previously active sampled normals (inverse-inclusion weighted); reference-specific changes and rerouting alone reproduced **38.94%**. The two percentages can overlap. For the ordinary fit they were 94.32% and 10.75%. This common shift is different for each point and can itself depend on the retrieved set. The intervention shows that distinguishing the four responses *at readout* was unnecessary for most of these exits. It does not recover which upstream inputs generated the shift. [Counterfactual readouts and endpoints](tail-controls.md)

## What happened to normal alarms after spatial aggregation?

All 1,192,631 eligible returns from the ten normal probe scans were replayed through the complete networks at the anchor's frozen cutoffs. Each column counts points for that one observable; local activation and final alarms need not coincide. The per-frame 99th-percentile threshold here uses strict exceedance for alarms, leaving 11,920 above threshold. The inclusive high-score study stratum has ten additional cutoff ties.

| Observable | Original | Ordinary-trained | Entered / left | Mixed-trained | Entered / left |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verifier contribution above zero | 4,659 | 6,463 | 4,444 / 2,640 | 3,539 | 2,331 / 3,451 |
| Final score above original per-frame q99 | 11,920 | 12,316 | 428 / 32 | 11,994 | 196 / 122 |
| Final score above original sequence-201 calibration q99 | 19,931 | 20,311 | 411 / 31 | 20,031 | 248 / 148 |

The mixed fit removed the local activation on 74.1% of the original active returns. It also activated 2,331 others. At the original calibration cutoff, 148 final alarms disappeared and 248 entered. Thus real training corrected individual normal alarms while increasing the total by 100 on this held drive. The ordinary-only update added 380. The distinction matters even when inspecting a fully normal population: some downstream scores respond to nearby returns, and local changes can cross different thresholds in either direction.

## Did the normal supervision improve anomaly ranking?

All five rows use the same 192 scans, 18,896,229 normal points and 8,450 anomaly points. AP, AUROC and FPR95 are percentages. The three final columns report **anomaly points / scan-instances detected** at the indicated number of normal alarms. Each model uses its own cutoff at each false-positive ceiling; points tied at the cutoff are excluded.

| Model | AP | AUROC | FPR95 | 1,889 alarms | 18,896 alarms | 188,962 alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original deployment | 48.00149 | 98.78976 | 5.81064 | 3,728 / 133 | 5,305 / 160 | 7,263 / 219 |
| Direct physical training | 48.03099 | 98.72903 | 5.47669 | 3,763 / 127 | 5,425 / 161 | 7,169 / 214 |
| Physical anchor | 47.98068 | 98.78805 | 5.81354 | 3,727 / 133 | 5,306 / 160 | 7,261 / 219 |
| Ordinary relation training | 45.82903 | 98.79814 | 5.64274 | 3,493 / 122 | 5,267 / 157 | 7,223 / 220 |
| Mixed relation training | 46.70063 | 98.79481 | 5.76818 | 3,664 / 127 | 5,256 / 160 | 7,268 / 221 |

Paired AP differences are percentage points. The intervals resample the 14 development sequences together for both models, with the same 1,000 draws as the official comparison. The comparison between mixed and ordinary has a positive point estimate and includes zero. Both new fits fall below the original deployment reference throughout their respective intervals.

| Comparison | AP difference | Paired 95% interval |
| --- | ---: | ---: |
| Ordinary minus physical anchor | -2.15165 | [-3.88233, -1.37470] |
| Mixed minus physical anchor | -1.28005 | [-2.81326, -0.46975] |
| Ordinary minus original deployment | -2.17246 | [-3.92609, -1.37290] |
| Mixed minus original deployment | -1.30086 | [-2.86635, -0.52180] |
| Mixed minus ordinary | +0.87160 | [-0.10469, +1.81291] |

At 1,889 normal alarms the mixed arm lost seven of the anchor's scan-instances and gained one; the ordinary arm lost eleven and gained none. At the middle ceiling the mixed arm retained the exact anchor instance set, while the ordinary arm lost three. At the widest ceiling the mixed fit gained two and lost none; the ordinary fit gained two and lost one. The mixed strict anomaly-point recall change was −0.746 percentage points (paired 95% interval −3.242 to +0.250); the ordinary change was −2.769 (−4.541 to −1.291). These intervals refer to point recall. The observed scan-instance exchanges compare identities and have no attached sampling interval.

The separate, sampled normal calibration on sequence 201 yielded cutoffs of 3.34184 for the anchor, 3.39951 for ordinary and 3.35232 for mixed. Applying each model's own cutoff to Dev produced 108,490 / 6,836, 113,032 / 6,823 and 106,460 / 6,834 normal alarms / anomaly hits. These thresholds and populations differ from both the Dev ceilings and the frozen-anchor normal-only replay above. Complete end-to-end training-arm evaluations took 451.6 s (ordinary) and 442.8 s (mixed), each with 1.04 GiB peak CUDA allocation.

Fixing the identities of the *anchor's* 1,889 highest-scoring normal points, mixed training reduced the probability that a random anomaly outranks a point in this group by 0.348 percentage points. The corresponding reduction for ordinary training was 1.527 points. For normals below the anchor's top 1%, the probabilities rose by 0.00676 and 0.01336 points. Those much more numerous normals account for most of the global AUROC gain. These pairwise quantities decompose AUROC only. At the anchor's *fixed numerical* strict cutoff of 5.93514, mixed training reduced normal alarms from 1,889 to 1,836 and anomaly hits from 3,727 to 3,635. Ordinary training increased both counts to 2,893 and 3,924. Re-estimating each model's cutoff at the same allowed alarm count yields the main table above.

## Implication for the next architecture

Hard-normal sampling reached the deployed verifier's active region. The mixed model scored 0.87160 AP points above the equal-exposure ordinary control on this population, with a paired interval that includes zero. It did not maintain the physical anchor's anomaly AP. The architecture now learns a projection that directly changes each candidate's response and routing, with separate evidence that the semantic profile and context distinguish candidate templates. The inherited retrieval, independent marginal branches, score calibration and connected-surface readout still govern much of the point ranking. Neither fit tests learning these components from scratch.

A next discriminating comparison would hold the point's mean response on its original scale while training how evidence is distributed among that point's actual candidate templates. Compare this with an equally trained per-point shared shift, then test whether independent labels or corroborated patches justify changing absolute support. Enrollment missing a category should express uncertainty about that class target; assigning low compatibility to every candidate merely because the class has no registration gives the wrong direction on a true normal. The two arms here share one training seed and one source drive, with prior physical exposure detailed above and a development population used in earlier studies. The results support an architecture decision and a new control; they give no independent test estimate or formal model promotion.

## Reproduction

Use the project environment and fresh output directories. The starting checkpoint and its completed evaluation are the physical-anchor fit from the previous study. Collection computes all observations from normal scans. Validation reads the frozen calibration value from the archived parent report. Fit both arms before running either development evaluation.

```bash
r=assets/runs
anchor="$r/compatibility-anchored"
cohort="$r/tail-reproduction"
base="$r/relation-reproduction"

python tail.py "$cohort"
python tail.py "$cohort" --summary
python tail.py "$cohort" --label-coverage
python tests/normal_tail_controls.py "$cohort/cohort.npz" "$cohort/controls.json"

python train.py train "${base}-init" --objective relation --steps 0 --checkpoint "$anchor/model.pt"
python tests/native_parity.py --checkpoint "${base}-init/initial.pt" --reference anchored --output "${base}-init-dev"
for sampling in mixed ordinary; do
  python train.py train "${base}-${sampling}" --objective relation --seed 206 --steps 80 \
    --checkpoint "${base}-init/initial.pt" --cohort "$cohort/cohort.npz" --sampling "$sampling"
done
for sampling in mixed ordinary; do
  fit="${base}-${sampling}"
  python tests/verifier_shift.py "$cohort/cohort.npz" "$fit/model.pt" "$fit/shift.json"
  python tail.py "$cohort" --readout-check "$fit/model.pt" --report "$fit/paired-normal.json" \
    --calibration-report "${anchor}-dev/result.json"
  python prepare.py evaluate "${fit}-dev" --checkpoint "$fit/model.pt" --parent "${anchor}-dev"
  python tests/tail_ranking.py "${anchor}-dev" "${fit}-dev" "$fit/ranking-vs-anchor.json"
  python tests/tail_ranking.py "$r/unified-init-dev" "${fit}-dev" "$fit/ranking-vs-original.json"
done
python tests/tail_ranking.py "${base}-ordinary-dev" "${base}-mixed-dev" "${base}-mixed/vs-ordinary.json"
```
