# Rule-inclusive template learning

Historical procedures below refer to the combined implementation through `6cfbe34`. The consolidated source is `c40999f`. The current workspace retains the independently deployable Native R3 checkpoint, its frozen host, experiment summaries and measured evidence. The retired checkpoints and intermediate training caches were pruned after verification.


## Strong initialization

The parent is the deployed STU-adapted LitePT with full additive verification. Both orientations use the original inverse map and the native lower-ambiguity semantic decision. The appearance adapter begins at zero residual. Independent normal banks have 512 appearance, 512 geometry and 512 joint templates. The first compares both views to the same appearance reference under the fitted FP64 metric and takes the fourth distance. The second takes its own nearest physical reference. The third supplies an absolute joint distance and four bank-order identities. Reference selection is discrete. Gradients pass through the selected coordinates, bank values and metric transforms.

The inherited contextual predictor E compares the normal semantic and physical center against surrounding cells. C compares prior with conditional probability of the retrieved joint identities. L measures support for the observed shallow shape mode under the range-conditioned pairing table. Their separately clipped values add in FP64. The neighborhood operators include the center explicitly, preserve the original 32-neighbor search and radius masks, and interpolate the original order statistic toward the masked mean with initial coefficient zero. Appearance retains range scaling, median, maximum and within-frame IQR. The interaction retains same-semantic spatial median. Six trainable gains and offsets start at identity. The output is one FP32 score per observed point.

The full live verification at f6d185b read the 192 fixed scans and compared the complete observed-point forward pass with the corresponding parent evidence. All semantic predictions, slots and joint IDs matched. The largest absolute appearance-radius and geometry-distance differences were 1.43e-14 and 3.18e-14. Joint distance and E/C/L were identical. The maximum final-score difference was zero on every observed point. On 18,904,679 eligible returns, AP was 48.235063%, AUROC 98.806938% and FPR95 5.356132%. All alarm identities agreed at the three empirical ceilings, with 3,783, 5,404 and 7,463 detections at 1,889, 18,896 and 188,962 false alarms. Verification took 297.13 seconds and peaked at 1.64 GB allocated GPU memory. The fixed controls remain original SERVE (45.6691 AP) and both R3 checkpoints (49.9835 and 49.8795 AP).

## Dependency inventory and first learning contrast

| Component | Additive initialization | Template-conditioned prediction candidate |
| --- | --- | --- |
| Host and point mapping | Adapted LitePT, frozen native two-view semantic decision and inverse maps | Same |
| Appearance | Two inherited 48-channel return embeddings and trainable residual adapter | Same |
| Geometry | Two-view internal taps, spatial encoder, orbit correction and cross-scale residual | Same |
| Normal references | Separate marginal and joint banks, fitted transforms, conditional priors and fixed inherited calibration | Same, with trainable template values initialized by undoing the joint transform |
| Verification | E affine map, C reference network, shallow shape encoder, mode centers and L pairing table | Jointly fitted E predictor and C posterior. Shape encoder, shallow capture hooks and shape lookup are removed |
| Physical conditioning | Backbone taps and geometric support | Optionally also uses raw height and remission moments in occupied face-adjacent cells at 0.75 and 2.25 m |
| Normal learning | Inherited normal fitting and calibration | Normal center coordinates and four retrieved normal identities. No anomaly target. Inherited retrieval supplies the shortlist target |
| Sensor interface | Optional general metadata, fixed host, one observed acquisition | Same. Beam count has no effect in this family |

The first contrast tests whether measured neighboring geometry improves the normal template posterior and target-excluded center prediction. The posterior-weighted normal template value, centered by its range prior, corrects the affine conditional mean. Jointly optimize template values, posterior and affine predictor on the fixed 315 normal scans. Measure on the other 35. The physical and semantic-only fits share the same training queries. A third fit gives half the batch to class-stratified native predictions. A within-scan native-class/range donor tests use of actual physical context after fitting. E+C isolates the effect of dropping shape alone. Each candidate is scored against additive and both R3 controls. Cached fitting inputs contain host-specific normal representations. Portability remains an empirical question.

The gradient check on all 123,181 observed returns of normal fit scan 0 reproduced both appearance views, geometry, both shallow representations, contextual taps and native semantic energies elementwise. Independent FP64 dense sorting agreed with all 5,356 sampled appearance and geometry assignments. Backpropagating the mean squared final score gave finite nonzero gradient norms for the appearance adapter (25.22), geometry encoder (2.65), orbit correction (4.81), appearance/geometry/joint memories (0.584/0.015/0.036), contextual prediction, fine predictor, readout and spatial operators. The native semantic path had no gradients. Allocated GPU peak was 3.04 GB.

## First comparison

| Candidate | Normal probe squared center error | AP (%) | Hits at 1,889 false alarms | Instances |
| --- | ---: | ---: | ---: | ---: |
| Full additive initialization | 0.15264 | 48.2351 | 3,783 | 117 |
| E+C shape-free control | 0.15264 | 48.1291 | 3,769 | 117 |
| Learned semantic context | 0.10655 | 48.0960 | 3,757 | 117 |
| Learned semantic and physical context | 0.09586 | 48.0441 | 3,651 | 114 |
| Same physical fit, matched-class/range donor | — | 48.1860 | 3,757 | 117 |
| Half class-stratified sampling | 0.10080 | 45.9016 | 3,582 | 114 |
| R3 seed 206 / 207 | — | 49.9835 / 49.8795 | 3,878 / 3,863 | 121 / 120 |

Each fit used 8,192 batches of 512 normal queries, or 3.25 equivalent passes over the 315 fit scans. Timings including preparation were 18.38, 15.83 and 20.45 seconds for physical, semantic and balanced. The common evaluation took 242.06 seconds. All three checkpoints reproduced the cache-based scores exactly during independent live inference on development indices 0, 96 and 191. Paired sequence AP intervals versus additive were [−1.15, +1.70], [−0.91, +1.30] and [−4.24, +2.38] respectively. They do not establish equivalence. Actual physical context predicted normal centers and shortlist identities more accurately, yet its donor recovered 106 more strict hits. Class balancing shifted the objective and further reduced measured strict recovery. Keep the additive parent. Use the shape-free semantic fit as a controlled starting point for testing physical representation transfer.

## Transfer into general observations

The geometry transfer replaces both internal geometry views, orbit correction, cross-scale ridge model, local basis and density with a normal-trained estimator. Its inputs are native decoded features, relative XYZI at the query and four neighbors, and measured height/remission moments in adjacent cells at two scales. A normal ridge initialization and a residual point MLP predict a 64-dimensional unit physical representation. Both fits also predict bounded normal physical support while retaining independent nearest-template support. The direction fit minimizes squared direction error and the weighted physical support error. The metric fit additionally measures latent errors after the inherited physical and joint transforms. The joint transform includes the original semantic–physical relation features. An accurate unit vector can still be displaced substantially along a narrow normal direction. Comparing the two objectives tests that distinction.

The fixed initial probe direction/physical-metric/joint-metric errors were 0.01970/0.10177/0.08855. At 16,384 updates they were 0.00634/0.06764/0.03558 for the metric objective and 0.01379/0.59030/0.30885 for direction plus support alone. Each fit used 512 fixed-population normal samples per update. Both fit the same 315 scans and the semantic-context parent. Costs including preparation were 64.25 and 61.61 seconds. These errors quantify coordinate transfer on normals. The development comparison measures its effect on detection.

The next appearance contrast uses the identity that paired squared distance equals squared distance to the transformed midpoint plus the squared transformed half-difference. Its single-view control supplies the native view twice. Its learned alternative estimates the complementary direction and a nonnegative conditional variance correction. Ordinary inference for both variants accepts a point-aligned native feature, native logits, raw returns and optional sensor metadata through the existing observations interface. Shape modes, taps and the complementary latent do not cross that interface. The unchanged adapted semantic host still uses both views internally to produce its deployed native decision. Controlled transfer fitting can use normal complementary directions. A separate learning objective uses known normal classes, actual normal center coordinates and the enhancement's own template assignments. It tests whether normal learning preserves absolute support with and without anchoring to the starting radii.

Both geometry-transfer candidates ran live across sampled calibration and complete Dev-192 in 564.84 seconds. Metric transfer reached 46.7661 AP with 3,585 strict hits across 122 scan-instances. Direction transfer reached 46.3736 AP with 3,528 hits across 115 instances. The original additive model covered 117 instances at this budget. Paired sequence AP intervals versus additive were [−2.52, −0.18] and [−5.26, −0.27]. The metric fit trades fewer recovered returns for wider instance coverage. Neither fit replaces additive. Continue the generic interface contrast from the metric coordinates and keep the stronger full-information controls fixed.

The final family also learns a positive appearance weight for each of the two raw semantic measurements and an affine transformation upstream of each evidence clip. Zero log scales and shifts recover the inherited calibrations, including FP32 scalar promotion on E/C/L. After adding these degrees of freedom, a second complete live pass at 8f59577 again found zero score and alarm differences on Dev-192. It took 297.71 seconds.

The shared teacher preparation evaluated the retained R3 seed-206 checkpoint on real sequence 206 only. It retained its final spatial scores and the actual complementary-view embedding in the fixed 4,096 original slots per frame. The 35 probe scans remain separate from the 315 fitting scans. Preparation took 683.80 seconds. The appearance-moment fit reduced held-out whitened coordinate MSE from 0.57487 to 0.32157 and squared IQR-scaled radius error from 0.06144 to 0.05114 in 16,384 updates (43.85 seconds including preparation). The normal radius loss changed little after the midpoint of training. The single-view control uses the same native semantic output, primary embedding, geometry and readout.

The ordinary independent enhancement checkpoint contains its own metric matrices, separate labeled banks, context model, calibration and raw/native adapters. Its observed input on this host has 72 native decoder channels and 19 logits. The host's internal computation and its weights are separate from the enhancement API. Historical enrollment matters: ten appearance-bank classes and thirteen geometry-bank classes have support among the 19 native vocabulary entries. The normal class likelihood excludes an unavailable category from that modality's supervised class term. All real normal queries continue to contribute to absolute and relational objectives.

## Independent deployment

The generic enhancement accepts a `prepare.PointObservations` instance. Its trained checkpoint contains the feature adapter and contextual verification parameters. The R3 alternative initializes the two-query shortlist verifier and its marginal readout from one retained seed, restores that parent's E affine map and removes the previous C posterior and shape path. It uses the current model's four retrieved joint identities. The two full-information R3 initializations matched their corresponding deployed parent scores within the live numerical tolerance on three complete normal scans. Both passed the native-slot CLI check. These checks complement the earlier complete Dev-192 controls.

The native R3 enhancement has 401,943 parameters and 2,464,995 bytes of parameter and buffer state **excluding its supplied semantic host**. A separate process loaded it in a source tree containing no original checkpoints, data, historical evidence or teacher. Supplied with actual native observations, it reproduced every score and slot on 124,741 returns. Its ordinary XYZI CLI also reproduced the 131,072-slot score file and native logits. On three normal probe scans the median end-to-end times over six warmed repeats were 1.801 s for native R3 and 1.759/1.758 s for the two full-information R3 initializations. The native host itself used a median of 0.492 s. The structural reduction did not yield a measured end-to-end speed advantage here.

The local results directory is `assets/runs/rules`. Reproduce the initialization with `python train.py rule-parity NEW.json` and `python train.py rule-gradients NEW.json`. Each formal comparison in the ledger identifies its inputs. For a trained native model, `train.load_rules(path).predict(observations)` needs only its own checkpoint and the supplied observations. For this host, `python train.py predict SCAN OUTPUT --rules FIT/model.pt --native-output NATIVE.npz` runs the frozen native provider and the enhancement. The provider loads the adapted semantic weights from the retained parent package. Native-vocabulary and feature-width adaptation on another host remains untested.

## Which information survived the interface?

| Fixed Dev-192 comparison | AP (%) | Hits at 1,889 false alarms | Scan-instances |
| --- | ---: | ---: | ---: |
| Native view twice, learned metric geometry | 44.3807 | 3,363 | 111 |
| Learned alternate-view moment, same geometry | 45.2664 | 3,467 | 117 |
| Native moment and metric geometry, R3 verifier | 47.6619 | 3,693 | 125 |
| Same model with same-class/range physical donors | 46.6594 | 3,691 | 126 |
| Measured two-view appearance, metric geometry, R3 verifier | 49.0543 | 3,794 | 123 |
| Independent R3 with inherited marginal G only, diagnostic | 49.8389 | 3,866 | 133 |
| Independent R3 with inherited R3 local term only, diagnostic | 46.5932 | 3,644 | 117 |
| Full-information R3 seed 206 | 49.9835 | 3,878 | 121 |

On the independent interface the alternate-view estimate improved AP by 0.886 points over using the native view twice (paired 95% sequence interval +0.32 to +1.84). Inheriting R3 verification added 2.395 points over the moment model (+0.96 to +5.34). Exchanging real local returns and physical moments within native class and range reduced AP by 1.002 points (+0.34 to +1.42 for genuine minus donor). The genuine model recovered only two more strict-budget points. The strict-recall interval for that contrast spans zero. Its AP was 2.322 points below the full R3 control (−4.24 to −1.05). Against additive it exchanged 288 recovered and 378 lost unknown returns, gaining 13 scan-instances and losing five. Its normal-only sampled 99th-percentile threshold gave 108,771 development false alarms and 6,807 hits. The full R3 control gave 98,378 and 6,974.

In the same independent prediction, restoring A alone reproduced the metrics of the two-view transition. Restoring G alone gained 2.177 AP points (+1.08 to +4.40); substituting the old local interaction reduced AP. These single-term interventions keep all other measured terms fixed. They localize a major loss to marginal physical support, while the learned local term still contributes. The inherited-G result uses full historical physical information and is a diagnostic. The first joint template identity survived in 69.04% of normal and 83.67% of unknown returns; respectively 76.79% and 80.30% of the four retrieved identities survived. Native person accounted for 686 of 1,889 strict false alarms versus 707 for additive and 653 for R3. Undercoverage remains relevant, but extra person alarms alone cannot account for the recovery deficit versus additive. The comparison took 1,295.53 seconds, including 178.50 seconds of calibration, 1,010.97 seconds of development inference and 104.24 seconds of metrics.

### Reproduce the independent initialization

From the project root, set `STU_ROOT` to the retained dataset and choose a fresh output directory. These commands reuse the original adapted host and the retained normal-only input populations. The first fit reads the existing full-additive state.

```bash
r=assets/runs/rule-reproduction
python train.py rule-fit "$r/semantic" semantic --steps 8192 --seed 206
python train.py geometry-transfer "$r/semantic" "$r/geometry" metric --steps 16384 --seed 206
python train.py rule-targets "$r/normal-targets.npz"
python train.py native-rules "$r/geometry" "$r/normal-targets.npz" "$r/moment" moment --steps 16384 --seed 206
python train.py rule-shortlist "$r/moment" assets/runs/r3-matching-206 "$r/native-r3"
python train.py geometry-compare "$r/evaluation" "$r/native-r3" --physical-donor
```

For a full-information R3 initialization, use `additive` in place of the trained parent directory in `rule-shortlist` and supply the retained 206 or 207 reference directory. The score uses the installed verifier directly.

## Joint learning on the independent interface

Both final fits start at the independent native R3 checkpoint. The full-scan fit differentiates the final spatial score on the fixed 4,096 normal queries through the complete observed scan. Its objective combines squared R3 spatial-score error with half the sum of the independent A and G support errors. The teacher targets come from normal sequence 206. One seeded pass visits all 315 fitting scans. The 35 independent probe scans are evaluated before and after training. The generic fit uses observed known-class labels, normal center prediction, shortlist ranking and absolute template support, with an anchor to its own starting normal radii, physical support and local interaction. It samples 6,144 batches of 512. The two fits differ in supervision, exposure and optimizer; their comparison measures the resulting models and cannot isolate a teacher-only effect.

The full-scan fit took 873.68 seconds and peaked at 4.52 GB of allocated GPU memory. On held-out normals, spatial score MSE decreased from 0.02426 to 0.01552, A support MSE from 0.01010 to 0.00966 and G support MSE from 0.01363 to 0.00577. Parameter changes reached the native encoders, alternate-view estimator, all three normal memories, semantic–physical interaction, shortlist, calibration, readout and spatial aggregation. The L2 changes in the appearance, physical and joint memories were 0.0152, 0.00926 and 0.0183. The frozen semantic host was outside the optimizer. These measurements establish joint learning and improved normal fidelity. Detection is measured separately below.

The teacher-free fit reused point-aligned measurements from the frozen native host. All 350 shards passed scan, source, host and slot checks. The assembled observations and patches matched live values elementwise on the three checked normal scans. Preparation took 16.27 seconds and the fit took 90.05 seconds including its initial diagnostics. At 0, 3,072 and 6,144 updates the held-out normal objective was 1.4545, 0.8765 and 0.7712. Mean clipped physical support stayed close to the starting value (0.04313 to 0.04301). Appearance, physical and joint memory L2 changes were 8.26, 6.88 and 2.45. The appearance/physical encoders and shortlist changed, while this objective supplied no gradient to the spatial aggregation or final support gains. The 3,145,728 sampled fitting queries represent 2.44 passes in expectation.

| Independent model | AP (%) | AUROC (%) | FPR95 (%) | Strict hits | Scan-instances | Paired AP difference from native R3 (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Native R3 before either fit | 47.6619 | 98.7561 | 5.8080 | 3,693 | 125 | Reference |
| Full-scan spatial transfer | 47.3326 | 98.6888 | 6.2152 | 3,662 | 121 | −0.329 [−1.133, +0.086] |
| Teacher-free anchored learning | 44.3494 | 98.5664 | 7.6550 | 3,220 | 98 | −3.312 [−10.770, −0.147] |

Both fitted models were evaluated on all eligible development returns with the same 1,000 draws over 14 sequences. Strict hits use 1,889 false alarms. The teacher-free model lost 473 hits relative to native R3; its paired strict recall difference was −5.60 percentage points [−13.77, −1.14]. Normal person false alarms rose from 686 to 783. At the separately calibrated normal 99th percentile the spatial and teacher-free models yielded 107,853 and 114,036 development false alarms and 6,785 and 6,565 hits. Shared evaluation took 656.08 seconds, including direct single-model replay on the first calibration frame and development frames 0, 96 and 191. Neither fit earns promotion. One full-scan epoch reduced normal physical support error substantially without improving development AP. The teacher-free objective continued improving on normals while the trained model lost detection. This leaves the effects of longer optimization, different normal support objectives and different initialization unresolved.

## Campaign decision and cost

Retain both original R3 seeds as the strongest tested detection controls, the exact additive initial state, the 49.0543 AP two-view transition and the 47.6619 AP native-only enhancement as distinct checkpoints. The native enhancement receives raw observations and aligned semantic outputs and features; its learned physical representation and alternate-view estimate replace the original internal taps and complementary embedding at that boundary. Enrollment, metric coordinates, calibration and contextual verifier initialization still inherit normal information from the original family. Bootstrap training used historical targets. Subsequent ordinary normal learning and inference run without a detector or teacher. The checked host still supplies its adapted 72-feature/19-logit representation and original two-view decisions. Generalization to other hosts, vocabularies and sensors remains unmeasured.

The campaign completed eight fits and 80,187 optimizer updates, two complete initialization replays and four full development comparisons. Instrumented preparation, fitting, verification replays and evaluation totaled 5,244.31 seconds (87.41 minutes), counting each shared operation once. Separate gradient and deployment checks occupied approximately another 2.2 minutes. Elapsed time from the first live parity pass to the last result was approximately 93 minutes including launches and coordination. The remaining fraction of the 90-minute scientific execution allocation cannot accommodate another matched fit and complete evaluation. The existing strongest models and all negative checkpoints remain intact. Normal physical support in the upper tail, where a conditional mean and a rare mismatch can coincide, is the specific remaining research question suggested by the inherited-G intervention. This is a hypothesis for a later budget.

## Consolidation replay

Both implementations ran from raw returns on each of the 192 development scans. The per-frame byte sequences for all observed scores, logits, semantic classes and original slot IDs matched, including returns outside the pooled metric. Eligible score order therefore preserves strict-budget point and instance identities as well as their counts. The separate single-scan CLI reproduced the corresponding output in original file slots, with zero-filled empty slots.

All 18,904,679 eligible points produced 47.66189697% AP, 98.75611220% AUROC and 5.80798952% FPR95. At the 0.01%, 0.1% and 1% ceilings, the model detected respectively 3,693, 5,253 and 7,226 anomaly returns across 125, 155 and 214 scan-instances. The false-alarm counts were 1,889, 18,896 and 188,962. One normal return tied each cutoff. The higher 99th percentile on 2,304,711 sampled normal calibration returns was 3.351458787918091. Both opposite-half transfer rates matched the original report exactly.

The evaluation took 382.00 s, including 64.24 s for calibration and setup, and 307.68 s for development prediction. Peak allocated CUDA memory was 1,114,602,496 bytes. The enhancement contains 401,910 parameters. A no-update backward comparison using real normal fit and probe returns reproduced all 86 finite gradient tensors. No new model was trained. The paired baseline scores, full-return signatures and machine-readable results are local under `assets/runs/native-baseline/`.

## Conditional surface support experiment

First test whether the frozen native feature and metric range predict a distribution over actual multiscale surface measurements. Four Laplace mixture components allow several normal physical configurations at the same semantic context. Replace the inherited scalar geometry estimate with fit-normal likelihood calibrated at the fixed 75th and 99th percentiles. Preserve the independent geometry-memory distance, appearance and joint verifier for the paired comparison. This transitional test changes the physical observations and learning objective together. Other roles retain inherited initialization.

Use the existing seed-206 queries, 315 fit and 35 probe frames. Stop after 8,192 updates or 300 optimizer seconds at the next 250-step measurement. Require finite, nonzero parameter changes and lower probe loss than initialization and within-scan rotated context. Compare the complete resulting candidate with the spatial-attention parent using the existing promotion criteria. Budget one normal preparation pass and one full evaluation (previous full evaluations took roughly 6–8 minutes), with under 1 GB additional disk. A normal probe advantage alone establishes no detection gain.

Second priority is to test whether geometry can learn complementary support from physical observations alone, using matched neighborhood measurements and exposure with the native feature withheld. This separates scene-dependent predictability from shape rarity. Third is shared template learning with independent modality evidence retained, comparing correct and within-scene donor template conditioning. It requires a full normal fit and paired evaluation per trained variant. Reorder these contrasts after the conditional surface result.

### Meaning of the normal mask

The author adopted the official STU binary-inlier definition for fitting, calibration and evaluation. Section 3 of the STU paper describes binary anomaly annotations from staged objects and an ignored set. Section 4 identifies training-label “other-object” as miscellaneous objects outside the semantic classes, including benches and bins, and documents how the staged objects were selected to avoid overlap with those training objects. Binary STU inlier status and membership in the native 19-class vocabulary therefore support different claims. [STU paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Nekrasov_Spotting_the_Unexpected_STU_A_3D_LiDAR_Dataset_for_Anomaly_CVPR_2025_paper.pdf)

The normal loader rejects any frame with raw anomaly label 2, maps known fine classes into the 19 columns of `allowed`, and includes all nonzero labels at 2.5–50 m in `normal`. Both the accepted training procedure and this fit sample from `normal`. The official evaluator uses this same mask for normal calibration. I counted raw low-16-bit labels on the exact selected slots, after removing empty returns and applying the loader's native-slot correction on 201.

| Population | All selected | Raw 99 other-object | Raw 52 other-structure | Raw 1 inlier without fine category |
| --- | ---: | ---: | ---: | ---: |
| 206 fit, seed-206 queries | 1,290,240 | 24,263 | 2,384 | 5,031 |
| 206 probe, same selection | 143,360 | 2,795 | 316 | 567 |
| 201 calibration, fixed strata | 2,304,711 | 2,596 | 2 | 602 |

Raw 99 is affirmative evidence that the distinction affects actual data. Raw 1 alone cannot establish whether the underlying category belongs to the vocabulary. These counts concern supervision and calibration. They do not show overlap with the staged anomaly instances or invalidate AP computed on the fixed Dev-192 labels. The author retained the existing populations, checkpoints and metrics. Unmapped inliers can contribute to normal support learning and calibration. Only annotated host-mapped classes provide fine-class targets.

### Paired detection result

Discard the conditional surface model. At 8,192 updates of 1,024 queries (6.50 equivalent passes), normal probe mean negative log likelihood fell from 11.73 to 0.76 and rose to 26.10 with donor contexts. Full Dev-192 AP fell from 47.7020% to 45.2577%. The paired change was −2.4443 percentage points (95% sequence interval −4.1693 to −1.3991). At 1,889 false alarms the model gained 72 anomaly returns and lost 362, a net strict-recall change of −3.4320 points (−6.1415 to −2.0182). Scan-instance coverage rose from 130 to 132 at this ceiling. AUROC reached 98.8528% and FPR95 reached 5.6251%. The fit took 328.4 seconds for preparation and 10.8 seconds in the optimizer. Evaluation took 553.1 seconds. All 192 native output and slot signatures matched the parent.

The conditional likelihood learns genuine surface structure, but replacing inherited physical support this way weakens the highest-ranked detections. Deprioritize an unconditional surface rarity score given this result and the earlier geometry-only controls. Prioritize the shared-template experiment with independent marginal evidence retained. The full point exchanges, class concentrations, calibration, costs and checkpoint identity are in the ledger. Preserve the accepted spatial-attention model.

### Opposite-modality template values

Start from the accepted spatial-attention checkpoint. Learn a value for each marginal template that predicts the opposite modality's residual after the existing neighbor-context prediction. Appearance retrieves four references to explain geometry and geometry retrieves one to explain appearance. This keeps the two marginal anomaly scores, permits a joint explanation of the observations and prevents each target from selecting its own template. All new values start at zero. Fit on the same 315 × 4,096 binary inlier queries without fine-class targets. Use seed 206, batch 1,024 and 8,192 updates or 300 optimizer seconds at the next 250-step measurement. Require an improvement in normal probe error over both initialization and within-scan rotated identities, utilization and finite updates of both template banks. Budget one normal pass and one full paired evaluation. Apply the existing promotion criteria. A donor advantage on normals alone can only establish context sensitivity.

Discard the opposite-modality values. The fit used 512 appearance and 505 geometry templates. Held-out error went from 0.14655 to 0.09657 and increased to 0.20066 with exchanged identities. Nevertheless the complete Dev-192 evaluation fell from 47.7020 to 46.4491 AP. The learned template values help reconstruct matched normals while weakening anomaly ranking. The ledger contains the paired sequence intervals and point and instance exchanges. Retain the spatial-attention model.

### Repeat observations for joint learning

Test whether supervision from a second observation can make the deployed score more stable on normal surfaces. The next fit updates the existing enhancement jointly against its accepted score averaged with the score of a close, temporally adjacent, registered normal observation. Unmatched points retain the parent target. Both upward and downward corrections are possible. The target uses no fine label except to reject pairs with contradictory mapped labels. Nearest registered samples can still refer to distinct surfaces, and the experiment measures a single normal route.

An initial alignment check on consecutive pairs among the first twelve fit and twelve probe scans used the fixed 4,096 queries and a 15 cm match radius. Registration gave 13,133 fit matches (13,012 agreed among 13,098 with both fine labels) versus 7,086 without motion correction. On the probe subset the counts were 12,970 registered versus 4,458 unregistered. Pairing stays entirely within each split. World coordinates are used only to construct training and diagnostic targets. Inference remains single scan.

Use seed 206, full-scan gradients on the 4,096 center scores, a frozen parent teacher and Adam at 1e-6. Randomize the order of consecutive frame pairs. Stop at 300 seconds of differentiable forward, backward and update time, or one pass over 315 fit scans. Report actual matched counts, gradient reach, parameter changes and errors on all 35 probe scans. The normal diagnostic compares the trained and frozen models against the same repeat-observation targets. Only advance to a full paired evaluation if matched probe MAE decreases. With no decrease, inspect optimization and correspondence noise before further formal comparisons. The budget covers a full fixed evaluation and under 1 GB new disk. Next priority if repeat observations fail to supply a useful target is center-excluded range prediction with learnable physical templates on angular neighborhoods, which exposes discontinuities in the sampled rays.
