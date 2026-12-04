# Learnable agnostic LiDAR open-set perception

Can a jointly learned enhancement recover unfamiliar obstacles by interpreting complementary semantic appearance and physical geometry against learned normal templates? The practical target is detection at affordable false alarm rates with the deployed semantic output preserved. The frozen host includes its original semantic head. A new host may use lightweight adapters and normal-only adaptation. Architecture reuse requires the same learning principle, core and decision mechanism across structurally different hosts.

## Phase I · Scientific discovery

Stages 0–3 concluded at revision `7ca54ad`. Preserve their code paths, checkpoints, evidence caches, ledger entries and original reports. The [readiness](docs/readiness.md), [readout](docs/campaign.md), [verification](docs/verification.md) and [template](docs/templates.md) reports document what each experiment actually tested.

| Dev-192 control | AP (%) | Role in Phase II |
| --- | ---: | --- |
| Original SERVE | 45.6691 | Permanent historical anchor |
| Full additive SERVE | 48.2351 | Principal performance reference |
| Normal-only learned additive SERVE | 48.1053 | Learned readout control |
| Shape-free E+C | 48.1291 | Simplicity reference |
| Unified affine reconstruction | 35.1664 | Controlled reconstruction comparison |

Adding simultaneous verifier responses improved AP by 2.57 points (paired sequence interval +1.38 to +4.53). At 1,889 false alarms, additive recovered 3,783 anomaly returns and original recovered 3,556. Restoring a one-unit cap removed the gain. Addition remains a testable reference. Genuine contexts predicted normal features better even with center cells excluded, but shuffled template descriptors improved affine-reconstruction AP by 3.42 points. At fixed retained reference identities, genuine context improved C by 2.79 AP (+1.51 to +5.65), recovering 245 net strict-budget returns and ten scan-instances. One-step centroid learning and continuous assignment did not establish better detection. Nor did shared-ID distance beat separately minimized marginal distances. Removing the original shape verifier saved 13,368 parameters while keeping competitive detection. These findings motivate preserving simultaneous mismatch and reference identity while testing stronger learning mechanisms.

## Phase II · Learnable architecture development

| Stage | Scientific question and scope |
| --- | --- |
| R1 · Learnable evidence integration | Can an expressive neural core inherit effective additive behavior, interpret the available measurements and learn a better detector from normal observations? Preserve original representations, bank retrieval, verifier measurements and semantic output. |
| R2 · Learnable evidence verification | Learn interactions among the query, neighboring observations and normal reference identities. Preserve simultaneous responses and test whether correct identity or context matters at matched capacity. Move upstream of scalar verification. |
| R3 · Learnable normal templates | Jointly optimize template representations and template-conditioned semantic–physical interactions. Test unknown detection and reference support alongside normal fit. |
| R4 · Agnostic feature interface | Adapt pre-classifier semantic features and geometry derived from raw LiDAR. Compare the same core on structurally different frozen hosts, with their native predictions and point mappings preserved. |
| R5 · End-to-end consolidation | Jointly optimize the complete enhancement. Absorb transitional adapters, teacher paths, legacy scores and separate calibration or verification systems wherever justified. The deployed module must run without a parallel original detector. |
| R6 · Generalization and practical validation | Investigate cross-host reuse, real sensor and dataset adaptation, sampling density, runtime, memory and practical reliability. Simulated sparsity and physical sensor transfer require separate evidence. Dense-to-sparse guidance is a later question. |

Architecture development takes priority over ranking individual scores. Later evidence may revise the sequence or combine stages. R1 concluded at 07e2a4c. R2 concluded after the authorized verification campaign. Its [report](docs/reference-learning.md) records the two joint contenders, uncertainties and R3 recommendation. R3 findings and the R4 starting point are recorded below. R4 completed on fixed Dev-192. R5, reserved evaluation and sensor experiments remain outside this campaign.

## Rule inclusion and learning objectives

When possible, construct a learned family containing the retained rule and verify exact initialization on native point scores. Residual paths, structured nonlinear generalizations and normal-only teacher transfer are development options. Measure what teacher fidelity or rule inclusion actually preserves after optimization. The final deployed architecture should absorb the useful information in legacy components.

Distinguish what the model can express, what normal data identify and what training reaches. Begin with all information available to additive. Investigate losses caused by clipping, normalization, aggregation and discarding reference identities. Admit raw measurements, confidence, physical quality, richer features or reference descriptors when each tests a specific information limitation. Use host-neutral semantic, physical and template roles where possible. Cross-backbone efficacy requires direct matched detection experiments.

Use normal evidence compatibility, reference identity, appearance–geometry correspondence, actual neighborhood observations, known-class supervision, consistency, reliability or teacher transfer where scientifically appropriate. Define the real observation or permitted label that supplies each target. Compare against shortcuts, independent channels and relevant no-learning controls. Distillation or improved normal reconstruction, quantization or segmentation accuracy alone cannot establish improved open-set detection. Avoid an accumulation of independent losses without a demonstrated need.

Use expressive mechanisms where justified, including conditional MLPs, learned gating, residual networks, attention or template-query interactions. Choose representation, width, depth, initialization, objectives, batch construction, optimizer, schedule, regularization and duration by actual experiments. Match sample identities, streams and exposure when testing an architectural claim. Coupled components can change together with controls that identify their contribution.

## Immutable supervision and populations

Use LiDAR only. A category outside the known vocabulary is an anomaly. Known-class errors remain inliers. Freeze the backbone and its semantic head. Fit all parameters, templates, fusion weights and deployment thresholds without real or synthetic anomalies. Do not use outlier exposure, pseudo-OOD targets or development labels for updates. Development labels support evaluation and scientific comparisons only.

| Use | Population and restrictions |
| --- | --- |
| Fit new modules | STU 206 frames 0–349, with the same declared normal queries and random streams for each comparison. Reserve 350–359 as the historical gap. Never let a cache of all observed returns become a fit sample implicitly. The unchanged upstream paper model has seen 206. |
| Normal diagnostics | 206 frames 360–448 carry trustworthy fine labels on a subset of returns. The retained backbone adapted on the whole sequence. Its historical verification fits also sample this block. Independent ID-Wrong FPR and mIoU are unavailable for comparisons inheriting those weights. Leave them blank. For a later clean comparison establish a compatible frozen source and a disjoint verified cohort or agree on new normal data. Fix the host's semantic mistakes by scan and slot once, use singleton fine labels only, and keep that mask across candidates. |
| Calibration | STU 201, 682 scans. Its original decoder-selection and scene-calibration exposure must travel with reported results. Use the normal reader's native-slot handling. Fit the higher 99th percentile on the declared normal population, count scores strictly above it, and report achieved FPR. Keep sampled and full calibration distinct. |
| Development | Use manifest `d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf` and all 18,904,679 eligible returns including 8,450 anomalies from the fixed 192 frames in 14 sequences for every intermediate comparison. Use paired sequence resampling, matched seeds, operating costs and calibration stability for uncertainty. |
| Reserved | The other 1,768 eligible frames remain outside development, including labels, predictions and results. After architecture, training and checkpoint lock, separate authorization is required to evaluate and report both the 1,960 and the 1,768. Disclose historical exposure and sequence overlap. Hidden submission needs separate authorization. |

Follow the official pooled point evaluator on labeled returns at 2.5–50 m and scans with at least five eligible anomaly returns. Keep original scan/slot order, label-2 positives, and all eligible inliers including known-class mistakes. Anomaly-scene inlier codes do not establish fine semantics. Report AP, AUROC and FPR95 in percent. Separate the official strict recall crossing from fixed 1% empirical FPR ceiling diagnostics and from the 201 deployment cutoff. For an eligible fixed ID-Wrong cohort use the historical fractional cutoff-tie convention for exact 95% OOD recall, recording above/tied counts, tie weight and denominator.

## Experiment budgets, evidence and decisions

Reuse the 1,433,600 fixed normal queries where appropriate. Declare scan-level normal probes within the permitted fit block. Additional normal queries or richer batch construction require a stated learning question and identity-matched controls. Keep calibration and exposed diagnostics out of parameter updates.

Use L0 for identity, gradient, small overfit, throughput and memory probes. Initial planning budgets are roughly 300 seconds at L1, 1,800 seconds at L2 and converged matched-seed confirmation at L3. Adjust to observed throughput, exposure and convergence. Record updates, actual examples, equivalent passes, seeds, losses and preparation, training, scoring and evaluation time. Extend a run when a measured uncertainty could change the decision. Increasing fidelity never increases anomaly-development exposure.

Monitor gradients, parameter updates, feature variance and effective rank, evidence sensitivity, utilization, normal train/probe loss, overfitting and score distributions. Diagnose implementation failure, inadequate optimization, missing information, objective mismatch and limits specific to an architectural family separately. Require several informative contrasts before drawing a negative conclusion. A single win or loss, an exact initialization, or more capacity alone does not resolve R1.

Evaluate every official eligible return on fixed Dev-192 against original, full additive, E+C and retained learned parents. Report AP, AUROC, FPR95, paired sequence uncertainty and matched seeds. At 0.01%, 0.1% and 1% empirical inlier FPR ceilings record false alarms, cutoff ties, new/lost anomaly returns, scan-instance coverage and identity exchanges. Include high-confidence, A-only, G-only, both, neither and simultaneous-mismatch cohorts. Report sampled normal calibration transfer, runtime, parameters, memory and inference costs. Distinguish score rescaling and added information from demonstrated cross-channel utilization.

Keep the immutable readers and protocol in prepare.py, active research in train.py and large assets under assets/runs/. Follow AGENTS.md for measured resource limits, one formal GPU job at a time, bounded streaming and the 10,000,000,000-byte Windows E reserve. Reuse only identity-verified producer evidence. Record the separate consumer revision. Commit the research program before formal experiments and each candidate before measurement. Record commands, costs, evidence and decisions in results.tsv. Preserve valid intermediate learners and all Phase I controls.

## Completed R2 research contract

Start from the archived [R1 findings](docs/learning.md). Compare full additive (48.2351 AP), E+C (48.1291) and the two R1 marginal fits (48.4633 and 48.3061). Preserve original SERVE and the interacting and transfer controls.

Investigate whether complementary observations support individual normal references. Preserve original banks, frozen feature production, assignments and absolute support. Start with contextual identity support because the genuine-context intervention on retained C recovered 245 additional returns at 1,889 false alarms. Compare a shared descriptor-conditioned verifier with a capacity-matched identity-blind fit and compatible same-fit donor context. Separate prediction of retrieval from independent support for the selected identities. Excluding the center cell cannot exclude its influence on backbone features. Test physical context or independent modalities, normal-only transfer, rule inclusion and joint versus staged learning where justified. Preserve simultaneous mismatches. Match normal score scales. Record which operations actually disappear at inference.

Use the existing 315/35 scan split and fixed fitting identities for paired experiments. Commit each candidate before measurement. Assess optimization, shortcut controls, strict-budget exchanges and sequence uncertainty before interpreting AP. Continue across substantive architecture and objective contrasts until the relationship and practical takeover are resolved, a measured resource boundary intervenes or an author decision is necessary. Document remaining dependencies, costs and an R3 recommendation. R3 subsequently authorized the template investigation below.

## R3 · Learnable normal templates

Continue from b931a7e and both joint R2 fits. Keep their effective per-identity keys as initial conditions. Compare direct key optimization and a shared residual descriptor projection with frozen, native learnable and stably permuted learnable inputs. The shared projection starts at zero so initialization and capacity are matched for the native/code contrast. Test separate learned semantic and physical weights within the four retrieved candidates while preserving absolute distances. The shortlist stays fixed. Train using the R2 normal spatial target, matched updates and the existing normal split. Check probe behavior, identity use, gradient flow and development exchanges before retaining a change. Full additive remains the permanent performance reference. R3 stopped after the retained comparisons.


The [R3 report](docs/template-learning.md) retains the 8,192-update two-query model from both R2 seeds (49.9835 and 49.8795 AP). Keep the fixed-key fine-tunes (49.9072 and 49.8461), original R2 checkpoints and full additive as controls. Native descriptor structure helped after erasing the inherited per-ID keys. Updating native tokens in addition to inherited per-ID keys showed no consistent advantage over frozen descriptors or stable codes. Supervised normal shortlist ranking improved without a repeated detection gain. The retained architecture learns two modality-specific weights within fixed retrieval and keeps A/G/D and E. R4 now includes the second frozen host. Sensor adaptation and reserved evaluation require separate authorization.

## R4 · Semantic and physical interfaces

Start from both retained R3 two-query checkpoints at f7373ed. Transfer their effective template keys and normal pointwise support targets. Fit a host adapter on point-aligned native features and a local encoder on actual neighboring XYZI returns. Fit their interactions with individual normal templates, preserving unnormalized support. Train on the fixed 315 scans and diagnose on the other 35. Contrast modalities, identity guidance, fixed keys and teacher-only versus identity-supervised optimization. Include a LitePT legacy center control and native host uncertainty baselines. Distinguish normal transfer from open-set performance.

Probe SqueezeSeg on normal scans before the shared comparison. Check projection, collisions, ignored class, clipped elevations, the native inverse map and class correspondence. Preserve the original semantic predictions of each host. Use the same normal-only learning procedure and paired targets across hosts. Report within-host effects, including the teacher's LitePT provenance. Stream development features and retain only necessary fitting inputs. Stop after the interface comparisons, before R5.

The [R4 scientific report](docs/interface-learning.md) closes the stage after 29 normal-only fits and three full Dev-192 comparisons. The common pointwise joint model reached 29.5316 / 37.2938 AP on LitePT and 0.2674 / 0.2607 on SqueezeSeg. The 1,889-alarm recoveries were 2,191 / 2,954 and 10 / 1. Keep both R3 two-query parents as the detection reference, and keep the matched R4 joint and unguided sets for the common interface. Template identity interventions and separately trained guidance controls yield different conclusions. Range-image projection, source adaptation and the host-specific normal teacher remain material limitations. Stop before R5.
