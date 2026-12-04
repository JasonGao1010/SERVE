# SERVE — Learnable Agnostic Architecture Development

Phase I (Stages 0–3) is complete at revision `7ca54ad`. Its original experiments, decisions and commands are preserved in [readiness](docs/readiness.md), [readout](docs/campaign.md), [verification](docs/verification.md), [templates](docs/templates.md) and [results.tsv](results.tsv). Phase II begins with R1 on the same fixed populations.

## 1. Research Vision

The final objective is an elegant, expressive, unified, end-to-end learnable, backbone-agnostic and plug-and-play LiDAR open-set perception enhancement module.

The central scientific idea remains:

Learn to exploit complementary semantic appearance and physical geometry information through normal feature template guidance, thereby improving the ability of existing perception systems to recognize unknown categories.

The research should address meaningful real-world and industrial needs rather than pursue benchmark rankings alone.

The desired final method should exhibit:

- A unified scientific principle.
- An elegant and expressive learning architecture.
- Meaningful interaction between appearance and geometry.
- Learned normal feature templates and template-conditioned reasoning.
- Joint optimization of the enhancement module.
- Minimal dependence on handcrafted scoring rules and separate statistical subsystems.
- Compatibility with structurally different frozen semantic backbones.
- Competitive detection quality, robustness and practical computational efficiency.

End-to-end learning refers to the complete enhancement module. The deployed semantic backbone and its original semantic head remain frozen.

The final method must not simply be original SERVE plus another neural network. Legacy modules may be used during progressive development, initialization and training, but should ultimately be absorbed, replaced or removed from the deployed enhancement architecture.

Agnostic architecture development defines the research direction. Performance optimization operates within that direction.

## 2. Why the Research Strategy Is Being Revised

The completed Stages 1–3 produced useful scientific findings but did not sufficiently investigate the potential of expressive learning mechanisms.

Previous candidates primarily included:

- Gaussian evidence modeling.
- Linear evidence distillation.
- A single affine reconstruction predictor.
- Continuous reference assignment.
- One-step centroid updates.
- Refitted statistical and conditional reference models.

These experiments were valuable controlled investigations of particular implementations and objectives.

However, they do not adequately represent the expressive capability, learnability or optimization potential of modern neural architectures.

The previous strategy was overly conservative: when a limited learning implementation underperformed the handcrafted method, the research frequently retained the handcrafted rule and advanced to the next stage.

This does not sufficiently address the author's intended contribution.

The revised strategy should investigate how a powerful learning mechanism can inherit, generalize and ultimately replace the useful knowledge embedded in original SERVE.

Do not interpret failure of a specific architecture, loss or training configuration as sufficient evidence against learnable modeling in general.

At the same time, do not assume that increasing model capacity or training duration necessarily solves the problem.

Identify the actual limiting factor through controlled experiments.

## 3. Rule-inclusive Learning Principle

A central design principle is that a sufficiently expressive learned mechanism should ideally contain the effective handcrafted mechanism within its representable function space.

For a retained handcrafted mechanism f0 and a learnable function family F, seek architectures for which:

f0 belongs to F,

while F also contains more expressive alternatives.

Where practical, establish this relationship constructively rather than merely claiming universal approximation.

Possible mechanisms include:

- Behavior-preserving initialization.
- Learnable generalizations of existing rules.
- Residual learning initialized to the retained behavior.
- Differentiable extensions of existing evidence integration.
- Structured parameterization.
- Normal-only teacher distillation.
- Progressive module replacement.
- Other scientifically justified mechanisms.

Verify whether the initialization actually reproduces the retained behavior.

Distinguish three separate questions:

1. Expressivity: Can the architecture represent the desired behavior?
2. Learnability: Do the available normal observations and learning objectives identify useful solutions?
3. Optimization: Can the training procedure reach those solutions?

Function-space inclusion does not guarantee that normal-only learning will discover a better anomaly detector.

A model can reproduce the retained rule at initialization and still lose useful behavior after training.

These are central scientific and experimental questions, not reasons to avoid expressive learning.

Rule inclusion and residual paths are development strategies, not requirements to permanently retain every legacy module.

## 4. Preserve Phase I Scientific Evidence

Keep the following Dev-192 controls reproducible:

| Method | AP (%) |
| --- | ---: |
| Original SERVE | 45.6691 |
| Parameter-free additive SERVE | 48.2351 |
| Normal-only learned additive SERVE | 48.1053 |
| Shape-free E+C SERVE | 48.1291 |
| Unified affine reconstruction | 35.1664 |

Use original SERVE as the permanent historical anchor.

Use full additive SERVE as the principal performance reference for the new learning campaign.

Use E+C as the simplicity-oriented reference.

The new learned architecture is not required to inherit E+C as its exclusive structural foundation. Information associated with L may remain valuable under a different learning mechanism.

Preserve and exploit the following findings.

### Evidence accumulation

Replacing max(E,C,L) with E+C+L improved AP by approximately 2.57 points, with a paired sequence-bootstrap interval of +1.38 to +4.53.

At exactly 1,889 false alarms, additive SERVE recovered 3,783 anomaly returns versus 3,556 for original SERVE.

Restoring the one-unit cap removed the improvement.

This establishes useful evidence for preserving simultaneous mismatch responses.

It does not establish that addition is universally optimal.

### Normal prediction versus anomaly discrimination

Genuine context improved normal feature reconstruction, including after removing center cells before context encoding.

Nevertheless, the tested affine reconstruction mechanism substantially underperformed additive SERVE.

Shuffling retrieved template descriptors improved its AP by 3.42 points.

This argues against that particular reconstruction formulation. It does not establish that nonlinear template-guided learning is ineffective.

### Template identity and context

The retained C mechanism obtained 2.79 AP points of improvement from genuine context relative to compatible shuffled context after matching normal score scales.

The paired interval was +1.51 to +5.65.

At the strict alarm budget, genuine context recovered 245 net additional anomaly returns and ten additional scan-instances.

This is positive evidence for preserving meaningful contextual relationships with normal reference identities.

### Template quantization and assignment

Continuous assignment and one-step centroid learning did not establish improved detection.

Better normal quantization did not translate into better unknown-category discrimination.

Shared-reference distance did not establish an advantage over independently minimized appearance and geometry distances in the tested setting.

These findings constrain future learning objectives and representation design.

They do not justify abandoning learned templates, template interactions or complementary information modeling.

### Architectural simplification

Removing the original shape verifier eliminated 13,368 trained parameters and related shape-mode dependencies while retaining competitive performance.

Removing an ineffective implementation does not imply that all of its underlying physical information is useless.

The new architecture may exploit such information differently.

Treat these findings as scientific knowledge and experimental controls, rather than permanent architectural restrictions.

## 5. Revised Progressive Research Roadmap

Replace the previous active roadmap with the following learning-oriented roadmap.

### R1 — Learnable Evidence Integration

Develop a sufficiently expressive learning core for integrating and interpreting existing SERVE evidence.

Start from frozen original SERVE representations and evidence, retaining the ability to reproduce the effective existing readout.

Investigate architecture, learning objectives, initialization, representation, optimization and training strategies.

The objective is to establish an effective and extensible neural learning mechanism, rather than merely find another handcrafted scoring formula.

### R2 — Learnable Evidence Verification

Progressively move the learning core upstream.

Replace independent E/C/L verification mechanisms with learned interactions among observed features, normal references and neighborhood observations.

Avoid premature information compression.

Preserve useful simultaneous mismatch information and meaningful normal reference identities.

Use nonlinear learning mechanisms where scientifically justified.

### R3 — Learnable Normal Templates

Integrate normal templates into the learning process.

Investigate jointly optimized prototype tokens, template-conditioned interactions, meaningful normal support and complementary appearance–geometry relationships.

Do not optimize normal quantization or reconstruction as the sole objective without evidence that it supports unknown-category detection.

### R4 — Agnostic Feature Interface

Progressively remove dependence on LitePT-specific layers, feature dimensions, multiview construction and geometry taps.

Investigate a stable pre-classifier semantic feature interface and geometry learned directly from raw LiDAR observations.

Validate the same core architecture, learning principle and decision mechanism across different compatible frozen backbones.

Allow normal-only adaptation.

### R5 — End-to-end Consolidation

Jointly optimize the complete enhancement module.

Consolidate the learned feature adapters, physical geometry mechanism, normal templates, evidence interactions and anomaly readout.

Remove transitional teacher paths, redundant legacy components and unnecessary independent losses or statistical interfaces.

The deployed enhancement must not require running the original SERVE detector in parallel merely to supply its legacy scores.

### R6 — Generalization and Practical Validation

Investigate cross-backbone reuse, sampling-density robustness, sensor and dataset adaptation, latency, memory and practical detection reliability.

Distinguish simulated sparse observations from genuine cross-sensor validation.

Preserve dense-to-sparse guidance as a later research direction.

The current campaign authorizes R1 only.

The roadmap defines the intended scientific progression. Do not mechanically force every architectural detail or research stage if later evidence motivates a better route.

## 6. R1 — Primary Scientific Objective

Restart the output-side research with a genuinely expressive learnable mechanism.

The scientific question is:

Can an expressive, appropriately trained, rule-inclusive learning mechanism inherit and improve SERVE's effective evidence integration, while establishing a learning core that can progressively absorb upstream verification and template mechanisms?

Initially keep the original backbone, feature generation, reference banks and upstream evidence computations fixed.

Use their valid cached outputs to accelerate research.

Start from the full information available to additive SERVE.

Investigate which representations are necessary for effective learning:

- Calibrated evidence.
- Continuous pre-clipping measurements.
- Original semantic confidence and related uncertainty information.
- Reference identities and distances where appropriate.
- Necessary observation-quality or context information.
- Higher-dimensional features where scalar evidence is insufficient.

Do not assume that six clipped scalar scores contain all relevant information.

Explicitly identify information lost by clipping, normalization, aggregation or other upstream transformations.

Introduce richer inputs only when they have a clear scientific purpose.

The learned core should have a credible path toward accepting more upstream semantic, physical and template information during subsequent stages.

## 7. Research Freedom and Learning Architecture

The previous preference for extremely simple statistical models should not restrict this campaign.

You are explicitly authorized to investigate sufficiently expressive learning architectures and modern neural modeling techniques.

Possible approaches include:

- Nonlinear MLPs.
- Residual networks.
- Evidence tokens.
- Self-attention.
- Cross-attention.
- Lightweight Transformers.
- Template-query interactions.
- Set-based learning.
- Learnable gating.
- Structured or monotonic evidence integration.
- Conditional feature interactions.
- Differentiable probabilistic mechanisms.
- Other expressive and scientifically motivated architectures.

These are examples, not a predefined architecture.

Do not prematurely commit to a particular Transformer, attention mechanism, token dimension, number of layers or model width.

Allow Auto Research to investigate:

- Model architecture.
- Input representation.
- Hidden dimensions and depth.
- Attention configuration.
- Parameter initialization.
- Learning objectives.
- Training sample construction.
- Optimizer.
- Learning rate and schedule.
- Batch size.
- Training duration.
- Regularization.
- Curriculum.
- Stage-wise versus joint optimization.
- Normal-only distillation.
- Other justified learning settings.

The author specifically wants these choices to be resolved through actual research rather than predetermined by an overly restrictive implementation plan.

Prefer architectural elegance, unified computation and meaningful learned relationships.

Do not equate elegance with the smallest possible parameter count.

Do not equate expressive capacity with unnecessary complexity.

A larger learning module is acceptable when it provides a justified capability that a simpler mechanism cannot achieve.

## 8. Learning Objective Research

Treat the learning objective as a primary research variable.

The previous experiments demonstrated that improving normal reconstruction or quantization alone does not necessarily improve unknown-category detection.

Investigate scientifically meaningful learning signals available from normal observations:

- Known-class semantic supervision.
- Normal template assignments and reference identity relationships.
- Cross-feature prediction.
- Appearance–geometry correspondence.
- Contextual compatibility.
- Consistency across valid observations.
- Normal observation reliability.
- Feature and information preservation.
- Teacher behavior preservation.
- Normal reference support.
- Other legitimate normal-only learning signals.

Do not automatically combine all of these into a large handcrafted multi-loss objective.

Discover which objectives are necessary and how they can be unified.

Normal-only teacher distillation may provide initialization or knowledge transfer from SERVE.

However:

- Distillation fidelity on normal observations does not prove preservation of anomaly behavior.
- A learned score that merely copies the teacher on its training distribution is not sufficient evidence of improved learning.
- A residual path that reproduces SERVE exactly at initialization is not sufficient evidence that optimization is beneficial.
- Normal classification accuracy alone does not establish open-set detection quality.

If a learned candidate fails, investigate whether the objective is misaligned with anomaly discrimination before attributing the failure solely to insufficient capacity.

Known-class distinctions may provide legitimate supervision. Known-category mismatches must not be relabeled as category-outlier anomalies.

Do not introduce synthetic anomalies, outlier exposure or pseudo-OOD classification supervision.

## 9. Progressive Learning and Optimization

Design experiments that allow the learned mechanism to inherit effective existing behavior and improve upon it.

A possible progression is:

1. Verify the original evidence and retained readout.
2. Construct an expressive rule-inclusive candidate.
3. Verify its initialization and representational capacity.
4. Establish valid gradient flow and learning behavior.
5. Investigate normal-only learning objectives.
6. Optimize architecture and training settings.
7. Confirm promising mechanisms with sufficient training.
8. Determine whether useful information can be preserved with less dependence on legacy processing.

This is a suggested progression, not a mandatory implementation.

Permit appropriate joint changes when components are mathematically coupled.

Use matched experiments and ablations to understand meaningful changes.

Do not enforce a one-variable-at-a-time rule so rigidly that it prevents investigating a valid jointly optimized architecture.

Conversely, avoid changing architecture, objective and optimization simultaneously without a way to determine what caused the result.

Monitor:

- Training and held-out normal losses.
- Gradient magnitudes.
- Parameter updates.
- Feature variance.
- Effective representation rank.
- Evidence sensitivity.
- Template or token utilization where applicable.
- Overfitting.
- Convergence.
- Score distributions.
- Sensitivity to different information sources.
- Retention of useful initialized behavior.

Investigate trivial solutions, representation collapse, information shortcuts and optimization failures.

Use implementation probes and small normal-data overfit tests where they can distinguish implementation defects from scientific limitations.

## 10. Multi-fidelity Training

Do not retain the previous expectation that every experiment should finish within one minute.

R1 concerns genuine learning architecture development and requires sufficient optimization.

Use a resource-aware multi-fidelity strategy when appropriate.

Suggested initial levels:

- L0: implementation, gradient, memory and initialization probes.
- L1: approximately 300 seconds of measured training for initial learning experiments.
- L2: approximately 1,800 seconds of training for promising or unresolved candidates.
- L3: adequately converged training and matched-seed confirmation for important candidates.

These are initial planning budgets, not rigid limits.

Measure actual throughput and adjust them according to model complexity, data coverage and convergence behavior.

Record actual optimizer updates, effective sample counts, epochs, training time and evaluation time.

Compare candidates under matched wall-clock budgets and matched optimization or data exposure when relevant.

Do not compare a poorly optimized learned candidate with a mature handcrafted method and treat the result as its expressive ceiling.

Do not automatically discard a candidate solely because its L1 AP is lower than additive SERVE.

Determine whether limited training, an unsuitable objective, a flawed architecture or missing information explains the result.

Promote a candidate to extended training when there is concrete evidence that the unresolved question warrants it.

Do not use improving normal loss alone as justification for unlimited training.

Reserve sufficient computational budget for architecture and objective investigation rather than repeatedly running long training jobs on one unsupported formulation.

Multi-fidelity changes training effort only.

Every formal anomaly evaluation must use the same fixed Dev-192 population.

## 11. Revised Keep / Discard Principle

Distinguish:

- Implementation failure.
- Optimization failure.
- Insufficient training.
- Representation or information loss.
- Learning-objective failure.
- Failure of a particular architectural family.
- Evidence against a broader scientific hypothesis.

These categories imply different next research decisions.

A lower AP is an observation that requires explanation, not automatically a reason to abandon the learning direction.

For important failures, determine whether:

- The candidate actually contains or approximates the retained rule.
- Initialization and gradients are correct.
- Optimization is sufficiently stable.
- Training has reached an informative state.
- The learning objective is aligned with the intended behavior.
- The input preserves useful information.
- The architecture has adequate capacity.
- Normal-only supervision provides sufficient identification.
- The model exploits information shortcuts.
- Useful anomaly evidence has been suppressed.

Use the evidence to decide whether to repair, extend, redesign or discard the implementation.

Retain effective learned candidates and scientifically useful intermediate architectures.

Preserve additive SERVE and E+C as controls and fallbacks, but do not treat fallback to a handcrafted rule as sufficient completion of the learning-development stage.

A valid R1 outcome may be negative if sufficiently informative experiments reveal a genuine unresolved limitation. Do not manufacture a positive conclusion.

However, do not declare R1 complete after testing only another limited linear, Gaussian or scalar statistical replacement.

The campaign should make a serious attempt to develop and train an expressive learning core.

Avoid unlimited hyperparameter search or repeated capacity increases without new evidence.

## 12. Immutable Research Constraints

Preserve:

- LiDAR-only inputs.
- Category-outlier anomaly definition.
- Known-class semantic errors remain inliers.
- Normal-only learning and permitted known-class labels.
- No real or synthetic anomaly supervision.
- No anomaly-label updates to model parameters.
- No anomaly-label fitting of fusion weights, templates or deployment thresholds.
- Frozen semantic backbone.
- Frozen original semantic head.
- Unchanged host semantic predictions.

Architecture-agnostic means the same core architecture, learning principle and inference decision mechanism can operate across compatible frozen backbones.

Normal-only adaptation is permitted.

Identical module weights across arbitrary backbones, sensors and datasets are not required.

The final model should achieve end-to-end learning within the enhancement module.

Do not confuse a generic tensor interface with demonstrated backbone independence.

## 13. Fixed Data Protocol

Do not modify the current anomaly-development protocol.

### Normal fitting

Use STU 206 frames 0–349.

Reuse the existing 1,433,600 fitting queries where appropriate.

For expressive learning architectures, investigate whether additional normal queries, richer sampling or different batch construction improve learning.

Any such changes must remain within the permitted normal fitting population.

Use identical normal sample identities and random streams for matched controls where applicable.

Preserve a declared normal-only probe or holdout within the permitted fitting population when required for learning diagnostics.

Do not silently include exposed diagnostic frames or calibration data in parameter updates.

### Normal calibration

Use STU 201 for normal-only calibration.

Preserve the distinction between sampled and complete calibration.

Do not fit deployment thresholds using anomaly validation labels.

### Anomaly development

Use only the existing fixed Dev-192 population:

- 192 frames.
- 14 sequences.
- 18,904,679 eligible returns.
- 8,450 anomaly returns.
- Manifest identity d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf.

Retain every official eligible point in formal evaluation.

The 192 frames are the only anomaly development population.

Do not use additional validation frames for candidate selection, extended training confirmation, uncertainty analysis or failure investigation.

The remaining 1,768 frames, full Val19 and official hidden test remain reserved.

Do not evaluate them without separate final-evaluation authorization.

Increasing learning budgets must not increase anomaly-development data exposure.

Use matched seeds and sequence-level paired analysis for important comparisons.

Preserve existing limitations on fine semantic labels and independent ID-Wrong evaluation.

## 14. Evaluation and Scientific Evidence

Compare learned candidates with original SERVE, full additive SERVE, E+C and their retained learned parents.

Report:

- AP.
- AUROC.
- FPR95.
- Recall at matched 0.01%, 0.1% and 1% normal FPR ceilings.
- Actual false alarms and cutoff ties.
- New and lost anomaly detections.
- Scan-instance coverage and identity exchanges.
- High-confidence unknown detections.
- Normal calibration stability.
- Appearance-only, geometry-only, both-detected and both-missed cohorts.
- The established simultaneous-mismatch cohort.
- Runtime, learned parameters, memory and inference costs.

Pay particular attention to strict alarm budgets and practical unknown-obstacle recovery.

For learned candidates, also report relevant optimization and representation diagnostics.

Use matched controls to distinguish:

- Increased expressive capacity.
- Improved learning objectives.
- Better initialization.
- Additional information.
- Improved optimization.
- Template or evidence interactions.
- Score rescaling.
- Genuine complementary information utilization.

Do not claim that a neural architecture discovers complementarity simply because its AP is higher.

Do not use aggregate AP as the only keep/discard criterion.

The new learning mechanism should demonstrate useful scientific or architectural progress as well as competitive detection behavior.

## 15. Early Agnostic Awareness

Although R1 initially retains existing SERVE inputs, design the learning mechanism with a credible path toward the final backbone-agnostic architecture.

Consider:

- Variable input feature dimensions.
- Distinct semantic and physical information roles.
- Template-relative representations.
- Host-specific lightweight adapters.
- Variable known-class vocabularies.
- Raw LiDAR-derived geometry.
- Information availability under different backbone architectures.

Do not hard-code unnecessary LitePT-specific assumptions into the learned core.

Do not prematurely replace the complete host interface during R1.

An inexpensive interface feasibility probe may be performed when needed to avoid a fundamentally non-transferable design, using already available assets and respecting the fixed data protocol.

Do not claim cross-backbone detection improvements without actual matched experiments.

Full cross-backbone research remains a later authorized stage.

## 16. Resource-efficient Execution

Reuse valid Phase I assets and evidence caches.

The existing scalar caches provide an inexpensive starting point for learning-core experiments.

Determine whether richer evidence is required before generating new caches.

Prioritize:

- Frozen upstream computation.
- Native-precision evidence reuse.
- Fixed sampled normal fitting tensors.
- Shared computation across candidates.
- Appropriate GPU acceleration for neural training.
- CPU execution for suitable preprocessing and evaluation.
- Streaming full Dev-192 evaluation.
- Avoiding redundant high-dimensional caches.

Preserve distinct evidence producer and model consumer identities.

Verify cached evidence against live computations where necessary.

Follow AGENTS.md resource requirements, including:

- One formal GPU job at a time.
- Measured resource availability.
- Windows E-drive minimum free-space reserve of 10,000,000,000 bytes.
- Bounded memory and storage.
- No unauthorized interference with existing processes.

Select actual experimental budgets after measuring throughput.

Report preparation, training, scoring and evaluation time separately.

The objective is efficient scientific learning, not simply maximizing experiments per hour.

## 17. R1 Completion Criteria

R1 is a serious learning-architecture development campaign, not another short handcrafted-rule comparison.

Continue until the central learning question has received sufficient investigation, an actual resource boundary is reached, or controlled evidence identifies a substantive obstacle requiring the author's decision.

The campaign should establish:

1. At least one expressive learning-core formulation with a scientifically justified architecture.

2. Whether and how its function space contains or approximates the effective retained rules.

3. Whether behavior-preserving initialization or normal-only knowledge transfer is effective.

4. Which normal-only learning objectives provide useful training signals.

5. Whether the learned representation preserves simultaneous and complementary anomaly evidence.

6. Whether optimization, training duration and model capacity are adequate for meaningful conclusions.

7. Which architecture and training settings are supported by actual experiments.

8. Detection performance and practical alarm-budget behavior relative to additive SERVE and E+C.

9. Actual dependencies that can be absorbed or removed in later stages.

10. A credible path for the learned core to progressively accept upstream verification, template, semantic and physical information.

11. Reproducible experimental records, measured computational costs and remaining limitations.

12. A scientifically justified recommendation for R2.

Do not stop merely after one neural architecture underperforms.

Do not stop merely after one candidate exceeds the baseline AP.

Do not treat a return to a fixed additive formula as a successful realization of the author's learning-architecture objective.

Allow sufficient exploration of learning mechanisms, objectives, settings and optimization.

At the same time, do not claim that all learning hypotheses must succeed. Negative evidence remains valuable when the underlying limitation is identified through meaningful experiments.

Stop before R2.

Do not initiate full upstream verifier replacement, joint template redesign, backbone replacement, sensor experiments or reserved validation evaluation without further authorization.

The long-term principle is:

Original SERVE is the source of useful scientific knowledge and effective information, not the architectural ceiling.

Develop an expressive learning mechanism that can inherit this knowledge, generalize it, progressively absorb the original handcrafted components and ultimately become a unified, elegant, end-to-end learnable, backbone-agnostic enhancement module.

Agnostic learning architecture is the destination.

Auto Research should discover how to reach it.

## Paired populations

| Use | Population and restrictions |
| --- | --- |
| Fit new modules | STU 206 frames 0–349, with the same declared normal queries and random streams for each comparison. Reserve 350–359 as the historical gap. Never let a cache of all observed returns become a fit sample implicitly. The unchanged upstream paper model has seen 206. |
| Normal diagnostics | 206 frames 360–448 carry trustworthy fine labels on a subset of returns. The retained backbone adapted on the whole sequence. Its historical verification fits also sample this block. Independent ID-Wrong FPR and mIoU are unavailable for comparisons inheriting those weights. Leave them blank. For a later clean comparison establish a compatible frozen source and a disjoint verified cohort or agree on new normal data. Fix the host's semantic mistakes by scan and slot once, use singleton fine labels only, and keep that mask across candidates. |
| Calibration | STU 201, 682 scans. Its original decoder-selection and scene-calibration exposure must travel with reported results. Use the normal reader's native-slot handling. Fit the higher 99th percentile on the declared normal population, count scores strictly above it, and report achieved FPR. Keep sampled and full calibration distinct. |
| Development | Use all 18,904,679 eligible returns including 8,450 anomalies from the fixed 192 frames in 14 sequences for every intermediate comparison. Use paired sequence resampling, matched seeds, operating costs and calibration stability for uncertainty. |
| Reserved | The other 1,768 eligible frames remain outside development, including labels, predictions and results. After architecture, training and checkpoint lock, separate authorization is required to evaluate and report both the 1,960 and the 1,768. Disclose historical exposure and sequence overlap. Hidden submission needs separate authorization. |

Follow the official pooled point evaluator on labeled returns at 2.5–50 m and scans with at least five eligible anomaly returns. Keep original scan/slot order, label-2 positives, and all eligible inliers including known-class mistakes. Anomaly-scene inlier codes do not establish fine semantics. Report AP, AUROC and FPR95 in percent. Separate the official strict recall crossing from fixed 1% empirical FPR ceiling diagnostics and from the 201 deployment cutoff. For an eligible fixed ID-Wrong cohort use the historical fractional cutoff-tie convention for exact 95% OOD recall, recording above/tied counts, tie weight and denominator.
