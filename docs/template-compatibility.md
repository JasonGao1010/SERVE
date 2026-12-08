# Learning normal template compatibility in the point detector

## Detector comparison

The primary comparison uses the trained detector's final checkpoint and the 48.00149% AP deployment reference. First run the zero-update model through the deployment interface against the historical implementation. Compare the ordered four reference identities, scores, native outputs, alarm identities and ties. Fit on eligible sequence-206 inliers. Select the training exposure before scoring Dev-192. Evaluate the trained checkpoint once on the same 192 development scans, using the recorded reference scores for paired sequence intervals and point and scan-instance exchanges at the three existing false-alarm ceilings. Sequence 201 provides the existing sampled deployment calibration. This comparison changes no anomaly-label thresholds or model coefficients.

For the first trained comparison use seed 206 and the final state after 80 proposed joint compatibility updates, capped at 600 optimizer seconds. Retain the inherited retrieval coordinates and downstream calibration. Optimize the verifier's per-reference response and the A/T/G features that feed it. A difference from initialization measures the changed trained path as a whole. The split, endpoint and budget apply regardless of the development AP.

Two separate questions govern interpretation. Does the model learn to distinguish the evidence explained by a particular normal reference on a different physical observation? Does the resulting compatibility preserve the category-outlier ranking and the breadth of low-false-alarm coverage? Improvements on the first endpoint would not establish improvements on the second. A small paired interval containing zero does not establish equivalence without a prespecified equivalence margin.

An instructive reference is PatchCore. Its image-level score uses the neighborhood of a selected normal memory entry to reweight an absolute nearest-patch distance. This illustrates why the absolute distance and the alternative explanations available in memory can both matter. SERVE has a different identification problem. It retrieves four joint LiDAR references and must test whether the measured surface and surrounding observations support them, while preserving the host's point ordering and semantics. The earlier four-reference ablation justifies protecting that calculation during migration. It does not establish which internal interaction carries its anomaly AP. [PatchCore, Eq. 6–7](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=5) · [Paired detector ablations](conditional-evidence.md#fixed-detector-results)

## From measured evidence to the point score

For a return in an occupied cell, measure the log of one plus the return count, horizontal RMS extent about the cell centroid, vertical RMS extent, and RMS perpendicular distance to the best-fit plane through the measured cell points. The last measurement is the square root of the smallest eigenvalue of the centered 3-D covariance. A tilted planar surface can have large vertical extent and negligible perpendicular spread. For fewer than four returns the perpendicular spread is zero and the count makes that condition visible. Distances are in meters. The 0.35 m and 1.4 m cells give eight coordinates of $B_i$. Grid boundaries, view, return density and range can change these measurements on repeat scans.

Before template verification the shared learned spatial affinities pool $B_j$ from the same eight neighbors into $H_i$. The model retains the center's $B_i$ directly. Each of the four ordered references has physical profile $P_m$, with measurement scale $s$ estimated on a separate set of normal enrollment scans. Let $D_{im}$ be its standardized log-distance and $c_{im}$ the cosine between the verifier key and the contextual query. Define $r(x,P)=((x-P)/s)^{\odot 2}$ coordinatewise. The response fed to the two inherited aggregations is

$$
z_{im}=u_{im}+
  [1,D_{im},c_{im}]\,W\,
  [1,r(B_i,P_m),r(H_i,P_m)]^\top .
$$

Here $u_{im}$ is the inherited pair network's response. Each reference can interpret the same measured surface differently through its own profile and key. The 51 coefficients of $W$ are shared. Setting them to zero preserves every inherited response at initialization. The weighted and ordinary means of the four $z_{im}$ feed the same contextual readout, followed by calibration, learned spatial pooling and region refinement. The independent A/G evidence continues to contribute at the same locations in the deployed graph.

The orientation matters. Raising all four inherited responses increased raw anomaly surprise on the measured normal sample. We preserve this orientation in $z$ and predict physical compatibility as $q_{im}=\sigma(-z_{im})$. On a different, registered scan let $B'_i$ be the measurements at the observed partner return. Its soft supervision for reference $m$ is

$$
t_{im}=\exp\bigl(-\tfrac12\operatorname{mean}r(B'_i,P_m)\bigr).
$$

The model fits the four probabilities against these four continuous targets using binary cross-entropy. They need not sum to one. High $q_{im}$ means high expected agreement with this operational physical target within the fit population. Its calibration as a category-level normality probability has not been established. The historical point score is not a target. [Verifier interventions and response direction](verifier-interventions.md)

## What the supervision sees

The enrollment split estimates each profile from returns retrieved by that identity. Eight observations at the unconditional physical mean shrink noisy estimates and provide a fallback for an unseen identity. The fit uses source, next and third scans. A mutually consistent three-scan surface correspondence selects the partner; only the source observation is available to the verifier. The second scan supplies its measured target. This sampling favors repeatedly observed, largely static surfaces. The frozen semantic host had earlier exposure to drive 206.

For normal fitting, the original slots gather host features, four-neighbor patches, surrounding physical moments and the two scales of semantic face-neighbor context computed on the complete source scan. The center and all eight neighbors must have the same eight physical measurements as in the complete scan, and the selected neighbor set must agree. The fitter verifies the four center reference identities against complete-source native coordinates. Normal prediction uses crops for the remaining learned features; the benchmark uses complete scans. Source and target slots, four template identities and soft targets are checked before and after the fit.

The inherited verifier's calibrated output was zero on both sides of every one of 4,362 previously registered stable-surface pairs. Across ten complete target scans it activated on 2,332 of 1,209,840 eligible normal returns. Among 33,189 matchable ordinary normal queries, replacing the keys while preserving the four actual distances activated 713 and deactivated 25. Normal interventions reveal a dependence on the combination of context, identity and distance. The sparse decision range explains why a lower normal loss on planar pairs alone provides a weak test of transfer to the detector. [Matched interventions](verifier-interventions.md)

## Measured initialization and training exposure

The fresh initialized checkpoint matched all 232 tensors in the earlier deployment checkpoint. The only new state at initialization comprises the 51 zero coefficients, the physical profiles, and their eight measurement scales. An independent forward comparison with the historical implementation found zero differences in 26,490,061 point scores and 105,960,244 ordered template identities across 32 calibration and 192 development scans. All three sets of threshold and alarm identities matched exactly. The initialized detector has 792,516 parameters.

Of 46,048 eligible enrollment returns inspected, 26,384 supplied complete measurements and neighborhoods. They supported 481 of 512 template profiles. Three-scan registration produced 3,006 fit and 1,508 held-out centers. The complete-observation checks retained 1,286 centers in 25 crops from 16 fit source frames, and 956 centers in 13 crops from nine held-out source frames. They cover 271 and 153 distinct retrieved templates, respectively. The primary optimizer made 80 updates on 4,043 center exposures. The fit took 80.0 s including data preparation, with 9.6 s in the optimization loop. The 350,678 eligible parameters include the A/G hierarchy, template representations, pair match, shared spatial attention and the new physical coefficients. Their recorded update norms confirm that gradients reached each of these components for the primary objective. The marginal metric coordinates, template search and calibrated downstream readout are inherited constraints. A final-source replay of the primary fit reproduced all 235 saved model tensors, all 80 training losses, the enrolled profiles and held-out errors exactly.

On the 956 normal validation centers, the primary fit reduced mean agreement from 0.98331 to 0.67159 against a target mean of 0.82952. The mean within-four standard deviation rose from 0.02471 to 0.20575 against 0.06140 for the target. The calibrated verifier contribution was zero on every one of these centers both before and after training. These statistics concern the verifier term before spatial pooling. Neighboring points can still affect the final point score. [Matched target controls](compatibility-controls.md#can-a-fitted-network-distinguish-the-detectors-own-four-compatibility-targets)

## Learning the deviation from a physical prediction

The original 80-step fit reached validation cross-entropy 0.81610 from 1.21274, while mean squared error for the soft agreement target increased from 0.04358 to 0.11854. Applying the enrolled physical profile directly to the source measurement reached 0.42320 cross-entropy. Both outcomes and the matched controls were available before inspecting any trained Dev-192 metrics. They motivated one additional normal fit with the same seed, 80-update endpoint, split, physical profiles, checkpoint, hyperparameters and deployed anomaly calculation.

Let $p_0$ be the physical agreement of the first scan with a specific enrolled reference. The second fit learns the correction $\Delta_{im}$ already used in the deployed response $z_{im}=u_{im}+\Delta_{im}$. It predicts the independent future agreement as $q_{im}=\sigma(\operatorname{logit}(p_0)-\Delta_{im})$. A positive correction reduces expected future agreement with the template and increases its surprise response before the inherited readout. This distinguishes the inherited surprise scale from physical prediction. In particular the initialized model can already express the measured physical baseline even though the score correction is zero. Use the final state of both fits for the official paired evaluation, without picking coefficients, thresholds or exposure by anomaly labels.

The two fits saw the same 4,043 center exposures. Independent array comparison confirmed exact equality of all 2,242 distinct fit/validation rows' source and partner slots, template IDs, center and neighbor measurements, full-scan context, future measurements, targets and split. Both fits improved their training cross-entropy. The normal validation results below score the same soft agreement target for the same 956 centers.

| Normal prediction | Validation cross-entropy | Mean squared error |
| --- | ---: | ---: |
| Direct supervision of the inherited response, before fitting | 1.21274 | 0.04358 |
| Direct supervision, 80 updates | 0.81610 | 0.11854 |
| Measured physical persistence, zero learned correction | 0.42320 | 0.01233 |
| Physical prediction plus learned correction, 80 updates | 0.42521 | 0.01288 |

The primary fit reduced cross-entropy on all nine validation source frames. The anchored fit improved five frames, but its pooled error increased for both scoring rules. Most of the difference between the two trained probability predictions was already available from the physical starting point. Under the anchored objective the spatial affinity, A/G hierarchy, template representations, pre/post interaction and physical coefficients changed. The inherited two-output pair match received no gradient from this objective, consistent with its intended route through the correction. The anchored optimizer took 5.6 seconds, or 76.1 seconds including data preparation and normal assessment. The final calibrated verifier term remained zero on all 956 held-out centers.

## Anomaly ranking after normal training

The official evaluator used all 18,904,679 eligible returns, including 8,450 anomalies. For both trained checkpoints it verified the host logits, semantic predictions and slot signatures against the same recorded reference. AP, AUROC and FPR95 below are percentages. Hit counts are anomaly points / distinct scan-instances with at least one hit. At the three ceilings each model admitted 1,889, 18,896 and 188,962 normal false alarms, respectively.

| Detector | AP | AP difference in pp [paired 95% interval] | AUROC | FPR95 | 0.01% FPR | 0.1% FPR | 1% FPR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Deployment reference | 48.00149 | Reference | 98.78976 | 5.81064 | 3,728 / 133 | 5,305 / 160 | 7,263 / 219 |
| Direct compatibility | 48.03099 | +0.02950 [-0.85042, +1.01442] | 98.72903 | 5.47669 | 3,763 / 127 | 5,425 / 161 | 7,169 / 214 |
| Physical anchor | 47.98068 | -0.02081 [-0.10041, +0.11923] | 98.78805 | 5.81354 | 3,727 / 133 | 5,306 / 160 | 7,261 / 219 |

| Trained checkpoint vs reference | 0.01% FPR | 0.1% FPR | 1% FPR |
| --- | --- | --- | --- |
| Direct compatibility | +222/−187 points, +2/−8 instances | +191/−71 points, +2/−1 instances | +45/−139 points, +0/−5 instances |
| Physical anchor | +12/−13 points, +0/−0 instances | +9/−8 points, +0/−0 instances | +0/−2 points, +0/−0 instances |

These intervals use the same 1,000 paired resamples of 14 sequences. The comparison uses one training seed on a previously examined development panel. Fixed-weight parity verifies exact initialization. The interval for a trained model describes uncertainty in a change and cannot establish equivalence. A scan-instance is an instance in one frame.

| Detector | Normal calibration q99 | Opposite-half FPR (%) | Dev false alarms / anomaly hits at q99 | Largest strict-budget normal alarm group (host prediction) |
| --- | ---: | --- | ---: | --- |
| Deployment reference | 3.34295 | 0.735, 1.285 | 108,064 / 6,838 | person (674 / 1,889) |
| Direct compatibility | 3.40268 | 0.689, 1.259 | 126,149 / 6,905 | person (693 / 1,889) |
| Physical anchor | 3.34184 | 0.735, 1.285 | 108,490 / 6,836 | person (683 / 1,889) |

The normal q99 uses the identical 2,304,711 calibration returns from 32 scans of sequence 201. The final host-class column groups false alarms by the frozen prediction. Both trained checkpoints have 792,516 parameters. Direct compatibility took 353.4 s for 192 complete scan predictions and 435.5 s for the official run, with 3.88 GiB peak process RSS and 1.04 GiB peak CUDA allocation. Physical anchor took 358.8 s for 192 complete scan predictions and 440.6 s for the official run, with 3.72 GiB peak process RSS and 1.04 GiB peak CUDA allocation.

## What this version establishes

The deployed compatibility mechanism admits an exactly equivalent starting state and two nonzero, normal-trained parameter states. Direct supervision reached a pooled AP point estimate above the reference, with fewer distinct instances at the strictest budget. The anchored objective preserved exactly the same identities of detected scan-instances at all three budgets, with a slightly lower AP point estimate. Neither comparison establishes an anomaly-ranking improvement. The older inherited retrieval, independent marginal evidence, calibration and region readout continue to carry part of the score. The retained deployment checkpoint and the two research checkpoints are distinct; no KEEP/DISCARD decision was made.

The next discriminating test is whether an independently observed normal target can constrain the part of the verifier that actually contributes around its operating range. The stable-surface holdout supplies almost no such cases. A prospective comparison could select additional normal structures using source-only information, retain their independent targets and a probability sample of ordinary surfaces, and measure false activations and missed coverage separately. Optimizing the existing planar prediction loss further would not resolve this question.

## Reproduction

From the Git root, use the project CUDA environment and fresh output directories. The parity command runs the initialized candidate and the historical model through their respective prediction paths. Use the recorded deployment scores for the trained comparison.

```bash
run=assets/runs/compatibility-reproduction
python train.py train "${run}-init" --steps 0 --seed 206
python tests/native_parity.py --checkpoint "${run}-init/initial.pt" --output "${run}-init-dev"
python train.py train "$run" --objective compatibility --checkpoint "${run}-init/initial.pt" --steps 80 --seconds 600 --seed 206 --export-pairs
python prepare.py evaluate "${run}-dev" --checkpoint "$run/model.pt" --parent assets/runs/unified-init-dev
python train.py train "${run}-anchored" --objective anchored-compatibility --checkpoint "${run}-init/initial.pt" --steps 80 --seconds 600 --seed 206 --export-pairs
python prepare.py evaluate "${run}-anchored-dev" --checkpoint "${run}-anchored/model.pt" --parent assets/runs/unified-init-dev
```

The local checkpoint contains the enrolled profiles and learned verifier. Prediction needs only a single scan and the frozen host. The normal revisit pairs and their targets are used during fitting and diagnostics. [Matched normal learning controls](compatibility-controls.md) · [Fixed-weight verifier interventions](verifier-interventions.md)
