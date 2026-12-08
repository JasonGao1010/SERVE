# Joint normal training and migration

The two fixed comparators are the learned intrinsic checkpoint (48.30587% pooled AP) and historical deployment (48.00149%). Before measuring a candidate, require pooled AP at least 48.00149%, paired lower AP difference at least −0.50 pp and paired strict recall lower difference at least −1.0 pp against both. Require retention of the original 133 strict identities and no net loss in the other two instance counts against the learned comparator. Check native outputs, operating-point ties, calibration and actual parameter updates separately.

Start in the complete deployed graph of the learned intrinsic checkpoint. Replace separate stored four-quantile and neighborhood tables with a single five-coordinate location and width metric for semantic, appearance, geometry, joint and neighborhood discrepancies. Train those coordinates with the encoders, template interaction, centered response and spatial readout in the same backward pass. Sample independent normal optimizer crops. The trained parent supplies a score-scale anchor on the identical crop and a second target on registered normal surfaces in the adjacent scan. Use measured patch differences and mapped class similarity on the same draws. Fix seed 206, 48 updates and SGD at 0.0001 with global gradient norm at most one. Assess the resulting endpoint without checkpoint selection.

The second candidate starts at the same learned intrinsic reference. A count-conditioned affine attention over valid ordered neighbors absorbs both hand-selected spatial order statistics. A dense three-input compatibility map absorbs the separate masked heads for joint distance, neighborhood discrepancy and template response, with initially zero cross-channel connections. Learn the four range scales, the physical component of absolute template response and the verifier scale. Train on the same 48 normal crop updates with the added proper Bernoulli score on each reference's measured agreement with the independently registered peer surface. Predeclare the same two absolute protection criteria for the single trained endpoint. Run a separate teacher-free normal initialization and gradient check with the same graph, real enrolled references and disjoint scale estimation. Its normal-only objective includes predicting the independent peer's best-reference physical discrepancy. Its performance is a separate question.

In the pooled model the same A/T/G relation query produces all seven adjustments to the inference readout. Three act on absolute appearance, absolute geometry and spatially pooled template evidence. Four act on the regional representatives. The original regional query rows initialize the latter four. Neutral rows initialize the first three. The old six-element support gain and offset tables are removed.

## Model and training

[Deployed architecture diagram (PDF)](figures/architecture.pdf)

For each query, measure independent marginal distances with separate appearance and geometry reference coordinates. Match the joint embedding to four distinct normal references. The physical encoder receives raw metric neighborhoods, and the inherited geometry embedding also receives native point features. Counts, spread and thickness of raw occupied cells are directly available to template compatibility independently of the semantic prediction. The enhancement receives only the point observation interface. The external frozen host computes its own logits internally. No second host feature map, prior detector prediction or historical activation enters inference.

Let $u_m$ be learned reference utility, $b_m$ its level coordinate, and $P=I-\mathbf1\mathbf1^T/4$. The response vector is $s=\bar b\mathbf1+Pu$. The physical coefficients in $b$ can learn without introducing a free template-independent offset into $Pu$. The inherited contextual routing weights pool $s$. A shared three-coordinate map then evaluates joint distance, neighborhood discrepancy and the pooled verifier response. Learned edges pool this compatibility over metric neighbors. Given $n$ valid spatial returns, the learned rank operator computes $\sum_{k=1}^{n} w_{nk}x_{(k)}$ with $\sum_k w_{nk}=1$. It can express the original order statistics at initialization and receives gradients in the deployed score.

For each of the three point evidence coordinates $v=(A,G,H)$, let $z$ be the shared post-retrieval representation. The first three rows of a seven-output linear query produce the per-point gains $g_i=g_0\odot(1+\tanh(W_{1:3}z_i+b_{1:3}))$. The affine contributions sum to a preliminary score $t_i$. The last four rows adjust the gates on four regional observations $r_{ik}$, giving $S_i=t_i+\frac14\sum_k\tanh(e_{ik}+(Wz_i+b)_{k+3})(r_{ik}-t_i)$. Every point returns its original native logits, class and slot.

The migrated pooled fit used 48 updates, 12,288 sampled normal centers and 4,602 registered pairs. Of 216 parameter tensors, 193 changed numerically. To test deployed contributions we restored one group at a time to its own starting state and scored complete normal scans 219, 249, 279 and 309. This conditional intervention measures dependence in the learned model. It does not assign AP to individual groups.

| Restored group | Changed scores / 486,280 | Maximum absolute change |
| --- | ---: | ---: |
| Appearance | 486,277 | 0.27339 |
| Geometry | 431,962 | 0.98125 |
| Template coordinates and projections | 44,602 | 0.00081 |
| Joint representation and interaction | 481,187 | 0.98229 |
| Per-template compatibility | 245,603 | 0.00099 |
| Spatial aggregation | 486,269 | 0.00162 |
| Remaining evidence readout | 485,799 | 0.00014 |

The initial pooled checkpoint matched all 486,280 eligible scores and all ordered identities on these four scans. The external historical detector is used only for optional training targets and initialization. The independent initializer enrolls 512 real normal returns from eight enrollment frames, fits scale on eight disjoint scale frames and initializes both marginal banks, joint coordinates, class profiles and physical profiles. Its separate eight-update fit used 614 registered normal pairs and changed 146 parameter tensors. This verifies the executable independence of the recipe. Its Dev-192 performance has not been measured.

## Fixed operations and inherited structure

The model retains separate marginal metrics, deterministic four-nearest selection, two metric neighborhood radii, scan quantiles, bounded support transforms, physical grid measurements and same-host-class connected components at 0.3 m. Regional statistics are fixed observations. Their contribution and point evidence gains are learned. The migrated fit retains the earlier embedding, normal banks and calibration as initialization. The normal-only startup uses no SERVE weights. Independent initialization, cross-host transfer and migrated performance are three distinct claims.

## Reproduction

```bash
r=assets/runs
python train.py train "$r/pooled-field" --objective pooled --steps 48
python train.py train "$r/normal-field" --objective normal-field --steps 8
python tests/joint_contributions.py "$r/pooled-field" "$r/pooled-field/role-contributions.json"
python prepare.py evaluate "$r/pooled-field-dev" --checkpoint "$r/pooled-field/model.pt" --parent "$r/intrinsic-migrated-dev"
python tests/joint_benchmark.py "$r/pooled-field-dev"
```

## Single retrieval and registered explanation training

Before scoring this candidate, keep the same starting checkpoint, seed, 48 crops and preservation criteria. Compute ordered reference IDs and their differentiable distances together, and pass this same evidence to the template verifier. Use the same stable nearest-reference operation for all three roles. Train the deployed scalar against the same-observation reference only. Independent repeat scans supervise which of the retrieved explanations predicts the physical patch. A teacher's absolute score on a different scan can also change with sampling density and scene normalization. The paired score target in the first two fits transfers that variation to the center without identifying its cause. The revised objective uses relative physical agreement on the peer. It removes the rolling-pair appearance objective, the rolling-pair geometry objective and direct cross-scan scalar regression in this fit. This architecture and supervision comparison keeps learning rates and exposure fixed.

## Development measurements

The scale-migration baseline reached 48.25552% AP, 133 / 160 / 219 scan-instances at the three budgets, and exchanged one of the historical model's original strict instances for another. The pooled field trained with both same-scan and cross-scan score targets reached **48.65439% AP**, 98.81534% AUROC and 5.59474% FPR95. Its strict / middle / wide counts were 3,739 / 129, 5,446 / 160 and 7,304 / 218. At the strict budget six instances previously hit by the intrinsic reference were lost and one was gained. Its AP change against the intrinsic reference was +0.34851 pp [−0.73058, +0.96266] and its strict point recall change was −0.37870 pp [−1.53369, +0.75106]. At the sequence-201 q99 it produced 110,954 normal alarms and 6,942 anomaly hits on Dev. The earlier intrinsic reference had 108,648 alarms and 6,842 hits. Both candidates missed the prespecified protection test. The fitted calibration/Dev evaluations took 526.4 and 511.5 seconds respectively. Full reports and the two-reference comparisons are local to their run directories. These are studies on the repeatedly used development set.

## Retrieval stability on normal observations

The explanation fit changed the membership of the four-reference set on 447,102 of 486,280 normal probe returns (92%). On each of the four scans, absolute score drift averaged 0.31–0.59 within its original top 1%. Resetting the interaction group alone changed individual scores by order one. The intrinsic source has zero joint residual projection, but learned residuals are added ahead of a fixed standardization (minimum source scale 0.00497) and metric transform. That parameterization amplifies a small change before selection.

For the next architecture, express the joint residual directly in reference-bank distance coordinates after that transform, sharing the coordinates between the learned residual, retrieval, and observation supplied to compatibility. A zero residual still reproduces the starting checkpoint. During optional teacher-based migration, also predict the teacher's pairwise inclusion probabilities for each selected reference against its nearest outside competitor. Set the local temperature to the observed teacher gap between fourth and fifth, with a numerical floor. Fit on the same 48 draws from the same intrinsic source and keep the explanation supervision. No change in learning rate, eligibility, score threshold or acceptance criterion. Before considering another labeled evaluation, test whether membership changes and upper-tail normal drift both decline on the same four normal scans.

The independent explanation endpoint reached **49.67240% AP**, 98.84150% AUROC and 5.41696% FPR95. Its 0.01%, 0.1% and 1% point/instance counts were 3,752/126, 5,597/160 and 7,295/212. Relative to historical deployment its strict set lost ten identities and gained three. Relative to the intrinsic reference it lost ten and gained two. The paired AP changes were +1.67091 pp [−0.03778, +2.88911] and +1.36653 pp [−0.25080, +2.54917], respectively. The lower bounds for strict recall were −1.63866 and −2.01124 pp. At its normal-calibrated q99 the endpoint produced 137,886 Dev normal alarms and 7,130 anomaly hits. The 500.4-second evaluation failed the predefined instance and strict-recall preservation criteria. AP and FPR95 alone conceal this tradeoff.
