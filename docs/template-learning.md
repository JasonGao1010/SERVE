# R3 · Learning normal reference templates

**Retain the 8,192-update two-query verifier for R4 development, with its fixed-key fine-tune as the mechanism control and full additive as the permanent performance reference.** It reached 49.9835 and 49.8795 AP and hit 121 and 120 scan-instances at the strict ceiling. Native descriptor structure helped relearn erased identities in both seeds. Its incremental benefit disappeared when R2 already supplied identity-specific keys.

## Question and controls

Can learning reference representations improve how a verifier uses semantic and physical observations beyond the relationships already learned by R2? The comparison keeps the original retrieval identities and absolute distances. Original SERVE (45.6691 AP), full additive (48.2351), E+C (48.1291), both R1 marginal cores (48.4633 and 48.3061) and both R2 joint verifiers (49.7429 and 49.4744) remain the controls. Full additive is the permanent performance reference.

The frozen host supplies separate A and G evidence, a joint metric shortlist of four distinct normal identities, four absolute distances, and normal feature prediction error E. For each candidate identity, the verifier compares a context query with its key and embeds its individual distance. It combines attention-weighted support with mean unnormalized support. The R2 readout integrates this surprise with D and E, followed by same-class spatial aggregation and addition of A and G. Every R3 model starts with its seed-matched R2 detector. Updating the template keys changes how the same candidate is interpreted across observations. It does not move the original retrieval bank.

| Variant | What can learn |
| --- | --- |
| Fixed keys | Continue training the verifier and readout with the inherited per-identity key values fixed. |
| Direct tokens | Update the inherited 512 × 64 key table, verifier and readout together. |
| Token only | Update the same key table with the R2 verifier and readout held fixed. |
| Frozen descriptors | Add a shared two-layer residual projection of fixed native descriptors to the inherited keys. Train the projection, verifier and readout. |
| Native tokens | Also learn the input descriptors of the residual projection. |
| Stable codes | Initialize the same learnable input table with a fixed permutation of native descriptor rows. |
| Two queries | Extend native tokens with separate semantic-neighborhood and physical-neighborhood queries. Each changes the four rank logits before its own softmax. Average their weights. |
| Supervised matching | Also predict the nearest retrieved identity among the four from the two context queries. Only this auxiliary prediction hides distances and candidate positions. |

The residual projection and extra query projections start at zero output. Both code conditions inherit R2's effective per-identity keys, including any native structure in them. The comparison identifies the incremental value of native geometry for learning a correction. It cannot establish whether native descriptors were necessary to train R2. Separate semantic and physical softmaxes permit different preferences within the candidate set. They share the original joint shortlist. A and G keep their original independent matching paths.

## Normal learning and development protocol

R3 reuses the 574 rich shards. All models learn from the 1,290,240 fixed normal queries on 315 STU 206 scans and use the other 143,360 queries on 35 scans for diagnostics. The loss inherits R2's observed spatial correction target. Stage-one fits use 8,192 AdamW updates of 1,024 sampled queries, equivalent to 6.50 passes. Learning rates are 0.0003 for tokens and the readout and 0.0001 for the rest of the verifier, with weight decay 0.0001. Seeds 206 and 207 start from their respective joint R2 checkpoints. For each first-stage candidate, the full probe local output is checked elementwise against its parent before the first update.

The extended comparison starts both arms from the same trained two-query checkpoint. One arm retains the spatial objective. The other adds 0.002 times the nearest-identity cross-entropy. The auxiliary task uses the frozen metric's rank on real normal observations. A shared key function scores each candidate without receiving its index, rank or distance. At uniform predictions its loss contribution is about 0.00277, comparable with held-out spatial MSE. Distances remain available to the detector. Performance on this auxiliary task can distinguish a failure to learn contextual matching from a mismatch between that objective and unknown detection.

All anomaly comparisons use the same 192 scans, 14 sequences, 18,904,679 eligible returns and 8,450 positives. Known-class errors stay in the inlier population. The calibration sample uses the same 32 STU 201 strata. Donor comparisons preserve recipient range, predicted class, distances and the other evidence branches. Donor raw surprise is matched to the recipient normal score distribution before the nonlinear readout. Paired intervals resample the 14 sequences 1,000 times. These are per-contrast intervals on a repeatedly inspected development population. They do not adjust for selection across architectures.

The extended comparison uses 16,384 further updates per arm (13.00 passes), a fresh matched minibatch stream (seed 1206 or 1207), a reset AdamW state, and half the initial learning rates. The two arms have identical parameter counts and observation exposure. The direct-token control also receives separate matched fits with fixed keys and with only keys trainable. These comparisons distinguish a change in the normal objective from additional training, and representation learning from fine-tuning the inherited verifier.

A second native/code comparison removes all inherited identity-specific key values. Both arms start from the common R2 mean key at every row. The query, pair verifier and readout still inherit the seed-matched R2 weights. The same zero-output residual projection receives native or permuted learnable inputs. Both arms record the digest of all initial held-out local predictions. During 24,576 joint updates the spatial objective is supplemented by normal-only transfer of the corresponding R2 raw surprise in its inherited calibration-width units. The smooth-L1 transfer coefficient starts at 0.01, decreases linearly to zero over the first three quarters of training and stays zero for the final quarter. This gives both representations a way to recover known behavior without embedding the old identity-specific key table. The primary comparison within this pair holds the transfer schedule fixed.

## Dev-192 comparison

Each cell gives seed 206 / 207 when two fits exist. The final columns use a ceiling of 1,889 inlier alarms. The ledger records exact metrics and checkpoint identities.

| Architecture | AP (%) | AUROC (%) | FPR95 (%) | Detected / 8,450 | Instances / 273 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original SERVE | 45.6691 | 98.8034 | 5.3612 | 3556 | 105 |
| Full additive | 48.2351 | 98.8069 | 5.3561 | 3783 | 117 |
| E+C | 48.1291 | 98.8099 | 5.3119 | 3769 | 117 |
| R1 marginal | 48.4633 / 48.3061 | 98.8075 / 98.8040 | 5.2800 / 5.3084 | 3848 / 3834 | 117 / 118 |
| R2 joint | 49.7429 / 49.4744 | 98.8074 / 98.8053 | 5.2658 / 5.3062 | 3862 / 3836 | 118 / 119 |
| Fixed keys | 49.9072 / 49.8461 | 98.8086 / 98.8091 | 5.2722 / 5.2506 | 3871 / 3875 | 121 / 120 |
| Direct tokens | 49.9511 / 49.7854 | 98.8079 / 98.8062 | 5.2737 / 5.2793 | 3872 / 3874 | 119 / 120 |
| Token only | 49.7417 / 49.4359 | 98.8068 / 98.8051 | 5.2686 / 5.3063 | 3863 / 3839 | 118 / 119 |
| Frozen descriptors | 49.9140 / 49.8561 | 98.8081 / 98.8085 | 5.2746 / 5.2819 | 3867 / 3874 | 121 / 119 |
| Native tokens | 49.8852 / 49.8320 | 98.8077 / 98.8083 | 5.2738 / 5.2825 | 3869 / 3869 | 119 / 119 |
| Stable codes | 49.9437 / 49.7988 | 98.8080 / 98.8067 | 5.2740 / 5.2787 | 3878 / 3872 | 121 / 120 |
| Two queries | 49.9835 / 49.8795 | 98.8083 / 98.8087 | 5.2751 / 5.2807 | 3878 / 3863 | 121 / 120 |
| Two queries, extended | 50.0138 / 49.6135 | 98.8064 / 98.8149 | 5.3230 / 5.2433 | 3883 / 3873 | 121 / 120 |
| Supervised matching, extended | 49.9267 / 49.6869 | 98.8067 / 98.8242 | 5.3162 / 5.1578 | 3867 / 3880 | 118 / 120 |
| Mean-key reset, native | 47.8513 / 48.3708 | 98.7964 / 98.7958 | 5.3164 / 5.3161 | 3787 / 3746 | 117 / 114 |
| Mean-key reset, stable code | 45.4542 / 46.3937 | 98.8028 / 98.8002 | 5.2762 / 5.2139 | 3601 / 3652 | 109 / 109 |

## What the initial comparisons identify

Native-token AP minus frozen-input AP was −0.029 and −0.024 points. The paired 95% intervals were [−0.097, +0.059] and [−0.047, −0.006]. Native minus stable-code AP changed sign across seeds (−0.058 and +0.033), with both intervals crossing zero. The residual projection can learn with frozen inputs. Updating those inputs did not establish better anomaly discrimination. Effective key rank remained between 20.32 and 20.63 after these fits, and all 512 IDs occurred in training. The least frequent identity occurred in 83 of the 5,160,960 training shortlist positions. Nonzero token gradients, parameter displacement and preserved rank distinguish this outcome from a disconnected gradient or complete key collapse.

The two-query fits gained 0.241 and 0.405 AP over their R2 parents (paired intervals [+0.056, +0.613] and [+0.206, +0.744]). Their advantage over jointly learned native tokens with the original attention was smaller, +0.098 [+0.009, +0.285] and +0.047 [−0.011, +0.102]. At the 0.1% ceiling they covered 159 instances in both seeds, versus 160 for both parents. More optimization of a new architecture and the specific contribution of the extra queries are distinct comparisons.

For the **native-token** fits, genuine minus donor context was +3.64 and +3.81 AP (paired intervals [+1.54, +7.65] and [+1.95, +7.48]). At the strict ceiling the genuine fits gained 334/350 points and lost 111/99, gaining 12/13 scan-instances and losing 2/1. Genuine minus donor identity was +2.03 and +2.44 AP ([+0.77, +4.36] and [+1.18, +5.10]). The strict identity exchanges were 241/279 gained points and 99/93 lost, with seven gained instances in each seed and three/two lost. The detector uses the correct context and reference relationships even when the residual-token representation itself yields no reproducible advantage over stable codes.

A paired difference of differences directly tests whether token learning strengthens these relationships. For each resampled sequence population, subtract each model's donor AP from its genuine AP, then compare those effects between the native-token and frozen-descriptor fits. Learning the inputs changed the context effect by −0.024 [−0.120, +0.043] and −0.028 [−0.054, −0.009] AP. It changed the reference identity effect by −0.010 [−0.065, +0.070] and −0.013 [−0.032, +0.025]. All strict-recall interaction intervals included zero. The correct relationships matter, but learning the input coordinates did not measurably strengthen them.

For the retained two-query fits, genuine context contributed +3.70/+3.84 AP and 218/239 net strict hits over compatible donors, with 12 additional scan-instances in each seed. Genuine reference identities contributed +2.02/+2.45 AP, 145/174 net hits and five/six instances. Comparing these effects against the single-query native-token models gave intervals spanning zero for both interventions and both seeds. The extra queries preserve the useful relationships. Evidence that they increase reliance on complementary information is weaker.

## Architecture and resource costs

The deployed host performs paired-view appearance, geometry and joint reference searches per return. Training reuses the cached outputs. All four shortlisted joint distances, A/G/D, the E predictor, inherited normal scales and spatial median remain live. The R2 removal of the original C network and L carries forward. R3 learns verification keys indexed by retrieved identity. At deployment their normal-only projection is evaluated once at load, giving a 512 × 64 table. Direct lookup removes the per-batch descriptor MLP evaluation. The same precomputation is possible in principle for a fixed R2 key function. No measured gain is attributed to removing a host search.

The joint R2 core has 38,151 parameters. Direct training uses 58,503, of which 32,768 are key coordinates. The fixed-key and token-only counterparts update 25,735 and 32,768 parameters respectively. Native and stable-code residual fits update 103,687, frozen descriptors update 38,151, and two-query fits update 106,887. Materializing the learned keys removes the descriptor inputs and projection from per-scan scoring. The two-query scorer retains the two observation-dependent queries. A table saved as a buffer still represents learned state.

R3 performed 22 comparative fits and one 256-step implementation probe. In total it used 278,784 updates, 285,474,816 normal sample draws, 792.54 seconds in training including diagnostics and 52.59 seconds of fit preparation. The largest fit allocated 487,973,376 CUDA bytes. The 20,248,049,885-byte rich cache was reused in place.

## Initialization, joint learning and matching

After resetting every key to the same vector, each native/code pair had byte-identical initial probe predictions. Native minus code AP reached +2.397 [+1.132, +4.237] and +1.977 [+0.456, +3.956]. The respective net strict gains were 186/94 anomaly returns and eight/five scan-instances. Native initialization also produced lower probe MSE (0.00255/0.00257 versus 0.00277/0.00278) and lower normalized teacher error in both seeds. Effective key ranks recovered to 4.68/4.94 and 5.05/5.64 for native and code, well below the inherited keys' ranks near 20. These results establish value for native coordinates under matched, finite-budget relearning of an R2-derived target. That target inherits the original descriptor geometry. They leave arbitrary codes' attainable performance with another training procedure open. Both reset-native fits lost AP relative to their R2 parents.

Direct token learning with a frozen verifier and readout produced almost the original detection. Joint updates did better than isolated token updates by +0.209 and +0.350 AP. However, direct joint minus fixed-key fine-tuning was +0.044 [−0.043, +0.119] and −0.061 [−0.168, −0.013]. Fine-tuning the verifier and readout explains much of the improvement. The 8,192-update two-query model exceeded the fixed-key fine-tune by +0.076 and +0.033 AP, with both intervals including zero. It is a compact inference candidate with trainable matching. There is no established detection advantage attributable to moving the key coordinates alone.

Supervising the nearest normal identity raised held-out four-way accuracy to 38.64% and 38.00%, against 24.08% and 24.00% for the equal-budget spatial continuations. Its AP changes were −0.087 [−0.452, +0.455] and +0.073 [−0.055, +0.265]. Increasing training duration on the spatial objective alone changed AP by +0.030 and −0.266. The higher normal ranking accuracy did not identify a better detector. These results support preserving independent absolute support and the inherited shortlist for the R4 starting point. All-bank learned retrieval and replacement of E remain open.

## Alarms and calibration for the retained fit

| Empirical inlier ceiling | Returns detected, 206 / 207 | Instances hit, 206 / 207 | New / lost points vs additive, by seed | New / lost instances vs additive, by seed |
| --- | ---: | ---: | --- | --- |
| 0.01% | 3,878 / 3,863 | 121 / 120 | 185 / 90 and 162 / 82 | 5 / 1 and 3 / 0 |
| 0.1% | 5,415 / 5,411 | 159 / 159 | 68 / 57 and 64 / 57 | 3 / 2 and 2 / 1 |
| 1% | 7,476 / 7,464 | 220 / 220 | 37 / 24 and 33 / 32 | 0 / 1 in both |

At 1,889 false alarms the two fits gained 95 and 80 points over additive. The paired strict-recall intervals were [−0.49, +5.29] and [−0.70, +4.56] percentage points. The shared newly hit instances were 125/161/1, 140/284/1 and 150/266/2, already recovered by R2. Compared with their seed-matched R2 parents, the retained fits gained 36/42 points and lost 20/15, gaining three/one instances without losing any at the strict ceiling. At 1% both missed a scan-instance recovered by additive.

At the strict ceiling the A-only, G-only, both and neither cohorts contributed 1,150 / 26 / 2,702 / 0 hits for seed 206 and 1,165 / 26 / 2,672 / 0 for seed 207. Additive had 1,150 / 24 / 2,609 / 0. Most extra recovery came from returns already high in both evidence channels. High-confidence hits were 215/214 versus 206. Simultaneous legacy mismatch hits were 2,391/2,393 versus 2,404. These cohorts overlap and answer different questions.

On 2,304,711 eligible sampled 201 returns, the higher q99 cutoffs were 3.33868 and 3.31891. Strict exceedance was 0.999995% for both. Opposite-stratum FPRs were 0.626%/1.365% and 0.651%/1.358%. Transferring the cutoffs to Dev-192 gave 98,378/100,642 false alarms and 6,974/6,980 true detections. Additive gave 99,112 and 6,993. Strict-budget improvements do not guarantee gains at the deployment cutoff. Independent ID-Wrong FPR remains unavailable under the inherited backbone's normal exposure.

## Deployment verification and stopping decision

On all 143,360 held-out normal queries, the retained seed-206/207 models picked the same highest-weight shortlisted identity as their own R2 parents on 91.37%/88.69% of queries. Mean total variation in the four weights was 0.031/0.038. The effective number of identities under the aggregate attention mass was 292/284 of 512. The supervised continuations changed the highest-weight identity more often, agreeing on 71.75%/72.20%. Their 38.64%/38.00% nearest-identity accuracy fell to 35.47%/34.69% with compatible donor context. A normal training-frequency lookup alone reached 36.99%. Context contributes information beyond a strong identity-frequency shortcut, with only a modest increment over that baseline and no consistent gain in unknown detection.

Eight live models, including both retained checkpoints, reproduced cached point scores and native semantic predictions elementwise on all 125,458, 116,605 and 103,283 observed returns of development scans 0, 96 and 191. The single-scan prediction entry point also reproduced all 131,072 slots of scan 0 for each model. The retained live core has 28,935 network parameters and 32,912 buffer entries, including 32,768 learned key coordinates. R2 has 38,151 parameters and 65,680 buffer entries. On the same three prevoxelized scans, warmed median prediction times in seconds were 1.957/1.541/1.764 for retained seed 206, 1.850/1.673/1.723 for seed 207 and 1.850/1.566/1.727 for R2 seed 206. Two timed calls per model and scan do not establish a speed advantage. The live verification process peaked at 1,725,425,152 CUDA bytes and 2,917,308 KiB RSS.

The five completed Dev-192 evaluations took 279, 256, 326, 329 and 461 seconds respectively. Peak evaluation RSS was 5,313,804 KiB. The final relationship comparison reran after an interrupted evaluation; its sampled calibration maps were byte-identical, and the repeated genuine and native-donor results matched the earlier metrics and all alarm ceilings. Full metrics, cohort counts, point/instance exchanges and paired sequence intervals are in the result files named in the ledger. The live evidence is in `assets/runs/r3-relationships/live.json`. Reproduce the retained checks with `python train.py template-check assets/runs/anchor-192 assets/runs/normal-192 assets/runs/r2-observations NEW.json assets/runs/r3-matching-206 assets/runs/r3-matching-207`.

Stop at the retained 8,192-update checkpoints. They preserve contextual and absolute evidence, improve AP over both R2 parents and avoid the extra training and seed instability of the extensions. The equally trained fixed-key control is close enough that a distinct practical benefit from template motion remains unresolved. The present results justify carrying the two-query architecture and that control together into a separately authorized R4 comparison. No new host, sensor, reserved frames or hidden test entered R3.
