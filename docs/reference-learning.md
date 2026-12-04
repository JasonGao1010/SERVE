# R2 · Learning contextual support for individual references

R2 retains the shape-free four-reference verifier jointly optimized with the marginal readout as the **learned architecture contender**. The two fits reached 49.7429% and 49.4744% AP and recovered 3,862 and 3,836 unknown returns at 1,889 false alarms. Full additive reached 48.2351% and 3,783. The paired sequence intervals for joint minus additive AP were [−0.10, +4.30] and [−0.10, +3.76]. These repeated point estimates support architectural progress and leave the overall performance advantage uncertain. All 17 fits used normal data. Evaluation used only the fixed 192 development scans.

## Observations and leakage

The frozen host computes semantic ambiguity and paired-view appearance radii before A. G uses independent geometry matching and a cross-scale residual. D uses the absolute distance to the closest joint reference in a whitened space. The joint descriptor concatenates unit appearance, unit geometry and the difference between the two learned scene projections. E compares the normalized center appearance and geometry with a linear prediction from neighboring semantic probabilities. C asks how the probability of the four retrieved identities changes between range alone and range plus semantic context. L compares local paired-view shape identities with reference-conditioned normal co-occurrence and consumes the C network's weights over those identities. Retaining L would therefore retain part of the original C computation.

The R2 cache stores separate center features, four individual IDs and distances, exact range, and semantic context at 0.75 m and 2.25 m. The checkpoint stores each reference descriptor once. Raw physical context at the same scales contains first and second moments of height and remission. Each occupied face neighbor has equal weight. Semantic context excludes the query cell when pooling, but the backbone receptive field can include center information. The raw physical moments exclude the entire center cell before aggregation. The center features remain available for subsequent objectives. The first C learners use them only through the frozen retrieval event. A/G/D preserve absolute evidence when all four references fit poorly.

Each shard checks the legacy producer, checkpoint, scan and original return identities. New evidence records its producer and source revision independently of fitted-model and evaluation revisions. The exporter replays E's continuous error and C's raw surprise against the legacy cache. Development uses archived IDs and exact eligible slots. Normal fitting uses the same 4,096 selected slots per scan as R1. All operations use the upstream numeric precision for evidence storage. The learned projections and gradients use FP32 as in the retained conditional head.

## Initial contrasts

The four-reference matcher learns the teacher's **raw** conditional surprise from real normal queries. A contextual query interacts with a nonlinear embedding of each individual reference and its distance. The readout sees learned attention pooling, mean support and the context query. The teacher runs during evidence construction and supplies the fitting target. The scorer only needs the learned matcher, frozen retrieval and context. The blind control replaces each descriptor with a fixed descriptor for its rank. This preserves the four distances, network size, optimizer, minibatch stream and physical and semantic context. A second fit masks physical observations to distinguish their incremental value. Recovering the teacher's score establishes transfer only. Compare unknown detections with fixed-calibration-scale donor interventions and separate blind fits.

The conditional-bank model predicts a distribution over every original reference before seeing the selected IDs. Each reference descriptor supplies a learnable key and the neighborhood supplies a query. The model inherits the retained semantic logits, then learns a zero-initialized descriptor-conditioned correction. Its target is the four observed normal identities with equal weight. The center, its distances and retrieved IDs cannot select the categorical logits. The IDs enter the loss and the final event probability. A semantic-only fit isolates the contribution of raw physical neighbors. Improvement of normal identity likelihood alone cannot demonstrate improved unknown detection. Prior exposure of the inherited conditional network limits the independence of the normal probe.

For the first replacement, the surrounding readout is D+E+C with native A/G and spatial corroboration. Shape is absent. Each candidate and each intervention uses its own normal-only empirical map to the sampled 201 distribution of retained C. The context intervention permutes both neighborhood sources within scan, predicted class and range band, preserving exact recipient range, distances, IDs and center. The descriptor intervention replaces the identity relationship while holding those distances and context fixed. Both can produce unusual combinations. Interpret them with separately fitted controls. AP and strict recall uncertainty condition on the exposed 14 sequences. Archive-level certainty about different hosts or sensors is unavailable.

## Joint optimization and direct cross-modal support

The staged and joint fits start with the same normal-trained four-reference matcher and the same retained R1 marginal readout. The shape branch is omitted. A signed normal target adds the archived point's spatial correction to its local D+E+C evidence. The spatial correction subtracts A/G and the original point-level D+max(E,C,L) from the archived final score. It measures observed normal corroboration under the historical detector. C enters through the learner's continuous output and the inherited normal scale. The staged fit updates the three effective readout branches. The joint fit also updates the verifier at a lower learning rate through those same three branches and the same objective. Neither uses the legacy C or shape score at inference. The objective can reward attenuation on ordinary surfaces and has no direct unknown labels.

A separate E replacement asks a different question. Given neighborhood observations, does knowing the opposite **center modality** assign more probability to normal templates that explain the target modality? The original whitened bank is transformed back into its published feature coordinates. Each observed appearance and geometry vector is scored against the 512 original reference descriptors in its own subspace. Two query projections predict separate mixture weights from context and the opposite modality. The target's absolute squared distance to each reference supplies a fixed-bandwidth kernel. The normal loss is the average negative log mixture density up to a constant. Each bandwidth is the median fourth-neighbor squared distance on every sixteenth training row. The two modalities can be supported by different templates. No retrieved descriptor is used to reconstruct the observation that selected it.

The independent fit masks the opposite modality with the same parameter count and stream. The cross-source donor intervention changes only the complementary input to the mixture weights. It preserves both actual target features, their distances to all normal templates, the recipient neighborhood and native spatial support. The context donor holds both target features and opposite-modality conditioning fixed. The result replaces E at the same sampled-normal scale. D and original C remain active in this experiment. A lower normal density loss or larger sensitivity to the opposite modality indicates predictive information. Practical evidence requires the full detection contrasts.

## Seed 206 results for contextual reference support

All comparisons below use all 18,904,679 eligible Dev-192 returns and 1,889 strict-budget false alarms. The four-reference student and both matched controls have 36,739 parameters. Each saw 33,554,432 fitting draws (26.01 passes). On the 35 normal probe scans, the genuine fit's raw C MSE fell to 0.01786. The blind fit reached 0.25375 and the semantic-only fit 0.01862. On the first 4,096 probe queries, permuting reference IDs changed the genuine model's raw output by 1.155 on average. The corresponding changes for semantic context, raw physical moments and four distances were 1.102, 0.013 and 0.007. These are sensitivity diagnostics under adjacent-row perturbations. The full evaluation uses compatible same-scan donors.

| C mechanism | AP % | Strict unknown returns | Scan-instances |
| --- | ---: | ---: | ---: |
| Retained E+C | 48.1291 | 3,769 | 117 |
| Full additive | 48.2351 | 3,783 | 117 |
| R1 marginal | 48.4633 | 3,848 | 117 |
| Four-reference transfer | 48.4447 | 3,753 | 118 |
| Rank-only blind transfer | 48.3048 | 3,682 | 116 |
| Semantic context only | 48.1425 | 3,711 | 113 |
| Compatible context donor | 45.3238 | 3,529 | 105 |
| Compatible reference donor | 47.1094 | 3,588 | 117 |
| Inherited bank, semantic and physical neighborhoods | 46.5485 | 3,560 | 112 |
| Inherited bank, semantic neighborhood only | 44.4259 | 3,139 | 103 |

At matched normal C scales, preserving the four-reference student's actual context improved AP over donor context by 3.12 points (paired 95% interval +1.31 to +6.66). At the strict ceiling the student gained 339 unknown points and lost 115 relative to donors. Genuine reference identity alignment improved AP over the reference-donor intervention by 1.34 points (+0.45 to +3.14). Removing the relationship during training gave a much stronger control. Genuine minus blind AP was +0.14 (−1.91 to +1.82), with +71 strict-budget points but a paired strict recall interval of −2.00 to +2.52 percentage points. This distinguishes same-model sensitivity from the incremental detection value of informative identities. Compared with full additive, the student gained 63 unknown points and lost 93, while covering one more scan-instance. The four-reference student no longer needs the original 512-way C head at inference.

For the inherited categorical verifier, the initial raw C probe MSE was below 2e−17. Normal identity NLL fell from 3.808 to 3.208 with both neighborhood sources and to 3.369 with semantic context alone. Physical context increased AP by 2.12 points (+0.18 to +4.22) over the matched semantic fit. Both categorical fits lost AP relative to retained E+C in point estimate. The full model was 1.69 points below additive (−2.74 to −0.11). Normal identity likelihood identified useful physical information within this fitted family while moving the verifier away from effective retained behavior.

The rich cache consists of 350 normal fitting shards, 32 sampled normal calibration shards and 192 development shards (20,248,049,885 bytes in files). First-to-last publication spanned 476.4 seconds. On all 143,360 normal probe rows, the closest rich distance agreed with the historical scalar within the original replay tolerance (maximum absolute difference 1.20e−6). The compatible donor changed the reference quartet on 142,639 probe rows and the semantic context on 141,289. All 574 shards passed the upstream continuous E and C replay checks. The archive stores full-precision measurements and shares descriptors across candidates.

## What a reference descriptor contributes

The event-transfer comparison teaches one scalar for the four retrieved IDs together. A student could reproduce typical event scores without learning what individual descriptors mean. A further student receives the full conditional distribution on **all** bank identities from the frozen normal teacher. A shared context query and a nonlinear descriptor key predict the logits. KL divergence on normal fitting queries supplies the sole training loss. At inference the student uses its own predicted distribution and the normal range prior. The original conditional classifier is absent. Its four selected IDs define the scored event after prediction.

A matched fit assigns a fixed random bijection of the same descriptors to bank rows before fitting. It preserves all identities, target probabilities, center retrieval, parameter count and exposure. The learner can memorize the stable mapping. This tests whether the native geometry of descriptor space improves on having distinct and consistent names. It asks a different question from randomly changing the recipient's reference identities at inference. Both fits use 131,072 updates to give the arbitrary but learnable mapping time to converge.

The semantic and geometry center features in the cross-modal experiment share a frozen LiDAR encoder. Geometry uses spatial taps, normal angular supervision and a two-view correction. Good prediction from the opposite feature may therefore reflect shared observations or receptive fields. Raw height and remission moments offer a distinct physical input at the neighborhood level. These experiments concern different information relationships.


## Interpreting supervision and optimization

The seed-207 event-transfer student reached normal probe MSE 0.01798 and its blind control 0.25473, closely matching seed 206. The genuine models recovered 71 and 183 more strict-budget unknown points than their seed-matched blind fits. AP ordering reversed in seed 207. Compared with same-fit compatible context donors, genuine context retained a positive AP difference in both seeds. These results support transfer of an identity-sensitive contextual verifier. They leave the incremental AP value of genuine identities over a trained blind fit unresolved.

For seed 206, staged and joint readout fitting started with the identical local function (normal probe MSE 0.002399). Both received 8,388,608 normal draws. Staged and joint probe MSE finished at 0.002402 and 0.002417. Gradients reached the joint verifier. Joint minus staged AP was +0.89 points (paired interval −0.06 to +2.52). Compared with full additive, the joint model gained 174 and lost 95 strict-budget unknown points, gaining three scan-instances and losing two. It recovered 2,371 simultaneous-mismatch unknown returns compared with additive's 2,404. At this strict budget neither method reached any unknown point missed by both single branches at their much looser 1% ceilings. The apparent improvement therefore has a specific scope.

In the direct E replacement, cross-modal conditioning reduced held-out appearance and geometry energies from 2.214 and 3.184 to 2.052 and 2.795 versus the independent fit. It reduced strict detections from 3,509 to 3,342 and scan-instances from 112 to 96. Replacing only the conditioning center with a compatible donor recovered 3,419 points. The same-fit interventions and matched control provide no detection case for this density replacement. Cross and independent AP differed by −1.27 points (paired interval −6.76 to +2.12). The result concerns conditional mixture density in the fixed original feature space.

The first-seed semantic-only fits logged the pre-mask query rank in their optimization trace. The final actual masked-query effective ranks, independently recomputed on the same 4,096 probe observations, were 10.16 for event transfer and 14.06 for categorical fitting. Detector outputs and losses used the correct mask throughout. Subsequent fits measure the actual masked query.

The full-distribution students each received 134,217,728 normal draws (104.03 training passes). Both have 19,776 trainable parameters. With native descriptors, held-out teacher KL was 0.00340 and raw C MSE was 0.00168. With the fixed descriptor permutation they were 0.01721 and 0.00916. Native descriptors aligned better with the teacher at this budget. Detection AP was 48.1165% for native descriptors and 48.6941% for the permuted mapping. Permuted minus native AP had a paired interval of +0.06 to +1.77 points. The native model recovered 17 more strict-budget points, gained zero scan-instances and lost one against its permuted control. Their strict-recall difference remained uncertain. Genuine context improved native-model AP by 2.67 points over compatible donor context (+1.40 to +5.44). The compact student retained contextual verification with 16,192 fewer trainable parameters than the original C classifier. Native descriptor geometry has no demonstrated detection advantage over stable arbitrary identity codes in this test.

## Inference dependencies

The event and distribution students replace the original C network. The event student uses four descriptors and distances. The distribution student scores the full bank and gathers four IDs. For their standalone evaluations, a stored normal scale map transfers raw outputs to the historical C distribution. Fitting that map used original C on sampled 201. Live scoring only reads the map. On a new host, this calibration procedure would still require a source for the reference distribution. The categorical bank instead retains the original conditional function inside a jointly updated classifier. It removes parallel teacher execution but keeps that architectural dependency.

The jointly fitted event verifier uses its own continuous C and three learned readout branches for D, E and C. Its C threshold and width inherit the retained normal quantiles. It runs the frozen encoder, A/G branches, joint bank/retrieval, original E predictor and spatial median. It omits shape capture and L, the original conditional C computation, and any parallel teacher. The original checkpoint is loaded for compatibility with the host archive. The joint checkpoint contains all learned inference weights. The first-seed joint checkpoint reads its parent fit's small architecture metadata. Second-seed joint checkpoints also embed that metadata. Training used archived normal C and spatial targets. Score generation does not read those targets.

The cross-modal density learner replaces the E affine prediction and error calculation. It keeps original C and omits L. It also reads a normal map fitted against the original E distribution. Training avoided changing any bank descriptor or retrieval assignment. The fixed bank, two-view host and hand-specified neighborhood construction are still dependencies shared by the experiments. None establishes cross-host transfer or a fully learned enhancement.

## Complete practical comparison

Counts are ordered by empirical normal FPR ceiling (0.01%, 0.1%, 1%). Each recovery denominator is 8,450 unknown returns. Coverage counts the 273 labeled scan-instances with at least one eligible detected return. Coverage has no minimum object recall requirement.

| Group | Scorer | AP % | AUROC % | FPR95 % | Unknown returns | Scan-instances |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Fixed controls | original | 45.6691 | 98.8034 | 5.3612 | 3556/5380/7462 | 105/149/220 |
| Fixed controls | additive | 48.2351 | 98.8069 | 5.3561 | 3783/5404/7463 | 117/158/221 |
| Fixed controls | ec | 48.1291 | 98.8099 | 5.3119 | 3769/5406/7467 | 117/158/222 |
| Fixed controls | r1 | 48.4633 | 98.8075 | 5.2800 | 3848/5399/7465 | 117/157/220 |
| Fixed controls | R1 marginal seed 207 (archived) | 48.3061 | 98.8040 | 5.3084 | 3834/5380/7461 | 118/157/220 |
| Fixed controls | r1joint | 48.3046 | 98.7973 | 5.3865 | 3781/5382/7429 | 117/157/216 |
| Fixed controls | r1transfer | 48.1457 | 98.8077 | 5.4046 | 3753/5413/7468 | 116/156/221 |
| Event transfer | genuine | 48.4447 | 98.8010 | 5.3763 | 3753/5425/7460 | 118/159/221 |
| Event transfer | blind | 48.3048 | 98.7839 | 5.4785 | 3682/5478/7478 | 116/162/220 |
| Event transfer | semantic | 48.1425 | 98.8053 | 5.3367 | 3711/5405/7463 | 113/157/221 |
| Event transfer | donor | 45.3238 | 98.8038 | 5.3358 | 3529/5356/7447 | 105/150/219 |
| Event transfer | template_donor | 47.1094 | 98.8318 | 5.1368 | 3588/5383/7464 | 117/159/222 |
| Seed confirmation and readout fitting | repeat | 47.8180 | 98.7977 | 5.3771 | 3711/5439/7451 | 114/159/221 |
| Seed confirmation and readout fitting | blind-repeat | 48.7627 | 98.8088 | 5.3004 | 3528/5496/7500 | 111/159/220 |
| Seed confirmation and readout fitting | staged | 48.8509 | 98.8068 | 5.2588 | 3846/5426/7463 | 117/158/219 |
| Seed confirmation and readout fitting | joint | 49.7429 | 98.8074 | 5.2658 | 3862/5430/7474 | 118/160/220 |
| Seed confirmation and readout fitting | donor | 44.8153 | 98.8007 | 5.3591 | 3454/5349/7442 | 105/150/219 |
| Seed confirmation and readout fitting | template_donor | 46.6251 | 98.8273 | 5.1538 | 3560/5363/7459 | 110/157/222 |
| Observed identity | bank | 46.5485 | 98.8113 | 5.2917 | 3560/5396/7478 | 112/155/220 |
| Observed identity | bank-semantic | 44.4259 | 98.7987 | 5.3278 | 3139/5340/7461 | 103/152/221 |
| Observed identity | donor | 45.5778 | 98.8122 | 5.2744 | 3521/5387/7486 | 107/150/220 |
| Observed identity | template_donor | 46.1449 | 98.8206 | 5.2372 | 3581/5392/7491 | 109/153/220 |
| Joint and identity confirmation | joint-repeat | 49.4744 | 98.8053 | 5.3062 | 3836/5403/7461 | 119/160/218 |
| Joint and identity confirmation | staged-repeat | 48.1636 | 98.8054 | 5.2961 | 3786/5407/7461 | 116/156/218 |
| Joint and identity confirmation | bank-repeat | 46.7301 | 98.8091 | 5.3077 | 3557/5411/7467 | 112/156/220 |
| Joint and identity confirmation | bank-semantic-repeat | 43.5105 | 98.8029 | 5.3018 | 2979/5322/7481 | 96/153/221 |
| Joint and identity confirmation | donor | 45.9378 | 98.8010 | 5.2950 | 3606/5346/7446 | 107/151/218 |
| Joint and identity confirmation | template_donor | 47.1215 | 98.8126 | 5.2026 | 3675/5345/7463 | 112/155/219 |
| Cross-modal density | cross | 44.6005 | 98.7418 | 6.0941 | 3342/5290/7331 | 96/154/213 |
| Cross-modal density | independent | 45.8749 | 98.7628 | 5.8267 | 3509/4912/7390 | 112/145/217 |
| Cross-modal density | donor | 46.1611 | 98.7492 | 6.0713 | 3635/5342/7339 | 104/151/213 |
| Cross-modal density | cross_donor | 45.5345 | 98.7612 | 6.0165 | 3419/5413/7357 | 100/153/210 |
| Full distribution transfer | distribution | 48.1165 | 98.8110 | 5.3036 | 3748/5408/7471 | 117/159/222 |
| Full distribution transfer | distribution-permuted | 48.6941 | 98.8157 | 5.2825 | 3731/5435/7487 | 118/158/222 |
| Full distribution transfer | donor | 45.4451 | 98.8067 | 5.3147 | 3530/5380/7452 | 106/150/220 |
| Full distribution transfer | template_donor | 47.4529 | 98.8328 | 5.1172 | 3650/5394/7476 | 119/159/224 |

## Recovery and calibration

Strict-budget point and instance exchanges use full additive as the comparator. The four A/G groups at 1% use the two frozen branches’ separate 1% ceilings. The simultaneous-mismatch cohort contains 2,993 unknown points and the high-confidence cohort contains 1,911. Sampled 201 transfer lists the achieved FPR on the opposite temporal strata at a nominal 1%.

| Model | Strict new/lost points | Strict gained/lost scan-instances | Strict simultaneous / confident | Strict boundary alarms | False alarms (three ceilings) | Cutoff ties | 1% A only / G only / both / neither | Sampled 201 transfer % |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| genuine | 63/93 | 2/1 | 2367/205 | 1183 | 1889/18895/188962 | 1/6/1 | 2691/539/3828/402 | 0.631 / 1.352 |
| blind | 179/280 | 6/7 | 2234/198 | 1208 | 1889/18895/188959 | 1/3/10 | 2702/546/3828/402 | 0.625 / 1.352 |
| semantic | 46/118 | 1/5 | 2325/201 | 1135 | 1889/18896/188962 | 1/2/2 | 2692/540/3828/403 | 0.636 / 1.347 |
| repeat | 51/123 | 1/4 | 2349/207 | 1156 | 1889/18896/188961 | 1/1/2 | 2691/539/3828/393 | 0.627 / 1.352 |
| blind-repeat | 201/456 | 4/10 | 2187/177 | 1104 | 1889/18896/188962 | 1/2/1 | 2709/550/3828/413 | 0.622 / 1.357 |
| staged | 177/114 | 3/3 | 2341/207 | 1156 | 1888/18896/188962 | 3/1/1 | 2705/547/3828/383 | 0.640 / 1.358 |
| joint | 174/95 | 3/2 | 2371/212 | 1138 | 1889/18896/188961 | 1/4/4 | 2704/547/3828/395 | 0.634 / 1.361 |
| bank | 28/251 | 1/6 | 2234/204 | 1026 | 1889/18896/188962 | 1/1/1 | 2702/544/3828/404 | 0.715 / 1.309 |
| bank-semantic | 6/650 | 1/15 | 2042/160 | 730 | 1889/18896/188951 | 1/1/14 | 2692/540/3828/401 | 0.755 / 1.297 |
| joint-repeat | 156/103 | 3/1 | 2362/213 | 1125 | 1889/18896/188960 | 1/1/6 | 2703/548/3828/382 | 0.650 / 1.355 |
| staged-repeat | 153/150 | 3/4 | 2307/209 | 1110 | 1889/18896/188962 | 1/1/1 | 2703/548/3828/382 | 0.646 / 1.359 |
| bank-repeat | 0/226 | 0/5 | 2261/201 | 935 | 1889/18896/188962 | 1/1/4 | 2694/542/3828/403 | 0.642 / 1.346 |
| bank-semantic-repeat | 0/804 | 0/21 | 1929/150 | 664 | 1889/18893/188960 | 1/5/3 | 2702/544/3828/407 | 0.756 / 1.307 |
| cross | 145/586 | 3/24 | 2058/154 | 903 | 1889/18896/188962 | 7/1/1 | 2693/531/3828/279 | 0.617 / 1.389 |
| independent | 95/369 | 1/6 | 2256/172 | 897 | 1889/18895/188962 | 1/2/1 | 2695/532/3828/335 | 0.797 / 1.274 |
| distribution | 25/60 | 2/2 | 2392/205 | 1110 | 1887/18896/188956 | 3/2/7 | 2693/542/3828/408 | 0.630 / 1.353 |
| distribution-permuted | 29/81 | 2/1 | 2383/209 | 1035 | 1889/18893/188953 | 1/8/12 | 2702/544/3828/413 | 0.634 / 1.348 |

The local result files named in results.tsv give all three exact cutoffs, tied normal counts, actual false alarms, paired AP intervals, strict recall intervals with recomputed cutoffs, and the exchanged sequence/frame/instance identities. They also retain the fitting diagnostics, model identities and comparison revisions. The native host semantic output is fixed. Independent ID-Wrong performance remains unavailable.

## Measured costs

| Fit | Parameters | Updates | Training passes | Fit s | Peak allocated GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| genuine | 36,739 | 32,768 | 26.01 | 60.11 | 436.2 |
| blind | 36,739 | 32,768 | 26.01 | 59.18 | 436.2 |
| semantic | 36,739 | 32,768 | 26.01 | 63.53 | 436.9 |
| repeat | 36,739 | 32,768 | 26.01 | 57.88 | 436.2 |
| blind-repeat | 36,739 | 32,768 | 26.01 | 56.80 | 436.2 |
| staged | 38,151 | 8,192 | 6.50 | 11.60 | 456.8 |
| joint | 38,151 | 8,192 | 6.50 | 22.94 | 457.2 |
| bank | 55,744 | 32,768 | 26.01 | 47.82 | 448.6 |
| bank-semantic | 55,744 | 32,768 | 26.01 | 48.90 | 448.5 |
| joint-repeat | 38,151 | 8,192 | 6.50 | 21.05 | 457.2 |
| staged-repeat | 38,151 | 8,192 | 6.50 | 14.30 | 456.8 |
| bank-repeat | 55,744 | 32,768 | 26.01 | 45.76 | 448.6 |
| bank-semantic-repeat | 55,744 | 32,768 | 26.01 | 46.01 | 448.5 |
| cross | 37,504 | 16,384 | 13.00 | 30.50 | 990.5 |
| independent | 37,504 | 16,384 | 13.00 | 30.34 | 991.4 |
| distribution | 19,776 | 131,072 | 104.03 | 167.43 | 449.0 |
| distribution-permuted | 19,776 | 131,072 | 104.03 | 168.54 | 449.0 |

| Evaluation | Calibration fit s | Dev scoring s | Metrics s | Total s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Event transfer | 7.7 | 109.8 | 77.0 | 206.3 | 4237 |
| Seed confirmation and readout fitting | 7.7 | 111.5 | 86.1 | 218.0 | 4332 |
| Observed identity | 8.7 | 102.7 | 68.7 | 190.4 | 4533 |
| Joint and identity confirmation | 9.3 | 126.9 | 90.5 | 241.3 | 4754 |
| Cross-modal density | 11.2 | 117.6 | 69.9 | 209.9 | 4478 |
| Full distribution transfer | 8.0 | 99.3 | 69.5 | 187.4 | 4464 |


## Confirmation and R3 recommendation

With seed 207, joint versus staged fitting improved AP by 1.31 points (+0.46 to +2.48), compared with +0.89 for seed 206 (−0.06 to +2.52). The two fits reuse the same initial R1 seed-206 readout. Their reference verifier initialization and minibatch streams differ by seed. At the strict ceiling, the joint models exceeded full additive by 79 and 53 returns and by one and two scan-instances. They exceeded the seed-matched R1 marginal fits by 14 and two returns and by one instance each. The seed-207 joint model gained 156 returns and lost 103 relative to additive. Both joint fits gained first hits on the same three scan-instances (125/161/1, 140/284/1 and 150/266/2). The first lost two other instances and the repeat lost one. At 1% FPR the joint fits covered 220 and 218 instances versus additive's 221. Additional strict hits and reliable object recovery are different outcomes.

For the repeat joint model, rank matching the intervened **raw C** on 201 before the readout left recipient D, E, thresholds and spatial support fixed. Genuine context exceeded compatible donor context by 3.54 AP (+1.83 to +6.90), 230 strict points and 12 instances. Genuine references exceeded donor references by 2.35 AP (+1.15 to +4.88), 161 points and seven instances. The separately fitted blind controls and stable-code test still limit claims about the intrinsic value of native descriptor geometry. Joint optimization preserved a useful contextual relationship. It did not demonstrate that learning new templates would automatically improve detection.

The seed-207 categorical bank gained 3.22 AP (+0.89 to +5.69), 578 strict unknown returns and 16 instances from the raw physical neighborhood relative to its matched semantic-only fit. The seed-206 gains were 2.12 AP, 421 returns and nine instances. This repeats a complementary physical-context effect **within identity supervision**. Absolute performance remained below E+C in both fits. Conversely, conditioning either center modality on the other improved normal density and reduced detection. The learning target determines whether extra information preserves useful disagreement.

**R3 recommendation.** Start with the two joint checkpoints, retained fixed-bank E+C, full additive and R1. Test whether normal-trained template updates preserve the contextual reference event and improve discrimination beyond a stable arbitrary identity coding at matched capacity. Keep fixed assignments as the initial control, absolute support and separate modality explanations. Compare genuine and compatible donor relationships and hold the readout training stream fixed. A better normal likelihood or a single higher AP cannot establish useful template learning. If bank movement only improves normal fit or erodes strict-budget recovery, retain the fixed-bank verifier. The independent E predictor remains a meaningful open component. This report closes R2; R3 requires separate authorization.

The campaign used 622,592 optimizer updates, 637,534,208 normal sample draws and 952.70 seconds of measured training including in-fit diagnostics. The 574 rich shards were independently checked against their parent file digests. They contain 1,433,600 fitting rows, 3,664,567 observed sampled-calibration rows and 22,825,494 observed development rows. Official evaluation used precisely 18,904,679 eligible returns from 14 sequences, including 8,450 positives, under manifest d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf. No reserved data were evaluated.

Three early fit JSON files captured the current revision at completion. The source at launch was 9284716 for the semantic event fit, 4ad4b40 for the first semantic-only categorical fit and 871d355 for the first joint fit. The intervening commits did not change their fitting computation. Later fits record the launch revision directly.

## Deployment check and timing

Six live models (event transfer, inherited categorical bank, cross-modal E replacement, full-distribution transfer and both joint seeds) reproduced the cached scores and original semantic predictions **elementwise** on 125,458, 116,605 and 103,283 observed returns of development scans 0, 96 and 191. All three alarm decisions matched for every observed return. The single-scan entry point also matched every original slot, including empty returns, on scan 0 for all six. These checks used original XYZI and the actual live scorer.

The following median times are for a prevoxelized scan through final prediction, with the CLI's four-thread limit, one warm-up and two measured repeats per scorer in alternating order. The joint verifier was slower on all three scans.

| Dev scan | Retained E+C seconds | Joint seed 207 seconds |
| ---: | ---: | ---: |
| 0 | 1.670 | 1.897 |
| 96 | 1.422 | 1.581 |
| 191 | 1.551 | 1.776 |

A separate synchronized phase trace on scan 96 measured frozen encoding, branch matching/retrieval, and local verification at 0.300, 2.499 and 0.308 seconds for the repeat joint model. The diagnostic trace used the process BLAS defaults, so its absolute times are separate from the CLI-matched table. The shared metric search remains the largest measured component. Windows E retained over 27 GB at the final resource check.
