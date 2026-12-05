# Strong multimode initialization on the STU-adapted host

## Scientific question and matched environment

Can observed normal modes and a learned semantic–physical interaction jointly improve strict category-outlier detection on a task-compatible host? The frozen host is the original adapted LitePT and its deployed semantic decision, including its original native view selection. Only the point-aligned decoded feature and ordinary class logits cross the semantic interface. The geometric inputs are raw returns. The enhancement has no legacy reference identity, geometry tap, verifier, anomaly target or teacher. Restore the separate public-host results when interpreting portability. Cross-host variation confounds architecture and representation.

Use the fixed 315/35 split of sequence 206, fixed sampled sequence 201 calibration and all 18,904,679 eligible Dev-192 returns including 8,450 anomalies. Fine labels only supervise the observed normal classes. Frozen host exposure to normal STU remains relevant to the interpretation of the normal probe. The reference AP values on this host are 45.6691 for original SERVE, 48.2351 for additive, 49.9835/49.8795 for R3, and 29.5316/37.2938 for R4 joint.

## Architecture and hypotheses

Each of 17 supported classes has 16 trainable modes. Initialize components from classwise clustering of paired semantic and geometric normal observations. A 3%-shrunken pooled within-class covariance defines each observed-coordinate metric. Use a deterministic eighth of the labeled fit stream with coverage of every fitted class. Use normal within-class nearest-mode q90 to set the two initial measurement scales. This initialization preserves category evidence and an absolute residual if the conditional predictor explains away a discrepancy.

The semantic target contains unit-normalized decoded features and native logits. Physical targets contain measured near-shell horizontal extent, vertical displacement and remission means and variations, plus query height, range and remission. Raw measured point tokens at two broader extents share a learned nonlinear encoder. The query's own return is excluded from the two neighborhood semantic averages. Because the backbone has a receptive field and the fine and broad physical point sets can overlap, this gives target exclusion at the explicit feature interface only. Both modalities remain statistically dependent.

Three 128-channel pre-normalized Transformer blocks use four heads, residual connections and a 256-channel feed-forward network. Two semantic context tokens, two outer geometric tokens and three normal mode tokens interact. Three context-nearest modes enter attention; all fitted modes can explain the final observation. The conditional model predicts bounded shifts in fixed whitened coordinates from context. Each template contributes the average of its uncorrected and corrected squared distances in each modality. Apply log1p after normal q90 scaling and sum the two modality energies before taking the best-supported mode. The shift heads start at zero. The training loss combines known-class cross-entropy at inverse temperature 16 and an absolute true-class support loss. Independent A and G fits partition their initialization by the permitted modality alone. Unguided uses the same observed supports and parameter allocation but excludes template tokens from the interaction. Disruption rolls physical class identities after fitting. The raw support readouts use the trained centers without conditional shifts.

The relational variant lets center semantic and physical queries participate directly in attention. Its trained directional compatibility is added to strictly positive observed-coordinate radii. The raw center never serves as its own reconstruction target. This tests whether known-class discrimination can learn a more useful metric than context-predicted offsets while preserving absolute normal evidence.

## Relationship to primary work

The broader raw neighborhoods and a separate physical adapter use the receptive-field motivation of PTv3 and the spatial feature exchange motivation of ViT-Adapter. Mask2Former's restricted query attention motivates limiting the tokens participating in interaction. This implementation does not use serialized PTv3 attention, ViT intermediate injections or image mask supervision. [PTv3](https://arxiv.org/html/2312.10035v2), [ViT-Adapter](https://arxiv.org/html/2205.08534), [Mask2Former](https://arxiv.org/html/2112.01527).

PatchCore provides a reason to preserve observed normal feature coverage in the score. Its minimax coreset differs from the classwise trained modes here. UniAD analyzes self-copying through neighboring features, and Dinomaly studies reconstruction in pretrained representations. These motivate testing explicit target exclusion and direct detection measurements. M3DM's finding that feature fusion can lose single-modality information motivates retaining and evaluating the original modality residuals. Industrial defect results in these works do not establish outdoor category-outlier performance. [PatchCore](https://arxiv.org/html/2106.08265), [UniAD](https://arxiv.org/html/2206.03687), [Dinomaly](https://arxiv.org/html/2405.14325), [M3DM](https://arxiv.org/html/2303.00601).

## First controlled comparison

The four fits used 4,096 updates of 512 labeled returns each, equivalent to 1.67 passes over the sampled eligible training points. On the independent 8,711-return labeled normal probe, joint, unguided, appearance and geometry obtained 97.74%, 97.60%, 97.23% and 88.73% known-class accuracy, respectively. The omitted modality had zero input sensitivity in each marginal fit. Normal recognition was learnable through either input.

| Full Dev-192 readout | AP (%) | Hits at 1,889 false alarms |
|---|---:|---:|
| Joint bounded correction | 0.936 | 2 |
| Unguided joint correction | 0.915 | 2 |
| Independent fits, averaged | 0.868 | 0 |
| Appearance fit | 11.276 | 919 |
| Geometry fit | 0.066 | 0 |
| Joint fit, relative confidence | 6.393 | 517 |
| Joint fit, observed distances without correction | 0.888 | 2 |
| Joint fit, observed semantic distance only | 11.648 | 937 |

Genuine identity pairing beat a cyclic class shift by 0.445 AP (paired sequence bootstrap 95% interval 0.189 to 0.823). However, exchanging complete physical patches within the predicted class improved AP by 0.338 (0.125 to 0.660). The template-guided advantage over unguided was 0.022 (−0.005 to 0.058). At the strict ceiling the joint model lost 917 of the appearance detections and gained none. These results isolate unconditional physical distance as a poor contribution to ranking in this configuration. They also justify testing geometric *identity information* separately from geometric rarity.

The subsequent relational fits double exposure to 8,192 updates. They compare the center-query metric with and without template tokens, and a neighboring-context mode prior against uniform and shifted priors at identical weights. An additional bounded-correction fit at 8,192 updates controls for duration. A further stage uses a trained relational model to enroll paired normal modes in learned semantic coordinates. It estimates pooled within-class covariance with 10% isotropic shrinkage and retains the original amplitude of the native decoded features through a separate distance. The physical embedding supplies a distribution over paired mode identities. This tests whether geometry can guide the explanation without requiring every rare physical observation to be anomalous. The enrollment, thresholds and training loss use only normal data.


The native semantic IDs in the input cache independently matched the archived R2 host predictions at all 1,433,600 sampled slots over 350 normal scans. The frozen host keeps its existing semantic head and view selection. The enhancement itself has one point-aligned input per observed return.

On the 8,711 labeled probe returns, bounded joint selected 185 of 272 paired modes and appearance selected 189. Relational, unguided relational and context-prior fits used 162, 166 and 146 modes respectively. The context-prior count uses the largest posterior term inside the winning marginalized class. These counts rule out a single globally winning template on the probe. Some fitted classes won few or no queries, so they do not establish reliable rare-class coverage. Full counts are in `assets/runs/strong/component-probe.json`.

## Center queries, contextual priors and additional training

| Full Dev-192 readout | AP (%) | AUROC (%) | FPR95 (%) | Hits / instances at 1,889 alarms |
|---|---:|---:|---:|---:|
| Bounded correction, 8,192 updates | 1.072 | 95.43 | 17.85 | 2 / 1 |
| Learned relational compatibility | 1.810 | 95.66 | 19.25 | 94 / 20 |
| Matched relational, no template tokens | 2.062 | 95.85 | 19.31 | 58 / 26 |
| Learned relational with contextual prior | 2.714 | 95.41 | 21.15 | 196 / 39 |
| Same weights, uniform prior | 2.225 | 95.31 | 19.77 | 119 / 44 |
| Same weights, class-shifted prior | 1.069 | 81.92 | 76.40 | 35 / 15 |
| Same weights, class-shifted physical compatibility | 3.781 | 96.32 | 15.15 | 205 / 42 |
| Same weights, within-class physical donor | 1.925 | 92.99 | 24.97 | 220 / 45 |
| Same weights, observed semantic radius only | 11.787 | 97.29 | 13.47 | 956 / 69 |

Doubling bounded-correction exposure preserved its two strict hits. At matched exposure the relational model gained 0.737 AP over bounded correction (95% paired sequence interval 0.288 to 1.763). Guided minus unguided relational was −0.253 (−0.547 to 0.015). The learned prior exceeded a class-shifted prior by 1.645 (0.39 to 3.28), but its advantage over a uniform prior was uncertain at 0.489 (−0.78 to 1.99). Strict AP and hit count need separate interpretation. Physical donors reduced AP but gained 24 net strict hits. Global classwise rescaling from normal-fit quantiles yielded 0.570 AP. The unguided and guided relational fits respectively spent 1,554 and 1,472 of their 1,889 false alarms on native class index 5, while the contextual prior spent 536 there. Changing this concentration alone did not close the detection gap.

These measurements motivate a second ablation in the final comparison. Keep the trained geometry-dependent mode preference and use standardized native amplitude as the absolute semantic target, then compare it with the joint learned semantic metric. Repeat the staged joint learner from a second independently initialized first-stage model when the measured allocation permits.

## Measured geometric context and staged learning

The four physical inputs had median outer radii of 0.130, 0.257, 0.735 and 2.062 m over 8,960 normal probe queries. Their 10th–90th percentile intervals were 0.042–0.434, 0.085–0.880, 0.420–0.987 and 1.218–2.734 m. These are measured Euclidean displacements of the farthest observed return in each shell. The two broad neighborhoods adapt to observed spacing. The model assumes metric coordinates in a consistent upright frame. The point interface accepts optional acquisition metadata, which these strong fits leave unused.

The final stage enrolled 16 normal modes per class in the relational query space, associated physical and unnormalized native feature centers with the same observations, and used a softmax physical identity prior at inverse temperature 8. Two normalized absolute semantic radii (learned and native) contribute equally. The readout averages their combined energy with the negative log prior divided by 8, then takes the best mode. A native-only semantic target uses the same physical prior. Enrollment used labeled fit points only. Fine-tuning used another 8,192 updates and a fresh AdamW optimizer at 0.0001. The full two-stage pipeline was trained from independent seeds 206 and 207. Guidance, optimization exposure, relative-only objective and the native evidence path have separate controls.

On the fixed 8,711-return labeled normal probe, enrollment gave 97.52% accuracy. After joint fine-tuning it was 98.55% / 98.38% across seeds, and the occupied modes numbered 165 / 166 of 272. The seed-206 median best energy fell from 0.285 to 0.199. The matched unguided fit reached 98.51% and used 165 modes. Omitting the absolute loss reached 98.65% and used 174 modes. These measurements establish that optimization affects compactness and mode use. The following development comparison tests whether either predicts outlier recovery.

| Final full Dev-192 comparison | AP (%) | AUROC (%) | FPR95 (%) | Hits / instances at 1,889 alarms |
|---|---:|---:|---:|---:|
| Enrolled from trained relational model, before further updates | 2.333 | 96.25 | 18.01 | 22 / 3 |
| Fine-tuned joint, seed 206 | 1.644 | 95.72 | 21.25 | 7 / 2 |
| Fine-tuned joint, seed 207 | 2.585 | 96.83 | 15.98 | 32 / 5 |
| Matched unguided, seed 206 | 1.887 | 96.05 | 18.34 | 9 / 5 |
| Classification-only fine-tuning, seed 206 | 1.674 | 95.99 | 19.80 | 2 / 2 |
| Native-amplitude target with learned physical prior | 0.215 | 87.50 | 39.99 | 0 / 0 |
| Seed 206, omit physical prior from readout | 1.325 | 94.30 | 25.32 | 8 / 6 |
| Seed 206, symmetric absolute latent radii | 2.330 | 96.66 | 15.67 | 71 / 17 |
| Seed 206, observed semantic radius | 11.741 | 97.20 | 13.82 | 953 / 70 |

The physical prior improved AP over the same checkpoint with the geometric readout removed by 0.319 (paired 95% sequence interval 0.097 to 0.784). Both variants retain geometry in the learned queries. Correct class pairing exceeded shifted physical identities by 1.518 (0.546 to 3.076). Genuine patches exceeded within-class donors by 0.448 (0.247 to 0.677). The separately trained unguided fit still exceeded guided by 0.243 (−0.052 to 0.639). This is evidence of relational sensitivity, with no demonstrated detection advantage from putting the template tokens into attention. Physical normalization across identities underperformed symmetric absolute latent support by 0.686 AP. Changing the absolute loss to zero moved AP by only 0.031. Fine-tuning reduced AP by 0.689 (0.296 to 1.254) relative to enrollment, despite improving normal classification. Between-seed variation exceeded the observed guidance contrast.

The two staged fits spent 1,715 and 1,475 of their 1,889 false alarms on returns the native host classified as person. The seed-206 observed semantic radius spent 176 there. Only 681 of the 1,258,562 labeled fit queries had a person label; 1,846 received the native person prediction. At the 99th percentile of the separate normal calibration population, joint seeds raised 32,723 / 17,516 Dev false alarms and recovered 941 / 826 unknown returns. The strict-count evaluation and the transferred threshold answer different operational questions. The concentration suggests undercoverage of variable normal categories, but class frequency alone cannot identify the cause. A single affine rescaling by winning class performed poorly. The native-amplitude diagnostic by itself reached 0.050 AP; retaining amplitude alone does not explain the stronger observed semantic readout, which uses normalized decoded features, logits and within-class whitening.

## Costs and disposition

The campaign used 14 optimizer runs, one additional enrollment checkpoint, 98,304 updates and three complete development comparisons. Input preparation took 294.9 s. The first and second comparisons took 616.2 and 675.2 s. The final comparison started at 2,586.1 s of the 2,700 s allocation and completed in 841.4 s under the predeclared in-flight allowance. Total measured preparation, fitting and development scoring was 57.13 minutes. CPU probes and deployment verification are separate. The shared fitting cache added 325 MiB of semantic observations. The frozen host, other valid caches, prior checkpoints and public-host evidence were reused.

The staged checkpoint contains 677,666 enhancement parameters. On three held-out normal scans of 124,741–127,009 observed returns, six warmed timings had medians of 0.977 s for the host, 1.215 s for the enhancement including neighborhood construction and 2.173 s end to end. Peak allocated CUDA memory for the deployment measurement was 1.049 GB. Full and subsampled scoring agreed within 6.3e−7. Native class IDs, logits and observed order were identical to the direct host outputs. On normal scan 206/000009 the prediction CLI wrote all 131,072 slots and matched independently archived native predictions at all 4,096 shared slots. Timing covers one device and this scan-size range.

Keep R3 as the detection reference. Its 49.9835 / 49.8795 AP and 3,878 / 3,863 strict hits exceed every new candidate. Original SERVE (45.6691 AP), additive (48.2351 AP) and R4 standalone (29.5316 / 37.2938 AP) also remain stronger. Even the earlier independent relative-objective fit (18.580 AP) exceeded the new joint learners. The highest-AP new joint checkpoint was the contextual-prior fit at 2.714. The best single-modality fit reached 11.276; the strongest observed-semantic diagnostic reached 11.787. Preserve the new checkpoints as controlled research evidence. The evidence covers one host and a repeatedly used development set. The sequence intervals quantify variation on that set and do not account for adaptive model selection.

The next informative same-host experiment is a normal-coverage test. Hold the strongest observed semantic metric fixed, compare point-frequency sampling with class-balanced mode enrollment and optimization, and measure physical conditioning against the identical semantic readout with conditioning removed. Record rare-normal coverage, per-class false alarms and strict unknown recovery together. This directly tests whether poor coverage or an unhelpful physical compatibility dominates the loss. Cross-backbone and cross-dataset validation should follow a reproducible gain over that fixed semantic control and competitive recovery on this host. The present measurements do not support advancing to those stages.

## Unified conditional normal support

The accepted connected-surface model at 48.00149% AP remains the deployment reference. Its region extent control was already running when the author redirected the main research line. Subsequent training develops an independently initialized A/T/G representation. The earlier weak joint scores test their particular geometry, assignment rules and objectives. They leave the capacity and learning question open for this architecture.

**Observations.** The fixed center measurements comprise 24 fit-whitened native coordinates on this host (from all features and logits) and 12 physical measurements from the four, eight and twelve nearest other returns. These describe horizontal spread and vertical spread and asymmetry in meters. The target projection has a measured retained-variance fraction. The contextual encoder reads up to 24 actual returns from each of three resolutions: individual returns and representatives of 0.35 m and 1.4 m cells. It excludes the center and the physical target returns at every scale. Two point-attention blocks learn surface tokens from metric offsets and remission. Three residual appearance tokens use native neighborhood information. The host's receptive fields can overlap the center. The physical encoder is metric-neighborhood attention with multiscale sampling. PointNet++ motivates multiscale coverage under differing point density. PTv3 provides a reference for attention receptive fields and their computational cost; its serialized ordering differs from the explicit neighborhoods used here. [PointNet++](https://arxiv.org/pdf/1706.02413) · [Point Transformer V3](https://arxiv.org/html/2312.10035v2)

**Absolute compatibility.** Ninety-six paired normal modes are enrolled from real fit observations. Each has a learned semantic/physical center, width and token. Context selects twelve tokens for three 192-channel joint self-attention blocks. All 96 modes participate in the final mixture. Four alternating affine couplings map measured center coordinates to the template space given the interacted context. The point score is the negative log Student-t mixture density in those measured coordinates, including the flow Jacobian, up to a common additive constant. Each mode must explain both modalities. The likelihood supplies an absolute penalty even when every point has a most likely template. It can also penalize rare legitimate surfaces, so good normal likelihood alone cannot justify deployment. The accepted detector supplies the performance comparison. Its scores, identities, hand-set spatial rules and weights are absent from this recipe. [Real NVP](https://arxiv.org/pdf/1605.08803)

**Optimization and decision.** First verify that a small batch of real normal returns can be learned, that the model returns finite scores in native order, and that the checkpoint loader reproduces inference. The full seed-206 fit uses 315 × 4,096 fit queries with 35 separate probe frames. Initialize paired mode centers by clustering and use identity coupling transforms. Jointly optimize all roles with AdamW, 128 warm-up steps, batches of 256 and the extended 1,800-second optimizer allocation. Measure the learning curve and resumable optimizer state at roughly one-minute intervals. The finalist is the predetermined endpoint. Record gradient norms, parameter displacement, posterior template usage, probe NLL and within-scan donors for each modality plus a template-prior permutation. Compare the complete endpoint against the accepted checkpoint on Dev-192. Observe the gap to 70%, strict point/instance recovery and inference cost.

If the normal objective still improves materially at the endpoint, use a documented normal-only continuation from the saved optimizer state to test training sufficiency. If native/physical information or template use is weak, compare an unguided or modality-specific control with the same observations, capacity and exposure. If healthy utilization and likelihood gains repeatedly fail to transfer to detection, change the normal support objective under matched architecture. These decisions concern one host, the specified measurements and the exposed development set.
