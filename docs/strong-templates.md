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
