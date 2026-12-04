# Forward architecture research

## Question and controls

Does a teacher-independent learner assign low absolute normal support to unfamiliar categories when appearance and physical evidence interact through normal templates? R3 at 49.9835 / 49.8795 AP and 3,878 / 3,863 detections at 1,889 false alarms sets the detection reference. R4's independently executable joint detector at 29.5316 / 37.2938 AP sets the teacher-dependent interface control. Its donor intervention and independently trained unguided control answered different questions about the value of identity.

## Observations and supervision

The frozen native single-view decoded feature is lifted to each observed slot. Its observed width here is 72. Each query also receives twelve actual XYZI neighbors from ranks 1–32, excluding self. The encoder sees signed metric displacements after an invertible asinh transform and native remission. Near and far returns share a point MLP and have separate pooling. The first normal scan reproduced every cached native feature and slot elementwise. Independent brute-force sorting reproduced all twelve offsets and remissions on eight fit queries.

Frame identities, per-scan sampling and every-tenth-scan probes follow R2–R4. Of 1,290,240 fixed normal queries on 315 fit scans, 1,258,562 have an observed class label. Seventeen classes occur. Unlabeled normal returns contribute only to native feature normalization. Known-class accuracy is measured on a deterministic 8,217-query subset of the 35 held-out fit-block scans. This is a normal learning diagnostic under the historical host exposure. All anomaly decisions use complete fixed Dev-192. The enhancement uses no legacy score, bank, teacher, additional view or internal geometry tap.

## Angular compatibility

The first core projects appearance and raw physical evidence into separate tokens. Their joint attention can read each other and the learned templates. A residual MLP preserves each query. The negative mean cosine distance to a class template measures its support; the minimum distance across known classes is the anomaly score. Each class can incur simultaneous appearance and physical mismatches. The fixed temperature is 16 for class cross-entropy. The compactness term penalizes the observed class's absolute distance. Dropping it preserves relative class supervision. Removing template tokens from attention preserves the trainable parameter count and the final class template readout. Rolling physical template distances across class identities breaks pairing after training. A separate intervention exchanges raw neighborhoods among returns with the same predicted identity in the same scan.

All initial fits use AdamW at 0.001 with 2,048 updates of 512 labeled queries sampled with replacement. This is 0.83 equivalent labeled passes. Joint seed 206 reached 97.77% probe accuracy, appearance 97.63%, geometry 85.36% and unguided 97.77%. Removing compactness gave 97.94% accuracy but increased mean true-class distance from 0.0134 to 0.2850. Normal classification and the absolute scale of support therefore respond differently to compactness. An 8,192-update joint fit tests exposure.

## Conditional observed-coordinate compatibility

The second core anchors each template to a normal class mean and dispersion in native semantic coordinates and six near-shell geometry measurements. Shared attention updates both observation and template tokens. Outer-shell geometry conditions semantic location; outer-shell geometry and center semantics condition the near-shell physical location. Neither predictor receives its own target. This factorization admits statistical dependence between near and far samples and between frozen semantic features and geometry. Equal per-modality mean Student-t negative log likelihoods preserve separately measurable residuals. The normal-fitted initial class distributions, a likelihood-only fit and the combined classification and likelihood fits test the source of any change in detection.

The selected near-shell target contains horizontal extent, signed vertical displacement and remission, summarized by their mean and standard deviation. The density is defined on these measured coordinates. It does not model the probability of an entire raw point set. Both families initially use one template per observed class, which can underrepresent multimodal classes.

## Completed adapted-host comparison

| Readout | AP (%) | AUROC (%) | FPR95 (%) | Hits at 1,889 alarms |
|---|---:|---:|---:|---:|
| joint-206 | 5.922 | 94.643 | 25.006 | 560 |
| appearance-206 | 6.955 | 95.253 | 20.201 | 757 |
| geometry-206 | 0.168 | 81.157 | 55.181 | 0 |
| unguided-206 | 4.359 | 94.677 | 25.082 | 359 |
| relative-fit-206 | 18.580 | 97.159 | 18.462 | 1331 |
| joint-207 | 3.671 | 94.281 | 24.267 | 352 |
| relative | 2.663 | 92.150 | 29.354 | 306 |
| misaligned | 0.373 | 78.974 | 76.744 | 0 |
| donor | 5.580 | 94.518 | 25.584 | 548 |
| independent | 4.223 | 95.531 | 20.710 | 431 |

The relative-only training objective increased AP by 12.66 points over the joint compact fit (paired 95% sequence interval 6.44 to 17.89), with the same absolute readout. The contrast compares two objectives on one seed. Training with template guidance improved AP by 1.56 points over unguided (0.22 to 3.65). Appearance alone outscored joint. Within-identity donor geometry changed AP by 0.34 points (−0.04 to 1.07). Correct pairing matters under disruption, but these results do not establish improved complementary detection over appearance. The first evaluation file reused the names joint-206 and joint-207 for archived R4 AP contrasts. Those two delta/interval fields compare against R4; their hit exchanges refer to the new angular fits. All point metrics and other contrasts are unaffected. Later evaluators use qualified historical names.

The public-host strategy superseded this campaign. Completed conditional normal fits and the initialized control remain local. They received no detection evaluation. No adapted-host candidate replaced R3.
