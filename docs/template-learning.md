# R3 · Learning normal reference templates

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

All anomaly comparisons use the same 192 scans, 14 sequences, 18,904,679 eligible returns and 8,450 positives. Known-class errors stay in the inlier population. The calibration sample uses the same 32 STU 201 strata. Donor comparisons preserve recipient range, predicted class, distances and the other evidence branches. Donor raw surprise is matched to the recipient normal score distribution before the nonlinear readout. Paired intervals resample the 14 sequences 1,000 times. This development population has been inspected throughout SERVE research.

The extended comparison uses 16,384 further updates per arm (13.00 passes), a fresh matched minibatch stream (seed 1206 or 1207), a reset AdamW state, and half the initial learning rates. The two arms have identical parameter counts and observation exposure. The direct-token control also receives separate matched fits with fixed keys and with only keys trainable. These comparisons distinguish a change in the normal objective from additional training, and representation learning from fine-tuning the inherited verifier.

A second native/code comparison removes all inherited identity-specific key values. Both arms start from the common R2 mean key at every row. The query, pair verifier and readout still inherit the seed-matched R2 weights. The same zero-output residual projection receives native or permuted learnable inputs. Both arms record the digest of all initial held-out local predictions. During 24,576 joint updates the spatial objective is supplemented by normal-only transfer of the corresponding R2 raw surprise in its inherited calibration-width units. The smooth-L1 transfer coefficient starts at 0.01, decreases linearly to zero over the first three quarters of training and stays zero for the final quarter. This gives both representations a way to recover known behavior without embedding the old identity-specific key table. The primary comparison within this pair holds the transfer schedule fixed.
