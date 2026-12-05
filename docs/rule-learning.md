# Rule-inclusive template learning

## Strong initialization

The parent is the deployed STU-adapted LitePT with full additive verification. Both orientations use the original inverse map and the native lower-ambiguity semantic decision. The appearance adapter begins at zero residual. Independent normal banks have 512 appearance, 512 geometry and 512 joint templates. The first compares both views to the same appearance reference under the fitted FP64 metric and takes the fourth distance. The second takes its own nearest physical reference. The third supplies an absolute joint distance and four bank-order identities. Reference selection is discrete. Gradients pass through the selected coordinates, bank values and metric transforms.

The inherited contextual predictor E compares the normal semantic and physical center against surrounding cells. C compares prior with conditional probability of the retrieved joint identities. L measures support for the observed shallow shape mode under the range-conditioned pairing table. Their separately clipped values add in FP64. The neighborhood operators include the center explicitly, preserve the original 32-neighbor search and radius masks, and interpolate the original order statistic toward the masked mean with initial coefficient zero. Appearance retains range scaling, median, maximum and within-frame IQR. The interaction retains same-semantic spatial median. Six trainable gains and offsets start at identity. The output is one FP32 score per observed point.

The full live verification at f6d185b read the 192 fixed scans and compared the complete observed-point forward pass with the corresponding parent evidence. All semantic predictions, slots and joint IDs matched. The largest absolute appearance-radius and geometry-distance differences were 1.43e-14 and 3.18e-14. Joint distance and E/C/L were identical. The maximum final-score difference was zero on every observed point. On 18,904,679 eligible returns, AP was 48.235063%, AUROC 98.806938% and FPR95 5.356132%. All alarm identities agreed at the three empirical ceilings, with 3,783, 5,404 and 7,463 detections at 1,889, 18,896 and 188,962 false alarms. Verification took 297.13 seconds and peaked at 1.64 GB allocated GPU memory. The fixed controls remain original SERVE (45.6691 AP) and both R3 checkpoints (49.9835 and 49.8795 AP).

## Dependency inventory and first learning contrast

| Component | Additive initialization | Template-conditioned prediction candidate |
| --- | --- | --- |
| Host and point mapping | Adapted LitePT, frozen native two-view semantic decision and inverse maps | Same |
| Appearance | Two inherited 48-channel return embeddings and trainable residual adapter | Same |
| Geometry | Two-view internal taps, spatial encoder, orbit correction and cross-scale residual | Same |
| Normal references | Separate marginal and joint banks, fitted transforms, conditional priors and fixed inherited calibration | Same, with trainable template values initialized by undoing the joint transform |
| Verification | E affine map, C reference network, shallow shape encoder, mode centers and L pairing table | Jointly fitted E predictor and C posterior. Shape encoder, shallow capture hooks and shape lookup are removed |
| Physical conditioning | Backbone taps and geometric support | Optionally also uses raw height and remission moments in occupied face-adjacent cells at 0.75 and 2.25 m |
| Normal learning | Inherited normal fitting and calibration | Normal center coordinates and four retrieved normal identities. No anomaly target. Inherited retrieval supplies the shortlist target |
| Sensor interface | Optional general metadata, fixed host, one observed acquisition | Same. Beam count has no effect in this family |

The first contrast tests whether measured neighboring geometry improves the normal template posterior and target-excluded center prediction. The posterior-weighted normal template value, centered by its range prior, corrects the affine conditional mean. Jointly optimize template values, posterior and affine predictor on the fixed 315 normal scans. Measure on the other 35. The physical and semantic-only fits share the same training queries. A third fit gives half the batch to class-stratified native predictions. A within-scan native-class/range donor tests use of actual physical context after fitting. E+C isolates the effect of dropping shape alone. Each candidate is scored against additive and both R3 controls. Cached fitting inputs contain host-specific normal representations. Portability remains an empirical question.

The gradient check on all 123,181 observed returns of normal fit scan 0 reproduced both appearance views, geometry, both shallow representations, contextual taps and native semantic energies elementwise. Independent FP64 dense sorting agreed with all 5,356 sampled appearance and geometry assignments. Backpropagating the mean squared final score gave finite nonzero gradient norms for the appearance adapter (25.22), geometry encoder (2.65), orbit correction (4.81), appearance/geometry/joint memories (0.584/0.015/0.036), contextual prediction, fine predictor, readout and spatial operators. The native semantic path had no gradients. Allocated GPU peak was 3.04 GB.

## First comparison

| Candidate | Normal probe squared center error | AP (%) | Hits at 1,889 false alarms | Instances |
| --- | ---: | ---: | ---: | ---: |
| Full additive initialization | 0.15264 | 48.2351 | 3,783 | 117 |
| E+C shape-free control | 0.15264 | 48.1291 | 3,769 | 117 |
| Learned semantic context | 0.10655 | 48.0960 | 3,757 | 117 |
| Learned semantic and physical context | 0.09586 | 48.0441 | 3,651 | 114 |
| Same physical fit, matched-class/range donor | — | 48.1860 | 3,757 | 117 |
| Half class-stratified sampling | 0.10080 | 45.9016 | 3,582 | 114 |
| R3 seed 206 / 207 | — | 49.9835 / 49.8795 | 3,878 / 3,863 | 121 / 120 |

Each fit used 8,192 batches of 512 normal queries, or 3.25 equivalent passes over the 315 fit scans. Timings including preparation were 18.38, 15.83 and 20.45 seconds for physical, semantic and balanced. The common evaluation took 242.06 seconds. All three checkpoints reproduced the cache-based scores exactly during independent live inference on development indices 0, 96 and 191. Paired sequence AP intervals versus additive were [−1.15, +1.70], [−0.91, +1.30] and [−4.24, +2.38] respectively. They do not establish equivalence. Actual physical context predicted normal centers and shortlist identities more accurately, yet its donor recovered 106 more strict hits. Class balancing shifted the objective and further reduced measured strict recovery. Keep the additive parent. Use the shape-free semantic fit as a controlled starting point for testing physical representation transfer.

## Transfer into general observations

The geometry transfer replaces both internal geometry views, orbit correction, cross-scale ridge model, local basis and density with a normal-trained estimator. Its inputs are native decoded features, relative XYZI at the query and four neighbors, and measured height/remission moments in adjacent cells at two scales. A normal ridge initialization and a residual point MLP predict a 64-dimensional unit physical representation. Both fits also predict bounded normal physical support while retaining independent nearest-template support. The direction fit minimizes squared direction error and the weighted physical support error. The metric fit additionally measures latent errors after the inherited physical and joint transforms. The joint transform includes the original semantic–physical relation features. An accurate unit vector can still be displaced substantially along a narrow normal direction. Comparing the two objectives tests that distinction.

The fixed initial probe direction/physical-metric/joint-metric errors were 0.01970/0.10177/0.08855. At 16,384 updates they were 0.00634/0.06764/0.03558 for the metric objective and 0.01379/0.59030/0.30885 for direction plus support alone. Each fit used 512 fixed-population normal samples per update. Both fit the same 315 scans and the semantic-context parent. Costs including preparation were 64.25 and 61.61 seconds. These errors quantify coordinate transfer on normals. The development comparison measures its effect on detection.

The next appearance contrast uses the identity that paired squared distance equals squared distance to the transformed midpoint plus the squared transformed half-difference. Its single-view control supplies the native view twice. Its learned alternative estimates the complementary direction and a nonnegative conditional variance correction. Ordinary inference for both variants accepts a point-aligned native feature, native logits, raw returns and optional sensor metadata through the existing observations interface. Shape modes, taps and the complementary latent do not cross that interface. The unchanged adapted semantic host still uses both views internally to produce its deployed native decision. Controlled transfer fitting can use normal complementary directions. A separate learning objective uses known normal classes, actual normal center coordinates and the enhancement's own template assignments. It tests whether normal learning preserves absolute support with and without anchoring to the starting radii.
