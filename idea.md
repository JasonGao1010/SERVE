# ATGFormer

## Which ability must transfer?

A convincing car prediction and a familiar local shape can still occur on an unknown object. Conversely, an unusual view of an ordinary car, even one misclassified as a truck, is a negative. The target is true membership in the known categories. STU raw label 2 marks an unknown, 0 is ignored and every other valid nonzero code is an inlier. Some inliers lack a fine semantic category. Neither host confidence, context plausibility nor agreement between two branch labels defines membership.

The [revised SERVE paper](https://github.com/JasonGao1010/Anomaly/blob/c9efd0b/paper/serve.tex) and [deployed detector](https://github.com/JasonGao1010/SERVE/blob/6469daaf/train.py) motivate three separate questions.

1. How well does the observed return match known appearance and geometry, including their absolute support?
2. Which normal exemplars explain the *joint* measurement? Would the neighbors have predicted those same exemplars? Does their local shape distribution explain this return?
3. Can we distinguish contradictory measurements from uninformative ones without losing isolated or previously confident unknowns?

The third question remains open. A class-consistency test alone cannot reproduce the first two computations. The [experimental protocol](program.md) separates recovery, controlled measurement, mechanism design and learning.

## The deployed reference

For each nonempty XYZ slot, the host processes the original scan and a half-turn with a half-voxel offset and within-voxel means. Both use the same frozen weights. The less ambiguous semantic energy vector supplies the point class and scene probabilities. Native appearance is a continuous 48-vector. Geometry uses the concatenated, separately normalized 72, 144 and 252 channel encoder taps padded to 504, a head trained on angular distributions of real normal points, and a learned two-view correction. The head replaces decoded input by a learned-population constant. Geometry still shares a semantic backbone. The shallow code uses an earlier tap and local measurements.

Let $B(x;q)=\mathrm{clip}((x-q_{.99})/(q_{.75}-q_{.25}),0,1)$. Each use has its own normal calibration. The final score in native return order is

$$S=A+G+M\left(D+\max(E,C,L)\right).$$

| Component | Actual computation | What a removal tests |
| --- | --- | --- |
| A | Standardized semantic ambiguity plus standardized fourth-smallest paired RMS distance to the same appearance prototype, aligned to native units. Divide by interpolated range spread, take a local median within 1 m then a maximum within 0.25 m, and normalize by scan median and IQR. | Semantic uncertainty, reference coverage and spatial extent are entangled here. Recompute the downstream spatial operations for each constituent. |
| G | Larger of two bounded excesses, distance to the nearest normal geometry prototype and Gaussian energy of a fine-scale residual predicted from coarse taps and geometry. | Geometry novelty versus unexpected fine detail. A max can mask useful but correlated channels. |
| D | Nearest distance in a whitened 128-dimensional space comprising normalized appearance, normalized geometry and a 16-dimensional difference of learned scene projections. Retrieve the four distinct nearest bank IDs in order, breaking ties by bank index. | Absolute joint support. A normal template can be the nearest while remaining very far away. |
| E | Squared prediction error for the normalized 112-dimensional center feature from neighboring semantic mixtures and occupancy, followed by $B$. | Whether the neighbors predict the feature itself. |
| C | Apply $B$ to the log ratio of range-prior mass to neighbor-conditioned mass on the same four retrieved identities. | Whether this particular set is less plausible in context than its marginal frequency suggests. |
| L | Apply $B$ to the log ratio of range frequency of the observed shallow code to its frequency under the four posterior-weighted reference distributions. | Whether the local shape agrees with the actual joint matches. Conditional and marginal code counts are smoothed. |
| M | Median over self and up to eight other returns within 1 m with the same predicted class. All three local operations use the first eight of the original 32-neighbor search. | Whether evidence is locally coherent. Mixed boundaries and small objects can lose real alarms. |

Each bank has 512 entries. Appearance and geometry use learned normal prototypes with different sampling and metrics. Joint entries correspond to actual rows from eight normal fitting scans. The two neighborhood scales use occupied face neighbors at 0.75 and 2.25 m. Each of six adjacent cells casts one vote, regardless of point count. The query cell is excluded from the pool. Neighbor features still come from a full scan at inference. A subset of the historical fitting views masked whole cells before encoding. Empty neighborhoods remove the learned correction to the range prior for C. E and L have different behavior under missing context.

The label “template” therefore has several meanings here. The appearance bank estimates a local radius. The geometry bank estimates nearest support. A joint entry has an identity that links feature distance, scene probability and shallow shape. An experiment about identity should hold feature distances, neighborhood inputs and capacity fixed. An experiment about neighborhood information should hold the retrieved identities fixed.

## Evidence inherited from the paper

The [paired analysis and tables](https://github.com/JasonGao1010/Anomaly/tree/c9efd0b/paper) report 34.26 AP for A, 43.30 for A+G, 46.57 with aggregated D, 50.81 with D+C and 50.51 with D+max(E,C,L), on the same 1,960 validation scans. The sequence-paired gain of adding reference support to distance was 4.24 AP points with a 95% interval of [2.91, 5.47]. Once feature prediction was present, the reported gain was only 0.41 [−0.24, 0.68]. These are different comparisons. A full system can recover additional objects yet lower precision at some ranks. The data were exposed during historical development.

## New measurements on the recovered baseline

On [Dev-192](docs/serve.md), the recovered model matches the original AP of 45.669073% and all three historical operating counts. Replaying the full formula using archived intermediates recovers every float32 point score. Appearance, geometry and context supply distinct information, yet they also block one another. At the original strict cutoff 2,841 of the 4,894 misses could never exceed it if A and the remaining score caps were fixed. Holding both A and G fixed makes 3,783 unreachable. The analogous counts at the historical normal threshold are just 83 and 413. Scientific conclusions therefore depend strongly on the operating point.

A complete-success criterion must account for two questions. Can a learned model recognize familiar normal variation that produces several alarms together? Can it surface unfamiliar structure despite an individually confident host? A change in calibration alone can change the number of detections at a threshold. Use paired ranks and matched alert budgets in addition to the fixed normal cutoff. Inspect the return identities and the scan-instances exchanged.

## Retired discrete pilot

[Revision 7f91f5b](https://github.com/JasonGao1010/SERVE/blob/7f91f5b/idea.md) preserves the full derivations, enrollment identities, figures, counterexamples and controls. The 63-frame pilot evaluated one middle file per validation drive (1,515 positives and 1,887,484 negatives). Continuous host ambiguity achieved 18.4215% AP. Reconstructing channels from bin means reduced it to 3.1412%. Separate-class scoring yielded 0.6467%, a shared class 0.3449%, an independent paired law 0.3951% and the full discrete model 0.2315%. There were no gradient updates. Quantization and the chosen readout lost substantial information. This comparison neither tests a full enrollment corpus nor establishes a general limit for templates. The pilot is retired. Its middle-file population differs from Dev-192 and full validation.
