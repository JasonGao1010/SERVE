# Improving the original SERVE method

I want to build on the completed SERVE paper and its implementation. The original paper sets out the scientific argument I want to develop further. Its implementation gives me a concrete way to trace how each design choice contributes to anomaly detection. Later models such as Reliability 207 provide comparison evidence.

For each proposed change, start with the corresponding part of the paper. Explain what problem it solves, how the current implementation solves it, and where that approach falls short. Then describe the improvement and what evidence would show that it works.

**Any hand-designed rule is open to revision. Before removing an implementation, demonstrate that its replacement preserves the discrimination it provides.**

## The question behind the redesign

Can a model learn from real observations of known classes to decide whether any one known class can jointly explain a LiDAR point's appearance and physical geometry, given what the sensor could observe and what surrounds the point?

Consider a distant pedestrian. The semantic host might predict a bicycle, and the few LiDAR returns might reveal little about body shape. The point is still an inlier. Conversely, an unknown object remains out of distribution (OOD) even when the host confidently predicts a car.

For a point with true class $y$ and known class set $\mathcal{K}$, the target is

$$
y_{\mathrm{OOD}} = \mathbf{1}\{y \notin \mathcal{K}\}.
$$

Misclassification, uncertainty, low confidence and geometric complexity can inform a decision. None defines the label. The model must be able to reconsider the host's prediction and reject all known classes when none provides an adequate explanation.

## Nine concerns

### 1. Too many decisions are fixed by hand

The original design makes choices at nearly every step. The concern is which choices encode useful physical knowledge and which unnecessarily restrict what the model can learn from normal observations.

| Component | Choices to reconsider |
| --- | --- |
| Appearance | Fixed semantic energy formula |
| Geometry | Handcrafted physical descriptors, scales and neighborhood radii |
| Templates | Reference bank size and number of retrieved neighbors |
| Feature fusion | Which features to concatenate and how to scale them |
| Verification | Prescribed tests of compatibility |
| Calibration | Quantiles, clipping and normalization |
| Spatial aggregation | Neighbor counts, medians and maxima |
| Regions | Partitioning and regional score corrections |
| Reliability | Rules assigning trust to each source of evidence |
| Final score | Prescribed sums, minima and maxima |

### 2. The architecture obscures the common principle

Appearance and geometry detection, reference retrieval, joint distance verification, context prediction, local structure checks, spatial processing and regional corrections accumulated in stages. It is hard to explain how each stage contributes to one decision. I want appearance (A), normal templates (T) and physical geometry (G) to interact within a single model organized around a common known-class explanation.

### 3. Separate fitting weakens joint learning

Independent fits, offline statistics and fixed formulas give different stages different objectives. A better local representation may leave the final anomaly ranking unchanged or make it worse.

Keep the semantic host frozen. Train the anomaly model end to end so that the learning signal can shape its representations, templates, metric and verification together. For each core component, ask what its gradient encourages and whether changing what it learns changes the deployed point scores and decisions.

### 4. Early reduction loses evidence and class identity

A score such as $S = A + G + D + \max(E,C,L)$ illustrates the limitation of combining scalar verdicts. If appearance supports one class and geometry supports another, two strong scores alone cannot tell us whether the evidence agrees on a class.

Keep high-dimensional features and class identities available long enough to test that agreement. Appearance should guide which geometry to check. Geometry should be able to challenge an unreliable semantic prediction. Templates should help explain both observations together. Context and observation quality should influence how much each source counts. Both A and G must retain the ability to discriminate on their own.

### 5. The scientific role of templates remains open

What does a template represent, a class, an object, a local structure or a recurring observation pattern? What justifies the number stored and the number consulted? How can real normal observations teach and update these representations?

The goal is a learnable representation of normal knowledge grounded in real observations. Its added value needs evidence. With A, G and real spatial context held comparable, what distinctions become possible with T that the model otherwise misses? A useful retrieval result alone leaves this question open.

### 6. Observation quality and spatial context require different judgments

Range, sampling density, occlusion, viewpoint, object boundaries and surface orientation affect what the sensor can reveal. Distance compensation, binned statistics, thresholds and fixed neighborhood operations only approximate these effects.

For the distant pedestrian, sparse returns may leave the shape unresolved. The model should learn to distinguish missing evidence from a visible contradiction. It should also learn when neighboring points support the same explanation and when they belong to another object across a boundary.

### 7. Later models still depend on earlier detectors

On Dev-192, Reliability 207 reached **52.08% pooled AP** and detected **131 instances** under the strict budget. Direct Field reached 48.31% and 134 instances. Reliability 207 lost five previously detected instances and gained two. These [development results](results.tsv) make it important to track which detections survive alongside AP.

The dependencies I want to eliminate include inherited detector weights, reference banks and metric spaces, supervision from old anomaly scores, preserved retrieval boundaries and constraints that reproduce earlier behavior.

The new model should establish strong discrimination **before the first optimization update**, using only the frozen semantic host and real normal observations. Starting entirely at random is unacceptable. Independence also loses its value if it costs the capabilities we set out to preserve. Historical detectors remain useful for comparison.

### 8. Training progress can diverge from OOD ranking

Better normal fit, semantic accuracy or structure prediction need not improve average precision (AP). A loss that rewards lower normal scores can fall when every score shifts down by the same amount. The ranking then stays identical.

What learnable signal in real normal observations rewards the distinction between a difficult known example and an observation that no known class explains? How can we select a checkpoint on defensible grounds without assuming that lower normal loss implies higher AP? Both questions remain open. Anomaly teacher distillation and pseudo-anomaly supervision fall outside the intended approach.

### 9. The paper needs a clearer account of what produces the gains

The paper should express the common decision mathematically and explain why each component is needed. Controlled comparisons should separate gains from complementary verification, templates and context from gains due to calibration or post-processing. Claims about transfer across backbones, datasets and sensors need evidence for each setting.

## What a replacement must preserve

| Capability to demonstrate | Implementation to reconsider |
| --- | --- |
| Appearance alone can identify anomalies | Handwritten appearance score |
| Geometry alone can identify anomalies | Heavily engineered descriptors |
| Each source can correct the other | Fixed fusion weights |
| Evidence retains its known-class identity | Handwritten class aggregation |
| Templates capture real normal observations | Static reference selection |
| One class can explain both sources jointly | Prescribed joint score |
| The model can reject every known class | Unjustified rejection thresholds |
| Spatial context can verify a local interpretation | Fixed spatial pooling |
| Trust reflects observation quality | Empirical distance corrections and fixed gates |
| Initial discrimination is strong and nonrandom | Dependence on an earlier anomaly detector |
| Learning uses real normal observations | Anomaly teachers and synthetic anomalies |
| Demonstrated detection performance survives | Accumulating corrective stages |

The ambition is to exceed the existing detection performance while explaining how a single end-to-end model acquires these capabilities independently.
