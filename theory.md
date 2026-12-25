# What does a normal return retrieve?

[Overview](README.md) · [Implementation](src/model.py) · [Ablations](results.md)

The memory stores 512 prototypes built from normal scenes. For point $i$, the frozen encoder and memory return four distinct prototype indices $J_i$. A distance score measures fit. The reference score asks how probable this particular set of indices is in the observed scene.

## The query return

<p align="center"><img width="460" src="assets/query.png" alt="A road obstacle viewed from a camera and in a LiDAR scan. The same return is circled in both views."></p>

*STU sequence 125, frame 16. A road obstacle produces a return that the semantic encoder calls a car. The camera provides visual context for the reader. The model uses LiDAR alone.*

The [method figure](assets/method.png) traces this point through the memory and the context predictor. The four retrieved prototype IDs are 309, 459, 291 and 29.

## Predicting identities from the neighborhood

For each of two grids (0.75 m and 2.25 m), `surrounding_context` excludes the center cell and visits the six face neighbors. It averages the 19 class probabilities within each occupied neighbor, then gives each occupied cell one vote. A dense patch of road therefore cannot outweigh a sparse adjacent cell purely through point count.

Each scale contributes 19 class averages and an occupied-face fraction. Concatenating both scales gives $h_i\in\mathbb{R}^{40}$. The predictor adds log-scaled range $r_i$ and uses a 64-unit GELU layer to correct a fixed log prior over the 512 entries. The prior counts references by range band with one pseudo-count per entry. Band boundaries are 10, 20 and 35 m.

On normal fitting scans the four identities share the target mass equally. With $p_\theta$ the conditional distribution, the per-point objective is

$$
\mathcal L_i=-\frac{1}{4}\sum_{j\in J_i}\log p_\theta(j\mid h_i,r_i).
$$

## Scoring a retrieved set

Inference evaluates the probability of retrieving *any* member of the observed set. `ConditionalReferences.surprise` sums the probability mass before taking logarithms.

$$
c_i=\log\frac{\sum_{j\in J_i}p(j\mid B_i)}
                   {\sum_{j\in J_i}p_\theta(j\mid h_i,r_i)}.
$$

Here $B_i$ is the range band. A rare identity can still be a good match for its surroundings. If neither grid has an occupied neighbor, the correction is zero and the two distributions coincide. Center-cell exclusion applies to the neighborhood average. The underlying semantic features still come from a full-scan encoder.

## Combining evidence

The detector compares appearance $A$, geometry $G$ and joint memory distance $D$. Three calibrated signals compete for one additional contribution.

- $E$ measures the error in predicting the joint feature from neighboring semantics.
- $C$ measures the excess of the reference discrepancy $c_i$.
- $L$ tests whether the local shape agrees with the retrieved references, weighted by their conditional support.

`normal_excess` subtracts the normal 99th percentile, divides by the normal scale and clips to $[0,1]$. With $\mathcal M$ denoting the spatial median, the final readout is

$$
s_i=A_i+G_i+\mathcal M_i\left(D+\max(E,C,L)\right).
$$

The median includes the query itself. Among its eight nearest other returns, only those within 1 m with the same predicted class contribute. This ordering matters at class boundaries. An isolated return keeps its own score.

![An ordinary sidewalk return and an obstacle produce different patterns of disagreement between feature prediction and reference support.](assets/cases.png)

*The sidewalk boundary on the left is hard to predict in feature space even though its retrieved entries fit the scene. On the right the obstacle has a small residual but weak reference support. These cases motivate the separate readouts in [Table 2](results.md#readout-comparison).*
