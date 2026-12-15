# ATGFormer

## Destination and current transition

A single scan of native returns should enter a trainable point Transformer and leave as one scalar per return. Appearance and geometry describe observations at different levels of the same representation. A template is a learned reference for possible normal observations. It must be possible for a template to explain appearance yet fail to explain spatial structure. These roles need no separate alarm decisions. The goal is a joint model whose output is learned through its own deployed graph. A better frozen readout is useful evidence, but is insufficient for this goal.

The [current conversion](#learning-one-scalar-from-points) moves the final decision into the network. It is an intermediate experiment. A model with inherited distance features, hard support relations or a lookup of the original local codes still contains design choices that must be tested for replacement. Do not count a fixed detector plus a residual, three subdetectors under a learned vote, more parameters alone, or an auxiliary loss on an unchanged final score as completion.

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

## What changed after learning?

[Full validation](docs/experiments.md#full-validation-of-the-first-two-experiments) separated combination from prediction. A fixed unit sum of the three calibrated comparisons reaches 52.08% AP. Learning the scene forecast under this sum reaches 52.68%, compared with 50.51% for SERVE. The paired interval on the extra 0.60 points due to learning includes zero. FPR95 increases from 3.55% to 3.77%. Adding directional cross-prediction as an extra score reduces AP by 1.27 points. Replacing local masks by learned region probabilities loses 46 net strict scan-instances relative to that directional model.

These results motivate a direct test of what a local measurement can tell us about *which reference to use*. The normal training losses show that prediction across streams is possible. The verification experiments must still establish why the resulting change in support is useful to anomaly detection.

## Retired discrete pilot

[Revision 7f91f5b](https://github.com/JasonGao1010/SERVE/blob/7f91f5b/idea.md) preserves the full derivations, enrollment identities, figures, counterexamples and controls. The 63-frame pilot evaluated one middle file per validation drive (1,515 positives and 1,887,484 negatives). Continuous host ambiguity achieved 18.4215% AP. Reconstructing channels from bin means reduced it to 3.1412%. Separate-class scoring yielded 0.6467%, a shared class 0.3449%, an independent paired law 0.3951% and the full discrete model 0.2315%. There were no gradient updates. Quantization and the chosen readout lost substantial information. This comparison neither tests a full enrollment corpus nor establishes a general limit for templates. The pilot is retired. Its middle-file population differs from Dev-192 and full validation.

## Working hypothesis after the failure study

The [closest work](docs/related.md) and our own prior attempts make a simple bidirectional feature regressor a weak test. Real surfaces have several compatible appearances. A regression average can be unlike every one of them. The more precise question is whether a visible feature *changes support for the actual normal matches of a withheld feature*, beyond what the surrounding scan already explains.

Let row $j$ be the same normal return in two aligned dictionaries $T_A,T_G$. Recover its two unit vectors from the 128-dimensional joint memory by undoing the stored affine whitening. The original joint distance and four support IDs continue to use the original key with its 16-dimensional learned difference term. Independently define $J_A$ and $J_G$ as the four nearest entries under the respective marginal normal metrics. These sets can differ. They are observed training targets on normal points, with no semantic agreement requirement.

For $V,W$ equal to A,G in either order, compare the context-only forecast $p_0(j\mid N,r)$ of the target W identity with a forecast $p_1(j\mid N,r,V)$ that can also read V through the paired bank. The latter sees neither the target feature W nor its retrieved set as a query. Compute

$$U_{V\to W}=\log \sum_{j\in J_W}p_0(j\mid N,r)-\log \sum_{j\in J_W}p_1(j\mid N,r,V).$$

A positive value means the added observation made the actual target matches harder to explain. Both forecasts use the same target event. An ambiguous set can retain high probability even when its nearest member changes. The two directions are dependent. A and G share a frozen encoder, and the neighboring features also have receptive fields. Withholding one input from a prediction head cannot establish independent sensors or causal absence of the target from the whole network.

Probe three distinct claims.

1. **Predictability.** Does revealing V improve W's forecast on real normal scans beyond context alone? Evaluate log loss on all four target indices and separately the log mass of their set. These objectives differ. A change in sharpness need not improve both.
2. **Correspondence.** Does preserving pairing help over stable rearranged keys with the same number of parameters, actual normal inputs, fixed labels and the same optimizer? Is the contribution still visible after accounting for coarse host predictions and range? No mismatched scan is ever assigned an anomaly label.
3. **Detection.** Does the information reach ranking beyond the paper detector, a fixed additive control, and the same learned context without counterpart information? Report object exchanges, false-alarm burden, confident misses and transfer. A better normal forecast alone is insufficient to establish OOD utility.

The first implementation should make scene prediction, retrieval, center prediction and local-shape likelihood share attention over real references. Its initial parameter state must also represent the full recovered computation. Keep absolute support for each feature stream and the spatial path. Evaluate learned changes independently of breaking the previous one-unit limit on the three contextual checks.

## First complete architecture

![Two-view feature acquisition, absolute support, scene and paired forecasts, regional membership and the two readouts](assets/architecture.png)

The [diagram source](assets/architecture.tex) follows the inference code. The two contextual predictors share the observed surroundings. Only the directional prediction can also inspect one of the two center streams before predicting the other.

The frozen sensor supplies both full scans and sampled normal targets. It runs the two original views, lifts the encoder taps, and computes absolute support on actual LiDAR returns. Its 512 paired rows are real observations. The separate appearance, geometry and shallow-shape memories remain distinct. No nearest-neighbor search is replaced by an approximate learned assignment at initialization.

**Scene query.** Each of the two context widths supplies the occupied face cells in the six signed axis directions. Use the existing 41-to-64 context and range projection for a seed. Lift each face with the corresponding 20 columns, add its direction and scale embedding, and use four 16-dimensional attention heads with an occupancy mask. Empty cells never participate. The scene query is the seed plus a projected message from the faces. Zero initialization of the output projection reproduces the complete context seed while retaining a gradient to that projection. With no faces, the template posterior reduces to the range prior.

**Keys and values.** The fitted reference classifier supplies 512 initial dot-product keys. Add a learned projection of each row's 112 measured coordinates. The posterior reads both normal center features and a distribution over 68 observed local shape codes. Center regression uses the full posterior and the inherited ridge expectation. Shape prediction uses only the observed four joint matches and their posterior weights. The dictionary contribution to center regression starts at zero. Scene, code and feature errors therefore begin with the same numerical meaning as in SERVE.

**Directional queries.** Each query compares one observed stream with its corresponding part of the same entries. The visible query projection starts at zero. Only the opposite set of marginal IDs enters its loss. The base and conditional forecasts initially coincide, so the new log-mass change is exactly zero. The optimizer sees real normal observations, never reference anomaly scores. A matched rearrangement of visible keys tests whether physical pairing helps beyond stable codes and capacity.

The strong initializer uses the original maximum inside the spatial median, with the directional change computed on the live path. Separate fixed and learned readouts preserve attribution when testing the additive hypothesis. The [protocol](program.md) specifies the normal losses, data identities and comparisons. Absolute distances, the hard top-four event, spatial operations, excess clipping and the choice of readout remain inherited or manually specified. The [full parity audit](docs/experiments.md) established preservation on every native validation slot. Evidence for new capability requires the subsequent interventions.

## Learning which neighbors can share evidence

The original appearance calculation accepts every nearby return. Its joint median accepts neighbors only when their predicted category equals the center's. Neither rule uses the size of the observed difference between the two feature vectors. On 49 diagnostic frames of normal sequence 206, 195,353 of 5,795,525 mapped centers had at least one neighbor in a different labeled region within the median footprint. At 30,067 centers these neighbors accounted for at least half of the labeled neighborhood including self. Of 520,965 cross-region edges, only 99 separated two identified instances of the same category. These data support a study of semantic boundaries. They provide little evidence for learning to separate two instances with the same category.

The second attention block takes eight measured relations entering a center. Each describes physical separation in sensor coordinates, range, remission contrast, appearance and geometry similarity and the two host distributions. Four heads compare the relations to each other. A pair at a large depth discontinuity may be ordinary on an oblique surface. It can carry a different meaning when the other neighbors lie together at one depth. The input contains no anomaly score. We learn a probability of shared region using only real labeled normal neighborhoods. The first estimate starts from the geometric mask and the second from the additional predicted-class mask.

### From membership to an order statistic

A neighbor that exists with probability $p_j$ can be included or excluded. Assume the memberships are conditionally independent given the observed neighborhood and always include the center. Sort the scores and consider a selected entry $j$. Count the other selected entries before and after it as $B_j$ and $H_j$. Its expected weight in the conventional median is

$$w_j=p_j\left[\Pr(B_j=H_j)+\tfrac12\Pr(|B_j-H_j|=1)\right].$$

The first term handles odd neighborhood size. The second shares the two middle values for even size. For the maximum, $w_j=p_j\prod_{k>j}(1-p_k)$. Compute the two count distributions by successive Bernoulli convolutions. This gives the expected median or maximum without enumerating subsets and recovers the original operators exactly at zero updates. At the dilation step we take the expected maximum of the previous expected medians. This is a sequential approximation to marginalizing the entire graph with all overlapping neighborhoods. The independence assumption need not hold across points on a surface.

This construction separates two questions. Do normal region labels supply a better estimate of which neighbors are related? Does that estimate improve the spread of anomaly evidence? Only the first question is supervised. The second requires the fixed parent, a pair-only predictor and the separate appearance and joint interventions. No calibration statistic or anomaly threshold can substitute for those controls.

## What the observed normals change

The [first predictive study](docs/experiments.md) supports a restricted interpretation of pairing. On STU 201, after matching the scan, predicted and true classes and range band, appearance and geometry retrieval shared 15.08% of their top-four rows, compared with 10.39% for different points. Yet 57.45% of those normal returns shared no row. The shared table carries information, with substantial room for compatible returns to choose different neighbors.

The learned model also beat a stable rearrangement on both set prediction tasks. On 201, appearance improved geometry set loss by 0.1698 nats overall but worsened it by 0.0686 on thing classes. The opposite direction still helped on these objects. For regions, the two priors converged to almost identical probabilities. The learned A mask retained less cross-region mass than the original A mask, and the learned M mask retained more than its original counterpart. Lower overall predictive risk does not imply that these observations should be treated as equally informative when recognizing an unfamiliar object.

Further work should distinguish a weak normal observation from a genuinely contradictory one. A plausible test is whether normal measurements available *before* seeing a withheld target can predict when its counterpart will improve the forecast. The two observed levels of improvement also need separation. Correctly predicting an acceptable group of normal modes may transfer better than predicting all four individual identities. Any claim of a new detection ability needs matched deployment readouts, including the readout with unchanged evidence and no directional comparison.

## One distribution for the joint matches, appearance, geometry and local shape

The raw reference and shape comparisons in the paper have an exact relationship. Let $\pi_t$ be the scene forecast, $b_t$ its range prior, $J$ the retrieved four joint rows, $k$ the measured local code, $h_t(k)$ its conditional frequency at this range and $b_L(k)$ its range frequency. Then

$$C_{\rm raw}+L_{\rm raw} =
\log\frac{\sum_{t\in J}b_t}{\sum_{t\in J}\pi_t}
+\log\frac{b_L(k)}{\sum_{t\in J}\pi_t h_t(k)/\sum_{t\in J}\pi_t}
=\log\frac{b_L(k)\sum_{t\in J} b_t}{\sum_{t\in J}\pi_t h_t(k)}.$$

This is an identity before normalization, clipping and competition. Applying a maximum to two individually calibrated terms has a different meaning. We can test whether the same posterior can explain additional observations, and whether combining compatible likelihoods preserves the distinct forms of evidence identified in [the original study](docs/serve.md).

Let $a_t(i)$ and $g_t(j)$ be distributions over the two observed marginal dictionary indices given a latent normal row $t$. The target is an index drawn uniformly from each four-neighbor set. Each training point contributes probability mass one, irrespective of how many candidate combinations it permits. The first model assumes conditional independence of the two indices given a shared row and the scene.

$$P(i,j\mid N,r)=\sum_t \pi_t a_t(i)g_t(j),\qquad
P(i\mid N,r)=\sum_t\pi_t a_t(i),\quad P(j\mid N,r)=\sum_t\pi_t g_t(j).$$

For observed sets $I=J_A$ and $K=J_G$, write $a_t(I)=\sum_{i\in I}a_t(i)$ and define $g_t(K)$ analogously. Compare the shared prediction with two independent draws of a normal row at the same scene forecast.

$$U_{\rm shared}=\log\frac{(\sum_t\pi_t a_t(I))(\sum_t\pi_t g_t(K))}{\sum_t\pi_t a_t(I)g_t(K)}.$$

By Bayes' rule this equals the change in negative log mass of $K$ when revealing $I$, and also the reverse change. The two factors are no longer free to predict conflicting changes. The comparison asks whether a *single distribution of explanations* supports both observations. The retrieved marginal sets can be disjoint even at high shared probability. If the scene selects one row with certainty, the two probabilities coincide and this term contributes no evidence. Absolute appearance, geometry and joint support still have to handle a poor fit to that row.

The local code provides a further check. The predicted distribution of $k$ uses the same scene weights, optionally updated by the appearance event, the geometry event, both or the actual joint set. The code is withheld when constructing the predictor. It is computed from related shallow encoder features, so predictive success does not imply physical independence. Test whether combining observations improves a measured third outcome beyond either one in isolation. See the [conditional dependence controls](program.md) and [prior work on multi-view latent variables](docs/related.md).

### How the shared model changes inference

![Two observation laws update the same shortlist for scene and shape verification. The scene expectation also conditions spatial attention.](assets/posterior.png)

The [diagram source](assets/posterior.tex) follows the shared model in [train.py](train.py). All three four-entry sets come from the same return. The query for the scene distribution uses the neighboring face cells and range. Both sensor views still use the full scan.

A measurement can sharpen *which* normal row to test without contributing an extra anomaly score. Let $w_t=a_t(I)g_t(K)$ be the probability of seeing the two measured marginal sets given template $t$. The changed comparisons are

$$C^*=\log\frac{\sum_{t\in J} b_t w_t}{\sum_{t\in J}\pi_t w_t},
\qquad
L^*=\log\frac{b_L(k)\sum_{t\in J}\pi_t w_t}
{\sum_{t\in J}\pi_t w_t h_t(k)}.$$

The event under the prior and scene is identical. If every row assigns the same probability to the observed marginal sets, even if that probability is tiny, both comparisons reduce to SERVE's. If one row assigns much higher probability, its contextual odds and its local shape law carry more weight. This tests whether two *independently informative* measurements can disambiguate the actual joint matches. Rarity of the joint measurement still has its own absolute distance. A global lack of support must remain visible even when relative weights are uninformative.

The key counterexample is a wrong joint shortlist. If all four matches omit an excellent explanation, no relative weighting among them can recover it. [The count experiment](docs/experiments.md) found that using the two marginal sets improved shape prediction within the joint shortlist on all three normal samples. Retaining every row improved the absolute shape forecast further on 201 and CUDAL but hurt the 206 diagnostic. This makes restriction itself a testable question. The first joint optimization retains the original shortlist so its changes are identifiable.

A center-blind scene query predicts the distribution over rows before the actual matches are introduced. Its mean template predicts the center and conditions the edge attention. The center, retrieved identities, shallow code and labeled region relations are all real normal targets. Revealing two sets changes the posterior used to predict the shallow code. The center and edge targets can update the common scene network. An independent-template control uses the same parameterization and supervision, with separate draws for the observed identities. This tests an explicit probability factorization, beyond whether a larger network improves a score.

### Evidence outside the shared encoder

[Registered normal surface measurements](docs/experiments.md#does-a-shared-template-predict-another-scans-surface-geometry) support a narrower claim than the local-code comparison. The paired observation predicts more of a later surface than the two surrounding category modes and the range band alone. Geometry accounts for most of this advantage. Given G, the contribution from A is small on 201 and adverse on 34. Using both within the original joint shortlist helps on both drives.

The direct orientation moment measured on the first scan has much lower error than any categorical forecast. The next question is whether normal observations can distinguish repeatable surface detail from viewing and sampling variation *within* the same semantic and template context. A useful geometry field should preserve real detail that the reference bank omits. Its expected reliability needs independent evidence. The repeat study did not measure the consequences of changing the anomaly score.

A [controlled filtering experiment](docs/experiments.md#which-neighbors-improve-a-later-geometry-prediction) separated how much to pool from which neighbors to use. Adaptive estimates of the later observation outperform a common weight in both drives. The identities picked for extra weight help on STU 201 and hurt on CUDAL 34 overall, with more consistent results at labeled boundaries. Do not use a successful prediction of surface orientation as a direct justification for pooling anomaly evidence. An observation can be informative about sensor sampling and still carry little information about semantic membership.

### What was learned from all sixteen pairs?

[Experiment 3](docs/experiments.md#experiment-3-on-real-normals) improved probability mass on the observed sets by 0.169 nats on 201. It also made the distribution inside the set less uniform, with 0.217 nats more conditional divergence from a uniform draw. Together these imply a loss of 0.048 nats per pair, violating one of the two original criteria. The local code improved by 0.046 nats on 201 and only 0.002 on transfer when the observed sets were used. The product model can improve one aspect of prediction and harm another. Uniform probability over combinations is a training convention. A separate scan can supply actual subsequent measurements.

The [full comparison](docs/experiments.md#full-validation-of-experiment-3) isolates a consequential difference. The shared model reached 52.26% AP. Keeping the same weights and withdrawing the update that couples observations reached 53.10%, with 523 additional strict point detections but 11 fewer scan-instances. An independently fitted control reached 53.14%. Both paired AP intervals against shared include zero. Much of the gain over the original 50.51% comes from unknowns that SERVE already surfaces at intermediate budgets. Future attention should allow several explanations at one point. A single network need not force all measurements to select one identity.



## How much should the verifier trust the retrieved rows?

Suppose the first scan retrieves the four normal returns $J$ on the side of a vehicle. A slightly different sampling pattern might return two of them and two others. A fixed shortlist gives probability zero to any of the other 508 rows when explaining local shape. Changing which points are nearest would also change absolute support. We can separate those decisions.

Let $b_t$ be the normal range prior, $\pi_t$ the scene forecast and $q_t$ a distribution over the same row identities inferred from the center. The untrained center forecast is the prior restricted to $J$. Write

$$
q^0_t=\frac{b_t \mathbf 1(t\in J)}{\sum_{s\in J} b_s},
\qquad
R=\sum_t q_t\frac{\pi_t}{b_t},\qquad
p_t=\frac{q_t\pi_t/b_t}{R}.
$$

Then the two original raw comparisons are precisely

$$C=-\log R,\qquad L=\log b_L(k)-\log\sum_t p_t h_t(k)$$

when $q=q^0$. This follows by cancellation. For the [shared model](#how-the-shared-model-changes-inference), multiply $q^0_t$ by $w_t$ and renormalize. The same equations give $C^*$ and $L^*$. The center and scene therefore each predict normal reference identities. Their agreement is evaluated relative to how often a row is expected at this range. A frequent row carries less evidence of agreement than a rare one with the same forecast probabilities. A scene equal to the prior makes $R=1$ for every center. Agreement alone cannot detect a point far from all rows, hence the need for absolute distances.

This identity was checked using all 2,048 sampled centers of STU 206/000001. In FP64 the largest differences in $C$ and $C+L$ were $1.17\times10^{-15}$ and $2.66\times10^{-15}$. The algebraic form differs from the original FP32 evaluation by up to $6.55\times10^{-7}$ in the raw terms. A deployed conversion must retain the arithmetic of the original reduction for the hard limit.

### A measured prediction beyond the current set

For a uniformly chosen member of the next observed four matches, the empirical probability of staying inside the current four is $y=|J\cap J'|/4$. This outcome requires a second observation only during fitting or evaluation. The proposed attention predicts a retention probability $\gamma$ and two conditional distributions. Put

$$
q_t=\gamma\, q^{\rm in}_t + (1-\gamma)\, q^{\rm out}_t,
\qquad
q^{H}_t=\frac{\mathbf{1}(t\in H)b_t\exp u_t(X)}
{\sum_{s\in H} b_s\exp u_s(X)}
$$

where the two sets $H$ are $J$ and its complement. Learn a continuous compatibility $u_t(X)$ from the first observation. At $\gamma=1$ and $u=0$ the reference calculation is recovered. The four joint IDs, bank order and $D$ never change. Holding $\gamma$ fixed while changing the two distributions separates how much to trust the present set from which other explanations to consider.

Predicting $y$ is identifiable from genuine normal pairs. Whether independent scene evidence improves that forecast is an empirical question. A distribution near the prior can suppress both useful and spurious conflicts. The [prior-adjusted product](docs/related.md#comparing-two-forecasts-for-the-same-row) is an exact rewrite at initialization. Its interpretation as a likelihood ratio after learning additionally requires calibrated posteriors for one variable, a common prior and conditional independence of the observations. The shared sensor and spatial correlations threaten all three. Test the two individual forecasts, their normalized combination and a held-out shape measurement separately. No correspondence accuracy by itself establishes a gain in anomaly ranking.

## Experiment 4. Predicting the next observation from the current scan

On real registered returns, [the three-set product](docs/experiments.md#predicting-a-later-normal-retrieval) improves the probability of covering the next set and hurts individual ID prediction relative to J alone. Yet A and G each help predict *how much* of that set will stay. The joint first ID persists on only 38.36% of STU 201 pairs. This is evidence for estimating conditional probabilities directly. A detector that trusts all four equally on every observation discards measurable information.

**The prediction unit is a normal memory row observed again at the same surface.** It is defined by the frozen sensor. It is neither a physical point track nor a ground-truth category. The target is drawn uniformly from the four measured matches on a registered second scan. The estimator sees the first observation only. Static nearby surfaces are overrepresented in the training correspondences, and the temporal offset differs between datasets. Preserve learning on the entire normal training sample for the measurements available without registration.

The center predicts $\gamma$ with the range and both streams' standardized features, distances to the four paired rows, within-set dispersion and overlap with marginal retrievals. The first equation below starts at one. The two remaining queries distinguish competition *among* current matches from the less constrained alternatives outside. For the 125-vector $x$ and standardized normal row $z_t$,

$$
\gamma=e^{-\rho}+(1-e^{-\rho})\sigma(x^\top w+c),\quad \rho\geq0,\qquad
u_t^H=\frac{(x^\top W_H)z_t}{\sqrt{112}},\quad H\in\{J,\bar J\}.
$$

Here $\rho,w,c,W_H$ all start at zero. At initialization the two restricted softmaxes reduce to the inherited prior renormalized within their sets. The center places all mass on the current set. No learned weights replace the ordered retrieval or its distance. The second query trains even when its evidence has zero initial influence, since its supervised task is conditional on the later ID falling outside J.

The scene independently predicts the same target from the twelve neighboring cells and range. Its attention supplies a shared normal reference for three tasks. It predicts the complete feature vector, sends a template message to the eight spatial relations and combines with the center to explain the withheld local code. The shape likelihood trains both predictors through the prior-adjusted posterior. There is no label for agreement or anomaly. A useful reliability estimate could keep a repeatable conflict visible and reduce suspicion of an unstable one. It could also erase real anomaly evidence. Normal prediction and detection comparisons answer different questions.

For set $H$, use the unnormalized center log weight $v_t=\log b_t+u_t^H$. Define $C_H=\mathrm{LSE}_H(v)-\mathrm{LSE}_H(\log\pi+u^H)$ and $\ell_H=\mathbb E_{\mathrm{softmax}_H(\log\pi+u^H)}h_t(k)$. Then

$$v_{\rm out}=(1-\gamma)e^{C_J-C_{\bar J}},\quad
d=\gamma+v_{\rm out},\quad C=C_J-\log d,\quad
L=\log b_L(k)-\log\left(\ell_J+\frac{v_{\rm out}}{d}(\ell_{\bar J}-\ell_J)\right).$$

At zero updates the correction to each inherited term is exactly zero under the original FP32 reductions. In a calculation on 2,048 real training returns, the two-set formula matched a direct dense prior quotient within $1.34\times10^{-15}$ in FP64 at both limiting masses and at intermediate values. This identity does not establish that multiplying the two fitted forecasts is appropriate. The combined forecast must be compared with the center and scene separately.

## Learning one scalar from points

![Candidate point encoder, references, shared energy decoder and normal training signal](assets/energy.png)

The [computation diagram](assets/energy.tex) follows the candidate in [train.py](train.py). The historical detector is used for evaluation comparisons only.

### What can be initialized exactly?

Retain the semantic encoder weights and the two native views, then allow both backward passes to update one shared encoder. The point features, learned shape residual, semantic probabilities, neighboring cell observations and continuous support measurements enter one value projection. The measurements include absolute distances to learnable keys in three spaces, feature prediction error, the scene probability of the measured set, and its support for a local observation. The scalar inputs have learned offsets and widths. A dense maxout projection maps the entire token to three value channels. The channels need no assigned meaning after conversion. No old alarm, teacher score or sum of branch decisions is an input.

Both spatial layers use all nine edge addresses. In each channel let $u_i$ denote the token, $x_j$ the neighbor value and $b_{ij}$ a sum of [rank embeddings](docs/related.md#spatial-order-as-an-initialization-for-attention). Compute

$$
l_{ij}=\frac{Q(u_i)^\top K(u_j)}{\sqrt{16}}+b_{ij},\qquad
w_{ij}=l_{ij}+\frac{1-\sum_k l_{ik}}{9},\qquad
x'_i=\sum_j w_{ij}x_j.
$$

The conversion writes the historical ranks into embedding weights. Content can attend outside the inherited support from the first update. Two learned affine projections of the scan quartiles give offsets and widths, followed by one learned scalar projection. At initialization the same decoder can realize either the paper or the fixed additive control by changing a single tensor. Neither mode is a runtime switch. We must verify both on raw data.

[Both initial states passed the live comparison](docs/experiments.md#raw-point-inheritance). In each case all 22,825,494 return scores and all ordered row IDs agreed with the corresponding anchor. The 13,233,888-parameter candidate includes the original adapted encoder as trainable weights. This does not yet establish a benefit from updating it.

### Which parts remain transitional?

An inherited kernel and a learned computation are different claims. The current graph still constructs the eight measurements, uses a discrete choice of semantic view, nearest reference addresses, local codes and cell widths. The relation features include fixed 1 m and 0.25 m radii and a predicted class comparison. The graph also carries a fixed residual precision, prior frequencies, scan quartile locations and a nine-return neighbor list. The gradients through selected values cannot differentiate a switch of address or rank. Even a successful update does not remove these choices. The next simplification should remove dependence on special-purpose measurements and support relations, controlling for the information, capacity and initialization lost in doing so.

### Can real observations train the score?

An unlabeled energy level is not identified by class cross-entropy alone. Its common offset cancels in a softmax over known categories. Test whether a higher score can predict the loss of a normal explanation at a registered later observation of the same physical area. Use the fraction of four later rows outside the first set. Measure the change of a physical directional moment independently of all embeddings. Range and actual category can affect both outcomes and must be controlled during this analysis. These observations do not make a changing normal return an unknown. They also exclude unmatched returns and moving objects. A model may get better at predicting change and worse at detecting unknowns. Keep the tests separate.

The [measured answer](docs/experiments.md#controlling-normal-change-within-one-scene) rules out these two changes as direct targets under the registered links. Predicting where replacements occur within one scan adds no benefit beyond the host margin on either unseen normal route. A temperature driven by the score also hurts true class likelihood relative to margin alone. The observation that a normal surface changes does not say which observation was poorly explained. The network can already backpropagate from its scalar to the encoder. It still needs a supervision strategy that distinguishes support for a normal measurement from its instability.

## A score that need not reveal which known class was observed

The [normal observations](docs/experiments.md#dependence-of-the-scalar-on-known-categories) show why a known-class mistake cannot substitute for a true membership label. On the 201 sample, the semantic encoder correctly classified 404 of 419 person points. Yet 198 of those correct classifications occur in the highest-scoring one percent of all known returns. On 34 the same broad class dependence appears with a different mix of terrain and vegetation and no sampled person points.

If a detector is well calibrated across normal classes, then an observed inlier's category should tell us little about its score. This is a design hypothesis. It is stronger than the definition of semantic novelty. Observation quality and natural variability might make perfect invariance undesirable. We can test the hypothesis directly without ever labeling one normal return as an anomaly or prescribing an output value for it.

At each update sort the **current** scalar predictions within each known category of the scan. At quantile $u$, let $Q_c(u)$ be the score of category $c$, $p_c$ its share of known points and $\bar Q(u)=\sum_c p_c Q_c(u)$. Train by the single loss

$$
\mathcal L = \frac{\int_0^1\sum_c p_c (Q_c(u)-\bar Q(u))^2 \,du}{\operatorname{Var}(s)} .
$$

Only the order of actual observations and their known labels is needed to form the groups. The numerator measures variation among the class distributions at every quantile. A constant shift of one class accounts for much of the observed effect. The remaining difference in distribution shapes also exceeds a control matched on scan, range and semantic correctness. The denominator prevents solving the loss by shrinking all scalar outputs. No semantic class is used to look up a correction at inference. A single forward pass predicts the point score.

The construction has [precedents in transport and anomaly detection](docs/related.md#normal-scores-and-class-coverage). Its value here depends on more than the inlier experiment. Because the loss is indifferent to orientation, the initial ranking matters. Adding meaningless spread within each class can also reduce the ratio. The [registered comparison](program.md#experiment-6-learning-a-class-independent-inlier-score) checks whether the whole point Transformer changes the support of known observations more effectively than its output layers alone, what happens to the original semantic and geometric measurements, and which unknown points or objects are lost.

## What should a template represent?

The [known-return comparison](docs/experiments.md#enrollment-coverage-of-actual-known-returns) distinguishes two properties of a bank. Some normal directions need an opportunity to occur among the keys. Others already have a nearby measurement even when its source has a different name. For instance, the original 512 contain no person. With 68 additional actual measurements on 206, equal enrollment by available class raises the nearest same-class fraction for person returns on 201 from zero under uniform draws to 94.09%. For known points misclassified by the host, equal enrollment *reduces* agreement on both routes although the fourth distance decreases. A test-time veto by semantic identity would conflate coverage and correctness.

This motivates distinguishing the amount of support a normal observation supplies from the address of its closest key. We need to learn how a measured template changes the explanation of a query, keep the supported result at initialization and allow training to redistribute influence. The directional probe omits whitening and the scene prediction. Whether such redistribution is useful in the complete network is an open question.

The [controlled fit](docs/experiments.md#influence-of-a-measured-reference-on-each-query) put mass on genuine additional keys. A zero mass can receive a derivative under an integral over the ordered distances. Projecting a parameter back to its feasible domain allowed all four person keys to recover on held-out person observations. A projection that also depends on the query underperformed a constant per-key fit in this control. The key distinction is between **which normal observations are available** and **how they enter a comparison**. Increasing model size by adding another query network for this scalar did not solve the problem. The next test needs to retain the actual measurement units and use the same learned operation for comparisons that the detector previously computed separately.
