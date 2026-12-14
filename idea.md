# ATG-Transformer

**Working name.** ATG stands for Appearance, Template and Geometry. The architectural question is how attention among these three sources of evidence can help determine whether a single known class explains a LiDAR point. The token definitions and attention pattern remain open.

## Original motivation and performance reference

I want to build on the completed SERVE paper and its implementation. The original paper sets out the scientific argument I want to develop further. Its implementation gives me a concrete way to trace how each design choice contributes to anomaly detection.

For incremental changes, start with the corresponding part of the paper. Explain what problem it solves, how the original implementation solves it, and where that approach falls short. Then describe the improvement and what evidence would show that it works.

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

### 7. Strong initialization from normal observations

How can the frozen semantic host and real normal observations give the revised model strong discrimination before the first optimization update? The initialization should preserve the original method's ability to assess appearance and geometry separately and to test whether both support the same known class.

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
| Initial discrimination is strong and nonrandom | Fully random initialization |
| Learning uses real normal observations | Anomaly teachers and synthetic anomalies |
| Demonstrated detection performance survives | Accumulating corrective stages |

The ambition is to improve on the original SERVE method's detection performance while explaining how a single end-to-end model acquires these capabilities independently.

## Can ATG stand on its own?

An independent derivation is worth pursuing. Replacing the original detector remains conditional on evidence. This section derives a candidate from the task and the available supervision. The original method supplies a performance comparison only for this candidate.

### What AP requires

Let $X=(A,G,H)$ be the observed appearance, geometry and acquisition context, $Y=1$ mean semantic OOD, $\rho=P(Y=1)\in(0,1)$ and $p_y$ denote the class-conditional densities of $X$. For an alarm region with recall $r$ and false positive rate $f$,

$$
P(Y=1\mid\mathrm{alarm})=\frac{\rho r}{\rho r+(1-\rho)f}.
$$

At each fixed recall, the region with the smallest normal mass maximizes precision. Taking points in descending order of $p_1/p_0$ achieves this for population distributions with randomization at ties. To see why, let $B$ be the likelihood-ratio superlevel set at $t>0$ and $C$ any set with equal recall. Then $(1_B-1_C)(p_1-tp_0)\ge0$ pointwise. Integrating gives $P_0(B)\le P_0(C)$. Thus one ordering optimizes the whole population precision-recall curve. This argument does not predict finite-sample AP.

**Identifiability.** Let two observable states have identical normal mass. Two possible unknown populations can concentrate entirely on opposite states. The normal training distribution is identical, yet the optimal rankings reverse. The true semantic label can differ for identical sensor features. No normal-only loss can identify the optimal ranking for both populations. See also [Fang et al.](https://arxiv.org/pdf/2210.14707) for distinct PAC learnability results and [Nalisnick et al.](https://arxiv.org/pdf/1810.09136) for empirical likelihood failures.

**A checkable sufficient condition.** For the [pooled step AP evaluator](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/vendor/stu/compute_point_level_ood.py#L52-L64), suppose a complete score threshold attains recall $r$ and FPR $f$. Put $b=(1-\rho)f/\rho$, using the actual eligible population. Every earlier threshold with recall $u$ has precision at least $u/(u+b)$. The right-endpoint AP sum through $r$ dominates the integral of this increasing function, including grouped ties. Later contributions are nonnegative. Hence

$$
\mathrm{AP}\ge r-b\log(1+r/b),
$$

with limit $r$ at $b=0$. For illustration only, $\rho=0.001$, $r=0.8$ and $f=0.0001$ imply AP of at least 58.04%. This is a sufficient condition on measured behavior, not a forecast or a proposed operating threshold. Failure to reach the bound does not rule out high AP.

### Deriving the block from a normal observation model

Use a fixed measurement space for the first derivation. Let $a$ be frozen point features and $g$ a vector of local metric observations. Let $h$ describe observable acquisition conditions and context. Spatial attention can encode neighboring evidence in $h$. Exclude the target measurements from the conditioning path to prevent copying. Overlap through the host receptive field still needs an explicit control. Treat missing geometry as unobserved and include its availability in $h$.

A template $j$ has a known class $c_j$ and represents a paired normal mode. Start from real normal pairs, estimating weights and scales from other observations. A context query over template keys produces normalized prior weights $\pi_j(h)$. Assume conditional independence of the two measurements given the mode and context as a first, falsifiable approximation. A shared latent mode still induces dependence after marginalization.

$$
p_\theta(a,g\mid h)=\sum_j\pi_j(h) f_j(a\mid h) g_j(g\mid h).
$$

Here $f_j,g_j$ are normalized densities. A concrete starting family uses diagonal Gaussian emissions with strictly positive variance floors. Include the log determinant as well as the squared distance. Integrating an unobserved channel gives a factor of one under the specified conditional model. Conditioning on the mask deliberately leaves its prevalence unscored. Test for residual dependence within modes and for loss of diagnostic information through conditioning.

Set $l_j=\log\pi_j+\log f_j+\log g_j$. Then $\operatorname{softmax}(l)_j$ is the posterior responsibility of template $j$ and $\operatorname{logsumexp}(l)$ is the joint conditional log density. Summing responsibilities by class preserves alternative known explanations. With appearance alone, the weights $w_j^A\propto\pi_j f_j$ select a **distribution** over geometry,

$$
p_\theta(g\mid a,h)=\sum_j w_j^A g_j(g\mid h).
$$

The reverse direction follows by symmetry. Thus cross-attention can retrieve a multimodal prediction. A weighted mean alone loses this information. The two directions factorize the same joint likelihood. Adding both joint factorizations as independent evidence double counts it.

### Exact separation of individual and shared support

Write $p_A,p_G$ for the model marginals at fixed $h$, and $w_j^G=\pi_jg_j/p_G$. With positive priors and densities,

$$
C=\frac{p_\theta(a,g\mid h)}{p_Ap_G}
=\sum_j\frac{w_j^A w_j^G}{\pi_j}.
$$

This identity follows by substitution. For a reference density $q=q_Aq_G$, a candidate score is

$$
S=\log\frac{q}{p_\theta}
=\log\frac{q_A}{p_A}+\log\frac{q_G}{p_G}-\log C.
$$

The decomposition fixes the relative coefficients algebraically. The overlap $C$ measures dependence relative to independent marginals. A large value can arise from a shared rare mode even when both measurements fit poorly. Keep the marginal terms. To isolate the value of template identity beyond class identity, replace the joint by $\sum_c P(c\mid h)p_A(a\mid c,h)p_G(g\mid c,h)$ using the same fitted marginals. This preserves class agreement and removes within-class pairing.

**Explicit assumption about unknowns.** A first reference could use separate broad single Gaussians fitted to the pooled normal measurements within acquisition conditions. This is an inductive bias about diffuse alternatives, not an estimate of the unknown population. The ratio is population-optimal if the resulting ordering matches $p_1/p_0$, for example under correctly specified densities, $p_1(a,g\mid h)=q$ and equal context distributions across labels. Otherwise context shift, scarce normal classes or coherent unknown objects may reverse it. A reference equal to $p_Ap_G$ would discard both marginal signals. [Ren et al.](https://arxiv.org/pdf/1906.02845) use a different background construction. No perturbed training examples are required here.

**Constructive example.** At fixed context, let two binary measurements each be uniform under both labels. Normal observations are equally split between $(0,0)$ and $(1,1)$, unknowns between $(0,1)$ and $(1,0)$. Every single-modality score has population step AP equal to prevalence. A two-template model with equal weights and independent bit-flip noise $0<\epsilon<1/2$ around each normal pair assigns greater mass to each agreement than each disagreement, since the difference is $(1-2\epsilon)^2/2$. With a uniform product reference the ratio ranks all unknowns first, giving AP one. If unknowns have the same joint law as normals, every score has population AP equal to prevalence. Both examples are mathematical illustrations.

### What can be trained and what must be tested

Fit the joint model by normal negative log likelihood. With exact class labels, sum only the terms for the observed class in the joint density of class and measurements. Marginalize compatible classes for coarse labels under an appropriate observation model. The expected conditional NLL equals conditional entropy plus an expected KL divergence for fixed measurements. This justifies density fitting within the model family. It gives no guarantee on unknown ranking. Train attention and density parameters jointly. A freely trainable measurement encoder can collapse the observations. Extending the guarantee requires an invertible change of variables with its Jacobian or a normalized decoder over fixed targets.

Keep training references separate from queries by acquisition group, including alternate views. For a first comparison hold the measurements, priors and reference distribution fixed. Compare independent marginals, shared class and shared template. Examine unseen normal likelihood, rare-class false alarms, low-FPR recall, full pooled AP and sequence variation. Use real unknown labels for evaluation only. If template pairing improves normal fit alone, its OOD utility remains unproven. If the new score cannot preserve the original performance under matched evaluation, the independent replacement has not earned adoption. No experiment or protocol change is implied.

## Attention design notes and earlier hypotheses

Consider a point on an unfamiliar object. Its appearance may favor a car over every other class. Its geometry may be unlike any car observed during training. A useful attention layer must retain enough information to ask both which explanation wins and how well it fits.

### Design principles from existing models

| Model and source | Mathematical design choice | Implication for ATG |
| --- | --- | --- |
| [Transformer, Sec. 3.2](https://arxiv.org/pdf/1706.03762) | Separate matching keys from transmitted values. Scaling by $\sqrt{d_k}$ controls dot-product variance under unit-variance, independent components. | Choose the scale for the actual metric. Keys can encode descriptors while values carry the paired evidence to inspect. |
| [ViT, Sec. 3.1](https://arxiv.org/pdf/2010.11929) and [implementation](https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_vit.py) | Project patches into tokens, encode position, then update the state through pre-normalized attention and MLP residuals. | Keep point identity through the block. Normalize the update path while retaining the original observation for comparison. |
| [Point Transformer, Eq. 3](https://arxiv.org/pdf/2012.09164) and [implementation](https://github.com/POSTECH-CVLab/point-transformer/blob/master/model/pointtransformer/pointtransformer_seg.py) | Local vector attention uses relative position in both the weights and the messages. | Relative metric offsets can affect both which neighbors matter and what surface geometry they convey. A stored reference from another scan has no such local offset. |
| [Deformable DETR, Eq. 2](https://arxiv.org/pdf/2010.04159) and [BEVFormer, Sec. 3](https://arxiv.org/pdf/2203.17270) | Queries specify where evidence is needed. Projection constrains visible views and learned offsets refine sampling. | Define a query by the point and the class under examination. Keep physical neighborhoods separate from normal memory retrieval. |

The [BEVFormer implementation](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py) predicts offsets and weights from queries. The transferable idea is to define admissible evidence before learning its weight. The camera projection itself has no role here.

### One computation for retrieval and rejection

Let $e_j$ measure mismatch to reference $j$, with a positive normalized prior $\pi_j$ and temperature $\tau>0$. Define

$$
Z=\sum_j\pi_j e^{-e_j/\tau},\qquad
w_j=\frac{\pi_j e^{-e_j/\tau}}{Z},\qquad
m=\sum_j w_j v_j,\qquad F=-\tau\log Z.
$$

The message $m$ summarizes the most relevant values. The energy $F$ retains the overall cost. Adding $b$ to every cost leaves the weights unchanged and raises $F$ by $b$. For fixed priors,

$$
F=\min_{p\in\Delta}\left[\sum_j p_j e_j+\tau D_{\rm KL}(p\Vert\pi)\right],
\qquad \frac{\partial F}{\partial e_j}=w_j.
$$

Subtracting $F$ from the objective leaves $\tau D_{\rm KL}(p\Vert w)$, so attention is the minimizing distribution. This also exposes a risk. A very sharp distribution gives poor alternatives little gradient.

For $e_j=\lVert q-k_j\rVert^2$, the term $\lVert q\rVert^2$ cancels in the weights but must be restored in the energy. Keep a meaningful distance scale. A free query-dependent offset is invisible to class cross-entropy and can arbitrarily reorder OOD scores. Normalized embeddings also discard radial differences. Retain a separate metric measurement if those differences matter.

This connects [prototype distances](https://arxiv.org/pdf/1703.05175), [normal memory addressing in MemAE](https://arxiv.org/pdf/1904.02639) and [free energy for OOD detection](https://arxiv.org/pdf/2010.03759). These ingredients have precedents. Their utility for the proposed joint decision needs testing.

### A candidate block

1. Keep immutable per-point observations $a_i,g_i$ alongside a trainable query state $h_i$. Local point attention supplies context about what is observable. Never overwrite a measured feature with the normal prediction used to assess it.
2. Give each normal template a known class and paired appearance and geometry from the same normal observation. Within class $c$, retrieve geometry values with appearance keys and appearance values with geometry keys. Keep each branch's own match costs. Templates may be updated during normal training. A test query must not enter the reference bank.
3. Compare retrieved predictions with measured features. For example, $R_{G|A,c}=\sum_{j\in c}w^A_{ij|c}\lVert g_i-g_j\rVert^2$ measures expected discrepancy. It equals squared error to the weighted mean plus weighted template variance. A large variance can reflect several valid shapes. Compare with a mixture score that preserves separate modes before treating this as evidence against a class.
4. Update the query through residual attention and an MLP. Keep per-class costs available to the final decision. A residual branch initialized to zero preserves the original output only if every other computation, including calibration and spatial processing, is unchanged. Check gradients after opening the branch.

A diagnostic for class agreement uses comparable appearance and geometry costs $u_c,v_c$.

$$
\Delta=\min_c(u_c+v_c)-\min_c u_c-\min_c v_c\geq0.
$$

It vanishes exactly when the sets of minimizing classes intersect. A small gap can coexist with uniformly poor matches. A large gap can arise from an ordinary known-class error. Use the gap to understand behavior. It cannot define OOD. Requiring the same template is stricter than requiring the same class and needs a separate test.

### First discriminating comparison

Compare intact normal pairs against geometry values shuffled within the same class and comparable observation conditions, with the same appearance keys, reference pool, training budget and evaluation points. For the reverse direction keep geometry keys fixed and shuffle appearance values. Exclude self-matches and alternate views of the query from training references. Check whether pairing improves held-out normal prediction beyond class identity, then whether it improves full-detector ranking and false alarms at comparable recall. A normal prediction gain alone cannot establish OOD value. If pairing adds no measurable benefit, retain the weaker common-class hypothesis for evaluation.

The block, training signal and comparison are proposals. The energy is a compatibility score with no calibrated OOD probability interpretation. No architecture or performance margin has been selected.

## Proposed discussion order

Follow a point through the original detector. Start with input alignment and appearance (A), then examine geometry (G), normal references (T), joint verification, context and local structure, and spatial aggregation and calibration. A and G share inputs and can be computed in parallel. For each change, discuss its normal-only learning signal and its effect on the final score. Revisit joint training and checkpoint selection once the components are clear.

### 1. Input alignment and appearance

**Original computation.** The [paper implementation](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L2657-L2706) processes the same returns twice. The second view rotates the scan by 180 degrees around the vertical axis and shifts the voxel grid by half a cell. Both views map back to the same point identities. They are two representations of one observation.

The [appearance head](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L602-L641) combines decoded features with point coordinates, remission and subvoxel offsets. Each 48-dimensional embedding yields energies for 19 classes with four modes per class. Two different questions contribute to the appearance score.

- **Does one class stand out?** The ambiguity score is a smooth minimum of the class energies minus their mean. Adding the same constant to every energy leaves it unchanged. The detector takes the less ambiguous view and retains its class energies. The winning class also affects spatial verification.
- **Does a normal reference explain both views?** The [reference search](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L2768-L2798) measures the root mean square distance from both embeddings to the same reference in the fitted metric. This can expose a poor match even when one class wins decisively.

The original model scales and sums these signals before spatial processing. High-dimensional appearance also enters joint verification. The question is where the scalar reduction discards useful distinctions.

**Proposed first change.** Preserve the point mapping, frozen host, two views and original scoring behavior at initialization. Give joint verification access to both class-energy vectors and both embeddings before view selection. Keep class identity attached to each vector entry. Test whether the second view supplies useful alternative explanations when the views disagree. A possible training signal is support for the annotated known class across both views of a normal return. This signal alone could reward confident classification even for poor reference matches. Preserve the reference evidence and test that failure mode separately.

**How to judge the change.** First check that exposing the extra features alone preserves point order, scores and alarms. Then compare the selected view with both views under matched training and evaluation, holding the geometry and reference computations fixed. Inspect normal false alarms on view disagreements and confidently misclassified unknowns, alongside pooled AP, AUROC and FPR95 for the complete detector. If the class prediction changes, check the effect on same-class spatial neighborhoods.

The [archived original validation run](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/reference/result.json) reports 50.51% AP, 99.09% AUROC and 3.55% FPR95 on 1,960 STU scans. Compare variants on identical scans with the same evaluator. The acceptable performance margin remains open. No proposed change has been evaluated here.
