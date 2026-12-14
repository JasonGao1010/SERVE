# ATG-Transformer

**ATG** stands for Appearance, Template and Geometry.

**Research question.** Can a known class jointly explain the appearance and the observed physical shape of a LiDAR return? When neither observation alone looks unusual, does their pairing rule out every supported normal explanation?

A distant pedestrian predicted as a cyclist remains an inlier. An unfamiliar object confidently predicted as a car remains an outlier. A missing shape measurement supplies no contradiction. A clearly observed shape that conflicts with every plausible appearance match can supply one.

**Design proposal.** Learn a distribution of real paired observations for each supported normal group. Let attention predict the next measurement from the remaining plausible templates. Keep both the predictive probability and the posterior template weights. Test each normal explanation for unusual appearance, unusual geometry and unusual pairing. Require evidence against every supported group before giving a point a large anomaly score.

**Preservation principle.** Any hand-designed rule is open to revision. Before removing an implementation, demonstrate that its replacement preserves the discrimination it provides.

**Status.** This is a stand-alone mathematical design. The original SERVE paper motivates the capabilities and supplies the performance reference. Its scores, detector weights and decisions are unnecessary for the proposed initialization and training. There is a conditional route to high average precision (AP). Separation of real unknowns, target-domain normal coverage and performance retention remain unmeasured.

**Main findings.**

- A single global bank can need exponentially many templates to describe several independent local relationships. A sequence of template states can represent the same example with two states and an exact linear-cost transition.
- The same AP can result from shared class identity or from within-class pairing. Sections 4 and 5 separate these effects with matched scores and a counterexample.
- At the original STU prevalence, capturing at least 70,000 anomalous points with at most 7,489 false alarms at any complete threshold would suffice for 60% AP. This is an implication of the evaluator. No ATG predictions have been measured.
- The main uncertainty is whether independent evidence survives sensor sparsity without putting hard normal points near the top of the ranking. Missing classes in the original fitting drive make that concern concrete.

![ATG-Transformer inference for one LiDAR return](assets/atg.png)

[Editable diagram source](assets/atg.tex). The diagram gives the proposed forward pass. Sections 1 and 2 fix the task and inputs, Section 3 derives the state updates, Section 4 defines the score, Section 5 analyzes AP, and Sections 6 and 7 cover learning and failure tests. The appendices preserve the original motivation and earlier mathematical connections.

## 1. The task and the evidence available

Let $Y=\mathbf{1}\{y\notin\mathcal K\}$ denote true semantic OOD membership. Use the benchmark's annotation for $Y$ on eligible returns. A host prediction, confidence value or surface shape never defines $Y$. The unit of prediction is one original return, and the unit of the main evaluation is the pooled list of eligible returns.

### Concrete constraints from the original STU setting

The [STU paper](https://arxiv.org/pdf/2505.02148) distinguishes inliers, outliers and ignored points. The [original reader](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L99-L119) reads the low 16 label bits. A nonzero XYZ position identifies a return. Restrict scoring to 2.5 through 50 m inclusive. Ignore raw 0, count raw 2 as OOD and count other recognized labels, including raw 1, as normal. The [evaluator](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/vendor/stu/compute_point_level_ood.py#L16-L64) retains scans with at least five eligible outlier points. This conditions the evaluation population on the presence of anomalies. It cannot estimate false alarms per ordinary driving hour.

The [paper manifest](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/data/validation.json) yields 1,960 eligible scans, $N=193{,}792{,}470$ normal returns and $P=87{,}499$ anomalous returns. Thus $N/P=2214.80$ and $\rho=P/(N+P)=0.04513\%$. This prevalence describes the evaluation. Never use it to set parameters or infer which input scans to process.

The [archived original validation run](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/reference/result.json) reports 50.51% AP, 99.09% AUROC and 3.55% FPR95 on 1,960 STU scans. Compare variants on identical scans with the same evaluator. This is a development-exposed reference. The acceptable performance margin remains open. No proposed change has been evaluated here.

The [normal reader and taxonomy](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L188-L239) reveal a constraint on any derivation involving 19 classes. I counted native, nonempty, in-range, nonignored training returns using the original scan and label records. The [sequence split](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L538-L545) assigns 206 to fitting and 201 to calibration. These are label counts, not model results.

| Population | Returns | Missing fine categories | Normal returns without a 19-way mapping |
| --- | ---: | --- | ---: |
| 206, 449 scans | 54,631,044 | Bicyclist, parking | 1,589,614 |
| 201, 682 scans | 49,210,221 | Motorcycle, other vehicle, bicyclist, motorcyclist, other ground | 70,141 |

In 206 the unmapped returns consist of raw 1 (314,838), 52 (123,926) and 99 (1,150,850). There are only 596 mapped bicycle returns. The 411,739 parking returns in 201 illustrate real missing coverage. They remain calibration observations. They do not provide fitting templates. Even millions of returns from one drive cannot establish transfer to independent drives.

Use $c\in\mathcal C$ for an **observed normal group**. Preserve mapped classes. The direct comparison keeps the original eligible fine-label fitting queries. A separate coverage study could include trusted inlier records with no fine mapping in separate groups by their observed raw annotation. Their agreement tests association within an annotation group only. Raw 1 in particular cannot identify a fine semantic class. Using these records for fitting would expand the original fine-label-only query population, so evaluate that effect separately and keep the original protocol unchanged here. For the direct comparison include their risk in the uncovered population. Never give an unobserved class invented observations or treat absence as proof of novelty.

### What an ideal detector can know

Let $X$ denote everything available to the detector, with conditional laws $P_0,P_1$ under the two labels. Write $p_0,p_1$ for densities relative to a common measure. A threshold attaining recall $r$ and false positive rate $f$ has precision

$$
\operatorname{Prec}(r,f)=\frac{\rho r}{\rho r+(1-\rho)f}.
$$

At fixed positive recall this decreases with $f$. For $t>0$, take $B=\{p_1>tp_0\}$ with boundary randomization if needed. For any alarm rule $C$ with the same recall, $(\mathbf1_B-\mathbf1_C)(p_1-tp_0)\ge0$ pointwise, using selection probabilities for randomized rules. Integration gives $P_0(B)\le P_0(C)$. Include singular positive mass first. Thus the likelihood ratio orders the optimal population PR envelope. Finite grouped AP and this randomized population envelope are distinct.

**Two limits.** Two possible unknown populations can concentrate on opposite states of equal normal probability. They require opposite rankings given identical normal training data. Also, if the detector maps two physically distinct points to the same $X$, no downstream attention layer can separate them. In particular, if $P_1=P_0$ on the observations, every score has population step AP equal to prevalence. See [Fang et al.](https://arxiv.org/pdf/2210.14707) for related PAC impossibility results. A normal-only derivation must state which departure from normality it expects to detect.

## 2. What A and G actually measure

Use one fixed, ordered record per original return. The source is a single XYZI scan. Preserve every return and the host output in native order. The enhancement produces a separate scalar score per return. A and G can be statistically dependent even before learning. Neither view independently confirms the other in a causal sense.

| Variable | Proposed observation | Important constraint |
| --- | --- | --- |
| $A$ | Frozen decoded point features, remission and any additional semantic information not deterministically reconstructed from the retained features | Lift voxel features with the original inverse map. Preserve the full class vector if available. Never substitute the winning class for the vector. |
| $G$ | Local range differences tied to directions around the center ray | Use raw metric returns. Retain which measurements were available and how far apart the rays were. |
| $H$ | Acquisition conditions, within-voxel offsets, observation mask and raw spatial context outside the scored patch | The model conditions on this information. It cannot detect an anomaly visible only in the distribution of $H$. |
| $T$ | Pairs of normal appearance and geometry observations, grouped by their training annotations | Both parts of a pair come from the same return. Group identity belongs to the reference. The test label is unavailable. |

**One physical construction.** Write $r_i=\|x_i\|_2$ and $u_i=x_i/r_i$ for actual returns. Around $u_i$ use disjoint angular cells in azimuth and elevation with wrapped azimuth. In each noncentral cell choose the ray closest in angle to its center and break ties by native slot. This choice uses no target depth. Predict the signed depth difference $r_j-r_i$ in meters as part of G. Condition on the center range and the directional separation. Keep the selected neighbor depth out of H. Then $\|x_j-x_i\|^2=(r_j-r_i)^2+2r_ir_j(1-u_i^\top u_j)$. The same angular gap spans a larger physical region at long range. An empty cell supplies no measured range. A large observed jump can be an ordinary object boundary. This construction uses visible returns and makes no claim that an empty cell was a fired beam with no echo.

The outer context uses relative positions of returns outside the inner angular patch. Use quantities available before reading the scored channel. In particular, do not give the context encoder the selected inner depths, a full-scan host feature containing the target, or a fitted statistic of the test scan that includes the target. The frozen appearance target may itself depend on local geometry. Quantify this shared information by evaluating conditional gain over A alone. Keep alternate voxelizations of the same scan within one observation and one split.

**Fixed probability space.** For a tractable first model encode each real measurement into an ordered finite alphabet using sensor resolution or fit-only cut points, including tails. Preserve channel identity, active masks and point order. No test statistic moves the boundaries. This makes likelihoods comparable, even with deterministic channels, repeated voxel features and discrete returns. It can erase distinctions in the tails. Compare finer refinements before attributing failure to the attention mechanism. Keep the original measurements for the host and diagnostics. Fit the trainable encoders to predict these fixed symbols. An unconstrained learned target can make its own likelihood arbitrarily favorable by collapsing variation.

All following probabilities condition on the observed $h$. An unavailable channel has no token and contributes a factor of one. This models the distribution **given** the mask. It requires no assertion that missingness is random. It deliberately discards any anomaly evidence in the mask frequency. For an entirely missing modality its law has one empty outcome.

## 3. Deriving the ATG block

### Start with one latent mode per return

For each supported group $c$ let $j$ index paired templates. Write $\pi_{cj}(h)>0$ for normalized weights within $c$. Each template specifies two normalized predictive laws, $f_{cj}(a\mid h)$ and $g_{cj}(g\mid h)$. Suppress $h$ below. The proposed normal law and its exact marginals are

$$
J_c(a,g)=\sum_j\pi_{cj}f_{cj}(a)g_{cj}(g),\qquad
U_c(a)=\sum_j\pi_{cj} f_{cj}(a),\qquad
V_c(g)=\sum_j\pi_{cj} g_{cj}(g).
$$

These expressions sum to one on their respective alphabets. The product inside a component is a modeling assumption. The two streams share a latent mode. On finite alphabets any joint table can be written as a mixture of products by assigning one point mass to each observed pair. Strictly positive components can approximate this construction. That limit memorizes the table. A practical bank of $M_c$ templates restricts the nonnegative rank of the joint table at fixed $h$ to at most $M_c$. Its capacity and the ability to estimate it from independent scenes are separate questions. The observable joint law can be identifiable while its individual latent templates are not.

For this single-mode construction a useful constraint follows from the Markov chain $A\leftarrow T\rightarrow G$ at fixed $c,h$ under this model,

$$
I(A;G\mid c,h)\le I(A;T\mid c,h)\le H(T\mid c,h)\le\log M_c .
$$

The first inequality follows by expanding $I(A;T,G)$ in both orders and using conditional independence. One template per class cannot express within-class dependence. More templates increase the ceiling. They do not prove that dependence exists or that every template carries distinct knowledge.

### From attention to an exact probability update

The query identifies a return and a candidate group. The spatial encoder attends to the outer context with positions relative to the return. If $d_{ik}$ is a relative metric offset, one head can use

$$
z_i=\sum_{k\in\mathcal N_{\rm outer}(i)}
\operatorname{softmax}_k\!\left(\frac{q_i^\top k_k}{\sqrt d}+b(d_{ik})\right)
\left(v_k+v_{\rm pos}(d_{ik})\right).
$$

Use a learned empty-context symbol for an empty set. Here $q_i$ depends only on acquisition information. Context changes the prior through $\pi_{cj}=\operatorname{softmax}_j(\log \pi^0_{cj}+\langle Wz_i,k_{cj}\rangle/\sqrt d)$, and can change emission scales. Do not restrict candidates to the host's top class. The final rejection rule has no explicit class-frequency multiplier.

For modality $M\in\{A,G\}$, let $x^M_b$ be its $b$th active symbol. A causal Transformer uses $h$, channel identifiers and only earlier **same-stream** symbols to produce $u^M_b$. A concrete normalized emission over the complete alphabet $\mathcal X^M_b$ is

$$
d^M_{cjb}(v)=
\operatorname{softmax}_{v\in\mathcal X^M_b}
\left(\log d^{M,0}_{cjb}(v)+a^M_{cjbv}
+\langle u^M_b,k^M_{cjbv}\rangle/\sqrt d\right).
$$

The base frequencies $d^0$ are strictly positive. The residual logits $a$ and keys are trainable. The density $f_{cj}$ is the product of the selected A emissions. The product for G gives $g_{cj}$. By the chain rule, both are normalized. General within-stream dependence is allowed. Use shifted inputs so the current token is absent even from the residual path. A categorical head needs the log normalizer over **symbols** before comparing templates. A softmax over **templates** alone discards the common likelihood scale.

Any fixed interleaving that respects both stream orders now gives a stack of exact Bayesian updates. Start at $w^0_{cj}=\pi_{cj}$. For the next symbol $x_b^M$ at step $t$, compute

$$
m^t_c(v)=\sum_j w^{t-1}_{cj}d^M_{cjb}(v),\quad
Z^t_c=m^t_c(x_b^M),\quad
w^t_{cj}=\frac{w^{t-1}_{cj}d^M_{cjb}(x_b^M)}{Z^t_c}.
$$

The value of a template is its distribution over what should be observed next. The attention weights select a mixture of those distributions. The observed symbol then updates the weights by a softmax of log prior weight plus log predictive probability. Multiplying the normalizers telescopes,

$$
w^t_{cj}=\frac{\pi_{cj}\prod_{s\le t}d_{cjs}(x_s)}
{\sum_k\pi_{ck}\prod_{s\le t}d_{cks}(x_s)},\qquad
\log J_c=\sum_t\log Z_c^t .
$$

Here $s$ indexes the interleaved stream. Each update consumes fresh evidence. Reusing the same measured symbol as another likelihood factor would square its contribution. Multiple residual attention layers may refine a predictor **before** one update. They cannot add repeated observations. The final joint law is invariant to interleaving. A joint posterior message must not be fed back into the separate emissions unless the joint model and its marginals are derived again.

### Bidirectional verification and what attention adds

With $w^A_{cj}=\pi_{cj}f_{cj}/U_c$ and $w^G_{cj}=\pi_{cj}g_{cj}/V_c$,

$$
J_c(g\mid a)=\sum_j w^A_{cj}g_{cj}(g),\qquad
J_c(a\mid g)=\sum_j w^G_{cj}f_{cj}(a).
$$

Appearance retrieves plausible geometries. Geometry retrieves plausible appearances. Both are factorizations of one joint probability. Predicting only a weighted mean can put mass between two valid surfaces. Adding the log evidence from both complete factorizations counts the observation twice.

The compatibility term has two exactly equivalent computations,

$$
C_c=\frac{J_c}{U_cV_c}=\sum_j\frac{w^A_{cj}w^G_{cj}}{\pi_{cj}},\qquad
\log J_c=\log U_c+\log V_c+\log C_c.
$$

A small $C_c$ means the pair is less supported than its two marginals suggest. A large $C_c$ can arise from agreement on a rare mode even if both absolute probabilities are small. Under the fitted law $\mathbb E_{J_c}\log C_c=I_{J_c}(A;G)$. Under a different true normal law $P_c$, the expected gain is

$$
\mathbb E_{P_c}\log C_c=D_{\rm KL}(P_c\Vert U_cV_c)-D_{\rm KL}(P_c\Vert J_c).
$$

It can be negative. The clean test for within-group pairing is to replace $J_c$ by $U_cV_c$ **without refitting**. This preserves both marginals, all group identities and the context, and turns $C_c$ into exactly one. It isolates the pairing computation. Additional trainable capacity requires a separate matched comparison.

The [attention-as-inference literature](https://papers.nips.cc/paper_files/paper/2023/file/4e8a74988bc611495c2d3a5edac8493f-Paper-Conference.pdf) provides precedent for the general probabilistic interpretation. The ATG hypothesis concerns which joint evidence survives real LiDAR observation and improves semantic OOD ranking.

### A capacity problem and the proposed block structure

Consider $B$ independent binary pairs. In one pair the normal joint table assigns $(1-\alpha)/2$ to each agreement and $\alpha/2$ to each disagreement, $0<\alpha<1/2$. This matrix has rank two. The joint table for all pairs, with whole A sequences as rows and G sequences as columns, is the Kronecker product of $B$ such matrices. It has ordinary rank $2^B$. Every one-mode product is rank one, even if its within-stream laws are arbitrarily expressive. A global bank therefore needs at least $2^B$ entries to represent this particular law exactly. For 16 pairs this means 65,536 entries. This is an expressivity counterexample, not a claim about the rank of STU data.

**Proposed change.** Keep the group $c$ fixed across a return. Let a latent template state $j_b$ explain both streams in block $b$. The path $\tau=(j_1,\ldots,j_B)$ has probability

$$
\Pi_c(\tau)=\pi_{c1}(j_1)\prod_{b=2}^B R_{cb}(j_{b-1},j_b),\qquad
R_{cb}(j,k)=s_{cbj}\mathbf1\{j=k\}+(1-s_{cbj})\pi_{cb}(k).
$$

Here $\pi_{cb}$ is a context-to-template softmax, and $s_{cbj}\in[0,1]$ is the context-conditioned probability of explicitly retaining the reference. Only $h$, reference information and block identity may enter the transition. A reset draws a new reference from the **same** group. Setting $s=1$ recovers the original one-mode model. Setting $s=0$ permits fresh local matches. Two states with independent transitions and bit-flip emissions suffice for the entire binary example. The price of flexibility is that a path can stitch together a shape never observed as a whole. Compare against $s=1$ to detect this failure.

### Grouping observations into blocks

Partition the center's fixed feature channels and physical measurements before fitting the predictor. A first construction gives each angular sector a block. Keep a block for an unavailable sector, with no G emission. This keeps transitions aligned across masks. Assign distinct frozen center channels to sectors using a fit-only maximum-weight matching, with weights estimated from the within-group association of that channel and the measured sector range residual among visible returns. Use conditional mutual information on finite enrollment symbols within acquisition strata as one candidate weight. Fit the assignment once, across groups. Fixed identities and a stable angular order make the stream layout independent of the values being scored. Preserve every remaining center channel in a fixed-order A-only block. Unmatched sectors carry G alone. Keep the original feature identities, including class indices. Use no neighboring point's semantic label. Sparse matching statistics can overfit repeated scenes. Compare against a fixed permutation on unseen normal acquisitions. A block assignment is an inductive bias and does not demonstrate a physical correspondence.

Write $F_{bj}$ and $G_{bj}$ for the products of the respective symbol probabilities in block $b$ under state $j$, using only the corresponding stream's prefix. Suppress $c$ where unambiguous. For a fixed path let $f_\tau=\prod_b F_{b,j_b}$ and $g_\tau=\prod_b G_{b,j_b}$. The original joint, marginal and overlap equations remain exact with the summation index replaced by the path and $\pi$ by $\Pi$. Ignore zero-probability paths. No path table is materialized.

### Three synchronized attention updates

Use likelihood factors $L^A_{bj}=F_{bj}$, $L^G_{bj}=G_{bj}$ and $L^J_{bj}=F_{bj}G_{bj}$. For each pass $D\in\{A,G,J\}$ start at $v_1^D=\pi_1$. For $b>1$ predict

$$
v^D_{bk}=s_{bk}w^D_{b-1,k}
+\pi_b(k)\sum_j(1-s_{bj})w^D_{b-1,j}.
$$

Then update

$$
Z_b^D=\sum_j v^D_{bj}L^D_{bj},\qquad
w^D_{bj}=\operatorname{softmax}_j(\log v^D_{bj}+\log L^D_{bj}).
$$

The unnormalized forward mass at $k$ sums the previous path masses times $R_b(j,k)L^D_{bk}$. Dividing by the previous total gives $v^D_{bk}L^D_{bk}$. Its sum is the next normalizer, proving by induction that $U_c=\prod_b Z_b^A$, $V_c=\prod_b Z_b^G$ and $J_c=\prod_b Z_b^J$. In particular $\log C_c=\sum_b(\log Z_b^J-\log Z_b^A-\log Z_b^G)$. The three incoming weights generally differ. Replacing the path overlap by a product of local overlaps under a common prior would be wrong.

### Seeing all of A before predicting G

A forward state has only seen a prefix. For the exact conditional prediction set $d^A_{Bj}=1$ and run backward,

$$
d^A_{bj}=\sum_k R_{b+1}(j,k)F_{b+1,k}d^A_{b+1,k}.
$$

For $G_b$ given all of A and the preceding G blocks, use weights proportional to $v^J_{bj} F_{bj}d^A_{bj}$ and mix $G_{bj}$. Future G probabilities sum to one. Reverse the modalities for the other direction. Intermediate prefixes require the matching partial-block factors. These messages explain the conditional prediction. The three forward passes already suffice for the deployed score. Using backward conditional predictions again as extra evidence would double count the observations.

The transition costs $O(B\sum_c M_c)$ per point with the structured matrix above, instead of enumerating paths. This excludes emission and Transformer cost. For $L$ symbols, alphabet size at most $K$ and total states $M=\sum_c M_c$, dense emission evaluation takes $O(LMK)$ logits per point, each with the chosen projection cost. The background integral below takes $O(L^2)$ operations per stream. Chunk points and accumulate probabilities in log space. Use log-sum-exp for state normalization and the ratio mixture. Use sums of logs for products and differences for ratios before converting to the evaluator’s score precision. Do not form a ratio by exponentiating two full sequence log probabilities first. A hard top-$k$ truncation can remove the only valid alternative. It changes the likelihood unless omitted mass is accounted for.

## 4. From a normal model to a rejection score

A predictive distribution identifies the most plausible template even if every fit is poor. A raw likelihood can favor predictable observations even when their semantics are unfamiliar, as illustrated by [Nalisnick et al.](https://arxiv.org/pdf/1810.09136). A score needs a reference for comparison. The following choice uses only normal fits and the fixed measurement alphabets. It defines a family of departures that ATG deliberately favors. [Likelihood-ratio OOD detection](https://arxiv.org/pdf/1906.02845) and [relative Mahalanobis distance](https://arxiv.org/pdf/2106.09022) provide precedents for comparing against a less specific model.

### An explicit reference with no unknown training examples

For a single stream $M$, write $P^A_c=U_c$ and $P^G_c=V_c$. Define $\bar P^M=|\mathcal C|^{-1}\sum_c P^M_c$. This pools normal groups with equal weight so the reference does not encode their observed frequency. Let $p_b(v)$ be its conditional probability at the current prefix, computed as the ratio of pooled prefix probabilities. The group weights therefore update with the prefix. A fresh uniform group average at each step would give a different law.

**Choose a measure before choosing bins.** Let $\nu_b$ be a positive probability mass on the active symbols obtained from a fixed reference law on the original measurement. For a scalar channel one explicit proposal is a Cauchy CDF $F(x)=1/2+\arctan((x-m)/s)/\pi$ with enrollment median $m$ and scale $s$ equal to the larger of the enrollment median absolute deviation and one positive, prespecified measurement unit. Set $\nu_b((l,r])=F(r)-F(l)$, including tail bins. This gives heavier tails than a Gaussian and respects changes of units when the scale is transformed too. The chosen tail behavior is an assumption. For inherently discrete symbols use a fixed mass on the original categories, uniform in the examples below.

For an observed sequence $x$ of $L$ symbols define

$$
B_M(x)=\tfrac12\bar P^M(x)+\tfrac12\int_0^1
\prod_{b=1}^{L}\left[(1-\eta)p_b(x_b)+\eta\nu_b(x_b)\right]d\eta.
$$

Each term under the integral is a chain of normalized predictors. The first half preserves ordinary observations of other groups. The second allows a varying fraction of unexpected measurements. No altered inputs are generated or labeled. A broad reference can waste probability on impossible configurations. This is an explicit assumption to challenge.

The integral is finite algebra. Start with $D_0(0)=1$, all other entries zero. At step $b$ set

$$
D_b(k)=p_b(x_b)D_{b-1}(k)+\nu_b(x_b)D_{b-1}(k-1).
$$

The integral equals $\sum_{k=0}^{L} D_L(k)/[(L+1)\binom Lk]$ by integrating $\eta^k(1-\eta)^{L-k}$. Use log arithmetic. Relative to allowing any particular subset of $k$ unexpected symbols while retaining the other predictive factors, the extra log cost is at most $\log[2(L+1)\binom Lk]$. This exposes how many channels can dilute a single informative deviation. Against the intact pooled predictor the cost is at most $\log 2$. Equal weighting minimizes the larger of the two generic mixture penalties. It has no claim to optimize unknown AP.

**Representation check.** If two equiprobable symbols are split into masses $(1/4,1/4,1/2)$, restarting a uniform reference on three bins creates unequal likelihood ratios even when the split is uninformative. Instead suppose a bin splits with the same fractions under every component predictor and the reference, later predictions ignore the subdivision, and the layout and transitions remain fixed. Every affected sequence probability then acquires the same fraction, including both parts of $B_M$. It cancels from every ratio below. This proof concerns a refinement of a symbol. Retokenization into a different number of steps or refitting the model can still change the ordering.

### Why four comparisons belong in the same readout

For a candidate group $c$ form the ratios below. All quantities use the same context and measurement space.

| Departure tested | Ratio $R_{c,m}$ | Probability law in the numerator when divided by $J_c$ |
| --- | --- | --- |
| Appearance alone lacks support | $B_A/U_c$ | $B_A(a)J_c(g\mid a)$ |
| Geometry alone lacks support | $B_G/V_c$ | $B_G(g)J_c(a\mid g)$ |
| Individual fits hide a bad pairing | $U_cV_c/J_c$ | $U_c(a)V_c(g)$ |
| Both observations need a broader explanation | $B_AB_G/J_c$ | $B_A(a)B_G(g)$ |

Each numerator in the last column sums to one. The fourth ratio equals the product of the first three by cancellation. This equality follows from the joint law. Arbitrary products of correlated anomaly scores do not have this property. Preserve each of the first three possibilities because a strong failure in one channel can otherwise be canceled by good fit elsewhere.

Let $Q_c$ be the equal mixture of the four numerator laws. The candidate score is

$$
E_c=\frac{Q_c}{J_c}=\frac14\sum_m R_{c,m},\qquad
S(a,g,h)=\min_{c\in\mathcal C}\log E_c .
$$

For each group, $\max_m\log R_{c,m}-\log 4\le\log E_c\le\max_m\log R_{c,m}$. For weights $w_m$ the generic worst penalty is $-\log\min_m w_m$. The uniform choice minimizes this bound among constant convex weights. The choice of the four alternatives remains a modeling decision. Learning weights after seeing the same evidence invalidates the normalization unless the new probability law is normalized again.

These scores are log ratios in natural units. Keep the raw score for pooled ranking. A strictly increasing global transformation preserves the order and ties in exact arithmetic. Quantization, clipping or a separate transformation per scan or predicted group can change pooled AP. The score is not a posterior probability of OOD.

**Order matters.** Each normal group may fail a different test. The minimum over groups comes **after** combining departures within a group. If a car explains only A and a pedestrian explains only G, separate minima can splice two incompatible explanations. Keeping the same $c$ prevents this. If G is entirely missing, the ratios become $R_A,1,1,R_A$ and $E_c=(1+R_A)/2$. If both are missing then $S=0$. An uninformative broad group can suppress true anomalies. A missing normal group can cause the opposite error.

### What exactly is gained by preserving identity?

The score permits a matched decomposition that does not shuffle data. At a fixed context write $x_c=R_{c,A}$, $y_c=R_{c,G}$ and $z_c=R_{c,T}=1/C_c$. Keep $B_A,B_G,U_c,V_c$ fixed everywhere. Define

$$
a_c=\log[(1+x_c)/2],\qquad g_c=\log[(1+y_c)/2],
$$

$$
S_{\rm separate}=\min_c a_c+\min_c g_c,\qquad
S_{\rm class}=\min_c(a_c+g_c).
$$

The first rule may choose different groups. The second uses one group and replaces $J_c$ by $U_cV_c$. Their difference is nonnegative, with equality precisely when their minimizing group sets intersect. This diagnostic comparison does not transfer the original model's mean bound to a different true law.

At fixed $c$ the change from restoring the actual pairing is exactly

$$
\Delta_c=\log E_c-(a_c+g_c)
=\log\left[1+\frac{1+x_c y_c}{(1+x_c)(1+y_c)}(z_c-1)\right].
$$

Thus a compatible pair can reduce a normal alarm and an incompatible pair can raise one. The coefficient lies strictly between zero and one, so $\Delta_c$ lies between zero and $-\log C_c$ in either order. The score uses $S=\min_c(a_c+g_c+\Delta_c)$. For a winning group $c_0$ before restoring pairing and $c_1$ afterwards,

$$
\Delta_{c_1}\le S-S_{\rm class}\le\Delta_{c_0}.
$$

Evaluate the new minimum at $c_0$ for the upper bound and the old minimum at $c_1$ for the lower bound. A spectacular contradiction under one losing group can have no effect at all. Inspect the change of winner and the rank of each affected normal point. Differences in AP are neither sums of these pointwise shifts nor a causal attribution to the architecture.

### What the score guarantees, and under which law

For each modeled group $\mathbb E_{J_c}E_c=1$ at fixed $h$. For **any** mixture of those groups, even one whose weights change with $h$,

$$
\mathbb E[\exp S\mid h]
=\sum_c w_c(h)\mathbb E_{J_c}[\min_k E_k]
\le\sum_c w_c(h)\mathbb E_{J_c}[E_c]=1.
$$

Markov's inequality gives $P(S\ge t)\le e^{-t}$ under this modeled normal law. This is the mean-one principle behind [e-values](https://arxiv.org/pdf/1912.06116). No independence between A and G or between the four ratios is needed for this argument. It is a pointwise population statement. A fitted model need not be correct for real data, and neighboring returns need not be independent.

**Power under one named alternative.** For a single group and true alternative $Q_c$, the score is the exact log likelihood ratio. More generally, for any nonnegative $L$ with $\mathbb E_{J_c}L\le1$, Jensen's inequality gives $\mathbb E_{Q_c}\log(L/E_c)\le\log\mathbb E_{J_c}L\le0$. This establishes optimal expected log evidence in that single-group problem. Taking a minimum across groups protects the composite normal hypothesis and can lose power. There is no general AP optimality claim for the composite score.

## 5. The connection to high AP

### First try to break the idea

Take one group and two binary measurements. Split normal mass $1-\alpha$ equally over $(0,0),(1,1)$ and mass $0<\alpha<1/2$ equally over $(0,1),(1,0)$. The latter two pairs are also the entire unknown distribution in equal proportions. Two templates centered at $(0,0)$ and $(1,1)$ with independent bit flips of probability $\epsilon$ realize this normal law for $\alpha=2\epsilon(1-\epsilon)$.

Both one-stream marginals are uniform for both labels. Each alone has population AP $\rho$. Our references are also uniform, so $E=(2+1/\alpha)/4$ for disagreements and $(2+1/(1-\alpha))/4$ for agreements. The actual proposed rule ranks disagreements first. Every unknown ties with the same fraction $\alpha$ of normals. With grouped thresholds,

$$
\mathrm{AUROC}=1-\alpha/2,\qquad
\mathrm{AP}=\frac{1}{1+(N/P)\alpha}.
$$

| Normal disagreement probability | AUROC | AP at the original validation prevalence |
| ---: | ---: | ---: |
| 1% | 99.50% | 4.32% |
| 0.1% | 99.95% | 31.11% |
| 0.03% | 99.985% | 60.08% |
| 0.01% | 99.995% | 81.87% |

This is a mathematical example. It proves that paired observations can support high AP and that even a strong dependence can be inadequate. The design priority is to explain normal disagreements at boundaries, in sparse returns and in rare classes while leaving genuine contradictions visible.

**Could class identity alone produce the same AP?** Yes. Relabel the two normal template modes as two equally frequent known classes with one component each. The observed binary pair law stays identical, but now $C_c=1$ within every class. Put $x=1/[2(1-\epsilon)]$ and $y=1/(2\epsilon)$ with $0<\epsilon<1/2$. For an agreement the best class has $E_c=(1+x)^2/4$. For a disagreement the best class has $(1+x)(1+y)/4$, which is larger. The full ranking and AP match the one-class example exactly. The separate-class rule is constant in both cases. In the original one-class example $S_{\rm class}$ is also constant. In the two-class example $S_{\rm class}=S$. Only the matched class control distinguishes these two explanations of the same performance.

**An upper limit on every architecture using the same observations.** If the true normal law contains a component identical to the unknown law, $P_0=\lambda P_1+(1-\lambda)R$, then $f\ge\lambda r$ for every alarm region. Thus $\mathrm{AP}\le1/(1+(N/P)\lambda)$. At this prevalence even $\lambda=0.0005$ caps population AP at 47.45%. This assumption is much stronger than sharing some support. No such mixture fraction has been estimated for STU.

### Can many weak observations overcome the imbalance?

Extend the two-bit example to $B$ independent pairs with normal disagreement probability $\alpha$ and unknown disagreement probability $\beta>\alpha$. Use symmetric pairs so both streams stay uniform under both labels. Under the two-state model with $s=0$, all one-stream ratios equal one. For $k$ disagreements the score before the logarithm is

$$
E(k)=\frac12\left[1+\frac{2^{-B}}{\alpha^k(1-\alpha)^{B-k}}\right].
$$

For $\alpha<1/2$ this increases strictly with $k$. The true likelihood ratio is $(\beta/\alpha)^k[(1-\beta)/(1-\alpha)]^{B-k}$, also strictly increasing. Hence ATG obtains the optimal likelihood-ratio ordering for **every** $\beta>\alpha$ in this family without seeing an unknown sample or knowing $\beta$. This refers to the ordering. The step AP below keeps ties intact.

Let $p_x(k)=\binom Bk x^k(1-x)^{B-k}$ and $H_x(k)=\sum_{j=k}^B p_x(j)$. Then

$$
\mathrm{AP}=\sum_{k=0}^B p_\beta(k)
\frac{H_\beta(k)}{H_\beta(k)+(N/P)H_\alpha(k)}.
$$

Exact finite sums at the archived prevalence give the following mathematical examples.

| Independent pairs | $\alpha=0.10$, $\beta=0.50$ | $\alpha=0.10$, $\beta=0.40$ | $\alpha=0.20$, $\beta=0.50$ |
| ---: | ---: | ---: | ---: |
| 8 | 19.18% | 5.75% | 1.74% |
| 16 | 64.23% | 30.74% | 13.83% |
| 24 | 88.29% | 58.28% | 35.30% |
| 32 | 96.75% | 77.68% | 56.60% |

The same ATG rule can succeed or fail as the observation laws change. Sixteen heads, returns or channels do not imply sixteen independent pairs. Repeating one pair sixteen times leaves the available information unchanged. The empirical question is how much conditional evidence survives after accounting for the rest of the scan. None of these percentages estimates STU performance.

### Exact ranks and a conservative sufficient condition

For each anomalous point $i$ in a fixed evaluation, let $T_i$ and $F_i$ count anomalous and normal points scoring **at least** its score. The [pooled step evaluator](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L441-L457) gives

$$
\mathrm{AP}=\frac1P\sum_{i:Y_i=1}\frac{T_i}{T_i+F_i}.
$$

A normal point near the top contributes to $F_i$ for many anomalous points. Moving one additional normal above an otherwise unchanged positive threshold costs $T_i/[(T_i+F_i)(T_i+F_i+1)]$ in its precision. Related continuous results appear in [McDermott et al.](https://arxiv.org/pdf/2401.06091).

Suppose a complete threshold, including its ties, has at least $k$ true positives and at most $l$ false positives. For the first $k$ positives in descending order, $T_i\ge i$ and $F_i\le l$. Even all remaining thresholds have precision at least $i/(i+N)$ for positive rank $i$. Hence

$$
\mathrm{AP}\ge \frac1P\left(\sum_{i=1}^{k}\frac{i}{i+l}
+\sum_{i=k+1}^{P}\frac{i}{i+N}\right)
\ge\frac{k-l\log(1+k/l)}{P}.
$$

The second bound drops the tail and integrates an increasing function. Its limit at $l=0$ is $k/P$. The first bound is tight if the order has $l$ normals first, then $k$ strictly ordered positives, the other normals, and the remaining strictly ordered positives. Multiple measured thresholds tighten the sum by using each interval's next false-positive count.

The following are **sufficient counts from the integral bound** at the original population size. The entries are maximum false positives allowed by this bound. Exceeding an entry does not imply failure. These are neither measured operating points nor chosen thresholds.

| True positives at one threshold | Approximate recall | AP at least 50.51238% | AP at least 55% | AP at least 60% |
| ---: | ---: | ---: | ---: | ---: |
| 52,500 | 60% | 2,775 | 1,134 | 0 |
| 61,250 | 70% | 7,833 | 5,124 | 2,793 |
| 70,000 | 80% | 14,763 | 10,923 | 7,489 |
| 78,750 | 90% | 23,496 | 18,411 | 13,788 |

### From a template contradiction to a population AP bound

Fix the training data and model. Let $P_*$ use the actual normal context distribution and any mixture of the modeled group laws given that context. Make the following two assumptions explicit.

1. **Normal tail coverage.** For score superlevel sets $B_t$, the actual normal law satisfies $P_0(B_t)\le e^\delta P_*(B_t)+\gamma$, with $\delta,\gamma\ge0$. For instance, this holds if outside an exceptional normal mass $\gamma$ the true law is dominated by $e^\delta P_*$. Uncovered classes, annotation mismatch, quantization and drive shift can all break a small-error assumption.
2. **Unknown separation.** A fraction at least $r>0$ of unknowns has, for **each** supported group, at least one comparison with $\log R_{c,m}\ge b$. Groups need not fail for the same reason.

On those unknowns $S\ge b-\log 4$. At that threshold, the modeled mean bound and normal coverage give

$$
f\le f_* = \min\{1,\gamma+4e^{\delta-b}\},\qquad
\mathrm{AP}_{\rm pop}\ge r-z\log(1+r/z),\quad z=\frac{1-\rho}{\rho}f_* .
$$

Apply the same increasing-integrand argument over recall, with grouped jumps evaluated at their right endpoints. Take the continuous limit at $z=0$. This relates a **per-group evidence margin** to a **population** PR guarantee. It gives no confidence interval for one finite correlated scan collection.

The margin has an observable interpretation. For the pairing test,

$$
\log R_{c,T}=\sum_b\log
\frac{V_c(g_b\mid g_{<b},h)}{J_c(g_b\mid a,g_{<b},h)}.
$$

Each term asks how much less likely this next geometric observation becomes after revealing appearance. Thirty-two successive conditional terms averaging 0.4 nats give 12.8 nats. Repeating the same deterministic evidence does not yield that gain under a correct conditional law. Another sufficient mechanism is posterior separation. For any template subset $D$,

$$
C_c\le
\max_{j\in D}(w^A_{cj}/\pi_{cj})\,w^G_c(D)
+\max_{j\notin D}(w^G_{cj}/\pi_{cj})\,w^A_c(D^c).
$$

Use nonempty proper $D$ and split the overlap sum to prove the inequality. An upper bound below $e^{-b}$ suffices for the pairing margin. Merely choosing different winning templates provides no such bound.

For illustration at the archived prevalence, $r=0.8$, $b=12.5$ nats, $\delta=0.5$ and $\gamma=10^{-5}$ give $f_*\approx3.46\times10^{-5}$ and a lower bound of 61.33%. Changing only $\gamma$ to $10^{-4}$ drops that bound to 42.45%. Neither assumption is established on real anomalies or independent normal drives. The conservative inequality can also miss high AP, as the two-bit example shows.

### What survives dependence between measurements?

Two distinct guarantees are useful. The first keeps the count-based score of the binary example. The second applies to the full ATG score.

**Correlated binary conflicts.** Suppose at every step and realized past the conditional chance of another conflict is at most $\alpha$ for normals and at least $\beta$ for unknowns. Conditional probabilities can otherwise vary with the past. Generate each binary event by testing an independent uniform variable against its conditional probability. Comparing to the same uniforms with constant thresholds proves stochastic domination. At threshold $k$, the true FPR is at most $H_\alpha(k)$ and recall is at least $H_\beta(k)$. This requires the deployed score to rank by conflict count, as in the symmetric model. These are conditional assumptions, much stronger than two marginal rates.

Set $r_k=H_\beta(k)$, $r_{B+1}=0$ and $z_k=(N/P)H_\alpha(k)$. On the recall interval $(r_{k+1},r_k]$ the first threshold reaching any recall $u$ has precision at least $u/(u+z_k)$. Integration yields

$$
\mathrm{AP}_{\rm pop}\ge\sum_{k=0}^{B}
\left[r_k-r_{k+1}-z_k\log\left(1+\frac{r_k-r_{k+1}}{r_{k+1}+z_k}\right)\right].
$$

For $B=16$, $\alpha=0.10$, $\beta=0.50$, this gives 62.85%. The guarantee fails for repeated measurements. Once the first conflict is known, a deterministic repeat can have conditional probability one under the normal law.

**General correlated evidence.** For a fixed group and comparison, use the chain rule to write $\log R_{c,m}=\sum_i D_i$, where $D_i$ is a conditional log ratio. Use only A history for the A ratio, only G history for the G ratio, and joint history for the other two. The conditioning includes $h$. Fix $\lambda>0$. Under the actual unknown law define

$$
I_i=-\log\mathbb E_1[\exp(-\lambda D_i)\mid\mathcal F_{i-1}],
\qquad
M_t=\exp\left(\sum_{i\le t}I_i-\lambda\sum_{i\le t}D_i\right).
$$

Here $\mathcal F_{i-1}$ is the corresponding observed prefix. The conditional expectation of each multiplicative update is one, so $\mathbb E_1 M_L=1$ for a fixed length given $h$. Positive finite probabilities suffice on each fixed finite alphabet. For any $d,b$,

$$
P_1\!\left(\sum_i I_i\ge d,\ \log R_{c,m}<b\right)\le e^{\lambda b-d}.
$$

If with probability at least $1-\xi$ every group has some comparison with cumulative $I_i$ at least $d$, a union bound over all comparisons gives separation fraction $r\ge 1-\xi-4|\mathcal C|e^{\lambda b-d}$. Use this only when positive. No independence across blocks or groups is required. For a true conditional alternative equal to the comparison numerator $q_i$ and $\lambda=1/2$, the local information is $-\log\sum_v\sqrt{q_i(v)p_i(v)}$, where $p_i$ is the denominator predictor. Identical predictors add zero. Under other unknown laws the increment can be negative. This criterion exposes the assumption about fresh evidence. It cannot be estimated from normal observations alone.

## 6. Initialization, learning and model selection

### Establish a functioning detector before the first gradient

Use the frozen semantic host and real normal records alone. Fix the measurement space before comparing models. Partition fitting acquisitions into a reference subset, a disjoint fitting-query subset and a disjoint inner selection subset. Keep nearby views of a physical object together where identity can be established. Temporal blocking reduces self-matches but cannot establish independence of revisits. Keep the same supported groups in all matched comparisons. Report groups without separate reference, query or selection coverage. Never use an evaluation label to drop a point. No test point is enrolled. Normal calibration data stay outside model selection.

1. **Enroll paired observations.** Within each supported group choose representatives of real pairs by a deterministic medoid partition on fit-only standardized features and observed metric channels. Fit one shared partition for A and G. Keep the pair identity and annotation. Ties use stable native identities. Fix a resource-feasible bank budget before examining OOD outcomes. Compare bank sizes by held-out normal predictive gain, including the one-template control. The choice of metric, bin resolution and support budget is an inductive bias.
2. **Initialize normalized predictions.** Let $n_j$ count references assigned to mode $j$ and $n_{jbv}$ count its observed symbol $v$ on channel $b$. Use $p_j^0=n_j/\sum_k n_k$ for nonempty clusters. In a fit-only acquisition stratum $u(h)$, e.g. measured range and visibility, initialize $\pi^0_{cj}(h)=(n_{ju}+\kappa p_j^0)/(\sum_k n_{ku}+\kappa)$ so an empty stratum recovers the group proportions. A positive starting law is $d^0_{cjb}(v)=(n_{jbv}+\kappa p^{\rm pool}_{cbv})/(\sum_u n_{jbu}+\kappa)$, where $\kappa>0$ and the pooled distribution has positive smoothing on every symbol. Back off to the pooled law when the channel has no observations. Treat the smoothing strength as a normal-only selection variable. Never initialize a missing class with fake exemplars.
3. **Start with those predictions.** Zero the final residual projections into the prior and emission logits. Keep their input representations nonconstant and their keys distinct, for example with deterministic channel and spatial encodings and keys derived from the enrolled frequencies. Use the predictive retention estimate below for the transition logit. A reset can still select the same state. Keep a control with retention fixed to one. The base score uses the empirical marginals and paired modes. This is a nonrandom initial decision. Strength is an empirical question. If all modes coincide, $C_c=1$ and there is no within-group pairing capability at initialization.
4. **Keep the model grounded.** Learn offsets to enrolled logits and priors jointly with spatial and prefix attention. The raw paired observations remain immutable. Learned distributions may drift away from their anchors. Check cross-modal prediction on unseen acquisitions and compare against removing the pairing while preserving marginals. Do not infer a physical prototype identity solely from an attention weight.

**How much of a template should persist?** Estimate the initial retention probability in forward block order from normal fitting queries disjoint from the reference records. At each block after the first, keep the previously computed prefixes fixed. For query $i$ in its annotated group let $u_i=\sum_j w^J_{b-1,j}L^J_{bj}$ be the probability of the new block if the old state persists, and $v_i=\sum_j\pi_b(j)L^J_{bj}$ the probability after a reset. For one starting parameter per block, shared across groups, solve

$$
s_b^0=\arg\min_{0<s<1}\left[-\sum_i\omega_i\log(su_i+(1-s)v_i)-\log s-\log(1-s)\right].
$$

Use positive query weights $\omega_i$ with fixed scaling. The last two terms are a symmetric Beta$(2,2)$ regularizer, chosen to keep the logit finite. The objective diverges at both endpoints and its second derivative is

$$
\sum_i\omega_i\frac{(u_i-v_i)^2}{[su_i+(1-s)v_i]^2}+s^{-2}+(1-s)^{-2}>0.
$$

The derivative has a unique root, obtainable by bisection. If every prediction agrees, the data supply no information and only the regularizer selects $1/2$. At the next block, recompute each query’s prefix using the transitions already initialized. This is a sequential statistical fit. Its uniqueness applies to one scalar conditional on the earlier blocks. It gives no global optimum for the whole chain. Learn a contextual residual on $\operatorname{logit}(s_b^0)$ during joint training. Report reference enrollment and scalar fitting costs separately from gradient training. “Before the first network update” includes this use of normal data.

A zero final residual projection blocks its upstream gradient on the first step. The last projection can move immediately if its input and output error have nonzero cross-moment. Check gradients and score changes after it opens. Zeroing both inputs and outputs, or duplicating symmetric templates, can leave a branch permanently inactive.

### A proper training objective and its limits

For an observed group $c$, use $\ell=-\log J_c=-\sum_t\log Z_c^t$. Average within groups and combine using positive fixed weights. Class balancing changes the target of a capacity-limited shared model. Within each group, correct nonuniform query sampling to the intended point law or explicitly model the sampled law. A class quota is not a population prior. Handle raw inlier-only groups as observed annotations when included. Coarse labels may be marginalized over compatible fine classes only with a specified annotation mechanism.

For the true conditional normal law $P_c$ and fixed measurements,

$$
\mathbb E_{P_c}[-\log J_c]=H(P_c)+D_{\rm KL}(P_c\Vert J_c).
$$

This identifies the joint predictive distribution in the realizable population limit. It does not identify a unique bank or a semantic OOD distribution. For the single-mode derivation, if $\gamma_j=\pi_{cj}f_{cj}g_{cj}/J_c$, the derivatives for a prior logit $s_j$ and a symbol logit $z_{jbv}$ are

$$
\partial_{s_j}\ell=\pi_{cj}-\gamma_j,\qquad
\partial_{z_{jbv}}\ell=\gamma_j\big(d_{cjb}(v)-\mathbf1\{v=x_b\}\big).
$$

For the state sequence, use the **smoothed** posterior of $j_b$, namely the normalized product of $w^J_{bj}$ and the backward message with $L^J$ in place of $F$. This follows by summing all path posterior weights containing that state. For unconstrained transition logits the derivative is $P(j_{b-1}=j\mid a,g,h,c)R_b(j,k)-P(j_{b-1}=j,j_b=k\mid a,g,h,c)$. Differentiate the structured transition through its actual parameterization. Filtering weights alone omit gradients from future blocks.

The final responsibility uses both streams. Geometry can thus change the gradient on an appearance prediction even when that prediction never sees geometry directly. Starved modes receive little gradient. These are derivatives at the logits. Shared upstream paths add their contributions by the chain rule. The hard minimum used at inference is outside the training objective. At a unique minimum, the local score derivative is that of the winning group, including all shared parameters and the pooled references. At a tie the minimum can be nondifferentiable.

### How close would normal likelihood have to be?

For covered groups, average the conditional KL errors over the real context and group weights to get $K$. By the log-sum inequality the KL of the observable mixture is at most $K$. Coarsening to the event $S\ge t$ gives

$$
d_{\rm bin}(f\Vert f_{\rm model})\le K,\quad
d_{\rm bin}(u\Vert v)=u\log(u/v)+(1-u)\log((1-u)/(1-v)).
$$

If $f_{\rm model}\le v=e^{-t}<a$ and $K<d_{\rm bin}(a\Vert v)$, then $f<a$ by monotonicity on these intervals. At $t=12.5-\log4$ and $a=7489/N$ the sufficient KL limit is about $1.31\times10^{-5}$ nats per point. This is an absolute discrepancy against the true law. A similar change in observed loss cannot establish it. If an uncovered fraction $u$ is present, the worst-case total FPR becomes $u+(1-u)f_{\rm covered}$. A tiny unsupported group can dominate the bound.

**A coverage stress calculation.** Relative to the mapped groups present in 206, the 201 calibration sequence contains $411{,}739+70{,}141=481{,}880$ parking or unmapped returns, i.e. $u=0.0097923$ of its eligible normals. Suppose only for this calculation that this fraction carried over to the evaluation population. To meet the sufficient count budget $7489/N$, even with zero false alarms on the remaining normals, at most $(7489/N)/u\approx0.395\%$ of those returns could trigger. The actual evaluation fraction and its errors are unknown. This is a sensitivity calculation. The count budget is sufficient for a particular AP bound, never a necessary condition for attaining that AP.

**Selection proposal for normal modeling.** Keep the initialization as a candidate. Choose the smallest held-out grouped normal NLL under a fixed weighting and alphabet, breaking exact ties in favor of the earlier candidate. Report normal score exceedances and per-group losses independently. Changing alphabets changes entropy, so compare resolutions on a common target or as separate studies. No normal-only selection rule can certify the best OOD AP. Choosing a model after seeing anomaly labels makes the resulting AP a development result.

Even for independent normal trials with a fixed threshold and zero false alarms, a one-sided 95% upper bound is $1-0.05^{1/n}$, since the zero-event probability is $(1-f)^n$. Reaching $7489/N$ by that argument would require 77,519 independent trials. A single drive with correlated returns does not provide that guarantee. Report drive-level variation and exposure. Do not count points as independent trials or convert a scan-level rate into a point-level rate.

### Why a better normal fit can lower AP even here

Take one group, one three-symbol appearance measurement and no G. For a uniform discrete base measure the reference is $B_A=3U/4+1/12$ elementwise. Thus $E=7/8+1/(24U)$ decreases in the predicted normal mass. Let true normal probabilities be $(0.0003,0.0002,0.9995)$ and all unknowns produce the first symbol. An initial model swaps the first two probabilities. Fitting the exact normal law decreases expected NLL by $0.0001\log(1.5)$ nats, yet moves the second symbol above the first. At the original validation prevalence the resulting AP falls from 60.08% to 47.45%. This is a counterexample for the proposed rule itself. It precludes claiming that the checkpoint criterion protects AP.

### How to audit performance retention

On a fixed labeled comparison population, suppose score changes have independently justified intervals $l_i\le S_i'\le u_i$. For example, if the absolute changes in $\log U,\log V,\log J,\log B_A,\log B_G$ for a point are bounded across groups by $d_U,d_V,d_J,d_A,d_G$, then

$$
|S'-S|\le\max\{d_A+d_U,\ d_G+d_V,\ d_U+d_V+d_J,\ d_A+d_G+d_J\}.
$$

The triangle inequality bounds each log ratio. Both log-sum-exp and the minimum are 1-Lipschitz in the maximum norm. Sort the positive lower endpoints in descending order as $l^+_{[k]}$. The $k$th highest actual positive score is at least $l^+_{[k]}$. At most $F_k^+=\#\{i:Y_i=0,\ u_i\ge l^+_{[k]}\}$ normals can precede or tie it. Therefore

$$
\mathrm{AP}'\ge\frac1P\sum_{k=1}^P\frac{k}{k+F_k^+}.
$$

This evaluates the consequences of a justified perturbation bound or numerical uncertainty. It cannot compare unrelated score scales from an archived AP alone. Use actual paired AP when both sets of scores exist. Labels used in this audit belong to evaluation and cannot determine training updates or checkpoint selection.

## 7. What could still defeat the model?

| Failure | Why it matters | Discriminating comparison |
| --- | --- | --- |
| The two streams repeat the same evidence | A frozen host already encodes shape | Measure the incremental predictive value and OOD ranking change from G at fixed A and context. Compare actual pairings to $U_cV_c$. |
| A rare normal mode is absent | All supported groups reject a legitimate point | Audit false alarms by actual group where available. Keep unknown fine labels separate. Examine parking and other coverage gaps in held-out normals. |
| One broad group excuses almost anything | If $J_c=B_AB_G$ then every ratio for that group is one and $S\le0$ everywhere | Track the winning group, the second-best gap and false negatives it absorbs. Do not delete a real group to improve AP. |
| A context feature reveals the target | Near-perfect normal prediction can coexist with perfect prediction of unknowns | Withhold the entire inner patch from the context computation and compare with acquisition conditions alone. Check normal boundaries next to unknowns separately. |
| Discretization erases distance | An extreme value and a routine return can share the same cell. The reference may coincide with the one-channel normal law | Preserve overflow symbols, measure collision frequency and compare a finer fixed representation. |
| The reference is too diffuse | Probability assigned to impossible observations reduces power on real ones | Compare the pooled predictor alone against the analytically relaxed reference with the same fitted normal law. |
| Local state changes explain an impossible whole | A path can select mutually incompatible parts of different exemplars | Compare fixed-state, independent-state and learned transitions under identical enrollment and measurement budgets. |
| An unknown has a coherent known appearance and shape | No contradiction appears in the available features | Record this failure separately from missing normal support. More layers cannot recover information the observations discard. |

### Minimal evidence that would justify an independent replacement

1. **Inspect the initial decision before training.** Check point identity, scores on single streams, per-group evidence, normal false alarms and complete-detector ranking. The zero-update model must actually discriminate. Its construction alone does not show it retains performance.
2. **Test the central mechanism.** In the same fitted model, compare one-stream scores, the same-group product $U_cV_c$ and the paired law $J_c$. Keep the candidate group set, masks, reference predictors and measurements fixed. Use the explicit separate-group and shared-group scores in Section 4. Treat their changes as ablations. Distinguish a gain from class agreement from a gain due to within-group pairing.
3. **Isolate learnable attention.** Compare empirical initial probabilities, a fitted model with no learned spatial dependence and the complete model. Keep real context, reference counts, parameter budgets and supervision comparable where applicable. Repeat the comparison with learned memory parameters initialized without pair identity but matched marginals if attributing gains to enrollment. Report costs. A favorable decomposition alone does not establish that this is the unique useful architecture.
4. **Measure the full ranking.** Use identical eligible returns and the same score precision, tie policy and evaluator for every variant. Compare against original SERVE. Report AP, AUROC, FPR95, recall at low false-positive counts and lost or recovered instances. Report per-sequence behavior and paired variation by resampling entire sequences and recomputing pooled AP. The 19 validation sequences cannot establish deployment transfer. No post-hoc spatial filter inherits the pointwise proof automatically.
5. **Interpret failures.** A normal likelihood gain without a paired OOD ranking gain leaves the main premise open. A repeated loss of rare normal support, no added conditional information, or a gain explained entirely by changing training exposure argues against replacing the original system. Keep the original result as reference until matched evidence establishes retention. The model, data split and evaluation protocol have not been changed.

### What has been checked

The checks below concern identities and arithmetic. No network training, inference benchmark, anomaly score measurement or deployment claim is involved.

- Exact rational enumeration of a small three-group, three-template model checked both marginals, the background integral against polynomial integration, four normalized alternative laws, missing streams and 999 orderings across 135 group-observation cases.
- In a three-block, three-state model with causal within-stream dependencies, explicit summation of the 27 paths agreed with all three forward recursions, the smoothed responsibilities and both directions of prediction. This covered fixed, independent and intermediate transitions. The largest absolute difference across 3,459 comparisons was below $5\times10^{-16}$. Central differences for 51 prior, transition and emission derivatives agreed within $5\times10^{-11}$.
- All nonconstant binary label strings of lengths 2 through 9 and contiguous score tie partitions gave 173,740 rankings and 840,078 threshold checks. The grouped AP identity and both count bounds held. The interval bound also passed 32,100 small cases with attainable scores inside their stated intervals. These finite checks supplement the proofs.
- An additional 625 refinements checked cancellation under proportional bin splits. A dependent eight-step binary example was enumerated to check the stochastic bounds and the unit expectation of the compensated product.
- The paired versus shared-group score difference and winner bounds were checked on 15,625 combinations of positive ratios.
- The binomial examples use finite sums with rational probabilities. The normal coverage counts use the original native-slot convention and verified local normal records. Validation prevalence comes from the eligible manifest entries. The original detector metrics come from the archive.

## Appendix A. Original motivations and constraints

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

The [original readout](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L2190-L2206) combines appearance, geometry and a spatially verified interaction score. The concern is where scalar reduction loses class identity. If appearance supports one class and geometry supports another, two strong scores alone cannot tell us whether the evidence agrees on a class.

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

### What a replacement must preserve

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

### Original appearance implementation

**Original computation.** The [paper implementation](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L2657-L2706) processes the same returns twice. The second view rotates the scan by 180 degrees around the vertical axis and shifts the voxel grid by half a cell. Both views map back to the same point identities. They are two representations of one observation.

The [appearance head](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L602-L641) combines decoded features with point coordinates, remission and subvoxel offsets. Each 48-dimensional embedding yields energies for 19 classes with four modes per class. Two different questions contribute to the appearance score.

- **Does one class stand out?** The ambiguity score is a smooth minimum of the class energies minus their mean. Adding the same constant to every energy leaves it unchanged. The detector takes the less ambiguous view and retains its class energies. The winning class also affects spatial verification.
- **Does a normal reference explain both views?** The [reference search](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/train.py#L2768-L2798) measures the root mean square distance from both embeddings to the same reference in the fitted metric. This can expose a poor match even when one class wins decisively.

The original model scales and sums these signals before spatial processing. High-dimensional appearance also enters joint verification. The question is where the scalar reduction discards useful distinctions.

## Appendix B. Where the architecture comes from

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

In the normalized probability derivation use unit temperature and negative log emission probabilities. A freely changed temperature requires renormalization over outcomes. The message $m$ summarizes the most relevant values. The energy $F$ retains the overall cost. Adding $b$ to every cost leaves the weights unchanged and raises $F$ by $b$. For fixed priors,

$$
F=\min_{p\in\Delta}\left[\sum_j p_j e_j+\tau D_{\rm KL}(p\Vert\pi)\right],
\qquad \frac{\partial F}{\partial e_j}=w_j.
$$

Subtracting $F$ from the objective leaves $\tau D_{\rm KL}(p\Vert w)$, so attention is the minimizing distribution. This also exposes a risk. A very sharp distribution gives poor alternatives little gradient.

For $e_j=\lVert q-k_j\rVert^2$, the term $\lVert q\rVert^2$ cancels in the weights but must be restored in the energy. Keep a meaningful distance scale. A free query-dependent offset is invisible to class cross-entropy and can arbitrarily reorder OOD scores. Normalized embeddings also discard radial differences. Retain a separate metric measurement if those differences matter.

This connects [prototype distances](https://arxiv.org/pdf/1703.05175), [normal memory addressing in MemAE](https://arxiv.org/pdf/1904.02639) and [free energy for OOD detection](https://arxiv.org/pdf/2010.03759). These ingredients have precedents. Their utility for the proposed joint decision needs testing.
