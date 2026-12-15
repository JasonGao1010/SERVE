# ATGFormer for point-wise semantic out-of-distribution segmentation

*Theory and proposed method · Single-scan LiDAR · Normal-only fitting*

## Abstract

A car misclassified as a truck is known. An unknown object confidently classified as a car is still unknown. We ask when physically distinct LiDAR observations can improve a pooled ranking of these returns. A point queries normal modes of paired reflection and geometry using visible sparse 3D and bird's-eye context. A log-mixture supplies posterior attention, absolute support and both conditional predictions. These operations alone cannot identify semantic novelty. In particular, the first full-set decoder can have perfect class-withdrawal AP and constant deployed scores.

We derive the change in population average precision (AP) when a fixed ranking receives a bounded correction. It depends on how the correction separates unknown and known returns **at the same baseline score**. A normal-only regression estimates the conditional means, second moments and cross-covariances of the two template responses. We prove a sufficient condition for a positive AP derivative, give a finite-step bound and derive a separate exact identity for exported scores with ties. The assumptions on unknowns are explicit and falsifiable. No improvement on STU or claim of novelty follows from the mathematics alone.

## Design at a glance

**Current theoretical candidate.** Read Sections 1–5 and 7.1 for the physical model, [Section 10](#10-which-new-evidence-can-improve-a-full-set-ranking) for the ranking problem, [Section 11](#11-a-score-direction-learned-from-normal-pairs) for the readout and [Sections 12–14](#12-when-normal-fitting-controls-an-ap-direction) for assumptions, estimation, selection and evaluation. The proposed score is **(30)**. It keeps the frozen baseline inside the graph. The new branches learn from real normal observations through **(26) and (28)**. Neither a separate anomaly teacher nor withdrawal labels enter those losses. The baseline remains a deployment dependency. This is a mathematical proposal. The [current implementation](train.py#L1575) and [experimental protocol](program.md) have not been changed.

**Reference design.** Sections 6–9 retain the original regional reasoning, class minimum (16), proxy training (19)–(21) and conversion (22) to make the failure analysis in Appendix I reproducible. The context query (14) and its bound (15) are reused. The rest of the reference readout and its proxy checkpoint rule are excluded from (30). Keeping the original equation numbers distinguishes prior results from the new conditional claims.

```mermaid
flowchart TD
    X["One native XYZI scan"] --> S["Frozen inherited graph<br/>full known set, native score S"]
    X --> P["Native identities and ray masks"]
    P --> H["Outer rays only<br/>sparse 3D and BEV context"]
    P --> A["Inner reflection A"]
    P --> G["Inner geometry G"]
    H --> Q["Point and class queries<br/>bounded prior in Eq. 14"]
    T["Paired normal modes<br/>means, scales, tanh correlation"] --> Q
    T --> E["Mode evidence<br/>Eqs. 8 and 9"]
    A --> E
    G --> E
    Q --> F["Separate posterior and support<br/>for each visible view"]
    E --> F
    F --> D["Aligned view descriptors<br/>Eq. 27"]
    H --> M["Normal moment predictions<br/>conditioned on S and context"]
    S --> M
    D --> U["Centered quadratic discrepancy<br/>Eq. 30"]
    M --> U
    S --> O["Bounded score update<br/>one score per native point"]
    U --> O
    classDef physical fill:#e0f3ed,stroke:#19745c,color:#153b35
    classDef semantic fill:#fff0d9,stroke:#9d6021,color:#573410
    classDef readout fill:#e9efff,stroke:#385f9d,color:#17335e
    class H,A,G,Q,T,E,F,D physical
    class S semantic
    class M,U,O readout
```

*Figure 1. Proposed deployment.* Only the outer observations and permitted acquisition conditions enter the prior. The A and G measurements in the evidence block are evaluated separately for (27). Their joint score trains the paired template law in (26). The unrestricted baseline enters after prediction, at the moment readout and final update. At zero step return its native output directly.

| Question | Result | Where to look |
|---|---|---|
| What is unknown? | True category outside the known set, evaluated by pooled AP | Section 1 and Appendix A |
| Which measurements are complementary? | Separate ray responses with common permitted conditions | Sections 2–3 and Appendix B |
| What changes at inference? | Mode probabilities and query states, never stored normal rows | Sections 4 and 7.1, Appendix C |
| What replaces the evidence dot product? | Masked normalized quadratic evidence | Section 5 and Appendix D |
| What can fail? | Common-class reasoning, uncalibrated costs, withdrawal ranking and class-level transition | Sections 6–9 and Appendices E–I |
| What is learned for the new score? | Conditional moments of frozen paired descriptors | Section 11 |
| When could AP improve? | Positive weighted conditional separation, with a step small enough to retain the gain | Sections 10 and 12 |
| What establishes an observed gain? | Positive grouped AP change on the same eligible points | Sections 13–14 |

## 1. Estimand and scope

Let $\mathcal X=(x_i)_{i=1}^N$ be one scan in native order, with $x_i=(\mathbf p_i,I_i)$, position in sensor coordinates and recorded remission. Let $Y_i$ denote the actual category of a return, $\mathcal C$ the known semantic set and

$$
Z_i=\mathbf 1\{Y_i\notin\mathcal C\},\qquad
s_i=f_\theta(\mathcal X,i;T_{\mathcal C})\in\mathbb R.
$$

Larger scores mean stronger rejection. A known-class error incurs a false positive if alarmed. An unknown classified confidently as a car remains positive. A scan supplies only a partial observation of an object. Two different identities can give indistinguishable returns. The union of observed support sets is a model of *explainability*, with no guarantee of recovering semantic membership everywhere.

The primary endpoint is pooled point AP. The [STU evaluator](vendor/stu/compute_point_level_ood.py) and [project protocol](program.md) define eligibility, score units and comparisons. Preserve original point identities, float32 ties, the inclusive 2.5–50 m interval, nonzero labels and the five-positive scan rule. Raw 2 denotes an unknown. All other valid nonzero labels denote inliers. The [normal reader](prepare.py) maps fine labels into the host vocabulary where possible. A known return without a fine label has a known full-set target and an **undetermined** subset target. It cannot supply a negative label for every known class. Never infer its target from the host winner.

### 1.1 What a rank correction buys

Let $P$ and $N_0$ denote the pooled positive and negative indices, with $|P|>0$. For ratios of prevalences assume both populations have positive mass. For each $i\in P$ let $A_i$ and $B_i$ count positives and negatives, respectively, with scores at least $s_i$. Group ties at their common threshold. Each tied block contributes its recall increment times its precision, hence

$$
\operatorname{AP}=\frac1{|P|}\sum_{i\in P}\frac{A_i}{A_i+B_i}.
\tag{1}
$$

For neighboring ranks occupied by two singleton score groups at $k,k+1$ containing a negative followed by a positive, with $m$ positives above both, swapping them improves AP by $(m+1)/[|P|k(k+1)]$. Only that positive changes precision. This explains why correcting an early inversion can outweigh many late corrections. A common strictly increasing transform preserves the ranking. A scan-specific transform can reverse cross-scan pairs.

For continuous scores let $R(t)$ and $F(t)$ be the positive and negative survival functions. At prevalence $\rho$, precision is $R/(R+\kappa F)$ with $\kappa=(1-\rho)/\rho$. Holding recall fixed, its derivative in $F$ is $-\kappa R/(R+\kappa F)^2$. Improving mean normal fit can leave the relevant tail unchanged. For example, if all positives score 20, reducing most negatives from 1 to 0.9 while moving one in ten thousand from 10 to 100 improves the mean negative score and lowers AP.

### 1.2 What normal data cannot identify

For fixed class-conditional observation densities, likelihood-ratio thresholds maximize recall at each false-positive budget. To see this, take $A=\{q/p>t\}$ for unknown density $q$ and normal density $p$. For any region $B$ with the same normal mass, the integral of $(\mathbf1_A-\mathbf1_B)(q-tp)$ is nonnegative. This proves the claim, with boundary randomization when needed. It motivates $\log q-\log p$ as a population ranking reference. Correlated points and ties still require direct evaluation of (1).

In the absence of restrictions relating the two populations, normal observations alone cannot identify $q$. Two unknown worlds can concentrate mass on opposite sides of a pair of equally plausible normal observations. Their preferred rankings reverse while the training law stays fixed. All rejection objectives below therefore make a transfer assumption. The reference proxy assumed transfer from withheld categories. Sections 10–12 instead identify changes in the conditional moments of paired observations that are sufficient for a local gain.

## 2. Why a template, and what it represents

Let $A$ be measured appearance, $G$ measured geometry, $D$ the shared acquisition conditions and $H$ the surrounding observations. The desired additional information is $I(Z;G\mid A,H,D)$ and $I(Z;A\mid G,H,D)$. Both vanish as training diagnostics when $Z$ is constant. If $G$ is a deterministic function of $A,H,D$, the first quantity vanishes even at deployment. Two projections of one feature cannot recover discarded measurements. Conversely, forcing $I(A;G\mid H,D)=0$ would remove a potential detection signal.

**Example.** A normal law puts half its mass at each of $(a_1,g_1)$ and $(a_2,g_2)$. An alternative puts half at each crossed pair. The two marginals are identical. No marginal score separates the laws, while a joint score can. This construction establishes a role for relationships. A direct joint network could represent them as well. The argument for explicit templates is parameter sharing, testable identity and reuse across queries.

Let $T_c=\{t_{cm}\}_{m=1}^{M_c}$. Class $c$ specifies semantic membership. Mode $m$ specifies a permissible local observation, possibly a surface, part or viewpoint. We do not assume part labels. Different points can share a class while using different modes. In the conditionally independent discrete case the class joint probability table factors as $U_c\operatorname{diag}(\pi_c)V_c^\top$, of rank at most $M_c$. A small bank economizes on parameters only if that approximation is adequate. Section 5 permits dependence inside a mode.

The class is the outer index of the bank. The mode is its inner index. A region supplies shared context. A point specifies the output location. Only points and class-indexed modes require persistent identities. A dynamic hypothesis is a distribution over these modes. This removes the need for separate free query banks for parts, instances and every point–class pair.

## 3. Observations and permitted information paths

### 3.1 Heterogeneous encoding

Define range $r_i=\|\mathbf p_i\|$ and direction $u_i=\mathbf p_i/r_i$ for a valid return. Select neighbors by angular position with azimuth wraparound. For an inner ray $j$ define paired responses

$$
a_{ij}=\frac{I_j-I_i}{|I_j|+|I_i|+10^{-8}},\qquad
g_{ij}=\frac{r_j-r_i}{\max(r_i\|u_j-u_i\|,10^{-9})}.
\tag{2}
$$

The first describes local reflection contrast. The second scales a depth change by transverse ray spacing. A large value may reflect occlusion. Neither measurement is itself an alarm. The [existing measurement construction](prepare.py#L584) uses 16 inner and eight outer angular positions. Reuse these as the first observable targets. This is a design choice, not a claim of optimal resolution. A missing ray carries a mask. It is never a measured zero. Repeated native identities cannot count as independent measurements.

| Representation | Content | Responsibility |
|---|---|---|
| Point $P_i$ | Native slot, center return and fine residuals | Preserve boundaries and small objects through the decoder |
| Ray appearance $A_i$ | Visible inner remission responses and angular offsets | Supply physical appearance evidence |
| Geometry $G_i$ | Inner depth responses and local 3D structure | Supply shape evidence and physical relations |
| Region $H_i$ | Sparse voxel neighborhoods and a height-pooled BEV representation | Refine plausible modes over a larger field of view |
| Semantic feature $S_i^{\mathrm{sem}}$ | Continuous features of the inherited two-view point encoder | Supply category discrimination at verification time |
| Conditions $D_i$ | Allowed center range, direction, ray pattern and visibility | Define which observations were possible |

These are different roles for one scan. BEV and voxels reorganize shared data. They confer no independent sensor information by themselves. If a cell emits one shared score, it forces $n_b^+ n_b^-$ unlike pairs to tie inside that cell. A point query retaining its own observations can separate them even when the context is shared. Keep height-resolved 3D evidence for local shape. Use BEV for horizontal context and retain the point-to-voxel map through every scale.

### 3.2 Separate prediction from unrestricted verification

In the conditional branch, $D_i$ admits the center position. The target is the inner *response* conditional on that position. Withholding $g_{ij}$ also excludes the target neighbor's XYZ, range-dependent offsets, cell membership and any feature computed using them. Withholding $a_{ij}$ excludes the target remission and its derivatives. A visibility mask conditions the task on observing a return. It does not establish independence from occlusion.

A concrete first implementation computes $H_i$ from the outer ray observations only, removing any inner identities before spatial encoding. Sparse local 3D cells retain height. Pooling those visible cells along height yields the context view. A larger field may use fixed angular blocks with a guard band covering every target ray. Remove the whole block before voxelization, share one masked context pass among its targets and use the same assignment at inference. Check exact identity exclusion even at the azimuth seam. Cost grows with the number of context passes. The local construction avoids a separate full backbone invocation per point.

Full-scan semantic features, unrestricted scene features and the center's fine details may enter the final discriminative verification. They cannot condition a claimed blind prediction of a measurement they reveal. Stopping gradients does not remove forward information. Perturb a hidden response while fixing allowed inputs, indices and masks. The predicted distribution must remain unchanged, while its evaluation on the changed target may change. Perturbing a visible response should be able to change the forecast. Training and inference use the same visible sets.

## 4. One operation for support, attention and prediction

Suppress the point, class and condition indices. Let $\pi_m>0$ sum to one within a class. For finite mode log evidence $e$ define

$$
F_\pi(e)=\log\sum_m\pi_m\exp(e_m),\qquad
w_m(e)=\frac{\pi_m\exp(e_m)}{\sum_j\pi_j\exp(e_j)}.
\tag{3}
$$

**Proposition 1 (retained scale).** Differentiating (3) gives $\nabla F_\pi=w$ and $\nabla^2F_\pi=\operatorname{diag}(w)-ww^\top$. For any scalar $b$, $w(e+b\mathbf1)=w(e)$ while $F_\pi(e+b\mathbf1)=F_\pi(e)+b$. Attention weights alone cannot recover this common offset. For two equally likely keys $(1,0),(-1,0)$ and unit Gaussian scale, moving a query from $(1,0)$ to $(1,10)$ leaves the weights unchanged and reduces support by 50 nats. A learned unconstrained offset can also fake support. Section 5 specifies its source.

For visible evidence $e$ and new conditional log evidence $v$, define the block's verification operation

$$
\boxed{\mathcal A_\pi(e,v)=F_\pi(e+v)-F_\pi(e)
=\log\sum_m w_m(e)\exp(v_m).}
\tag{4}
$$

If $e_m=\log p(X\mid m)$ and $v_m=\log p(Y\mid X,m)$, (4) equals $\log p(Y\mid X)$. Using the marginal law for each conditional value requires $Y$ independent of $X$ given that mode and the shared conditions. The value is the log score of the actual target under a predictive mixture. Averaging mode means before evaluating the target can assign a fictitious mean between two legitimate modes. Averaging log scores instead gives a lower bound by Jensen's inequality.

**Proposition 2 (adaptation has a cost).** Write $w'=w(e+v)$. Since $\log(w'_m/w_m)=v_m-\mathcal A_\pi(e,v)$, averaging under $w'$ gives

$$
\mathcal A_\pi(e,v)=\langle w',v\rangle-D_{\mathrm{KL}}(w'\Vert w).
\tag{5}
$$

More generally, substitution gives $\langle q,v\rangle-D_{\mathrm{KL}}(q\Vert w)=\mathcal A_\pi(e,v)-D_{\mathrm{KL}}(q\Vert w')$ for any distribution $q$. Thus $w'$ maximizes fit minus adaptation cost. The dynamic state can change drastically without rewriting the stored normal reference. Adding a second penalty for the same KL counts adaptation twice.

**Why keep a static reference?** The update $t^{l+1}=t^l+\eta(x-t^l)$ leaves squared residual $(1-\eta)^{2L}\|x-t^0\|^2$. A common strictly positive factor preserves ranks of the squared residuals. A zero factor collapses them. Input-dependent contraction can erase exactly those deviations we want to detect. Even minimizing $\|x-t\|^2+\lambda\|t-t^0\|^2$ gives just $\lambda\|x-t^0\|^2/(1+\lambda)$ for common $\lambda$. Our bank is learned across normal scans and read-only during inference. The posterior is temporary and discarded after the scan.

### 4.1 Joint and directional explanations

Use $e_A,e_G$ for marginal mode log densities and $k$ for the within-mode log density ratio $\log[p(A,G\mid m)/(p(A\mid m)p(G\mid m))]$. Then

$$
S_A=F_\pi(e_A),\quad S_G=F_\pi(e_G),\quad
S_{AG}=F_\pi(e_A+e_G+k).
\tag{6}
$$

On finite positive marginal and joint support the two conditional log scores are $S_{AG}-S_A$ and $S_{AG}-S_G$. Their sum counts the same compatibility twice. In particular,

$$
\begin{aligned}
C_{\mathrm{between}}&=F_\pi(e_A+e_G)-S_A-S_G
=\log\sum_m\frac{w_m(e_A)w_m(e_G)}{\pi_m},\\
C_{\mathrm{within}}&=S_{AG}-F_\pi(e_A+e_G),\\
S_{AG}&=S_A+S_G+C_{\mathrm{between}}+C_{\mathrm{within}}.
\end{aligned}
\tag{7}
$$

The first correction rewards agreement on a mode relative to its prior. The second asks whether deviations within that mode fit together. If $e_G$ is constant across modes, $C_{\mathrm{between}}=0$. Its constant still contributes to $S_G$. For missing geometry, marginalize it out, setting its log contribution and associated interaction to zero. A rare but uninformative measurement and an absent measurement have different meanings.

A useful caution follows from (7). Choosing the product of normal marginals as the only reference density yields only the compatibility ratio. A pair can be consistent and individually unsupported. Conversely a learned null logit $b$ gives acceptance $\sigma(S_{AG}-b)$, but a freely moving $b$ cannot identify true OOD odds. Both readouts retain absolute support information and avoid an unconstrained null model.

## 5. A tractable evidence projection

### 5.1 Measured targets and normal scales

The first candidate scores the observed pairs in (2). For a fixed visible pattern, stack valid coordinates into $a,g$. Fit mode means and positive diagonal scales in fixed measurement units. Let the standardized residuals be $u=(a-\mu_A)/\sigma_A$ and $v=(g-\mu_G)/\sigma_G$, with elementwise division. The marginal Gaussian log scores have the form

$$
e_A=-\tfrac12\sum_j[u_j^2+2\log\sigma_{Aj}+\log(2\pi)].
\tag{8}
$$

Use the corresponding expression for $G$. Throughout, $S_{ic}$ is a log score indexed by point and class, while $S_i^{\mathrm{sem}}$ denotes the unrestricted semantic feature. The normalizer penalizes unbounded expansion. For log variance $b$, the negative log score derivative is $(1-u_j^2)/2$. Learn the scale from repeated normal observations with a positive lower bound tied to measurement precision or independently estimated normal noise. A component can otherwise concentrate on one sample. Missing coordinates drop out of both the residual and the normalizer. With no valid pair the physical likelihood is one, providing zero log evidence.

A Gaussian on real coordinates is a working density for bounded, quantized contrast and potentially heavy-tailed depth changes. It is not the exact mass function of the sensor. Use fixed units at training and inference. If modeling digitized bins explicitly, integrate the density over the observed bins, including boundary mass. Compare a heavier-tailed density at matched capacity if the measured tails demand it. A common monotone transformation of one radial distance cannot improve AP by itself.

For a learned representation free to shrink, $f_\theta(x)\equiv0$ and concentrated templates can minimize the fit loss while eliminating discrimination. Using raw held-out targets fixes the target space. The semantic path has its own label supervision. A density in learned feature coordinates cannot be called a density of raw returns without the appropriate change of variables.

### 5.2 A normalized tanh interaction

For each observed ray pair let $r_j=(1-\epsilon_r)\tanh(\alpha_j)$ with $0<\epsilon_r<1$. Suppress the mode index. A unit-variance bivariate Gaussian with off-diagonal $r_j$ has determinant $1-r_j^2$. Subtracting its marginal log densities gives

$$
k=\sum_j\left[
\frac{r_j u_jv_j-\tfrac12r_j^2(u_j^2+v_j^2)}{1-r_j^2}
-\tfrac12\log(1-r_j^2)
\right].
\tag{9}
$$

At zero initialization $k=0$ and $\partial k/\partial\alpha_j=(1-\epsilon_r)u_jv_j$. A mode's log-likelihood gradient additionally carries its posterior responsibility. This permits a gradient from measured residual co-variation. The expected gradient can vanish. A free bilinear bonus without the quadratic and determinant corrections need not be a normalized density.

For $r=0.8$, $(u,v)=(2,2)$ and $(2,-2)$ have identical independent scores. Their joint log scores differ by $8r/(1-r^2)=17.78$ nats. This is an illustrative identity, not a measured detection gain. Correlation can reflect acquisition physics or the shared center in (2). A class-independent correlation control and matched range, visibility and surface conditions test whether category-specific knowledge helps.

The working likelihood uses independent ray pairs **conditional on a mode and the permitted conditions**. Shared centers and surfaces challenge this approximation. For complete vectors a richer alternative uses the whitened cross-covariance $U\operatorname{diag}(r)V^\top$ with orthonormal columns. Singular values below one ensure positive definiteness by the Schur complement. Apply (9) to $U^\top u,V^\top v$ and leave orthogonal complements marginal. With missing dimensions the observed covariance submatrix must be marginalized first. Dropping arbitrary projected channels is generally wrong. More modes can also absorb dependence, so compare at fixed total capacity.

### 5.3 Matrix form

For diagonal precision $\lambda_m$, (8) is an extended dot product

$$
e_{im}=[x_i,x_i^{\odot2},1]
[\mu_m\odot\lambda_m,-\lambda_m/2,b_m]^\top,
\quad
b_m=\tfrac12\sum_j(\log\lambda_{mj}-\mu_{mj}^2\lambda_{mj}-\log(2\pi)).
\tag{10}
$$

For (9), each observed pair contributes a quadratic in $(a,g)$. With precision $J$ and mean $\mu$, project $[1,a,g,a^2,ag,g^2]$ onto

$$
[\tfrac12\log|J|-\log(2\pi)-\tfrac12\mu^\top J\mu,
(J\mu)_1,(J\mu)_2,-J_{11}/2,-J_{12},-J_{22}/2].
$$

This vector $C(J,\mu)$ evaluates the **joint** log density directly. Use it once in place of $e_A+e_G+k$. To evaluate only $k$, use $C(J,\mu)-C(J_0,\mu)$ where $J_0=\operatorname{diag}(\sigma_A^{-2},\sigma_G^{-2})$ is the precision of the product of marginals. In general $J_0$ differs from the diagonal of $J$. At zero correlation the difference vanishes exactly. Adding the joint projection to the sum of the two marginal scores would count both marginal densities again.

Multiply the **whole** feature tuple by its visibility bit, including the constant. This yields a batched product with template coefficients shared across returns. Conditioning the coefficients arbitrarily on each point would break this factorization. The physical model conditions the mode weights on $D,H$ and keeps the stored measurement coefficients shared. Validate cancellation near the mean against direct residual evaluation before adopting a fast path.

## 6. Region and class reasoning

This section derives a regional diagnostic and a message for the reference decoder. They illustrate what a common explanation would require. In (30) outer-region information enters through the prior and the conditioning variables.

### 6.1 Why class and local mode have different scopes

Let $d_{ic}$ be a point's cost for class $c$ and $b_i\geq0$ fixed region weights. The extra cost of one common explanation is

$$
\Delta_R=\min_c\sum_{i\in R}b_i d_{ic}
-\sum_{i\in R}b_i\min_c d_{ic}
=\min_c\sum_{i\in R}b_i(d_{ic}-\min_k d_{ik})\geq0.
\tag{11}
$$

For positive weights equality holds exactly when the sets of best classes share a member. Each point can use a different local mode within that class. A wheel and door may share vehicle identity without sharing a surface template. A physically connected unknown assembled from familiar parts may have high individual support and positive $\Delta_R$. A car next to a road can yield the same numbers. Membership must have its own evidence.

A different, point-specific calculation uses a log-mixture on negative costs. For neighbor class evidence $n$ excluding $i$ and center class evidence $e_i$, the cost of adding $i$ relative to its context-free support is

$$
C_i^R=F_\pi(e_i)-\mathcal A_\pi(n,e_i).
\tag{12}
$$

It vanishes for constant $n$. It is positive exactly when neighbor conditioning lowers the center's mixture support, or equivalently when $\operatorname{Cov}_{c\sim\pi}(\exp n_c,\exp e_{ic})<0$. This follows by clearing the two positive mixture normalizers. Assigning (11) uniformly to every point would spread the alarm over the background. Equation (12) measures the center's contribution and can be negative. It still cannot tell which side of a physical boundary is unknown.

### 6.2 A physical relation and a signed message

Estimate $b_{ij}\in[0,1]$ from relative 3D position, ray separation, visibility and surface continuity before looking at class agreement. A neighbor sharing the tested structure has conditional likelihood ratio $\exp(e_{jc})$ against background. A nonmember has ratio one. Marginalizing a Bernoulli membership gives

$$
m_{ijc}=\log(1-b_{ij}+b_{ij}\exp e_{jc}).
\tag{13}
$$

It vanishes for $b=0$ or $e=0$ and equals $e$ for $b=1$. When $e<0$, $\partial m/\partial b=(\exp e-1)/(1-b+b\exp e)<0$. Unrestricted training can suppress a contradiction by cutting the edge. Fit the relation with determined normal boundaries and same-region pairs, exclude ambiguous supervision, and block rejection gradients into this predictor in the first comparison. Check boundary retention separately from mean pair error. A same-category label alone cannot establish same-instance membership.

Equation (13) is a log likelihood ratio only for the stated conditional mixture. Reusing the same geometry to choose an edge and to score it can violate that interpretation. In the discriminative region path it is a signed message. Use normalized nonnegative attention over visible neighbors to limit duplicate density effects. Empty neighborhoods return the baseline. For a strict center-excluded forecast, use only permitted geometry and neighbor states with no direct or multihop path back from the hidden response. A cached full-scan neighbor feature is insufficient.

## 7. Context refinement and the reference decoder

Section 7.1 is shared. Sections 7.2–7.4 specify the reference decoder (16) examined in Appendix I. Equations (7), (11) and (12) are diagnostics or alternative decompositions.

### 7.1 A repeated block with a fixed reference

For each point and represented class, let $\pi^0_{icm}$ be positive normalized mode weights estimated from normal observations conditional on allowed acquisition conditions. The learned template identities and their coefficients are fixed during a scan. Each refinement layer reads a class embedding, its mode keys, the point's allowed condition embedding and the visible region tokens. Use scaled dot-product cross-attention over the local occupied 3D cells and their BEV summaries, with separate positional projections and visibility masks. Index queries by $(i,c)$ using a shared class projection plus the local condition embedding. Reuse projected cell keys and values. An empty context sets both the attended vector and the entire offset to zero so the prior stays unchanged. The hidden query is carried between layers. Each layer can read out a scene-conditioned mode offset relative to the original prior. Only $h^l$ recurs. Intermediate mode probabilities never feed the next query and can be omitted.

For concreteness, let $U_i$ contain the visible projected region tokens and $t_{cm}$ the stored modes. For each class set $q^0_{ic}=W_C e_c+W_DD_i$ and $h^0_{ic}=q^0_{ic}$. The primary refinement shares its projections and FFN across layers, with layer-specific hidden gates and a shared output gate. The update is

$$
\begin{aligned}
a^l_{ic}&=\operatorname{Attn}(h^l_{ic},K(U_i),V(U_i)),\\
h^{l+1}_{ic}&=q^0_{ic}+\tanh(\gamma_l)\odot
\operatorname{FFN}([h^l_{ic},a^l_{ic},q^0_{ic}]),\\
\delta^{l+1}_{icm}&=B\tanh(\eta)
\tanh\left(\langle W_h h^{l+1}_{ic}, W_t t_{cm}\rangle/\sqrt d\right),\\
\pi^{l+1}_{ic}&=\operatorname{softmax}_m(\log\pi^0_{ic}+\delta^{l+1}_{ic}).
\end{aligned}
\tag{14}
$$

Use one zero-initialized outer gate per new path and a nonzero candidate behind it. For (14) initialize the shared $\eta$ at zero and the hidden gates $\gamma_l$ at nonzero values. Only the final offset enters the loss. Earlier layers receive gradients through the hidden states once the output gate opens. A zero outer gate delays gradients into its contents. Zeroing the candidate simultaneously can leave the path dead. States at later layers replace the offset estimate against $\pi^0$. Repeatedly adding the same measurement would turn $p(x\mid m)$ into $p(x\mid m)^L$ and spuriously sharpen decisions. Conditional predictions use the final $\pi^L$ before either withheld response is read. Dynamic posteriors from (3)–(6) may then enter unrestricted verification.

**Proposition 3 (bounded prior influence).** If $|\delta_m|\leq B$, then $\exp(-2B)\leq\pi^L_m/\pi^0_m\leq\exp(2B)$ by bounding the numerator and its normalizer. Summing against any nonnegative fixed likelihood and taking logs gives

$$
|F_{\pi^L}(e)-F_{\pi^0}(e)|\leq 2B.
\tag{15}
$$

This bound is independent of depth. A class with one mode gets no benefit from prior redistribution. A mode with zero prior cannot be recovered by this update. The bound covers only the specified prior path.

### 7.2 From physical likelihood to class masks

First compute $S_{ic}=F_{\pi^L_{ic}}(e^A_{ic}+e^G_{ic}+k_{ic})$. A common class offset in neighbor messages would disappear in the within-class softmax. To preserve class-level conflict, apply (13) **after** local mode marginalization. For the unrestricted branch keep the fixed reference mixture of the represented physical classes $\mathcal B$,

$$
e_{jc}=S_{jc}-\log\sum_{k\in\mathcal B}p_k\exp S_{jk},\qquad \sum_{k\in\mathcal B}p_k=1.
$$

Set the message to zero for an unavailable class measurement. The reference weights and bank are fixed across output-mask interventions. The denominator sees physical classes later masked from the output. This is a **withdrawal of eligible decisions**, not a blind class holdout. Appendix G distinguishes the separate transfer test, in which the entire reference law must be refitted without the audit classes. Form $n_{ic}=\sum_{j\ne i}\omega_{ij}m_{ijc}$ once from the immutable local scores. Use normalized geometry-only attention over distinct nonself candidates, zero when empty. Uniform weights are the zero-logit control. The learned geometry selectivity is in $b_{ij}$. Do not normalize away an entire neighborhood of tiny memberships. This avoids repeated feedback from the center. Treat $n$ as contextual information. Test (12) separately with target-excluded features if a predictive interpretation is claimed.

Adding the same constant to every $S_{jk}$ cancels in $e_{jc}$. Thus (13) transmits relative compatibility and discards absolute neighbor support. For $q_{jk}=p_k\exp(S_{jk})/\sum_a p_a\exp(S_{ja})$, the derivative of $e_{jc}$ with respect to $S_{jk}$ is $\mathbf1\{k=c\}-q_{jk}$. A class excluded at the minimum can still receive gradients. Fixed membership and a fixed list of classes do not detach their scores. Equation (11) remains a diagnostic. Even on a connected pair with costs $(0,D),(D,0)$ and unit weights, (16) permits two zero scores when its residual gate is closed, although $\Delta_R=D>0$.

The following reference energy keeps a direct semantic and point path. Let $d^S_{ic}$ be the distance of the inherited continuous semantic feature to the nearest enrolled class reference in inherited standardized coordinates. Use finite normal-only scale factors fixed across subsets. Let $J_i$ count visible response pairs. Define

$$
\begin{aligned}
d^0_{ic} &= d^S_{ic}-S_{ic}/\max(1,J_i),\\
d_{ic} &= d^0_{ic} + B_V\tanh(\gamma_V)\tanh
 f_\theta(P_i,S_i^{\mathrm{sem}},e_c,n_{ic},w_{ic},S_{ic},D_i),\\
M_{ci} &= \sigma(-d_{ic}),\qquad
s_i(\mathcal K)=\min_{c\in\mathcal K}d_{ic}.
\end{aligned}
\tag{16}
$$

Here $w_{ic}$ is the joint mode posterior. A projected posterior mean or other fixed-size moment can replace the explicit vector inside the shared pointwise FFN. $d^S$ uses full-scan information and is excluded from blind prediction. Fix its unit, for example by the positive pooled interquartile span on disjoint normal references, before comparing models. A degenerate span invalidates that scaling. The per-pair normalization and semantic term make (16) a discriminative energy. Its sigmoid is a display mask, not a calibrated probability. Export the real score directly to avoid ties from sigmoid saturation. In exact arithmetic $-\log\max_c M_{ci}=\operatorname{softplus}(s_i)$, which has the same ordering.

When $J_i=0$, use zero physical evidence and preserve the semantic point path. Set its posterior summary to the prior mean and its physical message to zero. Flag availability separately from the numeric score. A class with no valid enrollment has no estimated physical support law. Record this coverage failure explicitly. For a missing class use the semantic fallback in Section 9.1 and withhold claims of all-class physical coverage. A coarse known-only label cannot manufacture a fine reference. The [historical bank audit](docs/experiments.md#enrollment-coverage-of-actual-known-returns) found no truck, other-vehicle or person rows in the 512 joint keys. Exposure and enrollment must be checked before attributing gains to attention.

For fixed inputs and semantic distance, (15) bounds the total change from the context-free, uncorrected cost by $2B/\max(1,J_i)+B_V$. The minimum over classes is 1-Lipschitz in the maximum norm, so the same bound holds for the score. If two points' initial separation exceeds the sum of their bounds, these paths cannot reverse them. This protects some strong rankings and **also prevents some desired repairs**. The bound does not survive arbitrary updates of the underlying encoder or measurement model. It is a design tradeoff, not a guarantee of higher AP.

### 7.3 Why individual class tails are a control

For comparison define $u_c(x)=P_c(d_c(X')\geq d_c(x))$ using independent same-class observations. If the true class $c$ has valid super-uniform tail probabilities, then $P(\max_k u_k\leq a\mid c)\leq P(u_c\leq a\mid c)\leq a$. No independence between classes is required. The guarantee requires representative class-conditional calibration and does not follow from training (16). An overbroad class can rescue unknowns. More enrolled classes increase that opportunity. An empirical estimate with a plus-one correction has minimum value $1/(n_c+1)$ and coarse ties for rare classes. These are reasons to compare this readout separately rather than assume its superiority for pooled AP.

### 7.4 Forward and cost

1. Read one native scan once. Retain slot indices. Compute the unrestricted inherited semantic path and the measured pairs with validity masks.
2. Construct target-excluded context, refine mode weights by (14), and evaluate (8)–(10) in blocks of points and templates. Use stable log-sum-exp. Keep class scores and the moments needed by (16).
3. Estimate physical relations, then pool signed messages using (13). Decode a shared cost per point and class. Only the last reduction in (16) sees the requested subset.
4. At inference supply the full known set. Scatter one scalar per original slot. Use no labels, training episodes, external example retrieval or test-time writes to the bank.

With $M=\sum_c M_c$, $J$ ray slots, $K$ classes, $L$ layers, at most $k$ spatial neighbors and attention width $d$, measured projection costs $O(NMJ)$. With preprojected keys and values, refinement costs $O(LN(Kkd+Md+Kd^2))$ for dense class queries and pointwise projections. Signed aggregation costs $O(NKk)$. Encoder cost, including any masked passes, is additional. Streaming class normalizers and posterior moments avoids storing $N M d$ dynamic vectors. For point block size $b$ and mode block size $m$, scalar logits need $O(bm)$ workspace in addition to retained features and $O(NK)$ class costs. Training needs recomputation or a custom backward to achieve the same activation bound. Unverified top-$k$ class pruning can delete the only correct explanation.

## 8. What the reference withdrawal objective learns

This section analyzes the previous proxy. The proposed moment predictor in Section 11 uses no withdrawal supervision.

### 8.1 The limitation of withdrawing one class

**Proposition 4 (withdrawal identity).** Let $d_{i(1)}\leq d_{i(2)}$ be the two smallest costs from **distinct classes** with winner $c_1$. Assume at least two classes and subset-independent costs as in (16). Then

$$
s_i(\mathcal C\setminus\{c\})-s_i(\mathcal C)
=\mathbf1\{c=c_1\}\,[d_{i(2)}-d_{i(1)}].
\tag{17}
$$

Removing a nonwinner leaves a minimizer. Removing the winner exposes the runner-up. Ties give zero gap. For any nonempty subset, the new score is the first surviving entry of the sorted list. All subset scores can therefore be computed from one forward pass. Removing classes cannot lower the score. A contextualizer that sees which templates were deleted breaks the identity.

**Counterexample.** Let a closed-set network predict $h(x)$ and return $d_c(x)=\mathbf1\{c\ne h(x)\}$. With perfect classification of normal points, every nontrivial subset task has perfect AP. The full-set score is zero for every input including every genuine unknown. Randomly permuting class slots does not cure this if semantic identity can still be matched. With a wrong known-class winner, withdrawing the true class can have exactly zero effect. An enforced positive withdrawal margin on every return would be inconsistent with ambiguous local surfaces.

There is a second invariance. Adding $b_i$ to every $d_{ic}$ leaves class softmax, the winner and **all withdrawal differences** unchanged, yet changes the full-set score by $b_i$. Thus class supervision and withdrawal differences alone do not determine the ranking of interest. Subset AP uses the absolute scores and can respond to $b_i$, but the counterexample shows it need not learn useful full-set variation.

### 8.2 A direct full-set connection

For a fine-labeled held-out point $i$ with $y_i\notin\mathcal K$ and an actual known point $j$ with $y_j\in\mathcal K$, define the inflation on deletion $g_l=s_l(\mathcal K)-s_l(\mathcal C)\geq0$ for $l\in\{i,j\}$. Then

$$
s_i(\mathcal K)-s_j(\mathcal K)
= [s_i(\mathcal C)-s_j(\mathcal C)] + g_i-g_j.
\tag{18}
$$

A proxy win can come entirely from the gap $g_i$. For a hard known negative $j$ whose full-set winner survives, lowering that winning cost with other costs fixed lowers both scores. At a fixed threshold this can eliminate an alarm if that point crosses the threshold. It gives no guarantee under parameter sharing or a recalibrated threshold. Report both score and gap distributions by semantic correctness. Do not explicitly rank withheld normal $i$ high with its correct template present.

A useful matched diagnostic uses full-set negatives drawn from disjoint scans and omitted-class positives. Define $s_j^-=s_j(\mathcal C)$ and $s_i^+=s_i(\mathcal K)$. It directly probes high normal scores including known-only labels, but is easier than the same-bank task by $g_j$. Treat it as a diagnostic, since unequal bank size is a confound. The reference surrogate holds the same bank and eligible class set fixed for both sides.

**A falsifiable ranking test.** Within one bank intervention, partition positive–negative pairs by whether $g_i-g_j$ overcomes a nonpositive full-set margin. These reversals isolate wins created by deletion. For example, a withheld point with costs $(0,9,10)$ and a retained point with costs $(8,1,6)$ have full scores 0 and 1. Removing class one changes them to 9 and 1. Perfect proxy ordering of this pair is compatible with no change at all to the deployed scorer. The example also shows why forcing the first point above the second in the full set would be a labeling error. Both are known there. Report reversal counts alongside episode AP. They are diagnostic, not a substitute for pooled AP.

### 8.3 Episodic objective

Fit only on real normal observations. Draw a proper subset $\mathcal K$ of represented categories and query scans independent of the enrollment identities. Pool across scans for the same bank. Let $\mathcal E$ contain classes with valid physical enrollment and eligible fine queries in the current orientation. Require $\varnothing\ne\mathcal K\subsetneq\mathcal E$. Restrict both sides of the episode to $y_i\in\mathcal E$ before assigning labels. Missing enrollment never creates a positive. The proxy label $z_i^{\mathcal K}=\mathbf1\{y_i\notin\mathcal K\}$ is defined only for reliable fine labels. Keep both correctly and incorrectly classified known negatives. Exclude tasks with no positive or no negative from the ranking risk and report their frequency. Vary which class costs can win at matched subset sizes. Keep the underlying reference bank fixed for this intervention.

For $\tau,\kappa>0$, proxy positive $i$ and $h_{ji}=\sigma((s_j-s_i)/\tau)$, define

$$
R_i^\tau=\frac{1+\sum_{j\in P, j\ne i}h_{ji}}{|P|},\quad
F_i^\tau=\frac{\sum_{j\in N_0}h_{ji}}{|N_0|},\qquad
\mathcal L_{\mathrm{rank}}=1-\frac1{|P|}\sum_{i\in P}
\frac{R_i^\tau}{R_i^\tau+\kappa F_i^\tau}.
\tag{19}
$$

Here $P,N_0$ are episode indices. Use a prespecified training prevalence for $\kappa$, independent of validation anomaly labels. Raw episode prevalence can turn a large withheld road class into a majority. Prior correction changes prevalence only. It cannot repair the difference in object shape, context or difficulty. For distinct scores, raw episode prevalence and $\tau\downarrow0$, (19) tends to one minus episode AP. Tied comparisons tend to one half, so evaluate with (1). Never compare training losses at different temperatures as though they were AP.

For a proxy negative $j$, its gradient is

$$
\frac{\partial\mathcal L_{\mathrm{rank}}}{\partial s_j}
=\frac1{|P||N_0|\tau}\sum_{i\in P}
\frac{\kappa R_i^\tau h_{ji}(1-h_{ji})}
{(R_i^\tau+\kappa F_i^\tau)^2}.
\tag{20}
$$

The partial derivative pushes a competitive normal score down through its winning class and posterior-supported modes. Simultaneous parameter sharing can change the actual update direction. Gross inversions can saturate. A matched alternative uses $\operatorname{softplus}((s_j-s_i)/\tau)$ weighted by the detached AP change of swapping the pair. This retains gradients on severe errors. Compare it separately. Exact pair blocks use quadratic time and bounded memory. A minibatch risk does not reproduce the pooled tail. Report the weighted population and number of independent scans in each tail. Do not silently replace all negatives by top scores.

### 8.4 One objective with three supervision signals

For a named normal class use its own modes to forecast the true paired observations. A blind directional loss may use (4) in either direction with the corresponding conditional density from (6). Use one normalized joint target as the primary physical loss and report the directions as diagnostics. The reference risk is

$$
\boxed{\mathcal L =
\mathbb E_{\mathcal K}\mathcal L_{\mathrm{rank}}
+\lambda_{\mathrm{obs}}\mathbb E[-S_{i,y_i}/J_i]
+\lambda_{\mathrm{sem}}\mathbb E[-\log p_\theta(y_i\mid\mathcal X,i)].}
\tag{21}
$$

The physical term uses only $J_i>0$ with valid class enrollment. Semantic cross-entropy supervises the inherited semantic path on mapped labels. The two terms have separate valid masks and denominators. All known points remain negatives for full-set reporting. Class-less inliers can provide unconditional measurement diagnostics without inventing class targets. The separately fitted relation predictor is fixed for (21). Section 9 fixes the formation of modes, masks, episode roles and optimizer stages. Widths, depth, scale floors, subset sizes, learning rates, loss weights and iteration budgets are prospective numerical settings.

For one class $\partial S_{ic}/\partial e_{icm}=w_{icm}$ and the derivative with respect to the mode-prior logits is $w_{icm}-\pi_{icm}$. Thus a measured observation teaches which hypotheses explain more than their prior share. At a unique minimum, $\partial s_i/\partial d_{ic}=\mathbf1\{c=c_1\}$. Ranking a known point down can otherwise reinforce a wrong winner. The true-class observation and semantic terms contribute separately to the gradient. Their effects need not be orthogonal. Balanced exposure cannot substitute for actual coverage. Modes with negligible posterior mass may remain inactive.

The status of each term matters. A correct, realizable likelihood at a population optimum identifies the conditional law in fixed units up to null sets, without necessarily identifying the template parameters. Analogously, realizable cross-entropy at a population optimum identifies known-label probabilities on normal support. Subset ranking supplies a smooth training signal that can disagree even with the exact ordering of episode AP values (Appendix I). None identifies the actual unknown distribution. No gradient may use real validation anomalies, hidden test outcomes, or the predictions of a separate anomaly teacher.

## 9. Reference conversion and evaluation boundaries

The exact entry replay, measured initialization and evaluation boundaries carry over. The conversion endpoint and joint optimization below belong only to the reference design. See Section 14 for the proposed training path.

### 9.1 Strong initialization and transfer

The [active implementation](train.py#L1575) already maps native returns to a scalar. Its [reference keys](train.py#L1381) include distinct appearance, geometry and joint banks, learned projections and local codes. The parent also depends on the host, two views, ordered neighbor identities, calibration, spatial processing and tie behavior. Retain the semantic weights and both views. Use recoverable measured normal rows and their labels for enrollment. Initialize new mode parameters from held-apart real normal measurements associated with those rows, with independent scales and zero correlation. A historical row without a verified observation identity cannot serve as a labeled physical pair.

A Gaussian log mixture cannot generally reproduce an ordered fourth-neighbor radius. Changing a nonwinning row can move the mixture with the fourth distance fixed. Zero gates preserve a path they actually wrap. They do not turn (16) into the inherited decoder.

For a future conversion, first express the complete accepted parent inside the candidate's own point graph. Compare native slot order, both views, four ordered reference identities, intermediate evidence, exported float32 scores, ties and alarm identities with the parent before updates. At conversion, an exact common scalar $s_i^0$ can be lifted to class costs $d^{\mathrm{init}}_{ic}=s_i^0+(a_{ic}-\min_k a_{ik})$ for finite inherited semantic costs $a$. The full-set minimum recovers $s_i^0$ in real arithmetic. Subtract before adding, check the export, and recognize that this algebra gives no physical verification capability. Test that capability separately.

**Status of the recipe.** Strong initialization, real normal references, zero initial correlation, controlled interaction, and verification through the candidate graph remain design commitments. Joint optimization of the three losses is under review. The farthest-first exemplar seeds, missing-class fallback and continuation schedule are untested implementation choices in the reference proposal. Numerical budgets remain open.

**Enrollment.** Start from the accepted reference and corresponding weights, never the most recent file by time. Trace the two views, appearance and geometry banks, whitening, reference order, local codes, spatial priors, decoder and score normalization separately. Copy only tensors with matching meaning. Use the original local coordinate and angular conventions. The following specification uses fresh normal measurements when a legacy identity cannot be recovered.

The [fold definition](prepare.py#L389) splits STU 206 before frame 224. The table sums the full per-frame mapped inventories, before subsampling and query exclusions, from the 449 local preparation records matching the current extraction version. Columns are folds, not train and test scores. The two totals match [inventory verification](prepare.py#L691).

| Fine category or group | Fold 0 | Fold 1 | Consequence for physical templates |
|---|---:|---:|---|
| Motorcycle (2) | 3,988 | 0 | Only fold 0 can enroll it |
| Other vehicle (4) | 0 | 24,875 | Only fold 1 can enroll it |
| Bicyclist (6) | 0 | 0 | Semantic route only |
| Motorcyclist (7) | 1,705 | 0 | Only fold 0 can enroll it |
| Parking (9) | 0 | 0 | Semantic route only |
| All mapped returns, 19 groups | 26,614,956 | 26,426,474 | Recount after all identity and visibility filters |

A missing observation in a fold differs from a supported category omitted by bank sampling. Honor the [existing crossing-instance exclusions](prepare.py#L484) and query masks. The calibrated 201 route and external observations cannot fill holes in 206. Preserve source frame, slot and native instance provenance for every enrolled row. Opposite folds share one drive and do not establish independent environmental transfer.

1. **Enrollment and query roles.** For each orientation, construct a fixed bank from one fold and query on the other. Keep fold-specific parameters and data disjoint for cross-fitted diagnostics. A new final fit may use both folds only with disjoint support and prediction identities for every measured retrieval. Export a single bank built from eligible 206 enrollment observations, with feature coordinates refreshed under the final encoder. This change in available support requires its own full-bank check.
2. **Class and mode seeds.** For each represented class choose up to the declared $M_c$ observed exemplars in standardized inherited appearance and geometry coordinates. Begin with the row nearest the class centroid. Add the row farthest from its nearest chosen row, breaking ties by frame and native slot. Stop on zero remaining distance. Assign each enrollment row to its nearest exemplar. A mode stores paired responses of the same assigned observations, never two independently sorted lists. Initialize $e_c$ and $t_{cm}$ from the corresponding pooled class and mode features. Fit any width-changing projection on enrollment features only. See Appendix H for the exact moment estimator.
3. **Semantic scale.** Use the two pre-classifier appearance views in the inherited coordinate metric. Take the minimum paired RMS distance to a common class reference and divide by a fixed positive pooled interquartile span estimated on disjoint normal comparisons. Keep anchors in the same coordinate system when fine-tuning. In the absence of a valid class reference use the inherited semantic cost $-\log\operatorname{softmax}(-\mathrm{energy}_i)_c$, scaled by its own positive pooled normal interquartile span. The sign follows [the host call](train.py#L1666). This fallback can mistake confidence for support. Report its winning frequency and error rates separately. It has no fabricated physical likelihood. If either scale is degenerate the specified comparison is undefined and requires a revised scale before evaluation.
4. **Missing modes.** When no reliable physical mode exists, set $S_{ic}=0$, zero its posterior summary and signed messages, and supply an availability bit to the decoder. Retain the semantic cost for every class in the known universe. Missing physical coverage cannot create a proxy positive. Use only represented categories with eligible queries for physical withdrawal experiments. At full inference include the semantic-only classes as well. This difference in competitors must be measured.

**Transition.** Use a finite continuation of class costs during conversion. Let $a_{ic}$ in the lift be the inherited semantic negative log probability. Use the same shared point graph for both endpoints and retain the unmodified parent checkpoint separately for evaluation.

$$
d_{ic}(t)=(1-t)d^{\mathrm{init}}_{ic}+t d_{ic},\qquad
t_j=\min(1,j/J_{\mathrm{move}}),\qquad
s_i(t,\mathcal K)=\min_{c\in\mathcal K}d_{ic}(t).
\tag{22}
$$

The minimum is applied **after** interpolation. Different classes may win at the endpoints. Use explicit endpoints to avoid evaluating retired or undefined terms. At $t=0$ the lift preserves the full-set scalar only. A swapped posterior or broken physical decoder can be hidden behind that identity. Independently run the $t=1$ graph before updates. With both outer gates closed, perturbing visible context exclusively through these paths must leave scores unchanged. Check candidate activations and gate derivatives separately. For a functional test open one gate at a time at a declared nonzero value in a diagnostic copy, then restore initialization. Test learned effects in Section 9.2 after fitting. No claim of function equality at $t=1$ follows. No old score serves as a training label.

```mermaid
flowchart TD
    A["Accepted checkpoint and two native views"] --> B["Candidate at t = 0<br/>ordered identities, scores, ties and alarms"]
    E["Normal 206 enrollment only"] --> F["Paired mode moments and semantic anchors"]
    Q["Disjoint normal 206 queries"] --> R["Fit physical relations on determined edges"]
    F --> W["Initialize physical and semantic paths"]
    B --> W
    R --> W
    W --> V["Check candidate alone before optimization<br/>evidence, masking and class coverage"]
    V --> P["Warm-up<br/>normal measurements and semantic targets"]
    P --> T["Finite class-cost transition<br/>subset ranking plus both normal losses"]
    T --> D["Endpoint t = 1<br/>remove conversion-only dependencies"]
    D --> S["Normal 201 checks<br/>selection rule unresolved"]
    S --> X["Fixed checkpoint<br/>pooled point AP on eligible scans"]
    classDef fit fill:#e0f3ed,stroke:#19745c,color:#153b35
    classDef test fill:#e9efff,stroke:#385f9d,color:#17335e
    class E,F,Q,R,W,P,T fit
    class B,V,D,S,X test
```

*Figure 2. Reference conversion under review, equations (16)–(22).* The endpoint check before optimization and the endpoint after training share the same graph. The evaluation node has no feedback edge.

**Reference training algorithm under review.** These phases specify the candidate analyzed in Appendix I. They have not been executed. The selection rule below has been withdrawn.

| Phase | Active parameters and supervision | Test before interpretation |
|---|---|---|
| Conversion | No updates. Evaluate both endpoints on the same native returns. | Exact parent replay at zero, independent ability checks at one |
| Geometry and warm-up | Fit edge probabilities on determined normal pairs with binary log loss. Freeze this predictor. Keep inherited weights fixed while fitting the measured likelihood, prior and correlation. Semantic loss is diagnostic while its path is frozen. | Check that the withheld target cannot affect its forecast, that matched modes have coverage and that each intended gate can open |
| Transition | Freeze the inherited conversion path. Increase $t$ by (22) and train the new graph by (21). Gradients from the ranking term to new class costs scale with $t$. Keep the common inherited encoder fixed here. | Compare full and reduced sets separately at each declared checkpoint |
| Endpoint | Fix $t=1$, delete conversion-only retrieval, local-code rules and legacy score normalization once no active path requires them. Jointly update the deployed encoder, templates, attention and decoder under (21), with the relation estimator fixed. Refresh enrolled semantic anchors in the same coordinates at declared update boundaries. | Re-export and replay with the endpoint graph alone. Verify both views, original slots, gradients and absence of parent-score inputs |
| Selection and reporting | Withdraw the minimum-loss checkpoint rule. Report exact grouped same-subset AP at fixed prevalence alongside (19) for each prespecified endpoint. This comparison diagnoses surrogate error only. Report physical loss, semantic errors, coverage and full-set normal tails separately. | Report every planned real-unknown comparison including regressions. Never select by anomaly AP |

For an update, sample a subset and query scans first. Compute all point costs once, mask only the final reduction, pool the episode across scans, and backpropagate (21) with its three valid denominators. Use the same subset for all points in the comparison. If sampled rows have unequal inclusion probabilities, use the weighted form in Appendix G. At endpoint refreshes, reference extraction uses the matching **enrollment** inputs with stopped gradients. Between refreshes treat anchors as fixed parameters of that optimization segment. The final artifact carries its own bank. Recompute any cached quantities affected by parameter changes. A frozen parent feature cache cannot stand in for a changing encoder.

Keep selection and any subsequent normal calibration roles separate by identity where both are used. Existing 201 exposure still limits independence. A failed identity check invalidates the transfer claim. A passing replay, a lower normal loss and a better proxy AP each establish different facts. None alone establishes higher real AP.

### 9.2 Which observation would change the design?

| Question | Matched intervention | Evidence against the proposed mechanism |
|---|---|---|
| Does physical pairing matter? | At each fixed query use its actual weights $\pi^L$. With within-mode correlation disabled in both arms, compare the diagonal coupling $\pi_m^L\mathbf1\{m=n\}$ against $\pi_m^L\pi_n^L$ on A and G modes. Both have identical row and column sums. Verify both marginal predictions and match computation. A fixed permutation can change marginals under dynamic priors. | No reproducible benefit over an equally trained unpaired model |
| Does dependence inside a mode add information? | Compare (9) with zero correlation, a shared sensor-only correlation and additional independent modes at comparable cost | The apparent gain follows capacity or acquisition geometry |
| Does 3D context matter? | Hold point outputs and local evidence fixed. Compare height-collapsed, height-aware BEV and sparse 3D context under matched budgets. Count mixed cells and small-object exchanges. | Differences disappear with point-level recovery |
| Does the region reason about relevant structure? | Compare no context, real context, matched donor context, single-edge relations and joint neighborhood attention at fixed local scores | Benefits follow spatial smoothing or background leakage |
| Does the bank carry transferable knowledge? | Compare semantic lookup, identical class IDs with replaced physical rows, real bank, and a direct joint predictor without explicit templates | Performance follows label lookup or ignores template content |
| Does the score transfer? | Separate support classes, proxy rejection classes and fresh normal audit classes never used as rejection targets. Track host pretraining and same-scan exposure. | Perfect proxy AP with collapsed full-set scores or no transfer to new withdrawals |
| Does optimizing the tail help? | Compare (19) with an equally trained pairwise control. Inspect the highest normal scores and genuinely unknown ranks at fixed evaluation. | Lower normal scores accompanied by loss of unknown ranks |

Use a two-by-two comparison of explicit templates and real context with common A/G, data and compute. Report both main effects and their interaction. A positive context effect alone is insufficient evidence for T. Prior work in this workspace found that [directional prediction could improve while detection declined](idea.md#the-deployed-reference). The [regional comparisons](docs/experiments.md#detection-controls-for-experiments-1-and-2) also show why strict object exchanges matter. These are historical observations under other architectures.

### 9.3 Evaluation boundary

Follow [the existing protocol](program.md). Normal STU 206 supplies fitting data. Separate enrollment and query identities, report drive dependence, and disclose repeated use of normal 201 for selection and calibration. Keep external normal transfer distinct. Never select the schedule, weights, architecture, threshold or checkpoint on anomaly AP. Use the strongest matched parent and compare scores on exactly the same points. Dev-192 and historical validation are exposed. New claims require the actual candidate and uncertainty on paired drives. Report pooled AP in percentage points, strict point and scan-instance exchanges at the prescribed false-positive budgets, class-conditioned high scores where fine labels exist, timing, memory and inference dependencies. Missing fine labels prohibit claims about semantic correctness from collapsed labels.

The central hypothesis fails for this design if the shared physical hypotheses provide no transferable discrimination beyond matched semantic and spatial controls. A verified improvement in normal prediction alone cannot establish the claim. A higher AP accompanied by losses on small or previously detected objects is a tradeoff to report. This derivation authorizes no changes to the evaluation population or training protocol.

## 10. Which new evidence can improve a full-set ranking?

The output mask in (17) alters the question asked of each known return. We instead hold the entire known set fixed and study one change to the ranking on the **same points**. We will construct a direction that can be learned from paired normal observations, specify the unknown distributions for which it helps, and exhibit distributions for which it hurts. An AP statement must name its population, score precision and tie convention.

### 10.1 The comparison and its limits

From here on $S$ without a class index denotes a frozen baseline scalar, larger for stronger rejection. It is distinct from the log support $S_{ic}$ and from the class costs in (16). Use the complete accepted two-view computation inside the candidate graph for the inheritance comparison. The [native path](train.py#L1666) already forms a per-return energy and [scatters predictions to the original slots](train.py#L1713). The proposed comparison would freeze it, including all statistics and shared dependencies. Its ordered retrieval, local codes, spatial projections and per-scan normalization remain dependencies at every update size. This is an explicit cost of this proposal. A standalone future score can serve as $S$ in the mathematics, but improvement relative to that score would say nothing by itself about improvement relative to the accepted detector.

For a return let $U\in[-1,1]$ be extra evidence, $a:\mathbb R\to[0,1]$ a fixed function of the baseline, and $\lambda\ge0$ a single global step in baseline score units. Fix $S$, $a$ and $U$ when varying the step. Distinguish the continuous population idealization below from the discrete numerical export. Even an unrounded formula may induce atoms. Define

$$
W=a(S)U,\qquad S_\lambda=S+\lambda W,\qquad
|S_\lambda-S|\le\lambda .
\tag{23}
$$

The initial graph returns $S$ directly. A positive step changes a pair's order only if its baseline gap is at most $2\lambda$. Each pairwise difference is affine in the step and crosses zero at most once unless it vanishes identically. There is no minimum after interpolation, so the interior overshoot in (22) is absent. Pair reversals can still hurt. The real-valued bound applies before export. Include rounding when bounding exported changes.

**No distribution-free strict gain.** Fix the normal law and two possible returns whose strict order changes. On a population consisting of a normal with both returns in its support and an unknown concentrated on the return demoted by the change, the old rule can put the unknown at the top and the new one at the bottom. For instance, put equal normal mass at each of two sites, all positive mass at the formerly higher site and prevalence $\rho\in(0,1)$. Grouped AP falls from $2\rho/(1+\rho)$ to $\rho$. Reversing the unknown law reverses the preference. This example allows observational overlap between semantic classes. No normal training or selection rule can distinguish the two worlds. Theorems below give **conditional** guarantees and precise failure tests.

### 10.2 AP response at fixed recall

Define $P_z$ as the law of a pooled eligible point conditional on $Z=z$, including its scan context. At population level this means weighting scans in proportion to their eligible point counts before conditioning. In particular, normal points in scans passing the anomaly-count filter need not follow the normal fitting law. Neither the model nor its training uses that filter to identify anomalies. Fix $0<\rho=P(Z=1)<1$ and $\kappa=(1-\rho)/\rho$. For a threshold $t$ define

$$
R_\lambda(t)=P_1(S_\lambda\ge t),\qquad F_\lambda(t)=P_0(S_\lambda\ge t),\qquad
m_{z,\lambda}(t)=\mathbb E_z[W\mid S_\lambda=t].
$$

Let $f_{z,\lambda}$ be the corresponding score densities and $j_{z,\lambda}=f_{z,\lambda}m_{z,\lambda}$ the densities of the signed measures $\mathbb E_z[W\mathbf1\{S_\lambda\in dt\}]$. Take a zero current wherever the density vanishes.

**Regularity for the differential results.** Work with continuous population scores. For $0\le\lambda\le h$ suppose score motion is confined to a bounded interval $I$ strictly inside the pooled support, the currents vanish at its ends, $f,j$ are continuously differentiable there and $R_\lambda+\kappa F_\lambda\ge d_*>0$ there. One way to localize is to choose $a$ with compact support and leave room for the largest possible shift. This alone does not ensure density regularity. For unbounded support (24) still holds if all differentiations under the integral are dominated by integrable envelopes and the boundary terms vanish. The compact bound (25) requires the stated finite interval or a separate integrable curvature bound. Section 13 treats atoms without these assumptions.

**Proposition 5 (AP derivative).** Suppressing the threshold argument on the right,

$$
\boxed{
\frac{d\,\mathrm{AP}(S_\lambda)}{d\lambda}
=\int_I
\frac{\kappa R_\lambda}{(R_\lambda+\kappa F_\lambda)^2}
\left(f_{0,\lambda}j_{1,\lambda}-f_{1,\lambda}j_{0,\lambda}\right)\,dt .}
\tag{24}
$$

*Proof.* For every smooth compactly supported test function $\varphi$, differentiation gives
$\partial_\lambda\mathbb E_z\varphi(S_\lambda)=\int\varphi'(t)j_{z,\lambda}(t)dt$ since $W$ is fixed and bounded. Integration by parts gives $\partial_\lambda f_{z,\lambda}=-\partial_t j_{z,\lambda}$. Thus $\partial_\lambda R_\lambda=j_{1,\lambda}$ and $\partial_\lambda F_\lambda=j_{0,\lambda}$. Write $P=R/(R+\kappa F)$ for precision and omit $\lambda$. Differentiating $\int P f_1\,dt$ and integrating the density derivative by parts gives

$$
\int_I \left[
\frac{\kappa(Fj_1-Rj_0)}{(R+\kappa F)^2} f_1+
\frac{\kappa(-Ff_1+Rf_0)}{(R+\kappa F)^2}j_1
\right]dt .
$$

The $F f_1 j_1$ terms cancel, giving (24). Equivalently, where $f_1>0$, the threshold maintaining fixed recall moves at speed $j_1/f_1=m_1$. The resulting change in false-positive rate is $f_0(m_0-m_1)$. This explains the sign.

At entry set $R=R_0,F=F_0,f_z=f_{z,0}$ and define

$$
w(s)=a(s)\frac{\kappa R(s) f_0(s) f_1(s)}{(R(s)+\kappa F(s))^2},
\quad
D(s)=\mathbb E_1[U\mid S=s]-\mathbb E_0[U\mid S=s].
$$

Then $\mathrm{AP}'(0)=\int w(s)D(s)\,ds$. This is an exact first-order criterion on the overlap. Set the integrand to zero wherever either density vanishes. A positive integral suffices for improvement at every sufficiently small positive step. Zero derivative is inconclusive. A correction depending only on the baseline has zero first derivative under these hypotheses. A large unconditional mean gap can come entirely from comparing already well-separated points. An extra feature has first-order value at scores where the two populations overlap and their conditional corrections differ. These weights depend on the unknown law and cannot be fitted using validation anomalies.

### 10.3 How large a change does a positive derivative justify?

For a concrete sufficient bound on $I$, suppose $f_z,|j_z|\le M_*$ and $|\partial_\lambda f_z|,|\partial_\lambda j_z|\le L_*$ uniformly over the permitted steps. Write $K=\kappa R/(R+\kappa F)^2$ and $H=f_0j_1-f_1j_0$. Then $|K|\le\kappa/d_*$, $|\partial_\lambda K|\le\kappa(3+2\kappa)M_*/d_*^2$, $|H|\le2M_*^2$ and $|\partial_\lambda H|\le4M_*L_*$. The bound on $\partial_\lambda K$ uses $\partial_\lambda(R+\kappa F)=j_1+\kappa j_0$. Hence

$$
|\mathrm{AP}''|\le L_{\mathrm{AP}}
=|I|\kappa\left[
\frac{2(3+2\kappa)M_*^3}{d_*^2}+\frac{4M_*L_*}{d_*}
\right],\qquad
\mathrm{AP}(S_\lambda)-\mathrm{AP}(S)\ge
\lambda g-\tfrac12 L_{\mathrm{AP}}\lambda^2
\tag{25}
$$

for any valid $g\le\mathrm{AP}'(0)$ and $0\le\lambda\le h$. Integrate the curvature bound twice. For $g>0$ and positive curvature bound, $0<\lambda<2g/L_{\mathrm{AP}}$ in that range suffices. If the bound is zero, the linear result holds throughout. An unsupported estimate of $g$ or a very small $d_*$ can make this guarantee unusable. It gives no normal-only numerical step by itself.

## 11. A score direction learned from normal pairs

### 11.1 Preserve the two observations until verification

Use one fixed, point-aligned bank throughout. Let $V$ include the permitted acquisition variables $D_i$, validity pattern and visible outer context $H_i$ in Section 3. Include the same information in the controls or specify a fixed lower-dimensional summary. Do not use true class, host correctness or unknown status to route inference. For each represented class $c\in\mathcal B$, predict the common mode prior by (14) from $V$. Fit (6) on the true class of eligible normal queries with strictly positive scales and the paired observations in (2). The training loss is the normalized joint log score

$$
\mathcal L_{\mathrm{phys}}=\mathbb E_{\mathrm{eligible\ fit}}
\left[-S_{AG,y}/J\right],\qquad J>0,\quad y\in\mathcal B .
\tag{26}
$$

Here $J$ counts valid pairs after the visibility mask. A full joint density under (9) uses both marginals exactly once. The same log score supplies the directional checks in Section 4. Only permit covariates known at inference. In particular, the [preparation record](prepare.py#L611) contains a sequence-domain flag for historical analyses. Exclude that identifier from the forecast and the correction. For a true density $p$ and prediction $f$ on the same measure, the conditional excess over the truth is $D_{\mathrm{KL}}(p\Vert f)/J$ if finite, because $J$ is fixed by the conditioning variables. For quantized data this statement requires bin masses. With continuous working scores on quantized data use (26) as a fitting criterion only. No correct specification of (9) is needed for Proposition 6.

Freeze the measured model before learning to read it. The following explicit bounded features fix a representation for testing. They prevent a shared optimizer from making the subsequent moment targets constant. They cannot guarantee that compression preserves all OOD information.

Let $K_p=|\mathcal B|$, $\chi(x)=\operatorname{clip}(x/2,-1,1)$ and $\xi(x)=x^2/(1+x^2)$. For a valid ray index $j$, use standardized residuals $u_{cmj},v_{cmj}$ from (8). Let $s^A_j,s^G_j>0$ be fixed sensor units or positive enrollment scales, transformed along with each coordinate. Define $b^A_c=\tanh[(S_{A,c}+\sum_j\log s^A_j)/J]$ and likewise $b^G_c$ in the density version. With bin masses omit the unit terms. For each class and mode form

$$
\begin{aligned}
X_{cm}&=\frac{w^A_{cm}}{\sqrt{5K_p}}
\left[1,\ b^A_c,\ \frac{\chi(u_{cm})}{\sqrt J},\,
\frac{\xi(u_{cm})}{\sqrt J},\ \frac{\chi(r_{cm}\odot u_{cm})}{\sqrt J}\right],\\
Y_{cm}^{G}&=\frac{w^G_{cm}}{\sqrt{5K_p}}
\left[1,\ b^G_c,\ \frac{\chi(v_{cm})}{\sqrt J},\,
\frac{\xi(v_{cm})}{\sqrt J},\ \frac{\chi(r_{cm}\odot v_{cm})}{\sqrt J}\right].
\end{aligned}
\tag{27}
$$

Here $w^A,w^G$ are the two marginal posteriors from the **same** mode prior. The last blocks use the predicted standardized means of the opposite response under (9). The first two entries retain both template identity and a bounded absolute support measurement. The third and fourth distinguish signed residuals from their magnitudes. Use fixed ray addresses and zero entries for masked coordinates after computing the valid contributions. Concatenate over $(c,m)$ to get vectors $X$ and $Y^G$, denoted $X$ and $Y'$ below to distinguish geometry from the true label. Each squared norm is at most one since $\sum_m (w_{cm}^A)^2\le1$ and similarly for G. With $J=0$ or $K_p=0$ skip the divisions, set both view vectors, all target and predicted moments, and the correction to zero. This case is determined by the conditions. A missing class supplies no fabricated likelihood or proxy positive. All eligible normals, including misclassified, unmapped and physically unrepresented categories, remain eligible for the baseline and subsequent moment fit.

Multiplying a response by $c_*>0$ and transforming its mean, scale, floor and unit coherently shifts its log density by $-\log c_*$ and the log unit by $+\log c_*$. Residuals, posterior weights and (27) are unchanged. This is a change of coordinates in the measurement model with the baseline and context fixed. It says nothing about changing a real sensor, its mask or the raw host input. No density is added to a semantic-only class cost here.

### 11.2 What exactly is learned?

Let $H=(S,V)$ **only at the readout**. Conditioning on the frozen scalar accounts for information already present in the ranking. It is a covariate, never a target, and has no path into the blind forecasts. Conditioning can induce dependence even when two sensors have independent noise. All claims below concern the conditional features as observed. They make no causal assertion about materials.

Use the real paired normal target and a vector of moment predictions

$$
O=(X,Y',X\odot Y',\|X\|^2+\|Y'\|^2),\quad
\widehat o(H)=(\widehat\mu_A,\widehat\mu_G,\widehat r,\widehat v),\quad
\mathcal R=\mathbb E_{\mathrm{fit}}\|O-\widehat o(H)\|^2 .
\tag{28}
$$

The third target is a product of **aligned coordinates of the same return**. Its predicted raw cross-moment is distinct from the within-mode Gaussian correlations in (9). No negative pair, generated observation, teacher alarm or deleted class appears in this loss. Project the three vector predictions onto their Euclidean unit balls and the scalar onto $[0,2]$. Each true conditional moment belongs to its respective convex set. Projection cannot increase Euclidean error to it. One possible implementation uses the frozen context query, the scalar and the visibility pattern as inputs to a shared regression head. A cell-mean fit is a useful control. Coarsening $H$ changes the target and a coarse conditional claim cannot be read as a claim at every exact $S$.

For $o_f(H)=\mathbb E_{\mathrm{fit}}[O\mid H]$, expand the square and use the zero conditional mean of $O-o_f$ to obtain

$$
\mathcal R-\mathcal R^*=\mathbb E_{\mathrm{fit}}\|\widehat o-o_f\|^2=:\mathcal E,
\qquad \mathcal R^*=\mathbb E_{\mathrm{fit}}\|O-o_f\|^2.
\tag{29}
$$

Thus the loss is strictly proper for the conditional **moments** up to null sets. It does not identify all higher-order structure. For a fixed representation and population, ordering two risks orders their excess risks. Changing the descriptor changes $\mathcal R^*$, which invalidates such a comparison across descriptor families. The fitted head may be misspecified. A held-out loss estimates risk under its own population, without revealing the Bayes risk.

### 11.3 Coupled quadratic evidence

Define the clipped vector of diagonal cross-covariances and a block matrix

$$
m=\operatorname{Proj}_{\|\cdot\|_2\le1}
(\widehat r-\widehat\mu_A\odot\widehat\mu_G),\qquad
L_m=\begin{bmatrix}I&-\operatorname{diag}(m)\\-\operatorname{diag}(m)&I\end{bmatrix}.
$$

Write $\widehat\mu=(\widehat\mu_A,\widehat\mu_G)$ and $d=(X,Y')-\widehat\mu$. The new readout is

$$
\begin{aligned}
U_*&=\frac{d^\top L_m d}{16}
=\frac{\|d_A\|^2+\|d_G\|^2-2m^\top(d_A\odot d_G)}{16},\\
\widehat u&=\operatorname{clip}_{[0,1]}
\frac{\widehat v-\|\widehat\mu\|^2-
2m^\top(\widehat r-\widehat\mu_A\odot\widehat\mu_G)}{16},\\
U&=U_*-\widehat u,\qquad
\boxed{S_\lambda=S+\lambda a(S)U.}
\end{aligned}
\tag{30}
$$

For clarity the clipping in the second line applies to the entire fraction. Each coordinate pair has eigenvalues $1\pm m_j$ in $[0,2]$. Since $\|d\|^2\le8$, $0\le U_*\le1$ and $|U|\le1$. At the true normal moments $\widehat u=\mathbb E_0[U_*\mid H]$. Thus a change in the frequency of acquisition conditions alone has zero conditional mean effect in the ideal correction. It can still change variance and finite-step AP.

**Why this interaction?** For a fixed $H$ let $C_0$ be the vector of normal conditional cross-covariances. If the marginals stay fixed but the covariance shrinks by a fraction $\omega$, the gain in mean quadratic cost before centering is $\omega m^\top C_0/8$. Among unit-ball vectors the regularized criterion $2m^\top C_0-\|m\|^2$ equals $\|C_0\|^2-\|m-C_0\|^2$ and is maximized at $m=C_0$. This explains the sign and shrinkage choice. It does not claim that this regularizer maximizes AP. The two squared terms retain evidence when marginal features change but the covariance vanishes. The zero-interaction control sets $m=0$ and recalculates $\widehat u$ with that same zero.

This readout uses (6) for learning the physical forecast, and (27)–(30) for deciding how the two observed views modify the established ranking. It never sums two directional scores. It is monotone in the quadratic discrepancy for fixed $S,V$ and nonnegative step. It need not be monotone in one likelihood with all other quantities varying. It imposes no hard common semantic class on a whole region. Claims concerning the stricter constraint (11) require a different readout.

## 12. When normal fitting controls an AP direction

### 12.1 A conditional identity with no independence assumption

At a common $H=(s,v)$ let $\mu_z$ be the mean of $(X,Y')$ under $P_z$, $V_z$ the sum of its coordinate variances, and $C_z$ the diagonal of its cross-covariance between views. All are conditional on $H$. For example $C_z=\mathbb E_z[X\odot Y'\mid H]-\mu_{A,z}\odot\mu_{G,z}$. By Cauchy–Schwarz,

$$
\|C_z\|_2\le\mathbb E_z[\|X-\mu_{A,z}\|\|Y'-\mu_{G,z}\|\mid H]
\le\sqrt{(1-\|\mu_{A,z}\|^2)(1-\|\mu_{G,z}\|^2)}\le1 .
$$

Let $b=\mu_1-\mu_0$ and $e_\mu=\widehat\mu-\mu_0$. Subtract the two conditional expectations of (30). The same $\widehat u$ cancels. Using $\mathbb E[d^\top L_m d]=\operatorname{tr}(L_m\operatorname{Cov}d)+(\mathbb E d)^\top L_m(\mathbb E d)$ gives

$$
\boxed{
16D_H=V_1-V_0+2m^\top(C_0-C_1)
+b^\top L_m b-2e_\mu^\top L_m b,\quad
D_H=\mathbb E_1[U\mid H]-\mathbb E_0[U\mid H].
}
\tag{31}
$$

This identity is about the actual conditional moments. The dependence could weaken, strengthen, rotate or disappear. Uncorrelated observations can still be dependent. With $m=C_0$, only the component of the change along the measured normal covariance contributes to the interaction. Only the chosen diagonal pairs enter this model.

At fixed $s$ let $\Pi_z(dv\mid s)$ denote the law of $V$ given $S=s$ in population $z$ and $r_0(H)=\mathbb E_0[U\mid H]$. Assume $\Pi_1\ll\Pi_0$ on the scores weighted by (24), so the required normal conditional moments are defined. The law of total expectation gives

$$
D(s)=\int D_H\,d\Pi_1+\int r_0\,d(\Pi_1-\Pi_0).
\tag{32}
$$

This second term is essential. Comparing only matched strata would otherwise miss changes in their frequencies. If the fitted normal moments are exact on the evaluation negatives, $r_0=0$. If $\Pi_1=\Pi_0$ it cancels for any fit. Lack of normal overlap on a subset requires a separate term or a restricted claim, even when every network output is finite.

### 12.2 A sufficient condition and its failure modes

With exact moments and matched conditional marginals, $b=0$ and $V_1=V_0$. Suppose at a given $H$ the unknown population retains a fraction $1-\omega(H)$ of the measured normal cross-covariance, $0\le\omega\le1$. Then

$$
D_H=\frac{\omega(H)}8\,\|C_0(H)\|^2 .
\tag{33}
$$

One possible mechanism is that a fraction of the conditional joint distribution is replaced by the product of its two marginals. This is an analytical example of a law satisfying the moment restriction only where the combinations are feasible given $H$. No such example is generated for training. The moment assumption is weaker than that distributional model. It must hold **after** conditioning on the baseline, which can itself depend on both measurements.

Under these conditions and Proposition 5, positive $w$-weighted mass with $\omega>0$ and $C_0\ne0$ implies $\mathrm{AP}'(0)>0$. A fixed covariance change can therefore help even with no marginal shift. A mean shift can also help through $b^\top L_m b$ when $V_1\ge V_0$. Conversely, a sufficiently strong contraction of marginal variation, a movement in the null space of $L_m$, or increased agreement can invalidate a gain. For the ideal fit, the weakest sign condition from (31) and (32) is positivity of the weighted integral of $V_1-V_0+2C_0^\top(C_0-C_1)+b^\top L_{C_0} b$. It is a characterization, not an observable training objective.

### 12.3 How the normal loss enters the bound

**Proposition 6 (error and transfer).** Let $o_0(H)=\mathbb E_0[O\mid H]$ on the target normal population and $e=\|\widehat o-o_0\|$. Write $C_1=(1-\omega)C_0+\zeta$ for any specified $\omega\in[0,1]$, allowing departures $\zeta$ from the attenuation model. No assumption that $\zeta$ is small follows from normal fit. Then

$$
16D_H\ge V_1-V_0+\omega\|C_0\|^2-2\|\zeta\|-5e^2,\qquad
16|r_0|\le\sqrt{37}\,e .
\tag{34}
$$

*Proof.* Let $e_A,e_G,e_r,e_v$ in this paragraph denote the norms of the four moment errors. Projection, the unit norm constraints and the product difference give
$\|m-C_0\|\le e_r+e_A+e_G\le\sqrt3\,e$.
Use $2m^\top C_0=\|C_0\|^2+\|m\|^2-\|m-C_0\|^2$ and $|m^\top\zeta|\le\|\zeta\|$. Completing the square in (31) bounds the two mean terms below by $-e_\mu^\top L_m e_\mu\ge-2e^2$. This gives the first inequality. For the second, hold the fitted $m,\widehat\mu$ fixed. In the conditional expectation of $16U_*$ the coefficients of the raw moments are $-2(\widehat\mu_A-m\odot\widehat\mu_G)$, $-2(\widehat\mu_G-m\odot\widehat\mu_A)$, $-2m$ and 1, with norms at most $4,4,2,1$. Substitution of fitted moments gives the numerator of the untruncated center in (30). Projecting its scaled value onto $[0,1]$ cannot increase the error to the true expectation. Cauchy–Schwarz gives $\sqrt{16+16+4+1}=\sqrt{37}$.

Let $Z_w=\int w(s)ds\in(0,\infty)$ and define probability measures
$\nu_z(ds,dv)=w(s)\,ds\,\Pi_z(dv\mid s)/Z_w$.
Let $P_f^H$ be the fitting covariate law for (28). Assume $d\nu_z/dP_f^H\le\Gamma_z<\infty$ for $z=0,1$. Define $\delta_z=\|o_f-o_0\|_{L^2(\nu_z)}$ and $\epsilon_z=\sqrt{\Gamma_z\mathcal E}+\delta_z$. The triangle inequality and (29) give $\|e\|_{L^2(\nu_z)}\le\epsilon_z$. Combining (24), (32) and (34) yields

$$
\boxed{
\frac{16\,\mathrm{AP}'(0)}{Z_w}
\ge
\mathbb E_{\nu_1}\!\left[V_1-V_0+\omega\|C_0\|^2-2\|\zeta\|\right]
-5\epsilon_1^2-\sqrt{37}(\epsilon_1+\epsilon_0).}
\tag{35}
$$

If $\Pi_1=\Pi_0$ on the weighted overlap, drop the entire last term by (32). This proof uses no independence of points within a scene. It concerns fixed functions and population expectations. Estimating the terms from dependent drives is a separate statistical problem.

Equation (35) is the connection between training and AP. With the same frozen descriptors, step direction family, target law and overlap bounds, reducing the **population** excess moment risk improves this lower bound weakly. Actual derivatives can still be ordered differently. If the right side is positive, use $Z_w/16$ times that side for $g$ in (25). If overlap fails, calibration drifts, unknowns have stronger normal-looking correspondence or the bound is nonpositive, there is no such certificate. Exact normal fit alone cannot make the first term positive. Neither $w$, $\omega$, $\zeta$, $\Gamma_z$ nor the target shift is identified by normal training alone.

### 12.4 Is the gain actually due to pairing?

Compare two steps of exactly the same size from $S$. Keep $X,Y',\widehat\mu$ and the population fixed. Replace $m$ in (30) by any measurable vector $q(H)$ with $|q_j|\le1$, including its occurrence in the center. This larger comparison family still has $0\preceq L_q\preceq 2I$ and $|U|\le1$. Use $q=0$ as the control, which retains the squared marginal terms. Let $\dot A(q)$ be the population AP derivative at entry for that path, assuming Section 10.2 regularity for the compared paths.

**Corollary 6.1 (which direction helps).** Suppose the two populations have equal conditional means of each view at $H$, $C_0-C_1=\omega C_0$ with $\omega\ge0$, and either $\Pi_1=\Pi_0$ on overlap or the centers are exact for all compared paths. Then

$$
\dot A(q)-\dot A(0)=
\frac{Z_w}{8}\mathbb E_{\nu_1}[\omega\,q^\top C_0].
\tag{35a}
$$

*Proof.* Subtract (31) for the two paths. The marginal variances cancel even when different between populations. The mean terms vanish since $b=0$. The composition term in (32) cancels by hypothesis. At entry all paths have the same overlap weights. Substitution into (24) proves the identity. A positive difference controls the comparison with the marginal-only update. Both updates could still lose to the original $S$ if the marginal contribution is sufficiently negative.

At a fixed conditional Euclidean length $\ell(H)\le1$, the direction $q_*=\ell C_0/\|C_0\|$ maximizes (35a) wherever $C_0\ne0$ by Cauchy–Schwarz. At zero covariance all directions tie. This optimizer is common to every nonnegative attenuation and every admissible prevalence weighting. For a fitted $m$, choose $\ell=\|m\|$. The exact conditional regret numerator is

$$
\|m\|\|C_0\|-m^\top C_0
=\tfrac12\left[\|m-C_0\|^2-(\|m\|-\|C_0\|)^2\right].
$$

For $0\le\omega\le1$, the same overlap and moment assumptions as in (35) imply

$$
0\le\dot A(q_*)-\dot A(m)\le 3Z_w\epsilon_1^2/16 .
\tag{35b}
$$

This limits loss of **orientation at the fitted length**. A head predicting zero everywhere also has zero matched-length regret. Report the length and the direct absolute contrast (35a). At the correct moments $m=C_0$ maximizes the derivative at its own length. Also by the inner-product identity in Proposition 6,

$$
\dot A(m)-\dot A(0)\ge
\frac{Z_w}{16}
\left(\mathbb E_{\nu_1}[\omega(\|m\|^2+\|C_0\|^2)]-3\epsilon_1^2\right).
$$

A positive right side $g_{\mathrm{pair}}$ implies a gain over the recentered marginal control for sufficiently small positive steps. With separate curvature bounds $L_m^{\mathrm{AP}},L_0^{\mathrm{AP}}$ from (25) the gain is at least $\lambda g_{\mathrm{pair}}-\lambda^2(L_m^{\mathrm{AP}}+L_0^{\mathrm{AP}})/2$ on their common interval. The original baseline, this control and the full correction are three distinct comparisons.

**Strength and dimensional dilution.** For the wider constraint $|q_j|\le1$, the ideal maximizing direction in (35a) is $\operatorname{sign}(C_0)$ coordinate by coordinate. It offers $\|C_0\|_1$ in the inner product versus $\|C_0\|_2^2$ for the exact moment choice. In (27) each coordinate has magnitude at most $1/\sqrt{5K_p}$, so each covariance has magnitude at most $1/(5K_p)$. Also $\|C_0\|_1\le1$ by summing the coordinatewise Cauchy–Schwarz bounds and applying Cauchy–Schwarz again to the two vectors of standard deviations. Hence the pure attenuation contrast in (33) obeys

$$
0\le D_H\le\frac{\omega}{40K_p}\qquad (K_p>0).
\tag{35c}
$$

This upper bound concerns a conditional mean in correction units. It is not an AP bound. The sign rule can amplify estimation noise. Its conditional inner-product regret is at most $2\|m-C_0\|_1$ since a sign error requires $|m_j-C_{0j}|\ge |C_{0j}|$. Many small uncertain coordinates can dominate that norm. Under hypothetical simultaneous error limits $|m_j-C_{0j}|\le t_j$, the worst-case inner product over this box is $\sum_j(q_jm_j-|q_j|t_j)$. Maximizing separately gives $\operatorname{sign}(m_j)$ if $|m_j|>t_j$ and zero otherwise, with zero one maximizer at equality. No such simultaneous limits are assumed for the available drives. This is a sensitivity analysis. The clipped moment rule in (30) remains the proposed fit and (34)–(35) use its particular error control.

### 12.5 Does the correction contain complementary information?

At a fixed $H$ write $\theta=P(Z=1\mid H)$ with $0<\theta<1$. For this argument only, pass the deterministic $U_*\in[0,1]$ through a mathematical Bernoulli channel with success probability $U_*$. Denote its output by $L$. There is no randomized inference or sampling step. Given $H$, the two class-conditional success probabilities differ by $D_H$, since subtracting the same center cancels. The entropy $h(p)=-p\log p-(1-p)\log(1-p)$ has $h''(p)=-1/[p(1-p)]\le-4$ in the interior. Applying concavity to $h(p)+2p^2$ and extending by continuity to the endpoints yields

$$
I(Z;X,Y'\mid H=h_0)\ \ge\ I(Z;L\mid H=h_0)
\ \ge\ 2\theta(1-\theta)D_H^2 .
\tag{35d}
$$

Here $h_0$ denotes the fixed conditioning value. The first inequality follows by expanding $I(Z;X,Y',L\mid H=h_0)$ in two orders and using conditional independence of $L$ from $Z$ given the views. If the full marginal distributions of each view agree across $Z$ at $h_0$, then both individual mutual informations are zero there. By the chain rule **each** incremental conditional information equals the joint information and inherits (35d). This is a sufficient condition for the complementarity sought in Section 2 after accounting for the baseline. Equal means alone would not suffice. It is a statement about the measured descriptors under this conditioning. It does not imply independent sensors or identify either incremental information from normals. The square also explains why information by itself cannot determine the correct ranking direction.

### 12.6 Two checks that distinguish the mechanism from a shortcut

**Analytical sign reversal.** Take one bounded coordinate per stream with values $\pm1$, balanced marginals and $\mathbb E_z[XY']=c_z$. Use the same independent logistic baseline $S$ under both labels, no extra context, $a=1$ and exact normal moments. Equation (30) reduces to $U=c_0(c_0-XY')/8$. The two possible shifts are bounded. The densities are mixtures of translated logistic densities, with exponentially decaying boundary terms. If $F$ is the common baseline survival function and $f=F(1-F)$, then $\int f^2/F\,ds=1/2$ by substituting $F$. Consequently

$$
\mathrm{AP}'(0)=\rho(1-\rho)c_0(c_0-c_1)/16.
$$

For $0<c_0<1$, lowering $c_1$ increases AP for every positive step here. Indeed, the unknown distribution places more weight on the larger shift, so $R_\lambda(t)>F_\lambda(t)$ at every finite threshold and precision exceeds the baseline prevalence. Increasing $c_1$ reverses the inequality. The same normal data and same learned parameters permit both outcomes. This is a mathematical example for bounded descriptors, without any claim about the frequency of such measurements.

**The collision in Appendix I.2.** Use its single-pair, identical one-mode class laws and a common condition. The baseline is constant. In (27) every normal signed coordinate is $\pm1/2$ before the common scale. The two signs are independent and all other coordinates are constant, so $C_0=0$. At the unknown axial observations the two squared signed coordinates still sum to $1/2$. However, the magnitude coordinates move from $(1/2,1/2)$ to $(2/3,0)$ or its reverse. Their extra squared distance before scaling is $1/36+1/4=5/18$. The absolute channels contribute a nonnegative change, and the correlation channels vanish. With exact moments the centered correction is zero on all normals and at least $(5/18)/(5\cdot16)=1/288$ on every unknown after summing over identical classes. Thus any positive step with $a(S)>0$ separates these points in real arithmetic. This is a grouped-tie example outside Proposition 5. It removes that particular collision, without proving sufficiency of (27) for arbitrary unknowns.

### 12.7 What centering protects and what it can damage

With exact target-normal moments and common support, $\mathbb E_0[W\mid S,V]=0$. For square-integrable $S$ the law of total variance then gives

$$
\mathbb E_0[S_\lambda\mid S,V]=S,\qquad
\operatorname{Var}_0(S_\lambda)=\operatorname{Var}_0(S)+\lambda^2\mathbb E_0[W^2].
\tag{35e}
$$

This rules out shrinking a nonconstant normal score to a constant in the ideal centered model. It also identifies a risk. Conditional Jensen applied to $(x-t)_+$ gives $\mathbb E_0[(S_\lambda-t)_+]\ge\mathbb E_0[(S-t)_+]$ at **every** fixed threshold. This is a weak increase in integrated upper-tail mass and need not mean more alarms at each threshold. At a regular fixed threshold the first derivative of the false-positive rate is $j_{0,0}(t)=0$, so a first-order AP gain here comes from movement of positives. With approximate centering the variance formula has a linear term $2\lambda\operatorname{Cov}_0(S,a(S)r_0(H))$ and the quadratic term is $\lambda^2\operatorname{Var}_0(W)$. Measure both terms and the strict alarm exchanges.

**Curvature of an uninformative correction.** Add the regularity required to differentiate (24) and define $k_{z,\lambda}=f_{z,\lambda}\mathbb E_z[W^2\mid S_\lambda=t]$ with continuous first derivatives. The same test-function proof applied to $\mathbb E_z[W\varphi(S_\lambda)]$ gives $\partial_\lambda j_{z,\lambda}=-\partial_t k_{z,\lambda}$. Suppose both conditional means of $W$ at entry vanish and both conditional second moments equal $v(t)$. Assume positive score densities on the active interval. All terms involving $j_z$ vanish at zero and

$$
\begin{aligned}
\mathrm{AP}'(0)&=0,\\
\mathrm{AP}''(0)&=\int_I\frac{\kappa R}{(R+\kappa F)^2}
\left[f_1(vf_0)'-f_0(vf_1)'\right]dt\\
&=-\int_I\frac{\kappa R f_0 f_1 v}{(R+\kappa F)^2}
\frac{d}{dt}\log\frac{f_1}{f_0}\,dt .
\end{aligned}
\tag{35f}
$$

The primes inside the integrand denote threshold derivatives. Where the baseline likelihood ratio increases, equal noise in both populations costs AP to second order. If the ratio is nondecreasing throughout and the integrand before the minus sign is positive on a set of positive measure, every sufficiently small nonzero step lowers AP. A large gate response on normals therefore does not establish useful activity.

## 13. Finite steps, ties and the official point metric

### 13.1 Exact identity on an exported file set

Do not differentiate the official empirical AP. For fixed real inputs, a sufficiently small step often changes no strict order. A step can also split an existing tie immediately, and float32 rounding can create new ones. For any score $s$ on the fixed eligible population, sort unique exported values in descending order. Let $n$ be the number of points and $p>0$ the total positives. For group $g$ write $k_g$ for the last rank in that group, $a_g$ for its positive count and $A_g=\sum_{h\le g}a_h$. Define $C_s(k)=\sum_{g:k_g\le k}a_g$ for integer budgets. An incomplete tie contributes **no** positives to that budget.

**Proposition 7 (grouped prefix decomposition).** The exact STU AP as a fraction is

$$
\boxed{
2p\,\mathrm{AP}(s)=
\frac{p(p+1)}{n}
+\sum_{k=1}^{n-1}\frac{C_s(k)(C_s(k)+1)}{k(k+1)}
+\sum_g\frac{a_g(a_g-1)}{k_g}.}
\tag{36}
$$

*Proof.* By (1) the left side is $\sum_g 2a_g A_g/k_g$. With $J(x)=x(x+1)$, the numerator equals $J(A_g)-J(A_{g-1})+a_g(a_g-1)$. Substitute $1/k_g=1/n+\sum_{k=k_g}^{n-1}1/[k(k+1)]$ into the differences. Telescoping gives (36), including the final group at $k_g=n$.

For an old and new export let $C,C'$ be the respective completed-group prefixes, and let $T,T'$ denote the final tie sums in (36). The exact change is

$$
2p\,\Delta\mathrm{AP}=
\sum_{k=1}^{n-1}
\frac{(C'(k)-C(k))(C'(k)+C(k)+1)}{k(k+1)}
+T'-T .
\tag{37}
$$

For two tie-free rankings prefix dominance suffices for improvement, strictly if any prefix gains. With ties the last term is required. For example two positives tied at the top versus separated into two singleton positives leave AP unchanged. Splitting increases the prefix term by one and removes one from the tie sum. Evaluating completed groups directly costs one pass after sorting. Subtract (37) on matched point identities only, and multiply by 100 once for percentage points. This decomposition attributes gains and losses to rank budgets. It does not identify a causal contribution of a network module.

### 13.2 A distributional comparison allowing atoms

There is also an exact finite-step test that does not require smooth densities. Let $\mu$ be the prevalence-weighted pooled law of $(S,W)$ and $\eta(s,w)=P(Z=1\mid S=s,W=w)$. For score $D$ equal to $S$ or $S_\lambda$, let $h_D(u)$ be the inclusion function for the top fraction $u$ under $\mu$. Include all points strictly above the threshold and a **common fractional weight** for its tie to obtain $\int h_D(u)d\mu=u$. Define $A_D(u)=\int\eta h_D(u)d\mu$. These fractions are analytical devices only. They never alter an exported ranking or split a tie in (1).

The curve $A_D$ is nondecreasing and 1-Lipschitz with $A_D(0)=0$, $A_D(1)=\rho$. Define the interpolated area
$\mathcal I_D=\rho^{-1}\int_0^1 [A_D(u)/u]\,dA_D(u)$. Since $A_D(u)\le u$, integration by parts gives

$$
\mathcal I_D=\frac{\rho}{2}+
\frac{1}{2\rho}\int_0^1\left(\frac{A_D(u)}u\right)^2du .
$$

On the budget interval $(l_g,r_g]$ of an atom, $A_D$ is linear with increment $b_g=A_D(r_g)-A_D(l_g)$. The evaluated precision for its entire positive mass is the right endpoint. Therefore the exact grouped functional is

$$
\mathrm{AP}(D)=\mathcal I_D+G_D,\qquad
G_D=\sum_{\mathrm{atoms}\ g}\frac{b_g}{\rho}
\left[\frac{A_D(r_g)}{r_g}
-\frac{1}{r_g-l_g}\int_{l_g}^{r_g}\frac{A_D(u)}u\,du\right].
\tag{38}
$$

To see this, parametrize the pooled distribution by its descending quantile. Outside the atom intervals the probability mass above the score equals $u$ almost everywhere in this coordinate. On each atom interval the interpolated positive mass has constant density $b_g/(r_g-l_g)$. Replacing its average precision by the endpoint gives exactly the displayed correction. The series converges absolutely since each bracket has magnitude at most one and $\sum b_g\le\rho$. For a finite dataset the empirical distribution includes singleton atoms. For atomless scores $G_D=0$.

**A sufficient finite-step condition.** At a fixed budget $u$, let $\alpha=(h_{S_\lambda}-h_S)_+$, $\beta=(h_S-h_{S_\lambda})_+$ and $m_u=\int\alpha\,d\mu=\int\beta\,d\mu$. When $m_u>0$, pair an entrant $x$ and an exit $y$ according to the product of the normalized measures $\alpha\,d\mu/m_u$ and $\beta\,d\mu/m_u$. For a positive step their scores satisfy

$$
0\le S(y)-S(x)\le\lambda[W(x)-W(y)] .
$$

This follows from the two threshold orders, including fractional ties. The change $A_{S_\lambda}(u)-A_S(u)$ equals $m_u$ times the paired mean of $\eta(x)-\eta(y)$. In particular, if at almost every budget all such pairs satisfy

$$
\eta(x)-\eta(y)\ge
c[W(x)-W(y)]-L[S(y)-S(x)]
\quad (c>0,\ L\ge0),
\tag{39}
$$

then for $\lambda L\le c$ every interpolated prefix gains weakly. This condition follows, for example, from a differentiable posterior on a rectangle containing the pairs with $\partial_W\eta\ge c$ and $\partial_S\eta\le L$. The paired formulation also works without a differentiable extension. If there are no exchanges the change is zero. A strict increase on a set of budgets with positive measure makes $\mathcal I$ strictly larger. The grouped change is exactly

$$
\Delta\mathrm{AP}=
\frac1{2\rho}\int_0^1
\frac{(A_{S_\lambda}-A_S)(A_{S_\lambda}+A_S)}{u^2}\,du
+G_{S_\lambda}-G_S.
\tag{40}
$$

For atoms the integral must exceed the loss in the group correction to give strict improvement. Equations (39)–(40) address a specified step in the population. Equation (35) concerns an infinitesimal step under other assumptions and does not imply (39). For float32 use (36)–(37) or the actual exported scores in (38)–(40). The exchange inequality above uses affine real scores. After rounding it requires the actual ordering inequalities, with roundoff terms if needed.

### 13.3 Why step size and support both matter

With equal prevalence, let $S$ take values 1 and 0, with $P_1(S=1)=0.9$ and $P_0(S=1)=0.1$. Take a binary $W$ independent of $S$ given $Z$, with $P_1(W=1)=0.55$, $P_0(W=1)=0.45$. It has a positive mean gap at **both** baseline scores. Grouped baseline AP is $0.9^2+0.1/2=0.86$. For $\lambda>1$, the order is $(1,1),(0,1),(1,0),(0,0)$ in $(S,W)$ coordinates. The cumulative positive and negative fractions are then $(0.495,0.045),(0.55,0.45),(0.955,0.505),(1,1)$. Weighting their precisions by positive increments gives $0.77141438$ to eight decimals. By contrast, $0<\lambda<1$ keeps the two baseline levels in order and splits each tie, yielding $0.87672603$. The update promotes some weak points past highly informative baseline differences. Thus no rule should extrapolate a conditional mean result to arbitrary steps. For an interval of allowed steps, Appendix I.5 also applies with each radius replaced by the maximum permitted $|\lambda W_i|$ around the frozen $S_i$.

### 13.4 A gain from ties with zero additional label information

Suppose $Z$ is conditionally independent of $W$ given $S$ and $P(Z=1\mid S)$ is nondecreasing. In the exchange argument of Section 13.2 every entrant has baseline score at most that of every exit. Its posterior is therefore no larger. At every budget $A_{S_\lambda}\le A_S$, so $\mathcal I_{S_\lambda}\le\mathcal I_S$ at any step. With atomless scores an uninformative correction cannot improve AP in this setting.

With ties the official metric can improve even under these hypotheses. Take five equiprobable points. One positive has $S=1,W=0$. The other four have $S=0$. One positive and one negative take $W=1/2$, and another positive and negative take $W=-1/2$. The two lower pairs have identical positive fractions, so $I(Z;W\mid S)=0$. For $0<\lambda<2$ the upper point stays first. The interpolated prefixes agree at every budget, yet (1) gives

$$
\mathrm{AP}(S)=\frac{1+2(3/5)}3=\frac{11}{15},\qquad
\mathrm{AP}(S_\lambda)=\frac{1+2/3+3/5}3=\frac{34}{45}.
\tag{40a}
$$

The entire $1/45$ increase comes from $G_{S_\lambda}-G_S$. Keep grouped AP as the primary metric. To claim new discrimination, also separate the interpolated prefix change from the precision effect of changing tie boundaries. The discrete tie sum in (37) and the interpolation correction in (38) belong to different identities. They need not coincide.

### 13.5 How many normal competitors must a positive overtake?

The exact prefix identity tells us where AP changed. A second accounting separates movement of positive scores from movement of the normal reference tail. This yields a normal-only way to limit a step before measurement.

Sort the $p$ positive scores in each export, with repetitions, into $t_i$ and $t'_i$ for the old and new scores. Here $i$ indexes **positive rank**, so point identity may differ across the two lists. Let $A_i,A'_i$ count the positives at or above their respective thresholds. Each is at least $i$. Write $N(t),N'(t)$ for the counts of normals at or above $t$ on the same identities. Define $B_i=N(t_i)$ and $B'_i=N'(t'_i)$. For a threshold $t$, let

$$
E^+(t)=\#\{j\in N_0:S_j<t\le S'_j\},\qquad
E^-(t)=\#\{j\in N_0:S'_j<t\le S_j\}.
$$

These are counts of newly admitted and newly excluded normals at a **fixed** threshold. The signed number of old normal competitors passed by moving the positive threshold is $d_i=N(t_i)-N(t'_i)$. Then $B_i'=B_i-d_i+E^+(t'_i)-E^-(t'_i)$. Subtracting the two fractions in (1) gives

$$
\boxed{
\Delta\mathrm{AP}=\frac1p\sum_{i=1}^p
\frac{(A'_i-A_i)B_i+A_i[d_i-E^+(t'_i)+E^-(t'_i)]}
{(A_i+B_i)(A'_i+B'_i)} .}
\tag{40b}
$$

A positive-rank term improves exactly when $d_i+E^-(t'_i)-E^+(t'_i)>(1-A'_i/A_i)B_i$. An old tie split into separate positive ranks can demand extra movement. This identity keeps negative ties via $N$ and $N'$ and positive ties via $A$ and $A'$. The score units must be common across exports to interpret movement at a fixed threshold. A global monotone rescaling may change the components while leaving their combined AP difference zero.

If $E^+(t)\le b(t)$ for all thresholds of interest, let $B_i^+=\min\{|N_0|,N(t'_i)+b(t'_i)\}$. Since $A'_i\ge i$ and $B'_i\le B_i^+$,

$$
\mathrm{AP}(S')-\mathrm{AP}(S)\ \ge\
\frac1p\sum_{i=1}^p\left[\frac{i}{i+B_i^+}-\frac{A_i}{A_i+B_i}\right].
\tag{40c}
$$

This expresses a sufficient finite-sample condition in terms of movement of positive quantiles against the original normal tail. For example, with no positive ties in the old export, $d_i\ge b(t'_i)$ at every rank and a strict inequality at one rank suffice for a strict gain. This is stronger than necessary for a gain in the sum. No claim that unknowns must improve at every rank is warranted. Neither $t'_i$ nor the left side can be inferred from normal scores alone.

### 13.6 A normal-only step limit

For one fixed trained head, freeze the score computation, arithmetic and the set of normal audit points. Take a finite grid of possible steps including zero in common baseline units, fixed before scoring anomalies. At any nonnegative step define the maximum upward crossing rate on the normal audit set of size $n_0$ by

$$
\widehat b_\lambda=\sup_t\frac{E_\lambda^+(t)}{n_0},\qquad
\lambda_{\mathrm{cap}}=\max\{\lambda\text{ on the grid}:\widehat b_\lambda\le\alpha_{\mathrm{move}}\}.
\tag{40d}
$$

Here $\alpha_{\mathrm{move}}$ is a prespecified allowable **additional** crossing fraction, distinct from a target total false-positive rate. The zero step is always feasible. This gives the largest step permitted by the chosen normal movement budget. It does not maximize AP. A fixed step can instead be audited against the same budget.

For $W_j>0$ the crossed interval $(S_j,S_{\lambda,j}]$ grows with the step. Other points never enter from below. Hence $\widehat b_\lambda$ is nondecreasing, even after a common monotone rounding of finite scores, provided the numerical update remains monotone and has the exact entry output. Verify this property in the actual export. For each upward move, add a start and an end event. Sweep the distinct endpoints in increasing order. The value at the endpoint still includes the intervals ending there and excludes those starting there. Aggregate all changes at that value before testing the next interval. This costs $O(n_0\log n_0)$ per step. For strict alarms use $[S_j,S_{\lambda,j})$ instead. The two suprema coincide on a finite set, though individual threshold counts can differ.

**Transfer limit.** For either population and the inclusive convention the upward rate is
$P_0(W>0,S<t)-P_0(W>0,S_\lambda<t)$.
If these two subdistribution functions differ between the audit sample and the target negatives by at most $e_0$ and $e_\lambda$ uniformly in $t$ and over the steps considered, then the target upward rate is at most $\widehat b_\lambda+e_0+e_\lambda$ by subtraction. For a finite target set of $n_-$ normals, use $b(t)=n_-\min(1,\widehat b_\lambda+e_0+e_\lambda)$ in (40c). This is a conditional transfer bound. The anomalies-per-scan filter, different routes, sampling, prior exposure and dependent points all matter. Without such a transfer assumption only the **audit-sample** rate is controlled. A rare unobserved normal group can invalidate extrapolation. Even zero upward normal movement leaves unrestricted loss from demoted positives.

## 14. Initialization, fitting and falsification for (30)

### 14.1 One candidate path

The research question is whether dependence between two physically different measurements helps recover unknowns **among points with similar inherited evidence**. The [retired discrete pilot](idea.md#retired-discrete-pilot) lost much of the continuous ranking. The [earlier normal change task](idea.md#can-real-observations-train-the-score) did not establish an anomaly target. These motivate retaining the entire baseline and testing the incremental direction first. Those observations do not test (30). The price is an ongoing dependency on the inherited graph, including its rules and reference assets. The independent endpoint in (22) remains a separate research goal.

```mermaid
flowchart TD
    E["Normal 206 enrollment<br/>paired modes and scales"] --> F["Fit masked joint forecast<br/>Eq. 26"]
    Q["Disjoint 206 forecast queries<br/>true mapped classes"] --> F
    F --> A["Freeze forecast and feature map<br/>Eq. 27"]
    R["Separate 206 moment queries<br/>all eligible known returns"] --> X["Real paired descriptors<br/>observed targets O"]
    A --> X
    R --> C["Frozen context and<br/>baseline covariates"]
    P["Accepted baseline<br/>unchanged throughout"] --> C
    C --> M["Fit conditional moments<br/>Eq. 28"]
    X --> M
    M --> J["Fixed-feature checkpoints only"]
    V["Held-out normal 201<br/>squared moment loss"] --> J
    J --> U["One fixed head<br/>centered correction"]
    P --> S["Export zero and declared step<br/>same native identities"]
    U --> S
    S --> D["Grouped AP and exchanges<br/>no feedback into fitting"]
    classDef fit fill:#e0f3ed,stroke:#19745c,color:#153b35
    classDef frozen fill:#e9efff,stroke:#385f9d,color:#17335e
    classDef audit fill:#fff0d9,stroke:#9d6021,color:#573410
    class E,Q,F,R,X,M fit
    class A,P,C,U frozen
    class V,J,S,D audit
```

*Figure 3. Training the proposed correction.* Each arrow denotes a data dependency, not necessarily a gradient path. Selection recomputes the same frozen features on 201. The only regression targets in the second fit are individual observations, their coordinate products and their summed squared norms.

| Stage | Fit or initialize | Quantities kept fixed |
|---|---|---|
| Entry | Restore the accepted checkpoint inside the graph. Return the original scalar when $\lambda=0$. Check ordered identities, native slots, intermediate evidence, exact float32 scores, ties and alarms. | All baseline weights, scan normalization and state, including batch statistics |
| Enrollment | On eligible 206 enrollment identities seed class modes, physical units and scales from paired observations as in Section 9.1 and Appendix H.1. Use $1/J$ weighting in the per-point Gaussian moment fit, positive floors and zero correlation logits. | Point identity, visibility and enrollment provenance |
| Forecast | On disjoint normal 206 queries fit (26) through (14), (8) and (9). Initialize the shared outer context gate at zero with nonzero internal candidates. Verify no hidden ray changes its forecast. | Baseline, physical targets, masks, class coverage and template identities |
| Readout | Freeze the forecast. On separate normal 206 returns compute (27) and train (28) on actual moments. A constant head initialized at the training means of $O$ is the control. A residual head can start at zero output with live hidden features. | Baseline, forecast, descriptor, conditioning inputs and target definition |
| Normal selection | For a fixed forecast schedule and fixed features, compare prespecified readout checkpoints by held-out normal 201 squared risk in (28), ties to the earliest. Keep the constant control visible. | No unknown labels, no subset AP, no detector-score targets |
| Export | One prespecified positive step and the exact zero control. Scatter (30) to native return order, exporting with the same precision. | No test-time updates or class deletions |

No ranking gradient reaches the likelihood, and the moment loss cannot train its own targets. The physical query can train even when $\lambda=0$ because (26) bypasses the final score. Likewise (28) trains the readout at zero step. Check the gate derivative as in Appendix C. An empty context or one-mode class can correctly give no prior update. After fitting, test a declared nonzero step on normal diagnostics for activity and newly merged ties. Closing the gate is an exact entry test only.

Separate whole scan identities and crossing instances for new enrollment, forecast queries, moment fitting, selection and any subsequent calibration. Keep a single fixed bank and descriptor map for moment fitting and export. A refitted bank or changing encoder invalidates those targets and requires a fresh moment fit under the same separation. Fold reversals are distinct diagnostic fits. Record inherited exposure separately. Selection on 201 is a candidate rule for the new moment head only. It cannot select the physical representation, decide whether the unknown law satisfies (35), or estimate an optimal $\lambda$.

A numerical experiment would have to declare the context summary, admissible class coverage, model sizes, split identities, schedules, taper and step before anomaly evaluation. The mathematics supplies no unique numerical values. If (40d) is used to set a limit, separate its normal 201 audit identities from checkpoint selection and subsequent alarm calibration. Fix the grid, additional crossing budget and step policy in advance. Record zero if no positive step qualifies. If a separate audit sample is unavailable, keep the prespecified fixed step and make no independent audit claim. One scale convention for a comparison is a fixed fraction of a positive interquartile span of frozen training scores in common units, with a single global step. A nonpositive span invalidates this convention. Keep the anchor's per-scan processing exactly and avoid a fresh per-scan renormalization after (30). The latter would violate (23). This proposal changes neither [the active training implementation](train.py) nor [the registered protocol](program.md).

**Cost.** For $D_e$ aligned descriptor coordinates the target in (28) has $3D_e+1$ entries. The diagonal product and the readout cost $O(D_e)$ per point beyond the regression head. A full outer-product target would require quadratic space. For (27), $D_e=(2+3J_{\mathrm{slots}})\sum_{c\in\mathcal B}M_c$ with fixed padded addresses. Compute by point blocks and account for the cost of predicting these coordinates. Both the original graph and the additional masked context passes must be timed. The class minimum, signed messages and unrestricted residual of the reference design are not required by this mathematical readout unless some comparable operation is already part of the baseline.

### 14.2 What selection on normals can establish

Let $M$ fixed readout candidates share the same frozen features. On a normal selection distribution define risks $R_j^s$, fitting-law risks $R_j^f$ and measured selection means $\widehat R_j^s$. Suppose $\max_j|\widehat R_j^s-R_j^s|\le e_s$ and $\max_j|R_j^s-R_j^f|\le d_s$. For $\widehat j$ minimizing the measured risk, two applications of these inequalities and one minimization give

$$
\mathcal E_{\widehat j}\le\min_j\mathcal E_j+2(e_s+d_s).
\tag{41}
$$

The same Bayes risk cancels because the target and fitting population are common. This is a deterministic implication. If the selection estimates were weighted averages of independent held-out clusters with fixed weights $w_l\ge0$ summing to one, common expected risk $R_j^s$ and candidates independent of those clusters, each cluster mean is in $[0,16]$. Its variance is at most 64 by centering at 8. Chebyshev's inequality and a union bound would give failure probability at most $64M\sum_l w_l^2/e_s^2$. The result can be vacuous. In particular, correlated returns from a single repeatedly used drive cannot supply millions of independent clusters. No finite-sample coverage claim is made for 201. A lower measured risk is a normal predictive comparison. It does not order AP.

### 14.3 Smallest discriminating checks

1. **Does the paired direction transfer between normal samples?** On disjoint normal returns compute $m^\top[(X-\widehat\mu_A)\odot(Y'-\widehat\mu_G)]$. Its conditional expectation is $m^\top C_0$ plus $m^\top[(\mu_{A,0}-\widehat\mu_A)\odot(\mu_{G,0}-\widehat\mu_G)]$. The bias magnitude is at most $\|e_\mu\|^2/2$. With two independent real returns conditional on the same $H$, half the product of their view differences has expectation $C_0$. This follows by expanding the product. Broad score bins mix different means and do not exactly estimate that conditional quantity. Check resolution, sample support, centering and high-score normals. If the aligned covariance vanishes or reverses on transfer, the proposed interaction lacks its normal premise there.
2. **Is the effect specific to T and context?** Compare matched direct feature and template readers, real and withheld outer context, and the aligned interaction versus $m=0$ in the same graph. Recompute the center for every control. Keep absolute channels and the two semantic views available. Report zero-correlation and one-mode controls separately. A matched comparison must freeze all unaffected branches and match the normal information, enrollment and optimization budgets. A change in features precludes comparing raw moment losses as though their irreducible risks were the same.
3. **Does the assumption about unknowns hold?** On the fixed evaluation only, report the variance, cross-covariance, mean and centering contributions of (31), the change in context composition in (32) and score overlap where estimable. Report coarse conditional estimates as such. Sparse unknowns can make pointwise density derivatives unidentifiable in practice. On exported scores use (37), high-score normal entries and exits, strict point and scan-instance exchanges and paired whole-drive uncertainty. Keep the official pooled result primary and report every planned variant. Do not use this diagnosis to select the fitted checkpoint or step.
4. **What would refute the claim?** No positive difference in exported AP means no observed gain for that comparison. A gain without improvement over the recentered zero-interaction control cannot be attributed to the covariance term. Evidence confined to within-scene sorting cannot justify a pooled claim. A gain accompanied by new losses on protected instances remains a tradeoff. If labels or support do not allow the comparison, report that uncertainty.

## 15. Conclusion

The probability model retains absolute evidence and paired normal explanations. They can fail as an anomaly ranking even at an optimum of their training objectives. The proposed correction retains a known ranking and learns observable moments. Its first-order AP contribution is determined by a conditional contrast weighted by positive and negative score overlap. Under explicit assumptions about that contrast, normal estimation error and population transfer, (35) gives a lower bound and (25) a finite-step implication. Equation (37) is the exact check on exported points. No normal-only calculation resolves unknown-category behavior in general. Actual AP improvement remains an empirical question.

---

# Mathematical development and design alternatives

Appendices A–F give supporting derivations and alternatives. Appendices G–I document the reference training proposal and its limitations. Appendix J gives numerical cross-checks. The complete added score in the new proposal is specified by (27)–(30).

## Appendix A. From the semantic set to the ranking objective

**Membership and support.** Let $\mathcal S_c$ be an acceptance region in observation space. De Morgan's law gives
$\{x\notin\bigcup_c\mathcal S_c\}=\bigcap_c\{x\notin\mathcal S_c\}$. Consequently $\max_c u_c(x)$ is a continuous implementation of an existential acceptance test at any common threshold on the supports $u_c$. This logical statement alone supplies neither the supports nor an AP-optimal scale. A Gaussian has positive density everywhere. Its operational acceptance region needs a threshold or a continuous cost. An unseen category may overlap all observable properties of a known one.

Write $p=\sum_c p_c p(x\mid c)$ with positive class masses $p_c$. On a region dominated by class $c$, $-\log p(x)\simeq-\log p(x\mid c)-\log p_c$. A rare class pays for its frequency. Even after removing $p_c$, two one-dimensional Gaussian modes of scales 1 and 10 differ by $\log 10$ in negative log density at their own centers. This motivates testing conditional calibration. Removing frequency or scale does not generally optimize precision.

**Why the classifier is incomplete.** Bayes' rule gives

$$
\log p(x\mid c)=\log P(c\mid x,\mathrm{ID})-\log p_c+\log p(x\mid\mathrm{ID}).
$$

On the common positive support the last term is shared across classes. Multiplying all class likelihoods by the same positive factor at a particular point leaves its posterior unchanged. For independent binary masks, conditional binary cross-entropy has derivative $(m-\eta)/(m(1-m))$ with $\eta=P(Y=c\mid X=x,\mathrm{ID})$. Its interior optimum is $m=\eta$ with the endpoint limits for deterministic labels. Mutually exclusive exhaustive normal labels therefore still produce masks summing to one at population optimum. Classification alone leaves the common offset and out-of-support behavior undetermined.

**Population AP.** Bayes' rule and integration with respect to positive scores yield, for continuous distributions,

$$
\operatorname{AP}=\int_0^1\frac{r}{r+\kappa F(t_r)}dr
=\mathbb E_{S\sim P_+}\frac{R(S)}{R(S)+\kappa F(S)},\quad R(t_r)=r.
$$

Use a generalized inverse when thresholds are nonunique. Under a common dominating measure let $\ell(q,p)=\log(q/p)$ on their positive support. For $X=(H,A,G)$ the chain rule gives

$$
\ell(q_X,p_X)=\ell(q_H,p_H)+\ell(q_{A|H},p_{A|H})+\ell(q_{G|A,H},p_{G|A,H}).
$$

An improbable scene and an incompatible object are different events. Use context to refine within-class modes. Do not automatically treat a rare location as evidence of unknown identity. Where $q>0$ and $p=0$, the ideal ratio is infinite. Normal-only training cannot locate all such points.

For perspective, the [exposed development population](docs/experiments.md#does-better-prediction-rescue-strict-alarms) contains 8,450 unknowns and 18,896,229 known returns. At recall 0.1 and precision at least 0.95 with exactly 845 detected positives, the false-positive count cannot exceed $\lfloor845(1-0.95)/0.95\rfloor=44$. That is $2.33\times10^{-6}$ of the negatives, rounded. This arithmetic illustrates why high ranks matter. It supplies no training prior or selection threshold.

## Appendix B. From raw sensing to complementary views

Under a simplified single-surface model a ray direction is $u=(\cos\phi\cos\theta,\cos\phi\sin\theta,\sin\phi)$, $r=\inf\{s>0:su\in\mathcal S\}$ when a return exists, and $I=\mathcal R(M,r,n^\top u,\xi)$ depends on surface material, range, incidence and sensor response. The angular neighborhood uses directions, whereas XYZ neighbors depend on depth. Nearby rays can cross a large depth discontinuity. BEV identifies horizontal cells even when heights differ. A voxel preserves height until a downsampling or within-cell collision. Retaining original point features and using BEV only for context follows from these different ambiguities.

For a positive gain $k$, contrast in (2) becomes $(I_j-I_i)/(|I_j|+|I_i|+10^{-8}/k)$. Invariance is approximate away from zero. Under constant range rescaling the slope is invariant when the denominator floor is inactive. Neither transformation recovers a material label. A sensor with constant remission can remove the entire radiometric advantage. The full semantic branch retains raw input access for exactly this reason.

Let $D'$ collect allowed conditions including visible context. The chain rule yields

$$
\begin{aligned}
I(Z;A,G\mid D')-\max\{I(Z;A\mid D'),I(Z;G\mid D')\}
=\min\{I(Z;G\mid A,D'),I(Z;A\mid G,D')\}.
\end{aligned}
$$

This defines improvement over the stronger single observation in information units. It does not uniquely decompose redundant, unique and synergistic information. In the crossed-pair example of Section 2, both individual informations vanish, while the pair recovers the binary entropy of $Z$. In a normal-only sample the corresponding available quantity is instead

$$
I(A;G\mid D')=\mathbb E\log\frac{p(G\mid A,D')}{p(G\mid D')}
=I(G;A\mid D').
$$

Here the binary-label information is finite. For the response identity below require finite conditional mutual information, finite expected KL terms and integrable log ratios. Evaluate true and fitted laws on the same observation space with a common dominating measure and positive fitted probability on true support. For quantized responses use bin probabilities throughout. A continuous Gaussian evaluated at discrete samples can supply a working score, but subtracting two infinite discrete-to-continuous KL divergences is undefined.

The measured difference between two fitted log scores also contains model error. Taking expectation under the true normal law gives $I(A;G\mid D')+\mathbb E D_{\mathrm{KL}}(p_0\Vert f_0)-\mathbb E D_{\mathrm{KL}}(p_1\Vert f_1)$, where $p_0,p_1$ are the true baseline and conditional laws and $f_0,f_1$ their predictors. The identity follows by adding and subtracting the true log scores. Directional gains can differ even though the true mutual information is symmetric.

For nested raw neighborhoods, $I(Z;X_{r_2})=I(Z;X_{r_1})+I(Z;X_{r_2}\setminus X_{r_1}\mid X_{r_1})$ for $r_2>r_1$, where the difference denotes additional indexed observations. This gives no guarantee after finite-width pooling. A mean over 20 object and 2,000 background returns assigns the object less than one percent of the total mass. A global class query with equal logits has precisely the same bias. Hence the use of point-indexed queries with local context.

**Alternatives considered.** Pure remission has a clean measurement boundary but weak category supervision. Two projections of one full host stream may be useful readers but cannot recreate discarded input information. A semantic BEV branch and XYZ voxel branch differ in spatial bias yet overlap in raw information. Pure outer-context prediction confuses unusual placement with novel identity. The two constructions separate observable appearance in (2) from unrestricted semantic information in (16) or the frozen baseline in (30). It keeps the pretrained point encoder and uses voxel and BEV tokens for visible context. It does not require four large encoders.

A semantic bottleneck $\max I(A;Y)-\beta I(A;X)$ illustrates why within-class physical variation can vanish. Ordinary cross-entropy does not implement that objective. Even the final linear classifier $Wa+b$ loses all directions $v$ for which $Wv=0$. That motivates keeping pre-classifier features. For $G=f(A,D')$, $I(Z;G\mid A,D')=0$ follows directly by conditioning. Freezing or detaching $A$ cannot change this fact.

## Appendix C. Static knowledge, dynamics and the direction of prediction

**Continuous alternative.** Suppose $z\sim\mathcal N(\mu,\Sigma)$ and $x\mid z\sim\mathcal N(z,R)$ with fixed positive definite matrices. Setting the derivative of the negative log posterior to zero gives

$$
(R^{-1}+\Sigma^{-1})z=R^{-1}x+\Sigma^{-1}\mu,\qquad
z^*=\mu+\Sigma(\Sigma+R)^{-1}(x-\mu).
$$

Multiply by the precision sum to check the solution. The diagonal gain is $\sigma_j^2/(\sigma_j^2+r_j^2)$. A noisy observation moves the state less. The marginal is $\mathcal N(\mu,\Sigma+R)$ by convolution. The post-update residual alone omits movement from the prior and the normalizer. When the cost is $\|x-z\|^2+\lambda\|z-\mu\|^2$, substituting $z^*=(x+\lambda\mu)/(1+\lambda)$ proves the common contraction in Section 4. Do not let measurement noise be an unrestricted function of the residual it excuses.

For a general latent state with posterior approximation $q$,

$$
-\log p(x)=\mathbb E_q[-\log p(x\mid z)]+D_{\mathrm{KL}}(q\Vert p(z))-D_{\mathrm{KL}}(q\Vert p(z\mid x)).
$$

Expand the final KL using Bayes' rule. Omitting it leaves an upper bound on cost. For two exact posteriors $p_A(z),p_G(z)$ under a common prior $p_0$ with conditional independence, substitution gives
$\log[p(A,G)/(p(A)p(G))]=\log\int p_A(z)p_G(z)/p_0(z)\,dz$ on common support. If $p_G=p_0$ this is zero even for a concentrated $p_A$. A direct divergence between the two posteriors can instead penalize missing information. Discrete modes in (3)–(7) make this computation exact for the chosen mixture without an additional variational network.

**Where the two dynamic queries went.** The outer query selects $\pi^L$. The two dynamic states are $w(e_A)$ and $w(e_G)$ under that same prior. The conditional values are $e_G+k$ and $e_A+k$ respectively, because within-mode dependence survives conditioning on the mode. Thus both directional predictions share one bank. For a standardized ray the Gaussian conditional for $g$ given $a$ has mean $\mu_G+\sigma_G r u$ and variance $\sigma_G^2(1-r^2)$ by completing the square in (9). It uses no actual $g$ before target evaluation. Reversing roles gives the other direction.

```mermaid
flowchart TD
    D["Acquisition conditions and visible outer context"] --> Q["Within-class mode prior"]
    T["Same stored mode identities"] --> Q
    T --> A["Evaluate observed A"]
    T --> G["Evaluate observed G"]
    Q --> WA["Posterior given A"]
    Q --> WG["Posterior given G"]
    A --> WA
    G --> WG
    WA --> PG["Predict distribution of G given A"]
    WG --> PA["Predict distribution of A given G"]
    PG --> SG["Score actual G"]
    G --> SG
    PA --> SA["Score actual A"]
    A --> SA
    SG --> J["Joint support via chain rule"]
    SA --> J
    classDef a fill:#def2ec,stroke:#1d755e,color:#123933
    classDef g fill:#e6efff,stroke:#34558e,color:#123453
    class A,WA,PG a
    class G,WG,PA g
```

*Figure 4. Two factorizations of one joint score.* Each direction adds the corresponding visible log marginal to its conditional log score. Either path gives (6). Summing the two paths would count the observation twice. For three or more sources with mutual conditional independence given the mode, the analogous ratio is $\sum_m\prod_l p(m\mid X_l)/\pi_m^{L-1}$, where $L$ counts sources by repeated substitution. With overlapping sources, use $\sum_l\log p(X_l\mid X_{<l},m)$ or separate them from the likelihood. Repeatedly reusing the same measurement is equivalent to tempering its likelihood by the number of reads.

**Gate derivatives.** For $y=x+\tanh(\alpha)F_\theta(x)$, the gate derivative of a loss is $(1-\tanh^2\alpha)\langle\nabla_y\mathcal L,F_\theta(x)\rangle$. The branch gradient is $\tanh(\alpha)J_F^\top\nabla_y\mathcal L$. Only the gate can move on the first step at zero, and only with a nonzero aligned candidate. A nonnegative reliability $\sigma(g(D))$ may scale a message. A signed residual and a probability of reliability have different meanings. Equation (9) instead parameterizes a signed correlation, and (14) limits prior movement. These uses do not require a separate gate on all nine ordered A/T/G edges. Full nine-way attention and early A–G updates would open target leakage paths in the blind predictors.


## Appendix D. Evidence projections and efficient evaluation

For nonzero vectors an inner product depends on both norms and angle. Cosine discards both norms. With $k=(1,0)$ the points $(1,0),(1,5),(10,0)$ have dot products $1,1,10$ and distances $0,5,9$. For fixed isotropic variance,

$$
-\frac{\|q-k_m\|^2}{2\sigma^2}
=\frac{q^\top k_m}{\sigma^2}-\frac{\|k_m\|^2}{2\sigma^2}-\frac{\|q\|^2}{2\sigma^2}.
$$

Equal key norms imply identical relative attention to a suitably scaled dot product. The lost common term still affects absolute support. For a matrix of row keys $K$, any $v\in\ker K$ leaves all dot products invariant under $q\mapsto q+v$. This is a conditional counterexample. A full-rank key matrix need not have such a vector.

For a Gaussian precision $J\succ0$, expand the quadratic to obtain $x^\top J\mu-x^\top Jx/2-\mu^\top J\mu/2+\log|J|/2-d\log(2\pi)/2$. Its diagonal specialization gives (10). If $J$ has cross block $B$, the centered interaction is $-\Delta a^\top B\Delta g$ because the two off-diagonal terms coincide. The two diagonal blocks also change. Keeping only the cross product omits those corrections. In standardized coordinates the Schur complement of $I$ in the joint covariance is $I-R^\top R$, positive definite exactly when $\|R\|_2<1$. Substituting $R=U\operatorname{diag}(r)V^\top$ and completing each orthonormal basis separates correlated pairs and independent remaining coordinates. This proves the low-rank alternative in Section 5.

Differentiating the one-dimensional Gaussian loss gives $\partial_\mu\ell=(\mu-x)/\sigma^2$ and $\partial_{\log\sigma^2}\ell=(1-u^2)/2$ for **negative** log likelihood. With fixed assignments the stationary variance is the mean squared deviation, subject to its floor. For learned representations, a bijection $z=f(x)$ would require $\log p_X(x)=\log p_Z(f(x))+\log|\det J_f(x)|$. A compressive semantic backbone has no such generic change-of-variables identity.

A heavy-tail comparison uses a Student density with scale matrix $\Sigma$, $D^2=(x-\mu)^\top\Sigma^{-1}(x-\mu)$ and $\nu>0$,

$$
\log p_t(x)=\log\frac{\Gamma((\nu+d)/2)}{\Gamma(\nu/2)}
-\tfrac d2\log(\nu\pi)-\tfrac12\log|\Sigma|
-\tfrac{\nu+d}2\log(1+D^2/\nu).
$$

At fixed dimension, one center, common scale and fixed $\nu$, both Gaussian and Student scores order by $D^2$. A gain requires a change in competition, conditions, representation or fitted parameters. Multiple evidence heads are permissible projections. Adding their log scores presumes a valid joint factorization. In the selected model different geometric scales inform the context query, and the same observed pair enters the likelihood once.

## Appendix E. Spatial derivations and query choices

The ideal implication $\exists c\,\forall i\in R$ implies $\forall i\in R\,\exists c$, but the reverse fails. For local masks the corresponding min–max gap is $\min_i\max_c M_{ci}-\max_c\min_i M_{ci}\geq0$, since each column minimum is bounded by each row maximum. For the cost form (11), subtract the fixed row minima inside the sum. Nonnegative terms vanish together exactly when a class is minimizing at every positive-weight point. With a latent configuration $u$ and local mode $m$, a generative version conditional on the observed geometry is

$$
p(x_R)=\sum_{c,u}p(c,u)\prod_{i\in R}
\left[\sum_m p(m\mid c,u,i)p(x_i\mid c,u,m,i)\right].
$$

Moving the outer sum inside the product lets each point choose a different identity. For only one point the triple $(c,u,m)$ can be flattened into one index. Sharing across points is the reason for the hierarchy. Nearby returns are correlated. The reference decoder uses (13) as a feature instead of interpreting this product as an exact scene likelihood.

For fixed costs let $F(R)=\min_c\sum_{j\in R}d_{jc}$. Removing center $i$ gives $F(R)-F(R\setminus\{i\})-\min_c d_{ic}\geq0$ by superadditivity of the minimum over summed costs. With other costs fixed, replace $F$ by $-\tau\log\sum_c p_c\exp(-\sum_{j\in R}d_{jc}/\tau)$. The corresponding excess is

$$
-\tau\log\sum_c w_{-i,c}
\exp[-(d_{ic}-\min_k d_{ik})/\tau]\geq0,
\qquad
w_{-i,c}\propto p_c\exp(-\sum_{j\ne i}d_{jc}/\tau).
$$

Each exponential is at most one. Even an uninformative neighborhood can give a positive excess. Subtracting the same quantity with $w_{-i}=p$ gives (12) in cost units at $\tau=1$. With three costs $(0,5)$ and one $(6,0)$, the latter point contributes 6 and the others zero under the hard formula. This can describe a legitimate boundary. Multiple conflicting points can also mask each other's deletion effect.

For membership, let $b$ be the conditional probability of sharing a structure **before** observing the tested response. Marginalizing the two cases gives (13). Its evidence derivative is $b\exp(e)/(1-b+b\exp(e))$, the updated membership under that model. A low probability of sharing attenuates strong negative evidence. If a softmax uses weights $b_j\exp(a_j)/\sum_k b_k\exp(a_k)$, shrinking all memberships by the same small constant changes nothing. An optional empty key of mass $\exp(a_\varnothing)$ in the denominator restores the option of reading nothing. The reference signed-message rule already maps every disconnected edge to zero.

**Query economy.** An all-scene query for a class averages multiple instances. Use $W_Ce_c+W_DD_i$ to index that class near a point, position the keys by relative voxel or BEV coordinates, and share keys over repeated neighborhoods. The basis for an explicit low-rank region–mode alternative is $W_Tt+W_Rh+W_o[(W_tt)\odot(W_rh)]$. Bilinearity permits reuse of two projected factors. The shared prior uses the inner product in (14) to avoid materializing every combination. With $10^5$ points, 256 modes and 128 channels, a single dense float32 state costs 13,107,200,000 bytes. This is a shape calculation, not a measured peak.

## Appendix F. Reference hypotheses, tails and semantic support

With prior odds $\lambda$ for a reference law $q$, let $e_m=\log p(x\mid m)-\log q(x)$ and $B=\exp F_\pi(e)$. The unnormalized masses are $\lambda$ and $\pi_m\exp(e_m)$. Normalization yields

$$
a_\varnothing=\frac{\lambda}{\lambda+B},\qquad
a_m=\frac B{\lambda+B}w_m(e),\qquad
o=\frac B{\lambda+B}\sum_m w_m(e)V_m
$$

for a zero null value. A logit $b=\log q+\log\lambda$ thus gives rejection score $b-\log p_{\mathrm{ID}}$. If $q=p_{\mathrm{ID}}$ then $B=1$ everywhere on normal support. If $q=p_Ap_G$ then $\log B$ reduces to (7)'s two compatibility terms. Neither choice supplies the missing unknown law. The reference decision in (16) avoids inventing a learned unknown prototype.

**A conditional reference construction.** Under a continuous true conditional normal score distribution, $U=P(R(X')\geq R(X)\mid D,X)$ for a conditionally independent normal draw is uniform given $D$ by the probability integral transform. Then $P(-\log U>t\mid D)=e^{-t}$ for $t\geq0$. With atoms the inclusive tail is super-uniform. Use $(1+\#\{R_j\geq R_i\})/(n+1)$ only for exchangeable held-apart calibration and test scores, with the scoring rule fixed. Pointwise exchangeability is questionable within correlated drives. Estimated condition bins give no exact guarantee at each value of $D$.

For $0<\beta<1$, $q_\beta=(1-\beta)U^{-\beta}p$ integrates to one under continuous uniform tails since $\int_0^1u^{-\beta}du=1/(1-\beta)$. Its log ratio is $\log(1-\beta)-\beta\log U$. It reorders no points relative to $-\log U$ at fixed $\beta$ and assigns no mass beyond the support of $p$. With discrete scores the stated constant need not normalize it. A mixture $q=\sum_k\omega_k q_k$ gives $\log(q/p)=\operatorname{LSE}_k(\log\omega_k+\log(q_k/p))$ for normalized components. The mixture weights encode assumptions about unknown mechanisms.

**Compact support.** Minimizing $Q(A)$ subject to $P_c(A)\geq1-\alpha$ accepts the largest $p(x\mid c)/q(x)$ first by the exchange argument of Section 1.2. Uniform reference measure recovers minimum volume in fixed coordinates. A mixture of other known categories gives a discriminative control. All known densities may be tiny at a point with a high one-versus-rest ratio. For $K$ independently erroneous acceptors of equal false-acceptance probability $\epsilon$, a union accepts an unknown with probability $1-(1-\epsilon)^K$. Independence is illustrative. An overly broad normal class can hide many unknowns. Evaluate which class rescues each unknown.

## Appendix G. Reference training alternatives and what they measure

### G.1 From correspondence to ranking

For matched pairs sampled from $p(A,G\mid c,D)$ and independent replacements sampled from $p(A\mid c,D)p(G\mid c,D)$ with balanced draws, optimal binary log odds equal the log ratio of these laws by Bayes' rule. With unequal sampling odds subtract the sampling log odds. Replacements are controls for relationships. Some are plausible normal combinations. Treating them as semantic unknowns would change the target. Matching by category, range, identity separation and observation quality matters.

A true-class support loss uses $-\log\sum_{m\in c}p(m\mid x)$ for globally normalized modes. A class contrast loss with larger-is-better logits $F$ is $\log[1+\sum_{k\ne y}\exp((F_k-F_y)/\tau)]$, exactly softmax cross-entropy at temperature $\tau$. Both constrain relative identity. The reference semantic term uses the actual inherited host probabilities and the physical term fixes a distinct, measurable target. For squared prediction error, $\mathbb E\|Y-f(X)\|^2$ decomposes into conditional variance plus $\mathbb E\|\mathbb E[Y\mid X]-f(X)\|^2$. Two equally likely outcomes $\pm4$ give mean zero. Their errors are 16 while a never-observed zero incurs no error. This motivates distributing likelihood over modes.

### G.2 Which classes are actually hidden?

| Experiment | Removed information | Valid interpretation |
|---|---|---|
| Output withdrawal, (17)–(21) | Selected costs only at the final minimum | Direct proxy ranking, exact score-gap decomposition |
| Bank intervention | Remove affected physical references, mode priors and dependent background statistics before scoring both signs | Tests reliance on available knowledge. Recompute all costs. Equation (17) need not hold |
| Category transfer | Disjoint support, rejection-training and audit classes. Exclude audit classes from task-specific fits, calibration, enrollment and rejection episodes | Tests transfer conditional on documented encoder and scene exposure |
| Full deployment | None. All known semantic classes participate | Real pooled OOD AP under the fixed evaluator |

For strict transfer, train on $C_S$ versus $C_Q$ and evaluate a fresh $C_V$ against $C_S$, rotating roles with **fresh parameters**. If a host saw $C_V$, report that exposure. If a context encoder still sees audit points in mixed scans, remove them before spatial aggregation or restrict the claim. A true unseen-category claim requires an unexposed encoder and appropriate independent data. This control is distinct from the strong inherited main model. For bank deletion keep class-local weights normalized within each surviving class and refit the reference on support only. A pooled class-blind background is an additional control.

### G.3 Sampling, tails and alternative reductions

For inclusion probabilities $p_i>0$ let $a_i=1/p_i$. Replace $R_i^\tau$ by $(a_i+\sum_{j\in P,j\ne i}a_jh_{ji})/\sum_{j\in P}a_j$, $F_i^\tau$ by $\sum_{j\in N_0}a_jh_{ji}/\sum_{j\in N_0}a_j$, and average precision terms with weights $a_i/\sum_{j\in P}a_j$. These are ratio estimates. They need not be unbiased for a nonlinear metric in finite samples. With dependent sampling conditional on selecting $i$, use appropriate joint inclusion information or all eligible returns. Never infer the extreme tail from an unobserved stratum.

For the swap-weighted logistic alternative, take a negative at rank $k$ above a positive at $l$, with distinct scores throughout. Let $m$ count earlier positives and $P_r$ count positives through rank $r$. Swapping the two changes AP by

$$
\frac1{|P|}\left[\frac{m+1}k-\frac{P_l}l+
\sum_{k<r<l,\ z_r=1}\frac1r\right].
$$

The moved positive replaces its old precision and the intervening positives each gain one preceding positive. The derivative of $\operatorname{softplus}((s_j^--s_i^+)/\tau)$ with respect to $s_j^-$ is $\sigma((s_j^--s_i^+)/\tau)/\tau$, retaining a gradient for severe inversions. For tied blocks compute the grouped metric directly. Equation (19) is the reference surrogate examined in Appendix I.

A tail alternative takes per-negative mean pair loss $L_j$ and minimizes $\eta+\mathbb E[(L_j-\eta)_+]/\alpha$ jointly over $\eta$. Its derivative away from ties is $1-P(L_j>\eta)/\alpha$, selecting the upper $\alpha$ tail at stationarity. Use fractional mass at ties. Penalizing raw normal scores alone permits a common downward shift. A positive tail result without a corresponding unknown ranking result cannot establish utility.

The smooth alternative to the class minimum is $-\tau\log[|\mathcal K|^{-1}\sum_c\exp(-d_{ic}/\tau)]$. It lies between the minimum and that minimum plus $\tau\log|\mathcal K|$, and its gradient is softmax over negative costs. At finite temperature adding a poor competitor can raise the cost. This breaks set monotonicity and (17), so the reference model keeps the hard minimum and resolves exact optimization ties by a fixed class order. Evaluation keeps all score ties.


## Appendix H. Reference initialization and implementation boundaries

### H.1 Measured mode parameters

For one class in an enrollment fold, assign original rows to exemplar $m$ as in Section 9.1. Let $a_i$ here denote the inclusion weight, $v_{ij}$ the valid-pair bit and $y_{ij}$ either response in (2). Use the same assigned identities for A and G. Define $N_m=\sum_{i\in m}a_i$ and $W_{mj}=\sum_{i\in m}a_iv_{ij}$. For $W_{mj}>0$ initialize

$$
\mu_{mj}=\frac{\sum_{i\in m}a_iv_{ij}y_{ij}}{W_{mj}},\qquad
\sigma_{mj}^2=\max\left(s_{\min,j}^2,
\frac{\sum_{i\in m}a_iv_{ij}(y_{ij}-\mu_{mj})^2}{W_{mj}}\right).
$$

These are descriptive enrollment seeds. For the hard-assignment, independent Gaussian part of the per-point risk in (21), restrict to $J_i>0$ and replace $a_i$ throughout the moment sums by $a_i/J_i$. Differentiating the weighted quadratic yields these revised means and variances. Two rows with values 0 and 1, equal inclusion weights and counts 1 and 2 give means $1/2$ and $1/3$ respectively. Neither hard assignment solves the general soft mixture fit.

Use class-pooled moments for an unobserved mode coordinate. If the class also lacks that coordinate, use the **same** reference marginal for all modes of that class, with zero correlation there, and disclose the unsupported coordinate. If no enrollment class supports a coordinate, drop it globally from scoring and from $J_i$. Reject an empty mode. Initialize $\pi^0_m=N_m/\sum_jN_j$ within class. A centered condition projection $\pi^0(D)=\operatorname{softmax}(\log\pi^0+W_D' D)$ with $W_D'=0$ at entry can learn range and visibility effects. Keep the class weight outside this normalization.

Parameterize $\sigma^2=s_{\min}^2+\operatorname{softplus}(b)$ with $b$ set by inverse softplus on the initial excess above the floor, using a declared positive numerical minimum for zero excess. Set all correlation logits to zero. Use nonconstant class and mode features for new query projections. A concrete seed is the enrollment principal subspace with deterministic sign convention, preserving raw paired identities. Additional residual projections can be trainable from the beginning. Initializing a new small map does not replace the pretrained parent or the measured bank. Test its gate derivative using actual assigned normal observations before fitting.

### H.2 Parameter and data flow for the reference transition (22)

| Quantity | Initialization | Source of gradient or update | Deployment |
|---|---|---|---|
| Two-view semantic encoder | Accepted parent weights, original voxel and complementary view | Semantic loss and unrestricted class cost after transition | Required |
| Class anchors and mode identities | Real enrollment rows, disjoint from prediction identities | Enrollment refresh for anchors, learned mode parameters after initialization | Stored in checkpoint |
| Means, scales and correlation | Paired moments, positive scale floor, zero correlation | Joint observation log score and deployed class cost | Required |
| Prior, query and visible 3D/BEV features | Positive mode mass, measured class features, zero outer offset gate | Mode posterior minus prior, then ranking through class cost | Required |
| Physical membership | Determined normal relationships | Separate edge loss, no rejection gradient | Fixed estimator |
| Point decoder | Semantic path plus physical score, zero residual gate | Same-subset ranking via active class minima | Required |
| Ordered distances, codes and inherited scalar | Exact conversion graph | Frozen during continuation | Absent at endpoint unless independently required by the retained encoder |
| Calibration labels, episode labels and support scans | Normal-only, disjoint as specified | Fitting or diagnostics only | Absent |

For a determined edge let $b=\sigma(g_\psi)$ and $y$ denote its relation label. Fit $-y\log b-(1-y)\log(1-b)$ with derivative $b-y$ in the logit. Use verified instance agreement for identifiable things. Different known classes are negative for **shared semantic region**, even when touching. Same-class stuff labels alone do not certify a physical connection. Where connectivity or instance identity is unresolved, omit the edge from hard supervision. This target is a proxy for physical membership. Report boundary and same-class instance errors separately. The existing [region estimator](train.py#L623) also reads semantic features and inherits prior masks. It cannot be described as geometry-only without replacing those inputs and validating the new estimator.

### H.3 What reference conversion scores can and cannot prove

At entry the full class minimum must reproduce the parent even if the inherited semantic class is wrong. The point identity is the native slot after the existing export mapping. Test the original two views, reference order including ties, point scores after export, precision–recall groups and strict alarms. Separately check that changing raw geometry, paired reflection, available class and neighborhood can alter the appropriate **endpoint** terms before any update. If only the conversion path works, initialization is incomplete. At $t=1$ rerun with conversion-only assets absent. A nonzero transition coefficient at inference or a dependency on a historical score would leave transfer incomplete.

Historical [normal high-score analysis](docs/experiments.md#dependence-of-the-scalar-on-known-categories) and [detection controls](docs/experiments.md#does-better-prediction-rescue-strict-alarms) motivate explicit tail and ranking tests. On normal 201, 198 correctly classified person returns appeared among 204 high-scoring person returns. In the exposed development comparison, context scored 49.6953 AP versus 49.4693 for shared, while the latter had better AUROC and FPR95. These results concern prior models. They establish neither the new likelihood nor the proposed training schedule. The decisive comparison remains the exported full-set ranking against the inherited parent on the same eligible points.

## Appendix I. Failure cases for the reference decision rule

These constructions concern the equations. They estimate no failure frequency on STU. Three questions are distinct. Does the smooth risk track exact episode AP? Does episode AP track full-set AP? Does the learned cost retain the evidence in the original observations?

### I.1 A strict preference for equal full-set scores

Take two known points of different classes with costs $(b_1,b_1+D)$ and $(b_2+D,b_2)$, $D>0$. Give the two singleton withdrawals equal probability. The positive-minus-negative gaps are $D\pm\Delta$ with $\Delta=b_1-b_2$. Write $a=1+\kappa$, $x=\exp(D/\tau)$, $u=\cosh(\Delta/\tau)$ for $\tau,\kappa>0$. One episode has loss $\ell(g)=\kappa/(a+\exp(g/\tau))$. Averaging gives

$$
L=\frac{\kappa(a+xu)}{a^2+2axu+x^2},\qquad
\frac{dL}{du}=\frac{\kappa x(x^2-a^2)}{(a^2+2axu+x^2)^2}.
$$

When $D>\tau\log(1+\kappa)$, the unique optimal difference is zero since $u\ge1$ with equality only there. At equality the loss is constant. Below threshold it decreases with $|\Delta|$. For $D=2,\tau=\kappa=1$, reducing $\Delta$ from 1 to 0 lowers loss from 0.128610 to 0.106507 with both episode APs fixed at one. The common shift is unidentified. Equalizing two normal scores alone need not damage detection. No unknown appears in this example.

### I.2 Loss of observable separation

Here is an independent construction in the one-pair working model, with common permitted conditions and additional semantic features available to the unrestricted branch. Choose $0<h<1/\sqrt2$ above the scale floor. In each of two known classes use the four equally weighted points $(\pm h,\pm h)$ with independent signs. Unknowns lie at $(\pm\sqrt2h,0)$ or $(0,\pm\sqrt2h)$. The statistic $-|AG|$ perfectly separates them. One Gaussian per class with mean zero and covariance $h^2I$ minimizes the expected normal negative log density within this family by moment matching. Every observation has the same squared standardized radius 2 and thus the same log density $-\log(2\pi h^2)-1$.

Use class-specific semantic anchors separated by $D$ in fixed scaled distance units. Map known observations to their own anchors and unknowns to either anchor. This is permitted by an unrestricted semantic path. A linear classifier separates the two anchors perfectly and its cross-entropy approaches zero as its logit margin grows. Take the semantic scale as externally fixed on disjoint normal comparisons with positive spread, and set the residual to zero. The construction is conditional on that scale. It cannot estimate an interquartile span from identical nearest distances.

Every singleton withdrawal has AP one and loss $\ell(D)$, arbitrarily small for large $D/\tau$. At full deployment all scores coincide, so (1) equals prevalence. The collision already occurs in the Gaussian projection. Even strict monotonicity in that scalar cannot recover the lost distinction. This is optimal fit within a restricted family, not a claim that the discrete normal law is Gaussian.

### I.3 Surrogate reversals and positive gradients

With one positive at zero, $\tau=1,\kappa=2$, negatives $(-0.01,-0.02)$ give AP 1 and loss 0.498118. Negatives $(0.1,-10)$ give AP $1/2$ and loss 0.344273. Scaling all scores of a checkpoint by a positive factor preserves exact AP but generally changes (19). This invalidates minimum surrogate loss as a guaranteed selector even within one episode.

Suppress superscripts and set $p=|P|$, $n=|N_0|$, $H_i=R_i+\kappa F_i$, $v_{ji}=h_{ji}(1-h_{ji})$. For $k\in P$, differentiating both its own precision and the other positive precisions yields

$$
\frac{\partial\mathcal L_{\mathrm{rank}}}{\partial s_k}
=\frac{\kappa}{p\tau}\left[
\frac1p\sum_{i\in P\setminus\{k\}}v_{ki}
\left(\frac{F_k}{H_k^2}-\frac{F_i}{H_i^2}\right)
-\frac{R_k}{nH_k^2}\sum_{j\in N_0}v_{jk}
\right].
$$

The first term redistributes positive ranks. For positives $(0,-1)$ and a negative at 10 with $\tau=\kappa=1$, the derivative at zero is approximately $+0.00427023$. Independent score descent lowers that positive. Shared network updates need not follow individual score derivatives.

### I.4 What the bounds leave uncontrolled

**Monotonicity.** For one active class, fix semantic cost and let the residual be $b\tanh(LS)$, $0<b<B_V$. At $S=0$ the derivative of the cost is $-1/J+bL$, positive for large $L$. A translated argument moves this example to any interior support value. A sufficient local restriction is a total derivative of the residual along the support path at most $1/J$, including indirect inputs. A bound on values gives no such derivative bound.

**Units.** Rescale one response in every valid pair by $c>0$ and transform the Gaussian parameters consistently. Physical costs increase by $\log c$ after normalization, while semantic-only costs stay fixed. With a closed residual, candidate costs (physical, semantic-only) of $(0,3)$ and $(2,1)$ yield scores $(0,1)$ and then $(3,1)$ for $\log c=3$. A common reference log density ratio $(S_{ic}-\log q_i)/J_i$ would cancel this Jacobian if both densities transform together. Choosing $q_i$ changes the ranking and requires independent justification. Unit invariance alone does not calibrate absent classes.

**Conflicting supervision.** At a correctly specified interior likelihood optimum the population observation gradient vanishes. Consider a single withdrawal retaining class 1, one pair, unit variances, a free class-1 mean $\mu$ for A, closed residual and independent semantic parameters. Let $A_1\sim N(0,1)$ and $A_2\sim N(m,1)$ independently with $m>0$, and let G be independent standard normal in both classes. This example uses the continuous working law. At $\mu=0$ the cost gap $g$ depends on the A values through their squares. Its derivative is $A_1-A_2$. With fixed semantic costs,

$$
\partial_\mu\mathbb E\ell(g)
=\mathbb E[\ell'(g)(A_1-A_2)]>0.
$$

The derivative is integrable since $\ell'$ is bounded. The first term cancels by symmetry. For each $a>0$, the density of $A_2$ at $a$ exceeds that at $-a$ and $\ell'(g)<0$. The other singleton episode uses no class-1 mean. Hence even symmetric withdrawal can displace the correct mean for any finite observation weight. A frozen physical fit with all shared upstream dependencies fixed isolates this effect as a control.

**Transition.** For class cost vectors $a,b$, $\min_c[(1-t)a_c+tb_c]\ge(1-t)\min a+t\min b$. Equality inside the interval requires a common minimizer. Endpoints $(0,D),(D,0)$ give a midpoint of $D/2$ despite zero endpoint scores, reversing order against a constant $D/4$. Track winner changes and intermediate ranks separately. The entry identity survives.

### I.5 Computable AP limits with grouped ties

Fix the evaluation labels, point identities, base costs and class set. Hold the encoder, measurement law, semantic distances and baseline prior fixed. Let $s_i^0$ here denote the context-free minimum in (16), **not** the inherited conversion score. With $r_i=2B/\max(1,J_i)+B_V$, (15) gives $l_i=s_i^0-r_i\le s_i\le u_i=s_i^0+r_i$. For exported scores apply the same monotone rounding to both endpoints and cover any additional numerical error. Write $C_X(v,t)=\sum_{j\in X}\mathbf1\{v_j\ge t\}$. For each positive define

$$
A_i^- = 1+C_{P\setminus\{i\}}(l,u_i),\quad A_i^+=C_P(u,l_i),\qquad
B_i^- = C_{N_0}(l,u_i),\quad B_i^+=C_{N_0}(u,l_i).
$$

Every point above the largest possible threshold even at its lower endpoint is guaranteed to count. Every point below the smallest threshold even at its upper endpoint is excluded. The positive itself always counts. Precision increases with $A$ and decreases with $B$, hence

$$
\frac1{|P|}\sum_{i\in P}\frac{A_i^-}{A_i^-+B_i^+}
\le \operatorname{AP}\le
\frac1{|P|}\sum_{i\in P}\frac{A_i^+}{A_i^++B_i^-}.
$$

Sort lower and upper endpoints by label and use inclusive binary searches in $O(N\log N)$ time and $O(N)$ space. The bounds coincide with grouped AP at zero radius. They need not be attainable simultaneously. A low upper bound rules out a target only for the fixed paths under study. A high bound establishes no achievable gain. True AP bounds require labeled unknowns. Using them to choose training on protected evaluation data would violate Section 9.3. Bounds on normal withdrawal tasks apply only to those tasks.

## Appendix J. Reproducible mathematical checks

These are constructed arithmetic tests of formulas. They use no STU observations, train no network and supply no estimate of an AP gain.

| Check | Construction | Result |
|---|---|---|
| Grouped prefixes and interpolation | For $1\le n\le8$ recursively append any nonempty pair of counts $(a_g,b_g)$ of positives and negatives with sum at most the remaining size. Discard zero-positive populations. Compare (1), (36) and (38). | 15,504 ordered profiles. The rational prefix identity matched exactly. The interpolation calculation agreed within $2\times10^{-14}$. |
| Fixed-threshold crossings | For $2\le n\le4$, take the first $1\le p<n$ points as positives. Give every point any old and new scores in $\{0,1,2\}$. Compare (40b) exactly with (1), check (40c) and compare the sweep with both threshold conventions. | $\sum_{n=2}^4(n-1)9^n=21{,}222$ paired assignments. All identities and inequalities held. |
| First derivative | Use the logistic example in Section 12.6 with $c_0\in\{-0.6,0,0.5\}$, $c_1\in\{-0.9,0,0.3,0.9\}$ and $\rho\in\{0.00045,0.2,0.65\}$. Also use the unequal mixtures below. | Across 45 comparisons the maximum absolute difference between (24) and the numerical derivative was below $10^{-11}$. |
| Second derivative | Give negatives a standard logistic baseline and positives the same shape shifted by $-3,-1,0,0.25,1,4$. Add independent equiprobable shifts $\pm\lambda$ with $\rho\in\{0.00045,0.1,0.5,0.95\}$. | For the 24 settings (35f) and numerical curvature agreed within $10^{-9}$. |
| Official grouping | Evaluate the rational masses in Section 13.3 as 200 positives and 200 negatives. Duplicate each point of (40a) once to pass the five-positive rule. Use radius 10 m, labels 2 and 1, and the [vendored evaluator](vendor/stu/compute_point_level_ood.py). | Grouped AP divided by 100 agreed with the stated fractions before rounding. |

For (38), on a group with $k$ earlier points and $A$ earlier positives, write the within-group positive fraction as $r$ and the group size as $l$. At fractional rank $x\in(k,k+l]$ the interpolated precision is $r+(A-rk)/x$. Integrate this function and its square directly, setting the ratio term to zero for the first group. This check does not use the prefix telescoping argument.

For the unequal logistic mixtures use triples (mass, correction, location) with unit scale. Positives have $(0.25,-0.8,3),(0.75,0.6,1)$ and negatives have $(0.3,-0.2,-1),(0.5,0.3,0),(0.2,-0.9,2)$. Use the same three prevalences and steps $0,0.5,2$. A component with location $l$ and correction $u$ contributes survival $\sigma(l+\lambda u-t)$ and density equal to survival times one minus survival. Integrate precision times the positive density over $[-55,55]$ and compare the symmetric five-point derivative with spacing $0.0005$ against a separate integral of (24). For the second derivative use $[-54,54]$ and spacing $0.0025$. These are numerical checks at specified arguments. The proofs do not depend on truncating the tails.
