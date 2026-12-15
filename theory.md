# ATGFormer for point-wise semantic out-of-distribution segmentation

*Theory and proposed method · Single-scan LiDAR · Normal-only fitting*

## Abstract

A return on a metal surface may resemble a car door in isolation. The surrounding object can still be unknown. Conversely, an ordinary car misclassified as a truck remains known. We study whether a **shared normal explanation** can resolve such cases. A point queries class-specific modes of physically paired appearance and geometry. A sparse three-dimensional representation and a bird's-eye view supply evidence about the surrounding structure. Each class produces a support mask in native return order. The final score measures how poorly the best available class explains each return.

We derive one operation that yields posterior attention, absolute support, conditional prediction and the cost of changing a hypothesis. A bounded update lets context redistribute mass among normal modes. A second bound limits how far a learned residual can rescue an unsupported observation. We show why single-class withdrawal can reward a closed-set classifier, why good normal prediction need not improve average precision (AP), and which comparisons distinguish genuine support from these shortcuts. The design is a research proposal. Its performance and novelty remain open.

## Design at a glance

**Status after mathematical review.** Equations (2)–(10) specify the observation model. Equations (11)–(15) describe regional diagnostics and bounded context. The readout (16), training loss (19)–(21) and transition (22) remain a **reference candidate with known failure cases**. Appendix I proves why they cannot yet justify the proposed ranking or checkpoint selection. Section 9 records the original training proposal for comparison. Selection remains open. The [current code](train.py#L1575) is the source of the inherited model. The equations describe its proposed successor. The observation model can be studied independently of the unresolved decision rule. Numerical hyperparameters and performance claims require separate measurements.

```mermaid
flowchart TD
    X["One native XYZI scan"] --> I["Point identities and angular slots"]
    I --> H["Outer rays only<br/>3D cells and BEV context"]
    I --> Y["Inner ray pairs<br/>appearance A and geometry G"]
    X --> U["Full scan<br/>two semantic views and point detail"]
    H --> Q["Class queries over visible cells<br/>bounded prior refinement, Eq. 14"]
    T["Stored class and mode bank"] --> Q
    T --> E["Paired measurement likelihood<br/>tanh correlation, Eqs. 8-10"]
    Y --> E
    Q --> J["Verify modes within each class<br/>log support and posterior, Eq. 6"]
    E --> J
    X --> B["Geometry-only edge membership"]
    B --> R["Signed neighbor messages, Eq. 13"]
    J --> R
    J --> V["Shared point and class decoder, Eq. 16"]
    R --> V
    U --> V
    V --> M["One cost per class and original point"]
    M --> O["Minimum over all known classes<br/>one OOD score per return"]
    classDef physical fill:#e0f3ed,stroke:#19745c,color:#153b35
    classDef semantic fill:#fff0d9,stroke:#9d6021,color:#573410
    classDef readout fill:#e9efff,stroke:#385f9d,color:#17335e
    class H,Y,Q,E,J,T physical
    class U,B,R semantic
    class V,M,O readout
```

*Figure 1. Inference with the full bank.* The center has two roles. Its permitted position defines the query, while its observed responses evaluate each predictive distribution. No arrow carries unrestricted semantic features into the blind forecast. The class minimum is taken only after verification. The defining ATG computation is the measured log-mixture in (4)–(9). The ordinary cross-attention in (14) supplies context and cannot replace that computation. All classes have a semantic route even when a physical mode is unavailable.

| Design question | Primary decision | Derivation or alternative |
|---|---|---|
| What is unknown? | True category outside the known set, evaluated by pooled AP | Section 1 and Appendix A |
| Which measurements are complementary? | Separate physical responses, shared permitted conditions, late semantic features | Sections 2–3 and Appendix B |
| What changes at inference? | Mode probabilities and regional query state, never stored normal rows | Section 4 and Appendix C |
| What replaces the dot product? | Masked normalized quadratic evidence with paired residuals | Section 5 and Appendix D |
| Where may observations interact? | Class-local modes, target-excluded context and signed regional messages | Sections 6–7 and Appendix E |
| How does a known set reject? | Minimum independent class cost. Tail probability and a null key are controls | Section 7 and Appendix F |
| What learns to rank? | Same-subset proxy AP plus fixed-unit observation and semantic supervision | Section 8 and Appendix G |
| What survives conversion? | Exact parent path at entry, measured initialization and a finite transition to the new graph | Section 9 and Appendix H |

## 1. Estimand and scope

Let $\mathcal X=(x_i)_{i=1}^N$ be one scan in native order, with $x_i=(\mathbf p_i,I_i)$, position in sensor coordinates and recorded remission. Let $Y_i$ denote the actual category of a return, $\mathcal C$ the known semantic set and

$$
Z_i=\mathbf 1\{Y_i\notin\mathcal C\},\qquad
s_i=f_\theta(\mathcal X,i;T_{\mathcal C})\in\mathbb R.
$$

Larger scores mean stronger rejection. A known-class error incurs a false positive if alarmed. An unknown classified confidently as a car remains positive. A scan supplies only a partial observation of an object. Two different identities can give indistinguishable returns. The union of observed support sets is a model of *explainability*, with no guarantee of recovering semantic membership everywhere.

The primary endpoint is pooled point AP. The [STU evaluator](vendor/stu/compute_point_level_ood.py) and [project protocol](program.md) define eligibility, score units and comparisons. Preserve original point identities, float32 ties, the inclusive 2.5–50 m interval, nonzero labels and the five-positive scan rule. Raw 2 denotes an unknown. All other valid nonzero labels denote inliers. The [normal reader](prepare.py) maps fine labels into the host vocabulary where possible. A known return without a fine label has a known full-set target and an **undetermined** subset target. It cannot supply a negative label for every known class. Never infer its target from the host winner.

### 1.1 What a rank correction buys

Let $P$ and $N_0$ denote the pooled positive and negative indices. For each $i\in P$ let $A_i$ and $B_i$ count positives and negatives, respectively, with scores at least $s_i$. Group ties at their common threshold. Each tied block contributes its recall increment times its precision, hence

$$
\operatorname{AP}=\frac1{|P|}\sum_{i\in P}\frac{A_i}{A_i+B_i}.
\tag{1}
$$

For neighboring ranks occupied by two singleton score groups at $k,k+1$ containing a negative followed by a positive, with $m$ positives above both, swapping them improves AP by $(m+1)/[|P|k(k+1)]$. Only that positive changes precision. This explains why correcting an early inversion can outweigh many late corrections. A common strictly increasing transform preserves the ranking. A scan-specific transform can reverse cross-scan pairs.

For continuous scores let $R(t)$ and $F(t)$ be the positive and negative survival functions. At prevalence $\rho$, precision is $R/(R+\kappa F)$ with $\kappa=(1-\rho)/\rho$. Holding recall fixed, its derivative in $F$ is $-\kappa R/(R+\kappa F)^2$. Improving mean normal fit can leave the relevant tail unchanged. For example, if all positives score 20, reducing most negatives from 1 to 0.9 while moving one in ten thousand from 10 to 100 improves the mean negative score and lowers AP.

### 1.2 What normal data cannot identify

For fixed class-conditional observation densities, likelihood-ratio thresholds maximize recall at each false-positive budget. To see this, take $A=\{q/p>t\}$ for unknown density $q$ and normal density $p$. For any region $B$ with the same normal mass, the integral of $(\mathbf1_A-\mathbf1_B)(q-tp)$ is nonnegative. This proves the claim, with boundary randomization when needed. It motivates $\log q-\log p$ as a population ranking reference. Correlated points and ties still require direct evaluation of (1).

Normal observations alone cannot identify $q$. Two unknown worlds can concentrate mass on opposite sides of a pair of equally plausible normal observations. Their preferred rankings reverse while the training law stays fixed. All rejection objectives below therefore make a transfer assumption. Our hypothesis is that an unsupported physical measurement or an incompatible combination of otherwise plausible measurements survives the transition from withheld known categories to genuinely novel ones.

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
| Geometry $G_i$ | Inner depth responses and independent 3D structure | Supply shape evidence and physical relations |
| Region $H_i$ | Sparse voxel neighborhoods and a height-pooled BEV representation | Refine plausible modes over a larger field of view |
| Semantic feature $S_i^{\mathrm{sem}}$ | Continuous features of the inherited two-view point encoder | Supply category discrimination at verification time |
| Conditions $D_i$ | Allowed center range, direction, ray pattern and visibility | Define which observations were possible |

These are different roles for one scan. BEV and voxels reorganize shared data. They confer no independent sensor information by themselves. If a cell emits one shared score, it forces $n_b^+ n_b^-$ unlike pairs to tie inside that cell. A point query retaining its own observations can separate them even when the context is shared. Keep height-resolved 3D evidence for local shape. Use BEV for horizontal context and retain the point-to-voxel map through every scale.

### 3.2 Separate prediction from unrestricted verification

In the conditional branch, $D_i$ admits the center position. The target is the inner *response* conditional on that position. Withholding $g_{ij}$ also excludes the target neighbor's XYZ, range-dependent offsets, cell membership and any feature computed using them. Withholding $a_{ij}$ excludes the target remission and its derivatives. A visibility mask conditions the task on observing a return. It does not establish independence from occlusion.

A concrete first implementation computes $H_i$ from the outer ray observations only, removing any inner identities before spatial encoding. Sparse local 3D cells retain height. Pooling those visible cells along height yields the context view. A larger field may use fixed angular blocks with a guard band covering every target ray. Remove the whole block before voxelization, share one masked context pass among its targets and use the same assignment at inference. Check exact identity exclusion even at the azimuth seam. Cost grows with the number of context passes. The local construction avoids a separate full backbone invocation per point.

Full-scan semantic features, unrestricted scene features and the center's fine details may enter the final discriminative verification. They cannot condition a claimed blind prediction of a measurement they reveal. Stopping gradients does not remove forward information. Perturb a hidden response while fixing allowed inputs, indices and masks. The predicted distribution must remain unchanged, while its evaluation on the changed target may change. Perturbing a visible response should be able to change the forecast. Training and inference use the same visible sets.

## 4. One operation for support, attention and prediction

Suppress the point, class and condition indices. Let $\pi_m>0$ sum to one within a class. For mode log evidence $e$ define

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

If $e_m=\log p(X\mid m)$ and $v_m=\log p(Y\mid X,m)$, (4) equals $\log p(Y\mid X)$. Omitting $X$ from $v$ requires conditional independence. The value is the log score of the actual target under a predictive mixture. Averaging mode means before evaluating the target can assign a fictitious mean between two legitimate modes. Averaging log scores instead gives a lower bound by Jensen's inequality.

**Proposition 2 (adaptation has a cost).** Write $w'=w(e+v)$. Since $\log(w'_m/w_m)=v_m-\mathcal A_\pi(e,v)$, averaging under $w'$ gives

$$
\mathcal A_\pi(e,v)=\langle w',v\rangle-D_{\mathrm{KL}}(w'\Vert w).
\tag{5}
$$

More generally, substitution gives $\langle q,v\rangle-D_{\mathrm{KL}}(q\Vert w)=\mathcal A_\pi(e,v)-D_{\mathrm{KL}}(q\Vert w')$ for any distribution $q$. Thus $w'$ maximizes fit minus adaptation cost. The dynamic state can change drastically without rewriting the stored normal reference. Adding a second penalty for the same KL counts adaptation twice.

**Why keep a static reference?** The update $t^{l+1}=t^l+\eta(x-t^l)$ leaves squared residual $(1-\eta)^{2L}\|x-t^0\|^2$. A common contraction preserves ranks. Input-dependent contraction can erase exactly those deviations we want to detect. Even minimizing $\|x-t\|^2+\lambda\|t-t^0\|^2$ gives just $\lambda\|x-t^0\|^2/(1+\lambda)$ for common $\lambda$. Our bank is learned across normal scans and read-only during inference. The posterior is temporary and discarded after the scan.

### 4.1 Joint and directional explanations

Use $e_A,e_G$ for marginal mode log densities and $k$ for the within-mode log density ratio $\log[p(A,G\mid m)/(p(A\mid m)p(G\mid m))]$. Then

$$
S_A=F_\pi(e_A),\quad S_G=F_\pi(e_G),\quad
S_{AG}=F_\pi(e_A+e_G+k).
\tag{6}
$$

The two conditional log scores are $S_{AG}-S_A$ and $S_{AG}-S_G$. Their sum counts the same compatibility twice. In particular,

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

A useful caution follows from (7). Choosing the product of normal marginals as the only reference density yields only the compatibility ratio. A pair can be consistent and individually unsupported. Conversely a learned null logit $b$ gives acceptance $\sigma(S_{AG}-b)$, but a freely moving $b$ cannot identify true OOD odds. The proposed readout retains absolute support and avoids an unconstrained null model.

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

At zero initialization $k=0$ and $\partial k/\partial\alpha_j=(1-\epsilon_r)u_jv_j$. A mode's log-likelihood gradient additionally carries its posterior responsibility. This gives the gate a learning signal from genuine residual co-variation. A free bilinear bonus without the quadratic and determinant corrections need not be a normalized density.

For $r=0.8$, $(u,v)=(2,2)$ and $(2,-2)$ have identical independent scores. Their joint log scores differ by $8r/(1-r^2)=17.78$ nats. This is an illustrative identity, not a measured detection gain. Correlation can reflect acquisition physics or the shared center in (2). A class-independent correlation control and matched range, visibility and surface conditions test whether category-specific knowledge helps.

The first model uses independent ray pairs **conditional on a mode**. Shared centers and surfaces challenge this approximation. For complete vectors a richer alternative uses the whitened cross-covariance $U\operatorname{diag}(r)V^\top$ with orthonormal columns. Singular values below one ensure positive definiteness by the Schur complement. Apply (9) to $U^\top u,V^\top v$ and leave orthogonal complements marginal. With missing dimensions the observed covariance submatrix must be marginalized first. Dropping arbitrary projected channels is generally wrong. More modes can also absorb dependence, so compare at fixed total capacity.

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

Multiply the **whole** feature tuple by its visibility bit, including the constant. This yields a batched product with template coefficients shared across returns. Conditioning the coefficients arbitrarily on each point would break this factorization. The first design conditions the mode weights on $D,H$ and keeps the stored measurement coefficients shared. Validate cancellation near the mean against direct residual evaluation before adopting a fast path.

## 6. Region and class reasoning

### 6.1 Why class and local mode have different scopes

Let $d_{ic}$ be a point's cost for class $c$ and $b_i\geq0$ fixed region weights. The extra cost of one common explanation is

$$
\Delta_R=\min_c\sum_{i\in R}b_i d_{ic}
-\sum_{i\in R}b_i\min_c d_{ic}
=\min_c\sum_{i\in R}b_i(d_{ic}-\min_k d_{ik})\geq0.
\tag{11}
$$

For positive weights equality holds exactly when the sets of best classes share a member. Each point can use a different local mode within that class. A wheel and door may share vehicle identity without sharing a surface template. A physically connected unknown assembled from familiar parts may have high individual support and positive $\Delta_R$. A car next to a road can yield the same numbers. Membership must have its own evidence.

Replacing the minimum by $F_\pi$ on negative costs gives a point-specific calculation. For neighbor class evidence $n$ excluding $i$ and center class evidence $e_i$, the cost of adding $i$ relative to its context-free support is

$$
C_i^R=F_\pi(e_i)-\mathcal A_\pi(n,e_i).
\tag{12}
$$

This is zero for uninformative neighbors and positive for conflict. Assigning (11) uniformly to every point would spread the alarm over the background. Equation (12) measures the center's contribution and can be negative. It still cannot tell which side of a physical boundary is unknown.

### 6.2 A physical relation and a signed message

Estimate $b_{ij}\in[0,1]$ from relative 3D position, ray separation, visibility and surface continuity before looking at class agreement. A neighbor sharing the tested structure has conditional likelihood ratio $\exp(e_{jc})$ against background. A nonmember has ratio one. Marginalizing a Bernoulli membership gives

$$
m_{ijc}=\log(1-b_{ij}+b_{ij}\exp e_{jc}).
\tag{13}
$$

It vanishes for $b=0$ or $e=0$ and equals $e$ for $b=1$. When $e<0$, $\partial m/\partial b=(\exp e-1)/(1-b+b\exp e)<0$. Unrestricted training can suppress a contradiction by cutting the edge. Fit the relation with determined normal boundaries and same-region pairs, exclude ambiguous supervision, and block rejection gradients into this predictor in the first comparison. Check boundary retention separately from mean pair error. A same-category label alone cannot establish same-instance membership.

Equation (13) is a likelihood ratio only for the stated conditional mixture. Reusing the same geometry to choose an edge and to score it can violate that interpretation. In the discriminative region path it is a signed message. Use normalized nonnegative attention over visible neighbors to limit duplicate density effects. Empty neighborhoods return the baseline. For a strict center-excluded forecast, use only permitted geometry and neighbor states with no direct or multihop path back from the hidden response. A cached full-scan neighbor feature is insufficient.

## 7. One deployable score

This section specifies a minimal candidate. Equations (7), (11) and (12) are diagnostics or alternative decompositions. They are not three extra alarms to add to the result.

### 7.1 A repeated block with a fixed reference

For every point and class, let $\pi^0_{icm}$ be positive normalized mode weights estimated from normal observations conditional on allowed acquisition conditions. The learned template identities and their coefficients are fixed during a scan. Each refinement layer reads a class embedding, its mode keys, the point's allowed condition embedding and the visible region tokens. Use scaled dot-product cross-attention over the local occupied 3D cells and their BEV summaries, with separate positional projections and visibility masks. Index queries by $(i,c)$ using a shared class projection plus the local condition embedding. Reuse projected cell keys and values. An empty context sets both the attended vector and the entire offset to zero so the prior stays unchanged. The hidden query is carried between layers. Each layer can read out a scene-conditioned mode offset relative to the original prior. Only $h^l$ recurs. Intermediate mode probabilities never feed the next query and can be omitted.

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

The following concrete energy keeps a direct semantic and point path. Let $d^S_{ic}$ be the distance of the inherited continuous semantic feature to the nearest enrolled class reference in inherited standardized coordinates. Use finite normal-only scale factors fixed across subsets. Let $J_i$ count visible response pairs. Define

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

## 8. Normal-only learning for a pooled ranking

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

For a fine-labeled held-out point $i$ with $y_i\notin\mathcal K$ and an actual known point $j$ with $y_j\in\mathcal K$, define the inflation on deletion $g_j=s_j(\mathcal K)-s_j(\mathcal C)\geq0$. Then

$$
s_i(\mathcal K)-s_j(\mathcal K)
= [s_i(\mathcal C)-s_j(\mathcal C)] + g_i-g_j.
\tag{18}
$$

A proxy win can come entirely from the gap $g_i$. For a hard known negative $j$ whose full-set winner survives, lowering that winning cost with other costs fixed lowers both scores. This is a concrete path from proxy training to fewer real false positives. Report both score and gap distributions by semantic correctness. Do not explicitly rank withheld normal $i$ high with its correct template present.

A useful matched diagnostic uses full-set negatives drawn from disjoint scans and omitted-class positives. Define $s_j^-=s_j(\mathcal C)$ and $s_i^+=s_i(\mathcal K)$. It directly probes high normal scores including known-only labels, but is easier than the same-bank task by $g_j$. Treat it as a diagnostic, since unequal bank size is a confound. The primary surrogate uses the **same bank** for both sides.

**A falsifiable ranking test.** Within one bank intervention, partition positive–negative pairs by whether $g_i-g_j$ overcomes a nonpositive full-set margin. These reversals isolate wins created by deletion. For example, a withheld point with costs $(0,9,10)$ and a retained point with costs $(8,1,6)$ have full scores 0 and 1. Removing class one changes them to 9 and 1. Perfect proxy ordering of this pair is compatible with no change at all to the deployed scorer. The example also shows why forcing the first point above the second in the full set would be a labeling error. Both are known there. Report reversal counts alongside episode AP. They are diagnostic, not a substitute for pooled AP.

### 8.3 Episodic objective

Fit only on real normal observations. Draw a proper subset $\mathcal K$ of represented categories and query scans independent of the enrollment identities. Pool across scans for the same bank. Let $\mathcal E$ contain classes with valid physical enrollment and eligible fine queries in the current orientation. Require $\varnothing\ne\mathcal K\subsetneq\mathcal E$. Restrict both sides of the episode to $y_i\in\mathcal E$ before assigning labels. Missing enrollment never creates a positive. The proxy label $z_i^{\mathcal K}=\mathbf1\{y_i\notin\mathcal K\}$ is defined only for reliable fine labels. Keep both correctly and incorrectly classified known negatives. Exclude tasks with no positive or no negative from the ranking risk and report their frequency. Vary which class costs can win at matched subset sizes. Keep the underlying reference bank fixed for this intervention.

For proxy positive $i$ and $h_{ji}=\sigma((s_j-s_i)/\tau)$, define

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

For a named normal class use its own modes to forecast the true paired observations. A blind directional loss may use (4) in either direction with the corresponding conditional density from (6). Use one normalized joint target as the primary physical loss and report the directions as diagnostics. The proposed risk is

$$
\boxed{\mathcal L =
\mathbb E_{\mathcal K}\mathcal L_{\mathrm{rank}}
+\lambda_{\mathrm{obs}}\mathbb E[-S_{i,y_i}/J_i]
+\lambda_{\mathrm{sem}}\mathbb E[-\log p_\theta(y_i\mid\mathcal X,i)].}
\tag{21}
$$

The physical term uses only $J_i>0$ with valid class enrollment. Semantic cross-entropy supervises the inherited semantic path on mapped labels. The two terms have separate valid masks and denominators. All known points remain negatives for full-set reporting. Class-less inliers can provide unconditional measurement diagnostics without inventing class targets. The separately fitted relation predictor is fixed for (21). Section 9 fixes the formation of modes, masks, episode roles and optimizer stages. Widths, depth, scale floors, subset sizes, learning rates, loss weights and iteration budgets are prospective numerical settings.

For one class $\partial S_{ic}/\partial e_{icm}=w_{icm}$ and the derivative with respect to the mode-prior logits is $w_{icm}-\pi_{icm}$. Thus a measured observation teaches which hypotheses explain more than their prior share. At a unique minimum, $\partial s_i/\partial d_{ic}=\mathbf1\{c=c_1\}$. Ranking a known point down can otherwise reinforce a wrong winner. The true-class observation target and separate semantic target retain an independent gradient. Balanced exposure cannot substitute for actual coverage. Modes with negligible posterior mass may remain inactive.

The status of each term matters. Normal likelihood identifies a predictive model in fixed units under its assumptions. Semantic loss identifies known-label probabilities on the normal training support. Subset ranking supplies a smooth training signal that can disagree even with the exact ordering of episode AP values (Appendix I). None identifies the actual unknown distribution. No gradient may use real validation anomalies, hidden test outcomes, or the predictions of a separate anomaly teacher.

## 9. Initialization, falsification and measurement

### 9.1 Strong initialization and transfer

The [active implementation](train.py#L1575) already maps native returns to a scalar. Its [reference keys](train.py#L1381) include distinct appearance, geometry and joint banks, learned projections and local codes. The parent also depends on the host, two views, ordered neighbor identities, calibration, spatial processing and tie behavior. Retain the semantic weights and both views. Use recoverable measured normal rows and their labels for enrollment. Initialize new mode parameters from held-apart real normal measurements associated with those rows, with independent scales and zero correlation. A historical row without a verified observation identity cannot serve as a labeled physical pair.

A Gaussian log mixture cannot generally reproduce an ordered fourth-neighbor radius. Changing a nonwinning row can move the mixture with the fourth distance fixed. Zero gates preserve a path they actually wrap. They do not turn (16) into the inherited decoder.

For a future conversion, first express the complete accepted parent inside the candidate's own point graph. Compare native slot order, both views, four ordered reference identities, intermediate evidence, exported float32 scores, ties and alarm identities with the parent before updates. At conversion, an exact common scalar $s_i^0$ can be lifted to class costs $d^{\mathrm{init}}_{ic}=s_i^0+(a_{ic}-\min_k a_{ik})$ for finite inherited semantic costs $a$. The full-set minimum recovers $s_i^0$ in real arithmetic. Subtract before adding, check the export, and recognize that this algebra gives no physical verification capability. Test that capability separately.

**Status of the recipe.** Strong initialization, real normal references, zero initial correlation, controlled interaction, and verification through the candidate graph remain design commitments. Joint optimization of the three losses is under review. Specific medoid seeds, missing-class fallback, continuation schedule and tie-breaking for normal-only selection below are proposed implementation details. They have not been tested. These details make one possible training run unambiguous without changing the deployed equations or the existing experimental protocol.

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
2. **Class and mode seeds.** For each represented class choose up to the declared $M_c$ observed medoids in standardized inherited appearance and geometry coordinates. Begin with the row nearest the class centroid. Add the row farthest from its nearest chosen row, breaking ties by frame and native slot. Stop on zero remaining distance. Assign each enrollment row to its nearest medoid. A mode stores paired responses of the same assigned observations, never two independently sorted lists. Initialize $e_c$ and $t_{cm}$ from the corresponding pooled class and mode features. Fit any width-changing projection on enrollment features only. See Appendix H for the exact moment estimator.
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

*Figure 2. Parameter transfer and data boundaries.* The endpoint check before optimization and the endpoint after training share the same graph. The evaluation node has no feedback edge.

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

## 10. Conclusion

The minimal proposal uses one stored class–mode bank, point-indexed queries, a bounded regional update and a shared verification operation. Local modes explain paired measurements. Class identity links different parts. A point-level minimum turns independent class costs into a set rejection score. The critical empirical question is whether the learned support of the strongest surviving explanation separates genuine unknowns from high-scoring known returns when **every** known class is available. Equation (17) explains why a successful withdrawal exercise alone cannot answer it.

---

# Mathematical development and design alternatives

Sections 1–9 specify one model. The appendices derive the intermediate constructions that motivate it, including those superseded by a simpler computation. No auxiliary score below is silently added to (16).

## Appendix A. From the semantic set to the ranking objective

**Membership and support.** Let $\mathcal S_c$ be an acceptance region in observation space. De Morgan's law gives
$\{x\notin\bigcup_c\mathcal S_c\}=\bigcap_c\{x\notin\mathcal S_c\}$. Consequently $\max_c u_c(x)$ is a continuous implementation of an existential acceptance test at any common threshold on the supports $u_c$. This logical statement alone supplies neither the supports nor an AP-optimal scale. A Gaussian has positive density everywhere. Its operational acceptance region needs a threshold or a continuous cost. An unseen category may overlap all observable properties of a known one.

Write $p=\sum_c p_c p(x\mid c)$ with positive class masses $p_c$. On a region dominated by class $c$, $-\log p(x)\simeq-\log p(x\mid c)-\log p_c$. A rare class pays for its frequency. Even after removing $p_c$, two one-dimensional Gaussian modes of scales 1 and 10 differ by $\log 10$ in negative log density at their own centers. This motivates testing conditional calibration. Removing frequency or scale does not generally optimize precision.

**Why the classifier is incomplete.** Bayes' rule gives

$$
\log p(x\mid c)=\log P(c\mid x,\mathrm{ID})-\log p_c+\log p(x\mid\mathrm{ID}).
$$

The last term is shared across classes. Multiplying all class likelihoods by the same positive factor at a particular point leaves its posterior unchanged. For independent binary masks, conditional binary cross-entropy has derivative $(m-\eta)/(m(1-m))$ with $\eta=P(Y=c\mid X=x,\mathrm{ID})$. Its interior optimum is $m=\eta$ with the endpoint limits for deterministic labels. Mutually exclusive exhaustive normal labels therefore still produce masks summing to one at population optimum. Classification alone leaves the common offset and out-of-support behavior undetermined.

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

**Alternatives considered.** Pure remission has a clean measurement boundary but weak category supervision. Two projections of one full host stream may be useful readers but cannot recreate discarded input information. A semantic BEV branch and XYZ voxel branch differ in spatial bias yet overlap in raw information. Pure outer-context prediction confuses unusual placement with novel identity. The selected construction separates observable appearance in (2) from unrestricted semantic appearance in (16). It keeps the pretrained point encoder and uses voxel and BEV tokens for visible context. It does not require four large encoders.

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

*Figure 3. Two factorizations of one joint score.* Each direction adds the corresponding visible log marginal to its conditional log score. Either path gives (6). Summing the two paths would count the observation twice. For three or more independent sources the analogous ratio is $\sum_m\prod_l p(m\mid X_l)/\pi_m^{L-1}$ by repeated substitution. With overlapping sources, use $\sum_l\log p(X_l\mid X_{<l},m)$ or separate them from the likelihood. Repeatedly reusing the same measurement is equivalent to tempering its likelihood by the number of reads.

**Gate derivatives.** For $y=x+\tanh(\alpha)F_\theta(x)$, the gate derivative of a loss is $(1-\tanh^2\alpha)\langle\nabla_y\mathcal L,F_\theta(x)\rangle$. The branch gradient is $\tanh(\alpha)J_F^\top\nabla_y\mathcal L$. Only the gate can move on the first step at zero, and only with a nonzero aligned candidate. A nonnegative reliability $\sigma(g(D))$ may scale a message. A signed residual and a probability of reliability have different meanings. Equation (9) instead parameterizes a signed correlation, and (14) limits prior movement. These uses do not require a separate gate on all nine ordered A/T/G edges. Full nine-way attention and early A–G updates would open target leakage paths in the blind predictors.


## Appendix D. Evidence projections and efficient evaluation

An inner product depends on both norms and angle. Cosine discards both norms. With $k=(1,0)$ the points $(1,0),(1,5),(10,0)$ have dot products $1,1,10$ and distances $0,5,9$. For fixed isotropic variance,

$$
-\frac{\|q-k_m\|^2}{2\sigma^2}
=\frac{q^\top k_m}{\sigma^2}-\frac{\|k_m\^2}{2\sigma^2}-\frac{\|q\^2}{2\sigma^2}.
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

Moving the outer sum inside the product lets each point choose a different identity. For only one point the triple $(c,u,m)$ can be flattened into one index. Sharing across points is the reason for the hierarchy. Nearby returns are correlated. The primary decoder uses (13) as a feature instead of interpreting this product as an exact scene likelihood.

For fixed costs let $F(R)=\min_c\sum_{j\in R}d_{jc}$. Removing center $i$ gives $F(R)-F(R\setminus\{i\})-\min_c d_{ic}\geq0$ by superadditivity of the minimum over summed costs. With other costs fixed, replace $F$ by $-\tau\log\sum_c p_c\exp(-\sum_{j\in R}d_{jc}/\tau)$. The corresponding excess is

$$
-\tau\log\sum_c w_{-i,c}
\exp[-(d_{ic}-\min_k d_{ik})/\tau]\geq0,
\qquad
w_{-i,c}\propto p_c\exp(-\sum_{j\ne i}d_{jc}/\tau).
$$

Each exponential is at most one. Even an uninformative neighborhood can give a positive excess. Subtracting the same quantity with $w_{-i}=p$ gives (12) in cost units at $\tau=1$. With three costs $(0,5)$ and one $(6,0)$, the latter point contributes 6 and the others zero under the hard formula. This can describe a legitimate boundary. Multiple conflicting points can also mask each other's deletion effect.

For membership, let $b$ be the conditional probability of sharing a structure **before** observing the tested response. Marginalizing the two cases gives (13). Its evidence derivative is $b\exp(e)/(1-b+b\exp(e))$, the updated membership under that model. A low probability of sharing attenuates strong negative evidence. If a softmax uses weights $b_j\exp(a_j)/\sum_k b_k\exp(a_k)$, shrinking all memberships by the same small constant changes nothing. An optional empty key of mass $\exp(a_\varnothing)$ in the denominator restores the option of reading nothing. The selected signed-message rule already maps every disconnected edge to zero.

**Query economy.** An all-scene query for a class averages multiple instances. Use $W_Ce_c+W_DD_i$ to index that class near a point, position the keys by relative voxel or BEV coordinates, and share keys over repeated neighborhoods. The basis for an explicit low-rank region–mode alternative is $W_Tt+W_Rh+W_o[(W_tt)\odot(W_rh)]$. Bilinearity permits reuse of two projected factors. The primary design uses the inner product in (14) to avoid materializing every combination. With $10^5$ points, 256 modes and 128 channels, a single dense float32 state costs 13,107,200,000 bytes. This is a shape calculation, not a measured peak.

## Appendix F. Reference hypotheses, tails and semantic support

With prior odds $\lambda$ for a reference law $q$, let $e_m=\log p(x\mid m)-\log q(x)$ and $B=\exp F_\pi(e)$. The unnormalized masses are $\lambda$ and $\pi_m\exp(e_m)$. Normalization yields

$$
a_\varnothing=\frac{\lambda}{\lambda+B},\qquad
a_m=\frac B{\lambda+B}w_m(e),\qquad
o=\frac B{\lambda+B}\sum_m w_m(e)V_m
$$

for a zero null value. A logit $b=\log q+\log\lambda$ thus gives rejection score $b-\log p_{\mathrm{ID}}$. If $q=p_{\mathrm{ID}}$ then $B=1$ everywhere on normal support. If $q=p_Ap_G$ then $\log B$ reduces to (7)'s two compatibility terms. Neither choice supplies the missing unknown law. The mask decision in (16) avoids inventing a learned unknown prototype.

**A conditional reference construction.** Under a continuous true conditional normal score distribution, $U=P(R(X')\geq R(X)\mid D,X)$ for a conditionally independent normal draw is uniform given $D$ by the probability integral transform. Then $P(-\log U>t\mid D)=e^{-t}$ for $t\geq0$. With atoms the inclusive tail is super-uniform. Use $(1+\#\{R_j\geq R_i\})/(n+1)$ only for exchangeable held-apart calibration and test scores, with the scoring rule fixed. Pointwise exchangeability is questionable within correlated drives. Estimated condition bins give no exact guarantee at each value of $D$.

For $0<\beta<1$, $q_\beta=(1-\beta)U^{-\beta}p$ integrates to one under continuous uniform tails since $\int_0^1u^{-\beta}du=1/(1-\beta)$. Its log ratio is $\log(1-\beta)-\beta\log U$. It reorders no points relative to $-\log U$ at fixed $\beta$ and assigns no mass beyond the support of $p$. With discrete scores the stated constant need not normalize it. A mixture $q=\sum_k\omega_k q_k$ gives $\log(q/p)=\operatorname{LSE}_k(\log\omega_k+\log(q_k/p))$ for normalized components. The mixture weights encode assumptions about unknown mechanisms.

**Compact support.** Minimizing $Q(A)$ subject to $P_c(A)\geq1-\alpha$ accepts the largest $p(x\mid c)/q(x)$ first by the exchange argument of Section 1.2. Uniform reference measure recovers minimum volume in fixed coordinates. A mixture of other known categories gives a discriminative control. All known densities may be tiny at a point with a high one-versus-rest ratio. For $K$ independently erroneous acceptors of equal false-acceptance probability $\epsilon$, a union accepts an unknown with probability $1-(1-\epsilon)^K$. Independence is illustrative. An overly broad normal class can hide many unknowns. Evaluate which class rescues each unknown.

## Appendix G. Training alternatives and what they measure

### G.1 From correspondence to ranking

For matched pairs sampled from $p(A,G\mid c,D)$ and independent replacements sampled from $p(A\mid c,D)p(G\mid c,D)$ with balanced draws, optimal binary log odds equal the log ratio of these laws by Bayes' rule. With unequal sampling odds subtract the sampling log odds. Replacements are controls for relationships. Some are plausible normal combinations. Treating them as semantic unknowns would change the target. Matching by category, range, identity separation and observation quality matters.

A true-class support loss uses $-\log\sum_{m\in c}p(m\mid x)$ for globally normalized modes. A class contrast loss with larger-is-better logits $F$ is $\log[1+\sum_{k\ne y}\exp((F_k-F_y)/\tau)]$, exactly softmax cross-entropy at temperature $\tau$. Both constrain relative identity. The selected semantic term uses the actual inherited host probabilities and the physical term fixes a distinct, measurable target. For squared prediction error, $\mathbb E\|Y-f(X)\|^2$ decomposes into conditional variance plus $\mathbb E\|\mathbb E[Y\mid X]-f(X)\|^2$. Two equally likely outcomes $\pm4$ give mean zero. Their errors are 16 while a never-observed zero incurs no error. This motivates distributing likelihood over modes.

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

The smooth alternative to the class minimum is $-\tau\log[|\mathcal K|^{-1}\sum_c\exp(-d_{ic}/\tau)]$. It lies between the minimum and that minimum plus $\tau\log|\mathcal K|$, and its gradient is softmax over negative costs. At finite temperature adding a poor competitor can raise the cost. This breaks set monotonicity and (17), so the primary model keeps the hard minimum and resolves exact optimization ties by a fixed class order. Evaluation keeps all score ties.


## Appendix H. Initialization details and implementation boundaries

### H.1 Measured mode parameters

For one class in an enrollment fold, assign original rows to medoid $m$ as in Section 9.1. Let $a_i$ here denote the inclusion weight, $v_{ij}$ the valid-pair bit and $y_{ij}$ either response in (2). Use the same assigned identities for A and G. Define $N_m=\sum_{i\in m}a_i$ and $W_{mj}=\sum_{i\in m}a_iv_{ij}$. For $W_{mj}>0$ initialize

$$
\mu_{mj}=\frac{\sum_{i\in m}a_iv_{ij}y_{ij}}{W_{mj}},\qquad
\sigma_{mj}^2=\max\left(s_{\min,j}^2,
\frac{\sum_{i\in m}a_iv_{ij}(y_{ij}-\mu_{mj})^2}{W_{mj}}\right).
$$

These are descriptive enrollment seeds. For the hard-assignment, independent Gaussian part of the per-point risk in (21), restrict to $J_i>0$ and replace $a_i$ throughout the moment sums by $a_i/J_i$. Differentiating the weighted quadratic yields these revised means and variances. Two rows with values 0 and 1, equal inclusion weights and counts 1 and 2 give means $1/2$ and $1/3$ respectively. Neither hard assignment solves the general soft mixture fit.

Use class-pooled moments for an unobserved mode coordinate. If the class also lacks that coordinate, use the **same** reference marginal for all modes of that class, with zero correlation there, and disclose the unsupported coordinate. If no enrollment class supports a coordinate, drop it globally from scoring and from $J_i$. Reject an empty mode. Initialize $\pi^0_m=N_m/\sum_jN_j$ within class. A centered condition projection $\pi^0(D)=\operatorname{softmax}(\log\pi^0+W_D' D)$ with $W_D'=0$ at entry can learn range and visibility effects. Keep the class weight outside this normalization.

Parameterize $\sigma^2=s_{\min}^2+\operatorname{softplus}(b)$ with $b$ set by inverse softplus on the initial excess above the floor, using a declared positive numerical minimum for zero excess. Set all correlation logits to zero. Use nonconstant class and mode features for new query projections. A concrete seed is the enrollment principal subspace with deterministic sign convention, preserving raw paired identities. Additional residual projections can be trainable from the beginning. Initializing a new small map does not replace the pretrained parent or the measured bank. Test its gate derivative using actual assigned normal observations before fitting.

### H.2 Parameter and data flow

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

### H.3 What the scores can and cannot prove

At entry the full class minimum must reproduce the parent even if the inherited semantic class is wrong. The point identity is the native slot after the existing export mapping. Test the original two views, reference order including ties, point scores after export, precision–recall groups and strict alarms. Separately check that changing raw geometry, paired reflection, available class and neighborhood can alter the appropriate **endpoint** terms before any update. If only the conversion path works, initialization is incomplete. At $t=1$ rerun with conversion-only assets absent. A nonzero transition coefficient at inference or a dependency on a historical score would leave transfer incomplete.

Historical [normal high-score analysis](docs/experiments.md#dependence-of-the-scalar-on-known-categories) and [detection controls](docs/experiments.md#does-better-prediction-rescue-strict-alarms) motivate explicit tail and ranking tests. On normal 201, 198 correctly classified person returns appeared among 204 high-scoring person returns. In the exposed development comparison, context scored 49.6953 AP versus 49.4693 for shared, while the latter had better AUROC and FPR95. These results concern prior models. They establish neither the new likelihood nor the proposed training schedule. The decisive comparison remains the exported full-set ranking against the inherited parent on the same eligible points.

## Appendix I. Failure cases for the proposed decision rule

These constructions concern the equations. They estimate no failure frequency on STU. Three questions are distinct. Does the smooth risk track exact episode AP? Does episode AP track full-set AP? Does the learned cost retain the evidence in the original observations?

### I.1 A strict preference for equal full-set scores

Take two known points of different classes with costs $(b_1,b_1+D)$ and $(b_2+D,b_2)$, $D>0$. Give the two singleton withdrawals equal probability. The positive-minus-negative gaps are $D\pm\Delta$ with $\Delta=b_1-b_2$. Write $a=1+\kappa$, $x=\exp(D/\tau)$, $u=\cosh(\Delta/\tau)$ for $\tau,\kappa>0$. One episode has loss $\ell(g)=\kappa/(a+\exp(g/\tau))$. Averaging gives

$$
L=\frac{\kappa(a+xu)}{a^2+2axu+x^2},\qquad
\frac{dL}{du}=\frac{\kappa x(x^2-a^2)}{(a^2+2axu+x^2)^2}.
$$

When $D>\tau\log(1+\kappa)$, the unique optimal difference is zero since $u\ge1$ with equality only there. At equality the loss is constant. Below threshold it decreases with $|\Delta|$. For $D=2,\tau=\kappa=1$, reducing $\Delta$ from 1 to 0 lowers loss from 0.128610 to 0.106507 with both episode APs fixed at one. The common shift is unidentified. Equalizing two normal scores alone need not damage detection. No unknown appears in this example.

### I.2 Loss of observable separation

Here is an independent construction in the one-pair working model. Choose $0<h<1/\sqrt2$ above the scale floor. In each of two known classes use the four equally weighted points $(\pm h,\pm h)$ with independent signs. Unknowns lie at $(\pm\sqrt2h,0)$ or $(0,\pm\sqrt2h)$. The statistic $-|AG|$ perfectly separates them. One Gaussian per class with mean zero and covariance $h^2I$ minimizes the expected normal negative log density within this family by moment matching. Every observation has the same squared standardized radius 2 and thus the same log density $-\log(2\pi h^2)-1$.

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
