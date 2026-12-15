# ATGFormer for point-wise semantic out-of-distribution segmentation

*Theory and proposed method · Single-scan LiDAR · Normal-only fitting*

## Abstract

A return on a metal surface may resemble a car door in isolation. The surrounding object can still be unknown. Conversely, an ordinary car misclassified as a truck remains known. We study whether a **shared normal explanation** can resolve such cases. A point queries class-specific modes of physically paired appearance and geometry. A sparse three-dimensional representation and a bird's-eye view supply evidence about the surrounding structure. Each class produces a support mask in native return order. The final score measures how poorly the best available class explains each return.

We derive one operation that yields posterior attention, absolute support, conditional prediction and the cost of changing a hypothesis. A bounded update lets context redistribute mass among normal modes. A second bound limits how far a learned residual can rescue an unsupported observation. We show why single-class withdrawal can reward a closed-set classifier, why good normal prediction need not improve average precision (AP), and which comparisons distinguish genuine support from these shortcuts. The design is a research proposal. Its performance and novelty remain open.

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

For distinct neighboring ranks $k,k+1$ containing a negative followed by a positive, with $m$ positives above both, swapping them improves AP by $(m+1)/[|P|k(k+1)]$. Only that positive changes precision. This explains why correcting an early inversion can outweigh many late corrections. A common strictly increasing transform preserves the ranking. A scan-specific transform can reverse cross-scan pairs.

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

For every point and class, let $\pi^0_{icm}$ be positive normalized mode weights estimated from normal observations conditional on allowed acquisition conditions. The learned template identities and their coefficients are fixed during a scan. Each refinement layer reads a class embedding, its mode keys, the point's allowed condition embedding and the visible region tokens. Use scaled dot-product cross-attention over the local occupied 3D cells and their BEV summaries, with separate positional projections and visibility masks. Index queries by $(i,c)$ using a shared class projection plus the local condition embedding. Reuse projected cell keys and values. An empty context supplies a zero message. Only a scene-conditioned **mode offset** is carried between layers in the predictive path.

For concreteness, let $U_i$ contain the visible projected region tokens and $t_{cm}$ the stored modes. For each class set $q^0_{ic}=W_C e_c+W_DD_i$ and $h^0_{ic}=q^0_{ic}$. One possible tied refinement is

$$
\begin{aligned}
a^l_{ic}&=\operatorname{Attn}(h^l_{ic},K(U_i),V(U_i)),\\
h^{l+1}_{ic}&=q^0_{ic}+\tanh(\gamma_l)\odot
\operatorname{FFN}([h^l_{ic},a^l_{ic},q^0_{ic}]),\\
\delta^{l+1}_{icm}&=B\tanh(\eta_l)
\tanh\left(\langle W_h h^{l+1}_{ic}, W_t t_{cm}\rangle/\sqrt d\right),\\
\pi^{l+1}_{ic}&=\operatorname{softmax}_m(\log\pi^0_{ic}+\delta^{l+1}_{ic}).
\end{aligned}
\tag{14}
$$

Use one zero-initialized outer gate per new path and a nonzero candidate behind it. For (14) initialize $\eta$ at zero and allow the hidden refinement to operate. A zero outer gate delays gradients into its contents. Zeroing the candidate simultaneously can leave the path dead. States at later layers replace the offset estimate against $\pi^0$. Repeatedly adding the same measurement would turn $p(x\mid m)$ into $p(x\mid m)^L$ and spuriously sharpen decisions. Conditional predictions use the final $\pi^L$ before either withheld response is read. Dynamic posteriors from (3)–(6) may then enter unrestricted verification.

**Proposition 3 (bounded prior influence).** If $|\delta_m|\leq B$, then $\exp(-2B)\leq\pi^L_m/\pi^0_m\leq\exp(2B)$ by bounding the numerator and its normalizer. Summing against any nonnegative fixed likelihood and taking logs gives

$$
|F_{\pi^L}(e)-F_{\pi^0}(e)|\leq 2B.
\tag{15}
$$

This bound is independent of depth. A class with one mode gets no benefit from prior redistribution. A mode with zero prior cannot be recovered by this update. The bound covers only the specified prior path.

### 7.2 From physical likelihood to class masks

First compute $S_{ic}=F_{\pi^L_{ic}}(e^A_{ic}+e^G_{ic}+k_{ic})$. A common class offset in neighbor messages would disappear in the within-class softmax. To preserve class-level conflict, apply (13) **after** local mode marginalization. For the unrestricted branch let $e_{jc}=S_{jc}-\operatorname{LSE}_k(\log p_k+S_{jk})$ for a fixed positive reference class prior $p$. Form $n_{ic}=\sum_{j\ne i}\omega_{ij}m_{ijc}$ once from the immutable local scores. The nonnegative weights sum to one over present neighbors and use geometry only. This avoids repeated feedback from the center. Treat $n$ as contextual information. Test (12) separately with target-excluded features if a predictive interpretation is claimed.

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

When $J_i=0$, use zero physical evidence and preserve the semantic point path. A class with no valid enrollment has no estimated physical support law. Record this coverage failure explicitly. Use a documented inherited class-specific semantic comparison as fallback if available, flag it separately, and withhold claims of all-class physical coverage until the class is represented. A coarse known-only label cannot manufacture a fine reference. The [historical bank audit](docs/experiments.md#enrollment-coverage-of-actual-known-returns) found no truck, other-vehicle or person rows in the 512 joint keys. Exposure and enrollment must be checked before attributing gains to attention.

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

A proxy win can come entirely from the gap $g_i$. In contrast, if a hard known negative $j$ remains above $i$ even in the reduced set, lowering its winning cost also lowers its full-set score whenever the winner survives. This is a concrete path from proxy training to fewer real false positives. Report both score and gap distributions by semantic correctness. Do not explicitly rank withheld normal $i$ high with its correct template present.

A useful matched diagnostic uses full-set negatives drawn from disjoint scans and omitted-class positives. Define $s_j^-=s_j(\mathcal C)$ and $s_i^+=s_i(\mathcal K)$. It directly probes high normal scores including known-only labels, but is easier than the same-bank task by $g_j$. Treat it as a diagnostic, since unequal bank size is a confound. The primary surrogate uses the **same bank** for both sides.

**A falsifiable ranking test.** Within one bank intervention, partition positive–negative pairs by whether $g_i-g_j$ overcomes a nonpositive full-set margin. These reversals isolate wins created by deletion. For example, a withheld point with costs $(0,9,10)$ and a retained point with costs $(8,1,6)$ have full scores 0 and 1. Removing class one changes them to 9 and 1. Perfect proxy ordering of this pair is compatible with no change at all to the deployed scorer. The example also shows why forcing the first point above the second in the full set would be a labeling error. Both are known there. Report reversal counts alongside episode AP. They are diagnostic, not a substitute for pooled AP.

### 8.3 Episodic objective

Fit only on real normal observations. Draw a proper subset $\mathcal K$ of represented categories and query scans independent of the enrollment identities. Pool across scans for the same bank. The proxy label $z_i^\mathcal K=\mathbf1\{y_i\notin\mathcal K\}$ is defined only for reliable fine labels. Keep both correctly and incorrectly classified known negatives. Exclude tasks with no positive or no negative from the ranking risk and report their frequency. Vary which classes supply templates at matched subset sizes. A subset is an intervention on available evidence, never a relabeling of the full-set data.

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

Gradient descent lowers a competitive normal score through its winning class and posterior-supported modes. Gross inversions can saturate. A matched alternative uses $\operatorname{softplus}((s_j-s_i)/\tau)$ weighted by the detached AP change of swapping the pair. This retains gradients on severe errors. Compare it separately. Exact pair blocks use quadratic time and bounded memory. A minibatch risk does not reproduce the pooled tail. Report the weighted population and number of independent scans in each tail. Do not silently replace all negatives by top scores.

### 8.4 One objective, three identifiable tasks

For a named normal class use its own modes to forecast the true paired observations. A blind directional loss may use (4) in either direction with the corresponding conditional density from (6). Use one normalized joint target as the primary physical loss and report the directions as diagnostics. The proposed risk is

$$
\boxed{\mathcal L =
\mathbb E_{\mathcal K}\mathcal L_{\mathrm{rank}}
+\lambda_{\mathrm{obs}}\mathbb E[-S_{i,y_i}/J_i]
+\lambda_{\mathrm{sem}}\mathbb E[-\log p_\theta(y_i\mid\mathcal X,i)].}
\tag{21}
$$

The physical term uses only $J_i>0$ with valid class enrollment. Semantic cross-entropy supervises the inherited semantic path on mapped labels. The two terms have separate valid masks and denominators. All known points remain negatives for full-set reporting. Class-less inliers can provide unconditional measurement diagnostics without inventing class targets. The separately fitted relation predictor is fixed for (21). The weights, widths, number of modes, masks, layers, noise floors and subset schedule are experimental choices to specify before measurement.

For one class $\partial S_{ic}/\partial e_{icm}=w_{icm}$ and the derivative with respect to the mode-prior logits is $w_{icm}-\pi_{icm}$. Thus a measured observation teaches which hypotheses explain more than their prior share. At a unique minimum, $\partial s_i/\partial d_{ic}=\mathbf1\{c=c_1\}$. Ranking a known point down can otherwise reinforce a wrong winner. The true-class observation target and separate semantic target retain an independent gradient. Balanced exposure cannot substitute for actual coverage. Modes with negligible posterior mass may remain inactive.

The status of each term matters. Normal likelihood identifies a predictive model in fixed units under its assumptions. Semantic loss identifies known-label probabilities on the normal training support. Subset ranking identifies an ordering for the chosen interventions. None identifies the actual unknown distribution. No gradient may use real validation anomalies, hidden test outcomes, or the predictions of a separate anomaly teacher.

## 9. Initialization, falsification and measurement

### 9.1 Strong initialization is a separate claim

The [active implementation](train.py#L1575) already maps native returns to a scalar. Its [reference keys](train.py#L1381) include distinct appearance, geometry and joint banks, learned projections and local codes. The parent also depends on the host, two views, ordered neighbor identities, calibration, spatial processing and tie behavior. Retain the semantic weights and both views. Use recoverable measured normal rows and their labels for enrollment. Initialize new mode parameters from held-apart real normal measurements associated with those rows, with independent scales and zero correlation. A historical row without a verified observation identity cannot serve as a labeled physical pair.

A Gaussian log mixture cannot generally reproduce an ordered fourth-neighbor radius. Changing a nonwinning row can move the mixture with the fourth distance fixed. Zero gates preserve a path they actually wrap. They do not turn (16) into the inherited decoder.

For a future conversion, first express the complete accepted parent inside the candidate's own point graph. Compare native slot order, both views, four ordered reference identities, intermediate evidence, exported float32 scores, ties and alarm identities with the parent before updates. At conversion, an exact common scalar $s_i^0$ can be lifted to class costs $d^{\mathrm{init}}_{ic}=s_i^0+(a_{ic}-\min_k a_{ik})$ for finite inherited semantic costs $a$. The full-set minimum recovers $s_i^0$ in real arithmetic. Subtract before adding, check the export, and recognize that this algebra gives no physical verification capability. Test that capability separately.

A temporary continuation $d_{ic}(t)=(1-t)d^{\mathrm{init}}_{ic}+t d_{ic}$, $0\leq t\leq1$, illustrates the transfer problem. At zero the new costs receive no ranking gradient. At one only (16) remains. Any use of such a continuation needs a prospective training design, normal observation gradients and separate checks of both endpoints. Never use the old scores as target labels. Retaining a frozen detector plus a residual would leave the intended replacement unfinished. Exact parent equivalence of the final architecture has not been demonstrated.

### 9.2 Which observation would change the design?

| Question | Matched intervention | Evidence against the proposed mechanism |
|---|---|---|
| Does physical pairing matter? | Reassign G mode identities within class and condition while keeping marginal banks, prior mass, support and budgets matched. For unequal priors use equal-mass strata or split matched mass. | No reproducible benefit over an equally trained unpaired model |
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
