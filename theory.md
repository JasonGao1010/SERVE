# ATGFormer for point-wise semantic out-of-distribution segmentation

*Single-scan LiDAR · Normal-only learning · Point-level average precision*

## Abstract

What evidence would make a LiDAR return difficult to explain as a member of any known category? ATGFormer learns a distribution over paired appearance (A) and geometry (G) measurements using class-indexed normal templates (T). A point queries spatial context through sparse voxels and a bird's-eye view. The same template identities explain both observations. Posterior attention identifies plausible modes while its log normalizer retains absolute support. A bounded interaction models residual dependence within a mode.

We derive a self-contained decision rule from two hypotheses about anomalous measurements. One spreads mass beyond concentrated normal observations. The other breaks the normal pairing of individually plausible observations. Both contrasts are computed from the scan and the model's own normal law. We derive when the likelihood ratio optimizes population ranking, how normal estimation error and errors in the hypotheses affect average precision (AP), and how to distinguish real discrimination from changes in ties. Normal data alone cannot guarantee improvement on unknown semantic categories.

## Design and scope

A single scan of XYZ and remission measurements enters in native order. Spatial encoders, class and mode embeddings, attention weights and paired measurement distributions produce one real rejection score per valid native return. No other model is required at training or inference.

The design retains the shared A/T/G inference, directional forecasts, gated interaction and Point–Voxel–BEV geometry developed below. The finite observation alphabet, the decision rule in (19) and its error analysis are proposed mathematical choices. They have no measured performance claim. The Gaussian derivation supplies one parameterization of the same observation law.

```mermaid
flowchart TD
    X["One XYZI scan"] --> P["Native point slots and ray addresses"]
    P --> V["Visible context only<br/>sparse 3D voxels"]
    V --> B["Height-aware BEV tokens"]
    P --> A["Held-out reflection response A"]
    P --> G["Held-out range response G"]
    V --> Q["Point and class queries"]
    B --> Q
    T["Paired class and mode templates"] --> Q
    Q --> H["Contextual class and mode prior"]
    T --> E["Normalized template projections<br/>tanh dependence"]
    A --> E
    G --> E
    H --> J["Marginal and joint attention"]
    E --> J
    J --> L["Normal joint support"]
    J --> D["Product of marginal supports"]
    P --> R["Fixed measurement reference"]
    R --> S["Point log likelihood ratio"]
    D --> S
    L --> S
    S --> O["One scalar per native return"]
    classDef obs fill:#e0f3ed,stroke:#19745c,color:#153b35
    classDef ctx fill:#e9efff,stroke:#385f9d,color:#17335e
    classDef out fill:#fff0d9,stroke:#9d6021,color:#573410
    class A,G,E,T,J obs
    class V,B,Q,H ctx
    class L,D,R,S,O out
```

*Figure 1. Inference.* The point address and visibility pattern also determine the context mask and the measurement reference. The hidden responses only enter after predicting the prior.

## 1. Estimand and information boundary

Let $\mathcal X=((\mathbf p_i,I_i))_{i=1}^N$ be the current scan. For true category $Y_i$ and fixed known set $\mathcal C$, define $Z_i=\mathbf1\{Y_i\notin\mathcal C\}$. A known car classified as a truck is a negative. An unknown object classified confidently as a car is a positive. We seek a function $s_\theta(\mathcal X,i)$ that ranks positives above negatives.

Pool all eligible returns of the evaluation population. Let $P$ be the positive indices, $N_0$ the negatives and $p=|P|>0$. At each positive's score, count $A_i$ positives and $B_i$ negatives with scores at least that high. With ties grouped at their common threshold,

$$
\mathrm{AP}=\frac1p\sum_{i\in P}\frac{A_i}{A_i+B_i}.
\tag{1}
$$

Moving a positive from rank $k+1$ to rank $k$ past a singleton negative, with $m$ earlier positives and no ties at these ranks, gains $(m+1)/(p k(k+1))$. Only that positive changes precision. A scan-specific transformation can reverse cross-scan comparisons. All outputs must have a common definition.

Let $P_0,P_1$ be the laws of the observed variables for a pooled negative and positive. They weight scans by eligible point population, not equally per scan. Write $\rho=P(Z=1)\in(0,1)$ and $\kappa=(1-\rho)/\rho$. Even exact knowledge of $P_0$ cannot determine the best ordering. Put equal normal mass on two distinguishable observations. If all unknown mass is at one site, placing it first gives grouped AP $2\rho/(1+\rho)$ and placing it last gives $\rho$. Moving the unknown mass to the other site reverses the preference without changing any normal observation. Every proposed direction for rejection needs an explicit assumption about the alternative.

## 2. Why two measurements and one bank?

Let $H$ denote permitted acquisition conditions and visible surrounding observations. The extra information beyond the stronger individual view is

$$
I(Z;A,G\mid H)-\max\{I(Z;A\mid H),I(Z;G\mid H)\}
=\min\{I(Z;G\mid A,H),I(Z;A\mid G,H)\}.
$$

This follows by expanding the joint term in both orders. The terms are finite for binary $Z$. If $G$ is determined by $(A,H)$, it supplies no additional information in that direction. Conversely, requiring independence of A and G on normals can discard a useful signal. For example, equal mass on $(a_1,g_1),(a_2,g_2)$ and equal mass on the two crossed pairs give identical marginal distributions but disjoint joint support. Marginals cannot distinguish these two worlds. Their paired observations can.

Define $T_c=\{t_{cm}\}_{m=1}^{M_c}$. Class $c$ describes the center's semantic membership. Mode $m$ describes an allowed local configuration such as a viewpoint or surface arrangement. Its identity need not have a human name. A class can explain several different parts using different modes. A and G must query the same set of hypotheses. In the discrete conditionally independent case the matrix of class joint probabilities factors as $U_c\operatorname{diag}(\pi_{\cdot\mid c})V_c^\top$ with columns of $U_c,V_c$ equal to the mode marginals. Its rank is at most $M_c$. Within-mode correlation relaxes this constraint. A direct joint network may also learn dependence, so the value of template structure requires a matched comparison.

## 3. From the scan to the observations

### 3.1 Point, voxel and BEV

Use acquisition ray addresses when available, or a fixed angular tessellation of the measured directions with azimuth wraparound. Use only nonzero-range returns with valid measurements. A query is indexed by a native return. Form a fixed angular stencil around its direction, **including the center**, and a disjoint surrounding field. Keep a visibility mask and angular offsets. With multiple returns in one cell use the center's own identity for its slot and a fixed acquisition-order rule elsewhere. Remove all identities in the target cells from the visible field before any aggregation. Never duplicate an observation inside one target. A valid query always observes at least its center.

The point path retains its own observations and address. The local voxel path supplies height-resolved shape from visible rays. A BEV path pools those voxel tokens by horizontal column, retaining height features and occupied counts. It supplies broader layout. All three organize a single sensor scan. Distinct spatial representations do not imply statistical independence. A single score per cell would force $n_b^+n_b^-$ unlike pairs to tie within cell $b$. The point-indexed readout avoids imposing those ties.

### 3.2 Physically separated responses

Let $r_j=\|\mathbf p_j\|>0$. For an observed target ray $j$, define

$$
a_j=\operatorname{asinh}(I_j/I_*),\qquad
g_j=\log(r_j/r_H),\qquad
A=(a_j)_{j\in J},\quad G=(g_j)_{j\in J}.
\tag{2}
$$

$I_*>0$ is a fixed remission unit. $r_H$ is the median visible surrounding range, or a fixed positive distance unit when the field is empty. $J$ indexes observed target slots. $H$ contains the query direction, ray layout, masks and visible context, including $r_H$. It excludes even the center range and remission. At fixed $H$ these transformations are invertible before discretization. Applying a consistent change of measurement units to the raw values, scales, grid, and interval definitions preserves the finite events. The geometry observation measures relative depth. A local slope can be recovered from two observed depths and their angular separation. Using the same return as a target and as its own scale would undermine a blind forecast.

For the finite model, map each coordinate into a fixed ordered set of intervals, with outer bins covering the tails. Fix boundaries from sensor resolution or normal training quantiles before any comparison. Merge repeated boundaries. Use the same partition for all classes at an address. Below, $A,G$ denote the resulting bin vectors unless continuous coordinates are specified. A missing ray is marginalized, never interpreted as zero. Masking conditions on visibility and thus forgoes a separate anomaly signal in the missingness pattern.

### 3.3 Prediction before verification

Make a separate target-excluded context per query, or share a context pass across queries after removing the union of their target cells. In the shared case the resulting larger mask is part of $H$ during both training and inference. Use a fixed spatial grid origin. A voxel address, a normalization statistic or a receptive field computed before masking may reveal a hidden response. A stopped gradient does not erase forward information.

With addresses, visibility and visible measurements fixed, perturbing a target value must leave all predicted priors and component laws unchanged. Revealing A may change the forecast for G. Perturbing the withheld G must leave that forecast unchanged until it is evaluated. Test the reverse direction as well. Do not allow a label, a future scan or a predicted winning class to decide which hypotheses exist.

## 4. One operation for support, attention and prediction

At fixed $H$, the index below may enumerate the modes of one class or flatten all pairs $(c,m)$ with their normalized joint prior. Use the latter for the deployed score. Suppress the point and condition indices. Let $\pi_m>0$ sum to one within a class. For finite mode log evidence $e$ define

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

Use $e_A,e_G$ for marginal mode log probabilities and $k$ for the within-mode log density ratio $\log[p(A,G\mid m)/(p(A\mid m)p(G\mid m))]$. Then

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

A useful caution follows from (7). Choosing the product of normal marginals as the only reference density yields only the compatibility ratio. A pair can be consistent and individually unsupported. Conversely a learned null logit $b$ gives acceptance $\sigma(S_{AG}-b)$, but a freely moving $b$ cannot identify true OOD odds. Section 7 derives a single score retaining both forms of evidence.

## 5. A tractable evidence projection

### 5.1 Measured targets and normal scales

We first derive the continuous component and then integrate it over the observed bins. For a fixed visible pattern, stack valid coordinates into $a,g$. Fit mode means and positive diagonal scales in fixed measurement units. Let the standardized residuals be $u=(a-\mu_A)/\sigma_A$ and $v=(g-\mu_G)/\sigma_G$, with elementwise division. The marginal Gaussian log scores have the form

$$
e_A=-\tfrac12\sum_j[u_j^2+2\log\sigma_{Aj}+\log(2\pi)].
\tag{8}
$$

Use the corresponding expression for $G$. The normalizer penalizes unbounded expansion. For log variance $b$, the negative log score derivative is $(1-u_j^2)/2$. Learn the scale from repeated normal observations with a positive lower bound tied to measurement precision or independently estimated normal noise. A component can otherwise concentrate on one sample. Missing coordinates drop out of both the residual and the normalizer. With no valid pair the physical likelihood is one, providing zero log evidence.

A Gaussian on real coordinates is a working density for transformed remission and relative depth. It is not the exact mass function of the sensor. Use fixed units at training and inference. If modeling digitized bins explicitly, integrate the density over the observed bins, including boundary mass. Compare a heavier-tailed density at matched capacity if the measured tails demand it. A common strictly increasing transformation of one radial distance preserves its ranking before rounding.

For a learned representation free to shrink, $f_\theta(x)\equiv0$ and concentrated templates can minimize the fit loss while eliminating discrimination. Using raw held-out targets fixes the target space. The class prior has its own label supervision. A density in learned feature coordinates cannot be called a density of raw returns without the appropriate change of variables.

### 5.2 A normalized tanh interaction

For each observed ray pair let $r_j=(1-\epsilon_r)\tanh(\alpha_j)$ with $0<\epsilon_r<1$. Suppress the mode index. A unit-variance bivariate Gaussian with off-diagonal $r_j$ has determinant $1-r_j^2$. Subtracting its marginal log densities gives

$$
k=\sum_j\left[
\frac{r_j u_jv_j-\tfrac12r_j^2(u_j^2+v_j^2)}{1-r_j^2}
-\tfrac12\log(1-r_j^2)
\right].
\tag{9}
$$

For the continuous component at zero initialization $k=0$ and $\partial k/\partial\alpha_j=(1-\epsilon_r)u_jv_j$. A mode's log-likelihood gradient additionally carries its posterior responsibility. This permits a gradient from measured residual co-variation. The expected gradient can vanish. A free bilinear bonus without the quadratic and determinant corrections need not be a normalized density.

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

Multiply the **whole** feature tuple by its visibility bit, including the constant. For continuous observations this yields a batched product with template coefficients shared across returns. Conditioning the coefficients arbitrarily on each point would break this factorization. The physical model conditions the mode weights on $H$ and keeps the stored measurement coefficients shared. Validate cancellation near the mean against direct residual evaluation before adopting a fast path.

### 5.4 Exact finite observation probabilities

For mode $k=(c,m)$ and slot $j$ let $\phi_{kj}$ be the normalized bivariate Gaussian just derived. For intervals $B_u,D_v$ define

$$
L_{kj}(u,v)=\int_{B_u\times D_v}\phi_{kj}(a,g)\,da\,dg,\qquad
L_k(A,G)=\prod_{j\in J}L_{kj}(A_j,G_j).
\tag{11}
$$

The cells partition the plane, so each table sums to one. Summing rows or columns gives the marginal tables $L_{kj}^A,L_{kj}^G$. The visible pattern is held fixed. All nonempty cells have positive mass at finite positive scales and $|r|<1$. For (6) use the logs of the products of these marginal masses and $k_{\mathrm{int}}=\log L_k-\log L_k^A-\log L_k^G$. Equation (9) evaluated at bin centers does not equal this integrated correction. For a continuous forecast given only an A bin, integrate over the possible A values within the bin. At the discrete level the conditional table is exactly $L_{kj}(u,v)/L^A_{kj}(u)$.

At $r=0$, for standardized interval endpoints $l_A,h_A,l_G,h_G$, differentiation under the Gaussian integral yields
$\partial_r L_{kj}=[\varphi(l_A)-\varphi(h_A)][\varphi(l_G)-\varphi(h_G)]$,
where $\varphi$ is the standard normal density. Indeed the derivative of the independent density at zero correlation is $uv\varphi(u)\varphi(v)$ in standardized coordinates. Divide by the bin mass and multiply by $1-\epsilon_r$ for the log-mass derivative with respect to $\alpha_j$. Symmetric bins can give zero gradient. Inspect actual occupied bins when testing the gate.

## 6. How the Transformer organizes the hypotheses

### 6.1 Class, mode and region

A target patch is a measurement centered on one point. Its observed slots share a latent **center class** and a local configuration, even when the patch straddles a boundary. This factorization does not label all neighboring points with the center class. Boundary configurations must have support in the training distribution.

To see why the distinction matters, suppose there is a verified region $R$ with nonnegative weights $b_i$ and per-class costs $d_{ic}$. The cost of enforcing one class is

$$
\Delta_R=\min_c\sum_{i\in R} b_i d_{ic}-\sum_{i\in R}b_i\min_c d_{ic}
=\min_c\sum_{i\in R}b_i(d_{ic}-\min_k d_{ik})\ge0 .
\tag{12}
$$

It vanishes precisely when the positive-weight points have a common minimizer, with the all-zero case trivial. A real object and a legitimate boundary can both yield positive gaps. Equation (12) diagnoses ambiguity. The proposed score imposes shared identity across measurements of a single query. Across different queries it shares context and parameters, with no hard grouping of objects.

### 6.2 Target-excluded attention

Let $D_i$ collect known point addresses and masks. Form one query per point and class from learned class vectors $e_c$ and a position embedding. Keys and values are projected from the visible voxel and BEV tokens $U_i$, with scale-specific positional encodings and masks. For a single head,

$$
q^0_{ic}=W_Ce_c+W_D D_i,\qquad
a^l_{ic}=\operatorname{softmax}\left(
\frac{(K U_i)^\top h^l_{ic}}{\sqrt d}+b_i^{\mathrm{pos}}
\right),\quad z^l_{ic}=(V U_i)a^l_{ic}.
\tag{13}
$$

Here tokens are columns, and positional bias has one entry per visible token. Initialize $h^0=q^0$. An empty context yields $z=0$ and zero scene offsets. With shared projections, template keys $t_{cm}$ and layer-specific hidden gates, use

$$
\begin{aligned}
h^{l+1}_{ic}&=q^0_{ic}+\tanh(\gamma_l)\odot
\mathrm{FFN}([h^l_{ic},z^l_{ic},q^0_{ic}]),\\
\delta_{icm}&=B\tanh(\eta)
\tanh(\langle W_h h^L_{ic},W_t t_{cm}\rangle/\sqrt d),\\
\pi_{im\mid c}&=\operatorname{softmax}_m(\log\pi^0_{m\mid c}+\delta_{icm}),\\
\beta_{ic}&=\operatorname{softmax}_c(\log\beta^0_c+B_c^{*}\tanh(\eta_C)\tanh(w^\top h^L_{ic})),\\
\pi_{i,cm}&=\beta_{ic}\pi_{im\mid c}.
\end{aligned}
\tag{14}
$$

$B$ and $B_c^{*}$ are nonnegative bounds, with $B_C=\max_c B_c^{*}$. The two softmax operations normalize over different indices. Only the hidden representation recurs. The physical likelihood enters once after this recurrence. The template bank is read-only within each scan. Repeatedly applying the same likelihood as new evidence would raise it to a power and distort the posterior.

**Proposition 3 (bounded context).** For any normalized positive prior and a logit perturbation of size at most $B$, the numerator ratio and the reciprocal normalizer ratio each lie in $[e^{-B},e^B]$. Apply this to both levels. The combined weight ratio lies in $[e^{-2(B+B_C)},e^{2(B+B_C)}]$. Multiplication by fixed nonnegative likelihoods and summation give

$$
|F_{\pi}(e)-F_{\pi^0}(e)|\le 2(B+B_C).
\tag{15}
$$

Here the joint prior at zero offsets is $\pi^0_{cm}=\beta^0_c\pi^0_{m\mid c}$. For one mode in a class the within-class update does nothing. The bound covers changes of prior only.

### 6.3 Bidirectional verification

Given $A$, the mode posterior is $w^A$ and the predicted conditional law is $\sum_k w^A_k L_k(G\mid A)$. For a continuous pair, completing the square in (9) gives conditional mean $\mu_G+\sigma_G r u$ and variance $\sigma_G^2(1-r^2)$. For a bin use (11). The same construction with the views exchanged gives the other forecast. This operation retains multiple plausible outputs. A conditional mean alone could fall between two high-probability modes.

```mermaid
flowchart TD
    H["Visible spatial context"] --> P["Class and mode probabilities"]
    T["Same normal mode identities"] --> P
    P --> WA["Posterior given A"]
    P --> WG["Posterior given G"]
    A["Observed A"] --> WA
    G["Observed G"] --> WG
    WA --> CG["Predict G given A and mode"]
    WG --> CA["Predict A given G and mode"]
    A --> CG
    G --> CA
    CG --> X["Evaluate G and add log mass of A"]
    CA --> Y["Evaluate A and add log mass of G"]
    G --> X
    A --> Y
    X --> Z["One joint log support"]
    Y --> Z
```

*Figure 2. Two equivalent evaluations.* Each conditional forecast uses the visible value both to update mode weights and to condition inside each mode. The two routes must agree. They are never added together.

## 7. From normal explanations to one rejection score

### 7.1 A joint law in a common observation space

For each query, write $x=(A,G)$ and suppress $i$. Define

$$
p_\theta(c,x\mid H)=\beta_c(H)\sum_m\pi_{m\mid c}(H)L_{cm}(x),\qquad
p_\theta(x\mid H)=\sum_{c\in\mathcal C}p_\theta(c,x\mid H).
\tag{16}
$$

Every term uses the same observation partition. Summing over $x,c$ gives one. The probability of a known class conditional on a normal observation is $p_\theta(c,x\mid H)/p_\theta(x\mid H)$. This ratio cannot provide the missing common scale. A shared multiplicative change to the class masses at one point cancels in the conditional probabilities. We keep the denominator. The aggregation is a mixture, so rare classes can receive less prior mass even when their class conditional fits well. This is a measurable false-alarm risk.

### 7.2 Two explicit hypotheses about unknown returns

Let $U_H$ assign uniform mass on the joint bin grid of the visible slots. For $n^A_j,n^G_j$ bins per slot, $U_H(x)=\prod_{j\in J}(n^A_j n^G_j)^{-1}$. The first hypothesis treats departures as diffuse in this **fixed measurement alphabet**. Equal bin mass depends on the partition. It is invariant to a consistent change of units and transformed edges, but not to arbitrary rebinning. The second hypothesis preserves the entire marginal law of each view while discarding their conditional association. Define

$$
r_\theta(x\mid H)=p_{\theta,A}(A\mid H)p_{\theta,G}(G\mid H),\qquad
q_\theta(x\mid H)=\alpha U_H(x)+(1-\alpha)r_\theta(x\mid H).
\tag{17}
$$

Here $0<\alpha<1$ is a declared modeling assumption. The two endpoints are diagnostic controls. The marginals sum over all classes and modes before multiplication. Both laws are normalized. No examples are drawn from $q_\theta$ and no unknown labels are constructed. The product can assign mass to physically infeasible pairs. Uniform bins can overemphasize empty combinations. These are possible errors of the hypothesis and enter the transfer term in Section 9.

By (7) on the flattened bank, the two log contrasts are

$$
d_{\mathrm{abs}}=\log U_H-S_{AG},\qquad
d_{\mathrm{pair}}=S_A+S_G-S_{AG}=-(C_{\mathrm{between}}+C_{\mathrm{within}}).
\tag{18}
$$

The single point score is

$$
\boxed{
s_\theta(\mathcal X,i)=
\log\frac{q_\theta(A_i,G_i\mid H_i)}{p_\theta(A_i,G_i\mid H_i)}
=\log\left[\alpha e^{d_{\mathrm{abs}}}+(1-\alpha)e^{d_{\mathrm{pair}}}\right].
}
\tag{19}
$$

Use log-sum-exp for both mixtures. This is a contrast against an explicit reference law, not a calibrated posterior probability of semantic novelty. It measures the discrepancy between two explanations for the **same** observations. A pair can be marginally implausible but mutually consistent, or familiar in both marginals but inconsistent jointly. The log mixture allows either mechanism to matter. The fixed normalizing constants cannot be dropped when the visible dimension varies.

At fixed marginals and reference, $\partial s/\partial S_{AG}=-1$. At fixed $S_{AG}$ the derivative with respect to each marginal log mass equals the product component's responsibility in (17). When all three supports move together these partial derivatives do not imply global monotonicity. From (15), $d_{\mathrm{abs}}$ can move by at most $2(B+B_C)$ and $d_{\mathrm{pair}}$ by at most $6(B+B_C)$ under prior refinement. The log mixture is 1-Lipschitz in its input log contrasts under the maximum norm. Thus the entire context-induced score change is bounded by $6(B+B_C)$ with fixed measurements and template laws. This bound does not cover changes to masks, coordinates or learned component parameters.

**A check on direction.** Let each view be binary. Under normality let each diagonal pair have mass $(1-\varepsilon)/2$ and each off-diagonal pair $\varepsilon/2$ with $0<\varepsilon<1/2$. Both references in (17) are uniform, so the off-diagonal pairs score higher by $\log[(1-\varepsilon)/\varepsilon]$. If all unknowns are off-diagonal the resulting grouped AP is $\rho/[\rho+(1-\rho)\varepsilon]$. If all are diagonal the same rule gives AP $\rho$. The marginals alone are uninformative in both cases when mass is split equally within the chosen pairs.

## 8. Learning from known returns

### 8.1 Data roles and initialization

Use real normal scans for all parameter learning. Fix the known taxonomy independently of the observed sample. Separate acquisition sequences or disjoint groups of physical scenes for estimating the measurement units, fitting parameters, selecting checkpoints and testing normal transfer. Report shared scenes, repeated instances and any unavoidable exposure. The evaluation population and the sampling weights defining the target point distribution must be declared. Uniform sampling of classes or scans changes that law unless corrected.

1. **Construct observations.** Fit the bin edges, scales and empty-context convention using only the designated normal training observations. Preserve pairing of the two measurements on the same center and slot.
2. **Initialize modes.** Within each known center class, standardize the paired target patches with training moments. For initialization only, fill missing standardized entries with zero and append their mask bits. Choose a real example closest to the class centroid, then repeatedly add the farthest example from the current set in this fixed metric. Break ties by immutable acquisition order. Stop at the declared capacity or zero remaining distance. Assign examples to nearest seeds. Use the assignments only for initialization.
3. **Fit the component seeds.** Estimate per-mode and per-slot means and variances on observed coordinates, using sampling weights for the target point law. With $v_{ij}$ indicating visibility and $w_i$ the sampling weight, use $\mu_{kj}=\sum_{i\in k}w_i v_{ij}x_{ij}/\sum_{i\in k}w_i v_{ij}$ and the corresponding weighted mean of squared deviations. Floor variances at a positive measurement scale. Use pooled class moments for unsupported coordinates, then a pooled training marginal with zero correlation when needed. Exclude an optional slot globally if it has no support. The center must be supported. Discard empty modes. A whole known class without normal training support is an explicit coverage failure. Do not silently redefine it as unknown or claim coverage for that taxonomy.
4. **Initialize the Transformer.** Set class and within-class base probabilities from positive weighted counts. Use trainable class and mode embeddings initialized by projections of the pooled paired statistics. Use variance-preserving initialization for new linear maps, unit normalization gains, zero biases and nonzero hidden gates. Initialize the final prior gates $\eta,\eta_C$ and correlation logits to zero. A positive scale can be parameterized by a floor plus softplus with a small positive initial excess. At initialization the model already evaluates the measured class mixtures. It has no imported encoder, detector scores or fitted external parameters.

For $y=x+\tanh(\eta)F_\theta(x)$, at zero gate the derivative in $\eta$ is $F_\theta(x)$ while that in $\theta$ through this path vanishes. A nonzero candidate is necessary but alignment with the loss gradient is also required. Test the prior path with a declared nonzero gate in a diagnostic copy. Do not expect context to alter predictions through a closed gate.

### 8.2 One proper objective

With a reliable known center label $c$, train by

$$
\ell_\theta=-\log p_\theta(c,x\mid H)
=-\log\beta_c-\log\sum_m\pi_{m\mid c}L_{cm}(x).
\tag{20}
$$

A known point without a fine label contributes $-\log p_\theta(x\mid H)$ if the omission of the class is ignorable given $(x,H)$. For example, if label availability has probability $a(x,H)$ independent of class given $(x,H)$, the observed likelihood has an additional factor $a$ or $1-a$ independent of fitted parameters. With informative missingness, model it explicitly or restrict the labeled claim and fit the marginal on a separately defined normal sample. A predicted winner is never a supervisory label.

Let $P_f$ denote the fitting population. On the fully labeled law, with the same point weights and finite log risk, subtracting the true conditional entropy gives

$$
\mathcal L(\theta)-\mathcal L_{\mathrm{Bayes}}
=\mathbb E_{H\sim P_f}D_{\mathrm{KL}}
\left(P_f(c,x\mid H)\Vert p_\theta(c,x\mid H)\right)
=:\mathcal E_f .
\tag{21}
$$

The KL chain rule splits this into the marginal divergence on $x$ and the expected conditional divergence on $c$ given $x,H$. Hence the marginal divergence is at most $\mathcal E_f$. The same inequality holds for the observed label channel with ignorable omission because $x$ is always observed. Mode identities remain nonidentifiable up to equivalent mixtures. No independent ranking gradient changes the estimator. We give each center its full joint score. Dividing by its number of valid rays would alter the weighting across conditions in this risk.

For a labeled point let $w_{m\mid c,x}$ denote the within-class posterior. The derivatives of (20) in the class logit, true-class mode logit and true-class log mass are respectively
$\beta_k-\mathbf1\{k=c\}$, $\pi_{m\mid c}-w_{m\mid c,x}$ and $-w_{m\mid c,x}$. Thus the scene query is trained by how its hypothesis distribution predicts the measured patch. For an unlabeled point average the labeled gradients with the model's posterior over classes, as follows directly by differentiating the sum in (16). The posterior is used to integrate a latent label. No hard pseudo-label is required.

```mermaid
flowchart TD
    X["Normal training scans"] --> E["Paired patch statistics<br/>class and mode seeds"]
    X --> H["Remove targets before<br/>voxel and BEV encoding"]
    X --> A["Observed paired bins<br/>and available center labels"]
    E --> F["Predict a normalized<br/>class and mode mixture"]
    H --> F
    A --> L["Evaluate the observed event<br/>joint or marginal log loss"]
    F --> L
    L --> P["Update template parameters<br/>and spatial attention"]
    P --> C["Candidate checkpoints"]
    V["Held-out normal scenes"] --> S["Fixed-alphabet predictive risk"]
    C --> S
    S --> D["Frozen model and decision law"]
    D --> R["Point scores and pooled AP"]
```

*Figure 3. Learning.* The training arrows show one update. Repeat on fresh batches of normal scenes. All candidate checkpoints use the same observation definition and target population for comparison.

### 8.3 Optimization and selection

First fit component probabilities with the base frequencies and closed context offsets. Then allow bounded prior refinement and the paired correlations to learn under (20). In the joint stage update the active model together under the same loss. Keep the partition, sampling law, input masks and label meaning fixed. For each stage specify the optimizer, schedule, validation cadence, model dimensions and computational budget before measuring anomalies. These are experimental settings, not consequences of the proof.

For a fixed alphabet, select by held-out normal predictive risk on disjoint scene groups, ties to the earliest candidate. Include the measured initialization. Use the same label observation protocol for all candidates. If each measured risk differs from its fitting-population value by at most $\delta$, the selected risk is at most $\min_j\mathcal L_j+2\delta$ by applying the bound twice. Repeated points from one drive do not supply independent estimates of $\delta$. Compare different alphabets only on a common observable event space. A coarser alphabet can have lower entropy simply because it removed information.

The normal loss has no parameter $\alpha$. It cannot select the balance of the two alternative mechanisms. A symmetric design choice is $\alpha=1/2$ with $\alpha=0,1$ reported separately as fixed controls. Declare that choice before evaluating unknowns. It expresses uncertainty about mechanisms and is unrelated to the class prevalence $\rho$.

### 8.4 Computational path

For each query point construct its masked context, query all classes, evaluate the paired bin probabilities at its observed addresses and reduce three log mixtures. Write (19) to that same native point. There is no test-time fitting. For $N$ centers, $K$ classes, $M$ total modes, $J_{\max}$ slots and at most $k$ visible tokens, table lookup and mixture accumulation cost $O(N M J_{\max})$. With preprojected keys the query layers cost $O(L N K(kd+d^2))$ plus $O(NMd)$ for the last mode read. Spatial encoding and any repeated mask passes are additional. Frozen component tables require $O(M J_{\max} n_A n_G)$ entries for common bin counts. During fitting, recompute integrals when parameters change. Block over points and modes with stable running log sums. Class pruning changes both normalized laws.

## 9. From a learned normal law to AP

### 9.1 The assumption that cannot be learned from normals

Write $p_0(x\mid H)$ for the true conditional normal law on the declared alphabet in the **evaluation** population. Define the analytical operator
$\mathcal Q_\alpha(p)=\alpha U_H+(1-\alpha)p_Ap_G$. Construct joint probability measures on $(H,x)$,

$$
P_0=P_0^H p_0,\quad
Q^*=P_0^H\mathcal Q_\alpha(p_0),\quad
\widehat P=P_0^H p_\theta,\quad
\widehat Q=P_0^H\mathcal Q_\alpha(p_\theta).
\tag{22}
$$

Use the same context law for both model measures. It cancels in (19). The true positive law $P_1$ need not share that context law. Define the mechanism error $b=\operatorname{TV}(P_1,Q^*)$, where total variation is the supremum of absolute probability differences over events. It includes mismatched context frequency, unrepresented unknown mechanisms and discretization effects on the chosen observations. It does not account for information discarded relative to a richer sensor representation. All optimality statements below are restricted to $(H,x)$.

**Proposition 4 (ideal decision).** For two fixed measures the threshold test on their likelihood ratio maximizes positive probability at each negative probability budget, allowing a fractional decision on a threshold tie. Indeed, for the likelihood-ratio test $h$ at level $t$ and any competitor $g$ of equal negative mass, $(h-g)(q-tp)\ge0$ pointwise under a common dominating measure. Integration cancels the $t$ term. Include singular positive-only support first. Consequently the ratio also minimizes negative mass at fixed recall. At $p_\theta=p_0$ and $P_1=Q^*$ this applies to (19), with infinite ratios allowed on positive-only cells. For atomless scores this maximizes population AP. For atoms this optimizes the fractional precision–recall integral, and the grouping adjustment in Section 10 must be included for the actual metric.

### 9.2 Error carried by fitting and by transfer

Let $d_f=\mathbb E_{P_0^H}\operatorname{TV}(p_0,P_f(x\mid H))$. Assume $P_0^H$ is dominated by $P_f^H$ with density ratio bounded by $\Gamma$. Then

$$
\epsilon=\operatorname{TV}(P_0,\widehat P)
\le d_f+\sqrt{\Gamma\mathcal E_f/2},\qquad
\delta=\operatorname{TV}(P_1,\widehat Q)
\le b+2(1-\alpha)\epsilon .
\tag{23}
$$

*Proof.* With a common context law the joint TV equals the expectation of conditional TV on finite response alphabets. Insert the fitting conditional, apply the triangle inequality and bound conditional TV by the square root of half the conditional KL. For completeness, grouping the alphabet into the event where the first mass exceeds the second and its complement can only reduce KL by the log-sum inequality. The resulting binary KL as a function of its first probability has second derivative $1/[u(1-u)]\ge4$, zero value and zero first derivative at equality. Thus it is at least twice the squared probability difference, with endpoint limits. Jensen, the change of measure and (21) give the first bound. Each marginal TV contracts under marginalization. Inserting $p_{0,A}p_{\theta,G}$ between the two product laws bounds their TV by the sum of marginal TVs. The uniform parts cancel. Apply the triangle inequality through $Q^*$ to obtain the second bound.

### 9.3 A conditional AP regret bound

For an ordering $s$ let $F_s(r)$ be the smallest false-positive rate reaching recall $r$ along its threshold path, using a common fractional inclusion within threshold ties. Let $F^*(r)$ be the optimal such rate over all tests on the same observations. Let
$\mathcal I(s)=\int_0^1 r/[r+\kappa F_s(r)]\,dr$ and define $\mathcal I^*$ analogously. These are population functionals. They coincide with grouped AP for continuous scores.

**Proposition 5 (transfer to precision).** For the unrounded score in (19), put $\eta=2\delta$. For $0<r<1-\eta$,

$$
F_{s_\theta}(r)\le F^*(r+\eta)+2\epsilon .
\tag{24}
$$

*Proof.* A true optimal test at recall $r+2\delta$ has model recall at least $r+\delta$ and model false-positive rate at most $F^*(r+2\delta)+\epsilon$. TV also bounds the difference of expectations of tests in $[0,1]$ by integrating their level sets. Under the model, a threshold on (19) reaching recall $r+\delta$ costs no more by Proposition 4. Back under the true law this threshold has recall at least $r$ and adds at most another $\epsilon$ to the false-positive rate. Reducing threshold inclusion to recall $r$ cannot increase that rate.

For any $0<t<1-\eta$,

$$
\boxed{
0\le\mathcal I^*-\mathcal I(s_\theta)
\le \min\{1,\ t+\eta+(\eta+2\kappa\epsilon)\log(1/t)\}.}
\tag{25}
$$

To prove it compare oracle precision at $r+\eta$ to model precision at $r$. For $f=F^*(r+\eta)$ the first is $(r+\eta)/(r+\eta+\kappa f)$ and the second is at least $r/(r+\kappa f+2\kappa\epsilon)$. Increasing the numerator recall from $r$ to $r+\eta$ in the precision function costs at most $\eta/r$ in this comparison, and adding $2\epsilon$ to the FPR costs at most $2\kappa\epsilon/r$. Integrate from $t$ to $1-\eta$ and bound the omitted oracle interval by $t+\eta$. For $\eta\ge1$ only the trivial bound is asserted.

Equations (21)–(25) connect the training loss to an upper bound on ranking regret. They do not guarantee that every decrease in normal loss improves AP. Large $\kappa$ makes the bound demanding for rare positives. Unknown mechanism error $b$, the target shift $d_f$, and context overlap are not determined by the training observations. A bound equal to one is uninformative. The same bound may hold for two models of very different quality. The full comparison must use actual grouped scores.

### 9.4 A normal-tail bound for the score itself

At every fixed visible context, all model cells have positive mass. Equations (16)–(19) imply

$$
\mathbb E_{p_\theta}[\exp(s_\theta)\mid H]
=\sum_x p_\theta(x\mid H)\frac{q_\theta(x\mid H)}{p_\theta(x\mid H)}=1 .
\tag{25a}
$$

Thus the model probability of $s_\theta\ge t$ is at most $e^{-t}$ by Markov's inequality. Under the true negative population,

$$
P_0(s_\theta\ge t)\le \min\{1,e^{-t}+\epsilon\}.
\tag{25b}
$$

The second term is exactly the TV discrepancy in (23), or any valid upper bound on it. In fact (25a) holds with any context frequency if the conditional model is correct. The same normalization implies $\mathbb E_{p_\theta}[s_\theta\mid H]=-D_{\mathrm{KL}}(p_\theta\Vert q_\theta)$ and $\mathbb E_{q_\theta}[s_\theta\mid H]=D_{\mathrm{KL}}(q_\theta\Vert p_\theta)$, with the conditional arguments understood. Neither formula specifies the mean under the actual unknown law.

To relate this to grouped AP, suppose a threshold admits at least a fraction $r_*>0$ of positives and at most a fraction $b_*$ of negatives. At positive rank fraction $r\le r_*$, the common threshold for that positive includes positive mass at least $r$ and negative mass at most $b_*$. The grouped precision there is at least $r/(r+\kappa b_*)$, including a tie that reaches past $r_*$. Integrating the first $r_*$ units of recall gives

$$
\mathrm{AP}\ \ge\ r_*-\kappa b_*\log\!\left(1+\frac{r_*}{\kappa b_*}\right)
\tag{25c}
$$

for $b_*>0$, with limit $r_*$ when $b_*=0$. The argument applies to population fractions or to empirical fractions on the same finite population. A population bound such as (25b) is not automatically a bound on a particular file set. Rounding requires working with the corresponding preimage of the exported threshold. For a real-valued threshold one may use $r_*=\max(0,\widehat Q(s_\theta\ge t)-\delta)$ and $b_*=\min(1,e^{-t}+\epsilon)$ in the population argument. The two discrepancies remain assumptions unless independently bounded. A small false-positive bound alone says nothing about recall.

## 10. The actual point metric

### 10.1 Exact identity on an exported file set

Do not differentiate the empirical AP. For fixed real inputs, a sufficiently small step often changes no strict order. A step can also split an existing tie immediately, and float32 rounding can create new ones. For any score $s$ on the fixed eligible population, sort unique exported values in descending order. Let $n$ be the number of points and $p>0$ the total positives. For group $g$ write $k_g$ for the last rank in that group, $a_g$ for its positive count and $A_g=\sum_{h\le g}a_h$. Define $C_s(k)=\sum_{g:k_g\le k}a_g$ for integer budgets. An incomplete tie contributes **no** positives to that budget.

**Proposition 6 (grouped prefix decomposition).** The exact grouped AP as a fraction is

$$
\boxed{
2p\,\mathrm{AP}(s)=
\frac{p(p+1)}{n}
+\sum_{k=1}^{n-1}\frac{C_s(k)(C_s(k)+1)}{k(k+1)}
+\sum_g\frac{a_g(a_g-1)}{k_g}.}
\tag{26}
$$

*Proof.* By (1) the left side is $\sum_g 2a_g A_g/k_g$. With $J(x)=x(x+1)$, the numerator equals $J(A_g)-J(A_{g-1})+a_g(a_g-1)$. Substitute $1/k_g=1/n+\sum_{k=k_g}^{n-1}1/[k(k+1)]$ into the differences. Telescoping gives (26), including the final group at $k_g=n$.

For two exports of the same population let $C,C'$ be the respective completed-group prefixes, and let $T,T'$ denote the final tie sums in (26). The exact change is

$$
2p\,\Delta\mathrm{AP}=
\sum_{k=1}^{n-1}
\frac{(C'(k)-C(k))(C'(k)+C(k)+1)}{k(k+1)}
+T'-T .
\tag{27}
$$

For two tie-free rankings prefix dominance suffices for improvement, strictly if any prefix gains. With ties the last term is required. For example two positives tied at the top versus separated into two singleton positives leave AP unchanged. Splitting increases the prefix term by one and removes one from the tie sum. Evaluating completed groups directly costs one pass after sorting. Evaluate (27) on matched point identities only, and multiply by 100 once for percentage points. This decomposition attributes gains and losses to rank budgets. It does not identify a causal contribution of a network module.

### 10.2 A distributional comparison allowing atoms

There is also an exact finite-step test that does not require smooth densities. Let $\mu$ be the prevalence-weighted pooled law of $(H,x)$ and $\eta(H,x)=P(Z=1\mid H,x)$. For score $D$ on these variables, let $h_D(u)$ be the inclusion function for the top fraction $u$ under $\mu$. Include all points strictly above the threshold and a **common fractional weight** for its tie to obtain $\int h_D(u)d\mu=u$. Define $A_D(u)=\int\eta h_D(u)d\mu$. These fractions are analytical devices only. They never alter an exported ranking or split a tie in (1).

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
\tag{28}
$$

To see this, parametrize the pooled distribution by its descending quantile. Outside the atom intervals the probability mass above the score equals $u$ almost everywhere in this coordinate. On each atom interval the interpolated positive mass has constant density $b_g/(r_g-l_g)$. Replacing its average precision by the endpoint gives exactly the displayed correction. The series converges absolutely since each bracket has magnitude at most one and $\sum b_g\le\rho$. For a finite dataset the empirical distribution includes singleton atoms. For atomless scores $G_D=0$.

The integral in Section 9 uses recall as its variable. In the budget parametrization, recall is $A_D(u)/\rho$ and the negative mass admitted is $[u-A_D(u)]/(1-\rho)$. Substitution gives exactly $\mathcal I_D$ above. Flat regions in recall contribute zero. In particular, for a competing rule $D$ and the score $s_\theta$ with regret bound $B_{\mathrm{AP}}$ in (25),

$$
\mathrm{AP}(s_\theta)-\mathrm{AP}(D)
\ge \mathcal I^*-\mathcal I_D-B_{\mathrm{AP}}+G_{s_\theta}-G_D .
\tag{29}
$$

This is a sufficient comparison on the same law. It requires a benefit from the available information large enough to cover estimation error, mechanism error and any disadvantage from ties. Neither the oracle gap nor the unknown law can be measured with normal labels alone. Rounding that merges distinct ratios can also change $\mathcal I$. In that case evaluate the rounded order directly or account separately for the change of $\mathcal I$ before using (29).

### 10.3 A tie can create apparent improvement

Take five equally weighted points. One positive scores 1 and the other four score 0. Split the lower group into two ordered pairs, each containing one positive and one negative. The extra variable identifying the pair has zero label information conditional on the original score. The interpolated prefixes are unchanged, yet grouped AP changes from $(1+2(3/5))/3=11/15$ to $(1+2/3+3/5)/3=34/45$. The difference $1/45$ comes entirely from (28)'s grouping term. Report grouped AP as the endpoint and investigate this distinction before attributing a gain to better discrimination.

## 11. How much does the A/G relationship contribute?

### 11.1 A within-model differential experiment

To isolate one mechanism keep the fitted joint distribution and the observed population fixed. Only for analysis, vary the fraction $\lambda=1-\alpha$ in (17). This path is fully determined by the normal model. With $v=r_\theta/U_H$,

$$
s_\lambda=d_{\mathrm{abs}}+\log(1-\lambda+\lambda v),\qquad
W_\lambda=\partial_\lambda s_\lambda=\frac{v-1}{1-\lambda+\lambda v}.
\tag{30}
$$

The initial point is the same model's diffuse-reference test. Neither it nor any intermediate score is an input to training. At interior $\lambda$, $W_\lambda$ lies between $-1/(1-\lambda)$ and $1/\lambda$. This is a sweep over alternatives, not a learned additive correction. The difference $d_{\mathrm{pair}}-d_{\mathrm{abs}}=\log v$ depends only on the two marginal masses and the diffuse reference. Varying $\lambda$ therefore does **not** isolate the value of the joint denominator. Section 11.2 supplies the corresponding control.

For a continuous population idealization let $R,F$ be the two score survival functions at step $\lambda$, $f_z$ their densities in the two classes and $j_z(t)=f_z(t)\mathbb E_z[W_\lambda\mid s_\lambda=t]$. Assume differentiable densities and currents, legitimate dominated differentiations, vanishing boundary terms and positive $R+\kappa F$ wherever the moving integrand is evaluated. Then

$$
\boxed{\frac{d\,\mathrm{AP}}{d\lambda}=
\int\frac{\kappa R f_0 f_1}{(R+\kappa F)^2}
\left[\mathbb E_1(W_\lambda\mid s_\lambda=t)-
\mathbb E_0(W_\lambda\mid s_\lambda=t)\right]dt.}
\tag{31}
$$

*Proof.* For any smooth compactly supported test function $\varphi$,
$\partial_\lambda \mathbb E_z\varphi(s_\lambda)=\int\varphi'(t)j_z(t)dt$.
Integration by parts gives $\partial_\lambda f_z=-\partial_t j_z$ and hence $\partial_\lambda R=j_1$, $\partial_\lambda F=j_0$. Differentiate $\int R f_1/(R+\kappa F)\,dt$ and integrate the density derivative by parts. The terms involving $F f_1 j_1$ cancel, leaving $\kappa R(f_0j_1-f_1j_0)/(R+\kappa F)^2$. Where a density vanishes define the integrand via these currents.

A positive derivative guarantees a local gain only. If the derivative is at least $g>0$ at the starting point and the absolute second derivative is bounded by $L$ throughout a forward interval of length $h$, integration gives a gain at least $hg-Lh^2/2$. Without these assumptions, especially on a finite set with ties, use (26)–(28). Never optimize $\lambda$ on evaluation anomalies.

### 11.2 A matched intervention on the shared hypothesis

To isolate pairing rather than the choice of reference, keep $q_\theta$ fixed and define a family of normalized denominators

$$
p_\tau=(1-\tau)p_{\theta,A}p_{\theta,G}+\tau p_\theta,\qquad
s^{(\tau)}=\log q_\theta-\log p_\tau,\quad 0\le\tau\le1 .
\tag{32}
$$

Every $\tau$ has **exactly the same A and G marginals**. The derivative in (31) now uses $W_\tau=(p_{\theta,A}p_{\theta,G}-p_\theta)/p_\tau$. The full model has $\tau=1$. Compared with $\tau=0$ its exact score change is $d_{\mathrm{pair}}$. This comparison cannot credit pairing for an improvement caused by a different prior or a marginal rescaling.

To separate levels, let $k=(c,m)$ and use three successive joint laws with the same fixed context and mixture weights:

1. Independent class and mode draws give $p_{\theta,A}p_{\theta,G}$.
2. One shared class with independent mode draws gives $\sum_c\beta_c p_{\theta,A\mid c}p_{\theta,G\mid c}$.
3. One shared class and mode with independent within-mode observations gives $\sum_k\pi_k L_k^A L_k^G$.

The final joint law replaces the product in step 3 by (11). Summing out either view proves marginal equality at each step. The consecutive log ratios telescope. In particular, this control remains valid for nonuniform, context-dependent priors. A permutation of the G keys need not preserve their marginal law.

In the binary example of Section 7, $s^{(0)}$ is constant since $q_\theta=p_{\theta,A}p_{\theta,G}=U_H$. With unknowns restricted to crossed pairs, the exact grouped improvement at $\tau=1$ over $\tau=0$ is

$$
\frac{\rho(1-\rho)(1-\varepsilon)}{\rho+(1-\rho)\varepsilon}>0.
$$

This is a strict comparison between two internally defined models on one specified population. It needs no external score. Conversely, if unknowns have precisely the same joint law as normals, both rankings attain prevalence. If only one marginal is informative, suppressing the absolute term can lose all discrimination.

### 11.3 An observable normal diagnostic and its limits

Take bounded vectors $X(A,H),Y(G,H)$ of matched coordinates, for example the two posterior vectors from (3). For population $z$ write $\mu_{X,z},\mu_{Y,z}$ for conditional means at fixed $H$, and $C_z$ for the vector of diagonal conditional cross-covariances. With the normal means held fixed, define
$D=-C_0^\top[(X-\mu_{X,0})\odot(Y-\mu_{Y,0})]$. If conditional means agree across populations and $C_1=(1-\omega)C_0$ for $0\le\omega\le1$, then

$$
\mathbb E_1[D\mid H]-\mathbb E_0[D\mid H]=\omega\|C_0\|^2 .
\tag{33}
$$

This follows by linearity of expectation. With a fitted direction $m$ the right side becomes $\omega m^\top C_0$. At equal direction length the best orientation is parallel to $C_0$ by Cauchy–Schwarz. Its advantage over $m$ is
$\omega[\|m-C_0\|^2-(\|m\|-\|C_0\|)^2]/2$.
Normal covariance can be tested on held-out scenes. A conditional mean estimator trained on $(X,Y,X\odot Y)$ by squared loss has excess risk equal to its mean squared moment error because the centered target is orthogonal to functions of $H$. Hold the descriptors fixed in that test. The hypothesis on $C_1$ remains unobserved in training.

For full marginal equality at fixed $H$, any statistic $T(A,G,H)\in[0,1]$ with difference $d$ in expectation between unknown and known points gives a lower bound on both incremental informations in Section 2. Put $\theta=P(Z=1\mid H)$. A hypothetical Bernoulli channel with success probability $T$ has mutual information at least $2\theta(1-\theta)d^2$ by the binary entropy curvature $h''(p)=-1/[p(1-p)]\le-4$. The data processing inequality follows by expanding the information of the joint observation and channel output in both orders. The joint information is at least this large, and the individual informations vanish under equal marginals. Thus genuine complementarity is possible. The square does not identify the sign of a ranking correction.

These are diagnostic statements. Equation (33) is not an additional inference term. Its sign is insufficient for (31) unless one checks the relevant score-conditioned contrast for the actual direction. A zero diagonal covariance also need not imply independence. The full probability tables can carry relationships that this diagnostic misses.

## 12. Failure tests and experimental interpretation

### 12.1 Why the training objective does not withdraw categories

Take two known points with class costs $(b_1,b_1+D)$ and $(b_2+D,b_2)$, $D>0$. With either one class removed, the withheld and retained points have score gaps $D\pm\Delta$ for $\Delta=b_1-b_2$. For a smooth one-positive, one-negative loss $\ell(g)=\kappa/[1+\kappa+\exp(g/\tau)]$, the average over both removals satisfies

$$
L=\frac{\kappa(a+xu)}{a^2+2axu+x^2},\qquad
\frac{dL}{du}=\frac{\kappa x(x^2-a^2)}{(a^2+2axu+x^2)^2},
\quad
a=1+\kappa,\quad x=e^{D/\tau},\quad u=\cosh(\Delta/\tau).
\tag{34}
$$

For $D>\tau\log(1+\kappa)$ this objective uniquely prefers zero full-set score difference with the class margin fixed. A perfect closed-set classifier assigning cost zero to its winner and one to all other classes wins every nondegenerate withdrawal task on correctly classified knowns yet returns zero on every full-set input. A wrong prediction of a known class can also leave the real class withdrawal ineffective. These are reasons to learn the normalized full observation law instead. They do not prove that its proposed alternative transfers.

### 12.2 Where a correct calculation can still fail

- **Insufficient resolution.** If two category laws induce identical $(H,x)$ distributions, every deterministic score on them has the same distribution in both populations. Population grouped AP equals prevalence. Test fixed alternative bin resolutions as separate hypotheses.
- **Projection loss.** Four equiprobable observations $(\pm h,\pm h)$ with independent signs and four axial observations $(\pm\sqrt2h,0),(0,\pm\sqrt2h)$ all have the same radius. A zero-mean isotropic Gaussian fitted to the first population assigns equal continuous densities to both, while $-|AG|$ separates them. Integrating cells and learning multiple modes can change this example. Neither guarantees sufficiency in general.
- **Rare known classes.** A small class weight can raise rejection even with an accurate class likelihood. Diagnose upper normal tails per true class and retain known misclassifications as negatives. Never equate ambiguity with novelty.
- **Coherent unknowns.** A novel object may look locally familiar in both channels and preserve their relationship. A reference concentrated on broken pairs can miss it. The diffuse reference can also misrank a common but semantically novel observation.
- **Context shift.** Changing the frequency of scene types alone can change the pooled ranking problem. A conditional model discards evidence residing only in the marginal context law. Recheck (23) under transfer.
- **Uninformative capacity.** One mode per class cannot exploit within-class prior changes. A nearly deterministic observation may leave no independent gain for the other view. A correct attention implementation alone does not demonstrate a useful interaction.

### 12.3 A minimal sequence of falsifiable comparisons

| Question | Matched comparison | What would weaken the claim? |
|---|---|---|
| Is there transferable normal dependence? | Joint log mass versus product of **its own** marginals on disjoint normal scenes | No predictive advantage or an effect confined to acquisition conditions |
| Do explicit templates matter? | A comparably sized direct conditional joint predictor with the same observations, masks and training law | Equivalent prediction and detection without mode identity |
| Does spatial attention matter? | Address only, visible 3D only, BEV only and both, with identical target slots | Gains disappear outside familiar scenes or depend on target leakage |
| Does shared identity improve rejection? | The fixed-marginal comparisons of (32), identical numerator and point identities | Gains only from the numerator, changes of resolution or tie boundaries |
| Is the result useful at the intended operating point? | Full grouped AP plus gains and losses at fixed normal false-alarm budgets | High-score known returns displace unknowns, or small instances are lost |

Keep scene splits, eligibility, quantization and numerical precision explicit. Pool scores before evaluating AP. Estimate uncertainty by paired resampling of independent acquisition groups when enough such groups exist. Report prior exposure and avoid treating neighboring returns as independent replicates. Freeze all fitting and decision choices before measuring unknowns. A result for an analytical alternative is not evidence about a real unknown population.

## 13. Conclusion

A single class-and-mode probability model explains the two measured responses. The Transformer predicts which explanations are plausible from visible structure. The joint likelihood and its marginals determine the rejection score. Equations (23)–(25) separate what normal fitting can control from what it cannot identify about unknowns. Equations (26)–(32) distinguish the actual grouped metric, the effect of the assumed alternative and the contribution of shared templates. The decisive empirical question is whether those relationships improve pooled point ranking on genuine unknown categories while retaining difficult known returns.
