# Learning complementary evidence for category support

Working method name: **Template-guided Complementary Support Learning**. The scientific task is learnable normal category support discrimination. The hypothesis is that an unfamiliar object can look plausible to a semantic host while lacking a physical or relational explanation among known normal objects. The question for a return is which observed evidence a normal reference can actually explain. A physically unusual return can belong to a known class. A familiar-looking patch can belong to an unknown class. Both cases matter to the ranking.

## The reference calculation

Let a return have host features and logits, observed metric neighbors, and acquisition context. Write A and G for **deficits** of semantic and physical support, so larger values provide more anomaly evidence. T denotes the normal reference system and its identity-dependent tests. In the historical producer at Git revision `251444f`, the deployed score was

$$
 S_0(i)=A_i+G_i+
 \operatorname{med}_{j\in N_i}
 [D_j+\max(E_j,C_j,L_j)] .
$$

Here the median includes the query and up to eight nearby returns of the same host-predicted class within one meter. The separately evaluated additive variant replaces the maximum with the sum. These are different anchors. The present native connected-surface deployment has additional learned spatial operations.

| Quantity | Actual evidence and information retained |
|---|---|
| A | Host ambiguity and absolute appearance-bank radius. Both native orientations match the same appearance reference under the historical metric. The fourth-neighbor radius includes the between-view displacement. The calibrated appearance readout retains its original spatial and range operations. |
| G | Absolute distance to normal physical references plus a cross-scale physical residual, combined by a maximum after normal calibration. A good appearance match cannot set this value to zero. The historical encoder used internal host observations. The current native version estimates physical features using permitted inputs. |
| D | Absolute distance to the nearest joint normal reference. The historical joint metric includes normalized appearance, geometry and the difference of learned shared scene codes. Even the best matching reference can be far away. |
| E | Error of the surrounding semantic/occupancy context in predicting the measured center features. This is one bounded witness alongside the others. |
| C | For the four retrieved joint identities J, compare their total probability under a range prior and under the local context. Positive excess of the prior-to-context log ratio flags a contextually unsupported identity set. Distinct sets can have equal nearest distance. |
| L | Compatibility of an observed local shape mode with the retrieved identities and range, using their contextual weights. Its dependence on C's weights matters when interpreting an ablation. |

On fixed Dev-192, appearance alone yielded 30.86% AP and geometry alone 2.04%. Their sum reached 40.34%, historical SERVE 45.67%, and the additive variant 48.2351%. At a 1% inlier FPR ceiling the first four recovered 6,551, 4,552, 7,158 and 7,462 anomaly returns respectively. This is direct evidence for complementary rankings on this population. With retrieved identities and normal score scale controlled, genuine versus donor context gave a 2.79-point AP advantage in the archived C test. A refitted soft-assignment experiment did not establish that benefit. Unified reconstruction reached 35.1664% AP. Conditional density reached 0.1823% despite gradients in every role and strong normal context sensitivity. The independent physical contribution, the identity contrast and the failure of a single predictive objective motivate different parts of the design. None establishes that every historical verifier is indispensable. [Original and Gaussian controls](campaign.md) · [Reconstruction](verification.md) · [Reference interventions](templates.md) · [Transfer and seeds](rule-learning.md) · [Density and context strata](strong-templates.md)

Across the two retained R3 seeds, genuine identities exceeded compatible donors by 2.02 and 2.45 AP points; genuine contexts exceeded donors by 3.70 and 3.84 points. Restoring the historical physical computation raised the native model from 47.6619% to 49.8389% AP in a privileged-information diagnostic. These results motivate testing transferable physical and relational information under the native interface. [R3 interventions](template-learning.md) · [Physical restoration](rule-learning.md)

## Observations, normal support and the frozen host

For a single scan let $X=\{(p_i,I_i)\}$ contain the observed metric returns, with optional remission. The frozen semantic host supplies point-aligned features $F$ and logits $L$. The enhancement returns $(\arg\max L_i,s_i)$ in original slot order. A semantic mistake on an official STU inlier still has target zero for anomaly evaluation. Fit only on eligible real inliers. A valid fine-class annotation supplies additional supervision, while an unmapped inlier such as other-object still supplies normal coverage and correspondence.

The population-optimal ranking depends on $p(O\mid Y=1)/p(O\mid Y=0)$ for available observations $O$. Normal-only learning does not identify its numerator. The testable hypothesis is that a category outlier lacks an adequate semantic, physical or relational explanation among observed normal modes. Physical observations can improve the optimal decision if they carry information conditional on appearance. A trained model can still use that information poorly. Coverage of infrequent normal modes matters because an unusual known object remains an inlier.

## Independent observations and persistent normal templates

The appearance encoder starts with a fixed coordinate $a^0$ and adds a zero-initialized learned residual informed by native features, logits and their neighborhood. The geometry encoder receives raw center and neighboring returns. Fine surfaces, parts and regional structure contribute before scoring. Its input has no semantic class, feature or template prediction. The accepted GeometryTransfer used both native features and physical measurements. It belongs to the reference state. Marginal independence here describes input paths; the host itself saw the point cloud.

Let $t_m^A,t_n^G$ denote persistent normal modes. A normal explanation in one modality can be supplied by any one member of the union of its mode neighborhoods. Mode frequency is distinct from a mode's acceptance radius. The observed normal relation $P_0\subseteq\mathcal I_A\times\mathcal I_G$ can have multiple physical partners per appearance mode and vice versa. Typed and untyped modes remain available at deployment, including when the host predicts a different class.

For modality $j$ let $v_{im}^j=L^0_j(z_i^{j,0}-t_m^{j,0})$ denote the fixed coordinate difference in baseline metric units. Use an anchored absolute distance

$$
(d_{im}^j)^2=\eta_j\|v_{im}^j\|^2+
(1-\eta_j)\|L_j v_{im}^j+h_i^j-b_m^j\|^2,\qquad 0<\eta_j<1.
$$

The learned transform starts at identity and the query and mode residuals start at zero. This gives the initial Euclidean distance and the permanent bound $d_{im}^j\ge\sqrt{\eta_j}\|v_{im}^j\|$. With finite radii an arbitrarily distant anchor cannot be made an exact match by adjusting a token. This also constrains correction of a poor anchor. Independent normal initialization is a separate comparison.

## From template matches to four pointwise constraints

**Marginal coverage.** Fit a radius $\rho_m^j$ and a positive scale $\sigma_m^j$ on disjoint normal fit scans. Keep them fixed during gradient updates. The standardized distances and marginal minima are

$$
z_{im}^j=(d_{im}^j-\rho_m^j)/\sigma_m^j,\qquad
v_A=\min_m z^A_{im},\quad v_G=\min_n z^G_{in}.
$$

Each distance is compared with its own mode's tolerance. A nonpositive minimum means at least one admissible mode covers that observation. Absolute distances retain meaning even when every match is poor.

**Pairing.** Use the pairs observed together on normal returns. Compute

$$
u_P=\min_{(m,n)\in P_0}(z_{im}^A+z_{in}^G),\qquad
\Delta=u_P-v_A-v_G,\qquad v_\Delta=(\Delta-\rho_\Delta)/\sigma_\Delta .
$$

The restricted minimum gives $\Delta\ge 0$ even for signed standardized costs. It is zero exactly when an observed pair realizes both independent minima, including ties. A missing pair can reflect incomplete training coverage. Its cost needs a normal tolerance and its absence provides no outlier label.

**Context.** The center observations retrieve a joint event $J_i$. Compare the mass of precisely those identities under the acquisition-conditioned prior and the surrounding evidence,

$$
C_i=\log P_0(J_i\mid r_i)-\log P_\theta(J_i\mid c_i,r_i),\qquad
v_C=(C_i-\rho_C)/\sigma_C .
$$

Both probabilities sum over the same event. When context preserves the prior mass, $C_i=0$ even for a rare event. Keep direct center observations and identities out of the predictor that must infer that event. Keep the center in the main A/T/G interaction. Spatial overlap within the frozen host's receptive field can still create indirect dependence.

**Shared A/T/G interaction.** Appearance, spatially organized geometry and retrieved persistent normal modes supply queries, keys and values to shared residual attention blocks. Every role can read each of the three roles. The interaction can refine relation and event compatibility, while pre-interaction observations still supply the independent marginal tests. Spatial information reaches a return before its final compatibility calculation. A relative attention weight alone never establishes absolute normal support. Check the selective effect of genuine normal identity and context with matched interventions.

## Minimum support relaxation

Writing $v=(v_A,v_G,v_\Delta,v_C)$ over available evidence, the smallest relaxation that makes this return feasible is

$$
s_i=\min_{\xi\ge0}\|\xi\|_2\quad\text{subject to }v_j\le\xi_j,
\qquad \xi^*=[v]_+,\qquad s_i=\|[v]_+\|_2 .
$$

Each coordinate must be at least its own positive excess. The Euclidean norm increases on the nonnegative orthant, giving the unique minimizing relaxation. Every positive deficit contributes and a negative one cannot cancel a positive one. A zero score satisfies the available inequalities, which can have different template witnesses. Equal quadratic cost in standardized units is an inductive assumption. Correlation can count overlapping evidence twice, and many covered points can tie at zero.

For example, take allowed pairs $(1,1),(2,2)$ with zero tolerances and unit scales. With $z^A=(0.2,0.8)$ and $z^G=(0.9,0.3)$ the best paired cost is $1.1$, the gap is $0.6$, and neutral context gives $s=0.700$. With $z^A=(0.6,1.0)$ and $z^G=(0.5,1.0)$ the same paired cost has gap zero and $s=\sqrt{0.61}\approx0.781$. The linear sum of the two minima and gap would tie these returns. For the four-coordinate example $(0.9,0.6,1.1,-0.3)$ the score is $\sqrt{2.38}\approx1.5427$.

## Normal learning and gradients

Use $\phi_\tau(x)=\tau\log(1+\exp(x/\tau))$ during fitting. Its derivative is $\operatorname{sigmoid}(x/\tau)$, allowing covered returns to supply a gradient. The hard positive part above defines inference. The complete training family is

$$
\mathcal L=\lambda_d\mathcal L_{\rm disc}+\lambda_a\mathcal L_{\rm cover}
+\lambda_r\mathcal L_{\rm rel}+\lambda_s\mathcal L_{\rm support}
+\lambda_p\mathcal L_{\rm pres}.
$$

| Term | Normal observations and target | Connection to deployment |
|---|---|---|
| Discrimination | On mapped inliers compare covered classes with comparable evidence. Use cross-entropy on $-E_{ik}/T$, where $E_{ik}=\sum_j\phi_\tau(v_{ikj})^2$ uses class-compatible references. | Organizes the same measured supports that rank queries. Other known classes only compete as normal classes. |
| Coverage | Minimize the sum of smooth marginal excesses. Use compatible typed references for mapped classes where available and unrestricted normal coverage for untyped observations. | Trains the absolute distance and mode offset, even when relative class prediction succeeds. |
| Correspondence | In each direction maximize the total predicted mass of observed opposite-modality assignments. Also maximize the neighborhood predictor's mass on the true joint reference event. Average each term over its valid normal observations. | Directional predictions share deployed compatibility computations. The prediction path excludes its target, and target identities derive from fixed observed assignments. |
| Full support | Minimize $\sum_{j\in\mathcal W_i}\phi_\tau(v_{ij})^2$ on normal returns with available witnesses $\mathcal W_i$. | Supplies an explicit training signal to the complete decision. |
| Preservation | Penalize squared changes in the scaled distances between pairs of normal observations relative to the anchored initial metric. | Constrains distortion of the initial representation under joint learning. |

Fixing the support scales, organizing distinct normal classes and grounding the relation targets in observations limit several ways to minimize normal loss by collapse. None establishes the unknown distribution. For $s_i>0$ on a stable retrieval branch, $\partial s_i/\partial\theta=s_i^{-1}\sum_{v_j>0}v_j\,\partial v_j/\partial\theta$. Hard selection sends gradients through selected values. Sparse updates, unused modes, self-copying and zero-score ties require inspection on data. A connected computation graph alone says little about the quality of learning.

## Reference initialization and the interpretation of a comparison

The accepted model is Native R3 with spatial attention and a learned connected-surface readout. Preserve its native encoder, reference ordering and distances, local verifier, neighborhood, calibrated channel values and component readout as one exact reference state. Compare intermediate arrays, slots, semantics and scores on identical observations. The historical pre-native SERVE models also used internal host observations. Exact historical equality on their original inputs does not imply those observations can be recovered from the native interface.

The transition to the candidate carries forward the accepted first-view appearance transform in the reference-initialized route. The relaxation state uses pure physical coordinates, fresh normal template organization and the specified nonlinear readout. These changes can affect point ranking before any updates. Measure the enrolled, zero-update state separately from the accepted reference and the trained candidate. A zero-update comparison measures the combined transition. A matched control that changes only the readout is needed to attribute a difference to the readout alone. The independent route can fit and deploy using the frozen semantic host and normal observations without any historical enhancement checkpoint.

## Implemented first candidate

The reference-initialized appearance anchor copies the accepted detail transform, embedding and appearance adapter. Its 48 coordinates use the native feature together with the original center XYZ, remission and voxel offset. This is an explicit inherited dependency. The independent alternative fits a whitened native feature/logit projection on enrollment scans. In both cases a learned residual also sees neighboring semantic features. The physical path uses only measured returns. Its fixed 32-coordinate anchor describes offsets, spreads, cross-covariances and remission. Its learned point attention pools fine information into parts and regions, then propagates back to the query. It uses up to 16 other returns at each of three resolutions, from raw points and representatives of 0.35 m and 1.4 m voxels. These voxel sizes set the sampling resolution. Actual metric neighborhood extents vary with return density. Hierarchical point processing motivates this design; the implementation uses metric neighbors. [Point Transformer V3](https://arxiv.org/abs/2312.10035)

| Fit role on sequence 206 | Scan assignment | Observations |
|---|---|---|
| Enrollment | 45 scans in temporal blocks with index modulo 7 equal to 0 | 1,024 sampled eligible returns per scan |
| Support-scale estimation | 45 scans in blocks with index modulo 7 equal to 1 | 1,024 sampled eligible returns per scan |
| Gradient updates | Remaining 225 fit scans | 4,096 eligible returns per scan |
| Read-only normal probe | Existing 35 scans ending in 9 | 4,096 eligible returns per scan |

The temporal block index is the original frame index divided by ten with floor division. Each 1,024-return sample is drawn deterministically from the frame's fixed 4,096 queries. Scans assigned to the four roles are disjoint. Adjacent frames can observe the same scene, and both the frozen host and inherited weights have historical exposure to sequence 206. The protocol's sequence-201 calibration is separate from fit-only template and scale estimation.

Each of the three reference banks has 512 identities, matching the accepted reference's nominal capacity. Normal coverage after re-enrollment still needs measurement. Within mapped and untyped groups allocate representatives by square-root count. Choose distinct actual returns near the fitted centers in each role's own coordinates. Edges record unrestricted and class-compatible co-assignments observed on the same returns. Range quartiles and half-count smoothing establish a positive acquisition prior over joint identities. The anchored metric uses $\eta=1/2$ and $L=I+W/(1+\|W\|_F)$. q95 with the higher empirical convention is the radius. Fit a mode-specific interquartile spread where at least 20 scale scans contribute and spread is positive. Otherwise use the pooled role calibration. For a nonconstant pooled distribution with zero IQR the fallback is its population standard deviation. A constant pooled coordinate supplies no standardized witness. Its availability is recorded.

Three shared 96-channel, four-head blocks process the full observation, each single-modality source and the blind context. Each view retrieves its own template inputs. The directional predictors use their source and range. The appearance-to-geometry predictor also excludes the transferred center detail used by the inherited marginal. The blind view excludes the center and the union of the three measured central patches by return identity. It retains acquisition range and surrounding native features, whose host receptive fields may overlap the query. At inference, top-four joint event retrieval combines anchored joint distance, shared center/template compatibility and the two conditional log probabilities at each exemplar's observed endpoints. The pairing gap itself enumerates all observed edges. It uses neither a top-four approximation nor a learned probability penalty.

The correspondence targets are fixed before gradient updates. Each directional target is the opposite modality's nearest anchored exemplar on that real return. The blind predictor learns the four nearest anchored joint identities. At deployment the learned observation selects the event at which the prior and blind distribution are compared. The full center stream receives retrieved template tokens; training it to predict those supplied tokens would allow copying. Shared directional and context computations train the shared attention and projection without that target. Hard event selection routes identities and has no derivative with respect to the ordering itself.

The five objective coefficients start at one. The softplus temperature is 0.5 and the class-energy temperature is one. All covered classes use the same available marginal and pairing evidence for class discrimination. Class-specific context masses are undefined in this recipe, so context enters the full support and relation losses. These fit choices define a reproducible first comparison. Their scientific value, normal generalization and ranking performance remain open.

## From point scores to pooled AP

Dev-192 pools 8,450 positive and 18,896,229 normal returns. Let $R$ and $F$ be their respective fractions at or above a threshold. Precision is $R/(R+\kappa F)$ where $\kappa=N_-/N_+\approx2236.24$. At distinct descending score thresholds $l$, let $T_l,F_l$ be *counts* of cumulative true and false positives. The official non-interpolated AP, including ties, is

$$
\mathrm{AP}=\frac{1}{8450}\sum_l(T_l-T_{l-1})\frac{T_l}{T_l+F_l}.
$$

Without ties this reduces to $8450^{-1}\sum_k k/(k+b_k)$, where $b_k$ counts normals before positive $k$. The accepted model measured 48.0015% AP and 98.7898% AUROC. At the three inlier false-alarm ceilings its recovered positive counts were 3,728, 5,305 and 7,263 for 1,889, 18,896 and 188,962 false alarms. The strict threshold missed 4,722 anomaly returns. Of these, 4,074 had host predictions pole, road or sidewalk. Of the 1,889 false alarms, 1,114 had host predictions person or pole. These strata describe host predictions. They cannot supply training weights, thresholds or unknown-class identities.

As a mathematical example, suppose thresholds achieve cumulative counts of at least 4,225, 6,760 and 8,027 positives with at most 300, 1,000 and 3,000 false positives respectively. Lower-bound each positive's contribution by $k/(k+b)$ using its segment's cap $b$ and drop the remaining nonnegative terms. The resulting bound is **76.3520% AP**. Grouped ties obey the bound when the specified counts can be attained at thresholds. A separate operating-point illustration needs 6,760 detections with at most 1,192 false positives for 80% recall at 85% precision. Neither calculation is an observed or forecast candidate result.

The readout is 1-Lipschitz in $v$. A uniform vector error at most $\epsilon$ implies a score error at most $\epsilon$, so any ideal outlier/inlier margin exceeding $2\epsilon$ preserves its ranking. This gives $R_\theta(t)\ge R^*(t+\epsilon)$ and $F_\theta(t)\le F^*(t-\epsilon)$. Substitute these two bounds into the precision formula whenever its denominator is positive. If at least 70% of positives outrank every normal, AP is at least 70%. The ideal margins, approximation error and attainability of those conditions remain unmeasured.

## Implementation checks before research

On sequence 206 probe frame 000009, the accepted checkpoint produced identical bytes before and after the change for all 124,741 observed returns. The comparison against source revision `36f23ca` included both marginal distances, joint distance, retrieved identities, local verifier output, neighborhood indices, spatial score, connected-surface inputs, final scores, native predictions and slot order. On 128 fixed queries from that frame, the candidate's inherited first-view appearance coordinate matched all 48 reference coordinates bit for bit. Both learned coordinate residuals were zero at the handoff.

The regression suite checks per-identity standardization, the anchored lower bound, the equal-joint-cost counterexample, and exclusion of center and target-modality information from their respective predictors. An isolated synthetic CLI fixture exercised enrollment, all five losses, checkpoint export and continuation. Two uninterrupted optimizer updates and one update followed by a resumed update produced identical model, optimizer and sampling states. These are implementation checks. The accepted reference's historical result remains the only measured result for the two current model states.

## Research status and decisive comparisons

The research objective is 70% AP on the fixed development population. The candidate has no measured AP. Autonomous research is paused. Future authorized comparisons should distinguish effects of the structural transition, inadequate optimization, poor normal coverage, deficient raw physical information and failure of the complementary-support hypothesis itself. Use independent versus joint supports, genuine versus matched donor context and reference events, partially frozen versus joint learning, and inherited versus independent initialization as appropriate to the question. Evaluate entire candidates with the fixed evaluator. Confirm any success with a second training seed and investigate true/false alarm exchanges, template coverage, parameter updates and cost.

The 315 source fit frames are correlated. Their point count overstates the number of independent normal scenes. An outlier indistinguishable from normals under all available observations can satisfy every support constraint. Better normal learning can still worsen the unknown ranking. Cross-host and cross-sensor generalization remain open and outside the current campaign.
