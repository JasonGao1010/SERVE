# ATG-Transformer

**ATG** stands for Appearance, Template and Geometry.

**Research question.** Can a known class jointly explain the appearance and the observed physical shape of a LiDAR return? When neither observation alone looks unusual, does their pairing rule out every supported normal explanation?

A distant pedestrian predicted as a cyclist remains an inlier. An unfamiliar object confidently predicted as a car remains an outlier. A missing shape measurement supplies no contradiction. A clearly observed shape that conflicts with every plausible appearance match can supply one.

**Design proposal.** Learn a distribution of real paired observations for each supported normal group. Let attention predict the next measurement from the remaining plausible templates. Keep both the predictive probability and the posterior template weights. Test each normal explanation for unusual appearance, unusual geometry and unusual pairing. Require evidence against every supported group before giving a point a large anomaly score.

**Preservation principle.** Any hand-designed rule is open to revision. Before removing an implementation, demonstrate that its replacement preserves the discrimination it provides.

**Decision.** The [implementation](train.py) must match the analytic probabilities in its own inference path. Measure pooled STU AP at zero neural updates before considering joint training. An AP below **20%** calls for revisiting the design or the initialization. This empirical prerequisite supplies no gradient and no fitting target. The original SERVE paper supplies the performance reference. Its anomaly parameters, scores and training decisions are unnecessary for this design.

**Current status.** The [zero-update design review](#design-review-after-the-first-zero-update-pilot) found 0.2315% AP for the proposed detector and 18.4215% for a continuous host statistic on the same 19 files. Full initialization is incomplete. No training has started. The steps and diagrams below describe the measured design. The proposed revision in the review has not been implemented.

**The proposed computation in five steps**

1. Keep one query per real return. Encode the complete center feature and class vectors, then measure signed reflectance and depth changes on the same neighboring rays.
2. Use spatial attention on outer rays and separate masked prefix attention in A and G. Predict symbols before revealing them. Normalize predictions over measurement outcomes.
3. Compare every supported group. One center template explains the return. Each direction can retain that explanation or choose a local paired template. Normalize posterior weights over templates and keep their log normalizer.
4. Pool three likelihoods for each group, $U_c$ for A, $V_c$ for G and $J_c$ for their joint observation. Compare each joint law against four normalized alternatives. Share part of the reference across groups to limit the veto of an overly broad class.
5. Initialize with measured normal frequencies. Learn by proper prediction in both stream orders, with explicit protection against rare normal underprediction. Choose checkpoints on normal validation only. Measure AP separately.

**Earlier normal-data evidence.** The eligible STU and Panoptic-CUDAL training drives jointly cover all 19 mapped groups. On a second small training sample, real local pairings improved conditional prediction in all 20 scans. A single center class score gave mixed results in the first check. Under a restricted model where the only change is broken local pairing, even the optimal ranking has an AP upper bound of about 34.36% for the target pilot tables at the archived prevalence. This is why the design preserves direct semantic, geometric and center-to-shape tests. Neither that upper bound nor the sufficient conditions in Section 5 predict ATG performance.

![ATG-Transformer inference for one LiDAR return](assets/atg.png)

[Editable overview](assets/atg.tex) · [QKV block diagram](assets/attention.png) · [Attention equations](#the-transformer-block-tensor-by-tensor) · [Training diagram](assets/learning.png) · [Training design](#6-initialization-learning-and-model-selection) · [Normal-data checks](#what-real-normal-measurements-support) · [Limits and failure tests](#7-what-could-still-defeat-the-model)

## Design review after the first zero-update pilot

**Decision.** Pause at initialization. The sampled detector achieved **0.2315% AP**. The frozen host already contained an appearance statistic with **18.4215% AP** on these points. The immediate design problem is to preserve that ranking and determine when a geometric contradiction is credible. Neither score establishes the requested 20% on the full evaluation. No neural update has been made.

### What was actually measured

The pilot used all 449 STU 206 scans for the weighted alphabet and scaling. Within 206 and drive 30, and the first 352 frames of drive 31, take the first frame reaching the maximum mapped count for each represented class in each drive and fold. Include frames 0 and 224 of 206 and frame 0 of drives 30 and 31. The union has 63 frames (31 target, 17 from 30, 15 from 31), 209,351 sampled returns, 62 nonempty banks and 195,324 opposite-fold queries. The center parents, enrollment and scalar fits used that pool. A center was eligible as a query only with opposite-fold support. This coverage sample overrepresents some rare observations. It is distinct from the full plan in Section 6.

For each of the 19 STU validation drives take file $\lfloor n/2\rfloor$ in zero-based frame order, before opening validation labels. All 19 files passed the official inclusion rule. Across 1,515 positives and 1,887,484 negatives the prevalence was 0.0802%, AUROC was 77.70% and FPR95 was 60.01%. The first positive ranked 977th. Replaying the detector for diagnosis recovered identical scores for every in-range return. The independent positive-rank calculation agreed with the official AP. These are exploratory results on a development-exposed sample. Do not compare them directly with full-release SERVE AP or treat them as a forecast for the complete ATG bank.

| Fixed measurement or control | Pooled AP (%) | Positives in top 1,000 |
| --- | ---: | ---: |
| Continuous host ambiguity, as used for the two-view choice | 18.4215 | 361 |
| Lowest host prototype energy alone | 4.7191 | 127 |
| Same ambiguity formula on 206 within-bin means | 3.1412 | 76 |
| First 19 symbols, best-class negative log mass | 2.0091 | 15 |
| First 19 symbols, proposed $D_{A,19}$ | 0.4272 | 0 |
| Full A alone, $\min_c a_c$ | 0.8366 | 0 |
| G alone, $\min_c g_c$ | 0.2017 | 0 |
| Separate classes, $S_{\rm separate}$ | 0.6467 | 0 |
| One shared class, $S_{\rm class}$ | 0.3449 | 0 |
| Local evidence, $S_{\rm local}$ | 0.1942 | 0 |
| Shared reference with $J_c=U_cV_c$, $S^\times$ | 0.3951 | 1 |
| Complete shared reference and paired law, $S$ | **0.2315** | **1** |

All controls use the same point identities and float32 export. For the tied best-class log-mass cutoff the count uses stable file order. AP always groups equal scores. The within-bin reconstruction uses the sampling-weighted training mean of each channel and bin, followed by the unchanged continuous ambiguity function. Its loss demonstrates sensitivity to this quantization and reconstruction. It gives no upper bound on other decoders of the bins. The subsequent probability ratio changes the statistic as well. The differences are not additive causal effects.

The ambiguity control beat $S$ on 17 of 19 individual frames. The product control beat $S$ on 18 of 19. The latter comparison preserves every class marginal, recomputes all terms affected by $J_c$ and removes dependence within each class after averaging over its banks. The class mixture can still induce dependence. It does not isolate the value of storing real templates. Pairing can help predict normal returns and still hurt the ordering of unknowns. No control was used to tune a parameter.

### How a strong false alarm is produced

The highest score occurred at drive 169, frame 355, original slot 120669. This is a labeled inlier at 7.27 m. All 16 inner ray addresses were populated. The median absolute difference between their ranges and the center range was 5.01 m. Thirteen had $|g|\ge8$. Angular proximity alone cannot establish a shared physical surface. This example does not identify the object's true fine class. The [STU annotation protocol, Section 3](https://arxiv.org/pdf/2505.02148#page=4) groups inliers for anomaly segmentation. Only the binary evaluation semantics are used here.

| Candidate group ID | Appearance $a_c$ | Geometry $g_c$ | $a_c+g_c$ | Final class test |
| --- | ---: | ---: | ---: | ---: |
| 16, best A | −0.657 | 60.431 | 59.774 | 74.039 |
| 13, best G | 74.721 | −0.659 | 74.062 | 93.092 |
| 14, best independent product within a class before sharing | 55.003 | 3.803 | 58.806 | 65.632 |
| 15, best final explanation | 57.988 | 6.153 | 64.141 | 64.736 |

The separate minimum was −1.316. Requiring one class raised the control to 58.806. Even the product control with reference sharing scored 59.175. Restoring pairing raised the deployed score to 64.736. The highest-scoring true unknown reached only 27.655. The class constraint alone can dominate the decision for a point.

Across the 999 negatives among the top 1,000, the median $S_{\rm class}-S_{\rm separate}$ was 19.464 nats. It was 0.065 over all negatives and 1.913 over all positives. A total of 881 of the 999 had every ray present, and 337 had at least eight very large slopes ($|g|\ge8$), compared with 56,447 of 1,887,484 negatives overall. These tail-conditioned descriptions motivate checking whether rays belong together. They do not identify occlusion or establish causality. A missing-ray mask alone cannot resolve the conflict.

### What BEVFormer actually does

[BEVFormer, Sections 3.1–3.5](https://arxiv.org/pdf/2203.17270#page=4) assigns one spatial encoder query to each metric grid cell. The [detection head](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/dense_heads/bevformer_head.py#L135-L164) has separate object queries. At each encoder layer the same cell state receives two kinds of evidence.

1. **Align the memory.** Ego motion gives an initial correspondence to the preceding BEV. The [temporal module](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/temporal_self_attention.py#L190-L272) uses the current query and historical content to predict offsets and weights. It normalizes over scales and samples within each time source, then averages the two returned messages. A single-scan ATG model has no such temporal observation.
2. **Constrain the search.** Lift the cell to several heights and [project those locations](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/encoder.py#L118-L146) with known calibration. Positive depth and image bounds determine candidate views. An in-bounds projection establishes a candidate correspondence. It does not resolve occlusion or prove object identity.
3. **Read and refine.** As in [Deformable DETR, Eqs. 2–3](https://arxiv.org/pdf/2010.04159#page=6), the [implemented spatial operator](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py#L323-L372) projects the query to offsets and weights. For one head and one hit view its form is

$$
\Delta_{p\ell k}=[W_\Delta q_p+b_\Delta]_{\ell k},\quad
\alpha_{p\ell k}=[\operatorname{softmax}_{\ell,k}(W_\alpha q_p+b_\alpha)]_{\ell k},
$$

$$
m_p=\sum_{\ell,k}\alpha_{p\ell k}\,
W_VF_\ell\!\left(\Pi(p,z_k)+\Delta_{p\ell k}/(W_\ell,H_\ell)\right).
$$

Here $k$ includes the height assignment and the projection is in normalized image coordinates for a fixed camera. The projected addresses and learned offsets play the role of choosing where to read. There is no dense content-key dot product across all pixels in this operator. The implementation [averages over hit views](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py#L162-L175). The [base configuration](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/configs/bevformer/bevformer_base.py#L78-L148) uses six encoder layers with residual updates and normalization after temporal attention, spatial attention and the FFN. Its detection supervision includes class and box errors. In [Table 5](https://arxiv.org/pdf/2203.17270#page=10) the spatial-only local, fixed-point and global variants report 37.5, 35.1 and 32.5 mAP respectively on nuScenes validation. The global version also changes the grid and feature scales to fit memory. This is evidence from supervised detection with different resource constraints. It supplies no estimate of STU anomaly AP.

**Initialization matters.** In the [spatial attention initializer](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py#L253-L271), the offset weights start at zero with a directional pattern in the bias. The attention logits start equal, so sampled values already enter the result with uniform weights within a head and view. Value projections are active. A change in an accessible image feature can affect the query before optimization. The transferable idea is to give the initial read a useful address and a live value path. BEVFormer uses learned projections with conventional random initialization and supervised losses. These choices cannot establish a strong normal-only initialization for ATG.

[Point Transformer, Eq. 3](https://arxiv.org/pdf/2012.09164#page=4) retains a state at each point and uses relative position in both weighting and value transmission. The current ATG spatial block already does part of this for the outer eight returns. The unresolved question concerns which **inner** measurements can legitimately contradict the center's class.

### What an ATG query actually reads

The [implemented model](train.py) uses width 64, four heads of width 16 and pre-LayerNorm attention with a residual feed-forward block. Its attention logits divide by $\sqrt{16}=4$. The symbol head uses four-dimensional keys, hence a divisor of two. The roles change across modules.

| Computation | Query | Keys and values | What is normalized or pooled |
| --- | --- | --- | --- |
| Spatial | Center acquisition and inner ray addresses | Eight outer returns. Relative coordinates also bias logits and modify values. | Softmax over present outer returns, or one empty token if none exist |
| A or G prefix | Next channel address, shifted inputs and spatial context | Causally visible states in the same stream | Self-attention over prefix positions, then predicted probabilities over symbols |
| Template pool | Group, domain and root or slot identity | Enrolled symbols and their frequency summaries | One summary per mode via attention over the donor's tokens |
| Prior and retention | Spatial state plus group and block | Mode summaries provide keys. Emission distributions supply the predictive content. | Softmax over supported modes for the prior. A sigmoid chooses the relative mass of the two slot predictors. |
| Observed evidence | Accumulated observed prefix | Each surviving mode's predictive law | Bayes weighting by prior times likelihood, retaining the log normalizer. The final decision minimizes the rejection score over groups. |

The last row is a legitimate probabilistic read. At zero updates it carries the entire data-dependent interaction between the measured center and the geometry, given the fixed acquisition context. The learned projections in the earlier rows have no influence on the score at this point. For a correction $u=Wf_\theta(x)$ with $W=0$, $\partial u/\partial\theta=W\,\partial f_\theta/\partial\theta=0$. The first gradient can reach $W$ while leaving the hidden attention weights unchanged. The same argument applies to the zero query projection in a query-key dot product. Replacing pre-LayerNorm with post-LayerNorm or adding depth behind these projections cannot repair the starting ranking.

On 64 real normal queries from STU 206 (frames 0 and 224), CUDAL 30 and 31 (frame 0 each), the full neural path and the compiled lookup had the same winning group and identical float32 scores. The largest unrounded score difference was $8.53\times10^{-14}$. Backpropagating the mean training loss without an optimizer step produced nonzero gradients for exactly six of 125 parameter tensors. Those six were the two prefix outputs, the prior, retention and domain queries, and the emission bias projection. The remaining 119 had zero gradients. These measurements verify the first-step argument on this batch. They say nothing about gradient quality after the output projections change.

### Where the current ATG argument fails

- **The first statistic loses a useful ordering.** The continuous host measures relative strength across classes at the same return. The new first stage measures the rarity of a vector of quantized scores relative to a broad alternative. Two vectors inside the same cells at the same conditioning stratum give identical first-stage masses while their continuous class contrasts can differ. The bound $S\ge D_{A,19}-\log(8/\beta)$ in Section 4 protects a lower bound on the new statistic. It neither recovers the old contrast nor limits how far normal points can move up.
- **The main attention state answers a different question.** The two causal streams predict the next scalar symbol. The prior and retention queries see acquisition features and class identity. Observed A can reweight the latent posterior used for G, so there is genuine interaction. But after marginalizing local A, all center-to-shape information within a bank must pass through at most four roots. The model bound $I(A_0;G\mid c,h,\mathrm{bank})\le\log 4$ follows from this conditional independence. Whether that limit binds in real data is unmeasured.
- **The experiment tests an empirical initializer.** With all final corrections zero, changing an internal attention matrix leaves the score unchanged. The measured ranking therefore tests the input representation, probability tables, fitted gates and readout. It cannot establish how well trained attention would work. The fitted retention gate mixes two predictors of a visible pair. It never abstains from scoring that pair.
- **Correct probability algebra does not identify semantic OOD.** A proper normal loss can identify the observable normal law under its assumptions. AP depends on the unknown law as well. The chosen reference favors particular departures. Its normalization supplies no evidence that those departures resemble real unknown objects. [Ren et al., Section 2](https://arxiv.org/pdf/1906.02845#page=4) illustrate why background statistics can dominate likelihoods. The particular ATG reference needs its own empirical justification.

### A smaller next hypothesis, pending a design decision

Use the continuous host as an exact control before replacing its interface. This step re-expresses the existing score as a class projection. It involves no learned retrieval and does not equate uncertainty with OOD. Let $z_i$ be its 19 negative energies, $Q_i=z_i$, $K_c=e_c-\mathbf{1}/C$ and $\tau=0.1$ from the fixed host. Then

$$
r^0_{ic}=Q_i^\top K_c=z_{ic}-\bar z_i,\qquad
S_A^0(i)=-\tau\operatorname{LSE}_c(r^0_{ic}/\tau)
=\bar z_i-\tau\operatorname{LSE}_c(z_{ic}/\tau).
$$

The equality holds in real arithmetic. On 179,626 sampled normal centers from the first 206 shard, explicit matrix centering differed from the host by at most $5.33\times10^{-15}$ in float64. Yet 448 values rounded differently at float32 and 30 stable sorted positions changed. To preserve ties, evaluate $\bar z_i-\tau\operatorname{LSE}_c((z_{ic}+\delta_{ic})/\tau)$ in the host's original operation order. At $\delta=0$ that expression matched the original scores exactly for all 179,626 centers.

Retain the continuous 72-vector and the entire score vector. Keep a persistent state for **each return and candidate class**. Use class-specific paired donors as memory. A spatial read should address actual returns in the point's physical neighborhood, carry relative XYZ and ray offsets in the values, and distinguish absent evidence from incompatible evidence. A template read should use continuous appearance and context to retrieve a donor's **corresponding** geometry. Preserve the absolute fit as well as the relative attention weights. Pure softmax is invariant to an equally bad shift of all matches.

For a testable conditional prediction, let $q_{ic}$ encode the available appearance and context. Keys describe the observed appearance of real class-$c$ templates. A value is a predictive law of the associated geometry. For normalized donor priors $\pi_{ck}$ use

$$
w_{ick}=\operatorname{softmax}_k\!\left(\log\pi_{ck}+
q_{ic}^{\mathsf T}k_{ck}/\sqrt d\right),\qquad
P_c(g\mid a,h)=\sum_k w_{ick} V_{ck}(g\mid h).
$$

At zero training, observed donors and measured conditional laws must supply the memory. Compare to a class-and-context predictor that cannot read A. Under true conditional laws the expected log-prediction gain is $I(G;A\mid c,H)$. This tests cross-modal prediction, while a matched direct-table control tests whether a template representation adds anything. Keep the scored G out of the query if asserting a normalized prediction. The full-scan host may already encode G. A claim of blind reconstruction requires a visible-only host or a genuinely separate observation.

Let $\delta_{ic}$ denote an independently justified correction in support units. The proposed class readout has the identity

$$
S_\delta=-\tau\operatorname{LSE}_c((r^0_{ic}+\delta_{ic})/\tau)
=S_A^0-\tau\log\sum_c \alpha^0_{ic}e^{\delta_{ic}/\tau},
\qquad \alpha^0_i=\operatorname{softmax}_c(r_i^0/\tau).
$$

Consequently $-\max_c\delta_{ic}\le S_\delta-S_A^0\le-\min_c\delta_{ic}$. Bounded changes preserve the order of pairs whose original gap exceeds the sum of their change bounds. At $\delta=0$ this is an appearance-only control. A complete initializer must show contributions from T and G before any gradient update. A softmax classification loss alone cannot learn the absolute correction since adding the same scalar to every class leaves that loss unchanged but moves the rejection score.

A candidate correction is $\tau\log[P_c(g\mid a,h)/B(g\mid h)]$ with a positive, separately motivated reference. This requires testing. If one allows an appearance-dependent denominator and sets $B(g\mid a,h)=\sum_c\alpha^0_{ic}P_c(g\mid a,h)$, the sum in the logarithm is identically one and the entire correction cancels. If the reference explains unusual geometries as poorly as every class does, geometry can lose its independent rejection power. The proposed readout has no inherited unit-expectation guarantee from Section 4.

**Observational reliability.** The absolute geometry test and reliability of a conflicting neighborhood remain open design questions. One testable observation model mixes the matched law with a nuisance law, $P_c^{\rm obs}=\rho_i P_c+(1-\rho_i)B$. With $0\le\rho_i\le1$ determined before seeing the scored measurement, this is normalized. Its log ratio is $\log[1-\rho_i+\rho_i P_c/B]$. For $\rho_i=0$ it is exactly neutral. For $\rho_i<1$ the penalty against a class is bounded below by $\log(1-\rho_i)$. A gate computed from the very depth discrepancy it scores can violate normalization. It would need a joint observation model or an explicit renormalizer. The decomposition into reliability and conditional shape is generally unidentifiable without further information, so an unconstrained learned gate alone would not resolve this.

**Next decision.** Keep the existing model as measured negative evidence. Require the deployed neutral setting to match the host scores on the same points. Then measure whether same-donor conditioning improves normal prediction over matched controls without recreating the high-scoring normal tail. Use normal training folds for fitting. Keep these 19 exposed files out of parameter selection. No full run or architecture replacement follows from this review.

## 1. The task and the evidence available

Let $Y=\mathbf{1}\{y\notin\mathcal K\}$ denote true semantic OOD membership. Use the benchmark's annotation for $Y$ on eligible returns. A host prediction, confidence value or surface shape never defines $Y$. The unit of prediction is one original return, and the unit of the main evaluation is the pooled list of eligible returns.

### Concrete constraints from the original STU setting

The [STU paper](https://arxiv.org/pdf/2505.02148) distinguishes inliers, outliers and ignored points. The [original reader](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L99-L119) reads the low 16 label bits. A nonzero XYZ position identifies a return. Restrict scoring to 2.5 through 50 m inclusive. Ignore raw 0, count raw 2 as OOD and count other recognized labels, including raw 1, as normal. The [evaluator](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/vendor/stu/compute_point_level_ood.py#L16-L64) retains scans with at least five eligible outlier points. This conditions the evaluation population on the presence of anomalies. It cannot estimate false alarms per ordinary driving hour.

The [paper manifest](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/data/validation.json) yields 1,960 eligible scans, $N=193{,}792{,}470$ normal returns and $P=87{,}499$ anomalous returns. Thus $N/P=2214.80$ and $\rho=P/(N+P)=0.04513\%$. This prevalence describes the evaluation. Never use it to set parameters or infer which input scans to process.

The [archived original validation run](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/reference/result.json) reports 50.51% AP, 99.09% AUROC and 3.55% FPR95 on 1,960 STU scans. Compare variants on identical scans with the same evaluator. This is a development-exposed reference. The 20% initialization threshold is separate from the question of retaining this performance.

The [archived normal reader](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L188-L239) and [sequence assignment](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/prepare.py#L538-L545) use drive 206 for fitting and 201 for calibration. The following counts separate the archive's nonignored population from the eligible **fine-class** targets of the new design.

| Training release | Native scans | Archive binary convention in range | Mapped to 19 groups | Fine classes absent |
| --- | ---: | ---: | ---: | --- |
| STU 206 | 449 | 54,631,044 | 53,041,430 | Bicyclist, parking |
| STU 201 | 682 | 49,210,221 | 49,140,080 | Motorcycle, other vehicle, bicyclist, motorcyclist, other ground |
| Panoptic-CUDAL train | 14,688 | Separate taxonomy | 1,230,694,762 | Motorcycle, motorcyclist |

**Labels have two roles.** For STU anomaly evaluation follow the [official point evaluator](https://github.com/kumuji/stu_dataset/blob/main/compute_point_level_ood.py) and [low-bit decoder](https://github.com/kumuji/stu_dataset/blob/main/utils/common.py). For normal **fine annotation** follow the [authors' training map](https://github.com/kumuji/stu_dataset/blob/main/Mask4Former3D/conf/semantic-kitti.yaml) and [SemanticKITTI map](https://github.com/PRBonn/semantic-kitti-api/blob/master/config/semantic-kitti.yaml). In particular 1 in the binary evaluation is an inlier, while the fine training map ignores 1, 52 and 99. The 314,838, 123,926 and 1,150,850 such returns in 206 respectively receive no fine supervision. The same restriction covers 70,141 in 201. Never manufacture a catch-all normal template from them. Map 60 to road and moving codes to their mapped categories. Zero is ignored. An anomaly label is never a target for fitting.

**Which sequences may contribute.** The [Panoptic-CUDAL release split](https://omnomnom.vision.rwth-aachen.de/data/panoptic-cudal/CUDAL_README.md) lists 30, 31, 32, 36, 40 and 41 for training and 34 for validation. The [STU paper, Sec. 4](https://arxiv.org/pdf/2505.02148) describes six training sequences. The [CUDAL paper](https://arxiv.org/pdf/2503.16378) describes five in its experiments. The STU training configuration above enables five, leaving out 32. The proposed expanded setting uses all six released training sequences. Report the five-sequence control separately. Keep 34 out of fitting. The model uses one LiDAR scan at inference. Only acquisition type, here STU or CUDAL, is an observed domain flag. Never condition the detector on the sequence number, frame identity, ground-truth instance or pose.

| Data | Proposed use | What stays out |
| --- | --- | --- |
| STU 206 and the six source drives | Fit alphabets, paired banks, conditional predictors and shared attention. Preserve the target and source identities during fitting. | No validation points, no output of a previous anomaly model. |
| STU 201 | Normal validation of the deployed mixture, including 411,739 parking points. Section 6 specifies the use for checkpoint choice. | No enrollment, gradient, bin, normalization or prior fit. This use differs from the archive's calibration role. |
| CUDAL 34, 2,500 scans | Report source transfer on mapped normal targets with the chosen model. | No tuning on this drive. No assumption that unmapped points are OOD. |
| STU anomaly validation and private test | Score every input without label access. Use labels only in the evaluator where available. | No fitting, selection, score rescaling, adaptation, reference updates or test-set mining. |

**Read a scan before selecting supervision.** Resolve the native export, drop zero XYZ slots and keep the inverse slot map. For 201 use the final 131,072 native slots of the repeated export after checking the record. For CUDAL the [local reader](prepare.py) verifies equal XYZ, equal packed annotations and matched integer readings at scales 4,000 and 3,500 for a duplicated half. Take the second copy in those 26 scans. The equality test on annotations is an integrity check. It must never select semantic inputs. There were no additional ambiguous repeated XYZ slots in range and all 14,688 resolved scan byte strings had distinct digests. These checks do not establish independent scenes.

Run the fixed host on **all** nonempty native returns. Use the range and training labels only to select centers for losses and enrollment. Filtering out unmapped returns before the host would alter its input. An ignored point can remain an observed neighbor without receiving a target. This is normal-only supervision on released training scenes. It cannot establish semantic purity of every unlabeled context point.

| Fine group | 206 | CUDAL train | Consequence |
| --- | ---: | ---: | --- |
| Bicycle | 596 | 72 | Only 18 source frames contain the bicycle label. |
| Motorcycle | 3,988 | 0 | Preserve target support. |
| Person | 24,881 | 30,722 | Separate pedestrians from riders. |
| Bicyclist | 0 | 30,724 | Only source examples establish this fine group. |
| Motorcyclist | 1,705 | 0 | Target only, a single nonzero ID. |
| Parking | 0 | 3,151,638 | A real test of source-to-target coverage on 201. |
| Vegetation | 11,900,778 | 391,960,920 | Naive point concatenation would heavily favor this source class. |

The union covers all 19 mapped groups $c\in\mathcal C$. The source is over 23 times larger by mapped points. In 206, bicycle, other vehicle and motorcyclist each have just one distinct nonzero recorded instance ID within their class. The 449 poses trace about 97 m. Across the six source drives, 42 sequence-local nonzero IDs occur with more than one mapped class. Neither point counts nor repeated IDs are counts of independent objects. Do not use these IDs as cross-class positive pairs. Audit overlaps by drive, class and ID, and report missing cross-drive support directly.

The count recipe uses the [archived coverage records](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/data/stu-coverage.json.gz) filtered to the 1,131 native `normal_stu` training records and all six local CUDAL training inventories, with the 2.5–50 m center mask and the same zero-based 19-way map. The fixed [scan adapter](prepare.py) exposes all 449 frames of 206 and all 682 frames of 201 in their respective roles. The proposed experiment also needs the **206-only** control using its 17 supported groups. A change in support changes the detector. An AP difference against that control alone would conflate more data with a better model.

### What an ideal detector can know

Let $X$ denote everything available to the detector, with conditional laws $P_0,P_1$ under the two labels. Write $p_0,p_1$ for densities relative to a common measure. A threshold attaining recall $r$ and false positive rate $f$ has precision

$$
\operatorname{Prec}(r,f)=\frac{\rho r}{\rho r+(1-\rho)f}.
$$

At fixed positive recall this decreases with $f$. For $t>0$, take $B=\{p_1>tp_0\}$ with boundary randomization if needed. For any alarm rule $C$ with the same recall, $(\mathbf1_B-\mathbf1_C)(p_1-tp_0)\ge0$ pointwise, using selection probabilities for randomized rules. Integration gives $P_0(B)\le P_0(C)$. Include singular positive mass first. Thus the likelihood ratio orders the optimal population PR envelope. Finite grouped AP and this randomized population envelope are distinct.

**Two limits.** Two possible unknown populations can concentrate on opposite states of equal normal probability. They require opposite rankings given identical normal training data. Also, if the detector maps two physically distinct points to the same $X$, no downstream attention layer can separate them. In particular, if $P_1=P_0$ on the observations, every score has population step AP equal to prevalence. See [Fang et al.](https://arxiv.org/pdf/2210.14707) for related PAC impossibility results. A normal-only derivation must state which departure from normality it expects to detect.

## 2. From a scan to one ordered observation

### A point query with a physical address

Let $i$ be an original return with XYZ $x_i$, remission $I_i$, range $r_i=\|x_i\|_2>0$, ray $u_i=x_i/r_i$ and native slot ID. The proposed adapter uses the [frozen local host](prepare.py). Retain the **72 native decoded channels**, the entire **19-way vector** of negative prototype energies after the host's two-view choice, and remission. Use the 5 cm voxel inverse map for the native features. The 19 entries are unnormalized scores. Keep their absolute level. The host sees exactly the same full scan at fitting and inference. Declare this fixed input dependency in comparisons. Equality to the original paper's semantic weights has not been established here. Freezing an adapted host establishes no independence from its earlier semantic training data.

Use azimuth $\phi$ and elevation $\theta$ in the input LiDAR frame. Set $\Delta=2\pi/1024$ as a nominal angular step, not an assumption about the file dimensions. For every other actual return form

$$
d_{ij}=\big(\operatorname{wrap}_{[-\pi,\pi)}(\phi_j-\phi_i),\ \theta_j-\theta_i\big)/\Delta .
$$

For $w\in\{1,3,9\}$ use the eight cells $w p+[-w/2,w/2)^2$ with $p\in\{-1,0,1\}^2$ except the center. Order by increasing $w$, then by the second and first coordinates of $p$. In each cell take the minimum of $(\|d_{ij}-wp\|_2^2,\mathrm{slot}_j)$ in lexicographic order. The three square rings are disjoint since each outer edge becomes the next inner edge. No chosen return occupies two slots. This is an angular measurement rule fixed before learning. It uses neither neighbor range nor label for selection. A spatial index may accelerate it if the same slots win, including across the azimuth seam.

| Part | Measured tokens or conditioning features | Where it goes |
| --- | --- | --- |
| Center A | 19 host scores in class order, 72 native channels in decoder order, then $I_i$ | 92 scalar symbols in the center block. No winning-class filter. |
| Inner A | Signed remission contrast $a_{ij}=(I_j-I_i)/(\lvert I_j\rvert+\lvert I_i\rvert+10^{-8})$ | At most 16 more A symbols. The center remission is already in A. |
| Inner G | Signed $g_{ij}=(r_j-r_i)/\max\{r_i\|u_j-u_i\|_2,10^{-9}\,\mathrm{m}\}$ on the **same** ray | Up to 16 G symbols. The known denominator recovers metric scale before binning. |
| Acquisition | $r_i,u_i$, three within-voxel offsets, one observed sensor-domain flag, and the mask and two actual angular offsets for each inner slot | 56 scalars. Zero-fill offsets for absent rays and keep the mask. |
| Outer context | Eight cells at $w=9$, each with relative XYZ, two angular offsets and remission | Up to eight six-dimensional tokens. Mask absent entries. |
| T | An observed center together with its actual local pairs, assigned to a normal group from training | A fixed enrollment identity and trainable conditional distributions associated with that evidence. |

The acquisition and outer tokens together are $H$. They contain no inner neighbor range, inner remission, center remission, semantic label or full-scan host feature. The raw outer measurements can predict the center through spatial correlation. A and G can also share information because the host sees geometry. Measure the gain after accounting for that dependence. In particular, treating the 19 scores as independent replications of the native feature would spuriously inflate evidence.

The identity $\|x_j-x_i\|^2=(r_j-r_i)^2+2r_ir_j(1-u_i^\top u_j)$ explains the role of range and ray separation. At larger range the same angular gap can span an object boundary. The model sees that gap **before** predicting depth. For a distant pedestrian it may predict a broad range law, or find no ray at all. The latter contributes exactly one to the likelihood. A missing ray gives no proof of empty space.

### A fixed probability space

At most $L_A=108$ and $L_G=16$ symbols are scored. Preserve channel and block identities. To start, use at most $K=16$ bins per channel. Fit cut points on mapped 206 training observations, with the sampling correction in Section 6. For each center channel use quantiles at $\Phi(4(2k-K)/(K-2))$ for $k=1,\ldots,K-1$, with $\Phi$ the standard normal CDF. This spaces the quantile levels further into both tails than equal-count bins. It makes no Gaussian observation assumption.

For the local A magnitude use the three training quartiles pooled over the 16 slots. For local G magnitude use boundaries $0.5,2,8$ in units of the ray separation at center range. Thus the same 10 cm depth change can have different significance for a nearby return and a distant one. Refine each magnitude cell by sign and by its within-cell training median magnitude. Each refined symbol keeps its coarse cell identity and there are at most $4\times2\times2=16$ symbols. This hierarchy supports the exact empirical pairing initializer in Section 6. The three slope boundaries are proposed resolutions, with no claim of physical optimality.

Use right-closed center intervals. For local magnitudes use left-closed cells, assigning zero to the nonnegative sign. Merge repeated cuts and skip a refinement without a distinct interior split. For a constant center channel, surround the value by half a fixed measurement unit on either side. Include both tails. Freeze the alphabets across domains, banks and checkpoints. A change in resolution needs a separate comparison. A local channel measuring only absolute contrast would lose the distinction between a rising and a falling surface or a brighter and a darker return.

For continuous encoder inputs use per-coordinate fit medians and median absolute deviations floored by one measurement unit. Start with $10^{-3}$ m for positions, $10^{-6}$ for unitless channels and $10^{-6}$ rad for angles. These are numerical floors. Keep raw values available. No test-scan statistics or trainable target transforms enter the alphabet. A learned target could make its own likelihood arbitrarily favorable by collapsing variation. Record tied channels and tail collisions.

All probabilities below condition on $H=h$. A missing local pair has no observed symbol. Its emission equals one in both streams, with no padding evidence. For a modality with no observations the empty sequence has probability one. This models the law **given** the mask, so no missing-at-random assumption is necessary. The price is blindness to any anomaly expressed only by the frequency of the mask or another conditioning variable.

### Input checks on real training scans

The frozen adapter was checked on 206 frames 0 and 224 and frames 0 and 1,000 of each released CUDAL training drive. Every actual return had a finite 72-vector and 19-vector in the same input order. Resolved source lengths ranged from 130,816 to 131,200. Median mapped remission ranged from 0.0177 to 0.1063 on the 12 source examples and was 0.2054 and 0.2123 on the two target examples. Use domain-conditioned predictions. These 14 scans alone cannot identify the cause or a universal correction for that shift.

For each of those scans, take mapped ranks $\lfloor kn/512\rfloor$ for $k=0,\ldots,511$ in native order. On the resulting 7,168 centers, the angular construction produced no self-match or duplicate selected slot across the three rings. Short-range returns sometimes enter a neighbor slot even when the center is in range. Keep them visible under the fixed rule and audit their effect. The checks cover inputs only. No anomaly ranking was computed.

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

### The Transformer block, tensor by tensor

![Attention, masks and pooling in ATG-Transformer](assets/attention.png)

[Editable block diagram](assets/attention.tex). The following widths define **one implementable starting configuration**. The probability identities do not depend on them. Use $n$ center points in a compute tile, feature width $D=64$, four heads of width $d=16$, FFN width 128, two prefix layers in each stream and one attention block each for spatial and template pooling. Parameters are shared across points and across template indices. The two streams have distinct prefix parameters. All trainable branches terminate in the normal probabilities used at deployment.

**One attention primitive.** For query rows $X$ and memory rows $Y$, use pre-normalized projections $Q=\mathrm{LN}(X)W_Q$, $K=\mathrm{LN}(Y)W_K$, $V=\mathrm{LN}(Y)W_V$ separately in each head. For a permitted edge from row $t$ to row $u$, use

$$
P_{tu}=\operatorname{softmax}_{u}\left(Q_tK_u^\top/\sqrt d+b_{tu}+\mathcal M_{tu}\right),
\qquad O_t=\sum_u P_{tu}(V_u+v_{tu}).
$$

The mask is zero on legal edges and $-\infty$ otherwise. Position terms are zero unless specified. Concatenate the heads and set

$$
X'=X+\operatorname{Concat}(O^1,\ldots,O^4)W_O,\qquad
X''=X'+W_2\big(\operatorname{GELU}(W_1(\mathrm{LN}(X')))\big).
$$

Here $W_1,W_2$ denote rowwise affine maps. Use a final LN on output features before the prediction projections. For a feature row $z$, $\mathrm{LN}(z)=\gamma\odot(z-\bar z)/\sqrt{D^{-1}\sum_a(z_a-\bar z)^2+10^{-5}}+\beta$. The normalization runs over the 64 channels of **one token**. It never mixes points, classes, future observations or scans. The scale $\sqrt d$ is justified by a dot product of variance $d$ under independent, centered unit-variance coordinates. This is an initialization argument, not an identity for learned keys. See [Transformer, Sec. 3.2](https://arxiv.org/pdf/1706.03762), [ViT, Sec. 3.1](https://arxiv.org/pdf/2010.11929) and [Pre-LN analysis](https://arxiv.org/pdf/2002.04745).

| Operation | Query | Keys and values | Softmax and returned tensor |
| --- | --- | --- | --- |
| Spatial pooling | Acquisition projection, $n\times1\times64$ | Outer returns, $n\times8\times64$. Relative XYZ and ray offset feed $b_{tu}$ and $v_{tu}$ through separate projections. | Over valid outer slots. Use a single learned empty token only for an empty set. Output $z_i$ of width 64. |
| A prefix | Shifted A rows with $z_i$ and channel IDs | Same shifted rows | Over positions $u\le t$ in A. Output $n\times L_A\times64$. |
| G prefix | Shifted G rows with $z_i$ and angular addresses | Same shifted rows | Over positions $u\le t$ in G. Output $n\times L_G\times64$. |
| Template pooling | Root, retained-slot and independent local queries with class, source and address codes | Training channel statistics and representative symbols of the corresponding prototype | A root pools its entire enrolled patch. A retained slot pools its two channels plus that root. A free local mode pools its two channels only. Return a 64-vector for each. |
| Template prior | $z_i$ with the block and candidate class code | Keys from $\tau_{bj}$. Values are conditional laws of that template. | Over states **inside** the candidate bank. Keep all classes. |
| Observation update | A measured symbol and a constant coordinate | Keys contain normalized log emissions and prior log mass. Values are the next predictive distributions. | Over the same states at unit temperature. Keep the log normalizer as well as the message. |

This transfers [BEVFormer's query and admissible-view construction](https://arxiv.org/pdf/2203.17270) to physical ray addresses. Relative geometry affects both selection and transmitted context as in [Point Transformer](https://arxiv.org/pdf/2012.09164). The spatial sum is invariant to reordering its input rows together with their offsets and masks. Original points are never averaged into one score. Templates have no test-scene XYZ position.

**Causality.** For stream $M\in\{A,G\}$, the input row predicting active symbol $x_t^M$ is the sum of its address embedding, a projection of $z_i$ and the embedding of the **previous** observed symbol with its own address, or a start token. Use a causal mask including the diagonal on these shifted rows. Compact missing rows while retaining physical addresses. For an empty stream bypass its Transformer. Every path, including the residual, now depends only on $h$ and $x^M_{<t}$. Attention layers may refine this prediction before the symbol is scored once. Conditioning the A emissions on the test G stream would invalidate the marginalization below. The interaction occurs through the paired posterior.

**Template keys.** For each enrolled channel form a token from its bank-level smoothed frequency vector, $\log(1+n_{\rm eff})$, a representative observed symbol or an absent indicator, and embeddings of channel, domain and class. Project these data into the token width. A backoff distribution is marked separately. Keep these embeddings independent of the test prefix. Context-specific count tables enter the base probabilities directly. The projections and pooling are learned. A single encoder can accept the other fold's prototypes because it has no embedding tied to an arbitrary cluster index. Denote its output by $\tau_{0j}$ for root $j$, $\tau^r_{bj}$ for a slot retained from root $j$ and $\tau^l_{bk}$ for independent local mode $k$.

Write $b=0$ for the center and $b=1,\ldots,16$ for local slots. In one bank suppress $c$. Use $k_{bj}$ for a projected key from $\tau_{0j}$ at the center and from the local token $\tau^l_{bj}$ for a fresh local draw. The index $j$ here ranges over the corresponding collection. The priors are

$$
\pi_b(j)=\operatorname{softmax}_{j}\left(\log\pi^0_b(j\mid h)+
        \langle q_b(h,c),k_{bj}\rangle/\sqrt{16}\right).
$$

A second scalar output gives $s_{bj}=\sigma(\operatorname{logit}s_b^0+\langle q_b^s(h,c),k^s_{bj}\rangle/\sqrt{16})$ for a retained slot with key from $\tau^r_{bj}$. Both queries use the spatial feature, class and address. Neither sees any scored symbol. The interpretation of $s$ is derived below.

**Prediction head.** Let $b(t)$ be the block of channel $t$. Project its prefix output to a four-dimensional vector $u^M_t$. From the corresponding root, retained or local token and the enrolled channel token project $K$ keys $k^M_{jtv}\in\mathbb R^4$ and bias corrections $a^M_{jtv}$. Use the same maps across template indices. For each active channel,

$$
d^M_{jt}(v)=\operatorname{softmax}_{v\in\mathcal X_t^M}
\left(\log d^{M,0}_{jt}(v\mid h,x^M_{<t})+a^M_{jtv}
+\langle u^M_t,k^M_{jtv}\rangle/\sqrt 4\right).
$$

Normalize over the **entire valid symbol alphabet** before comparing states. Padding bins have zero mass. Every valid bin has positive mass. The factorization needs only four coordinates per symbol key after contextual encoding. Keys and base counts can be reused across points of the same bank. Never apply LN to the raw class scores, log probabilities, posterior masses, likelihood ratios or final point scores. In particular, a shared adverse logit shift invisible to a class softmax can carry absolute appearance information.

### From attention to an exact probability update

First consider one latent choice shared by the whole point. Its A and G laws $f_j$ and $g_j$ are the products of the corresponding normalized emissions. They sum to one by the chain rule. Any interleaving that respects the order within each stream gives the same joint mass. Given the current state weights $w$, predict, observe, then update,

$$
m_t(v)=\sum_j w_j d_{jt}(v),\qquad
Z_t=m_t(x_t),\qquad
w'_j=\frac{w_j d_{jt}(x_t)}{Z_t}.
$$

For an explicit QKV implementation of the **update**, take $Q=[1,e_{x_t}^\top]$, $K_j=[\log w_j,(\log d_{jt}(v))_{v\in\mathcal X_t}]$ where $e_{x_t}$ is a one-hot column. The matching logit is exactly $\log w_j+\log d_{jt}(x_t)$. Retain $\log Z_t=\operatorname{LSE}_j(QK_j^\top)$. The softmax returns $w'$. With $V_j$ the distribution of a following observable, the attention output is its posterior predictive mixture. A changed scale would change Bayes' rule. A second square-root scaling or a learned temperature here would require a new normalized model. The measured token enters this query only **after** its own prediction is fixed. Skip zero-mass states when testing deterministic gate endpoints.

Starting at $\pi$, the weights telescope to $w_j^t\propto\pi_j\prod_{s\le t}d_{js}(x_s)$ and $\log J_c=\sum_t\log Z_t$. Retaining only the softmax loses a common shift in all predictive log masses. Summing the normalizers retains the absolute fit, which is essential for rejecting every candidate.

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

### A center template with local children

**Why connect every direction to the center?** In a sequential reset model $R_b=s_b I+(1-s_b)\mathbf1\pi_b^\top$ with state-independent $s_b$, the difference between two starting distributions after transitions alone is multiplied by $\prod_b s_b$. This follows because a difference of probability vectors has zero sum. It describes prior propagation before observing the intervening emissions. Carrying the center through an arbitrary traversal can therefore weaken it at late sectors. Also, assigning a decoder channel to a physical direction by marginal correlation has no unique physical justification.

Use one root state $j$ for the center, chosen from $M_0$ real paired prototypes. A local block either uses the observed statistics attached to that root or selects a **local** mode $k$ from $M_b$ real directional modes. These two collections need not have the same size. A partition that separates complete normal objects can erase a local reflection or discontinuity. The local bank estimates that relationship directly from real pairs at its own angular address.

Keep the group, bank and root fixed across the return. Given $j,h$, draw children independently on the disjoint actions $\{\mathrm{keep},1,\ldots,M_b\}$,

$$
R_b(j,\mathrm{keep})=s_{bj},\qquad
R_b(j,k)=(1-s_{bj})\pi_b(k),\qquad
\Pi(j,t_1,\ldots,t_B)=\pi_0(j)\prod_{b=1}^B R_b(j,t_b).
$$

Here $B=16$. Each row sums to one. The root has a direct path to every direction, removing traversal-dependent attenuation in the **prior**. Prefix prediction still has a declared order. Reversing that order and refitting tests its influence.

Use $F_{0j}$ for the center A product and $G_{0j}=1$. In each local slot let $(F^r_{bj},G^r_{bj})$ denote its selected symbol probabilities attached to the root and $(F^l_{bk},G^l_{bk})$ those from a local mode. They use the same prediction head with their respective template tokens. At a missing pair set all four factors to one. Given the latent tuple, the A and G streams are independent. Each is normalized even with causal dependencies because its conditionals sum to one. The single-mode identities hold with $j$ replaced by the entire tuple and $\pi$ by $\Pi$.

Setting $s=1$ recovers the global model. Setting $s=0$ allows independent local choices. Two local states suffice for the binary example, each emitting both bits with independent bit errors around its own index. Flexibility can also combine mutually incompatible local pieces. The shared center and learned retention provide mechanisms to control this risk. They cannot rule it out.

### Exact pooling in three passes

Define $\mathcal L^A(F,G)=F$, $\mathcal L^G(F,G)=G$ and $\mathcal L^J(F,G)=FG$. For pass $D\in\{A,G,J\}$ write $L_0^D,L^{r,D},L^{l,D}$ for this operation applied to the center, retained and local pairs respectively. Compute

$$
m_b^D=\sum_k\pi_b(k)L^{l,D}_{bk},\qquad
H^D_{bj}=s_{bj} L^{r,D}_{bj}+(1-s_{bj})m_b^D,\qquad
Z^D=\sum_j\pi_0(j)L^D_{0j}\prod_{b=1}^B H^D_{bj}.
$$

For one bank $U_c=Z^A$, $V_c=Z^G$ and $J_c=Z^J$. To prove it, hold the observed prefixes fixed. Sum out $t_b$ in the latent tuple. A retained child contributes $s_{bj}L^{r,D}_{bj}$. A local draw contributes $(1-s_{bj})m_b^D$. The sums factor given the root. For a marginal, first sum the unused stream in reverse observation order. Each conditional sums to one. Multiplying separately pooled A and G messages at a local block would instead allow the two measurements to select incompatible modes.

At a missing block $H^D_{bj}=1$. At a visible one, the posterior over the actions given root $j$ after seeing local A is proportional to the list $(s_{bj}F^r_{bj},((1-s_{bj})\pi_b(k)F^l_{bk})_k)$. Use the corresponding G distributions as values to predict G. The root logits and the normalized outputs are

$$
l^D_j=\log\pi_0(j)+\log L^D_{0j}+\sum_{b=1}^B\log H^D_{bj},\qquad
w^D=\operatorname{softmax}_j l^D_j,\qquad
\log Z^D=\operatorname{LSE}_j l^D_j.
$$

Products become sums of logs. Compute each mixture with log-sum-exp. For multiple banks $d$ in group $c$, let $\omega_{cd}(h)$ be nonnegative weights summing to one determined without either measured stream. Form $Z_c^D=\sum_d\omega_{cd} Z_{cd}^D$ with **identical weights in all three passes**. Bank identity is one more shared latent variable. The next sections use $U_c,V_c,J_c$ for these pooled probabilities. Averaging alarm scores, mixing banks independently for A and G or selecting a bank from the measured label would change the law.

### Full cross-modal conditioning and gradients

To predict the next G symbol after all of A, run the joint calculation above with all A factors and the observed G prefix. Set future G factors to one. Let its mass be $Z(a,g_{<t})$. Insert each possible next G symbol in turn. The predictive vector is

$$
p(g_t=v\mid a,g_{<t},h,c)=Z(a,g_{<t},v)/Z(a,g_{<t}).
$$

Future conditional probabilities sum to one in reverse order. Reverse the roles for A given G. A within-block prefix uses just the measured part of the product. The same construction without the opposite stream produces the marginal predictive probabilities. Cache root log masses and replace the affected child factor when advancing a prefix. There is no need to replay every prefix independently. The deployed score uses the full three passes once.

For one bank write $w_j=w_j^J$ and suppress $D=J$ on $L,H$. The posterior probabilities of retaining root $j$ and of selecting local state $k$ at block $b$, using **all** observations, are

$$
\gamma^r_{bj}=\frac{w_j s_{bj}L^r_{bj}}{H_{bj}},\qquad
\gamma^l_{bk}=\pi_b(k)L^l_{bk}\sum_j\frac{w_j(1-s_{bj})}{H_{bj}}.
$$

These follow by conditioning on the root. At a given block $\sum_j\gamma^r_{bj}+\sum_k\gamma^l_{bk}=1$. For several banks multiply by the posterior bank probability $\omega_{cd} Z_{cd}^J/J_c$. These are also the weights for conditional log-likelihood gradients. A prefix filter alone misses evidence from the rest of the point.

With $M=\sum_{\rm banks}(M_0+\max_b M_b)$ summing over all candidate banks, pooling is $O(BM)$ per point. This excludes attention and emissions. For $L=L_A+L_G$ the emission head costs $O(4LMK)$ and full prefix attention costs $O((L_A^2+L_G^2)D+LD^2)$ per layer. Boundaries, priors and background computations must remain the same when tiling. Hard top-$k$ retrieval, likelihood clipping, dividing log evidence by a variable number of visible rays or spatial smoothing of final scores changes the test. The probability proof does not apply to those modifications.

## 4. From a normal model to a rejection score

A predictive distribution identifies the most plausible template even if every fit is poor. A raw likelihood can favor predictable observations even when their semantics are unfamiliar, as illustrated by [Nalisnick et al.](https://arxiv.org/pdf/1810.09136). A score needs a reference for comparison. The following choice uses only normal fits and the fixed measurement alphabets. It defines a family of departures that ATG deliberately favors. [Likelihood-ratio OOD detection](https://arxiv.org/pdf/1906.02845) and [relative Mahalanobis distance](https://arxiv.org/pdf/2106.09022) provide precedents for comparing against a less specific model.

### An explicit reference with no unknown training examples

For a single stream $M$, write $P^A_c=U_c$ and $P^G_c=V_c$. Define $\bar P^M=|\mathcal C|^{-1}\sum_c P^M_c$. This pools normal groups with equal weight so the reference does not encode their observed frequency. Let $p_b(v)$ be its conditional probability at the current prefix, computed as the ratio of pooled prefix probabilities. The group weights therefore update with the prefix. A fresh uniform group average at each step would give a different law.

**Choose a measure before choosing bins.** Let $\nu_b$ be a positive probability mass on the active symbols obtained from a fixed reference law on the original measurement. For each scalar channel use a Cauchy CDF $F(x)=1/2+\arctan((x-m)/s)/\pi$ with a weighted 206 enrollment median $m$ and scale $s$ equal to the larger of the enrollment median absolute deviation and one positive, prespecified measurement unit. Set $\nu_b((l,r])=F(r)-F(l)$, including tail bins. This gives heavier tails than a Gaussian and respects changes of units when the scale is transformed too. The chosen tail behavior is an assumption. For inherently discrete symbols use a fixed mass on the original categories, uniform in the examples below.

For a stream of $L>0$ symbols let $p_t=p_t(x_t)$ and $\nu_t=\nu_t(x_t)$. Predict at the actual prefix. Use three normalized comparators,

$$
P_{\rm intact}=\prod_t p_t,\qquad
P_{\rm single}=\frac1L\sum_s\nu_s\prod_{t\ne s}p_t,\qquad
P_{\rm diffuse}=\int_0^1\prod_t[(1-\eta)p_t+\eta\nu_t]\,d\eta .
$$

Set $B_{M,L}^{\rm pre}=(P_{\rm intact}+P_{\rm single}+P_{\rm diffuse})/3$. Set $B_{M,0}^{\rm pre}=1$ for an empty stream. Each fixed branch and fixed $\eta$ defines a chain of normalized predictors, hence the mixture is normalized. It covers a normal observation of another class, a single unusual measurement and more distributed changes. No altered points or pseudo-unknown labels are produced. The uniform weights minimize the worst generic log penalty for selecting any one of these three components. Which comparators are useful remains an empirical question.

The integral is finite algebra. Start with $D_0(0)=1$, all other entries zero. At step $t$ set

$$
D_t(k)=p_tD_{t-1}(k)+\nu_tD_{t-1}(k-1).
$$

Then $D_L(0)=P_{\rm intact}$, $D_L(1)/L=P_{\rm single}$ and $P_{\rm diffuse}=\sum_{k=0}^L D_L(k)/[(L+1)\binom Lk]$ by integrating $\eta^k(1-\eta)^{L-k}$. Use log arithmetic. This costs $O(L^2)$ operations and $O(L)$ working memory. The actual $p_t$ is the pooled prefix probability ratio, with the bank, class and root probabilities updated from that stream's prefix only.

**Why reserve a single change?** Mixing only the intact and integrated models equally gives a particular isolated location a weight $1/[2L(L+1)]$. The new comparator gives that location at least $1/(3L)$. At $L_A=108$ the worst log penalty against that component falls from 10.07 to at most 5.78 nats. The price is at most $\log(3/2)$ nats relative to the previous two-way mixture, since the new reference dominates two thirds of it. This improves protection of a lone unusual class or feature measurement from dilution. It can also promote isolated noise on normals. Compare both references on the **same** fitted laws.

**Representation check.** If two equiprobable symbols are split into masses $(1/4,1/4,1/2)$, restarting a uniform reference on three bins creates unequal likelihood ratios even when the split is uninformative. Instead suppose a bin splits with the same fractions under every component predictor and the reference, later predictions ignore the subdivision, and the layout and transitions remain fixed. Every affected sequence probability then acquires the same fraction, including every branch of the reference. It cancels from every ratio below. This proof concerns a refinement of a symbol. Retokenization into a different number of steps or refitting the model can still change the ordering.

### Preserve early evidence when the rest of a stream is easy

The full stream can still dilute a coherent warning. In a one-group binary example use a uniform base measure. Suppose the observed first symbol has predicted probability 0.001 and each of the remaining 107 has probability 0.999. The three-component reference ratio on the first 19 symbols is 11.0528. Extending it through all 108 reduces it to 2.1046. These numbers follow by substituting $p_1=0.001$ and $p_t=0.999$ into the preceding polynomial. The additional channels provide no reason to forget the class observation.

Use two **physical observation stages** in each stream. For A, use the 19 class scores, then the full stream. For G, use the visible near ring, then all visible slots. The stage lengths $\mathcal T_M$ are determined by $h$ before observation. Remove duplicate lengths and zero prefixes. If the whole stream is empty, its reference equals one. For a stage ending at $l$, write $B_{M,l}^{\rm pre}$ for the preceding three-component reference computed at that length and $P^M_{c,l}$ for its modeled group marginal at the same prefix. The **full-space** reference for this class is

$$
B_{M,c}(x)=\frac{1}{|\mathcal T_M|}\sum_{l\in\mathcal T_M}
B_{M,l}^{\rm pre}(x_{\le l})\,P^M_c(x_{>l}\mid x_{\le l}).
$$

Each summand is normalized by summing the suffix first. The ratio cancels the modeled suffix exactly,

$$
\frac{B_{M,c}(x)}{P^M_c(x)}
=\frac{1}{|\mathcal T_M|}\sum_{l\in\mathcal T_M}
\frac{B_{M,l}^{\rm pre}(x_{\le l})}{P^M_{c,l}(x_{\le l})}.
$$

The example now yields 6.5787. The log cost relative to the better stage is at most $\log2$ in either stream. Equal stage weights minimize this generic worst penalty. Choosing the best stage after seeing the measurements without adjusting its mass would invalidate the unit-expectation proof. Obtain the two prefix masses from the same causal pass. No separate early detector is trained.

Below write $B_A,B_G$ for $B_{A,c},B_{G,c}$ **inside each candidate group**. They depend on the group's own conditional suffix law. In a product-model ablation that retains the marginals, the references remain fixed.

### Why four comparisons belong in the same readout

For a candidate group $c$ form the ratios below. All quantities use the same context and measurement space.

| Departure tested | Ratio $R_{c,m}$ | Probability law in the numerator when divided by $J_c$ |
| --- | --- | --- |
| Appearance alone lacks support | $B_A/U_c$ | $B_A(a)J_c(g\mid a)$ |
| Geometry alone lacks support | $B_G/V_c$ | $B_G(g)J_c(a\mid g)$ |
| Individual fits hide a bad pairing | $U_cV_c/J_c$ | $U_c(a)V_c(g)$ |
| Both observations need a broader explanation | $B_AB_G/J_c$ | $B_A(a)B_G(g)$ |

Each numerator in the last column sums to one. The fourth ratio equals the product of the first three by cancellation. This equality follows from the joint law. Arbitrary products of correlated anomaly scores do not have this property. Preserve each of the first three possibilities because a strong failure in one channel can otherwise be canceled by good fit elsewhere.

Let $Q_c$ be the equal mixture of the four numerator laws. The local evidence and the unshared control are

$$
E_c=\frac{Q_c}{J_c}=\frac14\sum_m R_{c,m},\qquad
S_{\rm local}=\min_c\log E_c .
$$

For each group, $\max_m\log R_{c,m}-\log 4\le\log E_c\le\max_m\log R_{c,m}$. With general fixed weights $w_m$ the worst generic penalty is $-\log\min_m w_m$. Equal weights minimize this bound. The four alternatives themselves are a modeling decision. Arbitrary gates chosen after seeing the measured evidence do not preserve the unit mass of $Q_c$.

### Sharing the reference across classes without losing a rejection test

**A failure of the local rule.** A broad group with $J_c=B_AB_G$ has $E_c=1$ everywhere. It caps $S_{\rm local}$ at zero regardless of how much more plausible the observation looks under another comparator. This is particularly dangerous when adding source-only groups.

Let $C=|\mathcal C|$, $\bar J=C^{-1}\sum_c J_c$ and $\bar Q=C^{-1}\sum_c Q_c$. Keep the local comparison and also allow the departure to be typical of a different group. The **proposed score** is

$$
\lambda=\frac{C-1}{2C-1},\qquad \beta=1-\lambda=\frac{C}{2C-1},\qquad
\widetilde Q_c=\lambda Q_c+\beta\bar Q,\qquad
\boxed{S=\min_c\big[\log\widetilde Q_c-\log J_c\big]}.
$$

This gives one test per candidate normal class. All tests use the same point, mask and conditioning information. At $C=1$ the evidence reduces to $E_1$. If both streams are empty $S=0$. With G absent $Q_c=(B_{A,c}+U_c)/2$, so $\widetilde Q_c=[\lambda(B_{A,c}+U_c)+\beta(\bar B_A+\bar U)]/2$, where bars denote uniform means over groups. A alone can trigger rejection. The G-only formula is symmetric.

**Deriving the weights.** Within the family $aQ_c+(1-a)\bar Q$ consider the guaranteed fraction of each of $Q_c$ and $\bar Q$ that survives pointwise. Since $\bar Q\ge Q_c/C$, the two generic lower factors are $a+(1-a)/C$ and $1-a$. With arbitrary nonnegative class masses these are sharp by concentrating the mass in the candidate group or in the other groups. Their minimum is maximized when they agree, giving $\lambda$ above. This solves a worst-case coverage problem for the reference family. The actual four terms share structure, so this generic bound may be loose. There is no assertion that a fixed coefficient maximizes unknown AP.

Write $S_{\rm env}=\log\bar Q-\log\max_c J_c$ and $S_{\rm pool}=\log\bar Q-\log\bar J$. Then

$$
\max(S_{\rm local},S_{\rm env})+\log\beta
\ \le S\le\ S_{\rm pool},\qquad
0\le S_{\rm pool}-S\le\log(2C-1).
$$

The lower bound holds group by group. For the upper bound, average the ratios $\widetilde Q_c/J_c$ with weights $J_c/\sum_kJ_k$. Their average is $\bar Q/\bar J$ and dominates their minimum. Finally $\max_c J_c\le C\bar J$. Thus the new score can lose at most 0.6665 nats relative to the local control at $C=19$ and cannot fall arbitrarily far below the pooled likelihood ratio. These are score comparisons, so changes to nearby ranks remain possible.

**Protection of each stream.** Let $D_{M,l}=\min_c\log[B_{M,l}^{\rm pre}/P^M_{c,l}]$ at any available stage. Since one of the four ratios contains that term with weight at least $1/2$, $S\ge D_{M,l}-\log(8/\beta)$. At 19 groups the maximum loss against an isolated stage is 2.746 nats. This is a lower bound on point scores. Other normal points may move up too. For any stage threshold $t$ use $t-\log(8/\beta)$ for the combined score. All its original alarms survive, and counting the additional normals gives a direct stress test of the AP bound in Section 5.

There is a useful exact explanation for this gap. Let $p_c=J_c/\sum_kJ_k$ and $q_c=Q_c/\sum_k Q_k$. Then

$$
S=S_{\rm pool}-\log\max_c\frac{p_c}{\lambda q_c+\beta/C}.
$$

A credible normal class forces a penalty if it has weak support under the alternative. The positive floor $\beta/C$ limits the penalty. No predicted winning label defines an anomaly. Keep the untransformed log score in the pooled evaluation. Clipping, per-scan quantile mapping or a separate scale per predicted class can reverse ranks.

**A finite counterexample and repair.** Use two 16-symbol streams, three groups and uniform reference measures. Let $D(u,t)$ put mass $t$ at $(0,0)$, $(u-t)/15$ at each cell with exactly one zero, and $(1-2u+t)/225$ elsewhere. Use $D(1/16,1/256)$, $D(e,63e/64)$ and $D(1/8-e,e)$ with $e=1/1024$. Both pooled marginals are uniform. The first group therefore caps the local evidence at one. At $(0,0)$ the old evidence is 1 and $\exp S=2.48450$ under the new rule. At $(1,1)$ the new value is 0.90236. This removes the cap in this example. If the actual unknown law coincides with a normal component, no such algebra creates semantic information.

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

Thus a compatible pair can reduce a local alarm and an incompatible pair can raise one. The coefficient is strictly between zero and one, so $\Delta_c$ lies between zero and $-\log C_c$ in either order. The unshared score is $S_{\rm local}=\min_c(a_c+g_c+\Delta_c)$.

For the **deployed** comparison, keep the marginals and background fixed and replace $J_c$ by $J_c^\times=U_cV_c$ in every group. Recompute $Q_c^\times,\bar Q^\times,\widetilde Q_c^\times$ with that substitution, using the same $C,\lambda,\beta$. Let $S^\times$ denote the resulting score. The exact per-group change and its bounds are

$$
\Delta_c^*=\log\frac{U_cV_c}{J_c}+
\log\frac{\widetilde Q_c}{\widetilde Q_c^\times},
\qquad
\Delta^*_{c_1}\le S-S^\times\le\Delta^*_{c_0},
$$

where $c_0$ minimizes the product-model score and $c_1$ minimizes the paired score. Evaluate the new minimum at $c_0$ and the old minimum at $c_1$ to prove both inequalities. The second logarithm can depend on **other** classes. One class's pairing sign alone does not determine the deployed change. Report $S_{\rm separate}$ versus $S_{\rm class}$ for class agreement, $S^\times$ versus $S$ for paired evidence under the actual rule, and $S_{\rm local}$ versus $S$ for reference sharing. Differences in AP are not additive contributions.

### What the score guarantees, and under which law

At fixed $h$, $\mathbb E_{J_c}[\widetilde Q_c/J_c]=1$ because the numerator is a normalized law. For **any** mixture of those modeled groups, including weights that change with $h$,

$$
\mathbb E[\exp S\mid h]
=\sum_c w_c(h)\mathbb E_{J_c}[\min_k\widetilde Q_k/J_k]
\le\sum_c w_c(h)\mathbb E_{J_c}[\widetilde Q_c/J_c]=1.
$$

Markov's inequality gives $P(S\ge t)\le e^{-t}$ under this modeled normal law. This is the mean-one principle behind [e-values](https://arxiv.org/pdf/1912.06116). No independence of the four alternatives or of neighboring returns is used. The statement covers one return under the specified law. Domain shift and estimation error can violate that law.

**Gap to a composite optimum.** For the particular alternative $\bar Q$, consider any nonnegative evidence $E$ satisfying $\mathbb E_{J_c}E\le1$ for every $c$. Then $\mathbb E_{\bar J}E\le1$ and by Jensen

$$
\mathbb E_{\bar Q}\log E
\le\mathbb E_{\bar Q}S_{\rm pool}+\log\mathbb E_{\bar J}E
\le\mathbb E_{\bar Q}S+\log(2C-1).
$$

This compares expected log evidence to any valid test against that named alternative. A tighter theoretical comparator is the reverse information projection $P^*=\arg\min_{P\in{\rm conv}\{J_c\}}D_{\rm KL}(\bar Q\Vert P)$. A minimum exists by compactness and positivity. The right derivative at $P^*$ towards each $J_c$ gives $1-\mathbb E_{J_c}[\bar Q/P^*]\ge0$. Thus $\bar Q/P^*$ is valid and the same Jensen calculation with $P^*$ proves its log optimality. See [Larsson, Ramdas and Ruf](https://arxiv.org/pdf/2402.18810). Exact projection generally requires summing over the full joint alphabet for each context. The proposed test uses only observed-prefix likelihoods and has the explicit gap above. Maximizing expected log evidence is a different decision problem from optimizing real AP.

## 5. The connection to high AP

### First try to break the idea

Take one group and two binary measurements. Split normal mass $1-\alpha$ equally over $(0,0),(1,1)$ and mass $0<\alpha<1/2$ equally over $(0,1),(1,0)$. The latter two pairs are also the entire unknown distribution in equal proportions. Two templates centered at $(0,0)$ and $(1,1)$ with independent bit flips of probability $\epsilon$ realize this normal law for $\alpha=2\epsilon(1-\epsilon)$. These reduced examples omit unmodeled channels. Use the available full prefix where no intermediate physical stage exists.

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

**Could class identity alone produce the same AP?** Yes. Relabel the two normal template modes as two equally frequent classes with one component each. The observed pair law stays identical, and $C_c=1$ within each class. Put $x=1/[2(1-\epsilon)]$ and $y=1/(2\epsilon)$ with $0<\epsilon<1/2$. For a disagreement both classes have the same $Q_c$ and $J_c$, so $\exp S=(1+x)(1+y)/4$. For an agreement the matching class has the larger $Q_c$ and its shared numerator cannot exceed its own. Thus $\exp S\le(1+x)^2/4$, strictly lower. The ranking and AP coincide with the one-class example. The separate-class rule is constant in both examples. In the one-class case $S^\times$ is constant. In the two-class case $S^\times=S$. Only a matched comparison distinguishes the two explanations.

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

### How much information is necessary if only pairing changes?

This question can be tested **against** the design. Set $m=(1-\rho)/\rho$. For any fixed false-positive rate $f_0>0$ let $r_0$ be the largest recall attainable by thresholds with $f\le f_0$, using a supremum if necessary. These thresholds can contribute at most $r_0$ to AP. Every later threshold has precision at most $1/(1+mf_0)$ since recall is at most one. Hence

$$
\mathrm{AP}\le r_0+\frac{1-r_0}{1+mf_0},\qquad
\mathrm{AP}\ge a\ \Longrightarrow\ r_0\ge r_a=a-\frac{1-a}{mf_0}.
$$

Coarsening the observations to the alarm event gives $D_{\rm KL}(P_0\Vert P_1)\ge d_{\rm bin}(f\Vert r)$. Here $d_{\rm bin}$ is the Bernoulli KL defined in Section 6. When $r_a>f_0$, the right side decreases in $f$ and increases in $r$ in the relevant range. Passing to a sequence approaching $r_0$ proves the necessary condition

$$
D_{\rm KL}(P_0\Vert P_1)\ge d_{\rm bin}(f_0\Vert r_a).
$$

For $f_0=0.01$ and the archived prevalence, reaching 50.51238% AP requires $r_0\ge0.48278$ up to rounding and **at least 0.604 nats** of reverse KL, to three decimals. Reaching 60% requires $r_0\ge0.58194$ and at least 0.813 nats. This is a population inequality. A high empirical AP on correlated scans cannot by itself estimate population KL.

Now specify a hard alternative. The class and context mixture and each stream's conditional marginal are unchanged. Only the conditional coupling is replaced by the product. Even if the detector saw the latent class, its reverse KL would be exactly the average conditional mutual information. Hiding the class cannot increase it. This gives a necessary information budget for the pure pairing hypothesis.

**Stress calculation on the local model.** Use the second normal-data check in Section 7. Define a mathematical point law by drawing a center context uniformly from those pilot centers, keeping class, fold, visibility and outer conditions, then using independent local coarse tables at the visible addresses. Replace each table by its product of marginals under the alternative. No physical point or OOD label is generated. Missing or unsupported addresses contribute zero. The reverse KL of these stipulated laws is

$$
D=\frac{1}{n}\sum_i\sum_{b\ {\rm visible}}
\sum_{u,v} P^l_{ib}(u,v)\log\frac{P^l_{ib}(u,v)}{p'_{ib}(u)q'_{ib}(v)} .
$$

This is an exact table expectation for the **count-based local model** before learning retention. It differs from the observed log gain on other scans. For each $D$, solve $d_{\rm bin}(0.01\Vert r)=D$ for the upper root and apply the preceding AP inequality.

| Context distribution | Modeled nats per center | Upper recall at 1% FPR | AP upper bound for this restricted pair of laws |
| --- | ---: | ---: | ---: |
| 16,384 target pilot centers | 0.32869 | 0.31400 | 34.36% |
| 24,576 source pilot centers | 0.16277 | 0.18446 | 21.97% |

These are **not ATG performance estimates**. The calculation rules out relying solely on the measured local tables against this particular alternative. Actual OOD can change marginal appearance, geometry, their relation to the center, or the context itself. For a conditional independent alternative $R_AR_G$ the exact decomposition

$$
D_{\rm KL}(P_0^{AG}\Vert R_AR_G)
=I_0(A;G)+D_{\rm KL}(P_0^A\Vert R_A)+D_{\rm KL}(P_0^G\Vert R_G)
$$

shows why both independent detectors and the full center-to-shape path matter. For the target pilot's idealized local law, reaching the first information budget by adding only marginal shifts would require at least another 0.275 nats in those two KL terms combined. Satisfying a necessary inequality would still fall short of proving AP.

### A ranking guarantee with an explicit missing assumption

For continuous population ranks, or randomized threshold boundaries, let $L^*(x,h)=\log[p_1(x,h)/p_0(x,h)]$ on common positive support. Here $x=(a,g)$. The error in approximating the optimal ordering splits exactly into

$$
L^*-S
=\log\frac{p_1(h)}{p_0(h)}
+\log\frac{p_1(x\mid h)}{\bar Q(x\mid h)}
+\log\frac{\bar J(x\mid h)}{p_0(x\mid h)}
+(S_{\rm pool}-S).
$$

The first term captures discarded context prevalence. The second measures whether the chosen alternatives cover real unknowns. The third includes both normal fit and class-frequency mismatch. The last is exactly computable without labels. A small normal training loss controls none of the first two terms.

**Proof of a conditional AP statement.** Suppose the oscillation of $L^*-S$ over the population is at most $d$, meaning its essential supremum minus its essential infimum is at most $d$. Fix a positive recall $r$. Compare the $S$ threshold set with a likelihood-ratio threshold set of the same recall. The extra region and the missed region have the same positive mass. Every extra point has an $S$ score at least as high as every missed point. Consequently its likelihood ratio is at least $e^{-d}$ times that of any missed point. Integrate reciprocal likelihood ratios with respect to positive mass on both regions. Adding the common region gives $f_S(r)\le e^d f_*(r)$ for the best achievable false-positive rate $f_*(r)$.

$$
p_S(r)\ \ge\ \frac{p_*(r)}{p_*(r)+e^d[1-p_*(r)]},\qquad
\mathrm{AUPR}_*-\mathrm{AUPR}_S\ \le\ \tanh(d/4).
$$

Here $p_*(r)$ is optimal precision. The maximum loss in precision follows by maximizing the difference of the two sides as a function of $p_*\in[0,1]$, attained at $p_*=e^{d/2}/(1+e^{d/2})$. Integrate over recall for the area bound. Boundary randomization can be represented by an auxiliary independent uniform coordinate. Grouped empirical AP uses its own exact counts below.

This result explains why a constant log offset is immaterial and why a rare, highly variable error can dominate performance. Even the worst bound on the last term alone, $\log 37$ at 19 groups, would allow an area loss of 0.718. An architecture-level bound that loose supplies no numerical performance guarantee. Inspect the actual class penalty at the high-scoring normal points and measure the other terms' consequences on a locked evaluation.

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

In this subsection let $\beta_C=C/(2C-1)$ be the class-sharing factor. On those unknowns $S\ge b-\log(4/\beta_C)$. At that threshold, the modeled mean bound and normal coverage give

$$
f\le f_* = \min\{1,\gamma+(4/\beta_C)e^{\delta-b}\},\qquad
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

Here $j$ indexes the full latent assignment, including bank and child choices. Use nonempty proper $D$ and split the overlap sum to prove the inequality. An upper bound below $e^{-b}$ suffices for the pairing margin. Merely choosing different winning templates provides no such bound.

For illustration at the archived prevalence with 19 groups, $r=0.8$, $b=12.5$ nats, $\delta=0.5$ and $\gamma=10^{-5}$ give $f_*\approx5.79\times10^{-5}$ and an AP lower bound of 54.63%. The stronger margin $b=12.5+\log(37/19)$ gives 61.33%. At that same stronger margin, raising $\gamma$ to $10^{-4}$ lowers the bound to 42.45%. The sharing rule buys protection from a broad veto at the cost of a weaker generic bound on local evidence. Neither coverage nor separation has been established for independent normal drives and real anomalies. These sufficient bounds can be very loose.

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

![Data roles, initialization and joint optimization](assets/learning.png)

[Editable training diagram](assets/learning.tex). The first experiment keeps the initial decision as a candidate throughout training.

### Training exposure and cross-fitting

The following design uses the original STU anomaly evaluation and an expanded normal training population. The additional source data and the use of 201 for normal selection must accompany any future comparison.

| Reference fold | STU 206 frames, inclusive | Source sequences | Mapped target points | Mapped source points |
| --- | --- | --- | ---: | ---: |
| 0 | 0–223 | 30, 36, 40 | 26,614,956 | 615,782,880 |
| 1 | 224–448 | 31, 32, 41 | 26,426,474 | 614,911,882 |

Construct one bank per nonempty $(c,\mathrm{domain},\mathrm{fold})$. A fitting query uses only banks from the **other** fold. Swap roles so every training scan can contribute. The shared fit-only alphabet and architecture are common to both folds. These comparisons are training signals. They are not independent validation results.

For 206, exclude a center from the gradient and scalar-fitting query pool if its nonzero class and instance pair crosses the time split. Keep it available for enrollment. The observed 21 crossing pairs account for 861,534 points. Another 5,693 points, all motorcycle or motorcyclist, have no opposite-fold class support in either domain. Their class distributions come from real enrollment with shared parameters learned elsewhere. They cannot supply independent class-specific query gradients. This leaves 52,174,203 eligible target query points before sampling. All 596 target bicycle points are in the crossing set. The 72 source bicycle returns have target support in the other fold. There is no evidence here for broad bicycle transfer. Static surfaces and background context can still recur across the target time boundary.

At deployment retain both trained banks of a domain for each class, weighting available folds equally **within that domain**. Estimate a domain mixing coefficient from normal queries as described below. If only one domain or fold exists, use its full available mass. A class absent everywhere gets no synthetic prototype. A held-out query with no other-fold support never falls back to a self-match. Evaluate the actual two-fold mixture at validation, because its likelihood need not equal either cross-fitted loss.

**Sampling while retaining rare groups.** Use the full scan for the frozen host. In each training scan and mapped group, sample $m=\min(n,B_d)$ of its $n$ eligible centers uniformly without replacement using a fixed stream keyed by domain, sequence, frame and group. Start with $B_{\rm STU}=512$, $B_{\rm source}=128$ and seed 0. A sampled center represents $w_i=n/m$ points. Apply the query exclusions after sampling. With the observed counts the reference sample has 2,303,261 target and 18,531,234 source centers. These sample sizes are determined by the per-frame class counts and caps. The caps define a first cost allocation. They retain all low-count cells and give every eligible center a positive inclusion probability.

Use $\sum_{i\in\mathrm{sample}}w_i f_i/N$ with the known full eligible count $N$ for a point average of fixed values. Its expectation is the original point average by inclusion probability. Weighted empirical quantiles, ratios, fitted clusters and a model selected on the sample need not be unbiased. Keep a separate record of the actual examples and weights used. A second training draw from the stored sample must account for its own selection probability. It cannot restore an unobserved rare example.

### Nonrandom initialization of the normal law

**Center prototypes.** Within a bank use up to four root representatives of **real paired returns**. For the enrollment metric concatenate the 19 scores, 72 features, remission, and local A and G with availability. Use the standardized training coordinates. For each of these five families divide by the square root of its dimension, with missing local values filled by zero and a mask in each local family. This equalizes the scale of the five squared errors under equal per-coordinate second moments. It is a clustering metric, never an alarm formula.

Begin at the real point closest to the weighted centroid. Add the point with greatest weighted squared distance to its closest existing representative until four distinct prototypes exist or all residual distances vanish. Alternate nearest assignment and replacement by the actual member closest to the cluster's weighted centroid. The latter minimizes the within-cluster sum of weighted squared distances by completing the square. Retain old assignments and centers on equal cost, otherwise resolve ties by native identity. Each accepted change decreases a finite partition objective. No global clustering optimum follows. Use a single-state control and compare a larger bank only at matched exposure.

**Backoff for sparse conditional counts.** For nonempty weighted observations with empirical frequency $f$, define $n_{\rm eff}=(\sum w_i)^2/\sum w_i^2$ and $B(f,p)=(n_{\rm eff} f+64p)/(n_{\rm eff}+64)$. With no observations return $p$. This effective count accounts for unequal sampling weights. It does not remove temporal correlation. The mass 64 is a proposed shrinkage scale. Begin from a strictly positive pooled distribution with a half count on every valid symbol, and successively specialize to bank, root and acquisition stratum. For the root prior use cluster proportions with range-specific frequencies backed off to those proportions. Use distances $[2.5,10),[10,25),[25,50]$ m for the initial strata. The continuous attention inputs allow more flexible behavior later.

**Avoid multiplying 92 redundant marginal histograms.** In the declared center order allow at most one earlier parent per symbol. Select the parent with largest empirical conditional mutual information $I(X_t;X_p\mid c)$ on mapped 206 fitting data, breaking ties by channel index and omitting zero-gain edges. This minimizes the sum of conditional entropies over this restricted graph family, since $H(X_t\mid c,X_p)=H(X_t\mid c)-I(X_t;X_p\mid c)$. It is an optimum of unsmoothed empirical prediction in this family, with no guarantee after shrinkage or transfer. For each root, back off its parent-conditioned frequency to the unconditioned root channel. Fit the retained local A and G histograms from that root's actual patch members. Condition them on the same acquisition strata when supported and fall back through the bank. These positive base predictions define $d^0$. The causal Transformer can learn additional dependencies.

### Local templates from measured pairs

A local template answers a precise question. Within a normal class and a viewing condition, which relative depths accompany a given change in reflected intensity? A root partition optimized over an entire object need not preserve this relationship.

At a visible address $b$ let $u,v$ be the coarse A and G magnitude symbols from Section 2. Use a stratum defined by class, bank, range bin, address and the outer slot in the same direction. Give that outer slot three observed states, missing, normalized depth magnitude below 2, or at least 2. These quantities belong to $h$. Never put preceding test G values into a prior shared with A. Let $P$ be the weighted $4\times4$ table of **actual pairs**, backed off within the same bank, class and direction using $B$ above. Rows and columns for merged bins may be removed. Use $p,q$ for the row and column marginals as column vectors. A row with no real support in the parent is absent. With no visible pairs anywhere at the address, fall back to a marked product of pooled stream laws with no local pairing claim.

For $d$ valid coarse cells of a stream let $K_d=(1-\eta)I_d+\eta\mathbf1\mathbf1^\top/d$ with $\eta=1/16$. Denote the two row-stochastic matrices by $K_A,K_G$, set $p'=K_A^\top p$, $q'=K_G^\top q$ and $\xi_0=n_{\rm eff}/(n_{\rm eff}+64)$ for the current stratum. Begin with $\xi=\xi_0$. The following gate fit can adjust it. Use one **local** mode for each supported A row $k$. Start it at

$$
\pi_b^0(k)=p_k,\quad F^l_k(u)=K_A(k,u),\quad
G^l_k(v)=\xi\sum_z\frac{P_{kz}}{p_k}K_G(z,v)+(1-\xi)q'_v .
$$

In this display $F^l_k,G^l_k$ are coarse probability vectors. Give each local token the real pair closest to the row's weighted centroid and its empirical statistics. The fixed smoothing matrices operate on probabilities only. All assigned modes have actual donors. To predict a refined symbol, multiply its coarse probability by a normalized positive within-cell frequency for sign and subdivision from the same bank, shared across local modes after conditioning on that coarse cell. Use the same backoff. Summing the refinements recovers each coarse mass exactly.

Multiplication and summation over $k$ give the initial local joint law $P^l$ and its pairing residual,

$$
P^l=\xi K_A^\top P K_G+(1-\xi)p'{q'}^\top,\qquad
P^l-p'{q'}^\top=\xi(1-\eta)^2(P-pq^\top).
$$

For the second identity the original residual has zero row and column sums, so the uniform parts of the two kernels vanish. Both smoothed marginals are preserved under the independent control. Any nonzero empirical association survives with a known factor when $\xi>0$. This proof concerns the local draw at initialization. It does not describe the whole root mixture after fitting. Equal directions, many rays and many states need not provide independent evidence.

**How many templates can matter?** When $\xi>0$ the coarse matrix also satisfies

$$
P^l=K_A^\top\,[\xi I+(1-\xi)p\mathbf1^\top]\,P\,K_G .
$$

Both smoothing kernels are invertible for $\eta<1$. The middle factor is the identity on $p$ and scales every zero-sum vector by $\xi$. Thus the rank of $P^l$ equals the rank of $P$. A full-rank four-by-four table needs at least four product components and the row construction attains four. Statistical noise can also create full empirical rank. Use held-out prediction to assess the benefit. This argument justifies a local capacity. It does not justify four center prototypes.

For the center alone denote its observations by $A_0$. Given the bank, root, class and context, $A_0$ is independent of G after summing out local A. Thus $I(A_0;G\mid c,h,\mathrm{bank})\le\log M_0$ in the model. Four roots can convey at most $\log4$ nats of average center-to-G information within a bank. This ceiling concerns a normal-law expectation. An individual contradiction can be much larger. Measure predictive saturation, the effective number $\exp H(\pi_0)$ and actual changes in the ranking before increasing the root budget.

**A smoothing failure worth repairing.** At the initial local draw with shared within-cell refinements, $P^l\ge(1-\xi)p'{q'}^\top$. Hence the initial local pairing log ratio is bounded above by $-\log(1-\xi)$. For the count rule $\xi_0=n_{\rm eff}/(n_{\rm eff}+64)$, a stratum with 64 effective observations permits at most $\log 2$ nats. Even 16 independent such local factors total only 11.09 nats. This is a bound for that factorization, not for the whole detector. In particular, a root can carry additional evidence and the other three ratios can also trigger. The next step fits this strength to observed normal queries.

### Fitting the initial gates and starting the network

**Domain weights.** For each acquisition domain use one initial fraction $\lambda_d^0$ of probability on the other domain when both are available. At deployment the query sensor determines which domain is local. For fitting query $i$ let $u_i,v_i$ be the same-domain and other-domain probabilities in its annotated group. With only one supported domain give it weight one. At deployment first average the available folds of each domain. The number of source points never determines this prior.

Initialize each domain fraction at $1/2$ and minimize

$$
-\sum_i w_i'\log((1-a)u_i+av_i)-\log a-\log(1-a),\qquad 0<a<1.
$$

Use the within-domain group weights below and the weighted query distributions. Rescale the total weight of each domain fit to the number of represented query scans. For a shared fit use the mean of the two normalized domain objectives, rescaled to the total represented scans. The symmetric Beta$(2,2)$ term keeps the logit finite. The second derivative is

$$
\sum_i w_i'\frac{(v_i-u_i)^2}{[(1-a)u_i+av_i]^2}+a^{-2}+(1-a)^{-2}>0.
$$

The derivative changes sign between the endpoints. Find its unique root by bisection in scaled log arithmetic. If the predictions agree, the prior selects $1/2$.

**Jointly initialize retention and local pairing.** At each slot $b$, keep all other parameters fixed. Compute the four **full point** probabilities in the true group with only that slot changed. The four settings use the retained root, the independent local product, the count rule $\xi_0$, and the local table at $\xi=1$ wherever the stratum has observed pairs. With no such observations use zero for all local pairing strengths. Denote the resulting four-vector by $z_i$. All four entries use the same observed data. These are alternatives for modeling a normal observation and no mismatched sample is labeled anomalous.

Fit a single vector $a=(a_r,a_0,a_p,a_1)$ for the slot on the probability simplex. Let $a^0=(1/2,0,1/2,0)$. Solve

$$
\min_{a\ge0,\ \mathbf1^\top a=1}
-\sum_i w_i'\log(z_i^\top a)
-\log a_r-\log(1-a_r)+\tfrac12\|a-a^0\|_2^2 .
$$

The objective only uses opposite-fold training queries. Its Hessian contains the identity plus $\sum_i w_i' z_i z_i^\top/(z_i^\top a)^2$ and a nonnegative diagonal term from the two logarithms. The solution is unique with $0<a_r<1$. At identical predictions the anchor is recovered. The two extra terms are minimized at the anchor, so even the unpenalized query log loss cannot increase relative to that slot's anchor with the others fixed. Solve this small convex problem by a simplex-constrained Newton step with line search, checking equality of derivatives on positive coordinates and no smaller derivative on zero coordinates. Scaling $z_i$ by its largest entry leaves the optimum unchanged.

Fold the solution back into the original block at **no additional inference branch**,

$$
s_b^0=a_r,\qquad
\xi_b(h)=\frac{a_p\,\xi_0(h)+a_1\mathbf1\{n_{\rm eff}(h)>0\}}{1-a_r}.
$$

The equivalence is exact because the local G emission is affine in $\xi$, its A emission and within-cell refinement laws are fixed, and each root product contains the slot exactly once. This equivalence is used before any neural residual is learned. Initialize all slots at $a^0$, fit the domain fractions, do one coordinate sweep over the 16 slots, then refit the domain fractions. Reuse the remaining root factors under their current values. These are conditional optima for normal prediction. Neither joint global optimality nor AP optimality follows.

**Exact initial decision.** Use deterministic sinusoidal code rows for addresses and group identities. Use distinct rectangular cosine-basis projections with cyclically shifted frequencies for internal heads, unit LN scales, zero LN offsets and nonconstant inputs from the observed templates. For a square width $d$, an orthonormal choice is $C_{kl}=\sqrt{(2-\mathbf1_{k=0})/d}\cos[\pi k(l+1/2)/d]$ for zero-based indices. Take the appropriate rectangle at the larger dimension, assigning disjoint output slices to heads of a layer. These are initial coordinates. The observed probabilities above supply the initial discrimination.

Zero only the **final corrections** $a_{jtv}$, the output map producing $u_t$ and the output query maps for prior, retention and domain-logit corrections. Initialize the opposite key projections distinctly and nonzero. Add a learned acquisition and class correction to $\operatorname{logit}\lambda_d^0$ only when both domains exist. At zero corrections the network reproduces the measured probability model in its own scoring path. No historical anomaly parameters, alarm scores, pseudo-anomalies or donor detector are inputs. Statistical enrollment and scalar fitting count as initialization work.

A zero output map blocks its upstream gradient on the first update. Its own gradient can be nonzero because its input is nonconstant. Check the output-map gradients first, then the encoders after the first actual update. A one-state softmax has zero logit gradient by construction. With identical retained and local laws the gate has no identifying signal. Inspect the change in $U,V,J$ and the final ranking, not only whether gradient tensors exist.

### A proper objective aimed at rare normal errors

For a real normal point take the **true mapped group** $c$. Factor the same $J_c$ in two orders, all A then all G, and all G then all A. In either order let $q_t$ be its predictive distribution given the actual prefix, computed by Section 3. The first stream uses the corresponding marginal. The second uses all observations from the first. The sum of the log losses in either order equals $-\log J_c$. Averaging these two training views does not double the likelihood. At deployment use the single joint law.

For a real observed symbol $y$, let $q$ denote the predicted categorical distribution at its prefix. Use the fixed positive reference $r=\nu_t$ from Section 4. An ordinary log loss on a rare observation gives a target-logit gradient approaching $-1$ as $q_y\to0$. A heuristic that first floors the forecast $q_y$ and then differentiates an extra bounded penalty can lose its entire extra logit gradient in this limit. Weighting a log loss by the observed symbol's rarity can also change its optimum. We need enhanced gradients **and** a proper predictive loss.

**Start from the desired sensitivity.** Choose $\epsilon=1/64$, $c_\epsilon=\sqrt\epsilon$ and

$$
w(s)=\frac12\left(1+\frac1{\sqrt{\epsilon+(1-\epsilon)s}}\right),
\qquad z_v=\sqrt{\epsilon+(1-\epsilon)q_v/r_v}.
$$

The function is decreasing in $s$, equals one at $s=1$ and lies between $1/2$ and $9/2$. The exponent and cap are design choices. Specify the derivative of the loss with respect to each probability before enforcing the simplex constraint,

$$
\frac{\partial\ell}{\partial q_v}
=w(q_v/r_v)\frac{q_v-\mathbf1\{v=y\}}{q_v}.
$$

These derivatives separate by coordinate, so they integrate to a scalar loss. An explicit primitive, up to terms independent of the forecast, is

$$
\ell(q,y;r)=\frac12\left[-\log q_y+
\sum_v\frac{2q_v}{z_v+c_\epsilon}
+\frac1{c_\epsilon}\log\left(1+
\frac{2c_\epsilon(z_y+c_\epsilon)r_y}{(1-\epsilon)q_y}\right)\right].
$$

Indeed $2q_v/(z_v+c_\epsilon)=2r_v(z_v-c_\epsilon)/(1-\epsilon)$ has derivative $1/z_v$. The last log is $\log[(z_y+c_\epsilon)/(z_y-c_\epsilon)]$ before its prefactor. Its scaled derivative is $-1/(q_y z_y)$. Use the displayed positive sum with log-sum-exp in log coordinates for a small $q_y$. No probability floor or synthetic observation enters the forecast.

**Proof of propriety.** For a true conditional law $p$, average the specified derivative over $Y\sim p$ and integrate from $p$ to $q$ coordinatewise. The regret is

$$
\mathcal R(p,q)=\mathbb E_p[\ell(q,Y;r)-\ell(p,Y;r)]
=\sum_v \int_{p_v}^{q_v} w(t/r_v)\frac{t-p_v}{t}\,dt
\ge\tfrac12 D_{\rm KL}(p\Vert q).
$$

The integrals are nonnegative in either direction. Without the weight they sum to KL because $\sum_v(q_v-p_v)=0$. Use the limiting convention for $p_v=0$. Strict positivity of the weight gives equality to zero only at $p=q$. This proof needs a fixed $r$ at the prefix. Differentiating through a forecast-dependent reference would require a new derivation.

**What it controls.** Consider the symbols $A=\{v:q_v\le ar_v,\ q_v\le bp_v\}$ with $a>0$ and $0<b<1$. For each such symbol, integrate the nonnegative regret over $[q_v,q_v/b]\subseteq[q_v,p_v]$. There $w(t/r_v)\ge w(a/b)$. Consequently

$$
\mathcal R(p,q)\ge p(A)\,w(a/b)\,[\log(1/b)-1+b].
$$

The bracket is positive. This controls unexpectedly underpredicted **normal symbols at a fixed prefix**. It provides no direct guarantee for the number of high-scoring normal points.

**Gradient and scale.** If $q=\operatorname{softmax} l$ and $d_v=w(q_v/r_v)(q_v-\mathbf1\{v=y\})$, then $\partial\ell/\partial l_v=d_v-q_v\sum_u d_u$. In particular the target derivative divided by the ordinary log-loss derivative is

$$
\frac{\partial\ell/\partial l_y}{q_y-1}
=(1-q_y)w(q_y/r_y)+q_y\sum_{v\ne y}\frac{q_v}{1-q_y}w(q_v/r_v).
$$

This is a convex combination in $[1/2,9/2]$. For fixed positive $r_y$ it tends to $9/2$ as $q_y\to0$. At $q=r$ the log-loss gradient is recovered exactly. These facts concern the predictive logits. They do not bound every neural parameter gradient.

For the two complete chain orders $\sigma$ use

$$
\mathcal L_i=\tfrac12\sum_{\sigma\in\{A\to G,G\to A\}}
\sum_{t=1}^{L_i}\ell(q^\sigma_t,x^\sigma_t;r^\sigma_t).
$$

By iterated expectation and the KL chain rule its expected excess risk is at least $\frac12 D_{\rm KL}(P_c\Vert J_c)$. The correct joint law is the unique observable optimum if representable, with the usual qualification that predictions at zero-mass histories are unconstrained. Latent parameters and true OOD performance remain unidentified. In a restricted model the optimum can differ from that of ordinary log prediction.

### How the learning signal reaches T, A, G and the gates

For $-\log J_c$ in one bank, let $w_j$ and $\gamma^r_{bj},\gamma^l_{bk}$ denote the full posteriors in Section 3. Put $L_b^{\rm local}=\sum_k\gamma^l_{bk}$. For logits before the corresponding sigmoid or softmax the derivatives are

| Logit | Derivative |
| --- | --- |
| Root prior $j$ | $\pi_0(j)-w_j$ |
| Retain at $b,j$ | $w_js_{bj}-\gamma^r_{bj}$ |
| Local prior $b,k$ | $\pi_b(k)L_b^{\rm local}-\gamma^l_{bk}$ |
| Emission of a valid symbol $v$ | $\gamma[d(v)-\mathbf1\{v=x_t\}]$, with that emission's root or child responsibility |

These follow by differentiating the sum over latent assignments. For several banks multiply each internal derivative by its bank posterior. The bank softmax derivative is its prior minus its posterior. An entirely missing slot contributes zero to its own gate and emission gradients. A shared parameter collects every path by the chain rule. For the full proper loss differentiate the actual prefix ratios with the weighted derivative above. An observation that changes the paired posterior can now change the learning signal to the opposite stream, even when neither predictor is given the other's future targets.

The final hard minimum is a decision rule outside the proper objective. Its derivative at a unique minimum is the winning group's derivative **including the shared reference**. Ties can be nondifferentiable. The proposal jointly optimizes all learned conditional laws feeding this rule. It does not pretend that the absent unknown distribution supplies an AP gradient.

### Allocating training effort

Use two empirical risks, one per acquisition domain. In domain $d$ normalize the positive sampled weights over eligible query centers of each represented group. Call the resulting distribution $\mu_{dc}$. Let $p_{dc}$ be that group's fraction of total weighted eligible query mass and $u_{dc}$ uniform over represented groups. Use

$$
\alpha_{dc}=\frac{\sqrt{p_{dc}u_{dc}}}{\sum_k\sqrt{p_{dk}u_{dk}}},\qquad
\mathcal L_d=\sum_c\alpha_{dc}\,\mathbb E_{i\sim\mu_{dc}}\mathcal L_i .
$$

The geometric mean minimizes $D_{\rm KL}(\alpha\Vert p)+D_{\rm KL}(\alpha\Vert u)$, since the objective equals twice the KL to the normalized geometric mean plus a constant. This splits the difference between point-weighted risk and giving 72 source bicycle observations the same total influence as hundreds of millions of vegetation returns. It is a training compromise. Neither the class weights nor sampling rates become deployment priors.

**Variance at fixed batch size.** Draw $n_c$ independent centers with replacement from each $\mu_{dc}$ and combine their mean gradients with weights $\alpha_{dc}$. For a fixed parameter vector let $\sigma_c^2$ be the trace of the within-class gradient covariance under this sampling law. Conditional on the current allocation, the estimator is unbiased for the empirical domain gradient and its variance trace is $\sum_c\alpha_{dc}^2\sigma_c^2/n_c$. The continuous optimum at equal cost is $n_c\propto\alpha_{dc}\sigma_c$. With a minimum of one draw per group, assign each remaining draw to the largest $\alpha_{dc}^2\sigma_c^2/[n_c(n_c+1)]$. This is the exact integer optimum for known variances. Each extra draw has a decreasing marginal gain, so an omitted larger available gain can replace any smaller choice.

For the initial run use 512 centers per domain per update, accumulating tiles of 128 while preserving group weights. Every 512 updates, including before the first, estimate $\sigma_c^2$ on disjoint random streams using two independent eight-draw training means $g_1,g_2$. The estimate $4\|g_1-g_2\|^2$ has the right expectation under the draw law. Keep pilot draws out of that step's gradient. Start with equal variance proxies for missing estimates. Allocation with noisy estimates is an approximation to the variance optimum. The independence here concerns randomized draws from a fixed empirical pool, not physical independence of road points.

### Joint updates under domain shift

Write $g_T,g_S$ for target and source gradients on the same trainable parameter vector. Let $D$ be a positive diagonal preconditioner. Find the closest direction to the combined update $D(g_T+g_S)$ in squared $D^{-1}$ norm subject to $g_T^\top d\ge g_T^\top Dg_T$. Projection onto this half-space gives

$$
d=D\left[g_T+g_S-
\min\left(0,\frac{g_T^\top Dg_S}{g_T^\top Dg_T}\right)g_T\right].
$$

For zero target gradient use $d=Dg_S$. For a conflict the multiplier cancels exactly the adverse component, since $g_T^\top d=g_T^\top Dg_T$. Otherwise the original sum is feasible and already optimal. This is a target-prioritized variant of the projection idea in [Yu et al.](https://arxiv.org/pdf/2001.06782). Apply it **after** accumulating the two complete gradients. Additional momentum, decoupled weight decay or a second preconditioner could invalidate the stated property.

For $\theta^+=\theta-\eta d$ with $\eta>0$, if the current target loss has an $L$-Lipschitz gradient along the step, its upper change is $-\eta g_T^\top d+L\eta^2\|d\|^2/2$. Thus a sufficiently small step decreases this batch's loss when $g_T^\top d>0$. There is no such guarantee for a different batch, a target-only unseen class or real AP. Projection is nonlinear, so the final direction is generally biased relative to the same operation on population gradients. Compare to an ordinary equal-domain update to isolate its effect.

| Setting for the proposed first run | Value and rationale |
| --- | --- |
| Trainable path | Jointly update both prefix encoders, spatial attention, template encoder, priors, gates and categorical heads. Freeze the semantic host, measurements, enrollment identities and counts. No trainable detector is imported. |
| Preconditioner | Start $v_0=0$. Set $v_t=0.99v_{t-1}+0.01(g_T^2+g_S^2)/2$ coordinatewise. Use $D_{aa}=1/(\sqrt{v_{t,a}/(1-0.99^t)}+10^{-8})$. No extra momentum or weight decay. |
| Budget | At most 8,192 joint updates, 4,194,304 optimization draws per domain before pilot costs. All sampled reference centers contribute to the banks. Repeated stochastic queries do not constitute a full pass through all source points. |
| Step size | Linear warmup from zero to $3\times10^{-4}$ over the first 256 updates. Then cosine decay to $3\times10^{-5}$ at update 8,192. No rollout-time adaptation or dropout. |
| Candidate times | 0, 1,024, 4,096 and 8,192 updates. The zero-update candidate already includes normal statistical fitting. Stop on invalid probabilities, broken identities or nonfinite gradients. |
| Arithmetic | Preserve host arithmetic. Use full precision without AMP for the first neural implementation, float64 for accumulated log evidence and diagnostics, and the unchanged evaluator's score precision at export. Validate chunking on identical slots, scores and ties. |

These widths, batch sizes and step sizes are reproducible starting choices. The proofs justify local optimization subproblems under their assumptions. They do not identify the best nonconvex optimizer or a universally optimal update count.

### How close would normal likelihood have to be?

For covered groups, average the conditional KL errors over the real context and group weights to get $K$. By the log-sum inequality the KL of the observable mixture is at most $K$. Coarsening to the event $S\ge t$ gives

$$
d_{\rm bin}(f\Vert f_{\rm model})\le K,\quad
d_{\rm bin}(u\Vert v)=u\log(u/v)+(1-u)\log((1-u)/(1-v)).
$$

If $f_{\rm model}\le v=e^{-t}<a$ and $K<d_{\rm bin}(a\Vert v)$, then $f<a$ by monotonicity on these intervals. At $t=12.5-\log4$ and $a=7489/N$ the sufficient KL limit is about $1.31\times10^{-5}$ nats per point. This is an absolute discrepancy against the true law. A similar change in observed loss cannot establish it. If an uncovered fraction $u$ is present, the worst-case total FPR becomes $u+(1-u)f_{\rm covered}$. A tiny unsupported group can dominate the bound.

**A coverage stress calculation.** Relative to the mapped groups present in 206, the 201 normal validation sequence contains $411{,}739+70{,}141=481{,}880$ parking or unmapped returns, i.e. $u=0.0097923$ under the archive's binary convention. Suppose only for this calculation that this fraction carried over to the evaluation population. To meet the sufficient count budget $7489/N$, even with zero false alarms on the remaining normals, at most $(7489/N)/u\approx0.395\%$ of those returns could trigger. The actual evaluation fraction and its errors are unknown. This is a sensitivity calculation. The count budget is sufficient for a particular AP bound, never a necessary condition for attaining that AP.

### Checkpoint selection without OOD labels

Use 201 as **normal validation**. Evaluate the full two-fold mixture at the four declared times. Select the smallest mean of $\mathcal L_i$ under the same geometric class-weight construction on the represented validation groups, breaking exact ties in favor of the earlier candidate. The primary loss needs only the true group's predictions. Keep the unweighted point loss, per-group losses and the pure log-loss comparison visible. A zero-update win is a valid outcome.

Before accepting the best trained candidate, compare its **actual all-class score** with the initial model on every mapped validation center in native point order. For $n$ such centers let $k=\lceil 10^{-4} n\rceil$ and define

$$
T_k(S)=\frac1k\sum_{i=1}^k S_{[i]}
=\min_z\left[z+\frac1k\sum_{i=1}^n(S_i-z)_+\right],
$$

where $[i]$ denotes descending order. Any $z$ between the $k$th and $(k+1)$th values is a minimizer, proving the identity with ties included. On 201 this examines 4,915 normal points. Use the trained candidate only if $T_k(S)$ does not increase relative to initialization. Otherwise retain initialization for the predeclared comparison. Report both candidates and which groups occupy the tail, including parking. This limits scoring cost to at most two full all-class passes on 201. Report the selected candidate's mapped normal behavior on source drive 34 separately.

The fraction $10^{-4}$ specifies a proposed tail stress test, not a detection threshold. It is independent of the anomaly labels. The safeguard can reject a beneficial ranking, and a uniform shift can pass it without changing AP. It supplements the proper loss and cannot replace the real evaluation. There is no post-hoc calibration by sequence, ground-truth group or predicted class. The high-scoring tail on ordinary normal scenes need not match that on the anomaly-conditioned benchmark.

Even for independent normal trials with a fixed threshold and zero false alarms, a one-sided 95% upper bound is $1-0.05^{1/n}$, since the zero-event probability is $(1-f)^n$. Reaching $7489/N$ by that argument would require 77,519 independent trials. A single drive with correlated returns does not provide that guarantee. Report drive-level variation and exposure. Do not count points as independent trials or convert a scan-level rate into a point-level rate.

### Why a better normal fit can lower AP even here

Take one group, one three-symbol appearance measurement and no G. For a uniform discrete base measure the reference is $B_A=U/2+1/6$ elementwise. Thus $E=3/4+1/(12U)$ decreases in the predicted normal mass. Let true normal probabilities be $(0.0003,0.0002,0.9995)$ and all unknowns produce the first symbol. An initial model swaps the first two probabilities. Fitting the exact normal law decreases expected NLL by $0.0001\log(1.5)$ nats, yet moves the second symbol above the first. At the original validation prevalence the resulting AP falls from 60.08% to 47.45%. The proper validation risk also prefers the true law. In the population, the largest $10^{-4}$ fraction has the same score in both models, since both assign the smaller predicted mass 0.0002 to a symbol occurring at least that often. Thus the proposed tail check can pass while AP falls.

### How to audit performance retention

On a fixed labeled comparison population, suppose score changes have independently justified intervals $l_i\le S_i'\le u_i$. For example, if the absolute changes in $\log U,\log V,\log J,\log B_A,\log B_G$ for a point are bounded across groups by $d_U,d_V,d_J,d_A,d_G$, then

$$
|S'-S|\le d_J+\max\{d_A+d_J+d_U,\ d_G+d_J+d_V,\ d_U+d_V,\ d_A+d_G\}.
$$

The triangle inequality bounds the four log numerator laws $B_AJ_c/U_c$, $B_GJ_c/V_c$, $U_cV_c$ and $B_AB_G$. Both levels of log-sum-exp and the minimum are 1-Lipschitz in the maximum norm. Subtraction of $\log J_c$ costs the additional $d_J$. This comparison requires the same groups, measurement space, coefficients and aligned inputs. Sort the positive lower endpoints in descending order as $l^+_{[k]}$. The $k$th highest actual positive score is at least $l^+_{[k]}$. At most $F_k^+=\#\{i:Y_i=0,\ u_i\ge l^+_{[k]}\}$ normals can precede or tie it. Therefore

$$
\mathrm{AP}'\ge\frac1P\sum_{k=1}^P\frac{k}{k+F_k^+}.
$$

This evaluates the consequences of a justified perturbation bound or numerical uncertainty. It cannot compare unrelated score scales from an archived AP alone. Use actual paired AP when both sets of scores exist. Labels used in this audit belong to evaluation and cannot determine training updates or checkpoint selection.

## 7. What could still defeat the model?

| Failure | Why it matters | Discriminating comparison |
| --- | --- | --- |
| The two streams repeat the same evidence | A frozen host already encodes shape | Measure the incremental predictive value and OOD ranking change from G at fixed A and context. Compare actual pairings to $U_cV_c$. |
| A rare normal mode is absent | All supported groups reject a legitimate point | Audit false alarms by actual group where available. Keep unknown fine labels separate. Examine parking and other coverage gaps in held-out normals. |
| A broad group excuses unknowns | A group with $J_c=B_AB_G$ caps the local control. Sharing the reference limits its veto but cannot create separation. | Compare local, shared and fully pooled scores with identical laws. Track the winning group and its penalty on missed anomalies. |
| A context feature reveals the target | Near-perfect normal prediction can coexist with perfect prediction of unknowns | Withhold the entire inner patch from the context computation and compare with acquisition conditions alone. Check normal boundaries next to unknowns separately. |
| Discretization erases distance | An extreme value and a routine return can share the same cell. The reference may coincide with the one-channel normal law | Preserve overflow symbols, measure collision frequency and compare a finer fixed representation. |
| The reference is too diffuse | Probability assigned to impossible observations reduces power on real ones | Compare the pooled predictor alone against the analytically relaxed reference with the same fitted normal law. |
| Local choices explain an impossible whole | Independent local draws can select mutually incompatible parts of different exemplars | Compare all-retained, all-local and learned gates on the same enrollment and alphabet. |
| An unknown has a coherent known appearance and shape | No contradiction appears in the available features | Record this failure separately from missing normal support. More layers cannot recover information the observations discard. |

### Minimal evidence that would justify an independent replacement

1. **Inspect the initial decision before training.** On normal training scans compare the real deployment computation to direct probability calculations at zero corrections. Match original slots and masks, the two marginals, the paired law, the two reference stages, class winners, final scores and ties. Perturb future token embeddings at the predictor input and check that earlier distributions are identical. Check the limits of missing G, identical templates and zero local dependence. Score the untouched initial candidate on the labeled benchmark only in the declared final comparison. Never use that AP to fit the model or choose a training step.
2. **Test the central mechanism.** At fixed measurements compare A alone, G alone, the separate and shared class controls, $S^\times$ and $S$. Retain the same priors, contexts, group set, masks, templates and marginal probabilities. Recompute every affected numerator. A small direct table with the same coarse probabilities can equal the local bank at initialization. To claim value for learned T, compare predictive gain and ranking against such a model with matched inputs and capacity. A useful dependence alone does not establish the need for a particular parameterization.
3. **Isolate learnable attention.** Compare empirical initial probabilities, a fitted model with no learned spatial dependence and the complete model. Keep real context, reference counts, parameter budgets and supervision comparable where applicable. Repeat the comparison with learned memory parameters initialized without pair identity but matched marginals if attributing gains to enrollment. Report costs. A favorable decomposition alone does not establish that this is the unique useful architecture.
4. **Measure the full ranking.** Use identical eligible returns and the same score precision, tie policy and evaluator for every variant. Compare against original SERVE. Report AP, AUROC, FPR95, recall at low false-positive counts and lost or recovered instances. Report per-sequence behavior and paired variation by resampling entire sequences and recomputing pooled AP. The 19 validation sequences cannot establish deployment transfer. No post-hoc spatial filter inherits the pointwise proof automatically.
5. **Interpret failures.** A normal likelihood gain without a paired OOD ranking gain leaves the main premise open. A repeated loss of rare normal support, no added conditional information, or a gain explained entirely by changing training exposure argues against replacing the original system. Keep the original result as reference until matched evidence establishes retention. Keep the evaluation population unchanged across comparisons.

### What real normal measurements support

Two small **descriptive checks** used training data only. They ask whether a paired probability table predicts observed local geometry better than the product of its own marginals. Neither of these preliminary checks involved ATG initialization, gradient training or anomaly evaluation. Both checks used the two sides of the training partition in Section 6 with roles reversed. They were restricted to training frames and used no anomaly scores. The different frames in the second check still come from the same drives.

In each scan take 2,048 mapped centers at native ranks $\lfloor kn/2048\rfloor$. At each visible inner ray use the four normalized depth-magnitude cells from Section 2. A positive mean $\log[P_{\rm paired}(u,v)/(P_A(u)P_G(v))]$ means the pair improves the normal conditional log prediction at fixed marginals. Pairs share rays, objects and frames. Their count must not be used as an independent sample size.

**First check.** Use 206 frames $28+56j$ for $j=0,\ldots,7$ and frames 400 and 1,600 from each source training sequence. Within each domain test two A quantities separately, the negative of the score at the annotated class and the local absolute remission contrast. Use the opposite side's quartiles for the chosen A quantity. Estimate each $4\times4$ table with one half count per entry, then mix it with its own product of marginals using joint weight $n/(n+64)$ for cell-stratum total $n$. Empty training strata yield zero gain. The simple conditions are class, range bin and direction including scale. Expanded conditions also retain the outer slot state and whether the preceding G slot was missing, below 2 or at least 2. Previous geometry is legal in this diagnostic of conditional prediction. It is excluded from the shared ATG prior.

| Domain and conditioning | Visible pairs | Center class score, nats per pair | Local contrast, nats per pair |
| --- | ---: | ---: | ---: |
| 206, simple | 257,466 | +0.01394 | +0.04069 |
| 206, expanded | 257,466 | −0.00150 | +0.02158 |
| CUDAL, simple | 376,533 | −0.00024 | +0.01378 |
| CUDAL, expanded | 376,533 | −0.00348 | +0.00802 |

The expanded center statistic lost on average in both domains. More conditioning can remove signal or leave too few observations per table. This result challenges reliance on one class score for cross-modal verification. It does not show that the full center vector is useless.

**Second check.** Use 206 frames $42+56j$ for $j=0,\ldots,7$ and frames 700 and 1,900 from each source training sequence. Apply the explicit local smoothing kernel in Section 6 with unit sample weights, quartiles from the opposite **target** half for both domains and only the declared pre-observation stratum. Use zero gain when the same group and direction have no reference support. The independent control has the identical smoothed marginals.

| Data | Visible pairs | Pairs with parent support | Mean log gain over all pairs | Frames with positive mean |
| --- | ---: | ---: | ---: | ---: |
| 206 | 257,414 | 256,415 | +0.02845 | 8 of 8 |
| CUDAL training | 376,773 | 376,047 | +0.01155 | 12 of 12 |

The second check supports enrollment from **local paired measurements**. It provides no estimate of how far an unknown point will move in the ranking. Neither check certifies that a learned template beats a direct conditional table or that the new method preserves SERVE AP. The two checks differ in frames, conditioning and smoothing, so their numerical difference is not an improvement estimate.

### Cost of an exact first implementation

The inventory and pilot used a 24-core host with about 23 GiB RAM and a 16,303 MiB RTX 5080 Laptop GPU. These are design constraints. Full-run throughput and peak memory have not been measured.

- Storing the 92 center channels as float32 for all 1,283,736,192 mapped training points would require 472.4 GB before contexts or working space. Stream full scans through the host. Retain the declared centers, their addresses and sampling weights. At a budget of 2 KiB per extracted row and 1 KiB per encoded row, overlapping both for 20,834,495 rows would take about 64.0 GB. This is a sizing allowance. Check actual records and available space before materialization. Do not hold the dataset in RAM.
- The largest inference tile has 19 groups, at most four domain-fold banks each, four roots and four independent states per local slot. At 16 bins the raw emission volume per point is at most $19\cdot4\cdot16[92\cdot4+32(4+4)]=758{,}784$ logits. A 128-center float32 tile for that array alone is 370.5 MiB. A true-group, opposite-fold training tile with two domains needs at most 9.75 MiB for its logits. Neither number includes gradients, encoders or workspace. Process class tiles, normalize a channel over its whole alphabet, then retain the required log masses. Preserve all group contributions to the reference.
- Evaluate the diffuse reference by the coefficient recurrence or Gauss–Legendre quadrature on $[0,1]$ with $\lceil(L+1)/2\rceil$ nodes. A product of $L$ affine factors has degree at most $L$ and an $n$-node Gauss rule integrates through degree $2n-1$. Invalid positions are identity factors. Use the active length in the singleton term and handle the empty stream separately. This is an exact polynomial identity before floating-point rounding.
- The deployed head has to score all supported classes. A full pass over mapped 201 alone could involve up to 37.3 trillion scalar emission logits. Time the actual forward, backward, memory transfers and slot reconstruction on real scans before assigning a run duration. Arithmetic feasibility does not demonstrate that a full benchmark is fast.

### Mathematical and numerical checks

The following finite checks use mathematical inputs or the named training samples only. Their purpose is to find implementation and derivation errors.

- A two-layer tensor check at width 64 and four heads found zero dependence on the current and future symbol embeddings at all 108 A and 16 G positions. A spatial permutation changed the pooled output by at most $8.9\times10^{-16}$ and changing masked rows had no effect. At zero output projection the input gradient was exactly zero and the projection gradient was nonzero in this example. This checked the attention equations with mathematical inputs.
- Enumerating all 128 latent assignments in a three-slot model with two roots and three independent local modes verified both marginal laws, the joint law, full posteriors and both cross-modal prefix calculations. This included every visibility mask, causal within-stream dependence, both gate endpoints, fractional gates and state-dependent gates. Across 29,832 scalar comparisons the largest absolute difference was $1.12\times10^{-15}$ or smaller.
- Central differences with and without missing observations agreed with the 290 prior, retention and emission derivatives within $8.0\times10^{-11}$. The integrated proper-score regret identity was checked on 1,200 probability triples, its tail inequality on 14,400 cases and its derivative on 2,200 logits with error below $3.0\times10^{-10}$.
- On 1,500 positive tables with one to 19 classes the shared alternatives normalized, the per-class evidence means were at most one and the pooled-gap identity and both score bounds held. The pairing kernel and its smoothed independence control agreed on both marginals to within $10^{-12}$ in the second training-data check. Another 900 small laws checked normalized prefix extensions, missing streams and the per-stage score bound. In 240 convex slot fits, 7,440 direct and folded mixture probabilities agreed within $1.12\times10^{-16}$.
- For 128 mathematical inputs using 19 classes, four banks, four root and four local states and masked slots, CPU float64 coefficient integration and GPU float64 quadrature agreed within $4.6\times10^{-13}$ on log masses and scores for point/class tiles $(128,19)$, $(37,7)$ and $(15,1)$. The rankings were identical. This tested aggregation from selected log emissions, excluding host and neural execution.
- In 100 four-group problems with ten draws, the integer allocation matched exhaustive search. The projection check covered 998 conflicting and 1,002 nonconflicting gradient pairs. Neither validates empirical optimization quality.
- All nonconstant binary label strings of lengths 2 through 9 and contiguous score tie partitions gave 173,740 rankings and 840,078 threshold checks for the grouped AP identity and count bounds. The interval bound also passed 32,100 small cases. The binomial examples use finite sums. These checks do not measure ATG performance.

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
