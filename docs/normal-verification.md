# Template-guided Complementary Normal Verification

This report describes the normal-verification comparison at source revision `b2a150e`. [Current model](../README.md)

## Question and comparison

Can a model trained to verify actual normal references improve continuous anomaly ranking on fixed Dev-192? The single comparison uses trained V1 as its parent. V1 assigns a common zero score to 2,660 of the 8,450 anomalous returns. With those ties and the positive/zero partition fixed, even perfect ordering of its positive-score returns would cap official AP at 68.5348%. Its observed AP was 0.3573%. The bound identifies a limitation of that particular score vector. It does not apportion the observed error among the encoder, references and readout.

The candidate changes the representation, template enrollment, training objectives and readout together. A paired difference measures their combined effect. Use the same normal splits, seed 206, a batch of 128 primary queries, an optimizer budget of 1,800 seconds and the complete official Dev-192 evaluation. Compare the final trained checkpoint once with the retained V1 scores. The primary metric is pooled AP. Apply the existing paired and operating-point decision criteria. The 32 sequence-201 calibration frames, Dev-192 labels and the remaining validation frames supply no fit targets. [V1 baseline](category-support.md) · [Evaluation and selection protocol](../program.md)

## What a score measures

Each joint reference is a real enrolled return with appearance, physical structure and a relation coordinate. Let $a$ and $g$ be the minimum appearance and geometric energies over their normal references. Each energy has the form $e=\log(1+D/\sigma^2)$ with squared distance $D$ and a positive scale shared by references in the same role. Each positive increase in $D$ increases that energy. The anchored distances retain half the frozen squared distance and half the current learned squared distance. The references use the same encoders as the query. The joint relation coordinate is computed in a shared appearance/geometry/template attention space.

For a specific joint reference $p$, sum its appearance, geometric and relation energies and a one-sided context penalty. The context predictor and the acquisition prior use the same fixed target identities. For prior probability $p_0$, context probability $p_c$ and normal-fitted mixture parameter $0\leq\gamma<1$, the penalty is $[\log(p_0/((1-\gamma)p_0+\gamma p_c))]_+$. Its maximum is $-\log(1-\gamma)$. Missing context contributes zero. Let $j$ be the minimum complete sum across the joint bank. The deployed score is

$$s=(1-\lambda)(a+g)+\lambda j.$$

Every paired reference projects into both marginal banks, and each additional cost is nonnegative. Therefore $j\geq a+g$ and $s\geq a+g$. The two modalities can use different marginal winners. A single joint winner must account for both observations together.

## Supervision and interpretation

For a mapped normal return, restrict the same energy calculation to references supported by each candidate class $k$. The target for $q_k=(1-\epsilon)\exp(-s_k)$ is one for the observed class and zero for other covered normal classes. Unmapped inliers remain eligible for normal reference and physical learning. A wrong normal class supplies evidence about a specific class match. It continues to be a normal observation. The unrestricted deployment energy can be lower than every class-specific energy when the marginal winners belong to different classes or an untyped reference wins. Class verification alone cannot establish open-set ranking.

Physical pretraining compares squared embedding distances with the Gaussian-kernel squared distance between two empirical distributions of actual local LiDAR offsets. Repeated observations of reliably registered surfaces provide a separate invariance signal. The metric includes within-patch diagonal terms, as appropriate for the squared distance between empirical measures. A geometric match is a correspondence estimate and can be affected by motion, occlusion and sampling. [Gretton et al., A Kernel Two-Sample Test](https://jmlr.org/papers/volume13/gretton12a/gretton12a.pdf)

Joint training uses actual normal reference identities and class verification. Its reference risks and the normal-tail objective are estimated within the normal fit population. The read-only probe and final Dev-192 report measure different things. In particular, a lower normal tail or better discrimination among known classes does not establish a gain on unknown objects. An aggregate comparison on this development population cannot establish transfer to another sensor or dataset.

## Fixed implementation for this comparison

The appearance anchor whitens the complete native feature vector, logits and shift-invariant semantic ambiguity with a ridge-regularized covariance. A learned local residual adapts it. The geometry encoder separately represents return-level structure and occupied parts and regions, using shared 0.35, 0.7 and 1.4 m spatial cells. The physical target uses measured return offsets at three resolutions with Gaussian bandwidths of 0.2, 0.7 and 2.0 m. Training matches a surface only when three consecutive optimizer frames supply mutually consistent nearest observations, tangent planes and fine labels where available. These matches describe a subset of static or locally stable surfaces.

Enrollment first chooses provisional real references in the appearance and frozen geometric coordinates. This memory gives every enrollment return a relation coordinate before relation supervision. The final 128 identities are chosen by class-stratified farthest-first traversal in the role-normalized appearance, geometry and relation coordinates. Each identity carries a trainable token. It also retains the measured input needed to re-encode its metric coordinates after updates. Role-wide squared-distance scales are fitted on the separate scale frames. The coverage guarantee of farthest-first concerns the fixed enrollment metric, per-stratum budget and observed returns.

The four stages allocate 15%, 15%, 50% and 20% of the optimizer budget to physical prelearning, relation and context prelearning, normal class verification and the 99% upper-tail objective respectively. The blind context branch reads raw surrounding geometry and range. Its target uses a frozen center assignment. The conditional predictor and its fitted mixture weight are fixed after prelearning. The tail stage also constrains wrong-class acceptance. A fixed panel of optimizer queries measures the reference risks and feasible updates. Deviations, accepted step fractions, actual compute, retained parameter changes and held-out normal behavior are reported in the fit record.

## Observed normal learning

Source revision `b2a150e` trained on 27,111 repeat pairs from the optimizer split. All 128 reference identities were assigned optimizer targets. The four stages completed 9,831, 9,831, 32,667 and 13,107 updates respectively. The first two stages reached their step limits early. The candidate used 1,565.22 optimizer seconds and sampled 8,375,808 queries. V1 used 1,800.01 seconds and sampled 3,657,216 queries. The endpoint comparison therefore includes differences in training exposure.

On the fixed optimizer panel, combined full-model and appearance verification loss fell from 0.46883 to 0.28593 in the verification stage. In the tail stage, the mean of the worst 1% of correct-class energies fell from 4.08099 to 3.86782. Each accepted state satisfied the empirical risk bounds on this panel. The endpoint joint weight was 0.2460. On all 143,360 read-only normal probe returns, the contextual mixture had mean negative log likelihood 0.93893 versus 1.82775 for the range prior. Every probe return had a positive score. Among the 101,575 probe returns whose two marginal winners both had fine-class labels, 62,330 chose different labels. In 60,424 of those cases, the geometry reference had also received normal enrollment observations of the appearance winner's class.

## Complete Dev-192 result

**DISCARD.** The trained V1 checkpoint remains the deployment and selection parent. The complete benchmark contained 18,904,679 eligible returns and 8,450 positives across 192 scans from 14 sequences. Both score files have identical per-scan native logits, semantics and original point slot signatures. The official metrics were independently recomputed from the saved scores and eligible labels.

| Metric or operating point | Trained V1 | Verification candidate |
| --- | ---: | ---: |
| Pooled AP | 0.3573% | 0.1310% |
| AUROC | 79.7925% | 80.7443% |
| FPR95 | 100.0000% | 46.0113% |
| Anomalies assigned zero | 2,660 | 0 |
| Detected points / scan-instances at 1,889 false alarms | 54 / 17 | 0 / 0 |
| Detected points / scan-instances at 18,896 false alarms | 327 / 60 | 28 / 19 |
| Detected points / scan-instances at 188,962 false alarms | 828 / 87 | 288 / 86 |
| Dev prediction time, 192 scans | 1,966.0 s | 1,028.2 s |

Candidate minus V1 pooled AP was −0.2263 percentage points (95% paired sequence bootstrap interval −0.6399 to −0.0289). Recall at 1,889 false alarms changed by −0.6391 percentage points (95% interval −1.5153 to −0.0822). The candidate eliminated zero ties and achieved 95% recall with fewer inlier alarms. The ordering of high scores deteriorated. At the score threshold that first included 85 anomalous returns (about 1% recall), the candidate included 63,065 inliers and V1 included 3,148. At the sampled normal q99 threshold, the candidate detected zero anomalous returns with 500 inlier alarms on Dev-192. The opposite-half normal calibration FPRs were 0.5412% and 1.5820%.

This is one trained endpoint using one seed and one frozen host. Its gains on the normal verification objectives did not transfer to pooled anomaly AP here. The comparison jointly changed the representation, training examples and readout, so it cannot establish the effect of any one of those changes. The exact commands and artifact identities are in the [ledger](../results.tsv).
