# SERVE

[train.py](train.py) fits a conditional normal model for STU LiDAR returns.
[prepare.py](prepare.py) fixes the host, split and evaluation protocol.
Detector initialization, optimization, checkpoint selection, calibration
and evaluation use only STU. The frozen LitePT host in `assets/host.pt`
has nuScenes pretraining history and prior STU adaptation. The STU-only
claim applies to the detector data pipeline. Host exposure includes the
normal probe sequence. No external dataset or devkit is needed.

## A data-dependent starting point

The detector fits sufficient statistics of all 38,189,873 eligible returns
from 315 STU 206 training frames. No old detector, handcrafted anomaly
scores or pseudo-outliers enter the fit.

- C is formed from the query direction, the nearest occupied angular scale
  and the mean over all occupied scales. Split azimuth and sine of elevation
  alternately to form equal-solid-angle regions. Each occupied child gets
  one vote. A query leaf and repeated observations on it are excluded before
  context aggregation. The full-scan semantic host can see the center.
- G is log range. F is the 72-dimensional host feature. L contains the
  19 native logits. The host vocabulary defines a discrete explanation K.
  Each K describes a continuous Gaussian distribution over (G,F,L), with
  its own location and shared within-class covariance factors. This can
  express different plausible classes in one context. It does not resolve
  multiple within-class modes with identical context.
- Accumulate first and second moments in double precision. For STU labels
  with a mapping, constrain responsibility to the admissible set. Other
  inliers have soft responsibilities from the frozen host at initialization
  and no fine-label loss during training. This preserves native knowledge
  without requiring historical templates. The class indicator second
  moment uses the diagonal of the responsibilities.
- Solve standardized least squares for the context effects and class
  intercepts. A Schur complement gives the slope of appearance with
  respect to range residuals. Estimate full within-block residual covariance
  separately for F and L. The model assumes conditional independence of
  those two blocks given C, K and G, an approximation because the same host
  supplies both. A numerical diagonal floor protects Cholesky factorization.
- Two trainable residual networks start at the same deterministic cosine
  basis. Their difference starts at zero, preserving the fitted means,
  relative scales and class frequencies. Both receive gradients. They
  subsequently adjust the context-dependent means, scales and mixing
  weights. The analytic regression, class offsets, priors and range slopes
  also learn. Input units and baseline covariance factors stay fixed.

## Training and detection

The generative objective factors as

```text
p(K,G,F,L | C) = p(K | C) p(G | K,C) p(F | G,K,C) p(L | G,K,C).
```

Minimize the negative log marginal likelihood of (G,F,L), plus the
negative log posterior mass of allowed classes where labels exist.
Together these terms give the negative log likelihood restricted to
permitted explanations. No anomaly labels or old detector scores enter
the objective.

For detection, infer q(k) = p(k | F,G,C) without feeding the native logits
into this step. A shared backbone still correlates F with L. Treat this
latent label as one observation of local class proportions. With a
uniform Dirichlet prior, the predictive probability of class k for a new
observation is π(k) = (1+q(k))/(K+1), where K here denotes the vocabulary
size. This explicitly limits the influence of a potentially overconfident
feature model. It assumes one vote per return, regardless of feature width.

The native logits are log prototype supports. Compare the weighted arithmetic
mean of prototype supports to their geometric mean. If all classes have
equal support, the ratio is one. Common shifts of the logits cancel.

```text
c_k = L_k − mean(L)
S = −log sum_k π(k) exp(c_k)
r_k = π(k) exp(c_k + S)
S = −sum_k r_k c_k + KL(r || π)
```

High scores mean weak relative class support. Scores can be negative.
The decomposition gives the semantic evidence and the change of explanation.
This is a support ratio. It is not a calibrated probability of an anomaly.
The ratio ignores a common drop in all class supports and can miss an
anomaly with a confident native prediction.

The scoring role of geometry is deliberately bounded. Compared with uniform
class weights the ratio changes by a factor between K/(K+1) and 2K/(K+1).
For 19 classes, the learned term can change a point score by at most 0.642
in absolute value. The semantic host therefore supplies much of the starting
signal. A matched uniform-prior ablation would be needed to attribute an
AP gain to the learned verifier. The generative logit head supplies training
supervision and does not set class-specific rejection thresholds.

Pool point scores by a Gaussian kernel on the nearest metric returns
including the query. The neighborhood size is 1 + ceil(log N), capped at
the scan size, with median distance as local bandwidth. This fixed spatial
assumption smooths isolated errors and can dilute small objects. Applying
the same averaging to both components preserves their sum. Neither the
spatial kernel nor the Dirichlet prior is tuned on anomaly labels.

## STU training and evaluation

Set `STU_ROOT` if the scans are outside `~/Data/STU`. Every epoch uses
each native training scan exactly once. STU 206 frames ending in 9 are
held out for normal validation (35 frames). STU 201 supplies only the
fixed 32 calibration frames. Dev-192 supplies development metrics.
No probe or calibration gradients, external replay or sparse training
views are used. The density diagnostic only subsamples a held-out STU scan.

One AdamW step averages the restricted loss over all eligible points in
one scan. Blocks of 16,384 bound memory and include the last partial
block. Use zero weight decay, unit gradient clipping and learning rate
0.0001. Select by point-weighted validation marginal NLL, starting with
the initial state. Stop at the first non-improving epoch or after three
epochs. Keep the best state in `model.pt` and resume from `last.pt`.
Checkpoint selection has no access to anomaly labels.

## Start and resume

Run at the repository root. The local `assets/runs/support-init/initial.pt`
already contains the analytic fit. Only on a new checkout, rebuild it with
the normal data, frozen host and project CUDA environment. Each command
requires a new output directory unless resuming explicitly.

```bash
python train.py check assets/runs/support-init --check 12
python -m unittest discover -s tests
```

To repeat the check on the existing checkpoint, use
`python train.py check assets/runs/evidence-check --checkpoint assets/runs/support-init/initial.pt --check 12`.
Neither check creates an optimizer. Use a fresh destination for the report.

To train and then compare against the historical detector, run

```bash
python train.py train assets/runs/support --checkpoint assets/runs/support-init/initial.pt --epochs 3 --seed 207
python prepare.py evaluate assets/runs/support-trained-dev --checkpoint assets/runs/support/model.pt --parent assets/runs/reliability-207-dev
```

To resume an interrupted run, replace the checkpoint argument and its
path with `--resume` and keep the original training options.

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

Before training, pass `--checkpoint assets/runs/support-init/initial.pt`
to predict with the initialized detector. After training the default
is `assets/runs/support/model.pt`. The score file contains one float32 per
slot, zero for absent returns. The optional NPZ includes original slot
IDs, native logits, semantics and pooled scores. The two columns of
`components` give negative semantic contrast and explanation shift. Point-level
quantities include `point_score`, `point_components`, `normal_weights` (q),
`contrast`, `template` (highest r), `responsibility` (its mass),
`expected_log_range` and `expected_appearance`. Neighbor rows index observed
returns, not raw slots. Their weights reproduce the pooled score.

## Initialization evidence

All 35 normal probes are excluded from the detector fit. Values below
are point-weighted. Geometry and logit errors use standardized coordinates.
The logit prediction sees the measured range and native features. Native
features share a host with logits, so this is not independent perception.

| Normal criterion | Reference | Analytic initialization |
| --- | ---: | ---: |
| Joint NLL vs independent unit Gaussian | 130.4525 | 18.6875 |
| Log-range MSE vs training mean | 1.0101 | 0.1208 |
| Native logit MSE vs training mean | 1.0019 | 0.1945 |
| Label NLL vs uniform on mapped rows | 2.9444 | 2.1823 |

All three new scoring variants used identical weights. The final scoring
method followed inspection of earlier development results. These values
are adaptive development evidence.

The STU-only check in `assets/runs/stu-check/check.json` reached all
88 parameter tensors (6,433,380 trainable scalars)
with zero updates. Peak CUDA allocation for the backward checks was
3.18 GB. The single-frame normal density probe
matched 124,741 slots. Correlation was 0.8170
and median absolute shift was 0.2857. Maximum
accounting discrepancy before float32 storage was 5.33e-15.
This diagnostic cannot establish robustness on real sparse sensors.

After warm-up, backward checks including input averaged 1.369 s per
scan on an RTX 5080 Laptop GPU. This projects to 7.2 minutes
per epoch before optimizer, validation and checkpoint overhead.

## Paired Dev-192 results

| Detector | AP (%) | AUROC (%) | FPR95 (%) | Strict points | Strict scan-instances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reliability 207 | 52.076 | 98.636 | 7.132 | 3990 | 131 |
| Prior angular initialization | 0.149 | 67.653 | 80.875 | 0 | 0 |
| class-specific | 0.260 | 83.905 | 71.744 | 0 | 0 |
| support | 0.028 | 25.500 | 99.963 | 0 | 0 |
| predictive-evidence | 7.232 | 97.413 | 14.077 | 441 | 32 |

See [results.tsv](results.tsv) for runtimes and artifact locations.
The historical weights in `assets/runs/reliability-207` require revision
`8cad115`. No new checkpoint is promoted by these zero-update measurements.
A change in normal likelihood does not demonstrate improved AP.
