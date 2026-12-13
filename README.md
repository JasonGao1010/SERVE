# SERVE

The active detector in [train.py](train.py) estimates joint normal support on
LiDAR surfaces. The STU-only data pipeline uses the frozen LitePT host in
[prepare.py](prepare.py), with historical nuScenes pretraining and STU
adaptation. No external data, legacy detector, anomaly teacher or historical
scores enter the fit, training objective or inference. Historical models
remain controls. No trained replacement has been promoted.

## What the decision measures

For each observed return, X contains its unit direction, log range,
local RMS plane error and the mean native features of an outer neighborhood.
The inner patch provides two measurements M.

* Mean strongest native logit minus the mean over all classes measures contrast.
* Mean strongest logit retains absolute support even when all logits fall together.

Both averages use the same patch. The inner patch
includes the query and ceil(log N) metric neighbors for N observed returns,
capped at N. The next equally sized group supplies contextual features.
If no such returns exist, its descriptor is zero. The neighborhoods use
disjoint slots. The host still processes the entire scan. The plane error
conditions template predictions without requiring rough surfaces to be
abnormal. These neighborhood and measurement choices are fixed assumptions.
No Gaussian filter, region threshold or
post hoc score correction is applied.

The two measurements share the same winning logit. Estimate their leading
principal direction w in native log units from all fit returns, oriented
toward increasing support. Both coefficients must be positive. The model
evaluates the observed scalar U = w' M. Fixing this event definition during
training prevents the network from changing the comparison target. The
projection can miss deviations orthogonal to w.

For each normal semantic template k, the network predicts a routing
probability q and a conditional logistic CDF F. The deployment score is

```text
P(t | X) = sum_k q(k | X) F_k(t | X)
S = -log P(U | X)
```

P is the modeled probability of a normal observation having support at
most t. All templates may assign very low support simultaneously. No
uniform vote floor constrains the score. The conditional lower tail is
not a calibrated anomaly probability.

The evidence export contains both measurements, their projected terms,
template probabilities, CDFs, posterior responsibilities and two additive
costs. With r equal to the normalized summands of P, the first cost is the
posterior mean of negative log support. The second is KL(r || q). Their
sum is the deployed score before float32 serialization. This identity
explains the computation without establishing causal importance.

## Normal supervision

STU 206 provides 315 fit scans, with every eligible binary inlier included.
Frames ending in 9 are 35 held-out normal probes for this detector. The
frozen host saw sequence 206. STU 201 provides only the fixed 32 calibration
frames. Keep Dev-192 for development evaluation. Neither calibration nor
development labels contribute gradients. Raw scans supply context. Explicit
anomalies are rejected in the fit loader. Unmapped inliers contribute to
normal modeling and receive no invented fine label.

The analytic fit accumulates double-precision class moments over all fit
points. A mapped point restricts initial responsibility to its admissible
classes. Other points use soft native responsibilities. A shared-covariance
linear discriminant initializes physical routing. The projected support uses
moment-matched logistic distributions per class with a pooled scale.
The outer feature columns start neutral in the linear gate. Their weights
and the two residual branches have live gradients. This avoids conditioning
the initial class prior on the host prediction being scored.
Two residual networks start with
identical deterministic cosine bases, so their initial correction cancels.
Training can change routing and template locations and scales jointly.

A fixed reference set supplies comparison levels for normal supervision.
Select one real measurement vector per fit scan with a deterministic
stratified within-scan index. These 315 integration nodes do not define
template counts, alarm thresholds or inference inputs. Draw a level t
independently for each query, excluding its own fit scan. The event is
whether U is at most the projected reference level t. Its probability is exactly P(t | X)
above. No normal return is assigned a synthetic anomaly label.

Optimize the binary log loss for the observed event plus the negative log
posterior mass of permitted semantic templates given that outcome, where
mapped. Their sum is the joint negative log probability of the observed
event and the available label constraint. Evaluate both logistic tails in log space to avoid cancellation.
The log score is proper for these comparisons. Finite comparison levels
and within-class assumptions limit identification in extreme tails.
Improved normal prediction does not guarantee improved anomaly ranking.

Each scan gets one AdamW update using all eligible points in blocks of
16,384. Use learning rate 0.0001, zero weight decay and unit gradient
clipping. Reference draws vary by epoch and fit scan. Validation reuses
the same draws every epoch. Retain a checkpoint only when both the event
and joint validation losses decrease from the incumbent. Start with the
analytic state, stop at the first non-improvement or three epochs, and
store the best state in `model.pt` and resumable stream in `last.pt`.

## Commands

Use the project CUDA environment and [requirements.txt](requirements.txt).
Set `STU_ROOT` if the data are outside `~/Data/STU`. Use fresh output
directories except for an explicit resume. To rebuild the initialization
and check backward passes without creating an optimizer, run

```bash
python train.py check assets/runs/shared-init --check 12
python -m unittest discover -s tests
```

If the initialization already exists, pass
`--checkpoint assets/runs/shared-init/initial.pt` to `check` in a fresh directory.
To evaluate the initialization, run

```bash
python prepare.py evaluate assets/runs/shared-dev --checkpoint assets/runs/shared-init/initial.pt --parent assets/runs/reliability-207-dev
```

Training is a separate operation. For an authorized training run, use

```bash
python train.py train assets/runs/cdf --checkpoint assets/runs/shared-init/initial.pt --epochs 3 --seed 207
python prepare.py evaluate assets/runs/cdf-trained-dev --checkpoint assets/runs/cdf/model.pt --parent assets/runs/reliability-207-dev
```

For an interrupted training run, replace the checkpoint argument and
path with `--resume` while keeping the same directory and options.

## Evidence required before claiming completion

| Requirement | What the current checks can establish |
| --- | --- |
| Single active detector and STU-only fitting | One training path, no external loader. Frozen host history disclosed above. |
| No inherited anomaly targets | Analytic moments use only real STU inliers, mapped labels and native outputs. |
| Learnable joint score | The same conditional CDF is evaluated at reference levels in the loss and at the observation in deployment. Both computational graphs are checked. |
| Physical and appearance inputs | Context channels and physical surface errors enter the decision. Permutations below test context on held-out normals. |
| Explainability | Three marginal costs plus a template redistribution cost reproduce each score. Monotone projected support and the logistic family remain assumptions. |
| Native identity | Paired evaluator checks all native logits, semantic predictions and slot IDs. |
| Convergence and checkpoint quality | Unverified until training. No validation proxy guarantees AP. |
| Full contribution and robustness | A gradient is not a controlled gain. Matched component comparisons and repeated training remain necessary. |
| Protected operating points and AP target | Require paired full evaluation and independent confirmation. No deployment promotion from a zero-update check. |

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

Before training, supply `--checkpoint assets/runs/shared-init/initial.pt`.
The default after training is `assets/runs/cdf/model.pt`. Outputs include
one float32 score per original slot with zeros at absent returns. The NPZ
stores slot IDs, unchanged native logits and semantics, and the decomposition.

## Zero-update evidence

The previous uniform-weight control keeps the same frozen host and spatial
aggregation as predictive-evidence. The latter gains 1.241 AP points
(paired sequence interval 0.527 to 2.624) and one strict scan-instance.
This comparison does not isolate the new detector's mechanisms.

The new initialization uses 38,189,873 normal points.
The fitted projection in (contrast, absolute support) order is
(0.91741807, 0.39792473). These are measured coefficients, never hardcoded.
The fit took 208.7 seconds. Including input, the
11 post-warmup backward checks averaged 1.069 s per scan on the RTX 5080
Laptop GPU. The check allocated up to 2.43 GB
of CUDA tensors. Optimizer time remains unmeasured.
The check at `assets/runs/shared-init/check.json` reached
88 tensors in the training objective and
88 in the deployed score. No parameters
were updated. Normal-probe results use all 4,255,716 eligible observations
with the same levels and targets across interventions. Shuffle only the
specified input columns within each scan. Keeping all marks fixed
isolates context sensitivity, not the value of the full modality.

| Probe | Event NLL | Conditional label NLL per point |
| --- | ---: | ---: |
| Intact | 0.467630 | 0.792493 |
| Shuffled outer features | 0.467630 | 0.792493 |
| Shuffled physical context | 0.555593 | 2.928100 |

At initialization, shuffling outer features is a negative control for
the neutral residual branches. Direct semantic measurements remain active.
The historical signed logistic plane baseline assigned mass to negative RMS errors.
Across the top ceil(N/10000) scores in each probe scan, its geometry term
accounted for 87.02% of total cost.
The lognormal replacement gives 49.29%.
These diagnostics use only held-out normal scans. The lognormal detector
still failed on Dev-192. Its strict budget found no anomaly. That failure
motivated the contextual model. Its conditional independence assumption
was questionable given a 0.888 correlation between the two measurements
across the 315 normal comparison levels. The shared-axis candidate
addresses this dependence. All development comparisons are adaptive.
The active score no longer treats scatter as a negative mark.

## Complete Dev-192

| Detector | AP (%) | AUROC (%) | FPR95 (%) | Strict points | Strict scan-instances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reliability 207 | 52.076 | 98.636 | 7.132 | 3990 | 131 |
| Predictive evidence | 7.232 | 97.413 | 14.077 | 441 | 32 |
| uniform | 5.992 | 97.327 | 12.783 | 404 | 31 |
| surface-cdf | 0.048 | 52.832 | 99.470 | 0 | 0 |
| context-cdf | 1.347 | 94.594 | 21.968 | 96 | 9 |
| shared-cdf | 2.173 | 95.374 | 20.001 | 153 | 13 |

The shared-axis initialization loses 5.059 AP points versus predictive
evidence (95% paired sequence interval -9.843 to -1.962). It retains 11
of the previous 32 strict scan-instances, gains 2 and loses 21. Its
strict recall delta is -3.408 percentage points (interval -6.821 to
-0.735). See the local `assets/runs/shared-dev/paired-evidence.json`.
The working code is a research candidate only. This result fails the
performance requirement. Training has not started.

See [results.tsv](results.tsv) for additional budgets, checkpoint identities
and paired artifacts. Repeated development use precludes a blind-test claim.
To reproduce predictive evidence, use revision cec6df6 with
`assets/runs/support-init/initial.pt`. For Reliability 207, use 8cad115
with `assets/runs/reliability-207/model.pt`. A new score or
gradient check cannot demonstrate trained improvement or the 70% target.
