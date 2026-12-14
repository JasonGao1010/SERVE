# SERVE

SERVE studies single-scan semantic OOD segmentation. A point is anomalous
when its true category lies outside the known set. A pedestrian predicted
as a bicycle is a normal point. A high-confidence prediction of a known
class on an unknown object still counts as an anomaly. STU binary truth
determines evaluation eligibility. The 19 host categories provide partial
normal supervision.

[train.py](train.py) implements a research model based on measured normal
observations. Its mixed-data initialization obtained **1.856% AP** on
Dev-192. The STU-only counterpart obtained **1.868% AP**. Neither meets the
strong-initialization requirement. Both remain at zero optimizer steps.
Reliability 207 retains the historical best AP of 52.076%. No replacement
has been promoted. See the [study and diagnostics](variation.md) and
[ledger](results.tsv).

## What one point score means

The frozen host exposes native features, logits, measured XYZ and original
return slots. It retains its internal two-view inference. The enhancement
uses the public point-aligned interface. It sees no ground truth, poses,
temporal input, historical detector outputs or anomaly teachers at inference.

* Appearance retains all 72 host feature and 19 logit coordinates.
* Geometry uses only XYZ. It measures the nearest eight other returns and
  the following 24. Each ring provides a normalized displacement mean,
  second moment and log-transformed RMS size in radial, tangential and
  vertical axes. The two sampling scales vary in physical extent.
* Context includes neighborhood mean class probabilities, agreement with
  the center and concentration in both rings. A least-squares predictor
  estimates local coherence from real labels, requiring instance agreement
  for labeled things and class agreement for stuff. Its sigmoid gates the
  context coordinates. This monotone gate has no probability calibration.
* A template stores one observed state or two registered states of a
  normal patch. Source sequence, frame, slot and instance identify each
  endpoint. Typed and untyped references participate in one exhaustive
  search. The host winner cannot exclude competing explanations.
* Query and reference share standardized residual encoders initialized
  to identity. A bounded log precision conditions each block on log range,
  elevation and ring sizes. Its initial slopes come from regressions of
  measured repeat errors. Per-template log precisions start at zero.

For each template $m$, score the best admissible state $u$. Let $v$
index appearance, geometry and context. The dimension of block $v$ is $d_v$.

$$
S(x) = \min_{m,u} \sum_v \frac{w_{mv}(q)}{d_v}
  \left\|z_v(x) - [(1-u)t_{mv0}+u t_{mv1}]\right\|_2^2 .
$$

The primary decision uses $u \in \{0,1\}$, following the independent
revisit study. The continuous diagnostic profiles $u \in [0,1]$ by exact
weighted projection. A singleton has identical endpoints. All explanations
can have high residuals. The minimum is an absolute ranking score. It does
not estimate the probability of an unknown class. Relabeling bank metadata
alone cannot change this global minimum. Class identity affects the measured
coordinates, reference allocation and training constraints.

## Data and supervision

The frozen LitePT checkpoint has historical nuScenes pretraining and STU
adaptation. It saw sequence 206. No new nuScenes observations are used.
The fit uses all 38,189,873 eligible normal returns in the 315 STU 206 fit
scans for moments. This includes 948,700 inliers without fine labels.
STU 206 frames ending in 9 supply 35 normal probes. The 32 selected STU 201
frames supply calibration only. The host and decoder have historical data
exposure. The probes do not constitute independent host validation.

The mixed fit adds 7,799,758 mapped normal returns from 88 audited
Panoptic-CUDAL training frames. The [loader](cudal.py) handles the raw
taxonomy, repeated exports and class selection separately. External rows
without a confirmed compatible mapping stay outside the host input. This
also changes available context compared with STU. The STU-only fit uses
the same model capacity and protocol without this augmentation.

The [revisit code](revisits.py) uses three-frame world coordinates and
mutual, unambiguous nearest matches to estimate variation on static
surfaces. Within each class and state-count stratum, the fit selects
observed pairs close to the centers of recursively partitioned cells.
The 512 templates are fixed measured inputs to shared trainable encoders.
The selection algorithm itself has no gradient.

The optimization path uses absolute positive support for the true class
and a negative term only for a competing known-class hypothesis. Given a
fit-derived reference cost $b$, these are
$\mathrm{softplus}(D^+-b)$ and $\mathrm{softplus}(b-D^-)$.
Unmapped inliers or examples without an eligible true-class reference
receive global positive support only. Such a fallback can strengthen
an incorrect class explanation. It supplies no fine-class target. The
spatial term regresses measured neighbor agreement. Both the loss and
inference use the same distance function.

Exclude both endpoints within ten frames of the query and reuse of its
nonzero instance ID within source sequence and class for the loss and
its reference cost. Standardization, regressions and selection use pooled
fit data. This exclusion protects against direct self-matching. A
separate grouped check recomputes estimates on the other folds before
measuring held-out support. The normal probe is held out from all these
estimates. The loss boundary never sets the reported alarm threshold.

## Reproduce the study

Use the CUDA environment in [requirements.txt](requirements.txt), local
`assets/host.pt`, and the unchanged manifests and historical evaluation
directories. Override `STU_ROOT` and `CUDAL_ROOT` if the datasets are outside
`~/Data/STU` and `~/Data/Panoptic-CUDAL`. Use fresh output directories.
The tracked code excludes checkpoints and raw score arrays.

```bash
python -m unittest discover -s tests
r=assets/runs
python train.py audit "$r/cudal-audit"
python train.py study "$r/variation-study"
python train.py check "$r/variation" --study "$r/variation-study" --cudal "$r/cudal-audit/result.json" --check 3
python train.py check "$r/variation-stu" --study "$r/variation-study" --check 3
for name in variation variation-stu
do
  python prepare.py evaluate "$r/$name-dev" --checkpoint "$r/$name/initial.pt" --parent "$r/reliability-207-dev"
done
python train.py cohorts "$r/variation/cohorts.json" "$r/variation-dev" "$r/variation-stu-dev" --checkpoint "$r/variation/initial.pt"
python train.py compare "$r/variation-dev" "$r/variation/initial.pt" --with-control "$r/variation-stu-dev" "$r/variation-stu/initial.pt"
python train.py cross-fit "$r/variation/cross-fit.json" --study "$r/variation-study" --cudal "$r/cudal-audit/result.json"
python train.py probe "$r/variation/coverage.json" --study "$r/variation-study" --checkpoint "$r/variation/initial.pt"
```

Each `check` verifies gradients without an optimizer. Reproduce a single
diagnostic checkpoint with `python train.py control INITIAL.pt MODE NEW.pt`.
The paired replay computes all controls in one pass and checks every
original score against the full primary evaluation.

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

The default checkpoint is the mixed research initialization. Supply
`--checkpoint assets/runs/variation-stu/initial.pt` for STU only. The score
file has one float32 per source slot, with zeros for absent returns. The
archive contains original observed slots, logits, native semantics, scores,
winning template and endpoint sources, class (-1 if untyped), position and
three additive costs. Independent diagnostic matches have no unique joint
witness and cannot export that explanation.

## Optimization status

Formal joint optimization was withheld after the initialization failed.
The separate training entry is `python train.py train RUN --checkpoint INITIAL.pt`.
Use `--resume` instead of the checkpoint argument on interruption.
One step uses an entire fit scan, splitting the computation into blocks.
AdamW uses zero weight decay, gradient norm clipping at one and a default
learning rate of 0.0001. A new epoch must improve the two support losses
in sum without increasing spatial error or the number of mapped mistakes
in the probe tail. Otherwise stop and keep the previous model. This
selection heuristic has no demonstrated relationship to anomaly AP.
No optimizer trajectory or convergence claim is available.

The [immutable benchmark](prepare.py) and [historical campaign](program.md)
are unchanged. This independent initialization study uses no teacher.
Historical checkpoints remain reproducible from their respective revisions
in the ledger. The previous shared-CDF implementation is at `d6db1fc`.
