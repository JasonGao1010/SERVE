# SERVE

SERVE studies single-scan semantic OOD segmentation. A point is anomalous
when its true category lies outside the known set. A pedestrian predicted
as a bicycle is a normal point. A high-confidence prediction of a known
class on an unknown object still counts as an anomaly. STU binary truth
determines evaluation eligibility. The 19 host categories provide partial
normal supervision.

[train.py](train.py) implements the current teacher-free spatial ranking
initialization. It reached **9.849% pooled AP at zero optimizer steps**
on full Dev-192, up from 1.856% for mixed normal variation. At the
0.01% inlier FPR ceiling it recovered 787 anomaly points in 40 scan
instances. The selected historical Reliability 207 model retains
52.076% AP and 3,990 points in 131 instances. The new initialization
falls short of the strong starting point sought for training.
See the [paired results](ranking.md) and [ledger](results.tsv).

## How the score is formed

The frozen LitePT host keeps its two-view inference. One scan supplies
XYZ in meters, 72 native feature channels, 19 logits, a vocabulary and
original slots. The enhancement keeps all of these point identities.
It needs no poses, future scans, anomaly labels, old enhancement weights
or teacher outputs at inference.

* **Appearance** uses a signed ambiguity statistic and the fourth nearest
  normal feature distance. For native logits $l$, ambiguity starts at
  $\operatorname{mean}(l)-0.1\log\sum_j\exp(10l_j)$. Losing semantic
  support raises this term. A true inlier can still be ambiguous.
  Feature directions and logits enter separate shared residual encoders.
  The two scalar cues use fit medians and interquartile ranges (IQRs).
  Their sum is divided by a linearly interpolated range-specific IQR.
* **Physical support** uses only measured XYZ. The first eight other
  returns and the following 24 describe two rings in radial, tangential
  and vertical axes. Each supplies normalized displacement means, second
  moments and log-transformed RMS size. One term measures nearest normal
  shape distance. Another measures error predicting the inner ring from
  the outer ring. The two scales vary in physical extent.
* **Templates** store actual observations, including paired observations
  of static patches. Each template has one bounded learned displacement
  shared across its observations. Marginal A and G searches can disagree.
  Joint search minimizes weighted squared distance over the two endpoints
  of each reference, then retrieves four distinct references. Each joint
  comparison must use a single endpoint. Source sequence, frame, slot and
  instance identify the observation.
* **Verification** keeps the absolute joint minimum and checks four
  witnesses against native probabilities, available reference classes and
  measured neighbor distributions. An untyped reference uses its native
  distribution. A softmax over negative distance and mismatch weights the
  mismatch evidence. Any reference can have high cost. The native winner
  never excludes competing explanations.
* **Spatial readout** starts at a local median within one meter and a
  maximum within 0.25 m for appearance. Both include self and at most eight
  other returns. Learned order contrasts preserve translation. The result
  uses the median and IQR of the full scan. Four smooth bounded ramps
  start near their own normal q99 for the two physical and two joint
  cues. The physical cues use a maximum and the joint cues add. Edge
  weights propagate verified evidence using distance, probability
  agreement and score consistency. Learned relative gains combine A, G
  and joint evidence. A bounded region correction uses score dispersion,
  component size and coherence on connected same-prediction voxels.

The encoders start at identity. Fit data initialize the references,
coherence regression, conditional physical predictor, repeatability slopes,
normal quantiles and range scales. The 512 measured templates cover every
observed class and state-count stratum, including untyped points. Recursive
partitions use initial A/G coordinates with square-root class frequencies.
The deployed model can adjust the shared encoders, reference displacements,
metrics, order weights, propagation, gains and region correction. Fixed
choices include neighborhood construction, 30 cm connectivity, template
allocation, shortlist size, initial quantile levels and the form of the
spatial operators. Index selection is discrete. Gradients flow through
the selected distances and the full spatial computation.

## Normal data and supervision

The frozen host has nuScenes pretraining and historical STU adaptation
including sequence 206. In STU 206, fit moments cover 38,189,873 inliers
from 315 scans, including 948,700 without a host class. Frames ending in
9 provide 35 probe scans. They do not constitute independent host
validation. STU 201 supplies the predefined 32 calibration scans.
Historical decoder selection and validation exposure remain relevant.

The mixed model also uses 7,799,758 mapped inliers from 88 audited
Panoptic-CUDAL training frames. The [loader](cudal.py) excludes rows
without confirmed mappings before host input, changing their available
context compared with STU. [Registered observations](revisits.py) provide
37,673 three-scan matches on STU static patches. They inform relative
reliability under changes in range, elevation and sampling density.
A weighted least-squares fit estimates neighbor agreement using true
same-instance edges for labeled things and same-class edges for stuff.
The resulting sigmoid is a gate without probability calibration.

For every fit objective and score-scale estimate, exclude references
within ten frames in the same sequence or sharing the same nonzero
instance in the same class and sequence. Moments and enrollment pool
the fit population. The exclusion protects against direct self-matching.
Input coordinates, edge construction and spatial propagation use full
scans. Only eligible normal returns supply point targets.

## Objective for future training

For deployed score $S$ on each eligible normal point, let
$h=\operatorname{softplus}(S-b)$. The fixed $b$ is a q99 from seven
fit scans and only sets the loss origin. Each scan contributes the mean
of $h$ and the mean among its highest $\lceil N/1000\rceil$ values.
This targets high-scoring inliers, including known semantic mistakes.
It is a normal-only proxy. True OOD AP requires unknown positives and
cannot be identified by these losses alone.

Two auxiliary terms have unit weight alongside the two normal risks.
When both typed matches exist, minimize
$\operatorname{softplus}(D_{true}-\operatorname{stopgrad}(D_{rival}))$.
The competing distance sets the difficulty of the match without directly
pushing a normal observation away. Unknown fine labels have no class
target. The spatial term is the edge-count-weighted squared error of
predicted coherence. Before clipping, remove any component of the summed
auxiliary gradient that opposes the direct risk on the same parameter
tensor. This is a local constraint before optimizer scaling. A prospective
epoch must lower pooled probe tail risk without increasing mean risk.
This selection rule has no established relationship to Dev AP. The
separate training command uses AdamW with zero weight decay and gradient
clipping at norm one.

## Reproduce the initialization

Use the CUDA environment in [requirements.txt](requirements.txt), local
`assets/host.pt`, the fixed manifests and historical evaluation directories.
Override `STU_ROOT` and `CUDAL_ROOT` for data outside `~/Data/STU` and
`~/Data/Panoptic-CUDAL`. Use fresh outputs. The first two data commands
can be skipped when the unchanged audit and measurements already exist.
The second optional comparison uses the numerical diagnostic from
`fd01d41`. Omit its argument if that local historical run is unavailable.

```bash
python -m unittest discover -s tests
r=assets/runs
python train.py audit "$r/cudal-audit"
python train.py study "$r/variation-study"
python train.py check "$r/ranking" --study "$r/variation-study" --cudal "$r/cudal-audit/result.json" --check 8
python prepare.py evaluate "$r/ranking-dev" --checkpoint "$r/ranking/initial.pt" --parent "$r/reliability-207-dev"
python train.py compare "$r/ranking-dev" "$r/ranking/initial.pt" --with-control "$r/variation-dev" "$r/variation/initial.pt" --with-control "$r/ranking-unconstrained-dev" "$r/ranking-unconstrained/initial.pt"
python train.py cohorts "$r/ranking/cohorts.json" "$r/ranking-dev" "$r/variation-dev" --checkpoint "$r/ranking/initial.pt"
```

The check differentiates real fit scans without creating an optimizer.
The replay verifies raw scores, native predictions and original slots
against the official evaluation. The [benchmark](prepare.py) and
[historical campaign](program.md) remain unchanged. The previous
[normal variation implementation](variation.md) is at `56db969`.

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

The default local checkpoint is `assets/runs/ranking/initial.pt`. The
score file contains one float32 per original slot and zero for absent
returns. The optional archive includes observed slots, logits, native
semantics, score, range, coherence, distances, four joint endpoint IDs
and sources, witness weights and four additive contributions (appearance,
physical, verified and regional). The separate command
`python train.py train RUN --checkpoint INITIAL.pt` is for subsequent
joint optimization only. Resume an interrupted run with `--resume`.
