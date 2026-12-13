# SERVE

Each LiDAR return is scored by the support it receives from **one shared
set of normal explanations**. [train.py](train.py) contains enrollment, the
network, optimization and prediction. [prepare.py](prepare.py) fixes the
LitePT host, data boundaries and evaluation. The current model uses no
detector weights, old scores, retrieval targets, optimizer moments or
teacher losses. Reliability 207 is an external comparison only.

## Independent initialization

Use the [environment](requirements.txt), the fixed STU data under
`STU_ROOT` (default `~/Data/STU`) and the frozen semantic host
`assets/host.pt`. This host was previously adapted on STU 206. Rebuilding
that backbone from public weights is outside the detector training recipe.

From a fresh checkout with these inputs, run the following commands once.
Each output directory must be new. The local workspace already has both
outputs. The backward check never calls the optimizer step.

```bash
python train.py train assets/runs/normal --steps 0
python train.py train assets/runs/normal-check --checkpoint assets/runs/normal/initial.pt --steps 0 --check 12
python -m unittest discover -s tests
```

The 315 fit scans from sequence 206 are split into disjoint temporal blocks.
45 scans supply 184,320 normal enrollment queries. The other 270 scans
supply 4,096 normal queries per update. Probe and calibration scans are
excluded. There are 17 observed mapped classes in both fit subsets. The host
still returns all 19 logits. Unmapped normals have no class loss.

For each normal query the dictionary pairs native features and logits with
angular context and the measured log-range residual. Deterministic median
splits within admissible class sets form 512 groups. Every template stores
a real representative scan and slot, counts and fitted statistics. The
representative is an example near the center, not the entire template.
Orthogonal cosine matrices, unit gains and zero biases overwrite constructor
draws. The normal dictionary supplies the origin of the learned coordinates.

## What determines a score

The 15 transformer layers (width 256, 16 heads) interact across the three
roles within each template. A encodes appearance, T represents the semantic
profile and G encodes physical context and range statistics. Each template
produces a learned appearance center, a context key and conditional range
parameters. This calculation is shared across returns. Context queries
select among all templates without hard retrieval.

For each target ray, the model forms context from other directions on the
unit sphere. It excludes all occurrences of the target direction, rounded
to six decimals, before aggregation. The two neighborhoods contain up to
8 and 32 other directions. Neither center features nor host logits enter
the range prediction. The full-scan semantic host sees the center as part
of the observed appearance. Missing surrounding rays give neutral geometry
and the enrollment prior.

For template j, π is its normalized context weight. A is the log cost of
normalized appearance mismatch plus the negative log agreement of native
class probabilities with the template profile. G is the negative log ratio
of the conditional Student-t density of log range to its own peak.
The network scores a return directly by

```text
S = -log Σ_j π_j exp(-A_j - G_j)
q_j = π_j exp(-A_j - G_j + S)
S = E_q[A] + E_q[G] + KL(q || π)
```

The last identity gives exact accounting up to floating-point rounding.
The KL term measures the shift in template weights after observation.
These are compatibility energies. They do not identify causal contributions
or give a calibrated probability of an anomaly.

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

The score file has one float32 per input slot and zero for empty slots.
The optional NPZ includes observed slots, native logits and labels, scores,
`components` in appearance, geometry, KL order, the top posterior template
index, its responsibility and its representative `source_frame_slot` in
STU 206. Every component averages over the full posterior. The top template
alone does not account for the score.

## Training plan

Start with one seeded pass through all 270 optimization scans, using
1,105,920 observed normal queries. The diagnosis is whether joint fitting
improves ranking over the independent initialization without losing coverage.
AdamW uses a learning rate of 0.0001, no weight decay and unit gradient
norm clipping. The host and empirical anchors stay fixed.

The support loss averages the deployed score. A mapped point additionally
pays the negative log posterior mass of all admissible templates. Together
these terms give the negative log support restricted to allowed explanations.
The third term fits the normalized conditional log-range density, including
the scale penalty absent from the peak-relative score. No anomaly labels or
development scores enter these terms.

```bash
python train.py train assets/runs/normal-207 \
  --checkpoint assets/runs/normal/initial.pt --seed 207 --steps 270 --seconds 1800
```

Check the completed steps in `fit.json`. The time cap may stop a run early.
Resume from its `model.pt` with the same seed and the remaining number of
updates in a fresh directory. The saved optimizer and draw index continue
the original stream. Only evaluate the planned endpoint.

```bash
python prepare.py evaluate assets/runs/normal-207-dev \
  --checkpoint assets/runs/normal-207/model.pt --parent assets/runs/normal-dev
```

Report paired AP, AUROC, FPR95, calibration, point and instance exchanges
at all operating points and measured costs. Maintain Reliability 207 as
a separate external benchmark. Do not promote an initialization or a
training-loss improvement as a validated detector. Use [results.tsv](results.tsv)
for measurements. The original scoring implementation and its training
instructions remain in Git at revision `8cad115`. Older references to a
Direct Field teacher in the historical research instructions apply only to
that earlier model family.

## Pretraining checks and limits

On the local RTX 5080 Laptop GPU, 12 backward passes reached all 196
parameter tensors (10,265,600 scalars) with zero updates. After the first
draw, input and backward computation averaged 0.609 s per scan. Allow
about 3–4 minutes for 270 steps including estimated optimizer overhead.
The first run uses a fixed one-pass endpoint with an 1800 s safety cap.
The initial checkpoint is already enrolled. No optimizer step has been
timed or validated on this endpoint.

Template frequency and standardized context distance set the base prior.
A learned bilinear term starts at the identity. Using only normalized dot
products would limit a pairwise odds correction to exp(2). On 78 pedestrian
queries in the normal probe the median base mass was about 0.077%.
The bilinear term removes the bound, but learning useful odds for rare
normal returns remains an open question. The dictionary size, neighborhood
sizes, grouping algorithm, class affinity and Student-t family are fixed
modeling choices. The host and enrollment statistics are frozen. Joint
training covers the detector, including the learned offsets and routing.

## Zero-update result

Full Dev-192 with paired native outputs and slots took 210.5 s.
These numbers describe the untrained detector. Its severe loss of precision
and strict coverage makes it unsuitable for deployment.

| Model | AP (%) | AUROC (%) | FPR95 (%) | Strict points | Strict scan-instances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reliability 207 | 52.076 | 98.636 | 7.132 | 3990 | 131 |
| Independent initialization | 1.107 | 95.093 | 21.095 | 3 | 3 |

The identity-initialized routing matrix preserved every score and point
signature from the initial cosine implementation. The paired evaluation
is in `assets/runs/normal-dev/result.json`. Keep the historical benchmark
and weights in `assets/runs/reliability-207-dev` and
`assets/runs/reliability-207`. The previous implementation at `8cad115`
is required to run the historical model. Improvement over the independent
start alone would be insufficient to recover the previous performance.
