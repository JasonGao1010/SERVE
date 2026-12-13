# SERVE

[train.py](train.py) learns a continuous predictive distribution over LiDAR
returns. [nuscenes_data.py](nuscenes_data.py) joins labeled training keyframes
and registered context. [prepare.py](prepare.py) retains the deployed LitePT
host, STU splits and evaluator. The current author-directed recipe replaces
the historical teacher and STU-only training assumptions in program.md. No
legacy detector weights, lookup tables, thresholds or distillation targets
are required. The STU-adapted host in `assets/host.pt` remains frozen.

## What is a template?

For a target direction, T is a continuous distribution over the expected
log range G and observed appearance A (point features and native logits).
Its parameters are functions of the surrounding LiDAR geometry. There is
no prototype index or predetermined number of normal modes.

1. Group identical directions at six decimal places. Interleave direction
   coordinate bits to order the unit sphere. Along the binary tree path
   to the query, each sibling summarizes a disjoint region by relative
   direction, mean and spread of log range, and number of directions. All
   other directions appear once. The target and repeated returns on its
   ray are excluded. With no neighbors, the model gets empty context.
2. Learned attention pools regions across scales. A six-block residual
   network predicts the joint location, positive scales, dependence of
   appearance on log range and Gamma shape. Center observations only enter
   when measuring a residual. The observed host appearance uses the full scan.
3. Write g = G − μG and a = A − μA − B g. The innovations are (g, L a)
   with learned unit lower triangular L. This change of coordinates has
   unit determinant. Given a shared precision λ, the innovations are
   independent centered Gaussians with variances σ²/λ. The precision
   follows Gamma(h,h) in shape-rate convention, with h > 1.
4. Integrate λ analytically. With dimension D and E equal to half the
   squared standardized innovation norm, the posterior is Gamma(h+D/2,h+E).
   The anomaly score is the joint negative log density in these coordinates.

```text
S = sum(log σ) + D/2 log(2π) + log Γ(h) − log Γ(h+D/2)
    + D/2 log h + (h+D/2) log(1+E/h)
  = Epost[appearance cost] + Epost[range cost] + KL(posterior || prior)
```

The density is unimodal per context. A shared precision can discount
simultaneous deviations in both modalities. Individual density costs may
be negative and depend on coordinate units. The decomposition is exact
accounting, with no causal or calibrated anomaly-probability interpretation.
The joint likelihood can favor frequent backgrounds and includes many more
appearance coordinates than range coordinates. Test rare normal returns,
geometry sensitivity and alarm concentration before drawing conclusions.

## Data and supervision

- Use the project CUDA environment, [requirements.txt](requirements.txt)
  and the official `nuscenes.utils.splits.train` from the local nuScenes
  devkit 1.2.0. The environment exposes this via system site packages.
  Its package metadata pins NumPy below 2, so it is kept separate from
  the pinned host requirements. Verify the split import in a new environment.
  Set `NUSCENES_ROOT` (default `~/Data/Nuscenes`) and `STU_ROOT`
  (default `~/Data/STU`) as needed.
- The official nuScenes train split has 700 scenes and 28,130 labeled
  keyframes. The reader verified 513,487,750 eligible return targets in
  the local copy. Only 14 explicitly mapped categories in the STU distance
  interval [2.5,50] m provide supervision. Drivable surface and vegetation
  have set-valued targets. Excluded categories may occur in raw context.
  This mapping is a transfer assumption, not an official STU inlier label.
  Unlabeled sweeps, validation scenes and occupancy labels are excluded.
- Rotate LiDAR axes into ego orientation, keeping the sensor origin, and
  divide byte-scale intensity by 255. Use the next labeled scan in the
  same scene (previous at the end). Transform its points into the current
  frame using calibrated origins and ego poses. For static surfaces require
  a matching category, mutual nearest 3D neighbors and mutual angular
  visibility. Predict the same measured target again with registered
  context, hiding its closest direction. This is an extra conditional
  observation. Matches may still be imperfect. Moving objects contribute
  only single-frame targets. Deployment needs one scan.
- STU 206 contributes all 38,189,873 eligible points across the 315 fit
  frames per epoch. The 35 normal probes measure validation NLL. They
  overlap the frozen host's historical exposure. No probe gradients,
  calibration fitting, Dev-192 training, reserved validation or test access.
  STU 201 retains its original calibration role.
- Each observation contributes joint NLL and, where mapped, the negative
  log probability of its admissible semantic set under the predicted
  appearance logits given range. Average their sum over all observations
  of a scan, including registered examples. Each scan is one AdamW step
  with zero weight decay, learning rate 0.0001 and unit gradient clipping.
  Blocks of 16,384 bound memory. The final partial block contributes at
  the same per-point weight. Large scans and small scans have equal step
  counts. No category reweighting or anomaly target is used.

## Start and resume

Run at the Git root. New runs require fresh output directories. The local
zero-update checkpoint already exists. To rebuild it on a fresh checkout
use the first command block. The check does no optimizer updates. Cosine
bases, identity coupling, unit normalization gains and zero biases replace
constructor draws. The network dimensions are read from the fixed host.
This initialization contains no fitted detector knowledge.

```bash
python train.py check assets/runs/continuous-init --check 16
python -m unittest discover -s tests
```

Run one pretraining epoch followed by at most three adaptation epochs.

```bash
python train.py train assets/runs/pretrain --stage pretrain \
  --checkpoint assets/runs/continuous-init/initial.pt --epochs 1 --seed 207
python train.py train assets/runs/continuous --stage adapt \
  --checkpoint assets/runs/pretrain/model.pt --epochs 3 --seed 207
```

A full external pass produces the transfer checkpoint. Adaptation resets
AdamW and updates all detector weights jointly. The initial transfer
checkpoint competes with every adaptation epoch on mean STU normal probe
joint NLL. Stop at the first non-improvement and keep the lowest NLL in
`model.pt`. If no epoch improves, this file contains unchanged transfer
weights with zero adaptation steps. NLL selection cannot guarantee AP.
Every 100 steps and at epoch boundaries, `last.pt` records the optimizer
and permutation position. To resume an interrupted run, repeat its command
with `--resume` in place of `--checkpoint PATH`, keeping the same directory,
seed, learning rate and epoch cap. Inspect `fit.json` for completion,
training exposure, extra views, validation history and time.

After both stages finish, evaluate the selected model against the original
external benchmark. Keep the zero-update report for the learning contrast.

```bash
python prepare.py evaluate assets/runs/continuous-dev \
  --checkpoint assets/runs/continuous/model.pt --parent assets/runs/reliability-207-dev
```

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

The default prediction path uses `assets/runs/continuous/model.pt` after
adaptation. Before training, pass `--checkpoint assets/runs/continuous-init/initial.pt`
explicitly for diagnostics. The score file contains one float32 per slot,
zero for missing returns. The optional NPZ has slots, logits, semantic IDs,
observed scores, the three cost components in A/G/KL order, posterior mean
precision, context location (`expected`, log range first), innovation scales,
Gamma shape and conditional appearance given the measured log range.

## Local checks

On the RTX 5080 Laptop GPU, two initializations produced identical weights.
The final 16+16 backward-only checks reached all 47 parameter tensors
(3,254,292 detector parameters) with zero changes. They covered 296,596
nuScenes targets, 87,463 registered examples and 1,961,024 STU targets.
Peak allocated CUDA memory was 1.62 GB. On STU 206 frame 9, the maximum
absolute discrepancy between the sum of components and the stored float32
score was 0.0000153 over 124,741 returns.

Excluding the first draw per stage, mean scan times including data and
backward were 0.449 s on nuScenes and 0.835 s on STU. This suggests
3.51 h for the external pass and 4.4 min per target pass before optimizer,
checkpoint and validation overhead. Allow roughly 4–5 h for the full plan.
Runtime and convergence after updates remain unmeasured.

The historical Reliability 207 weights and paired scores remain in
`assets/runs/reliability-207` and `assets/runs/reliability-207-dev`.
Use revision `8cad115` for that detector. The retired discrete initialization
is documented at `bd1854b`. See [results.tsv](results.tsv) for measurements.

## Untrained reference

The full zero-update Dev-192 evaluation took 149.2 seconds.

| Model | AP (%) | AUROC (%) | FPR95 (%) | Strict points | Strict scan-instances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reliability 207 | 52.076 | 98.636 | 7.132 | 3990 | 131 |
| Continuous initialization | 0.023 | 4.039 | 99.986 | 0 | 0 |

The initial model is a research starting point only. Neither pretraining
nor adaptation has run. Read `assets/runs/continuous-init-dev/result.json`
for all budgets and paired differences.
