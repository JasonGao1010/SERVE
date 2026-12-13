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

1. Group repeated rays at six decimal places. Split azimuth and sine of
   elevation alternately to form equal-solid-angle cells. For each target
   direction, the occupied siblings on its path give disjoint context
   regions. Each binary split averages its occupied children equally.
   The model observes relative direction, angular spread, square root of
   solid angle, and log-range mean and spread. It never treats a missing
   ray as zero depth. A query leaf is excluded before gathering context.
   A direction with no neighbors uses empty context.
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

Log range, feature and logit axes are standardized with means and population
standard deviations from all 38,189,873 eligible STU 206 fit returns. The
same transform applies to range context and observations. Constant channels
use a unit divisor. These statistics are frozen before external pretraining.
This is target-aware transfer, including the prior STU-adapted semantic host.
It is not a source-only evaluation. The score uses standardized coordinates.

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
  keyframes. The local reader verified 518,919,916 eligible targets from
  the original 18 mapped categories at 2.5–50 m. Use each class's full
  admissible set, including ambiguous road surfaces and riders. Official
  cycle attributes and a unique matching box refine 181,740 target sets.
  Unresolved boxes stay coarse. No old hand-reviewed slot file is required.
  Excluded categories can occur in raw context. This is a transfer assumption,
  not official STU inlier truth. Unlabeled sweeps, validation scenes and
  occupancy labels supply no supervision.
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
  standardized semantic logits given range. Average their sum over all observations
  of a scan, including registered examples. Each scan is one AdamW step
  with zero weight decay, learning rate 0.0001 and unit gradient clipping.
  Blocks of 16,384 bound memory. The final partial block contributes at
  the same per-point weight. Large scans and small scans have equal step
  counts. No category reweighting or anomaly target is used.

## Sensor resolution and the original paper

The [SERVE appendix](https://github.com/JasonGao1010/Anomaly/blob/ab681767dbbd39d0865427b3b3c1a5786d887763/paper/appendix.tex)
describes the shared semantic initializer and the resolution study. The
[original training order](https://github.com/JasonGao1010/Anomaly/blob/a50b82038122bb7439a2fe184b624e9c3f906710/src/train.py)
and [set-valued mapping](https://github.com/JasonGao1010/Anomaly/blob/a50b82038122bb7439a2fe184b624e9c3f906710/src/data.py)
inform this training recipe. The historical backbone combined nuScenes
semantic pretraining with eight STU passes and source replay. Today's
detector uses the frozen host and optimizes the new density instead.

- Keep every native STU training scan. Derive its ring IDs from original
  slot identities preserved across empty returns (128 rows of 1,024 slots). Check decreasing
  median elevations. Estimate a nuScenes reference pattern as the median
  of the per-ring median elevations from the first training keyframe of
  each of 700 scenes. Match only in-field elevations to the closest STU
  row, without duplicates. All 315 fit scans retained 24 matching rows.
  Run the host and context encoder again on the retained returns. Each
  adaptation epoch adds 7,304,117 repeated sparse targets. This training
  view cannot emulate differences in intensity response, timing or noise.
- Replay one source scan after every four STU scans as in the paper.
  There are 78 source updates per adaptation epoch. The schedule shuffles
  general source scans without replacement. It omits the original priority
  pools based on hand-reviewed refinements. This is a training budget,
  independent of the ratio of sensor beam counts.
- The [paper resolution test](https://github.com/JasonGao1010/Anomaly/blob/ab681767dbbd39d0865427b3b3c1a5786d887763/paper/beam_sensitivity.py)
  partitions native rows into four interleaved phases. Our check restricts
  this to one normal probe (206 frame 9). Recompute each 32-row view from
  scratch and scatter back by slot. Every observed return has one paired
  score. This holds return identity fixed. It measures density sensitivity
  separately from the field-of-view-matched training augmentation.

## Start and resume

Run at the Git root. New runs require fresh output directories. The local
zero-update checkpoint already exists. The final backward-only recheck is
in `assets/runs/angular-check/check.json`. To rebuild it on a fresh checkout
use the first command block. The check does no optimizer updates. Cosine
bases, identity coupling, unit normalization gains and zero biases replace
constructor draws. The network dimensions are read from the fixed host.
Only the fitted coordinate moments and the frozen host supply data-dependent initialization.

```bash
python train.py check assets/runs/angular-init --check 16
python -m unittest discover -s tests
```

Run one pretraining epoch followed by at most three adaptation epochs.

```bash
python train.py train assets/runs/pretrain --stage pretrain \
  --checkpoint assets/runs/angular-init/initial.pt --epochs 1 --seed 207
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
adaptation. Before training, pass `--checkpoint assets/runs/angular-init/initial.pt`
explicitly for diagnostics. The score file contains one float32 per slot,
zero for missing returns. The optional NPZ has slots, logits, semantic IDs,
observed scores, the three cost components in A/G/KL order, posterior mean
precision, context location (`expected`, log range first), standardized innovation scales,
Gamma shape and conditional appearance given the measured log range.

## Preflight measurements

The two independent coordinate fits agreed exactly. On the RTX 5080
Laptop GPU, 16+16 backward-only checks reached all 47 parameter tensors
(3,254,484 detector parameters) with zero updates. Peak allocated CUDA
memory was 1.95 GB. The checks covered 299,678 source targets with
87,463 registered examples, and 1,961,024 target returns with 372,776
additional sparse measurements. Checkpoint and inference data stay local.

The paired normal probe preserved 124,741 slots. On 123,341 eligible
returns the native and four-phase scores had correlation 0.9747
and median absolute shift 4.2673. The maximum accounting
discrepancy before float32 storage was 1.71e-13. This single
normal frame tests the protocol. It cannot establish anomaly robustness.

Excluding the first draw per stage, mean scan times including data and
backward were 0.450 s on nuScenes and 1.599 s on STU. This suggests
3.52 h for one external pass and 9.0 min per adaptation pass
including replay, before optimizer, checkpoint and validation overhead.
Runtime and convergence after updates remain unmeasured.

The historical Reliability 207 weights and paired scores remain in
`assets/runs/reliability-207` and `assets/runs/reliability-207-dev`.
Use revision `8cad115` for that detector. The retired discrete initialization
is documented at `bd1854b`. See [results.tsv](results.tsv) for measurements.

## Untrained reference

The full zero-update Dev-192 evaluation took 243.4 seconds.

| Model | AP (%) | AUROC (%) | FPR95 (%) | Strict points | Strict scan-instances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reliability 207 | 52.076 | 98.636 | 7.132 | 3990 | 131 |
| Angular initialization | 0.149 | 67.653 | 80.875 | 0 | 0 |

The scoring path evaluated at 16123cf is unchanged by the subsequent
training-reader, schedule and diagnostic changes. The initial model is a
research starting point only. Neither pretraining
nor adaptation has run. Read `assets/runs/angular-init-dev/result.json`
for all budgets and paired differences.
