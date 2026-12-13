# SERVE

**SERVE** scores observed LiDAR returns with one joint appearance, template and
geometry network. It preserves each native LitePT logit, prediction and slot.
The default is the untrained expansion of **Reliability 207**, the selected
research parent. The table reports existing measurements before joint training.

| Fixed Dev-192 | AP ↑ | AUROC ↑ | FPR95 ↓ | 0.01% FPR | 0.1% FPR | 1% FPR |
|---|---:|---:|---:|---:|---:|---:|
| Reliability 207 | 52.07611% | 98.63588% | 7.13167% | 3990 / 131 | 5660 / 169 | 7072 / 225 |
| Direct Field control | 48.31048% | 98.78682% | 5.84029% | 3771 / 134 | 5316 / 160 | 7260 / 219 |

Each budget shows detected anomaly points / scan-instance identities. At 1,889
false alarms the parent lost five original identities and gained two. The paired
AP difference was +3.76563 percentage points (95% sequence interval +2.00486
to +5.85255). Seed 206 also improved AP to 50.53615% and lost the same five.
These are development results after adaptive selection. The ledger preserves
the original PARETO decision separately from the author's choice of parent.

## Workspace

Following [Karpathy's autoresearch](https://github.com/karpathy/autoresearch),
keep the research loop small. [prepare.py](prepare.py) fixes the data, frozen
host and official evaluator. [train.py](train.py) contains the model, training and
prediction. [program.md](program.md) sets the experiment rules and
[results.tsv](results.tsv) records measurements. Fixed manifests live in
`data/`, licensed dependencies in `vendor/` and regression checks in `tests/`.
The earlier ledger, reports and experiment code are available at Git revision
`9a2ac34` via `git show 9a2ac34:results.tsv` and `git show 9a2ac34:docs/joint-training.md`.

Use the [pinned environment](requirements.txt) and set `STU_ROOT` if the dataset
is outside `~/Data/STU`. Weights and evaluation arrays are local. Inference needs
`assets/host.pt` and `assets/runs/joint/initial.pt` or a fitted joint checkpoint.
Migration and training require `assets/runs/reliability-207/model.pt`.
Direct Field remains a historical comparison. The corresponding `-dev`
directories contain paired evaluation evidence.

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

`OUTPUT.scores` contains one float32 value per input slot, including zero for empty slots. The optional NPZ stores the slot count, observed slot IDs, native logits, semantic predictions and observed-point scores. A caller with aligned host observations can use `train.load_model().predict(observations)` under `torch.inference_mode()`. Pass `--checkpoint` to predict with a different unified checkpoint.

## Model

The trainable enhancement consumes frozen native features and raw returns.
The inherited hierarchy encodes appearance A and measured geometry G.
The new T token is a soft selection over **all 512 joint templates**. The
three inherited banks have separate coordinates. Their row numbers are never
assumed to be aligned. Each A/T/G role attends to all three roles on eight
spatial neighbors before 15 layers of 256-wide joint attention with 16 heads.
The point decoder projects the resulting state into the inherited retrieval
coordinates, spatial affinity and regional readout. Native logits and slots
pass through unchanged.

For a ray direction, pool log ranges by direction and exclude the entire
target direction before choosing angular neighbors. The training crop uses
these neighbors from the full scan. A separate encoder of the other raw
rays predicts a template prior and one Student-t distribution per template.
Only after predicting its location and scale does the model evaluate the
observed log range. Neither the full-scan host nor center tokens enter this
prediction. The verification path may see the center.

For template j, let p be the predicted density, π the prior, and A and G
the nonnegative cosine mismatch energies from the jointly updated tokens.
The joint cost is `-logsumexp(log π + log p - A - G)` over j. It is a
compatibility score, not an anomaly probability. The decoder receives this
cost, both marginal costs and the range cost before spatial pooling.
With no alternate direction the range term is neutral and the prior uniform.

## Initialization

The default weights are `assets/runs/joint/initial.pt`. To rebuild them in a
fresh checkout with the local parent installed, run the first command below.
Use fresh output directories. The second command checks one real training
draw, including backward propagation, without optimizer updates.

```bash
python train.py train assets/runs/joint --checkpoint assets/runs/reliability-207/model.pt --steps 0
python train.py train assets/runs/joint-check --steps 0 --check
python -m unittest discover -s tests
```

The new network has 10,684,247 parameters. The 720,657 inherited parameters
start at the selected endpoint. The wider layers copy each fitted projection
into four channel groups, preserve Q/K/V packing and scale residual outputs
by the inverse square root of depth. The ray encoder starts from point and
local pooling weights. Three bias-free output projections start at zero.
This preserves the deployed function while the new layers receive direct
supervision from the first backward pass. No teacher is invoked at inference.

Hard nearest-reference selection, fixed neighborhood scales, score calibration
and connected components remain in the inherited path. These are transitional
dependencies. Equal initialization does not show that the learned mechanism
can replace them or that optimized scores will preserve recall.

## Zero-update verification

With code `557e3d6`, the exported candidate matched all 192 parent scan
signatures for scores, native logits, semantic labels and slots. All
91,301,976 ordered reference IDs matched by scan. All 18,904,679 eligible
scores matched the stored array elementwise. At the three parent thresholds
this reproduced 1,889 / 18,896 / 188,962 false alarms and 3,990 / 5,660 /
7,072 detected points, with one tied normal at each threshold. Thus the
parent Dev-192 metrics apply at initialization. No calibration refit or
optimizer step was performed.

The same verification loop took 363.95 s for the parent and 836.37 s for
the expansion, with peak allocated CUDA memory of 1.11 and 1.60 GB.
A separate backward check used 256 normal centers and 15 registered
pairs. Every parameter tensor in the 15 new attention layers received a
nonzero gradient. All parameters stayed unchanged. See the local
`assets/runs/joint-check/check.json`. This checks gradient reach only.

## Joint training plan

Start at the verified zero-update export. Run one fixed seed-207 endpoint
on STU 206 fit data for 192 **additional** draws, allowing 1,800 seconds of
loop time. The draw stream restarts at zero for this new objective. Each draw
uses a three-frame normal crop, up to 256 sampled centers and the registered
peers. All enhancement roles are optimized together. Do not update the host
or select weights or thresholds with development labels.

```bash
python train.py train assets/runs/joint-207 \
  --checkpoint assets/runs/joint/initial.pt --seed 207 --steps 192 --seconds 1800
```

- Fresh Adam moments use 1e-5 for inherited parameters and 1e-4 for the
  expansion. The parent's Adam second moments supply a normalized sensitivity
  penalty on inherited displacement. They are proxies for sensitivity.
- Keep the mapped semantic reliability loss and measured peer agreement.
  Train the center-excluded mixture by log-range negative log likelihood.
  Fit context and joint template probabilities to the parent's four identities
  and marginalize template class probabilities over the admissible classes.
- Distill point scores, A/G coordinates, component peak order and retrieval
  boundaries from the frozen parent. Bound the retrieval gradient before
  global clipping. Teacher and student use matching zero-dropout attention
  kernels during fitting. No gradient or optimizer update enters the teacher.
- Inspect `fit.json` for completed draws, component losses, actual updates and
  gradient coverage. If the wall budget interrupts the planned updates,
  resume from `model.pt` with the same seed and only the remaining steps in
  a fresh directory. A continuation restores model, optimizer and draw index.
  Do not compare an incomplete endpoint as a 192-step fit.

After the planned fit, evaluate once with the fixed evaluator.

```bash
python prepare.py evaluate assets/runs/joint-207-dev \
  --checkpoint assets/runs/joint-207/model.pt --parent assets/runs/reliability-207-dev
```

Compare paired AP, FPR95, AUROC, calibration, identity exchanges and cost
at all three budgets. Track the five recurring losses against Direct Field
separately. Compare consequential changes on a matched second seed before
promotion. A gain in this fit alone cannot distinguish increased capacity,
additional updates and the contribution of shared templates. The matched
control should continue the parent for the same draws. For mechanism
attribution, compare against independent A/G assignments with matched
capacity and query observations.
