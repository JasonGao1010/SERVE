# SERVE

**Reliability 207** is the sole research parent for LiDAR anomaly segmentation.
It scores each observed return while preserving the frozen LitePT host's logits,
semantic prediction and original slot. The enhancement has 720,657 parameters.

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
`assets/host.pt` and `assets/runs/reliability-207/model.pt`. Training also needs
`assets/runs/direct-field/model.pt` for the original score and retrieval targets.
The two corresponding `-dev` directories contain paired evaluation evidence.

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. Use a project-local virtual environment. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source .venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

`OUTPUT.scores` contains one float32 value per input slot, including zero for empty slots. The optional NPZ stores the slot count, observed slot IDs, native logits, semantic predictions and observed-point scores. A caller with aligned host observations can use `train.load_model().predict(observations)` under `torch.inference_mode()`. Pass `--checkpoint` to predict with a different unified checkpoint.

## Train and evaluate

Use fresh destinations. The default continuation restores Adam and resumes
seed 207 after 192 reliability updates. The step and wall-time limits apply
to additional updates. Only the first limit reached ends the fit.

```bash
python train.py train assets/runs/candidate --steps 48 --seconds 300
python prepare.py evaluate assets/runs/candidate-dev \
  --checkpoint assets/runs/candidate/model.pt --parent assets/runs/reliability-207-dev
python -m unittest discover -s tests
```

To replay the selected training stage from its teacher, use
`python train.py train assets/runs/replay --checkpoint assets/runs/direct-field/model.pt --seed 207 --steps 192 --seconds 3600`.
This uses inherited initialization. It does not recreate the teacher from scratch.
The recorded fit took 314.91 seconds and the official evaluation took 428.11 seconds.

## What runs today

The appearance stream A uses native features and logits. The geometry stream G
encodes raw returns and measured surface structure. A and G retain separate
normal distances. Their tokens interact with normal template summaries T,
retrieve four joint references and verify each against surrounding observations.
A shared relation conditions the evidence gains and spatial aggregation.
The regional readout refines the score over connected same-class surfaces.

On verified normal returns, the final score changes the temperature of the
frozen logits during training. The loss measures probability assigned to the
admissible class set. Registered revisits supply additional class targets and
independent physical observations. Direct Field anchors point scores and
the boundary between selected and excluded references. No teacher runs at
inference. Semantic error alone cannot identify anomalies.

## Proposed end-to-end model

**Design only.** A normal surface may look ambiguous at long range yet remain
physically consistent across observations. Conversely, an unfamiliar object
may receive a confident native class. Test whether one normal explanation can
account for appearance and physical structure together, conditional on what
the sensor could observe. Keep evidence of absolute mismatch even when one
reference wins the relative ranking.

1. Encode native appearance and raw XYZ with optional remission in a shared
   multiscale point network with separate input projections. Use relative
   displacement, range and local sampling density to learn neighborhood
   influence. Keep a sparse spatial index for memory efficiency. Increase
   width, depth and template capacity only against matched compute controls.
2. Learn normal template tokens from fit scans. A context query excluding
   the center proposes plausible templates. Each template predicts a
   distribution over the withheld appearance and measured geometry. Use a
   normalized mixture likelihood so equally poor matches cannot receive
   high support merely because one wins a softmax. Evaluate marginal support
   and joint support under the same template identity. Keep the observed
   target independent of its prediction, including through host features
   with overlapping receptive fields.
3. Let a point and region decoder attend to these distributions, observed
   residuals and neighboring evidence, then emit one score per slot. Learn
   cross-point affinity and pooling instead of enforcing same-class 0.3 m
   connectivity, 1 m and 0.25 m gates or fixed regional quartiles. Replace
   fixed range bins, hard clipping and hand-composed evidence with learned
   conditional scales and a shared readout. Neighborhood size and sparse
   indexing remain compute choices. Evaluation cutoffs remain fixed.
4. Train the complete enhancement jointly with the host frozen. Retain the
   current semantic reliability signal initially. Predict held-out normal
   revisit geometry and mapped categories from the source scan alone.
   Exclude missing or occluded targets from supervision. Test component-balanced
   sampling and preservation of within-scan peak ordering on normals to reduce
   domination by large surfaces. Peak preservation is a migration aid and
   cannot establish anomaly recall.

### How to test the design

- Start with a matched 192-update comparison from Direct Field with and
  without categorical supervision. Hold normal draws, teacher, physical targets,
  optimizer and gradient bounds fixed. This isolates the recent training change.
- Build a single complete candidate from Reliability 207. Preserve its
  computation at initialization through copied weights and zero-initialized
  changes inside the same graph. Verify ordered templates, scores, native
  outputs, alarms and ties through that graph before fitting. Remove each
  inherited rule only after testing the learned replacement. Never blend a
  second detector into deployment.
- Compare shared templates with independent A/G assignments and a
  parameter-matched context-only predictor. Shuffle template identities within
  matched range and density groups on normal probes. If the shared explanation
  cannot predict independent observations better, reconsider its role before
  scaling. Check template utilization and collapse, gradient reach, actual
  updates and sensitivity to measured geometry.
- Compare complete endpoints on Dev-192 using [program.md](program.md).
  Inspect all identity exchanges, especially the five recurring losses,
  FPR95, calibration transfer and inference cost. Never train on these IDs.
  Test removing the teacher losses and then fresh normal-only enrollment
  separately. Success with inherited weights alone leaves initialization
  dependence unresolved.
