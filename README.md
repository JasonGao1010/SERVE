# SERVE

SERVE assigns an anomaly score to each observed LiDAR return and preserves the frozen semantic host's logits, class prediction and original slot. The active model in `train.py` is `FunctionPreservingATG`. Training, evaluation and prediction use the same appearance, template and geometry model.

## Model

The frozen STU-adapted LitePT host provides point-aligned features and logits. Two learned hierarchies summarize appearance and raw-return geometry at the point and in 0.35 m and 1.4 m cells. Each hierarchy updates its own marginal coordinates. Shared attention combines the two streams with pooled appearance, geometry and joint template tokens to update the joint retrieval coordinate.

Three banks contain 512 normal references each. The appearance branch combines a two-view fourth-neighbor radius with semantic ambiguity, then applies range correction, ordered neighborhood pooling and scan normalization. The geometry branch combines the nearest-reference distance with a learned physical-support estimate. Its inherited coordinate uses both native host features and measured returns.

The joint branch retrieves four ordered reference identities. A surrounding-cell query and a range prior provide context for those identities. A second pass of the shared attention and a pair verifier combine the observed distances, context prediction error and reference compatibility. Edge attention pools neighboring verifier scores. The model adds appearance, geometry and neighborhood evidence, then refines each point score using statistics from its connected same-semantic-class surface.

## Available checkpoint and evidence

Prediction and evaluation default to `assets/runs/unified-init/initial.pt`. This checkpoint includes the fitted connected-surface Native R3 weights and zero-initialized output projections for the new paths. It represents **zero unified optimizer updates**.

At source revision `589188a`, the seed-206 checkpoint reproduced **48.0015% pooled AP**, **98.7898% AUROC** and **5.8106% FPR95** on fixed Dev-192. All 22,825,494 observed point scores and all 91,301,976 ordered joint identities matched the historical implementation. Alarm and cutoff-tie identities matched at all three fixed false-positive budgets. The local evaluation is in `assets/runs/unified-init-dev/result.json`, with the direct comparison in `parity.json` in the same directory. The formal selection parent is recorded separately. [Experiment ledger](results.tsv)

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. The local environment is `~/Study/CVPR/.venv`. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source ~/Study/CVPR/.venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

`OUTPUT.scores` contains one float32 value per input slot, including zero for empty slots. The optional NPZ stores the slot count, observed slot IDs, native logits, semantic predictions and observed-point scores. A caller with aligned host observations can use `train.load_model().predict(observations)` under `torch.inference_mode()`. Pass `--checkpoint` to predict with a different unified checkpoint.

## Initialize, train and evaluate

The frozen host is `assets/host.pt`. Fresh initialization and normal-only fitting use the fitted connected-surface source in `assets/appearance-source.pt`. Its coordinates, reference banks and calibration parameters are part of the initialization. The STU data root defaults to `~/Data/STU` and can be set with `STU_ROOT`. The fixed manifests live in `data/`.

Use fresh run directories. The first command exports the zero-update state. The second trains the model with normal observations. The final command evaluates the fitted checkpoint against the recorded V1 selection parent.

```bash
run=assets/runs/unified-reproduction
python train.py train "${run}-init" --steps 0 --seed 206
python train.py train "${run}" --checkpoint "${run}-init/initial.pt" --seed 206 --seconds 1800
python train.py evaluate "${run}-dev" --checkpoint "${run}/model.pt" --parent assets/runs/v1-dev
```

Training estimates the range-conditioned reference prior on the enrollment split of sequence 206. On the optimizer split it alternates four objectives. These predict the source model's retrieved identities from surrounding cells, match geometry distances to measured return-patch differences, contrast mapped normal classes in appearance space, and predict a registered partner's source score on repeated surfaces. Crop-local neighborhoods, normalization and connected regions use full-scan host features. The fit records the source-distance drift on each sampled crop and the actual update count in `fit.json`. The time budget applies to optimizer time.

The official evaluator calibrates on 32 sampled scans from sequence 201 and measures pooled performance on the fixed 192 development scans. The recorded evaluation includes 18,904,679 eligible returns and 8,450 anomaly labels. The remaining validation scans and hidden test are reserved. [Evaluation and selection protocol](program.md)

## Historical comparisons

| Model and state | Source revision | Dev-192 pooled AP | Ledger status |
| --- | --- | ---: | --- |
| V1 complementary support, enrolled | `440a3c8` | 0.7129% | INITIAL |
| V1 complementary support, trained | `440a3c8` | 0.3573% | BASELINE |
| Normal verification, trained | `b2a150e` | 0.1310% | DISCARD |
| Unified A/T/G, zero updates | `589188a` | 48.0015% | INITIAL |

The historical reports describe the earlier models and their scientific comparisons. Their local checkpoints and evaluation records remain under `assets/runs/`. Each ledger row identifies the source revision for its original command. [V1 method](docs/category-support.md) · [Normal verification](docs/normal-verification.md) · [Ledger](results.tsv)

## Template prediction study

The `witness` command compares what center measurements, ordinary spatial pooling and template-specific neighbor selection can predict about a later normal LiDAR scan. The study includes a direct geometric persistence control, a fresh temporal holdout and instructions for reproducing both comparisons. [Method, results and limitations](docs/template-witness.md)

The subsequent study tests what continuous distances, geometry and appearance add at fixed counts on a new normal cohort. It also measures the contributions of five fixed-weight interventions on the deployed detector's Dev-192 anomaly ranking. [Conditional evidence and detector ablations](docs/conditional-evidence.md)
