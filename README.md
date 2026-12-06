# SERVE

SERVE scores category anomalies in a single LiDAR scan. **V1 is the trained Template-guided Complementary Support Learning model** from source revision `440a3c8`. An appearance encoder reads features and logits from the frozen STU-adapted LitePT host. A separate geometry encoder reads raw returns at three spatial scales. The model compares each return with normal templates and measures four deficits: appearance coverage, geometry coverage, compatibility of their pairing and neighborhood support for the retrieved references. Its anomaly score is the Euclidean norm of the positive standardized deficits. The host's semantic output and the original return order are preserved. [Method and derivation](docs/category-support.md)

## V1 baseline

The official Dev-192 report for trained V1 supplies the starting AP, AUROC and FPR95 for this series. Pooled AP is the primary metric, with a development target of 70%. The enrolled state measures the same model before optimizer updates and provides the paired control for the effect of normal-only training. The experiment ledger records the results and decisions. [Ledger](results.tsv)

| State | Pooled AP | AUROC | FPR95 | Anomaly returns at 0.01% inlier FPR | Scan-instances hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enrolled, zero updates | 0.7129% | 84.3597% | 100.0000% | 0 | 0 |
| Trained V1 (baseline) | 0.3573% | 79.7925% | 100.0000% | 54 | 17 |

Both operating points have 1,889 false alarms. Training changed pooled AP by -0.3555 percentage points (95% paired sequence bootstrap interval -0.5187 to -0.1847, 1,000 draws). Seed 206 completed 28,572 updates of 128 normal queries, sampling 3,657,216 examples (3.97 equivalent passes).

Trained V1 assigns exactly zero to 2,660 of the 8,450 anomaly returns. Positive scores alone recover 68.52% of anomalies. Reaching 95% recall in the official ROC calculation includes the zero-score tie and therefore every inlier.

| Local directory under `assets/runs/` | Contents |
| --- | --- |
| `v1-init/` | `initial.pt`, the enrolled state with fixed normal banks and support scales |
| `v1-init-dev/` | Official Dev-192 evaluation of the enrolled state |
| `v1/` | `model.pt` for prediction, `training.pt` for resuming optimization, and `fit.json` for training diagnostics |
| `v1-dev/` | Official trained evaluation, including `result.json`, point signatures, pooled scores and the paired comparison with the enrolled state |

## Inputs and populations

Use the CUDA environment specified in [requirements.txt](requirements.txt). The local environment is `~/Study/CVPR/.venv`. The STU dataset defaults to `~/Data/STU`; set `STU_ROOT` to use another location. The frozen inputs live outside the run directories.

| Required input | Identity and use |
| --- | --- |
| `assets/host.pt` | Frozen semantic host. SHA-256 `f895d4ccef45774b438e8fb60467eca8b19906bd42255463597a34bbc2d566b0`. |
| `assets/appearance-source.pt` | Source checkpoint for the 48-dimensional first-view appearance coordinate at enrollment. SHA-256 `d7e523eca37570d3ed4e103fe74e72d10e69badaf0480aec725e25b0e8cc9c33`. |
| `data/` | Fixed manifests for normal training, calibration and development evaluation. |

- **Normal fitting.** Sequence 206 frames 0–349 supply 45 enrollment scans, 45 scale-estimation scans, 225 optimizer scans and 35 read-only probe scans. Enrollment and scale estimation each use 1,024 normal queries per scan. The optimizer and probe populations each use 4,096 per scan. The host saw sequence 206 during its own training.
- **Calibration.** A fixed sample of 32 scans spans the 682 frames of sequence 201. The evaluator measures strict exceedance of the higher empirical 99th percentile and transfer between temporal strata. Sequence 201 has prior decoder-selection and calibration exposure.
- **Dev-192.** The evaluator pools 18,904,679 eligible returns, including 8,450 positives, in 192 fixed scans from 14 sequences. It applies the official 2.5–50 m range and five-anomaly minimum per scan. Previously exposed development data support model comparison. The remaining 1,768 validation frames and the hidden test are reserved. [Benchmark and selection rules](program.md)

## Reproduce the baseline

Run these commands in order from the Git root. `run` names a new prefix so all four output directories can be created without disturbing the baseline. Both evaluation commands call the official evaluator in `prepare.py`. The first evaluation has no parent. The trained evaluation pairs the same point slots with their enrolled scores.

```bash
source ~/Study/CVPR/.venv/bin/activate
run=assets/runs/reproduce-v1

python train.py train "${run}-init" --initialization appearance-transfer --steps 0 --seed 206
python train.py evaluate "${run}-init-dev" --checkpoint "${run}-init/initial.pt"
python train.py train "${run}" --checkpoint "${run}-init/initial.pt" --seed 206 --seconds 1800
python prepare.py evaluate "${run}-dev" --checkpoint "${run}/model.pt" --parent "${run}-init-dev"
```

The 1,800-second budget applies to optimizer time. Input preparation, probes and extra diagnostic backward passes add wall time. A time-limited repeat can complete a different number of updates. Use `fit.json` to compare actual training exposure. It reports objective values, gradient norms and cosines, parameter updates, normal-probe coverage, wall time and peak memory. To resume optimization, pass the original seed and a saved `training.pt` to `train` with a fresh destination.

## Predict a scan

Prediction defaults to `assets/runs/v1/model.pt`. An input scan contains little-endian float32 XYZI records. Use new output filenames.

```bash
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

`OUTPUT.scores` contains one little-endian float32 value per input slot, including zero for empty slots. The optional NPZ stores the original slot count, observed slot IDs, host logits, semantic predictions and observed-point scores. An application with matching point-aligned host observations can call `train.load_model(checkpoint).predict(observations)` under `torch.inference_mode()`.

## Compare a future candidate

### Function-preserving unified A/T/G candidate

The unified candidate starts from the complete connected-surface Native R3 checkpoint. Two learned point and voxel-cell encoders extend the appearance views, view variance, geometry and physical support in their respective branches. Shared attention combines both encodings with persistent appearance, geometry and joint template knowledge to modify the joint retrieval coordinates. After exact retrieval, the same attention verifies the four ordered joint identities. A context-only query predicts identity probabilities over the full bank from surrounding cells and range. These relations enter the pair verifier, neighborhood weights and connected-surface readout. Zero output projections preserve the original score inside this deployment path. The inherited metric and calibration statistics, host-conditioned geometry and historical checkpoint remain dependencies of this initialization.

Export the zero-update candidate and compare it with the historical implementation on all observed slots. The official evaluator runs sampled normal calibration and complete Dev-192. The parity report includes intermediate differences, the historical pooled-score digest and alarm identities at the three fixed budgets.

```bash
python train.py train assets/runs/unified-init --method unified --steps 0 --seed 206
python tests/native_parity.py --checkpoint assets/runs/unified-init/initial.pt --output assets/runs/unified-init-dev
```

The seed-206 zero-update checkpoint reproduced **48.0015% AP**, **98.7898% AUROC** and **5.8106% FPR95**. All 22,825,494 observed Dev-192 scores and 91,301,976 ordered joint identities matched the historical implementation. The pooled file of 18,904,679 eligible scores has SHA-256 `bcf008b12076b66a41c7b8b4a7866982c3e079437df1c2e2dd2fc4aa0e20a066`, identical to the original evaluation. Alarm and cutoff-tie identities matched at all three budgets. The reports are `assets/runs/unified-init-dev/result.json` and `parity.json` in the same directory.

For a subsequent normal fit, the same `train --method unified` entry point accepts `--checkpoint` and a positive step budget. One training stage keeps the source retrieval targets fixed. It estimates a range-conditioned identity prior on the enrollment split, then rotates four supervision tasks on the optimizer split. These predict the four source identities from surrounding cells, match physical-coordinate distances to measured multiscale return differences, discriminate mapped normal classes in the appearance coordinates, and predict a registered partner's source score on a repeated normal surface. Training crops retain full-host features and use crop-local neighbors, score normalization and connected regions. A proposal is checked against the sampled crop's three marginal and joint distance shifts. These crop measurements do not establish a bound on held-out scores. The zero-update evaluation uses whole scans and precedes any fitting of the candidate.

### Previous candidate comparisons

The first continuous normal-reference verification candidate completed its paired comparison and was marked **DISCARD**. It produced 0.1310% pooled AP against 0.3573% for trained V1. Its implementation is available via `train.py train --method verification`. The frozen evaluation and training outputs are retained locally in `assets/runs/verification-dev/` and `assets/runs/verification/`. [Method, normal learning and paired results](docs/normal-verification.md)

The first candidate comparison uses `assets/runs/v1-dev` as its evaluation parent. After a KEEP, subsequent candidates compare with the latest kept evaluation. Preserve the trained V1 checkpoint and result as the initial reference. The evaluator reports official AP, AUROC, FPR95, recovery and scan-instance coverage at the three inlier FPR ceilings, and paired changes when a parent is supplied. Apply the selection rules in the research protocol and record the decision in the ledger. [Protocol](program.md) · [Ledger](results.tsv)

```bash
python prepare.py evaluate assets/runs/candidate-dev \
    --checkpoint assets/runs/candidate/model.pt --parent assets/runs/v1-dev
```

Fixed-weight diagnostic views are available through `python train.py control SOURCE OUTPUT --view VIEW`. `marginal` uses appearance and geometry coverage alone. `donor-context` substitutes matched neighborhood evidence, and `donor-reference` substitutes the matched reference event. `reference-compatible` tests the learned first-view appearance residual inside its source model. The trained V1 decision uses the full four-deficit model.
