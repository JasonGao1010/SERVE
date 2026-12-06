# SERVE

The initial detector is **Native R3**, a pointwise LiDAR anomaly enhancement of frozen STU-adapted LitePT. It encodes the native point appearance and raw local geometry, retrieves four joint normal templates and scores each return using their compatibility and the two marginal supports. Native semantic logits and original point slots pass through unchanged.

| Initial asset | Identity |
| --- | --- |
| Enhancement | `assets/runs/rules/native-r3/model.pt` · SHA-256 `3275fe114dbc0a026f08abc93432f5635da2e9bca73f6a2323413deb3fd4ead0` |
| Frozen host | `assets/host.pt` · extracted from the adapted semantic weights of `64e0d3a97a625627c3d55308f35ef30676e21dfdf8f24becde8c663821d22b41` |
| Source lineage | Native R3 at Git revision `6cfbe34aac42451e3b42b5af60fb4739c86adc63`; accepted extracted source at `c40999f6934e4e10761e2cc9777df808d7e690fe`. |
| Fixed development result | AP 47.6619%, AUROC 98.7561%, FPR95 5.8080%. At 0.01% inlier FPR, 1,889 false alarms, 3,693 anomaly returns and 125 scan-instances. |

## Accepted architecture

The accepted model adds a learned connected-surface readout to Native R3 with spatial attention. Touching 0.3 m voxels with the same native prediction form a component. A point's appearance, geometry and local verification interact with component extent and the distribution of point scores. Training uses repeated observations of official STU inliers. At inference it scores a single scan. The prior attention checkpoint remains available at `assets/runs/spatial-attention/model.pt`.

The accepted checkpoint is `assets/runs/region-repeat/model.pt` (SHA-256 `d7e523eca37570d3ed4e103fe74e72d10e69badaf0480aec725e25b0e8cc9c33`, candidate source `1c81a1c`). Complete Dev-192 AP is 48.0015%, AUROC is 98.7898% and FPR95 is 5.8106%. At 1,889 false alarms the model recovered 3,728 anomaly returns across 133 scan-instances. The paired AP change from spatial attention was +0.2995 percentage points (95% sequence interval +0.0691 to +0.4077). The development target is 70.0%.

## Complementary support candidate

The active research implementation follows **Template-guided Complementary Support Learning**. The frozen semantic host supplies native features and logits. An appearance encoder and a raw-return geometry encoder retrieve independent normal templates. Shared interaction uses center observations, neighboring structure and template identities to assess their relationship. Four signed deficits measure appearance, geometry, the extra cost of an observed normal pairing and the surrounding context's support for the retrieved event. Each point's anomaly score is the Euclidean norm of their positive parts. Native semantics and slot order pass through unchanged. [Method and derivation](docs/category-support.md)

**Review status.** This revision has normal-data diagnostics and regression checks. The candidate has no trained research checkpoint or measured Dev-192 AP. The 48.0015% result and default prediction checkpoint belong to the accepted reference.

## Usage

The commands use the CUDA environment in `requirements.txt`, the frozen host above and STU under `~/Data/STU` (overridable with `STU_ROOT`). Prediction on an individual scan uses the accepted reference by default.

```bash
source ~/Study/CVPR/.venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

The input is little-endian float32 XYZI. The output has one float32 score per original slot, with zero in empty slots. The optional NPZ also stores observed slot IDs, native logits, semantic predictions and scores. An existing host can call `load_model(checkpoint).predict(observations)` with point-aligned observations under `torch.inference_mode()`.

For a future authorized comparison, first export the enrolled state with zero optimizer updates. Fit the candidate starting from that exact checkpoint. Commands below assume fresh output paths and the original seed.

```bash
python train.py train assets/runs/enrolled --initialization appearance-transfer --steps 0 --seed 206
python prepare.py evaluate assets/runs/enrolled-dev \
    --checkpoint assets/runs/enrolled/initial.pt --parent assets/runs/region-repeat-dev
python train.py train assets/runs/complementary --checkpoint assets/runs/enrolled/initial.pt --seed 206 --seconds 1800
python prepare.py evaluate assets/runs/complementary-dev \
    --checkpoint assets/runs/complementary/model.pt --parent assets/runs/enrolled-dev
```

| Comparison | Checkpoint or view | Interpretation |
|---|---|---|
| Accepted reference | `assets/runs/region-repeat/model.pt` | Fixed measured 48.0015% AP |
| Function-preserving control | `reference-compatible` from `initial.pt` | Candidate appearance residual inside the accepted graph, exactly zero at initialization |
| Enrolled full candidate | `initial.pt` | New representations, templates, relations and readout before gradient updates |
| Learned full candidate | `model.pt` | Effect of training relative to that same enrolled state |
| Independent supports | `marginal` from `model.pt` | Retains A and G, removes both relational constraints |
| Matched relation controls | `donor-context`, `donor-reference` from `model.pt` | Replace surrounding evidence or the retrieved weighted event separately, with fixed model parameters |

Export a control and use the same official evaluator. For a trained intervention the parent is the full trained evaluation. For the zero-update compatible control use the accepted evaluation as its parent.

```bash
python train.py control assets/runs/complementary/model.pt assets/runs/complementary/donor-context.pt --view donor-context
python prepare.py evaluate assets/runs/donor-context-dev \
    --checkpoint assets/runs/complementary/donor-context.pt --parent assets/runs/complementary-dev
```

Use `--initialization independent` to fit a native appearance projection from normal enrollment scans. `appearance-transfer` is the default, and the older spelling `reference` is accepted for compatibility. To resume optimizer state, use `--checkpoint PATH/training.pt` with the original seed. The five entries of `--loss-weights` correspond to discrimination, coverage, relations, full support and metric preservation. Pre-update and trained checkpoints use the same readout and fitted scales. The archived density implementation is available at `36f23ca`. [Normal template coverage](docs/normal-coverage.md)

## Workspace

`train.py` contains the evolving enhancement. `prepare.py` owns the frozen host, point interface, fixed populations and metrics. [program.md](program.md) defines the research contract. [results.tsv](results.tsv) and [docs/](docs/) retain experimental decisions and scientific findings. `data/` contains source manifests, `vendor/` the third-party implementation and official metrics, and `reference/` the original paper result and configuration. Historical commands in reports and the ledger use the source revision recorded with each experiment. The last combined implementation and its original README are available at `6cfbe34`.
