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

**Autonomous research is paused.** The candidate has no trained checkpoint or measured AP from this implementation. The 48.0015% result and default prediction checkpoint belong to the accepted reference.

## Usage

The commands use the CUDA environment in `requirements.txt`, the frozen host above and STU under `~/Data/STU` (overridable with `STU_ROOT`). Prediction on an individual scan uses the accepted reference by default.

```bash
source ~/Study/CVPR/.venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

The input is little-endian float32 XYZI. The output has one float32 score per original slot, with zero in empty slots. The optional NPZ also stores observed slot IDs, native logits, semantic predictions and scores. An existing host can call `load_model(checkpoint).predict(observations)` with point-aligned observations under `torch.inference_mode()`.

Once a research run is authorized, the fitting and formal evaluation entry points are

```bash
python train.py train assets/runs/complementary --initialization reference --seed 206 --seconds 1800
python prepare.py evaluate assets/runs/complementary-dev \
    --checkpoint assets/runs/complementary/model.pt --parent assets/runs/region-repeat-dev
```

Use fresh output directories. A fresh reference-initialized fit transfers the accepted first-view appearance encoder. Use `--initialization independent` for the normal-only alternative without inherited enhancement weights. The fit exports `initial.pt` after enrollment and scale estimation, `model.pt` after learning, and `training.pt` with optimizer and sampling state. Use `python train.py train NEW_DIRECTORY --checkpoint PATH/training.pt --seed ORIGINAL_SEED` to continue the same fit. The zero-update checkpoint is independently evaluable with the same fixed command. The retired conditional-density training and its checkpoints can be reproduced with the source at `36f23ca`.

## Workspace

`train.py` contains the evolving enhancement. `prepare.py` owns the frozen host, point interface, fixed populations and metrics. [program.md](program.md) defines the research contract. [results.tsv](results.tsv) and [docs/](docs/) retain experimental decisions and scientific findings. `data/` contains source manifests, `vendor/` the third-party implementation and official metrics, and `reference/` the original paper result and configuration. Historical commands in reports and the ledger use the source revision recorded with each experiment. The last combined implementation and its original README are available at `6cfbe34`.
