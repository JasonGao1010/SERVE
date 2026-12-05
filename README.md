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

The active design discussion is [learning complementary evidence for category support](docs/category-support.md). Density training commands below reproduce the archived experiment.

## Run

Use the CUDA environment in `requirements.txt`, the frozen host and current enhancement weights above and STU under `~/Data/STU` (override with `STU_ROOT`). From the project root on this machine:

```bash
source ~/Study/CVPR/.venv/bin/activate
python prepare.py
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
python train.py train assets/runs/unified-density --seed 206 --seconds 1800
python prepare.py evaluate assets/runs/unified-density-dev \
    --checkpoint assets/runs/unified-density/model.pt --parent assets/runs/region-repeat-dev
```

Use fresh output paths. Prediction reads little-endian float32 XYZI, writes a float32 score per input slot and fills empty slots with zero. The optional NPZ stores observed slot IDs, logits, semantic classes and scores. With point-aligned observations from an existing host, call `load_model().predict(observations)` under `torch.inference_mode()` for independent enhancement inference.

Training builds the unified A/T/G candidate from official STU inliers. Its checkpoint is independent of the accepted detector. A saved `training.pt` resumes the same optimizer, templates and sampling stream with `train --checkpoint` and the original seed. The earlier connected-surface training recipe is available at revision `1c81a1c`. Prediction defaults to the accepted checkpoint. Evaluation runs the sampled normal calibration and complete Dev-192, retaining eligible scores for paired comparisons. Large assets stay local.

## Workspace

`train.py` contains the evolving enhancement. `prepare.py` owns the frozen host, point interface, fixed populations and metrics. [program.md](program.md) defines the research contract. [results.tsv](results.tsv) and [docs/](docs/) retain experimental decisions and scientific findings. `data/` contains source manifests, `vendor/` the third-party implementation and official metrics, and `reference/` the original paper result and configuration. Historical commands in reports and the ledger use the source revision recorded with each experiment. The last combined implementation and its original README are available at `6cfbe34`.
