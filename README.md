# SERVE

**Semantic Evidence from Return Verification for LiDAR Segmentation**

**Partial implementation of the revised ICLR 2027 submission.** This repository includes the LiDAR detector, normal reference fitting, data manifests and pointwise evaluation. The [checkpoints](config.json) are external.

[Method](theory.md) · [Validation and ablations](results.md) · [Detector](src/model.py) · [Experiment record](config.json)

<p align="center"><img width="460" src="assets/query.png" alt="A road obstacle viewed from a camera and in a LiDAR scan. The same return is circled in both views."></p>

*STU sequence 125, frame 16. A road obstacle produces a return that the semantic encoder calls a car. The camera provides visual context for the reader. The model uses LiDAR alone.*

**Does this return belong in its surroundings?** SERVE retrieves its four nearest matches from a memory of normal LiDAR returns. A second predictor uses the surrounding surfaces to estimate which matches to expect. If the retrieved matches are less likely in this neighborhood than at this range in general, the point gains evidence of an anomaly.

On Spotting the Unexpected (STU), the full model achieves **50.51% point AP and 3.55% FPR95** on validation. The [ablation study](results.md#readout-comparison) isolates the contribution of each signal. The [hidden test submission](results.md#hidden-test) scored **23.77% AP and 8.37% FPR95**.

## Setup

The [retained revision](https://github.com/JasonGao1010/SERVE/tree/6469daaf7464824283cb52978fb7dea0a1104fac) records the implementation used for the revised manuscript. The detector and fitting code now live in [src/model.py](src/model.py) and [train.py](train.py). [prepare.py](prepare.py) owns the data population, masks and evaluator.

Use Linux and Python 3.13. The recorded GPU environment uses CUDA 13.0.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt -f https://data.pyg.org/whl/torch-2.12.0+cu130.html
python -m pip install pytest
python -m pytest -q
```

## Check the data

Point `STU_ROOT` at the Spotting the Unexpected installation containing `train/` and `val/`. The [manifests](manifests) store relative paths and the original sample order. The following check runs without weights and verifies all validation scans, labels, masks and the pooled point count.

```bash
export STU_ROOT="$HOME/Data/STU"
python prepare.py verify-data
```

## Inference and evaluation

The external checkpoints are identified by SHA-256 in [config.json](config.json). Place the LitePT initializer at `assets/initial.pt` and the fitted detector at `model.pt`. Prediction preserves the original XYZI slot order, including empty slots. The frame check compares the selected point indices and float32 score bytes with the archived record.

```bash
python train.py predict "$STU_ROOT/val/125/velodyne/000000.bin" frame.scores
python prepare.py check-frame frame.scores
python train.py validate validation-output
```

Use a fresh output path for each command. Full validation writes pooled labels, scores and a result record. Compare the result with [reference/result.json](reference/result.json).

## Refit the final heads

Place the retained intermediate state at `intermediate.pt`. The first command checks all three weights. The second refits conditional reference support and local shape using normal scenes, then compares each tensor with the final detector.

```bash
python prepare.py
python train.py refit refitted.pt
```

## Credits

See [CITATION.cff](CITATION.cff) for authorship and [LICENSE](LICENSE) for the software license. The [LitePT backbone](vendor/litept/LICENSE) and [STU evaluation code](vendor/stu/LICENSE) retain their upstream licenses. Figures 1, 4 and 5 come from the revised SERVE manuscript and use Spotting the Unexpected data.
