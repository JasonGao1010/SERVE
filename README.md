# SERVE

**Semantic Evidence from Return Verification for LiDAR Segmentation**

[Method](theory.md) · [Results and ablations](results.md) · [Detector](src/model.py) · [Experiment record](config.json)

**Does this LiDAR return belong in its surroundings?** SERVE retrieves the four closest matches from a bank of normal returns. It then asks whether the surrounding surfaces predict those same matches.

![SERVE training and reference verification. A frozen LitePT encoder retrieves four prototypes. A second head estimates their probability from the surrounding points and range.](assets/method.png)

*Figure 2 from the revised manuscript. For [this road obstacle](theory.md#the-query-return), the four matches carry 1.28% probability given range alone. With the neighborhood in view, their probability falls to 0.0316%. That drop helps flag the obstacle.*

On Spotting the Unexpected (STU), SERVE achieves **50.51% point AP and 3.55% FPR95** on [validation](results.md#readout-comparison) and **23.77% AP and 8.37% FPR95** on the [hidden test set](results.md#hidden-test).

**Partial implementation of the revised ICLR 2027 submission.** The release includes the detector, normal reference fitting, data manifests and pointwise evaluation. [Checkpoints](config.json) are external.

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

See [CITATION.cff](CITATION.cff) for authorship and [LICENSE](LICENSE) for the software license. The [LitePT backbone](vendor/litept/LICENSE) and [STU evaluation code](vendor/stu/LICENSE) retain their upstream licenses. Figures 1, 2, 4 and 5 come from the revised SERVE manuscript and use Spotting the Unexpected data. Figure 2 adapts tensor and vector symbols from [ML Visuals](https://github.com/dair-ai/ml-visuals) (Saravia, 2021).
