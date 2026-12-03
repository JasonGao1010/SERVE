# SERVE

This workspace contains the retained SERVE LiDAR anomaly detector from source revision `3af591b`. It scored 51.734072% pooled point AP on the 320-frame development subset. The archived full STU validation run scored 50.512385% AP over 1,960 scans, including those 320 development scans. See `reference/result.json` for the original full-run metrics and checkpoint identity.

## Program

| File | Purpose |
| --- | --- |
| `prepare.py` | Fixed STU readers, preprocessing, populations, evaluation and archive verification |
| `train.py` | SERVE detector, normal-only fitting, prediction and command-line entry points |

The final detector uses `model.pt` and its constructor reads `assets/initial.pt`. Refitting additionally uses `intermediate.pt`. These three local files are excluded from Git. The upstream LitePT and official STU evaluator sources and licenses are in `vendor/`. The portable manifests in `data/` reference the externally installed dataset. The train source digest in `config.json` identifies the original source before extraction.

## Run

Use Linux, Python 3.13, CUDA and the versions in `requirements.txt`. The recorded environment uses CUDA 13.0 builds of PyTorch and torchvision and torch-scatter compiled for that PyTorch ABI. On this machine the existing environment can be activated with `source /home/jasongao/Study/CVPR/.venv/bin/activate`. Run from this directory.

```bash
export STU_ROOT="$HOME/Data/STU"
python prepare.py
python train.py predict "$STU_ROOT/val/125/velodyne/000000.bin" frame.scores
python prepare.py check-frame frame.scores
```

For full evaluation use `python train.py validate validation-output`. To refit the conditional-reference and local-shape heads from the supplied intermediate weights, use `python train.py refit refitted.pt`. Fitting uses STU 206 and calibration uses STU 201. Both commands require a new output path. Local validation outputs include pointwise score and label arrays.
