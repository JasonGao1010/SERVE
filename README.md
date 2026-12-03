# SERVE

This workspace contains the retained SERVE LiDAR anomaly detector from source revision `3af591b`. It scored 51.734072% pooled point AP on the 320-frame development subset. The archived full STU validation run scored 50.512385% AP over 1,960 scans, including those 320 development scans. See `reference/result.json` for the original full-run metrics and checkpoint identity.

## Program

| File | Purpose |
| --- | --- |
| `serve/model.py` | Detector, normal memory, scoring and normal-only fitting |
| `serve/prepare.py` | STU readers, voxelization, fitting/calibration populations and evaluation |
| `serve/predict.py` | Score one little-endian float32 XYZI scan, preserving original point slots |
| `serve/train.py` | Fit a candidate from a compatible checkpoint |
| `serve/evaluate.py` | Evaluate a checkpoint on the fixed development subset or full validation set |

The final detector uses `model.pt` and its constructor reads `assets/initial.pt`. The earlier `intermediate.pt` can also initialize fitting of the final two heads. These three local files are excluded from Git. The upstream LitePT and official STU evaluator sources and licenses are in `vendor/`. The portable manifests in `data/` reference the externally installed dataset. The train source digest in `config.json` identifies the original source before extraction.

## Run

Use Linux, Python 3.13, CUDA and the versions in `requirements.txt`. The recorded environment uses CUDA 13.0 builds of PyTorch and torchvision and torch-scatter compiled for that PyTorch ABI. On this machine the existing environment can be activated with `source /home/jasongao/Study/Anomaly/.venv/bin/activate`. Run from this directory.

```bash
export STU_ROOT="$HOME/Data/STU"
python -m serve.predict "$STU_ROOT/val/125/velodyne/000000.bin" frame.scores
python -m serve.train candidate.pt --checkpoint model.pt --refit-context
python -m serve.evaluate validation-output --checkpoint candidate.pt
```

Training fits on STU 206 and calibrates on STU 201. The fitter inherits compatible fitted components. With an unchanged final checkpoint, use `--refit-context` to refit the context predictor and its dependent support heads. Starting from `--checkpoint intermediate.pt` fits the missing final heads. Modify the detector and its component inheritance rules in `serve/model.py` when changing their inputs or semantics.

Evaluation defaults to the original 320-frame development population. Add `--full` for all 1,960 eligible scans. Use a new output path for each candidate and evaluation. Each evaluation writes point scores, labels and a metrics record with the evaluated checkpoint digest.
