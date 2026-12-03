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

## Progressive research on AR

Read [program.md](program.md) for the research question, populations and decision rules, [the readiness report](docs/readiness.md) for asset provenance and measured limits, and [results.tsv](results.tsv) for the experiment ledger. The original 1,960-frame validation command includes five reserved sequences and is for archive reproduction only.

After activating the environment and setting STU_ROOT above, the following commands inspect one retained frame. Use fresh output names. Evidence indices are zero-based within the named population. A shard contains native-precision discrepancies, calibrated A/G/D/E/C/L, four reference IDs, semantic output, final scores and original return slots. Training selects valid normal queries separately.

```bash
python train.py evidence dev-full 0 assets/runs/check/frame.npz
python prepare.py diagnose assets/runs/check/frame.npz
```

To establish the retained checkpoint's development baseline **after campaign launch**:

```bash
python -u train.py validate assets/runs/anchor-fast --population dev-fast --save-evidence
```

Use `--population dev-full` with a new directory for later confirmation. Both commands use official pooled metrics. The one-frame diagnostic measures hard-point recovery at matched empirical FPR ceilings within that frame. Campaign comparisons require pooling aligned development returns before computing cutoffs. The fit and calibration shard populations use canonical normal records, including sequence 201's repeated-slot correction. Preserve the Python, CUDA and vendor versions when reusing evidence.

The anchor command writes lossless per-frame evidence alongside the official pooled predictions during the same forward pass. Omit `--save-evidence` to write only the pooled arrays. For Dev-Full, project disk use before retaining all shards.

To launch a bounded first research session from this directory after reviewing the report:

```bash
codex 'Read AGENTS.md, program.md and docs/readiness.md. Start Stage 0 on Dev-Fast with the retained SERVE checkpoint. Record the paired baseline, cache parity and resource use. Then run the first matched Stage 1 calibrated-evidence comparison if its stated conditions hold. Record the decision and stop before Stage 2.'
```
