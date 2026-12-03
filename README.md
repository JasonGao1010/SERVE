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
```

To refit the conditional-reference and local-shape heads from the supplied intermediate weights, use `python train.py refit refitted.pt`. Fitting uses STU 206 and calibration uses STU 201. Outputs require a new output path. Local validation outputs include pointwise score and label arrays.

## Progressive research on AR

Read [program.md](program.md) for the research question, populations and decision rules, [the readiness report](docs/readiness.md) for asset provenance and measured limits, and [results.tsv](results.tsv) for the experiment ledger. The [campaign report](docs/campaign.md) gives the Dev-192 results, uncertainty, alarm costs and Stage 2 recommendation. The original 1,960-frame validation command includes the 1,768 reserved frames. Its explicit archive mode requires separate authorization.

After activating the environment and setting STU_ROOT above, the following commands inspect one retained frame. Use fresh output names. Evidence indices are zero-based within the named population. A shard contains native-precision discrepancies, calibrated A/G/D/E/C/L, four reference IDs, semantic output, final scores and original return slots. Training selects valid normal queries separately.

```bash
python train.py evidence dev-192 0 assets/runs/check/frame.npz
python prepare.py diagnose assets/runs/check/frame.npz
```

To establish the retained checkpoint's development baseline **after campaign launch**:

```bash
python -u train.py validate assets/runs/anchor-192 --population dev-192 --save-evidence
```

The anchor writes evidence and official pooled predictions in one pass. All campaign comparisons use the fixed 192 frames. Final evaluation of the complete and reserved populations requires separate authorization after model selection.

Prepare normal evidence and verify the spatial replay once. Use the committed readout on these caches for subsequent CPU comparisons.

```bash
python train.py normal-cache assets/runs/normal-192
python train.py development-support assets/runs/anchor-192
python train.py compare assets/runs/anchor-192 assets/runs/normal-192 assets/runs/calibrated
```

The fit uses up to 4,096 uniformly sampled valid normal returns in each of the 350 fitting scans. Sampled calibration retains every eligible normal return in 32 equally spaced temporal strata of sequence 201. The comparison reports the sampled cutoff separately from the retained detector's original deployment cutoff. For a matched half-sample fit pass `--half-seed 206`. For an orientation control pass `--orientation upper`. To isolate clipping of the local verifier measurements use `--inputs continuous` with the same orientation.
