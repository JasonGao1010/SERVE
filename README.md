# ATG-Transformer

ATG models the appearance and physical geometry of each LiDAR return using templates enrolled from real normal observations. The detector asks whether any known group can explain both measurements together. A wrong prediction between two known classes is an inlier error. The STU annotation determines whether the return belongs to an unknown class.

[Design and derivations](idea.md) · [Research instructions](program.md)

![ATG-Transformer forward path](assets/atg.png)

## Workspace

This workspace follows the division of responsibilities in [Karpathy's autoresearch](https://github.com/karpathy/autoresearch). The experiment budget here fixes data exposure and update counts because a timed fraction of a LiDAR benchmark changes the population.

| File | Responsibility |
| --- | --- |
| [prepare.py](prepare.py) | Fixed data environment, native slot handling, frozen host, angular measurements, sampling, validation and metrics |
| [train.py](train.py) | Editable normal initialization, ATG-Transformer, objective, optimizer, model selection and inference |
| [program.md](program.md) | Instructions for a future authorized research loop |
| [idea.md](idea.md) | Task definition, derivations, architecture, assumptions and experimental design |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | Python environment |

The two runtime dependencies in `vendor/` are the [LitePT backbone](vendor/litept/LICENSE) and the [STU evaluator](vendor/stu/LICENSE). The design figures and their TikZ sources live under `assets/`. The compact [STU index](assets/stu.json.gz) contains sequence, frame, native length and the two file digests from the [training inventory](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/data/stu-coverage.json.gz) and [validation inventory](https://github.com/JasonGao1010/SERVE/blob/6469daaf7464824283cb52978fb7dea0a1104fac/data/validation.json). It contains no class targets or eligibility decisions.

## Run locally

Use Linux or WSL on x86-64 with an NVIDIA CUDA GPU. The local environment is `~/Study/SERVE/.venv`. Run from the Git root.

```bash
source ~/Study/SERVE/.venv/bin/activate
python prepare.py
python train.py
```

For a fresh installation use `uv sync --locked` with Python 3.13, a matching CUDA compiler and a working C++ build toolchain for `torch-scatter`. The installed local environment already contains the CUDA extensions. The raw datasets and adapted frozen semantic host are external inputs. Set `STU_ROOT` and `CUDAL_ROOT` to override the defaults.

| Path | Required contents |
| --- | --- |
| `~/Data/STU` | `train/206`, `train/201` and the complete `val` release |
| `~/Data/Panoptic-CUDAL` | Training drives 30, 31, 32, 36, 40 and 41, with 34 reserved for transfer evaluation |
| `assets/host.pt` | Frozen two-view semantic weights used by `FrozenHost` in `prepare.py` |

The host supplies all 19 semantic scores and 72 native decoder channels. It was previously adapted for semantic prediction. Its earlier exposure is a dependency of this experiment. No anomaly-detector checkpoint is an input.

## Zero-update experiment

1. `python prepare.py` extracts the fixed sample from 15,137 normal training scans. Every nonempty native return remains visible to the host. Shards in `assets/runs/data/` preserve physical addresses, sample weights, masks and enrollment identities. Preparation can resume after a completed shard.
2. `python train.py initialize` fits the 206 alphabets and parents, builds measured root and local banks, then fits domain fractions and slot coefficients from opposite-fold normal queries. It creates `assets/runs/initial.pt` with zero neural updates.
3. `python train.py check` checks raw scan alignment, the neural and tabulated probability paths, missing observations, prefix causality, training chain identities and output gradients. It takes no optimizer step.
4. `python train.py evaluate` performs the checks and scores every STU validation file before opening any validation label. The official calculator pools the eligible points. An independent tie-aware rank calculation checks AP and AUROC.

The default `python train.py` initializes if needed, checks and evaluates. It never starts optimization. The zero-update ranking must reach **20% AP** before formal training can be considered. Statistical enrollment and normal scalar fitting are part of initialization. This number is a readiness criterion, not an AP target for fitting or an estimate of independent generalization.

The zero-update path uses a direct lookup of the measured probabilities when every final neural correction is exactly zero. Learned corrections require the complete attention path. Both paths use the same three likelihoods and final score. Results, checkpoints and arrays remain local under `assets/runs/`.

## Predict one scan

An input scan contains little-endian float32 XYZI records. Supply a new output name.

```bash
python train.py predict --scan SCAN.bin --output OUTPUT.scores
```

The output contains one little-endian float32 per original slot. Larger values indicate stronger rejection of known groups. Empty and out-of-range slots receive zero and are excluded from STU evaluation. Use `--checkpoint` to name a different ATG checkpoint. For a separate benchmark run use `evaluate --checkpoint PATH --output DIRECTORY`.

## Training code

`python train.py train` is the explicit training command. It reads the zero-update result for the current initialization before attempting a joint update. Both domains use independent normal draws. The preconditioned update protects the target-domain gradient. The four candidates at 0, 1,024, 4,096 and 8,192 updates are compared by a proper predictive loss on STU 201. A trained candidate must also pass the all-class normal tail comparison with initialization. Drive 34 reports transfer only after selection. The anomaly evaluation is separate from checkpoint selection.
