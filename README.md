# ATGFormer

LiDAR point anomaly detection from real normal observations. The restored reference reproduces the [full validation result](docs/serve.md#full-validation-replay) of 50.512385% AP. [Proposed model and derivation](theory.md) · [Scientific design and evidence](idea.md) · [Research protocol](program.md) · [ATGFormer results](docs/experiments.md) · [SERVE controls and failure cases](docs/serve.md) · [Related work](docs/related.md)

The reference is the conditional-reference SERVE detector at `3af591b`. Its [portable implementation](https://github.com/JasonGao1010/SERVE/tree/6469daaf) and the [revised manuscript](https://github.com/JasonGao1010/Anomaly/tree/c9efd0b/paper) describe the same readout. The earlier discrete ATG pilot is preserved at [7f91f5b](https://github.com/JasonGao1010/SERVE/tree/7f91f5b).

## Environment

Run from the Git root on Linux or WSL with Python 3.13, CUDA, compatible PyTorch and torch-scatter. Use `uv sync --locked` for the main environment. Historical reconstruction alone also requires `uv pip install open3d-cpu==0.20.0`. The reference machine uses Python 3.13.12, PyTorch 2.12.0+cu130 and a laptop RTX 5080. The two vendor components are [LitePT](vendor/litept/LICENSE) and the [STU evaluator](vendor/stu/LICENSE).

- `assets/host.pt` is the external STU-adapted frozen semantic model from the paper detector. Keep the original weights.
- `STU_ROOT` defaults to `~/Data/STU` for [prepare.py](prepare.py). Supply `train/206`, `train/201` and the complete `val` release. The archived implementation requires the explicit environment variable.
- `assets/stu.json.gz` stores lengths and digests from the training and validation inventories. [assets/dev.txt](assets/dev.txt) lists the exact sequence/frame pairs from `9a2ac34:data/dev-192.json`. All pairs and both file digests were checked against the original records.
- Keep checkpoints, caches and predictions under ignored `assets/runs/`. Trainable ATGFormer code belongs in [train.py](train.py). The reference implementation is isolated from both the active model and [study.py](study.py).

## Historical reconstruction

[reference.py](reference.py) runs the original training stages in separate source trees. It requires read access to the original Anomaly repository for the historical prototype trainer. A complete existing reconstruction can be checked directly with the verification command below. The archived file-integrity checks still require the original serialized files.

Set up missing source trees once in an empty recovery directory. The Anomaly worktree only needs the training and preparation programs. The LitePT and metric modules come from the paper checkout.

```bash
source .venv/bin/activate
export STU_ROOT="$HOME/Data/STU" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
arch="$PWD/assets/runs/recovery"
mkdir -p "$arch"
git worktree add --detach "$arch/paper" 6469daaf7464824283cb52978fb7dea0a1104fac
git worktree add --detach "$arch/trace" d0cfb627585e8955307a8f82fbcaae6f7e93e3ff
git clone --bare --filter=blob:none --single-branch --branch autoresearch/serve \
  https://github.com/JasonGao1010/Anomaly.git "$arch/anomaly.git"
git -C "$arch/anomaly.git" worktree add --no-checkout --detach "$arch/base" f1f66f414308cebbc4d338b8d5e47d0d0ef0b8ed
git -C "$arch/base" sparse-checkout set --no-cone /train.py /prepare.py
git -C "$arch/base" checkout
mkdir -p "$arch/base/assets" "$arch/trace/assets"
ln -s ../../paper/assets/initial.pt "$arch/base/assets/initial.pt"
ln -s ../../paper/assets/initial.pt "$arch/trace/assets/initial.pt"
ln -s ../paper/model.pt "$arch/trace/model.pt"
```

Restore missing states from normal observations in order. The commands refuse to overwrite existing fitted weights.

```bash
PYTHONPATH="$arch/paper" python -P reference.py initial
PYTHONPATH="$arch/base:$arch/paper" python -P reference.py memory
PYTHONPATH="$arch/paper" python -P reference.py support
```

Check the paper's archived frame and score the original scans. The original detector's `load_model` and `predict` are used with unchanged source. The historical trace version additionally exposes the branch measurements. Validation labels enter the metric computation after prediction.

```bash
PYTHONPATH="$arch/paper" python -P reference.py verify
PYTHONPATH="$arch/trace" python -P reference.py trace
python study.py ablate
python study.py diagnose
PYTHONPATH="$arch/paper" python -P reference.py score
python -c 'import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / "serve"))'
```

## ATGFormer

The first four experiments use a frozen sensor, learned attention over two scales of occupied scene cells and a memory of paired normal references. The [fifth experiment](#single-energy-on-native-returns) trains from points to a scalar in one graph. The first two experiments test separate directional queries. The third uses one scene distribution to predict multiple observations. See [the architecture](idea.md) and [the experiment design](program.md). The [old diagrams and discrete pilot](https://github.com/JasonGao1010/SERVE/tree/7f91f5b/assets) describe a superseded proposal.

Regenerate the [directional](assets/architecture.png), [shared](assets/posterior.png) and [point energy](assets/energy.png) diagrams from their TikZ sources with XeLaTeX, Times New Roman and Poppler.

```bash
mkdir -p assets/runs/render
for name in architecture posterior energy
do
    xelatex -halt-on-error -output-directory=assets/runs/render "assets/$name.tex"
    pdftocairo -singlefile -png -scale-to 2600 "assets/runs/render/$name.pdf" "assets/$name"
done
```

The conversion reads the reconstructed state once. Deployment requires the resulting ATGFormer checkpoint and `assets/host.pt`. It does not import the paper checkout or require the historical fitting modules, training-only classifiers, normal calibration data or paper predictions. The commands below use the same environment as the reconstruction. Set `CUDAL_ROOT` if the normal transfer data are outside `~/Data/Panoptic-CUDAL`.

```bash
python train.py initialize
python study.py verify
python train.py collect
python study.py associations
python train.py fit
python study.py strata
python study.py spatial
python train.py regions
python study.py development
```

The parity check streams over the full reference, retaining frozen features for the 192 development scans and the fixed additive control. Where the original local submission archive is available, run `python study.py submission` after parity to check 51 unlabeled scans against the historical export. Collection and fitting are restricted to normal data. The selection rule also allows the initial state to win. The spatial experiment learns which neighbors may share evidence. With fitted predictors, score both locked versions on raw scans in one pass. The development study fits operating thresholds on 32 full normal scans. The final comparison checks every eligible development prediction against the live export.

```bash
run=assets/runs/atg/regions
python train.py score --checkpoint "$run/attention.pt" --directory "$run" --include-parent
python -c 'import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / "atg/additive"))'
python -c 'import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / "atg/paired"))'
python -c 'import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / "atg/regions"))'
python -c 'import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / "atg/context"))'
python -c 'import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / "atg/context-max"))'
python study.py complete
```


## One shared forecast

[Experiment 3](program.md#experiment-3-predicting-a-shared-template) replaces the two free directional forecasts by two normalized observation laws over one common latent row. The first command tests the assumption directly with real sampled identities. The next three convert the strong start, verify preservation and repeat the count experiment with the learned scene from experiment 1. The joint training objective uses normal reference, center, local code and region targets. Both the coupled and independent models see the same inputs and losses.

```bash
python study.py shared
python train.py initialize-shared
python study.py inherit
python study.py neural
python train.py joint
python study.py joint-dev
run=assets/runs/atg/shared
python train.py score --checkpoint "$run/shared.pt" --directory "$run" --include-parent
for name in shared independent shared-hard uncoupled
do
    python -c "import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / 'atg/$name'))"
done
python study.py joint-full
```

The controls compare a retrained factorized model, the same fitted weights without row conditioning and the effects of retaining hard spatial masks. The five previous full runs for paper, additive, context, paired and regions supply fixed comparisons. The metric commands require the corresponding complete native files. Large tensors and the sampled normal inputs remain local.

Use `python study.py generalization` after `joint-dev` to evaluate the same fixed STU thresholds on 64 other STU 201 scans and 192 scans across six additional CUDAL drives. This command uses no labeled anomalies.

## Registered physical measurements

Run `python study.py revisits` and then `python study.py surface` after the normal observations are available. Both use raw point clouds and frame poses from STU 206, STU 201 and CUDAL 34. The latter compares adaptive smoothing, fixed smoothing and donor selection for a measured later neighborhood. No second frame enters the detector. See the [matched comparisons](docs/experiments.md#which-neighbors-improve-a-later-geometry-prediction).

Use `python train.py repeats` to encode real later observations on the same registered pairs, followed by `python study.py transitions` for matched normal prediction. This measures whether a normal template remains plausible across scans. The input is the earlier observation. The targets are separate measured identities and local codes. Run `python study.py changes` and then `python study.py history` to compare the repeatability of descriptors and local geometry and the additional value of empirical template histories. Use `python study.py directions` for the continuous directional likelihoods and later-row predictions.

## Predicting a repeated retrieval

Fit the fourth detector after the repeated normal measurements have been collected. Its initializer uses the original sensor and scene weights. Development and full evaluation also require the shared model's native exports. The constant and fixed-set readouts are same-weight interventions. Keep the fitting and scoring checkpoints separate.

```bash
python train.py initialize-retention
python study.py inherit-retention
python train.py retention
python study.py retention-normal
python study.py retention-dev
run=assets/runs/atg/retention
python train.py score --checkpoint "$run/retention.pt" --directory "$run" --include-parent
for name in retention constant fixed-set retention-hard
do
    python -c "import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / 'atg/$name'))"
done
python study.py retention-full
python study.py retention-transfer
```

## Single energy on native returns

The previous frozen controls use `FrozenATG`. The trainable model uses `ATGFormer` in [train.py](train.py). Both initial states require the recovered assets, including `assets/host.pt` and `assets/runs/atg/initial.pt`. The comparisons require the original native scores, development traces, 32-file operating thresholds, and normal repeat samples.

```bash
python train.py initialize-energy
python study.py inherit-energy
python study.py energy-signal
python study.py conditional
python study.py coverage
python study.py enrollment
python study.py allocation
python study.py allocation-projected
python train.py energy-gradient
```

The observation archive for these diagnostics binds the code and initialized weights that produced it. Use a fresh output location to remeasure the native energy on a changed program. The historical analyses can still read their original observations. The registered change links failed. The current gradient probe and fits use the [known-class transport objective](program.md#experiment-6-learning-a-class-independent-inlier-score). Each training scan includes all native returns and the sampled real normal targets. The full and decoder-only fits are selected independently on normal STU 201. Skip the downstream comparison only if both select the already evaluated initial state.

```bash
python train.py energy
python train.py energy --decoder-only
python study.py energy-dev
run=assets/runs/atg/energy
for name in energy decoder
do
    if test -f "$run/$name.pt"
    then
        python train.py score --checkpoint "$run/$name.pt" --directory "assets/runs/atg/$name"
        python -c "import prepare as p; p.configure_runtime(); print(p.evaluate(p.RUNS / 'atg/$name'))"
    fi
done
python study.py energy-full
python study.py energy-transfer
python study.py tails
```

## Provenance and scope

The Git repositories exclude the original initializer, intermediate and final checkpoints. The retained semantic parameters were extracted from the original detector. The other active parameters were reconstructed from historical training code, records and normal scans. Original and reconstructed checkpoint byte identities differ. The detector path includes a constructor dependency on the initializer, even though its state is replaced by the final checkpoint.

The recovery used 16 normal scans from the historical 128-scan index, 65,536 FPFH targets, 256 distribution steps and 64 relation steps. All 64 logged semantic and relation losses matched. The geometry state file matched the original bytes. The first reconstruction also replayed the obsolete fusion fit and checked both 4,096-point cohorts and memory enrollment indices. A discrepancy of about 6.2e−15 in one intermediate geometry quantile was superseded by complete recalibration. The reconstruction command initializes only the active inputs needed for the subsequent fit. The training-only decoder and inactive historical classifier fields do not serve as evidence of byte parity.

The retained prototype fit converged after 10,240 updates with 512/512 occupied appearance centers. The normal context ridge used 98,304 rows. Conditional retrieval used 196,608 rows and the best held-out cross-entropy was 3.743239. The shallow model stopped at 22 epochs with 68 occupied centers and objective 0.953065. Pairing used 147,456 rows. The three sets of held-out quantiles on 17,953 normal observations matched their respective historical records. Inference on frame 125/000000 passed the archived bitwise check on all 102,331 eligible returns, with the full 131,072-slot layout retained.
