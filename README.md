# SERVE

This workspace contains the retained SERVE LiDAR anomaly detector from source revision `3af591b`. It scored 51.734072% pooled point AP on the 320-frame development subset. The archived full STU validation run scored 50.512385% AP over 1,960 scans, including those 320 development scans. See `reference/result.json` for the original full-run metrics and checkpoint identity.

## Active research

The active campaign initializes a unified learnable detector from full additive SERVE on the frozen STU-adapted LitePT. Original SERVE and both R3 matching checkpoints are permanent controls. Initial parity, normal-only optimization and dependency reduction use the fixed Dev-192 protocol in [program.md](program.md). The [rule-inclusive report](docs/rule-learning.md) records exact initialization and the dependency inventory. Use `python train.py predict SCAN OUTPUT --verification rules` for the initial model, or `--rules FIT/model.pt` for a fitted checkpoint. Add `--native-output OUTPUT.npz` to save aligned frozen logits and original slot IDs. The completed campaigns below provide historical evidence.

To train an exported native enhancement, use `python train.py native-learn PARENT NEW_FIT --anchored`. It reads raw normal scans and known labels and obtains point-aligned observations from the frozen host. The unanchored control uses the same initial state, normal data and random batches when supplied with `--control NEW_CONTROL`. For optional full-scan knowledge transfer, `python train.py rule-targets NORMAL_TARGETS.npz` prepares normal-only spatial targets from R3 seed 206. Then `python train.py rule-joint PARENT NORMAL_TARGETS.npz NEW_FIT joint` differentiates the final spatial score and independent support terms through the model. A fixed-development comparison uses `python train.py geometry-compare NEW_COMPARISON FIT [OTHER_FIT ...]`. All destination paths must be fresh.

The completed campaign retained `assets/runs/rules/native-r3/model.pt` for independent deployment (47.6619 AP) and `assets/runs/rules/metric-r3/model.pt` for the two-view transition (49.0543 AP). Full R3 seeds 206 and 207 remain the strongest controls at 49.9835 and 49.8795 AP. All values use the fixed Dev-192 population. The report includes the native model's training recipe, paired uncertainty and strict-budget point and instance exchanges.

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

## Phase II on AR

R4 completed from f7373ed with 29 normal-only fits. The same standalone core reached 29.5316 / 37.2938 AP on LitePT and 0.2674 / 0.2607 AP on SqueezeSeg. R3 remains the detection reference. Both R4 joint fits and their matched unguided controls are retained for each host. The [R4 report](docs/interface-learning.md) gives paired uncertainty, operating points, computation and the R5 handoff.

R1 completed the first Phase II campaign. It trained expressive, rule-inclusive readouts on frozen SERVE evidence with normal-only supervision. The retained marginal-threshold core recovered 51–65 additional unknown returns at 1,889 false alarms in two fits on Dev-192. R2 continued from 07e2a4c and completed 17 normal-only fits. Its retained joint four-reference verifier replaces C, omits L and retains E. It reached 49.7429% and 49.4744% AP in two fits. Their paired AP differences from additive remain uncertain. R3 reused the 574 rich evidence shards and both joint checkpoints. Its retained two-query fits reached 49.9835% and 49.8795% AP on Dev-192. The completed Stages 0–3 constitute Phase I. Their controls and reproduction commands follow. The R1–R6 roadmap and authorization boundary are in [program.md](program.md).

The [R3 template-learning report](docs/template-learning.md) compares fixed and trainable keys, native and permuted descriptor initialization, joint versus isolated updates, and two-query matching. Each ledger row records the fit and evaluation commands. The following example reproduces the seed-206 normal matching comparison in fresh destinations. Use seed 207 and the parent `r2-joint-repeat` for the second fit, then seed 1207 for its continuations.

```bash
runs=assets/runs
normal="$runs/normal-192"
cache="$runs/r2-observations"
python train.py reference-joint "$normal" "$cache" "$runs/r2-joint" "$runs/my-matcher" --mode matching --steps 8192 --seed 206
for mode in matching supported; do
    python train.py reference-joint "$normal" "$cache" "$runs/my-matcher" "$runs/my-$mode-extended" --mode "$mode" --steps 16384 --seed 1206 --lr-scale 0.5
done
python train.py reference-evaluate "$runs/anchor-192" "$normal" "$cache" "$runs/my-comparison" "$runs/my-supported-extended" "$runs/my-matching-extended" "$runs/my-matcher" "$runs/r2-joint"
python train.py predict SCAN OUTPUT --reference-core "$runs/my-matcher"
```

The retained R3 checkpoints are `assets/runs/r3-matching-206` and `assets/runs/r3-matching-207`. Pass either directory to `predict --reference-core`. The fixed-key fine-tunes are their matched simplicity controls. Full additive remains the permanent performance reference. The subsequent R4 campaign is documented below.

The [R2 reference-learning report](docs/reference-learning.md) explains the information interface, normal targets and matched controls. The commands below show the expressive four-reference transfer comparison. Reuse the observation cache and choose fresh destinations for new fits.

```bash
runs=assets/runs
python train.py reference-cache "$runs/anchor-192" "$runs/normal-192" "$runs/r2-observations"
for mode in genuine blind semantic; do
    python train.py reference-fit "$runs/normal-192" "$runs/r2-observations" "$runs/r2-$mode" --mode "$mode" --steps 32768
done
python train.py reference-evaluate "$runs/anchor-192" "$runs/normal-192" "$runs/r2-observations" "$runs/r2-transfer-comparison" "$runs/r2-genuine" "$runs/r2-blind" "$runs/r2-semantic"
```

For single-scan inference with the confirmed joint R2 model, use the frozen host checkpoint and the learned core. The jointly optimized path embeds its calibration and requires no C scale-map file.

```bash
python train.py predict SCAN OUTPUT --reference-core assets/runs/r2-joint-repeat
```

The [R1 learning report](docs/learning.md) documents the normal holdout, nonlinear objectives, matched controls, strict alarm budgets and costs. The following commands fit the retained marginal-threshold learner in a fresh directory and use the learned readout on a single XYZI scan. Activate the environment and set STU_ROOT first.

```bash
python train.py r1 assets/runs/anchor-192 assets/runs/normal-192 assets/runs/my-core --mode marginal-hinge --steps 16384
python train.py predict SCAN OUTPUT --core assets/runs/my-core/core.pt
```

Read [program.md](program.md) for the research question, populations and decision rules, [the readiness report](docs/readiness.md) for asset provenance and measured limits, and [results.tsv](results.tsv) for the experiment ledger. The [Stage 1 report](docs/campaign.md) records the additive parent. The [Stage 2 report](docs/verification.md) describes the unified verifier and its matched controls. The [Stage 3 report](docs/templates.md) compares template assignment, learned centers and complementary support on the same returns. The original 1,960-frame validation command includes the 1,768 reserved frames. Its explicit archive mode requires separate authorization.

After activating the environment and setting STU_ROOT above, the following commands inspect one retained frame. Use fresh output names. Evidence indices are zero-based within the named population. A shard contains native-precision discrepancies, calibrated A/G/D/E/C/L, four reference IDs, semantic output, final scores and original return slots. Training selects valid normal queries separately.

```bash
python train.py evidence dev-192 0 assets/runs/check/frame.npz
python prepare.py diagnose assets/runs/check/frame.npz
```

The completed Stage 0 campaign used this command to establish the retained checkpoint's development baseline. Reuse the existing anchor in Phase II.

```bash
python -u train.py validate assets/runs/anchor-192 --population dev-192 --save-evidence
```

The anchor writes evidence and official pooled predictions in one pass. All campaign comparisons use the fixed 192 frames. Final evaluation of the complete and reserved populations requires separate authorization after model selection.

Stage 1 prepared the normal evidence and checked spatial replay with the commands below. Its existing caches also supply the fixed controls for Stage 2.

```bash
python train.py normal-cache assets/runs/normal-192
python train.py development-support assets/runs/anchor-192
python train.py compare assets/runs/anchor-192 assets/runs/normal-192 assets/runs/calibrated
```

The fit uses up to 4,096 uniformly sampled valid normal returns in each of the 350 fitting scans. Sampled calibration retains every eligible normal return in 32 equally spaced temporal strata of sequence 201. The comparison reports the sampled cutoff separately from the retained detector's original deployment cutoff. For a matched half-sample fit pass `--half-seed 206`. For an orientation control pass `--orientation upper`. To isolate clipping of the local verifier measurements use `--inputs continuous` with the same orientation.


The Stage 2 commands reuse those caches and need fresh output directories. Run the diagnostic after the main comparison.

```bash
python train.py verify assets/runs/anchor-192 assets/runs/normal-192 assets/runs/unified
python train.py verify-diagnostics assets/runs/anchor-192 assets/runs/unified assets/runs/verification-diagnostics
```

Use `python train.py predict SCAN OUTPUT --verification additive` for the retained performance parent or `--verification ec` for the shape-free contender. The default reproduces original SERVE. The paired E+C confirmation used `python train.py confirm-ec assets/runs/anchor-192 assets/runs/normal-192 assets/runs/ec`.

## R4 interface experiments

The [R4 report](docs/interface-learning.md) describes the native host interfaces, privileged normal transfer and paired controls. The SqueezeSeg interface reads the retained archive at `assets/runs/readiness/squeezeseg.tar.gz` directly. Supply the author source checkout alongside it using the commands below. Fitting writes only selected normal inputs. Development scoring streams live inputs.

```bash
git clone https://github.com/PRBonn/lidar-bonnetal.git assets/runs/lidar-bonnetal
git -C assets/runs/lidar-bonnetal checkout 99b827f0228ff0e997473ac8e2cecbaa4af7d7c7
runs=assets/runs
python train.py interface-cache "$runs/r4-interface"
for host in lite squeeze; do
    python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" "$host" joint fixed blind unguided appearance geometry transfer
    python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" "$host" joint --seed 207
    python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" "$host" extended latent absolute --steps 8192
    python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" "$host" absolute --steps 8192 --seed 207
done
python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" lite replace-a replace-g
python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" lite legacy
for host in lite squeeze; do
    python train.py interface-evaluate "$runs/my-$host-eval" "$runs"/my-fits/"$host"-*
done
python train.py predict SCAN OUTPUT --interface-core "$runs/my-fits/squeeze-joint-206"
```

The final seed confirmation reuses the preceding fits and adds one fit per host. Run this after the initial host evaluations to reproduce their original candidate lists.

```bash
for host in lite squeeze; do
    python train.py interface-fit "$runs/r4-interface" "$runs/my-fits" "$host" unguided --seed 207
done
python train.py interface-confirm "$runs/my-fits" "$runs/my-confirm"
python train.py interface-cost "$runs/my-fits" "$runs/my-confirm/cost.json"
```

## Adapted frozen-host A/T/G research

The primary research host is the STU-adapted LitePT embedded in `model.pt`. The enhancement takes original-slot decoded features and native semantic outputs through the point interface. It learns its own physical representation and normal templates. Reuse the validated normal input caches. The host-neutral broad raw neighborhoods occupy the historically named `assets/runs/public-wide-inputs` directory. Each fit or development comparison needs a fresh destination. See the [strong-template report](docs/strong-templates.md) and the exact parent, seed, optimization and comparison commands in [results.tsv](results.tsv).

```bash
r=assets/runs
python train.py forward-fit "$r/forward-inputs" "$r/my-relational" strong-relation --context "$r/strong-inputs" --steps 8192 --compact .05
python train.py forward-fit "$r/forward-inputs" "$r/my-enrolled" strong-latent --context "$r/strong-inputs" --parent "$r/my-relational" --steps 0 --compact .05
python train.py forward-fit "$r/forward-inputs" "$r/my-latent" strong-latent --context "$r/strong-inputs" --parent "$r/my-enrolled" --steps 8192 --lr .0001 --compact .05
python train.py predict "$STU_ROOT/train/206/velodyne/000009.bin" "$r/my-frame.scores" --forward-core "$r/my-latent" --native-output "$r/my-frame.npz"
```

## Public frozen-host A/T/G campaign

The completed public-host campaign used the public nuScenes LitePT-S backbone and its released 16-class head. The normal STU labels used to learn the enhancement have a separate vocabulary. See the [host and learning report](docs/public-host.md) and [research contract](program.md). Set `LITEPT_PUBLIC_WEIGHTS` to the downloaded `model_best.pth` when it is outside the recorded Hugging Face snapshot cache. The reader verifies its release digest.

With the Python environment and `STU_ROOT` set as above, the following commands reproduce the complete angular baseline on fresh output paths. All fitting, native controls, calibration and evaluation of the public model operate independently of archived SERVE weights and scores.

```bash
inputs=assets/runs/public-inputs
runs=assets/runs/public-replay
python train.py public-cache "$inputs"
for mode in joint appearance geometry unguided metadata; do
    python train.py forward-fit "$inputs" "$runs/$mode-206" "public-$mode" --compact 0
done
python train.py forward-fit "$inputs" "$runs/compact-206" public-joint --compact 1
python train.py forward-evaluate "$runs/first" "$runs"/{joint-206,appearance-206,geometry-206,unguided-206,metadata-206,compact-206}
python train.py predict "$STU_ROOT/train/206/velodyne/000000.bin" "$runs/frame.scores" --forward-core "$runs/joint-206" --native-output "$runs/frame.npz" --beam-count 128
```

The single-scan score file follows original slot order. The optional NPZ contains observed slot IDs, point scores, untouched native logits and native semantic IDs. Omit `--beam-count` when unknown. The public frozen host also accepts XYZ without remission through its Python interface.
