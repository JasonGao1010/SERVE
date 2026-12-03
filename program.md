# AGFormer autoresearch

Find the best supported implementation of joint appearance–geometry modeling for LiDAR-only open-set segmentation. Known-class semantic mistakes are inliers. Use only normal scans and known-class labels for parameter updates. Development anomaly labels inform model selection. Keep the official hidden test out of development.

## Starting point and research freedom

One shared pretrained LitePT supplies decoded appearance and local geometry taps. The initial head uses spatial attention, a class-conditioned flow and negative maximum class log likelihood. Trainable projections, interactions, density family, losses, width, spatial encoding and optimization are experimental variables. Preserve one learned joint mechanism and one absolute known-class support score. Exclude anomaly synthesis, retrieval banks, hand-coded distance rules and score fusion. Keep appearance, geometry, independent, concat and joint controls available. Backbone and tap changes require raw-input confirmation. A failure to beat concat is a valid finding.

During a campaign the agent edits train.py. Hold prepare.py, the population definitions, calibration and official point-level metrics fixed within each comparison. Historical SERVE metrics and the former 38/320-frame protocol are separate series. Use the current commands below for this campaign.

## Populations

- Fit on normal sequence 206 frames 0–349. Exclude frames 350–359 as a temporal gap. Diagnose normal class NLL and mIoU on 360–448. This measures generalization within one recording. The fit block has positive fine labels for 17 of 19 classes. Bicyclist and parking have no positive fit points. Inspect class support and normal stability when interpreting results.
- Reserve sequence 201 for threshold calibration. L1 uses eight temporal midpoints for a provisional threshold. L2 and L3 use all 682 frames. Ranking metrics use continuous scores.
- Reserve entire sequences 137, 141, 144, 146 and 152 (550 eligible scans) for locked evaluation. The other 14 sequences supply 1,410 Dev-Full frames. Selection considered scene length, typical obstacle point counts and sensor range. For example, 141 has median per-frame obstacle range around 24 m, while 137 has about 11 anomaly returns per frame. The manifest has no verified object-type taxonomy or persistent cross-frame object identity. The internal holdout has historical SERVE exposure.
- Dev-Fast initially uses 192 temporally stratified frames with proportional sequence quotas. Three predeclared same-sequence substitutions within two frames cover all 18 fine classes present on Dev-Full. Dev-Fast contains 8,450 anomalies in 18,904,679 eligible points (0.0447%); Dev-Full contains 61,369 in 138,652,708 (0.0443%). Retain every official valid point. Inspect the selected and full sets' anomaly prevalence, range, point support, semantic coverage and fixed-reference error counts. Subset results and full-population results have separate leaderboards.

## Run from the Git root

Use one GPU job at a time. Inspect GPU activity, CPU, memory and host E-drive free space before formal execution. Preserve 10 GB of host headroom. Use a fresh directory for each trial. Large tensors and checkpoints stay under assets/runs/.

```bash
source /home/jasongao/Study/Anomaly/.venv/bin/activate
export STU_ROOT="$HOME/Data/STU"
python prepare.py
python -u train.py assets/runs/l1-base/model.pt --screen
python -u train.py assets/runs/l1-candidate/model.pt --screen --reference assets/runs/l1-base/screen
python -u train.py assets/runs/l2-base/model.pt --confirm
python -u train.py assets/runs/l2-candidate/model.pt --confirm --reference assets/runs/l2-base/dev-full
```

L1 freezes the encoder and allocates 300 seconds to head training. Before timing, the first run prepares lossless FP32 per-voxel feature shards for the 350 fit frames. Subsequent runs reuse matching shards. Voxel-to-return maps, coordinates and fine labels come from the verified scan each time. Cache only the backbone's 72- and 36-dimensional outputs. Keep candidate projections and joint features live. Calibration and inference use the raw scans. If the encoder, precision or input preparation changes, check cached versus direct outputs before comparing a new series. Augmented inputs require their own identity or raw recomputation. The current fit cache has a conservative 19.85 GB upper bound. Cache preparation is a separate one-time cost.

L2 uses 1,800 seconds on raw scans, half initially frozen and half joint. L3 uses explicit matched epoch budgets and paired seeds 206, 207 and 208. For example, the command below executes one frozen epoch and one joint epoch. Choose the final budgets from development convergence and specify them before comparing finalists. Training stops at complete scan boundaries. I/O is included in the timed budget. Initialization, normal diagnostics, threshold calibration and evaluation are outside it. Record actual elapsed time and updates per stage.

```bash
python -u train.py assets/runs/l3-base-206/model.pt --frozen-epochs 1 --joint-epochs 1 --seed 206
```

Each trial writes model.pt and either screen/result.json or dev-full/result.json. Preserve the original baseline's group array and metadata per population. Pass its evaluation directory via --reference for every comparison on that population. Report both the candidate's own and the fixed cohort's ID-Wrong false-positive rates at 95% OOD recall. AP, AUROC and FPR95 use percentage units. FPR-ID-Wrong and mIoU use fractions. Report group denominators, parameter count, synchronized inference latency, steps, time and peak device allocation.

## Establish subset reliability

Before sustained L1 selection, collect Dev-Full predictions from the same fixed-budget pilot candidates (appearance, geometry, concat, joint and an alternative density). Evaluate each saved L1 checkpoint on Dev-Full with the default evaluator, using a fresh destination; preserve one reference on Dev-Full. This isolates the effect of subsampling evaluation frames. Do not compare an L1 checkpoint's subset score against an L2 checkpoint's full score.

```bash
python -m serve.evaluate assets/runs/pilot-full-base --checkpoint assets/runs/l1-base/model.pt
python prepare.py --reliability assets/runs/pilot-full-base assets/runs/pilot-full-concat assets/runs/pilot-full-geometry --reference assets/runs/pilot-full-base
```

Add --bootstrap 200 for paired sequence resampling. The first listed candidate is the delta reference for the bootstrap. The report recomputes pooled AP, FPR95 and fixed-reference ID-Wrong FPR for 64, 128, 192, 256 and 512 frames using the saved point arrays. Compare candidate ranks with full-development AP, signs and magnitudes of paired gains, near ties and variation across sequences. Treat Spearman 0.9 as a provisional target. Resolve ambiguous comparisons on Dev-Full, including paired sequence resampling when necessary. Choose the smallest reliable subset and document any agreed protocol revision before a new series. A fixed recorded population is used throughout each series.

## Agent loop and confirmation

Start from the latest valid keep on the research branch. Reconcile interrupted results. Establish the unchanged baseline first. State one falsifiable hypothesis before each trial. Prefer a simpler density or removal of one loss before increasing capacity. Commit the candidate, run the matched trial, and record keep, discard or crash in results.tsv with its parent, settings, population, seed, costs, evidence and output path. Preserve user edits and the reference cohort. Continue from the retained revision until the authorized budget ends, the user stops or a resource boundary prevents continuation.

Use AP as the primary objective. Inspect FPR95, fixed ID-Wrong FPR, complexity and runtime for Pareto tradeoffs. Promote provisional gains to Dev-Full. Use matched epochs and seeds to distinguish sample throughput from modeling gains. Run all five variants under the same protocol. Report joint minus appearance, geometry and concat AP separately for each seed. Preserve negative results and uncertainty. Lock the final architecture, training budget, seeds and checkpoint selection rule on development data before any locked evaluation.

The search loop never evaluates the five reserved sequences or hidden test. The repository's historical --full evaluation includes reserved sequences and is outside model selection. Run the following only after final selection. Files are locally readable; strict access isolation requires a separate evaluation environment. Hidden-test submission requires separate authorization.

```bash
python prepare.py --locked-checkpoint assets/runs/final/model.pt --output assets/runs/final/locked
```
