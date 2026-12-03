# AGFormer autoresearch

Find the best supported implementation of joint appearance–geometry modeling for LiDAR-only open-set segmentation. Known-class semantic mistakes are inliers. Use only normal scans and known-class labels for parameter updates. Development anomaly labels inform model selection. Keep the official hidden test out of development.

## Starting point and research freedom

One shared pretrained LitePT supplies decoded appearance and local geometry taps. The initial head uses spatial attention, a class-conditioned flow and negative maximum class log likelihood. Trainable projections, interactions, density family, losses, width, spatial encoding and optimization are experimental variables. Preserve one learned joint mechanism and one absolute known-class support score. Explore learned normal feature templates (class tokens, prototypes or continuous distributions) as a candidate form of guidance. The initial flow conditions on class embeddings and serves as the unguided baseline. Exclude anomaly synthesis, manually constructed retrieval banks, hand-coded distance rules and score fusion. Keep appearance, geometry, independent, concat and joint controls available. Backbone and tap changes require raw-input confirmation. A failure to beat concat is a valid finding.

During a campaign the agent edits train.py. Hold prepare.py, the population definitions, calibration and official point-level metrics fixed within each comparison. Historical SERVE metrics and the former 38/320-frame protocol are separate series. Use the current commands below for this campaign.

## Populations

- Fit on normal sequence 206 frames 0–349. Exclude frames 350–359 as a temporal gap. Diagnose normal class NLL and mIoU on 360–448. This measures generalization within one recording. The fit block has positive fine labels for 17 of 19 classes. Bicyclist and parking have no positive fit points. Inspect class support and normal stability when interpreting results.
- Reserve sequence 201 for threshold calibration. L1 uses eight temporal midpoints for a provisional threshold. L2 and L3 use all 682 frames. Ranking metrics use continuous scores.
- Reserve entire sequences 137, 141, 144, 146 and 152 (550 eligible scans) for locked evaluation. The other 14 sequences supply 1,410 Dev-Full frames. Selection considered scene length, typical obstacle point counts and sensor range. For example, 141 has median per-frame obstacle range around 24 m, while 137 has about 11 anomaly returns per frame. The manifest has no verified object-type taxonomy or persistent cross-frame object identity. The internal holdout has historical SERVE exposure.
- Dev-Fast initially uses 192 temporally stratified frames with proportional sequence quotas. Three predeclared same-sequence substitutions within two frames remain part of the fixed manifest. Raw inlier codes in anomaly scenes do not establish semantic coverage. Dev-Fast contains 8,450 anomalies in 18,904,679 eligible points (0.0447%); Dev-Full contains 61,369 in 138,652,708 (0.0443%). Retain every official valid point. Inspect the selected and full sets' anomaly prevalence, range, point support, and fixed-reference error counts. Subset results and full-population results have separate leaderboards.

## Run from the Git root

Use one GPU job at a time. Inspect GPU activity, CPU, memory and host E-drive free space before formal execution. Preserve 10 GB of host headroom. Use a fresh directory for each trial. Large tensors and checkpoints stay under assets/runs/.

```bash
source /home/jasongao/Study/CVPR/.venv/bin/activate
export STU_ROOT="$HOME/Data/STU"
python prepare.py
python -m serve.evaluate assets/runs/l1-base/screen-v2 --screen --checkpoint assets/runs/l1-base/model.pt
python -u train.py assets/runs/l1-candidate/model.pt --screen --reference assets/runs/l1-base/screen-v2
python -u train.py assets/runs/l2-base/model.pt --confirm --reference assets/runs/l1-base/screen-v2
python -u train.py assets/runs/l2-candidate/model.pt --confirm --reference assets/runs/l1-base/screen-v2
```

L1 freezes the encoder and allocates 300 seconds to head training. Before timing, the first run prepares lossless FP32 per-voxel feature shards for the 350 fit frames. Subsequent runs reuse matching shards. Voxel-to-return maps, coordinates and fine labels come from the verified scan each time. Cache only the backbone's 72- and 36-dimensional outputs. Keep candidate projections and joint features live. Calibration and inference use the raw scans. If the encoder, precision or input preparation changes, check cached versus direct outputs before comparing a new series. Augmented inputs require their own identity or raw recomputation. The current fit cache has a conservative 19.85 GB upper bound. Cache preparation is a separate one-time cost.

L2 uses 1,800 seconds on raw scans, half initially frozen and half joint. L3 uses explicit matched epoch budgets and paired seeds 206, 207 and 208. For example, the command below executes one frozen epoch and one joint epoch. Choose the final budgets from development convergence and specify them before comparing finalists. Training stops at complete scan boundaries. I/O is included in the timed budget. Initialization, normal diagnostics, threshold calibration and evaluation are outside it. Record actual elapsed time and updates per stage.

```bash
python -u train.py assets/runs/l3-base-206/model.pt --frozen-epochs 1 --joint-epochs 1 --seed 206 --reference assets/runs/l1-base/screen-v2
```

Each trial writes model.pt and either screen/result.json or dev-full/result.json. Protocol stu206-cohort-v2 fixes a single original AGFormer mask of semantic mistakes among valid fine labels in STU 206 frames 360–448. Its identity uses the ordered verified scan and label records. Use the original baseline reference across seeds, levels and populations. Derive each candidate cutoff from the corresponding development population. Accept scores above it and fractionally accept cutoff ties to achieve 95% OOD recall. Apply the same tie fraction to cohort scores. Record above/tied counts, denominator, inclusive and weighted recall. Measure semantic mIoU and class FPR only on the normal diagnostic block. Legacy anomaly-scene fine metrics are invalid. Binary predictions and metrics remain comparable. Report both the candidate's own and the fixed cohort's ID-Wrong false-positive rates at 95% OOD recall. AP, AUROC and FPR95 use percentage units. FPR-ID-Wrong and mIoU use fractions. Report group denominators, parameter count, synchronized inference latency, steps, time and peak device allocation.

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
python prepare.py --locked-checkpoint assets/runs/final/model.pt --output assets/runs/final/locked --reference assets/runs/l1-base/screen-v2
```

## Complementarity and representation stability

Test whether geometry recovers unknowns that appearance misses, and vice versa. The shared encoder and XYZI input permit information overlap. Compare matched-capacity and matched-budget controls. Check latent norm, covariance trace, effective rank and between-class variance on the same normal validation block at initialization and after fitting. An improved NLL accompanied by contraction needs examination on development data. Compare architectures within their own latent dimension.

For a fixed pair of appearance-only and geometry-only baselines, use the same normal FPR ceiling (default 1%) across all three models. On the same evaluation population run:

```bash
python -m serve.evaluate JOINT_DIR --recovery-controls A_DIR G_DIR --fpr-budget 0.01
```

Record actual FPR and counts for each model, including cutoff ties. Report joint recall in the four fixed OOD cohorts. Compare guided against an unguided, capacity-matched control before attributing a gain to template guidance. Include independent AG in the pilot ranking. Bicyclist and parking remain known classes; report their false positives and eligible denominators separately. Additional training data would change the protocol. Defer dense-to-sparse guidance until the initial comparisons are complete.

## Campaign operations

Branch from AR at campaign launch. Keep prepare.py, both serve entry points, vendor code, dependencies and data manifests fixed. Commit each candidate before launching its process. Keep decision rows in results.tsv across discards; restore only train.py from the retained revision and commit the restoration. Record the failed candidate commit and the original run log. Keep the initial weights and the current best checkpoint and full results. Retain the fixed reference mask and metadata, and compact records for all trials. Hold other checkpoints and point arrays only until their pending comparisons finish. Reclaim only reproducible large arrays of completed discarded trials once the recorded comparisons are complete.

Set a whole-process wall limit before each trial, covering cold-cache preparation, diagnostics and evaluation. For example, use the following shell form with a limit selected from measured phase times and available campaign time. An exit code of 124 or forced termination is an incomplete trial; retain the log and record crash with empty metrics. Keep each trial directory unique.

```bash
mkdir -p "$run_dir"
timeout --kill-after=60s "$wall_limit" python -u train.py "$run_dir/model.pt" --screen --reference assets/runs/l1-base/screen-v2 >"$run_dir/run.log" 2>&1
```

New checkpoints record the source commit; evaluation checks the model and preprocessing files. When source differs, use a detached Git worktree at that commit, the original environment and absolute artifact paths. For older checkpoints without embedded provenance, use the commit recorded in the corresponding trial log. Keep AR as the stable starting point. The five internal holdout sequences are logically reserved on this shared host; physically restricted evaluation requires a separately provisioned environment.

The baseline used /home/jasongao/Study/Anomaly/.venv before that path disappeared. Subsequent trials use /home/jasongao/Study/CVPR/.venv with the versions in requirements.txt, including PyTorch 2.12.0+cu130 and torchvision 0.27.0+cu130. The first cached training frame and first Dev-Fast baseline score array matched elementwise across environments.
