# AGFormer autoresearch

Find the best supported LiDAR-only appearance–geometry model under the STU development protocol. Improve pooled point AP while measuring high-recall false alarms, particularly on known-class points with incorrect semantics. A negative result for joint modeling is a valid scientific outcome.

## Scope

During a research campaign, edit `train.py` for the model, loss, optimizer and training strategy. The research agent drives the loop. Keep `prepare.py`, the manifests, `serve/evaluate.py`, the upstream evaluator and this study protocol fixed across a comparison. Changes needed to correct the evaluator invalidate affected comparisons and require rerunning their baselines. The initial joint attention and conditional flow are candidates. Preserve one shared encoder, learned appearance–geometry interaction, and a single score equal to negative best absolute known-class support. Use only normal STU data and known-class labels for training. Exclude anomaly synthesis, retrieval banks, hand-tuned score combinations, test-driven selection and external submissions.

## Run one trial

Run from the repository root, with the environment in README.md. Use one GPU job at a time. Inspect current GPU activity, memory and Windows E-drive free space before starting a campaign and before substantial writes. Preserve the 10 GB host reserve. Use a new run directory per attempt. Keep the initial baseline directory for the entire campaign.

```bash
source /home/jasongao/Study/Anomaly/.venv/bin/activate
export STU_ROOT="$HOME/Data/STU"
python -u train.py assets/runs/baseline/model.pt --screen
python -u train.py assets/runs/trial-001/model.pt --screen --reference assets/runs/baseline/screen
```

Screening allocates 300 seconds of single-GPU training. The initial model spends half on the frozen stage and half on joint training. Finish the current scan at a time boundary. Record actual seconds and updates per stage. Data reading is included. Initialization, calibration and evaluation occur outside this budget. Sequence 206 is the fit population. The screen calibrates alarms on eight temporally spaced normal scans of sequence 201. Ranking metrics use continuous scores. Screen 38 fixed development scans, two temporal strata per sequence. Keep hardware, seed, precision, training population, calibration and selection population matched. A faster model can receive more updates under this budget. Confirm finalists with identical epochs and sample exposure.

Use the default seed 206 for initial screening. Keep the baseline's group array and result metadata to compare every candidate on identical ID-Wrong points. Read AP, AUROC, FPR95 and the reference-matched ID-Wrong FPR at exactly 95% OOD recall from `screen/result.json`. AP, AUROC and FPR95 are percentages. ID-Wrong FPR and known-class mIoU are fractions. Record the ID-Wrong denominator. Group quantiles and candidate-specific groups diagnose score behavior. Latency measures synchronized model prediction after voxelization. Measure repeat-to-repeat variation before interpreting small differences.

## Iterate

1. Start a dedicated research branch from the workspace implementation. Inspect existing trial records and recover the last valid keep. Reconcile a completed result after interruption before rerunning. Preserve unrelated edits. Commit each candidate before its trial so the recorded revision reproduces the code.
2. Establish the unchanged AGFormer baseline. Identify one bottleneck and state a falsifiable hypothesis and expected tradeoff before inspecting the next result. Start with a simple alternative class-conditional density or removal of one loss. Next study the interaction against concatenation, then the feature choices, fine-tuning and capacity as evidence warrants. Avoid blind parameter sweeps.
3. Run one trial through the same entry point. Inspect completion, finite metrics, identity of the evaluated population and fixed reference, time, memory, and update counts. Record every attempt in `results.tsv`, including failures. Record the commit, parent keep, exact command/configuration, seed, resource cost, hypothesis, decision and output path. Use an empty metric for a crash. Keep failure reasons short.
4. Use AP as the primary selection metric and assess Pareto tradeoffs with FPR95, fixed-reference FPR, and complexity. Retain a dominating improvement. Treat conflicting metrics as an unresolved tradeoff: record it, preserve its checkpoint when warranted, and test the tradeoff at confirmation. Prefer simpler candidates within measured seed variation. A one-seed winner is provisional.
5. For a discard, return only the experiment's code change to the retained version. Keep sufficient evidence to reproduce the decision. Do not reset user edits or delete baseline group arrays. Repeat from the last valid keep until the authorized budget ends, the user stops, or a real data/resource boundary prevents the next comparison.

## Confirm

Compare promising candidates on the unchanged 320-scan development population with the existing full-epoch training command and full sequence 201 calibration. Choose matched budgets before looking at results. Use paired seeds (206, 207 and 208) and identical sample order per seed. Run appearance, geometry, independent, concat and joint variants under matched training and evaluation. Freeze one baseline reference cohort per evaluation population. For a new population, evaluate the reference first, then pass its directory with `--reference`. Pass the corresponding result JSON files with `--appearance-result`, `--geometry-result` and `--concat-result`. Report per-seed AP differences of joint minus appearance, joint minus geometry and joint minus concat, along with the actual costs and parameter counts.

Report the best observed confirmed model and the alternatives actually tested. Distinguish screening, development, full validation and independent testing. The full STU validation set contains the development set and has historical exposure. Keep the hidden test out of selection. Label incomplete ablations or missing independent evidence explicitly.
