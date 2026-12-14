# Researching ATG-Transformer

The scientific goal is to recognize unknown objects while preserving normal returns, including misclassified known objects. Read [idea.md](idea.md) for the mathematical specification. Follow the [autoresearch](https://github.com/karpathy/autoresearch) pattern of one editable program and a fixed evaluation environment.

## Starting point

Work within the phase the user has authorized. The [zero-update pilot](idea.md#design-review-after-the-first-zero-update-pilot) is complete and work is paused at design review. Use `python train.py --pilot --checkpoint assets/runs/pilot/initial.pt` to replay the 19 files with the local checkpoint. The pilot cannot qualify a model for training. The full zero-update STU ranking must reach 20% AP before training can be considered.

Use the environment in [README.md](README.md). Inspect the branch, working tree, available memory, active processes, GPU and output volume. Keep the reference code and its matching checkpoint available. Work on an isolated research branch when starting a campaign.

## Fixed environment

- Treat `prepare.py`, the host, original file identities, vendor code, evaluation and data roles as fixed. Modify `train.py` for an experiment. Keep model logic out of the benchmark.
- Run `python prepare.py` once for the measurement environment. Enroll measured normal pairs from STU 206 and the six released CUDAL training sequences. Use opposite folds for scalar and gradient queries. Retain the full sensor input before choosing supervised centers.
- Never use an anomaly teacher, pseudo-unknown targets, validation labels, test-score distributions, a predicted winning class or scan identity to fit the law. Never tune a candidate on STU anomaly AP.
- STU 201 supplies normal checkpoint selection. CUDAL 34 supplies a transfer report. STU anomaly validation supplies the separate, pooled point ranking. Keep float32 export, equal-score groups, the distance mask and the five-positive scan rule fixed.

## Experiment loop for an authorized campaign

1. State a single testable mechanism, the control and the observation that would refute it. Compare with the accepted candidate under identical normal exposure. Preserve all supported known classes and both streams until their joint explanation is evaluated.
2. Change `train.py`. Check slot order, valid alphabets, normalized predictions, causal masks, and agreement of the two training orders with the joint law. Verify the deployment path on real normal scans. Commit the candidate before measuring it.
3. Keep each candidate's local outputs separate. Reuse a prepared sample only under identical measurements and sampling. Rebuild the initialization when its inputs or probability law change. Preserve the accepted code and weights together.
4. For an authorized training run use `python train.py train`. Use 512 draws per domain and the update schedule fixed in `prepare.py`. Run `python train.py select` for the comparison on STU 201. Inspect the weighted proper loss, per-group results and the tail comparison. Prefer the earlier checkpoint on exact ties. Use `python train.py transfer --checkpoint PATH` for the selected model only.
5. Record each measured attempt locally in `results.tsv`. Keep a compatible improvement only when the normal selection criteria pass. A crash, nonfinite probability or broken input identity is a failed experiment. Restore the accepted code and matching checkpoint on rejection without rewriting shared history.
6. Continue until the authorized budget or stopping condition. Reserve anomaly AP for the declared comparison after selection. Report the full exposure, normal evidence, uncertainty and costs. A normal-loss gain alone cannot establish an AP gain.

Use tab-separated fields and a short description of the mechanism. Keep logs, results, checkpoints and predictions out of Git.

```text
commit	phase	val_loss	AP	peak_vram_mb	status	description
```

Use `keep`, `discard` or `fail`. Leave unmeasured numeric fields empty. A discarded zero-update candidate remains valid negative evidence.
