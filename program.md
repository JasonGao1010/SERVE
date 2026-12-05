# Autonomous LiDAR anomaly research

## Objective and architecture

Develop a unified, learnable pointwise enhancement for open-set LiDAR perception. The frozen semantic host supplies point-aligned native features, logits and a known-class vocabulary. The enhancement returns the original semantic predictions and an anomaly score for each observed return in its original slot.

Learn an appearance representation from native observations and a physical geometry representation from raw metric returns. Interact both with learnable normal templates, estimate normal compatibility, and map it through a learnable pointwise readout. Preserve this information flow. The internal encoders, template construction, interactions, calibration, formulas, capacity, sampling, objectives, optimizer and training duration are research variables in `train.py`. Favor joint end-to-end learning. Inherited operations can initialize a candidate. Replace task-specific rules when controlled experiments demonstrate a useful learned mechanism.

## Immutable environment

Use `prepare.py`, the STU-adapted LitePT and its frozen native head. The enhancement may use XYZ, optional remission, native point features and logits or probabilities, the vocabulary, point mappings and optional sensor metadata. Permitted known labels supply training supervision. Internal host taps, additional detectors, host fine-tuning and cross-host, cross-sensor or cross-dataset experiments are outside this program.

- Anomalies are category outliers. Every eligible known-category return remains normal even when its semantic prediction is wrong. Fit on real normal returns only. Exclude synthetic anomalies, pseudo-OOD, outlier exposure and development labels from parameter, template, fusion and deployment-threshold fitting.
- STU 206 frames 0–349 supply 315 fitting scans and 35 probe scans (frame index modulo ten equals nine). The inherited recipe samples 4,096 eligible returns per frame using seed 206 and the original frame index. Use matched identities, random streams and exposure for paired experiments.
- The frozen host saw the whole of 206. Frames 350–359 are a historical gap and 360–448 an exposed diagnostic block. Independent ID-Wrong FPR and mIoU are unavailable. STU 201 also participated in earlier decoder selection and scene calibration. Use the fixed 32 temporal strata of its 682 normal scans for sampled calibration, the higher 99th percentile, strict exceedance and opposite-half transfer.
- Use all 18,904,679 eligible returns (8,450 anomalies) on the fixed 192 frames from 14 sequences. Keep original scan/slot order, the official 2.5–50 m interval and the five-anomaly scan minimum. The other 1,768 frames, full Val19 and hidden evaluation are reserved. The original detector had historical full-validation exposure and sequence overlap. Dev-192 is a development result.

## Keep or discard

1. Start from the accepted source and matching local checkpoint recorded in the ledger or README. State a falsifiable hypothesis, its control and the measurement that would change the decision.
2. Modify `train.py`. Commit the candidate before formal measurement. Follow the resource limits in `AGENTS.md`. Train only on the permitted normal fit population, monitor the normal probe and keep the parent checkpoint intact.
3. Evaluate through the fixed environment. Use pooled AP as the principal metric, with AUROC, FPR95, recovery and scan-instance coverage at 0.01%, 0.1% and 1% empirical inlier FPR ceilings. Record strict cutoff ties and matched gains/losses. Compare AP and strict recall with the same 1,000 paired sequence draws (seed 206). Report sampled calibration, complementary information use, parameters, exposure, inference time and resource costs.
4. Append the parent and candidate commits, checkpoint identity, hypothesis, changes, population, seeds, settings, metrics, costs and decision rationale to `results.tsv`. Record KEEP, DISCARD or FAIL. A near-tie can favor a demonstrated learning, structural or efficiency advantage. Interpret uncertainty, operating costs and control results together.
5. On KEEP, promote the matching code and weights and update the accepted pointer. On DISCARD or FAIL, restore the accepted implementation and checkpoint together, preserving the candidate commit, outcome and evidence. Use ordinary restore/revert commits. Begin the next experiment from the accepted model.

Keep one active architecture. Git retains past implementations, the ledger retains decisions, and scientific reports retain findings. Run only within the authorized research scope and resource budget.
