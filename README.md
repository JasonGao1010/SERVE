# SERVE

SERVE assigns an anomaly score to each observed LiDAR return and preserves the frozen semantic host's logits, class prediction and original slot. The active model in `train.py` is `FunctionPreservingATG`. Training, evaluation and prediction use the same appearance, template and geometry model.

The accepted Unified A/T/G field with direct template summaries at `assets/runs/direct-field/model.pt` reached **48.31048% AP**. It retained every alarm point and all 134 / 160 / 219 scan-instance identities of v1.0 at the three fixed budgets, with 72,960 fewer parameters. The original v1.0 benchmark remains at `assets/runs/metric-field/model.pt` (48.31049% AP). The jointly trained field receives native host observations through the same interface. It uses one learned relation representation to condition the marginal, verifier and regional readout. Its normal-only enrollment, migration recipe, measured module contributions and operating-point comparisons are in the [joint training report](docs/joint-training.md).

## Model

The frozen STU-adapted LitePT host provides point-aligned features and logits. Two learned hierarchies summarize appearance and raw-return geometry at the point and in 0.35 m and 1.4 m cells. Each hierarchy updates its own marginal coordinates. Shared attention combines the two streams with two directly learned marginal summary tokens and a pooled joint template token to update the joint retrieval coordinate.

Three banks contain 512 normal references each. The appearance branch uses two learned coordinates from the same native observation and combines their fourth-neighbor radius with semantic ambiguity, then applies range correction, ordered neighborhood pooling and scan normalization. The geometry branch combines the nearest-reference distance with a learned physical-support estimate. Its inherited coordinate uses both native host features and measured returns.

The joint branch retrieves four ordered reference identities. A surrounding-cell query and a range prior provide context for those identities. A shared spatial attention pools eight neighbors' measured counts, horizontal and vertical extent, and perpendicular spread about the fitted surface. The verifier combines the query, key, absolute distance and measured physical agreement for each reference. In the relation-trained model, the center's appearance and neighborhood semantics also interact with each enrolled reference profile. A common pair projection produces a response and a routing logit. Both the context-weighted response and a second set average enter the inherited readout. In v1.0 the second average is uniform. The intrinsic operator centers the four learned utilities and adds their contrasts to a common absolute level. Contextual attention can distinguish template-specific contrasts even though their uniform average is zero. Spatial attention pools neighboring verifier scores. The model adds appearance, geometry and neighborhood evidence and refines each point score using statistics from its connected same-semantic-class surface. [Initial verifier and physical supervision](docs/template-compatibility.md) · [Relation training and evaluation](docs/normal-tail-learning.md)

## Available checkpoint and evidence

Prediction, `load_model()` and `train.py evaluate` default to `assets/runs/direct-field/model.pt`. The official evaluator takes an explicit checkpoint. The 720,657-parameter accepted model used 48 joint updates on 12,288 normal centers and 4,602 registered pairs. It reached 98.78682% AUROC and 5.84029% FPR95 and recovered 3,771 / 5,316 / 7,260 anomaly points at the three false-alarm ceilings.

At source revision `589188a`, the historical zero-update checkpoint reproduced **48.0015% pooled AP**, **98.7898% AUROC** and **5.8106% FPR95** on fixed Dev-192. All 22,825,494 observed point scores and all 91,301,976 ordered joint identities matched the historical implementation. Alarm and cutoff-tie identities matched at all three fixed false-positive budgets. The local evaluation is in `assets/runs/unified-init-dev/result.json`, with the direct comparison in `parity.json` in the same directory. The formal selection parent is recorded separately. [Experiment ledger](results.tsv)

Two seed-206 checkpoints subsequently trained the per-template compatibility path on real normal revisits. Direct supervision reached **48.03099%** AP with 127 scan-instances hit at 1,889 false alarms, compared with 133 for the reference. The physical-anchor fit reached **47.98068%** and hit the same instances as the reference at all three measured ceilings. Both paired AP intervals include zero. To use these research checkpoints, pass `--checkpoint assets/runs/compatibility/model.pt` or `--checkpoint assets/runs/compatibility-anchored/model.pt`. [Measurements and training objectives](docs/template-compatibility.md)

Two matched fits subsequently trained the joint verifier projection, routing and set pooling on normal annotations and corroborated physical patches. On Dev-192, ordinary-only training scored **45.82903%** AP and mixed hard-normal training scored **46.70063%**. The corresponding strict scan-instance counts were 122 and 127, compared with 133 for the physical anchor. The trained checkpoints are available locally at `assets/runs/relation-ordinary/model.pt` and `assets/runs/relation-mixed/model.pt`. [Normal-tail learning, uncertainty and remaining dependencies](docs/normal-tail-learning.md)

The **48.30587% AP** contrast checkpoint is the intrinsic mechanism reference. It learns zero-mean changes to the four responses and keeps both routes fixed. At draw seed 206 it hit all 133 original strict scan-instances plus one more. The paired AP difference from the original deployment was +0.30438 percentage points (95% interval +0.09421 to +0.64031). Two additional minibatch draws confirmed 48.29664% and 48.30348% AP and recovered exactly the same additional strict instance. Fresh normal-only training of the intrinsic operator at draw 206 reached 48.30587% AP. To continue this model in its native centered parameterization, use `assets/runs/intrinsic-migrated/initial.pt`. This export contains the learned weights and optimizer state. The original 48.00149% checkpoint remains the historical performance comparator. [Response mechanisms](docs/response-components.md) · [Training-draw confirmation](docs/seed-confirmation.md) · [Intrinsic operator and migration](docs/intrinsic-response.md)

## Predict a scan

Run from the Git root in the CUDA environment specified by the project requirements. The local environment is `~/Study/CVPR/.venv`. An input scan contains little-endian float32 XYZI records. Supply fresh output names. [Requirements](requirements.txt)

```bash
source ~/Study/CVPR/.venv/bin/activate
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
```

`OUTPUT.scores` contains one float32 value per input slot, including zero for empty slots. The optional NPZ stores the slot count, observed slot IDs, native logits, semantic predictions and observed-point scores. A caller with aligned host observations can use `train.load_model().predict(observations)` under `torch.inference_mode()`. Pass `--checkpoint` to predict with a different unified checkpoint.

## Initialize, train and evaluate

The frozen host is `assets/host.pt`. Historical migration uses the fitted connected-surface source in `assets/appearance-source.pt`. The independent `--objective normal-field --direct-summaries` path enrolls new templates and initializes from normal scans. Its coordinates, reference banks and calibration parameters are part of the initialization. The STU data root defaults to `~/Data/STU` and can be set with `STU_ROOT`. The fixed manifests live in `data/`.

Reproduce the accepted migrated fit in fresh directories and compare it with v1.0.

```bash
run=assets/runs/direct-reproduction
python train.py train "$run" --objective metric --direct-summaries --steps 48 --seed 206
python prepare.py evaluate "${run}-dev" --checkpoint "$run/model.pt" --parent assets/runs/metric-field-dev
```

The earlier `--objective inherited` training recipe estimates the range-conditioned reference prior on the enrollment split of sequence 206. On the optimizer split it alternates four objectives. These predict the source model's retrieved identities from surrounding cells, match geometry distances to measured return-patch differences, contrast mapped normal classes in appearance space, and predict a registered partner's source score on repeated surfaces. Crop-local neighborhoods, normalization and connected regions use full-scan host features. The fit records the source-distance drift on each sampled crop and the actual update count in `fit.json`. The time budget applies to optimizer time.

The default `--objective compatibility` recipe trains the deployed per-template responses against measurements of independently observed, registered normal surfaces. It starts at zero updates, enrolls physical profiles on separate normal frames, and checks the training centers and their eight neighbors against the complete scan. Reproduction commands and transfer limits are in the [compatibility report](docs/template-compatibility.md#reproduction).

The `--objective relation` recipe starts from the trained physical-anchor checkpoint. It uses normal source annotations and corroborated local patches to train template responses, routing and pooling. The matched ordinary-only and hard-normal fits use the same optimizer, loss and update count. [Reproduction and paired results](docs/normal-tail-learning.md) · [Sampling and physical correspondence](docs/tail-cohort.md) · [Reference-specific controls](docs/tail-controls.md)

Set `--relation-mode` to `common`, `contrast`, `routing` or `contrast-routing` to train an individual mechanism in that verifier. These constraints separate a per-point shift shared across templates, a zero-mean change in the four responses, and the two ways their evidence is pooled. The model stores its constraint and frozen anchor projection in the checkpoint. The related normal-only studies compare independent appearance and physical candidate lists and ask what an enrolled template predicts on a corroborating patch. [Training and gradients](docs/constrained-training.md) · [Paired detector and witness results](docs/response-components.md) · [Candidate retrieval](docs/candidate-sources.md)

Use `--relation-mode intrinsic` to migrate the contrast checkpoint or train its centered utility from the physical initialization. The operator has 562 trainable coordinates and preserves the inherited absolute level and contextual routing. A separate normal-observation study measures when a template forecast adds information about a registered patch. [Migration commands](docs/intrinsic-response.md#reproduction) · [Fixed-route permutation experiment](docs/routing-covariance.md) · [Conditional predictive gain](docs/conditional-gain.md)

The official evaluator calibrates on 32 sampled scans from sequence 201 and measures pooled performance on the fixed 192 development scans. The recorded evaluation includes 18,904,679 eligible returns and 8,450 anomaly labels. The remaining validation scans and hidden test are reserved. [Evaluation and selection protocol](program.md)

## Historical comparisons

| Model and state | Source revision | Dev-192 pooled AP | Ledger status |
| --- | --- | ---: | --- |
| V1 complementary support, enrolled | `440a3c8` | 0.7129% | INITIAL |
| V1 complementary support, trained | `440a3c8` | 0.3573% | BASELINE |
| Normal verification, trained | `b2a150e` | 0.1310% | DISCARD |
| Unified A/T/G, zero updates | `589188a` | 48.0015% | INITIAL |

The historical reports describe the earlier models and their scientific comparisons. Their local checkpoints and evaluation records remain under `assets/runs/`. Each ledger row identifies the source revision for its original command. [V1 method](docs/category-support.md) · [Normal verification](docs/normal-verification.md) · [Ledger](results.tsv)

## Template prediction study

The `witness` command compares what center measurements, ordinary spatial pooling and template-specific neighbor selection can predict about a later normal LiDAR scan. The study includes a direct geometric persistence control, a fresh temporal holdout and instructions for reproducing both comparisons. [Method, results and limitations](docs/template-witness.md)

The subsequent study tests what continuous distances, geometry and appearance add at fixed counts on a new normal cohort. It also measures the contributions of five fixed-weight interventions on the deployed detector's Dev-192 anomaly ranking. [Conditional evidence and detector ablations](docs/conditional-evidence.md)
