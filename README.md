# AGFormer

Open-set LiDAR segmentation with joint appearance–geometry attention and a shared class-conditional normalizing flow. The active model, objective and two-stage training entry point live in `train.py`. STU readers, voxelization, class definitions and fixed populations live in `prepare.py`. Historical SERVE results and configuration under `reference/` describe the retired detector. L1 measurements are recorded in results.tsv.

## Inputs and architecture

The existing local `assets/initial.pt` supplies only its verified LitePT backbone. One pass extracts 72-channel decoded features for appearance and 36-channel first-stage local features for geometry. Geometry also receives the original return's offset within its 5 cm voxel. The two streams share XYZI input and encoder weights. Geometry is a learned local descriptor and can contain intensity information.

The joint head interleaves projected appearance and geometry tokens in spatial windows of 16 Morton-ordered returns. Four heads attend to both streams with sensor-frame relative XYZ biases. A final short window uses its actual length. The fused 32-dimensional vector enters four alternating affine coupling layers conditioned on one of 19 class embeddings. Each class log likelihood includes the Gaussian base density and the exact log determinant. Argmax gives the semantic class index. Negative maximum log likelihood is the anomaly score.

## Execution

Use the Linux CUDA environment in `requirements.txt`. On this machine activate `/home/jasongao/Study/CVPR/.venv` and set `STU_ROOT` to `/home/jasongao/Data/STU`. Run from the project root. Epoch budgets are explicit choices. The commands below illustrate usage.

```bash
export STU_ROOT="$HOME/Data/STU"
python train.py assets/runs/joint/model.pt --frozen-epochs 1 --joint-epochs 1 --reference assets/runs/l1-base/screen-v2
python -m serve.predict "$STU_ROOT/val/125/velodyne/000000.bin" frame.scores \
    --checkpoint assets/runs/joint/model.pt --semantic frame.classes --alarms frame.alarms
python -m serve.evaluate assets/runs/joint/dev --checkpoint assets/runs/joint/model.pt --reference assets/runs/l1-base/screen-v2
```

Training uses every mapped in-range return in the 350 fit frames of normal sequence 206 (0–349), with full-scan context. Frames 350–359 form a temporal gap, and frames 360–448 provide normal validation. The 19 class indices follow `STU_NORMAL_SEMANTICS`. Sequence 206 lacks in-range positive examples for index 6 (bicyclist) and 9 (parking). Checkpoints include the per-class counts. Generic inliers and unmapped fine labels do not provide class supervision. The first stage freezes LitePT. The second stage differentiates through the entire encoder while retaining pretrained normalization statistics. The objective is mean true-class negative log likelihood plus semantic cross entropy and, during joint fine-tuning, mean squared deviations of both voxel taps from a frozen copy of the initial encoder. The latter discourages encoder drift. The head can still contract feature scale, and unknown points can receive high likelihood. Training and validation must establish separation empirically.

Held-out normal sequence 201 calibrates a pooled 99th percentile (higher order statistic). Alarms use a strict greater-than comparison. Single-scan outputs preserve original slots: little-endian float32 scores, optional int16 semantic indices and optional one-byte alarms. Empty slots receive 0, -1 and false respectively.

## Evaluation and ablations

Evaluation defaults to the 1,410 Dev-Full scans across 14 sequences. The 192-frame Dev-Fast subset is provisional until pilot rankings are confirmed. The historical `--full` option includes all five reserved sequences and is outside model selection. Ranking uses continuous scores over the official STU point population. AP, AUROC and FPR95 use percent units. The ROC threshold follows the official first retained vertex above 95% recall. Protocol stu206-cohort-v2 evaluates fine semantics on normal STU 206 frames 360–448. The original AGFormer fixes the semantic-error mask. Each model transfers its development 95% OOD recall threshold to this mask, using the same fractional acceptance for tied scores. Results include denominator, fraction, inclusive and weighted recall. Legacy binary results remain valid.

Train `--variant appearance`, `geometry`, `independent`, `concat` and `agformer` with matched settings. Single-modality heads use a 16-dimensional density. Independent sums two 16-dimensional conditional log densities. Concat and AGFormer use the same 32-dimensional joint density architecture. Supply `--concat-result path/to/result.json` to AGFormer evaluation to compute the AP difference in percentage points on the same validation population.

## Autoresearch

The autonomous experiment loop is specified in [program.md](program.md). Start with a fixed five-minute training screen, compare candidates against the baseline's fixed semantic-error cohort, and record keep/discard/crash decisions in `results.tsv`. Each screen writes its checkpoint, point arrays and result record under its run directory. L2 uses a 30-minute training budget. L3 uses matched epoch budgets and multiple seeds. New checkpoints record their model source commit. Evaluate historical candidates with the source revision that produced them.

The baseline used /home/jasongao/Study/Anomaly/.venv before that path disappeared. Subsequent trials use /home/jasongao/Study/CVPR/.venv with the versions in requirements.txt, including PyTorch 2.12.0+cu130 and torchvision 0.27.0+cu130. The first cached training frame and first Dev-Fast baseline score array matched elementwise across environments.
