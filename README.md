# SERVE

The initial detector is **Native R3**, a pointwise LiDAR anomaly enhancement of frozen STU-adapted LitePT. It encodes the native point appearance and raw local geometry, retrieves four joint normal templates and scores each return using their compatibility and the two marginal supports. Native semantic logits and original point slots pass through unchanged.

| Initial asset | Identity |
| --- | --- |
| Enhancement | `assets/runs/rules/native-r3/model.pt` · SHA-256 `3275fe114dbc0a026f08abc93432f5635da2e9bca73f6a2323413deb3fd4ead0` |
| Frozen host | `assets/host.pt` · extracted from the adapted semantic weights of `64e0d3a97a625627c3d55308f35ef30676e21dfdf8f24becde8c663821d22b41` |
| Source lineage | Native R3 at Git revision `6cfbe34aac42451e3b42b5af60fb4739c86adc63`; accepted extracted source at `c40999f6934e4e10761e2cc9777df808d7e690fe`. |
| Fixed development result | AP 47.6619%, AUROC 98.7561%, FPR95 5.8080%. At 0.01% inlier FPR, 1,889 false alarms, 3,693 anomaly returns and 125 scan-instances. |

## Accepted architecture

The active enhancement is **Native R3 with learned spatial attention**, implemented at candidate revision `1c28ce5` and fitted from the initial Native R3 checkpoint. It learns attention over eight neighboring verifier scores from geometric and semantic agreement cues on normal returns. Its weights are `assets/runs/spatial-attention/model.pt` (SHA-256 `c0944f4cec8e7a5cc4b84d081b25cd26941eca8bb762beb7fb21be52e93169a4`). The paired evaluation is `assets/runs/spatial-attention-dev/result.json`. Dev-192 AP is 47.7020%, AUROC is 98.7705% and FPR95 is 5.8568%. At the 0.01% inlier FPR ceiling it recovered 3,666 anomaly returns across 130 scan-instances at 1,889 false alarms.

## Run

Use the CUDA environment in `requirements.txt`, the frozen host and current enhancement weights above and STU under `~/Data/STU` (override with `STU_ROOT`). From the project root on this machine:

```bash
source ~/Study/CVPR/.venv/bin/activate
python prepare.py
python train.py predict SCAN.bin OUTPUT.scores --native-output OUTPUT.npz
python train.py evaluate assets/runs/evaluation
python train.py train assets/runs/candidate --steps 8192 --seed 206
python train.py evaluate assets/runs/candidate-evaluation \
    --checkpoint assets/runs/candidate/model.pt --parent assets/runs/spatial-attention-dev
```

Use fresh output paths. Prediction reads little-endian float32 XYZI, writes a float32 score per input slot and fills empty slots with zero. The optional NPZ stores observed slot IDs, logits, semantic classes and scores. With point-aligned observations from an existing host, call `load_model().predict(observations)` under `torch.inference_mode()` for independent enhancement inference.

Training continues from accepted normal-only initialization, samples the 315 fit scans, monitors the 35 probe scans and saves the fitted weights and fit summary. Evaluation runs the sampled normal calibration and complete Dev-192, retaining eligible scores for paired comparisons. Large assets stay local.

## Workspace

`train.py` contains the evolving enhancement. `prepare.py` owns the frozen host, point interface, fixed populations and metrics. [program.md](program.md) defines the research contract. [results.tsv](results.tsv) and [docs/](docs/) retain experimental decisions and scientific findings. `data/` contains source manifests, `vendor/` the third-party implementation and official metrics, and `reference/` the original paper result and configuration. Historical commands in reports and the ledger use the source revision recorded with each experiment. The last combined implementation and its original README are available at `6cfbe34`.
