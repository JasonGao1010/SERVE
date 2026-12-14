# ATGFormer experiments

## What is inherited at zero updates?

**Keep the initializer.** The [deployed model at eb7fb31](https://github.com/JasonGao1010/SERVE/blob/eb7fb31/train.py) reads a 3,438,051-byte checkpoint plus the frozen STU-adapted host. The conversion copies 47 sensor tensors, checks all host weights, reverses joint whitening to recover the paired rows and sets the learned query weights. The initial network has 139,986 parameters including 1,890 for spatial relations. The extension outputs start at zero. The reference fitting code, inactive objectives, training examples and previous anomaly scores are absent from inference.

The raw path revoxelized both views, ran the encoder, computed all support queries, evaluated the two new directional forecasts and used the expected order statistics. Neither a stored reference vector nor an alternate detector supplied any point's score. The original prediction files were read only by the comparator. Detailed results are in `assets/runs/atg/parity.json`.

| Comparison against the recovered detector | Population | Differences |
| --- | ---: | ---: |
| Exported float32 bit patterns in native order | 257,556,480 slots, 1,965 scans | 0 |
| Scores on actual returns | 233,568,926 returns | 0 |
| Alerts above 3.386042833328247 | 2,782,873 alerts before the evaluation mask | 0 |
| Raw and calibrated measurements on Dev-192 | 22,825,494 actual returns | 0 |
| Four ordered joint reference IDs per Dev return | 91,301,976 IDs | 0 |
| Change in opposite-set log mass before learning | Both directions on every Dev return | 0 |

All point scores being identical implies identical threshold ties and the [same pooled validation result](serve.md#full-validation-replay), including 50.512385% AP. This establishes numerical inheritance. A performance gain requires a comparison after learning. The 2,782,873 pre-mask alerts above are distinct from true and false positives on eligible labeled returns.

The audit took 4,187.7 s in the loop and peaked at 1.84 GB of allocated GPU memory. This includes comparisons, writing the additive control and caching 192 scans. The 3,598.7 s reference pass performed less work. The ratio of wall times cannot measure the cost of the learned attention alone.

### Independent submission comparison

The original exporter checked the historical model digest `64e0d3a9…` and recorded nine significant digits per float32 score. We verified the original ZIP and acquisition manifest against the retained checksums. On the middle scan of every one of the 51 test sequences, the converted model matched **all 6,684,672 exported bit patterns**, including 6,189,454 actual returns. The comparison loop took 127.5 s. The local record in `assets/runs/atg/submission.json` contains the selected file names and discrepancy counts. These 51 scans are a sample of the original submission. No hidden labels or performance measures were queried, and no fitted candidate used these scans.

### Spatial arithmetic

The probability-weighted median and maximum matched exhaustive averaging over all 256 neighbor masks on an arithmetic fixture to maximum absolute error 4.45×10⁻¹⁶. At the two deterministic initial masks, appearance, interaction and final scores agreed exactly with the stored measurements on all 125,458 actual points in 125/000003. The full raw-path comparison above followed. Only the real runs count as detection evidence.
