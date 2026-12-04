# Public frozen host and autonomous A/T/G research

## Host and scientific comparison

The primary host is the authors' 12.7M-parameter nuScenes LitePT-S semantic segmentation checkpoint. The local 152,723,619-byte file matched the release LFS SHA-256 `95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30` at snapshot `a8e76e92efbb2061639f5c683968bc5d248ee002`. The backbone and native 16-class linear head load strictly. The archived SERVE initializer contains a different STU-adapted model. Public and adapted features are stored separately. [Author checkpoint](https://huggingface.co/prs-eth/LitePT/tree/a8e76e92efbb2061639f5c683968bc5d248ee002/nuscenes-semseg-litept-small-v1m1/model), [training configuration](https://github.com/prs-eth/LitePT/blob/main/configs/nuscenes/semseg-litept-small-v1m1.py), [nuScenes reader](https://github.com/prs-eth/LitePT/blob/main/datasets/nuscenes.py).

The native network expects metric coordinates and unit-scale strength. The source reader divides byte-valued nuScenes intensity by 255. On normal STU frame 206/0, the median raw remission is 0.201 and the maximum is 1.623. The adapter clips fractional STU remission to [0,1] for the host, and passes original remission to the physical encoder. Evaluation uses deterministic single-view 5 cm voxelization with the first real return as representative, a fixed serialization order, full-precision operations and inverse projection. The authors' ten-transform test ensemble is a different inference protocol. The native head evaluated before inverse projection on 206/0 agreed in predicted class on every one of 123,181 returns with the same head applied to the lifted 72-channel features.

Normal STU fine labels supervise enhancement templates. They retain their original IDs and have no assumed index correspondence to the 16 public nuScenes labels. Training observes 17 STU fine classes. Native labels and logits pass through unchanged. A new sensor can supply XYZ, observed slot IDs, point-aligned features, optional remission and acquisition metadata. The public-host adapter accepts missing intensity. The STU data adapter declares the documented beam count and leaves unverified ring IDs, beam angles and field of view missing. The network uses the same parameters for every sensor description. The class head, with its fixed native width and vocabulary, belongs to the host adapter.

## Complete baseline and experiment budget

The center and two multiscale neighborhood means of native appearance are adapted with a shared MLP. Neighborhood cells have edge lengths of four and twelve times the median eighth-neighbor spacing estimated on up to 2,048 deterministic scan anchors. The context average excludes the query return. Frozen features can share a voxel or receptive field, so this exclusion does not make context statistically independent of the center.

Separate near/far pooling of learned pointwise relative-XYZ and remission features forms the physical token. The baseline interacts three semantic tokens, a physical token and 17 learned normal templates using joint self-attention and a residual MLP. Queries and template identities both receive updates. Normalized token-to-template distances allow both physical and appearance mismatch to contribute. Minimum joint distance is the pointwise anomaly score. A known-class cross-entropy on negative distances trains the complete enhancement. Baseline compactness is zero, motivated by the earlier adapted-host contrast. A matched fit adds a unit-weight true-class distance penalty. The unguided control excludes templates from the attention block while preserving the learned reference readout and allocated parameter count.

Finite allocation: 32,768 updates and three full development comparisons. One GPU job runs at a time. Normal input cache peak is under 1.9 GB plus one shard; the host E drive had more than 25 GB free before the public campaign and retains a 10 GB reserve. The first comparison uses 12,288 updates for six matched fits. Each assessment scores all eligible Dev-192 returns and calibrates separately on the normal 201 sampled strata. The seed-206 matched sequence resampling has 1,000 draws. MSP, negative log-sum-exp energy and distance to native normal class means use this same public host. Historical R3 AP provides context across different frozen weights.

The host-independent baseline had nonzero gradients on 512 real normal points for the appearance projection, geometry point encoder, attention projection and templates (norms 0.5025, 0.0304, 0.0831 and 0.1690 in the diagnostic). This checks the computational path. Learning and comparative detection require held-out probe and complete development results.

## Complete baseline on fixed Dev-192

| Score | AP (%) | AUROC (%) | FPR95 (%) | Strict hits / instances |
|---|---:|---:|---:|---:|
| joint-206 | 0.345 | 90.417 | 33.279 | 1 / 1 |
| appearance-206 | 0.104 | 73.679 | 79.256 | 0 / 0 |
| geometry-206 | 0.077 | 64.951 | 88.926 | 3 / 3 |
| unguided-206 | 0.583 | 91.840 | 30.985 | 36 / 20 |
| metadata-206 | 1.297 | 94.152 | 20.786 | 148 / 25 |
| compact-206 | 0.630 | 93.631 | 26.571 | 0 / 0 |
| relative | 0.302 | 89.416 | 30.400 | 25 / 16 |
| misaligned | 1.037 | 88.203 | 56.011 | 62 / 15 |
| donor | 0.339 | 88.328 | 45.425 | 2 / 1 |
| native-msp | 0.267 | 83.135 | 40.366 | 34 / 20 |
| native-energy | 0.565 | 93.917 | 20.849 | 12 / 5 |
| feature-distance | 0.064 | 61.144 | 91.543 | 0 / 0 |
| independent | 0.111 | 76.875 | 66.236 | 0 / 0 |

Every row scores 18,904,679 eligible returns, including 8,450 anomalies. The strict ceiling permits 1,889 false alarms across 273 annotated scan-instances. The joint baseline improved on the independent combination by 0.234 AP (95% paired sequence interval 0.15 to 0.33). It scored below unguided by 0.238 AP (interval −0.77 to −0.05). Rolling the physical class pairing improved AP, and exchanging raw patches within the predicted class had little effect. These findings prevent attributing the joint-over-independent difference to useful genuine template guidance. A constant beam-count input increased AP at this seed, but this one-sensor experiment cannot distinguish conditioning on acquisition from a changed bias or optimization trajectory.

The joint probe selected 13 of 17 fitted classes and had effective rank 5.39 in the centered class-distance vector. Geometry-only selected 11, appearance-only 14. On this probe the median joint minimum distance was 0.267 without compactness and 0.00352 with compactness. Absolute support can become sharply concentrated while known-class accuracy remains high. The compact public fit had higher AP than its matched baseline, whereas compactness hurt the adapted-host fit. Their host weights and interaction blocks differ, so the sign change cannot be assigned to host adaptation alone.

## Multiple templates and observed-coordinate prediction

Each of 17 normal categories receives eight learned reference vectors initialized by within-class clustering. The input to clustering is unit-normalized native appearance whitened by a 2%-shrunken pooled within-class covariance. A normal distance to the fitted vectors remains in the anomaly score throughout optimization. Six nearby vectors participate in shared attention with the center semantic descriptor, two contextual descriptors and physical token. Final compatibility sums the native squared distance and two learned angular mismatches. The unguided control retains the same native radius and class compatibility readout but removes reference tokens from shared attention. The raw radius control reads the learned reference positions alone. Both discriminative fits used 4,096 updates, about 1.67 passes.

A separate predictor uses the observed native and neighborhood semantic coordinates and six measured near-shell physical statistics. Outer-shell observations condition semantic location; center and neighborhood semantics and outer-shell observations condition near-shell geometry. The class-labeled Student-t fit uses relative discrimination and absolute conditional negative log likelihood. Its loss includes the class dispersion term. Scores from the different families have different units.

| Score | AP (%) | AUROC (%) | FPR95 (%) | Strict hits / instances |
|---|---:|---:|---:|---:|
| modes-206 | 0.915 | 96.565 | 9.291 | 86 / 13 |
| mode-unguided-206 | 0.848 | 96.225 | 11.107 | 78 / 13 |
| conditional-206 | 0.389 | 87.362 | 60.396 | 0 / 0 |
| joint-206 | 0.345 | 90.417 | 33.279 | 1 / 1 |
| relative | 0.242 | 82.967 | 57.827 | 24 / 17 |
| misaligned | 1.027 | 95.993 | 12.397 | 120 / 18 |
| donor | 0.877 | 96.437 | 9.951 | 79 / 13 |
| native-msp | 0.267 | 83.135 | 40.366 | 34 / 20 |
| native-energy | 0.565 | 93.917 | 20.849 | 12 / 5 |
| context-donor | 0.899 | 96.525 | 9.427 | 85 / 13 |
| native-radius | 0.864 | 95.103 | 14.648 | 93 / 15 |

The multiple-template model recovered 86 returns at the strict ceiling. The raw radius recovered 93, unguided recovered 78, and misaligning physical reference identities recovered 120. The 0.067 AP gain over unguided has a paired interval of 0.01 to 0.21 points. The gain over the radius alone has an interval spanning zero. Template guidance during fitting changes detection, but correct physical identity is not consistently advantageous under the interventions. The conditional model assigned 14 classes on the normal probe and had 96.23% probe accuracy at 4,096 updates; it recovered zero returns at this strict ceiling.

The final allocation repeats the multiple-template fit at seed 207 and tests broader physical information at seed 206 with the same 4,096 updates. Eight measured returns nearest the query on each of two coarser voxel grids join the twelve local returns. Each grid selects the real return nearest the cell center. The encoder sees sensor-frame height, range and remission alongside offsets. The comparison tests this physical input package as a whole.

## Confirmation, operating costs and decision

| Final comparison | AP (%) | AUROC (%) | FPR95 (%) | Strict hits / instances | 201 q99 transferred alarms / hits |
|---|---:|---:|---:|---:|---:|
| modes-wide-206 | 0.906 | 96.610 | 9.217 | 75 / 13 | 207378 / 1342 |
| modes-206 | 0.915 | 96.565 | 9.291 | 86 / 13 | 179749 / 1207 |
| modes-207 | 0.745 | 95.882 | 11.272 | 55 / 12 | 205440 / 1063 |
| metadata-206 | 1.297 | 94.152 | 20.786 | 148 / 25 | 85319 / 1682 |
| relative | 0.416 | 85.706 | 51.453 | 48 / 29 | 149719 / 1098 |
| misaligned | 1.009 | 95.633 | 13.944 | 121 / 17 | 155409 / 1261 |
| donor | 0.867 | 96.278 | 10.966 | 78 / 13 | 208113 / 1310 |
| native-msp | 0.267 | 83.135 | 40.366 | 34 / 20 | 118658 / 755 |
| native-energy | 0.565 | 93.917 | 20.849 | 12 / 5 | 304193 / 2094 |
| context-donor | 0.881 | 96.544 | 9.389 | 71 / 13 | 208482 / 1305 |
| native-radius | 0.878 | 95.183 | 14.250 | 95 / 15 | 126693 / 936 |

Using the same 4,096 updates, broad geometry changed seed-206 AP from 0.915 to 0.906 (paired interval for broad minus local −0.039 to +0.011), while strict recovery fell from 86 to 75. Normal probe accuracy rose from 95.66% to 96.77%. Local seed 207 reached 0.745 AP and 55 strict hits. The genuine broad fit beat its within-class raw-patch donor by about 0.039 AP (interval +0.018 to +0.082), but did not beat its learned native radius at the strict ceiling. Template identity misalignment again increased strict recovery. The experiments show observable sensitivity to real context with little evidence of a practical improvement from correct cross-modal reference identity. In all repeated comparisons the joint, metadata and local multimode controls reproduced every reported statistic exactly.

On the normal probe all 17 baseline template vectors moved from initialization; the minimum Euclidean change was 0.106. Removing the beam-count field from the fitted metadata model changed the winning template for 271 of 8,960 normal returns and shifted the median score by 0.102 in absolute value. Its 1.297 AP was the best single fit, with 148/8,450 strict hits. Its AP difference from native energy was +0.732 points (paired interval +0.035 to +1.892), measured at one seed and one beam count. The metadata result merits a matched-bias control and seed replication before attributing value to sensor knowledge.

modes-206 used a median 0.354 s for the frozen host and 0.655 s for the enhancement, with 1.006 s median end to end. This covers two warmed calls on each of three held-out normal scans (124,741–127,009 returns). Peak allocated CUDA memory was 0.982 GB in the complete parity process. Scoring the every-17th-return subset differed from its full-scan scores by at most 3.1e-06.

modes-wide-206 used a median 0.353 s for the frozen host and 1.006 s for the enhancement, with 1.351 s median end to end. This covers two warmed calls on each of three held-out normal scans (124,741–127,009 returns). Peak allocated CUDA memory was 0.988 GB in the complete parity process. Scoring the every-17th-return subset differed from its full-scan scores by at most 2.1e-06.

The single-scan CLI with missing sensor metadata preserved all 124,741 observed slot IDs, every native logit and every native predicted category on normal scan 206/9. Its score file used all 131,072 native slots.

**Campaign decision.** The budget closed after eleven independent normal fits, 32,768 parameter updates and three complete Dev-192 comparisons. Keep the public host, complete baseline, checkpoints and all controls. Retain local multimode as an independently trainable research reference; the wider input increased latency without an AP improvement. The fixed host has not established a competitive detector. R3’s 49.9835 / 49.8795 AP came from the historical adapted host with different evidence and training dependencies. That gap cannot identify a causal effect of STU adaptation. The best new fit still detected under 2% of anomaly returns at the strict ceiling.

Defer cross-backbone and cross-dataset validation. For a subsequent same-host budget, distinguish rare-but-normal surfaces from unfamiliar object categories at matched scan-instance alarm costs, examine class-conditional tails on normal probes, and test whether a training target sensitive to reference support improves on a frozen native-radius control across seeds. The current data do not establish a capacity ceiling or a sensor-transfer benefit. All 1,768 reserved frames and the hidden test remained outside evaluation.
