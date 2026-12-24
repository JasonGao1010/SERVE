# STU pointwise anomaly segmentation

[Overview](README.md) · [Method](theory.md) · [Archived run](reference/result.json) · [Configuration](config.json)

## Population and thresholds

The final stages fit on 449 normal scans from sequence 206. A separate 682 scans from sequence 201 calibrate the normal score. Validation preserves the original slot order, keeps labeled returns from 2.5 to 50 m inclusive and requires at least five qualifying anomalous returns per scan.

| Population | Scope | Point AP |
| --- | --- | ---: |
| Development | 320 scans drawn from validation | 51.73% |
| Full validation | 1,960 eligible scans, including the development scans | 50.51% |

The [archived validation record](reference/result.json) pools 193,879,969 points. It gives **50.5124% AP, 99.0940% AUROC and 3.5484% FPR95**. The score threshold at 95% recall is 1.97313. The fixed normal cutoff of 3.38604 comes from sequence 201 and uses a strict greater-than comparison. At that cutoff the full readout gives 85.10% recall and 0.512% FPR.

`python prepare.py verify-data` checks all 1,965 pairs against the validation manifest, including the five excluded scans. Recomputing predictions additionally requires the [recorded weights](README.md#inference-and-evaluation). The [source record](https://github.com/JasonGao1010/SERVE/tree/6469daaf7464824283cb52978fb7dea0a1104fac) identifies the original detector extraction.

## Readout comparison

Revised manuscript, Table 2. Each row keeps the appearance, geometry and distance components. Scene terms enter before the spatial median. All values are percentages on the same validation population.

| Scene evidence | AP ↑ | AUROC ↑ | FPR95 ↓ |
| --- | ---: | ---: | ---: |
| None | 46.57 | 99.03 | 4.19 |
| Feature residual (E) | 50.04 | **99.11** | **3.48** |
| Reference support (C) | 50.81 | 99.05 | 4.01 |
| E + C | 50.44 | 99.10 | 3.52 |
| C + local shape (L) | **50.92** | 99.04 | 4.04 |
| SERVE (E + C + L) | 50.51 | 99.09 | 3.55 |

Reference support alone gains 4.24 AP points over distance. The residual gives a lower false-positive rate at 95% recall. Combining the terms trades a small amount of ranking performance for fewer false positives than the reference-only readout.

## Does the neighborhood matter?

Revised manuscript, Table 4, original donor seed. Within each scan, exchange descriptors between different cells while keeping the checkpoint, receiver features, range, retrieved entries and spatial median graph fixed.

| Descriptor assignment | Reference AP ↑ | SERVE AP ↑ | SERVE FPR95 ↓ |
| --- | ---: | ---: | ---: |
| Observed | 50.81 | 50.51 | 3.55 |
| Match class and range band | 45.49 | 43.99 | 4.38 |
| Also match occupied-face counts | 47.34 | 46.75 | 4.27 |

The 6.52-point AP drop measures sensitivity to the paired descriptor at fixed weights. Tighter matching reduces the number of available donors. Moving a physical obstacle would also alter the receiver features and the return geometry.

## A recovered obstacle and a miss

![Two STU road obstacles. SERVE recovers the left obstacle while all points on the right remain below threshold.](assets/miss.png)

*Revised manuscript, Figure 5. Distance alone misses both objects. Context recovers the left obstacle. On the right the entire object stays below the fixed cutoff.*

## Hidden test

The separately reported STU benchmark submission obtained **23.77% AP and 8.37% FPR95**. These are author-reported hidden-test scores. The published local evaluation record above covers validation only.
