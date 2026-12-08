# A fixed physical level and a learned zero-sum template utility

The learned contrast checkpoint from the [component study](response-components.md) has a simpler representation. Let $b_m$ be the original physical response for each of the four ordered candidates, $D=\tfrac14\sum_m b_m$, and $P=I-\tfrac14\mathbf 1\mathbf 1^\top$. If $u_m$ is a learned scalar utility, the actual response is $s=D\mathbf 1+Pu$. Its four outputs have three variable degrees of freedom for any particular center. The context receives the inherited four weights $\alpha$. The two scalar set inputs to the historical readout have the real-valued forms $D+\alpha^\top Pu$ and $D$. The candidate sets, context, physical level, readout, spatial aggregation and low-FPR calibration retain their historical roles.

## Which parameters remain?

For base hidden activation $h_m$, seven measured relations $f_m$, three conditions $c_m$ and 17 physical inputs $x_m$, the scalar utility can be written

$$
u_m = w^\top\big[h_m\odot\exp(\tanh(f_m M))\big] + (c_m^\top B)x_m + k.
$$

The hidden activation comes from the fixed center query, retrieved key and absolute distance. The seven relations measure class-profile agreement at the center and its neighborhood, physical-profile agreement at both locations, their two cross-modal products, and transformed distance. The conditions are one, standardized absolute distance and query–key cosine similarity. Both $c_{m,0}$ and $x_{m,0}$ equal one, so $B_{00}$ and the additive bias $k$ cannot change $Pu$.

| Trainable quantity | Coefficients |
| --- | ---: |
| Modulation of the 64 hidden units by the seven observed relations | 448 |
| Hidden response projection | 64 |
| Varying conditional physical coefficients | 50 |
| **Total** | **562** |

The previous controlled implementation exposed 688 trainable scalars and stored 232 additional frozen projection coefficients. The intrinsic implementation has one trainable scalar projection, no trained routing row, no mass output, and no fitted confidence coupling. For the measured anchor, 183 fixed values in this block retain the inherited level and route and two frozen rounding constants. Counting the same parts of the two models gives 745 values versus 920. Both models still need the independent historical evidence that sets the physical level and the fixed routing weights. Two dense products preserve the inherited matrix widths with zero padding, so these counts alone do not establish a runtime saving.

To test local independence, differentiate the four centered utilities with respect to all 562 parameters on 4,096 evenly spaced mapped optimizer centers. The analytic Jacobian agrees with a contraction of the deployed PyTorch gradient to relative error $4.27\times10^{-7}$ on 32 centers. After scaling each Jacobian column to unit length, the largest and smallest singular values were 9.5688 and 0.02531. All 562 directions were present even at a relative cutoff of $10^{-4}$. This is local identifiability of the utility outputs on those observations. Statistical precision, relevance to anomaly detection and global parameter identifiability require different evidence.

## Preserving the learned checkpoint

Floating-point centering affects the function near score ties. On 101,073 archived normal centers, directly evaluating $D\mathbf1+(u-\bar u\mathbf1)$ changed 175,440 of 404,292 template responses by at most $7.63\times10^{-6}$. It changed 3,212 clipped verifier terms by at most $5.37\times10^{-7}$. The production operator evaluates the same centered utility in its inherited FP32 coordinates, $b + ((u-b)-\operatorname{mean}(u-b))$. It preserves the two original constant values during this calculation, as frozen numbers. Exact migration therefore still computes the four original physical coordinates inside the operator. Keeping the final scalar $D$ would not replay this addition order.

Migrating the trained seed-206 checkpoint gave **zero differing elements** for all 404,292 template surprises, contextual weights, set weights, semantic logits, both scalar readout inputs, the verifier readout and its clipped term on these cached observations. These comparisons use identical CPU inputs on both paths. The independent [full-scan comparison](seed-confirmation.md) runs the normal model loader from raw scans. The migrated Adam first and second moments are restricted to the surviving coordinates, and the migration retains the minibatch RNG states. Two continued updates and a one-update save/resume pair reproduced all 243 model-state tensors exactly.

The legacy verifier also supports queries with no host probability vector. In that case its public scoring and relation methods use the raw scalar projection and raw routing row, optionally with measured physical evidence. The intrinsic verifier preserves this behavior, sharing the frozen routing row where the fitted rows coincide. Bare, physical-only and complete calls matched elementwise on all 101,073 centers, through both public methods and with the cached full-scan queries and keys. A checkpoint with distinct raw routing coefficients retains those coefficients for these callers. Converting a full model with learned modulation or confidence into a fixed-route model raises an error before changing its state.

## Fresh normal training

The intrinsic model also trained from the physical initialization with the [matched objective, masks, streams and held strata](constrained-training.md). Each draw seed received the exact 20,480 ordered draws of its original contrast fit. All 562 coordinates received a nonzero gradient. Both weight distributions stayed fixed elementwise throughout the measured endpoint comparisons.

| Draw seed | Unique fit centers | Held active centered probability MSE | Held active pair order | Held ordinary pair order | Held wrong-host pair order |
| --- | ---: | ---: | ---: | ---: | ---: |
| 206 | 15,796 | 0.01483833 | 0.462664 | 0.567955 | 0.456829 |
| 207 | 15,820 | 0.01438637 | 0.459368 | 0.566960 | 0.450032 |

Across 80 updates, the largest difference from the old matched training losses was $1.20\times10^{-7}$ at seed 206 and $1.21\times10^{-7}$ at seed 207. A newly optimized model can differ in rounding from an old trained checkpoint migrated at its existing state. Both fresh fits were evaluated on normal data. The fresh seed-206 model also scored **48.30587% AP** on Dev-192 and preserved every alarm and cutoff-tie identity at the three budgets. The seed-207 intrinsic fit has normal diagnostics only. [Matched training and complete detector evaluation](seed-confirmation.md#architecture-migration-from-raw-scans)

## Reproduction

Use fresh output directories. The first command migrates the learned model. The second initializes the same architecture before training.

```bash
r=assets/runs
out="$r/intrinsic-replay"
python train.py train "$out-migrated" --checkpoint "$r/response-contrast/model.pt" --relation-mode intrinsic --steps 0
python train.py train "$out-init" --checkpoint "$r/compatibility-anchored/model.pt" --relation-mode intrinsic --steps 0
for seed in 206 207; do
  python train.py train "$out-$seed" --checkpoint "$out-init/initial.pt" --draw-seed "$seed" --sampling mixed --steps 80
done
python tests/intrinsic_rank.py "$out-migrated/initial.pt" "$out-migrated/rank.json"
python tests/native_parity.py --checkpoint "$out-migrated/initial.pt" --reference contrast --output "$out-migrated-dev"
```
