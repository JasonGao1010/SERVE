# What activates the inherited template verifier?

The inherited verifier maps four retrieved template identities, their ordered distances, local physical statistics and surrounding semantic observations to a calibrated score in [0,1]. The frozen Dev-192 ablation measured a 4.71 percentage point AP loss when that entire score was removed. The following experiments change individual inputs and internal states only on normal scans. They measure which states affect the score before spatial pooling and region readout. [Dev-192 ablation](conditional-evidence.md#fixed-detector-results)

## Normal observations and controls

We ran the frozen connected-surface model on both scans of the existing 4,362 registered normal surface pairs from five parts of drive 206. Each return retains its original slot, measured four log distances, retrieved keys, verifier response and calibrated term. The calibrated term was exactly zero on all 4,362 source returns and all 4,362 revisits. Measured changes of the uncalibrated response can therefore be substantial on these surfaces while scarcely affecting the deployed term.

After observing this saturation we examined all returns on the same ten full target scans. The term was active on 3,148 of 1,249,828 measured returns and **2,332 of 1,209,840 eligible annotated normal returns (0.193%)**. The fixed 4,096-query normal sample per scan included 78 active returns among 40,960. We retained all 2,332 active normal cases and the fixed normal sample, including their 78 overlapping cases. The ordinary sample supports estimates on eligible returns across these ten frames. The active-case analysis conditions on a positive original score.

We replayed the frozen verifier on CPU. The active/inactive decision matched the deployment path on every captured query. Raw response and calibrated term differed from the full-scan GPU path by at most 0.00000358 and 0.00000138, respectively. For interventions we retained each query's own physical variables, range and all four original distances. Donors came from a different 70-frame temporal segment with the same native semantic prediction and 5 m range bin. At each of the four ranks, donor and recipient log distances had to differ by at most 0.25 of that rank's original verifier input scale. Each donor was used once per comparison. In the full-scan analysis all donors came from the fixed probability sample. Nearest eligible matches were chosen by maximum standardized rank distance from up to 32 candidates, breaking ties by row order. Different donor requirements produce different matched subsets.

- **Keys.** Replace all four identity embeddings by those of a naturally retrieved donor set with a different first identity. Recompute responses and weights with the recipient's context and actual distances. This breaks the native pairing of identity and distance within the observed distance-matching tolerance.
- **Semantic neighborhood.** Match the first identity as well. Replace only the two scales of surrounding semantic and occupancy statistics, retaining the recipient's four identities. Recompute the full verifier, or change only how this context influences the template responses and weights, or only its direct query input to the final readout.
- **Aggregation.** Preserve every template response and replace only the four pooling weights by matched donor weights in distance-rank order. To test the distinction between the two scalar readout inputs, copy the ordinary response mean into the weighted input or copy the weighted response into the ordinary input. Both copies preserve their common component.

## Fixed-weight observations

| Intervention | Matched ordinary sample | Calibrated term newly positive / lost | Eligible originally active cases | Mean absolute calibrated change on those cases |
| --- | ---: | ---: | ---: | ---: |
| Substitute matched keys, fixed distances | 33,189 | 713 / 25 | 1,125 | 0.33764 |
| Substitute semantic neighborhood throughout verifier | 18,633 | 32 / 15 | 379 | 0.36739 |
| Substitute semantic neighborhood in template relations only | 18,633 | 43 / 14 | 379 | 0.36445 |
| Substitute semantic neighborhood in direct query only | 18,633 | 13 / 3 | 379 | 0.21454 |
| Substitute matched pooling weights, keep responses | 18,633 | 24 / 1 | 379 | 0.17476 |
| Replace weighted response by ordinary mean | 40,960 | 79 / 5 | 2,332 | 0.16488 |
| Replace ordinary mean by weighted response | 40,960 | 4 / 2 | 2,332 | 0.01978 |

Changing keys activated 713 previously inactive normal returns at identical **recipient** distances. Changing only the semantic route into template relations deactivated 361 of the 379 matched active cases, versus 106 when only the direct query changed. Thus the inherited network reacts to how surrounding semantics interact with particular candidate responses. Substituting the four weights while leaving the candidate responses fixed also produced a measurable change. On the full active normal tail, replacing the weighted input caused about eight times as much average score movement as replacing the plain mean. Both inputs share much of their signal. These substitutions establish sensitivity to the distinction between the inputs, and do not quantify the total contribution of either input in isolation.

We also measured the direction of the inherited readout **before assigning a training target to its four responses**. Hold the query and normalized weights fixed, increase each of the four responses by the same infinitesimal amount, and differentiate the actual raw surprise and calibrated term. Raw surprise increased on all 40,960 ordinary returns (median derivative +0.26356) and on all 2,332 active normal cases (+0.32352). Each of the four separate partial derivatives was positive on 40,682/40,960 and 2,173/2,332, respectively. Of the active cases, 2,076 lay strictly between the calibration bounds. The calibrated term increased on every one of these 2,076 cases; its derivative with respect to raw surprise ranged from +0.32281 to +0.51968. The remaining 256 cases were saturated at one. These local derivatives orient the inherited joint response toward greater surprise. A normal agreement target for the sigmoid of a response therefore requires a negative sign if the original signed response still enters this readout. Neither the fitted network nor this sample establishes global monotonicity for every possible template, query and direction.

The paired surface check provides another observable. After substituting keys on 2,110 matched source returns, mean absolute error against the unaltered response on the corresponding second scan increased from 0.14616 to 0.35477 in units of the verifier's fitted width (1.77310). The increase occurred in all five temporal segments. For 268 pairs matched on first identity as well, substituting only the semantic route into the template relations increased revisit error by 0.09051. The target is the response of the same frozen model on a physically corresponding scan. It tests repeatability; raw response has no independently measured correct numerical value.

These findings give a reason to preserve the ordered keys, context-to-template relation, weighted response and plain mean in the initial unified readout. A geometry-only training population drawn from stable matched surfaces can have very little exposure to the verifier's active decision range. The tail cases supply evidence of how the native term behaves on ordinary scene structures. They were selected on its original score, and substitutions mix states from different surfaces. No component-specific anomaly AP or causally isolated anomaly benefit follows from these normal interventions.

## Reproduction

Run the following from the Git root in the project environment, using fresh output paths. The collector reads only the normal fit and probe roles. The compare commands replay fixed parameters on CPU.

```bash
out=assets/runs/verifier-reproduction
witness=assets/runs/template-witness/confirmation.npz
python tests/verifier_mechanisms.py collect "$witness" "$out/confirmation.npz"
python tests/verifier_mechanisms.py collect "$witness" "$out/probe-tail.npz" --normal-tail
python tests/verifier_mechanisms.py compare "$out/confirmation.npz" "$out/confirmation.json"
python tests/verifier_mechanisms.py compare "$out/probe-tail.npz" "$out/probe-tail.json"
```
