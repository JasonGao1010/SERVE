# What changes when a template explanation is learned?

The constrained fits start from the deployed four physical-anchor responses at `ddc61ca`. All four templates, measured distances, neighbor observations, queries and keys are fixed. The normal learning targets the reference-specific likelihood of sharing a category with an independently enrolled observation. This target has no anomaly labels and does not identify the probability that a point is normal.

## Responses and both routing distributions

Let $s^0,e^0$ denote the original four surprises and relative logits, let $s^*,e^*$ be the trainable projection of the same observations, and write $d=s^*-s^0$. The common component is $u=\operatorname{mean}(d)$, while $v=d-u$ has zero sum over the four templates. The deployment readout always receives its original query, one context-weighted sum of the selected responses and one set-weighted sum. The two distributions over the four templates can differ.

| Updated component | Deployed responses | Context and set weights |
| --- | --- | --- |
| Frozen anchor | $s^0$ | Original context weights and uniform set weights |
| Common | $s^0+u$ | Both frozen |
| Contrast | $s^0+v$ | Both frozen |
| Routing | $s^0$ | Both trainable |
| Contrast + routing | $s^0+v$ | Both trainable |
| Full | $s^*$ | Both trainable with the original response coupling |

For trainable constrained routing, the learned log mass is $\ell_m=\tanh r_m+\tanh\gamma\log\sigma((b-s^0_m)/a)$. One distribution combines the two inherited context softmaxes with $e^*+\ell$. The set distribution uses $\operatorname{softmax}(\ell)$. Both use the fixed physical-anchor response inside the log-sigmoid. This prevents a common change in surprise from indirectly changing the relative weights. The unconstrained comparator retains $s^*$ inside the log-sigmoid. Its supervised route mixture directly uses the context distribution. The set distribution shares the parameters for log mass and has no independent label target.

The frozen projection stores 232 coefficients. It reuses the original unmodulated activations and physical observations inside the same verifier. Retrieval, the latent pair encoder, calibration and final readout remain fixed. Old full checkpoints require no additional state. For seed 206, of the 688 nominal scalar coefficients exposed to Adam, 564 had a nonzero measured gradient in common, 564 in contrast, 572 in routing and 688 in contrast + routing. These are numerical counts. Softmax biases and a common bias in a centered response are unidentifiable up to numerical reduction error.

On all 22,504 held centers, common and contrast preserved both routing vectors elementwise. Routing preserved all four responses elementwise. The largest common-mode residual in contrast and contrast + routing was $2.87\times10^{-6}$. The largest contrast residual in common was $5.73\times10^{-6}$ after FP32 addition to different base responses. The contrast + routing fit had RMS changes of 1.546 in centered surprise, 0.1459 in the context weights and 0.00525 in the set weights.

## What counts as a training target?

The source class supplies per-template BCE and routed class-mixture NLL only if its *raw* enrollment count is positive. Independently, a verified, supported peer class supplies the earlier class-times-physical agreement loss. A verified peer with either endpoint's class unavailable also supplies physical supervision. For each candidate, the measured peer physical agreement $g_m$ is the fractional BCE target for $\sigma(\operatorname{logit}p_m-(s_m-s_m^0)/a)$, where $p_m$ is the source physical agreement. The physical route loss is $-\log\sum_m\alpha_m g_m$, equivalent up to a common normalization constant to a Gaussian-mixture NLL in the standardized physical coordinates. In the case of an unavailable source class and available peer class, the independently measured peer class still contributes. Missing peer geometry supplies no physical target. A focused gradient test exercises the source-unavailable, peer-unavailable and unverified cases separately. Deployment uses no true source or peer class.

The original mixed sampler draws mapped source centers. It supplies the same centers to every new arm. All 58,764 mapped fit centers had enrolled source classes. Thirteen had verified peers whose class was unavailable. At seed 206, 20,480 draws covered 15,796 unique centers, with nine fallback physical observations. Consequently this fit does not empirically test the effect of the missing-source mask on optimization. The held cohort contains 244 mapped source returns from an unregistered class. These remain available for physical diagnostics and group counts. Semantic losses use a supported-source denominator. For example, 2,492 of 2,493 mapped originally active centers contributed to the active semantic scores below.

## Fixed fits and normal outcomes

The four fits shared 80 updates of 256 mapped centers, mixed sampling, Adam at 0.001, global gradient clip 5, and one CPU thread. Four additional fits at each of draw seeds 207 and 208 used the same source scans and held labels. These replications measure minibatch variability. They do not provide independent evidence across scenes. CPU optimization at seed 206 took 0.22–0.23 s per constrained fit; the complete call including archive load and four validation passes took 1.58–1.91 s.

| Seed 206 model | Active centered probability MSE | Active class NLL | Wrong-host class NLL | Active pair order | Ordinary pair order | Wrong-host pair order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.02105 | 0.52735 | 1.18956 | 0.43480 | 0.52349 | 0.45888 |
| Common | 0.01548 | 0.52735 | 1.18956 | 0.43480 | 0.52349 | 0.45888 |
| Contrast | 0.01484 | 0.52735 | 1.18956 | 0.46266 | 0.56796 | 0.45683 |
| Routing | 0.02105 | 0.50811 | 1.24164 | 0.43480 | 0.52349 | 0.45888 |
| Contrast + routing | 0.01452 | 0.50824 | 1.24911 | 0.45748 | 0.56348 | 0.46023 |
| Full, updated availability | 0.01142 | 0.51014 | 1.25501 | 0.43410 | 0.52955 | 0.44383 |

The post-fit order check compares each pair's surprises against the two enrolled probabilities of the *observed* class. A lower surprise should accompany the higher probability. Unequal target pairs enter the denominator and tied predictions get half credit. The active, ordinary and wrong-host strata contributed 14,952, 59,706 and 18,930 pairs respectively. The rates use the existing inverse-inclusion or ordinary population weights. These six comparisons per center are dependent. Their precision should not be interpreted as if each were an independent trial.

A common shift can change sigmoid slopes and reduce centered probability MSE even when candidate order is fixed. The contrast-only fit improved the order on ordinary and initially active points. In that same active stratum, accuracy remained below one half. The full fit had the smallest probability MSE without improving ordering in the active stratum. At seeds 206/207/208, active contrast-only MSE spanned 0.01439–0.01484 and contrast + routing spanned 0.01410–0.01452. The latter's wrong-host class NLL spanned 1.2491–1.2565 against 1.1896 frozen.

The production CPU-only full comparison used exactly the updated availability rule. A replay of the historical `72bdd9e` training under its original four-thread implementation reproduced all 240 historical state tensors exactly. Its 20,480 actual ordered draws matched all five new seed-206 fits. The updated matched full fit differs from that archived model in five trainable tensors, with maximum absolute difference 0.003431 across coefficients. The historical AP belongs to the archived fit. The updated full control was evaluated on normal observations only.

## Reproduction

Run in the project Python environment from the repository root with a fresh output prefix. These commands use the full-scan normal cohort from the [previous study](normal-tail-learning.md). A checkpoint stores its response mode and the frozen projection in its model state. Prediction uses the same standard model loader as evaluation.

```bash
r=assets/runs
prefix="$r/replay-response"
anchor="$r/compatibility-anchored/model.pt"
for mode in common contrast routing contrast-routing; do
  python train.py train "$prefix-$mode-init" --objective relation --steps 0 \
    --checkpoint "$anchor" --relation-mode "$mode"
  for draw in 206 207 208; do
    python train.py train "$prefix-$mode-$draw" --objective relation --steps 80 \
      --checkpoint "$prefix-$mode-init/initial.pt" --sampling mixed --draw-seed "$draw"
  done
done
python train.py train "$prefix-full" --objective relation --relation-mode full \
  --checkpoint "$r/relation-init/initial.pt" --steps 80 --sampling mixed --draw-seed 206
```

Measured artifacts are `assets/runs/response-{mode}/model.pt` and `fit.json`; auxiliary fits append `-207` or `-208`. `response-full/pair-order.json` records the post-fit comparison including the historical full model. The [paired deployment report](response-components.md) evaluates the designated four constrained checkpoints.
