"""SERVE detector and normal-only fitting from the retained model."""

import argparse
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from torch_scatter import segment_csr
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from vendor.litept.model import LitePT
import prepare as p
from prepare import FIT_FRAMES, INITIAL, QUERIES, SEED, voxelize, file_sha256, to_device, GRID_SIZE, ANGULAR_NEIGHBORS

HYPOTHESIS_CHUNK = 1024

MIN_RETURN_SCALE = .001

LOG_RETURN_PEAK = math.log(2 / (math.pi * math.sqrt(3) * MIN_RETURN_SCALE))

def exclude_region(neighbors, radius):
    """Exclude a Chebyshev angular-cell radius before context gathering.

    This uses fixed angular offsets only, never target range or labels. The
    original target cell is already absent. With the current radius-1/3 stencil,
    radii 1 and 2 are identical; radius 3 leaves no context and the existing
    zero-evidence fallback applies. Cell-local encodings cannot carry removed
    measurements into retained tokens.
    """
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError("exclusion radius must be a nonnegative integer")
    if neighbors.ndim != 2 or neighbors.shape[1] != len(ANGULAR_NEIGHBORS):
        raise ValueError("region exclusion requires the original angular stencil")
    removed = neighbors.new_tensor([max(abs(dy), abs(dx)) <= radius
                                    for dy, dx in ANGULAR_NEIGHBORS], dtype=torch.bool)
    return neighbors.masked_fill(removed[None], len(neighbors))

def network(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, outputs))

def relative_geometry(depth, neighbors):
    """Describe target-excluded cells in the existing 16-slot angular stencil.

    u/v are horizontal/vertical cell offsets divided by the outer radius (3).
    Equal cell weights define mean log range, its variance, direction means and
    covariance, and direction-depth cross moments. No target measurement, label,
    point offset or return count enters these descriptors. Population moments
    remain defined for one neighbor; empty neighborhoods and masked slots are
    exactly zero. The last row is the existing fallback token, also zero.

    Keys use [u,v,delta_depth]. Values append [depth_variance, count/16, mean_u,
    mean_v, cov_uu, cov_uv, cov_vv, cov_u_depth, cov_v_depth]. Query-constant
    summaries only enter values because a shared key shift cancels in softmax.
    """
    if depth.ndim != 1 or neighbors.ndim != 2 or neighbors.shape[1] != len(ANGULAR_NEIGHBORS):
        raise ValueError("relative geometry requires cell depths and the 16 target-excluded neighbor slots")
    present = neighbors < len(depth)
    count = present.sum(-1, keepdim=True)
    weight = present.to(depth.dtype)/count.clamp_min(1)
    direction = depth.new_tensor([(dx/3, dy/3) for dy, dx in ANGULAR_NEIGHBORS])
    neighbor_depth = F.pad(depth, (0, 1))[neighbors]
    mean_depth = (neighbor_depth*weight).sum(-1, keepdim=True)
    delta_depth = torch.where(present, neighbor_depth-mean_depth, 0.)
    mean_direction = (direction[None]*weight[..., None]).sum(1)
    centered = direction[None]-mean_direction[:, None]
    u, v = centered.unbind(-1)
    summary = torch.stack(((delta_depth.square()*weight).sum(-1), count.squeeze(-1).to(depth.dtype)/16,
        mean_direction[:, 0], mean_direction[:, 1], (u.square()*weight).sum(-1),
        (u*v*weight).sum(-1), (v.square()*weight).sum(-1),
        (u*delta_depth*weight).sum(-1), (v*delta_depth*weight).sum(-1)), -1)
    edges = torch.cat((direction.expand(len(neighbors), -1, -1), delta_depth[..., None]), -1)
    values = torch.cat((edges, summary[:, None].expand(-1, len(ANGULAR_NEIGHBORS), -1)), -1)
    edges = torch.where(present[..., None], edges, 0.)
    values = torch.where(present[..., None], values, 0.)
    return F.pad(edges, (0, 0, 0, 1)), F.pad(values, (0, 0, 0, 1))

def neighbor_quantile_base(depth, neighbors):
    """Three equal-cell log-range anchors from the target-excluded neighbors.

    Linear 25/50/75% quantiles use h=(n-1)*p on sorted valid cell means. They
    remain at their actual neighborhood quantile positions: no centering,
    learned-weight adjustment or reordering of downstream mixture components.
    Empty contexts retain the original log(20) fallback. Clear sorted padding
    before interpolation so empty/single-cell backward passes never see inf-inf.
    """
    if depth.ndim != 1 or neighbors.ndim != 2 or neighbors.shape[1] != len(ANGULAR_NEIGHBORS):
        raise ValueError("neighbor quantiles require cell depths and the 16 target-excluded slots")
    present = neighbors < len(depth)
    count = present.sum(-1, keepdim=True)
    values = F.pad(depth, (0, 1))[neighbors]
    ordered = values.masked_fill(~present, torch.inf).sort(-1).values
    occupied = torch.arange(len(ANGULAR_NEIGHBORS), device=depth.device)[None] < count
    ordered = torch.where(occupied, ordered, 0.)
    position = (count-1).clamp_min(0).to(depth.dtype)*depth.new_tensor([.25, .5, .75])
    lower, upper = position.floor().long(), position.ceil().long()
    fraction = position-lower.to(depth.dtype)
    low, high = ordered.gather(1, lower), ordered.gather(1, upper)
    anchors = low+fraction*(high-low)
    return torch.where(count > 0, anchors, torch.full_like(anchors, math.log(20)))

class SemanticHypotheses(nn.Module):
    """Nineteen normal explanations, each predicting a held-out return surface."""

    def __init__(self, components=3, target_available=False, geometry_features="original",
                 mixture_location="shared", exclusion_radius=0, class_conditioned=True):
        super().__init__()
        if components not in (1, 3):
            raise ValueError("the paper specifies one or three predictive components")
        if (isinstance(exclusion_radius, bool) or not isinstance(exclusion_radius, int)
                or exclusion_radius < 0 or (target_available and exclusion_radius)):
            raise ValueError("region exclusion requires a nonnegative integer and target-excluded prediction")
        self.class_conditioned = class_conditioned
        self.exclusion_radius = exclusion_radius
        if geometry_features not in ("original", "relative") or (target_available and geometry_features == "relative"):
            raise ValueError("geometry_features must be original or target-excluded relative")
        if (mixture_location not in ("shared", "neighbor_quantiles")
                or (mixture_location == "neighbor_quantiles" and (components != 3 or target_available))):
            raise ValueError("mixture_location requires shared or target-excluded three-component neighbor_quantiles")
        self.components, self.target_available = components, target_available
        self.geometry_features = geometry_features
        self.mixture_location = mixture_location
        self.encoder = network(7, 32, 32)
        self.pool = nn.Linear(64, 48)
        self.position = nn.Linear(3, 48)
        self.queries = nn.Parameter(torch.randn(19, 48) * .1)
        # Appearance retains its class vectors; unconditional geometry gets one
        # independent trainable query, never a predicted class or target label.
        if not class_conditioned:
            self.shared_query = nn.Parameter(self.queries.detach().mean(0, keepdim=True))
        self.empty = nn.Parameter(torch.zeros(48))
        self.layers = nn.ModuleList(nn.ModuleDict(dict(
            attention=nn.MultiheadAttention(48, 3, batch_first=True),
            norm=nn.LayerNorm(48), feedforward=network(48, 96, 48), final_norm=nn.LayerNorm(48),
        )) for _ in range(2))
        self.belief = nn.Linear(48, 1)
        # Varying mixture size must not advance the common-module random stream.
        with torch.random.fork_rng(devices=[]):
            self.surface = nn.Linear(48, components * 8)
            nn.init.normal_(self.surface.weight, std=.001)
            nn.init.zeros_(self.surface.bias)
            with torch.no_grad():
                # Equal-weight modes start at different spreads; the one-mode control uses the middle scale.
                scales = self.surface.bias.new_tensor((.04, .08, .16) if components == 3 else (.08,))
                self.surface.bias.reshape(components, 8)[:, 6] = torch.expm1(scales - MIN_RETURN_SCALE).log()
        if geometry_features == "relative":
            # New residuals start at the exact inherited predictor and must not
            # change the old parameters or the caller's random stream.
            with torch.random.fork_rng(devices=[]):
                self.relative = nn.ModuleList(nn.ModuleDict(dict(
                    key=nn.Linear(3, 48, bias=False), value=nn.Linear(12, 48, bias=False)))
                    for _ in self.layers)
                for parameter in self.relative.parameters():
                    nn.init.zeros_(parameter)

    def encode(self, observation):
        features = self.encoder(observation["features"])
        ordered = features[observation["order"]]
        pointer = observation["pointer"]
        pooled = torch.cat((segment_csr(ordered, pointer, reduce="mean"),
                            segment_csr(ordered, pointer, reduce="max")), -1)
        tokens = self.pool(pooled) + self.position(observation["position"])
        depth = segment_csr(observation["log_distance"][observation["order"]], pointer, reduce="mean")
        return tokens, depth

    def project_context(self, tokens):
        # Project each independent cell once, rather than once per neighboring query.
        context = torch.cat((tokens, self.empty[None]))
        return [F.linear(context, layer["attention"].in_proj_weight[48:],
                         layer["attention"].in_proj_bias[48:]).chunk(2, -1)
                for layer in self.layers]

    def propose(self, observation, encoded, groups, projected=None):
        tokens, depth = encoded
        neighbors = observation["neighbors"][groups]
        if self.mixture_location == "neighbor_quantiles" and self.target_available:
            raise ValueError("neighbor quantiles require target exclusion")
        relative = None
        if self.geometry_features == "relative":
            if self.target_available:
                raise ValueError("relative geometry requires target exclusion")
            relative = relative_geometry(depth, neighbors)
        if self.target_available:
            neighbors = torch.cat((neighbors, groups[:, None]), 1)
        present = neighbors < len(tokens)
        # An explicit empty token keeps completely isolated cells numerically valid.
        neighbors = F.pad(neighbors, (0, 1), value=len(tokens))
        mask = torch.cat((present, ~present.any(1, keepdim=True)), 1)
        projected = self.project_context(tokens) if projected is None else projected
        # The very same prototypes classify observed points and generate normal geometry.
        prototypes = F.normalize(self.queries if self.class_conditioned else self.shared_query, dim=-1) * math.sqrt(48)
        count = len(prototypes)
        state = prototypes[None] + self.position(observation["position"][groups])[:, None]
        for index, (layer, (keys, values)) in enumerate(zip(self.layers, projected)):
            attention = layer["attention"]
            query = F.linear(state, attention.in_proj_weight[:48], attention.in_proj_bias[:48])
            query = query.reshape(len(groups), count, 3, 16).transpose(1, 2)
            key, value = keys[neighbors], values[neighbors]
            if relative is not None:
                key = key + self.relative[index]["key"](relative[0])
                value = value + self.relative[index]["value"](relative[1])
            key = key.reshape(len(groups), -1, 3, 16).transpose(1, 2)
            value = value.reshape(len(groups), -1, 3, 16).transpose(1, 2)
            update = F.scaled_dot_product_attention(query, key, value, attn_mask=mask[:, None, None])
            update = attention.out_proj(update.transpose(1, 2).reshape(len(groups), count, 48))
            state = layer["norm"](state + update)
            state = layer["final_norm"](state + layer["feedforward"](state))
        if self.mixture_location == "shared":
            base = (F.pad(depth, (0, 1))[neighbors[:, :-1]] * present).sum(1) / present.sum(1).clamp_min(1)
            base = torch.where(present.any(1), base, torch.full_like(base, math.log(20)))[:, None, None]
        else:
            base = neighbor_quantile_base(depth, neighbors[:, :-1])[:, None, :]
        raw = self.surface(state).reshape(-1, count, self.components, 8)
        # Unbounded, normalized quadratic coefficients can represent the steep
        # angular range changes of distant ground without a hand-set slope limit.
        result = dict(mean=base + raw[..., 0],
                    slope=raw[..., 1:6], scale=MIN_RETURN_SCALE + F.softplus(raw[..., 6]),
                    weight=raw[..., 7].log_softmax(-1), belief=self.belief(state).squeeze(-1),
                    supported=present.any(1))
        if not self.class_conditioned:
            # Broadcast one normalized density. This is not a mixture of fitted
            # class densities; the single query and density are trained directly.
            result = {k: v if k == "supported" else v.expand(-1, 19, *v.shape[2:])
                      for k, v in result.items()}
        return result

    def forward(self, observation, indices):
        if self.exclusion_radius:
            observation = dict(observation, neighbors=exclude_region(observation["neighbors"], self.exclusion_radius))
        encoded = self.encode(observation)
        if not len(indices):
            zero = encoded[0].sum() * 0
            return dict(log_prob=zero.expand(0, 19, self.components), log_compatibility=zero.expand(0, 19, self.components),
                        weight=zero.expand(0, 19, self.components), belief=zero.expand(0, 19),
                        supported=observation["group"].new_empty(0, dtype=torch.bool),
                        group=observation["group"][indices], scale=zero.expand(0, 19, self.components),
                        mean=zero.expand(0, 19, self.components))
        projected = self.project_context(encoded[0])
        groups, inverse = observation["group"][indices].unique(sorted=True, return_inverse=True)
        parts = [self.propose(observation, encoded, part, projected) for part in groups.split(HYPOTHESIS_CHUNK)]
        fields = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
        selected = {key: value[inverse] for key, value in fields.items()}
        mean = selected["mean"] + (selected["slope"] * observation["offset"][indices, None, None]).sum(-1)
        standardized = (observation["log_distance"][indices, None, None] - mean) / selected["scale"]
        log_compatibility = -2 * torch.log1p(standardized.square() / 3)
        # This proper density is defined on log distance, with respect to d(log r).
        log_prob = return_log_probability(observation["log_distance"][indices, None, None], mean, selected["scale"])
        return dict(log_prob=log_prob, weight=selected["weight"], belief=selected["belief"],
                    log_compatibility=log_compatibility,
                    supported=selected["supported"], group=observation["group"][indices],
                    scale=selected["scale"], mean=mean)

def return_log_probability(value, mean, scale):
    """Student-t(3) log density with respect to log range, same FP32 formula."""
    standardized = (value-mean)/scale
    return -math.log(math.pi*math.sqrt(3)/2)-scale.log()-2*torch.log1p(standardized.square()/3)

def geometry_energy(prediction):
    """Normalized density support; retain the scale penalty in every mixture mode.

    The common bound is the peak of a minimum-scale Student-t. Its additive
    log constant cannot change class competition and keeps both supports <= 1.
    """
    energy = LOG_RETURN_PEAK - torch.logsumexp(prediction["weight"] + prediction["log_prob"], -1)
    return torch.where(prediction["supported"][:, None], energy.clamp_min(0), 0.)

def allowed_loss(logits, allowed, *, label_smoothing=0., target_confidence=None):
    """Class-set balanced supervision, optionally with finite confidence.

    Smoothing mixes allowed-set NLL with uniform cross entropy over the known
    classes. The alternative floor stops classification pressure once the
    allowed set has the declared softmax mass; it is not a calibrated probability.
    The losses are (1-epsilon)*NLL_set + epsilon*CE_uniform, or
    max(NLL_set + log(q), 0), with zero gradient at the floor boundary.
    Neither option introduces anomaly labels. Defaults preserve native loss.
    """
    if not 0 <= label_smoothing < 1 or (target_confidence is not None and not 0 < target_confidence < 1):
        raise ValueError('Invalid normal classification confidence setting')
    if label_smoothing and target_confidence is not None:
        raise ValueError('Choose one finite-confidence objective')
    valid = allowed.any(1)
    if not bool(valid.any()):
        return logits.sum() * 0
    admitted = allowed[valid]
    log_probability = logits[valid].log_softmax(-1)
    nll = -torch.logsumexp(log_probability.masked_fill(~admitted, -torch.inf), -1)
    if label_smoothing:
        nll = (1-label_smoothing)*nll-label_smoothing*log_probability.mean(-1)
    elif target_confidence is not None:
        threshold = -math.log(target_confidence)
        nll = torch.where(nll>threshold,nll-threshold,torch.zeros_like(nll))
    bits = (admitted.long() * (2 ** torch.arange(admitted.shape[1], device=logits.device))).sum(1)
    _, group, counts = bits.unique(return_inverse=True, return_counts=True)
    return (nll / counts[group]).sum() / len(counts)

def hypothesis_loss(prediction, allowed):
    """Proper pointwise conditional density, including ambiguous normal label sets."""
    valid = allowed.any(1) & prediction["supported"]
    if not bool(valid.any()):
        zero = prediction["log_prob"].sum() * 0 + prediction["belief"].sum() * 0
        return zero, zero
    admitted = allowed[valid]
    # Normalize the latent class prior inside the observed label set. Two returns
    # carrying the same coarse label may still belong to different fine classes.
    prior = prediction["belief"][valid].masked_fill(~admitted, -torch.inf).log_softmax(-1)
    probability = prediction["log_prob"][valid] + prediction["weight"][valid] + prior[..., None]
    nll = -torch.logsumexp(probability.flatten(1), -1)
    return nll.mean(), allowed_loss(prediction["belief"][valid], admitted)

@torch.no_grad()
def observation_diagnostics(prediction, observation, indices, allowed, appearance=None, *, surface_bin=None):
    """Additive held-out diagnostics; coarse labels never become fine-class truth.

    Optional query-aligned surface strata are reporting labels only; they never
    enter the predictor. -1/0/1 denote unknown/interior/boundary proxies.
    """
    device = allowed.device
    count = allowed.sum(-1)
    if surface_bin is not None:
        surface_bin = torch.as_tensor(surface_bin, device=device)
        if (surface_bin.shape != count.shape
                or surface_bin.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            raise ValueError("surface_bin requires query-aligned integer values in {-1,0,1}")
        surface_bin = surface_bin.long()
        if bool(((surface_bin < -1) | (surface_bin > 1)).any()):
            raise ValueError("surface_bin requires query-aligned integer values in {-1,0,1}")
        surface_bin = surface_bin+1  # unknown, interior proxy, boundary proxy
    valid = (count == 1)
    classes = allowed.long().argmax(-1)
    result = dict(query_count=torch.bincount(classes[valid], minlength=19))
    # A frozen-appearance prediction probe need not rerun the backbone just to
    # report unrelated appearance responsibilities. Predictive populations and
    # formulas are identical whether these optional appearance fields are used.
    if appearance is not None:
        result.update(appearance_mode_mass=torch.zeros(19, 4, device=device, dtype=torch.float64),
                      appearance_mode_entropy_sum=torch.zeros(19, device=device, dtype=torch.float64))
        responsibilities = appearance[valid, classes[valid]].double()
        result["appearance_mode_mass"].index_add_(0, classes[valid], responsibilities)
        result["appearance_mode_entropy_sum"].index_add_(0, classes[valid],
            -(responsibilities * responsibilities.clamp_min(1e-300).log()).sum(-1))
    for key in ("prediction_count", "nll_sum", "coverage90_count", "width90_m_sum", "interval_score90_m_sum",
                "abs_median_error_m_sum", "finite_interval_count", "geometry_mode_entropy_sum",
                "mean_pair_separation_sum"):
        result[key] = torch.zeros(19, device=device, dtype=torch.float64)
    components = 3 if prediction is None else prediction["weight"].shape[-1]
    result["geometry_mode_mass"] = torch.zeros(19, components, device=device, dtype=torch.float64)
    result["geometry_prior_mass"] = torch.zeros(19, components, device=device, dtype=torch.float64)
    result["geometry_scale_sum"] = torch.zeros(19, components, device=device, dtype=torch.float64)
    for key in ("prediction_count", "nll_sum", "coverage90_count", "width90_m_sum", "interval_score90_m_sum",
                "abs_median_error_m_sum", "finite_interval_count"):
        result["range_" + key] = torch.zeros(4, device=device, dtype=torch.float64)
        if surface_bin is not None:
            result["surface_" + key] = torch.zeros(3, device=device, dtype=torch.float64)
    result.update(coarse_query_count=0, coarse_nll_sum=0., unsupported_query_count=0)
    if prediction is None:
        return {key: value.cpu().numpy() if torch.is_tensor(value) else value for key, value in result.items()}
    supported = prediction["supported"]
    result["unsupported_query_count"] = int(((count > 0) & ~supported).sum())
    coarse = (count > 1) & supported
    if bool(coarse.any()):
        prior = prediction["belief"][coarse].double().masked_fill(~allowed[coarse], -torch.inf).log_softmax(-1)
        lp = prediction["weight"][coarse].double() + prediction["log_prob"][coarse].double() + prior[..., None]
        result["coarse_query_count"] = int(coarse.sum())
        result["coarse_nll_sum"] = float(-torch.logsumexp(lp.flatten(1), -1).sum())
    valid &= supported
    c = classes[valid]
    if len(c):
        mean = prediction["mean"][valid, c].double()
        scale = prediction["scale"][valid, c].double()
        weights = prediction["weight"][valid, c].double().softmax(-1)
        posterior = (prediction["weight"][valid, c].double() + prediction["log_prob"][valid, c].double()).softmax(-1)
        value = observation["log_distance"][indices][valid].double()

        def cdf(z):
            u = (z[..., None] - mean[:, None]) / (scale[:, None] * math.sqrt(3))
            return ((.5 + (u.atan() + u / (1 + u.square())) / math.pi) * weights[:, None]).sum(-1)

        # Exact t3 component quantiles bracket every corresponding mixture quantile.
        probabilities = value.new_tensor([.05, .5, .95])
        component = mean[:, None] + scale[:, None] * value.new_tensor([-2.3533634348018233, 0., 2.3533634348018233])[None, :, None]
        left, right = component.amin(-1), component.amax(-1)
        for _ in range(40):
            middle = (left + right) * .5
            below = cdf(middle) < probabilities
            left, right = torch.where(below, middle, left), torch.where(below, right, middle)
        quantiles = ((left + right) * .5).exp()
        finite = torch.isfinite(quantiles).all(-1)
        pit = cdf(value[:, None]).squeeze(-1)
        quantities = dict(prediction_count=torch.ones_like(value),
            nll_sum=-torch.logsumexp(prediction["weight"][valid, c].double() + prediction["log_prob"][valid, c].double(), -1),
            coverage90_count=((pit >= .05) & (pit <= .95)).double(),
            geometry_mode_entropy_sum=-(posterior * posterior.clamp_min(1e-300).log()).sum(-1),
            mean_pair_separation_sum=torch.triu((mean[:, :, None] - mean[:, None, :]).abs(), diagonal=1).sum((1, 2)),
            finite_interval_count=finite.double())
        for key, values in quantities.items():
            result[key].index_add_(0, c, values)
        result["geometry_mode_mass"].index_add_(0, c, posterior)
        result["geometry_prior_mass"].index_add_(0, c, weights)
        result["geometry_scale_sum"].index_add_(0, c, scale)
        result["width90_m_sum"].index_add_(0, c[finite], quantiles[finite, 2] - quantiles[finite, 0])
        result["abs_median_error_m_sum"].index_add_(0, c[finite], (quantiles[finite, 1] - value[finite].exp()).abs())
        # Proper central 90% interval score in metres: width plus 2/alpha times
        # the amount missed below/above the interval. Reuse the exact quantiles
        # and finite-interval population already used for width and median error.
        actual_range = value[finite].exp()
        lower, upper = quantiles[finite, 0], quantiles[finite, 2]
        interval_score = upper-lower+20*(lower-actual_range).clamp_min(0)+20*(actual_range-upper).clamp_min(0)
        result["interval_score90_m_sum"].index_add_(0, c[finite], interval_score)
        # Match interval boundaries in the recorded log-range precision.
        edges = observation["log_distance"].new_tensor(np.log([2.5, 10., 20., 35., 50.])).double()
        bins = torch.bucketize(value, edges[1:-1], right=True)
        in_range = (value >= edges[0]) & (value <= edges[-1])
        for key in ("prediction_count", "nll_sum", "coverage90_count", "finite_interval_count"):
            result["range_" + key].index_add_(0, bins[in_range], quantities[key][in_range])
        bounded = in_range & finite
        result["range_width90_m_sum"].index_add_(0, bins[bounded], quantiles[bounded, 2] - quantiles[bounded, 0])
        result["range_abs_median_error_m_sum"].index_add_(0, bins[bounded], (quantiles[bounded, 1] - value[bounded].exp()).abs())
        result["range_interval_score90_m_sum"].index_add_(0, bins[bounded], interval_score[in_range[finite]])
        if surface_bin is not None:
            surface = surface_bin[valid]
            for key in ("prediction_count", "nll_sum", "coverage90_count", "finite_interval_count"):
                result["surface_" + key].index_add_(0, surface, quantities[key])
            result["surface_width90_m_sum"].index_add_(0, surface[finite], upper-lower)
            result["surface_abs_median_error_m_sum"].index_add_(0, surface[finite],
                (quantiles[finite, 1]-actual_range).abs())
            result["surface_interval_score90_m_sum"].index_add_(0, surface[finite], interval_score)
    return {key: value.cpu().numpy() if torch.is_tensor(value) else value for key, value in result.items()}

WEIGHTS_REVISION = "a8e76e92efbb2061639f5c683968bc5d248ee002"

WEIGHTS_SHA256 = "95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30"

NORMAL_VERSION = "SERVE-3"

NORMAL_ARCHITECTURE = "multimode48_return_verification"

NORMAL_SCORE_VERSION = "joint_density_logtail"

NORMAL_VARIANTS = ("joint", "semantic", "separate", "standard", "cssr", "target_available",
                   "single_component", "no_nll", "no_compactness", "unconditional")

NORMAL_READOUTS = ("joint", "appearance", "geometry", "common_density", "independent_minima", "energy", "softmax")

NORMAL_LOSS_WEIGHTS = dict(classification=1., semantic=.5, normal=.05, geometry=.2, context=.2)

CALIBRATION_PROBABILITIES = np.r_[np.linspace(0., .9, 33), 1 - np.geomspace(.1, 1e-4, 97)[1:]]

CALIBRATION_LEVELS = -np.log1p(-CALIBRATION_PROBABILITIES)

def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden, eps=1e-5),
                         nn.GELU(), nn.Linear(hidden, outputs))

class NormalHypothesis(nn.Module):
    """One class evidence jointly supports normal semantics and unknown detection."""

    def __init__(self, variant="joint", *, geometry_features="original", mixture_location="shared", exclusion_radius=0):
        super().__init__()
        if variant not in NORMAL_VARIANTS:
            raise ValueError(f"unknown normal perception variant: {variant}")
        if geometry_features not in ("original", "relative"):
            raise ValueError("unknown geometry feature representation")
        if mixture_location not in ("shared", "neighbor_quantiles"):
            raise ValueError("unknown mixture location representation")
        self.variant = variant
        self.geometry_features = geometry_features
        self.mixture_location = mixture_location
        self.exclusion_radius = exclusion_radius
        self.mode = "normal_hypothesis"
        self.backbone = LitePT(shuffle_orders=True, fp32_attention=True)
        self._backbone_frozen = False
        self._backbone_trainable_modules = None
        self._backbone_eval_mode = False
        self.detail = mlp(7, 32, 32)
        self.embedding = mlp(104, 96, 48)
        self.appearance_modes = nn.Parameter(torch.randn(19, 4, 48) * .05)
        # Optional heads must not change common initialization or the training RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed() + 104729) % (2 ** 63))
            self.hypotheses = SemanticHypotheses(components=1 if variant == "single_component" else 3,
                                               target_available=variant == "target_available",
                                               class_conditioned=variant != "unconditional",
                                               geometry_features=geometry_features,
                                               mixture_location=mixture_location, exclusion_radius=exclusion_radius)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed() + 130363) % (2 ** 63))
            if variant == "standard":
                self.classifier = nn.Linear(48, 19)
            if variant == "cssr":
                self.autoencoders = nn.ModuleList(nn.Sequential(nn.Linear(48, 12), nn.Tanh(),
                                                                nn.Linear(12, 48)) for _ in range(19))
                self.register_buffer("cssr_mean", torch.zeros(19, 48, dtype=torch.float64))
                self.register_buffer("cssr_gram", torch.zeros(19, 48, 48, dtype=torch.float64))
                self.register_buffer("cssr_location", torch.zeros(3, dtype=torch.float64))
                self.register_buffer("cssr_scale", torch.zeros(3, dtype=torch.float64))
                self.register_buffer("cssr_fitted", torch.tensor(False))
        self.register_buffer("calibration", torch.zeros(len(CALIBRATION_PROBABILITIES)))
        self.register_buffer("calibrated", torch.tensor(False))

    def train(self, mode=True):
        super().train(mode)
        backbone_training = mode and not self._backbone_frozen and not self._backbone_eval_mode
        self.backbone.train(backbone_training)
        # Pooling stages keep their own order setting; evaluation must fix all of them.
        for module in self.backbone.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = backbone_training
        return self

    def configure_backbone(self, *, frozen=True, trainable_modules=None, eval_mode=False):
        """Select backbone gradients independently of its stochastic execution mode.

        ``None`` preserves the original all-frozen/all-trainable behavior. A
        nonempty sequence of backbone-relative module paths (e.g. ``("dec",)``
        or ``("enc.enc4", "dec")``) requires ``frozen=False`` and enables only
        those parameters. ``eval_mode=True`` keeps every backbone module in
        evaluation mode across parent train/eval switches: BN running buffers,
        DropPath and serialization order stay fixed while selected parameters,
        including BN affine terms, can receive gradients. These execution
        settings do not alter the checkpoint parameter/buffer schema.
        """
        selected = []
        if trainable_modules is not None:
            if (frozen or not isinstance(trainable_modules, (tuple, list)) or not trainable_modules
                    or any(not isinstance(name, str) or not name for name in trainable_modules)
                    or len(set(trainable_modules)) != len(trainable_modules)):
                raise ValueError("trainable_modules requires frozen=False and distinct nonempty backbone module paths")
            for name in trainable_modules:
                try:
                    module = self.backbone.get_submodule(name)
                except AttributeError as error:
                    raise ValueError("unknown backbone module: " + name) from error
                if not any(True for _ in module.parameters()):
                    raise ValueError("trainable backbone module has no parameters: " + name)
                selected.append(module)
        # Validate the whole request before changing gradients or execution state.
        self._backbone_frozen = bool(frozen)
        self._backbone_trainable_modules = None if trainable_modules is None else tuple(trainable_modules)
        self._backbone_eval_mode = bool(eval_mode)
        self.backbone.requires_grad_(not frozen and trainable_modules is None)
        for module in selected:
            module.requires_grad_(True)
        # An optimizer may already hold a newly frozen parameter from a previous
        # phase; a stale gradient must not allow another update or weight decay.
        for parameter in self.backbone.parameters():
            if not parameter.requires_grad:
                parameter.grad = None
        return self.train(self.training)

    @staticmethod
    def validate_checkpoint(saved, *, require_calibrated=False, require_fitted=False):
        config = saved.get("config", {})
        if (saved.get("version") != NORMAL_VERSION
                or config.get("architecture") != NORMAL_ARCHITECTURE
                or config.get("score_version") != NORMAL_SCORE_VERSION
                or config.get("variant") not in NORMAL_VARIANTS
                or config.get("geometry_features", "original") not in ("original", "relative")
                or config.get("mixture_location", "shared") not in ("shared", "neighbor_quantiles")):
            raise ValueError("incompatible normal model: initialize this method from the official nuScenes backbone")
        state = saved.get("model", {})
        radius = config.get("exclusion_radius", 0)
        if (isinstance(radius, bool) or not isinstance(radius, int) or radius < 0
                or (config.get("variant") == "target_available" and radius)):
            raise ValueError("incompatible target exclusion radius")
        if state.get("calibration", torch.empty(0)).shape != (len(CALIBRATION_PROBABILITIES),):
            raise ValueError("incompatible normal reference shape")
        if require_calibrated and not bool(state.get("calibrated", False)):
            raise ValueError("normal reference calibration is required for anomaly inference")
        if require_fitted and config.get("variant") == "cssr" and not bool(state.get("cssr_fitted", False)):
            raise ValueError("CSSR normal activation statistics must be fitted before unknown inference")

    def load_pretrained(self, path):
        path = Path(path)
        digest = file_sha256(path)
        if digest != WEIGHTS_SHA256:
            raise ValueError("checkpoint differs from the pinned official nuScenes LitePT-S weights")
        saved = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        state = {k.removeprefix("module.backbone."): v for k, v in saved.items()
                 if k.startswith("module.backbone.")}
        ignored = sorted(k for k in saved if not k.startswith("module.backbone."))
        if ignored != ["module.seg_head.bias", "module.seg_head.weight"]:
            raise ValueError(f"unexpected pretrained parameters: {ignored}")
        self.backbone.load_state_dict(state, strict=True)
        return dict(sha256=digest, revision=WEIGHTS_REVISION, loaded=sorted(state),
                    removed=ignored, trainable=sum(p.numel() for p in self.backbone.parameters()))

    def loss_weights(self):
        weights = dict(NORMAL_LOSS_WEIGHTS)
        if self.variant in ("semantic", "standard", "cssr"):
            weights.update(geometry=0., context=0.)
        if self.variant in ("standard", "cssr", "no_compactness"):
            weights["normal"] = 0.
        if self.variant == "standard":
            weights["semantic"] = 0.
        if self.variant == "no_nll":
            weights["geometry"] = 0.
        return weights

    def backbone_features(self, sample):
        """Lift voxel features to every original return using the unchanged mapping."""
        point = self.backbone(dict(coord=sample["voxel_xyzi"][:, :3], feat=sample["voxel_xyzi"],
            grid_coord=sample["grid"], grid_size=GRID_SIZE,
            offset=torch.tensor([len(sample["grid"])], device=sample["xyzi"].device)))
        return point.feat[sample["inverse"]]

    def appearance_features(self, sample, backbone_features):
        """Apply the trainable appearance head to this scan's aligned backbone features."""
        xyzi = sample["xyzi"]
        detail = self.detail(torch.cat((xyzi[:, :3] / 50, xyzi[:, 3:4], sample["offset"]), -1))
        return self.embedding(torch.cat((backbone_features, detail), -1))

    def features(self, sample):
        return self.appearance_features(sample, self.backbone_features(sample))

    def reconstruction_error(self, features):
        return torch.stack([(features - autoencoder(features)).abs().sum(-1)
                            for autoencoder in self.autoencoders], -1)

    def prototype_distances(self, features):
        """Mean squared feature distance to each of the original 19×4 centers."""
        centers = F.normalize(self.hypotheses.queries[:, None] + self.appearance_modes, dim=-1) * (48 ** .5)
        centers = centers.flatten(0, 1)
        distance = (features.square().sum(-1, keepdim=True) + centers.square().sum(-1)[None]
                    - 2 * features @ centers.T).clamp_min(0) / 48
        return distance.reshape(-1, 19, 4)

    def feature_energy(self, features, *, modes=False, mode_indices=None):
        if self.variant == "standard":
            return -self.classifier(features)
        if self.variant == "cssr":
            return .1 * self.reconstruction_error(features)
        # Several equally scaled appearance modes preserve normal intra-class diversity.
        costs = -self.prototype_distances(features) / .2
        energy = -(torch.logsumexp(costs, -1) - np.log(4.))
        if modes:
            selected = costs if mode_indices is None else costs[mode_indices]
            return energy, selected.softmax(-1)
        return energy

    def semantic(self, sample, *, modes=False):
        if modes and self.variant in ("standard", "cssr"):
            raise ValueError("appearance mode responsibilities require the multimodal appearance head")
        return self.feature_energy(self.features(sample), modes=modes,
                                   mode_indices=sample["queries"] if modes else None)

    def components(self, sample, indices=None, *, semantic_energy=None, features=None, require_reference=True):
        if self.variant == "cssr" and features is None:
            features = self.features(sample)
            semantic_energy = self.feature_energy(features)
        semantic_energy = self.semantic(sample) if semantic_energy is None else semantic_energy
        if indices is None:
            indices = torch.arange(len(sample["xyzi"]), device=semantic_energy.device)
        semantic_energy = semantic_energy[indices]
        prediction = (None if self.variant in ("semantic", "standard", "cssr")
                      else self.hypotheses(sample["observation"], indices))
        geometry = torch.zeros_like(semantic_energy) if prediction is None else geometry_energy(prediction)
        energy = semantic_energy + geometry
        raw_score = energy.amin(-1)
        if self.variant == "standard":
            raw_score = -torch.logsumexp(-energy, -1)
        if self.variant == "cssr":
            if not bool(self.cssr_fitted) and require_reference:
                raise ValueError("CSSR normal activation statistics must be fitted before unknown inference")
            raw_score = (self.cssr_score(features[indices], energy / .1)
                         if bool(self.cssr_fitted) else None)
        return dict(logits=-energy, semantic_energy=semantic_energy, geometry_energy=geometry,
                    energy=energy, raw_score=raw_score, prediction=prediction)

    def loss(self, sample, *, features=None, compactness_weight=None,
             label_smoothing=0., target_confidence=None, gate_support=False):
        weights = self.loss_weights()
        if (label_smoothing or target_confidence is not None or gate_support) and self.variant != 'semantic':
            raise ValueError('Finite-confidence objectives require the semantic appearance variant')
        if gate_support and target_confidence is None:
            raise ValueError('Support gating requires a target confidence')
        classification_options = dict(label_smoothing=label_smoothing,target_confidence=target_confidence)
        if compactness_weight is not None:
            # The fixed-feature appearance probe varies only the coefficient of
            # the existing normal-support term; the term and default stay intact.
            if self.variant != "semantic":
                raise ValueError("compactness weight overrides require the semantic appearance variant")
            if (isinstance(compactness_weight, bool) or not isinstance(compactness_weight, (int, float))
                    or not np.isfinite(compactness_weight) or compactness_weight < 0):
                raise ValueError("compactness weight must be a finite nonnegative number")
            weights["normal"] = compactness_weight
        indices, allowed = sample["queries"], sample["allowed"]
        if features is None and self.variant == "cssr":
            features = self.features(sample)
        if self.variant in ("standard", "cssr"):
            semantic_energy = self.feature_energy(features) if features is not None else self.semantic(sample)
        elif self.training:
            semantic_energy = self.feature_energy(features) if features is not None else self.semantic(sample)
        else:
            semantic_energy, appearance = (self.semantic(sample, modes=True) if features is None else
                self.feature_energy(features, modes=True, mode_indices=indices))
        parts = self.components(sample, indices if self.training else None, semantic_energy=semantic_energy,
                                features=features, require_reference=False)
        if self.training:
            logits, prediction = parts["logits"], parts["prediction"]
        else:
            # Development measures the exact full-point classifier used at inference.
            self.development_prediction = parts["logits"].argmax(-1).detach()
            self.development_semantic_prediction = semantic_energy.argmin(-1).detach()
            self.development_raw_score = (parts["raw_score"].detach() if parts["raw_score"] is not None else None)
            logits = parts["logits"][indices]
            prediction = ({key: value[indices] for key, value in parts["prediction"].items()}
                          if parts["prediction"] is not None else None)
            self.development_diagnostics = ({} if self.variant in ("standard", "cssr") else observation_diagnostics(
                prediction, sample["observation"], indices, allowed[indices], appearance))
        # The control removes observation costs from supervised class competition.
        # Shared class parameters and predictive losses remain; inference uses E.
        if self.variant in ("semantic", "separate", "standard", "cssr"):
            logits = -semantic_energy[indices]
        classification = (allowed_loss(-semantic_energy, allowed, **classification_options) if self.variant == "standard"
                          else allowed_loss(logits, allowed[indices], **classification_options))
        semantic = classification if self.variant == "standard" else allowed_loss(-semantic_energy, allowed, **classification_options)
        valid = allowed[indices].any(1)
        if self.variant not in ("standard", "cssr") and bool(valid.any()):
            admitted = allowed[indices][valid]
            support = (-semantic_energy[indices][valid]).masked_fill(~admitted, -torch.inf)
            normal_rows = -torch.logsumexp(support, -1) + admitted.sum(-1).float().log()
            if gate_support:
                log_probability = (-semantic_energy[indices][valid]).log_softmax(-1)
                nll = -torch.logsumexp(log_probability.masked_fill(~admitted,-torch.inf),-1)
                # Preserve the native all-valid-query denominator after gating.
                normal_rows = normal_rows*(nll.detach()>-math.log(target_confidence))
            normal = normal_rows.mean()
        else:
            normal = semantic_energy.sum() * 0
        geometry, context = (hypothesis_loss(prediction, allowed[indices]) if prediction is not None
                             else (semantic_energy.sum() * 0, semantic_energy.sum() * 0))
        terms = dict(classification=classification, semantic=semantic, normal=normal, geometry=geometry, context=context)
        loss = sum(weights[key] * value for key, value in terms.items())
        details = {key: value.detach() for key, value in terms.items()}
        details.update(supervised=allowed.any(1).sum().detach(), queries=len(indices),
                       supported=prediction["supported"].sum().detach() if prediction is not None else 0)
        return loss, details

    def cssr_support(self, features, errors):
        """First- and second-order activation support use the predicted class."""
        values = features.double().abs()
        classes = errors.argmin(-1)
        relative = -errors.double().amin(-1) / (values.sum(-1).square() + 1e-8)
        first = (values * self.cssr_mean[classes]).sum(-1)
        # Evaluate b^T G_c b by class to avoid an N x D x D temporary.
        second = torch.zeros_like(first)
        for category in classes.unique():
            selected = classes == category
            group = values[selected]
            second[selected] = ((group @ self.cssr_gram[category]) * group).sum(-1)
        return torch.stack((relative, first, second), -1)

    def cssr_score(self, features, errors):
        return -((self.cssr_support(features, errors) - self.cssr_location)
                 / (self.cssr_scale + 1e-8)).sum(-1).to(features.dtype)

    @torch.no_grad()
    def fit_cssr_reference(self, unaugmented, augmented, device):
        """Fit the paper's two normal-training references with bounded memory."""
        if self.variant != "cssr":
            raise ValueError("activation references only apply to the CSSR-style control")
        self.eval()
        count = torch.zeros(19, dtype=torch.float64, device=device)
        sums = torch.zeros_like(self.cssr_mean)
        grams = torch.zeros_like(self.cssr_gram)
        frames = 0
        for sample in unaugmented:
            sample = to_device(sample, device)
            features = self.features(sample)[sample["allowed"].any(1)]
            classes = self.reconstruction_error(features).argmin(-1)
            values = features.double().abs()
            count += torch.bincount(classes, minlength=19)
            sums.index_add_(0, classes, values)
            for category in classes.unique():
                group = values[classes == category]
                grams[category] += group.T @ group
            frames += 1
        if not bool(count.sum()):
            raise ValueError("CSSR statistics require nonempty normal training points")
        mean = sums / count.clamp_min(1)[:, None]
        self.cssr_mean.copy_(mean / (mean.sum(0) + 1e-8))
        self.cssr_gram.copy_(grams / count.clamp_min(1)[:, None, None])
        # Parallel Welford updates avoid cancellation in the activation variances.
        total, augmented_frames = 0, 0
        location = torch.zeros_like(self.cssr_location)
        squared = torch.zeros_like(location)
        for sample in augmented:
            sample = to_device(sample, device)
            features = self.features(sample)[sample["allowed"].any(1)]
            support = self.cssr_support(features, self.reconstruction_error(features))
            size = len(support)
            if size:
                current = support.mean(0)
                delta = current - location
                squared += (support - current).square().sum(0) + delta.square() * total * size / (total + size)
                location += delta * size / (total + size)
                total += size
            augmented_frames += 1
        if not total or not bool(torch.isfinite(location).all() & torch.isfinite(squared).all()):
            raise ValueError("CSSR standardization requires finite augmented normal training points")
        self.cssr_location.copy_(location)
        self.cssr_scale.copy_((squared / total).clamp_min(0).sqrt())
        self.cssr_fitted.fill_(True)
        return dict(unaugmented_frames=frames, augmented_frames=augmented_frames,
                    unaugmented_points=int(count.sum()), augmented_points=total,
                    predicted_class_points=count.long().cpu().tolist(),
                    population="reliably labeled normal source and target training returns; all returns remain encoder inputs",
                    location=location.cpu().tolist(), scale=self.cssr_scale.cpu().tolist())

    def calibrate_score(self, raw_score):
        if not bool(self.calibrated):
            raise ValueError("normal reference calibration must be fitted before anomaly inference")
        knots = self.calibration.to(raw_score)
        if not bool(torch.isfinite(knots).all()) or bool((knots[1:] < knots[:-1]).any()):
            raise ValueError("normal reference must be finite and nondecreasing")
        levels = raw_score.new_tensor(CALIBRATION_LEVELS)
        # Merge tied quantiles using the right empirical tail level. No epsilon-width
        # intervals: those can magnify a constant reference into infinite scores.
        knots, counts = torch.unique_consecutive(knots, return_counts=True)
        levels = levels[counts.cumsum(0) - 1]
        if len(knots) == 1:
            return levels[0] + (raw_score - knots[0]) / knots[0].abs().clamp_min(1)
        indices = torch.searchsorted(knots, raw_score.contiguous()).clamp(1, len(knots) - 1)
        fraction = (raw_score - knots[indices - 1]) / (knots[indices] - knots[indices - 1])
        # A shared monotone transform retains the joint ranking and extrapolates tails.
        return levels[indices - 1] + fraction * (levels[indices] - levels[indices - 1])

    def _readout(self, parts, readout):
        if readout not in NORMAL_READOUTS:
            raise ValueError(f"unknown inference readout: {readout}")
        energy = parts["energy"]
        raw_score = parts["raw_score"]
        if self.variant == "standard":
            if readout not in ("joint", "energy", "softmax"):
                raise ValueError("the standard classifier supports energy and softmax readouts")
            if readout == "softmax":
                raw_score = 1 - (-energy).softmax(-1).amax(-1)
        elif readout in ("energy", "softmax"):
            raise ValueError("energy and softmax readouts require the standard classifier")
        elif self.variant == "cssr" and readout != "joint":
            raise ValueError("the CSSR-style control uses its fitted activation score")
        elif readout == "appearance":
            energy = parts["semantic_energy"]
            raw_score = energy.amin(-1)
        elif readout == "geometry":
            if parts["prediction"] is None:
                raise ValueError("geometry readout requires a predictive branch")
            energy = parts["geometry_energy"]
            raw_score = energy.amin(-1)
        elif readout == "common_density":
            # Averaging densities, rather than energies, preserves normalization.
            common = (-torch.logsumexp(-parts["geometry_energy"], -1) + np.log(19.)).clamp_min(0)
            energy = parts["semantic_energy"] + common[:, None]
            raw_score = parts["semantic_energy"].amin(-1) + common
        elif readout == "independent_minima":
            raw_score = parts["semantic_energy"].amin(-1) + parts["geometry_energy"].amin(-1)
        score = (self.calibrate_score(raw_score)
                 if readout == "joint" and bool(self.calibrated) else raw_score)
        label_energy = parts["semantic_energy"] if readout == "common_density" else energy
        return dict(semantic=label_energy.argmin(-1), semantic_only=parts["semantic_energy"].argmin(-1),
                    raw_score=raw_score, score=score,
                    confidence=(-label_energy).softmax(-1).amax(-1),
                    semantic_confidence=(-parts["semantic_energy"]).softmax(-1).amax(-1),
                    semantic_score=parts["semantic_energy"].amin(-1))

    def predict(self, sample, readout="joint"):
        with torch.autocast(sample["xyzi"].device.type, enabled=False):
            return self._readout(self.components(sample), readout)

    def predict_readouts(self, sample):
        with torch.autocast(sample["xyzi"].device.type, enabled=False):
            parts = self.components(sample)
            readouts = ("joint", "appearance", "common_density", "independent_minima")
            if self.variant == "standard":
                readouts = ("energy", "softmax")
            elif self.variant in ("semantic", "cssr"):
                readouts = ("joint",)
            return {name: self._readout(parts, name) for name in readouts}

    def forward(self, sample):
        return self.predict(sample)["score"]

class FrontierHead(nn.Module):
    """Linear nu-one-class support on frozen, uncentered fused coordinates.

    Minimize ||w||²/2 + mean(relu(rho-Xw))/nu - rho. Centering would
    put the origin inside the normal convex hull and permit a zero direction.
    This bounded convex objective does not guarantee useful anomaly ranking.
    libsvm scales its dual coefficients by nu*N; undo that scale explicitly.
    Representation learning with this objective is deliberately unsupported.
    """
    def __init__(self, dimensions, nu=.01):
        super().__init__()
        if not math.isfinite(nu) or not 0 < nu <= 1:
            raise ValueError('Frontier nu must be in (0, 1]')
        self.nu = nu
        self.register_buffer('direction', torch.zeros(dimensions, dtype=torch.float64))
        self.register_buffer('offset', torch.tensor(0., dtype=torch.float64))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, features, labels=None):
        from sklearn.svm import OneClassSVM
        self.fitted.fill_(False)
        x = np.ascontiguousarray(features.detach().double().cpu().numpy())
        if x.ndim != 2 or x.shape[1] != len(self.direction) or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('Invalid normal fused features')
        solver = OneClassSVM(kernel='linear', nu=self.nu, tol=1e-6,
                             cache_size=256, max_iter=100000).fit(x)
        if solver.fit_status_ != 0:
            raise ValueError('Normal support frontier solver did not converge')
        factor = self.nu*len(x)
        weight, offset = solver.coef_[0]/factor, float(solver.offset_[0]/factor)
        alpha = solver.dual_coef_[0]/factor
        score = offset-x@weight
        np.testing.assert_allclose(score, -solver.decision_function(x)/factor, atol=1e-10, rtol=0)
        norm2 = float(weight@weight)
        primal = norm2/2 + np.maximum(score, 0).mean()/self.nu-offset
        dual = -norm2/2
        gap = float(primal-dual)
        # Kernel-cache arithmetic is libsvm's implementation. Check the actual
        # FP64 primal/dual certificate instead of trusting its status alone.
        if abs(alpha.sum()-1) > 1e-10 or alpha.min() < 0 or alpha.max() > 1/factor+1e-12:
            raise ValueError('Invalid normal frontier dual feasibility')
        if not np.isfinite(gap) or abs(gap) > 1e-6*max(1., norm2):
            raise ValueError(f'Normal frontier primal-dual gap too large: {gap}')
        if norm2 <= 1e-16 or score.std() <= 1e-12:
            raise ValueError('Normal support frontier collapsed')
        self.direction.copy_(torch.as_tensor(weight, device=self.direction.device))
        self.offset.fill_(offset)
        self.fitted.fill_(True)
        return dict(nu=self.nu, iterations=int(solver.n_iter_), primal=float(primal),
                    dual=dual, gap=gap, direction_norm=norm2**.5,
                    support_fraction=len(alpha)/len(x), normal_rejection=float((score > 0).mean()),
                    normal_score_std=float(score.std()))

    def forward(self, features):
        if not bool(self.fitted):
            raise ValueError('Frontier Head requires fitting')
        return (self.offset.cpu()-features.double().cpu()@self.direction.cpu()).to(features.device)

class GaussianHead(nn.Module):
    """Regularized Gaussian negative log likelihood in normal feature coordinates.

    Coordinate standardization prevents units from defining the distance. The
    covariance shrinkage is a fixed positive variance floor in these coordinates;
    it makes redundant residual features well-defined. Fitting cannot lower every
    score arbitrarily: the Gaussian log determinant penalizes variance inflation.
    A fitted density on frozen features does not imply anomaly ranking quality.
    """
    def __init__(self, dimensions, shrinkage=.01):
        super().__init__()
        if not 0 < shrinkage <= 1:
            raise ValueError('Gaussian covariance shrinkage must be in (0, 1]')
        self.shrinkage = shrinkage
        self.register_buffer('center', torch.zeros(dimensions, dtype=torch.float64))
        self.register_buffer('scale', torch.ones(dimensions, dtype=torch.float64))
        self.register_buffer('precision', torch.eye(dimensions, dtype=torch.float64))
        self.register_buffer('log_normalizer', torch.tensor(0., dtype=torch.float64))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, features, labels=None, *, covariance_labels=None):
        self.fitted.fill_(False)
        x = features.detach().double().cpu()
        if x.ndim != 2 or x.shape[1] != len(self.center) or len(x) < 2 or not torch.isfinite(x).all():
            raise ValueError('Invalid normal fused features')
        center = x.mean(0)
        scale = x.std(0, correction=0).clamp_min(1e-6)
        normalized = (x-center)/scale
        if covariance_labels is not None:
            # Pool within-class scatter. Only the metric uses class-centered
            # features; every reference retains its original global position.
            groups = torch.as_tensor(covariance_labels, device='cpu')
            if groups.shape != (len(x),):
                raise ValueError('Expected one normal semantic label per feature row')
            for label in groups.unique():
                rows = groups == label
                normalized[rows] -= normalized[rows].mean(0)
        covariance = normalized.T @ normalized / len(x)
        covariance = (1-self.shrinkage)*covariance + self.shrinkage*torch.eye(x.shape[1], dtype=x.dtype)
        factor = torch.linalg.cholesky(covariance)
        self.center.copy_(center)
        self.scale.copy_(scale)
        self.precision.copy_(torch.cholesky_inverse(factor))
        self.log_normalizer.copy_(factor.diag().log().sum()+scale.log().sum()+x.shape[1]*math.log(2*math.pi)/2)
        self.fitted.fill_(True)

    def forward(self, features):
        if not bool(self.fitted):
            raise ValueError('Unified Head requires fitting after feature/Memory changes')
        # Native head arithmetic remains FP64 on CPU, including when the sparse
        # backbone is on CUDA. This avoids the rejected cached CUDA path.
        x = (features.double().cpu()-self.center.cpu())/self.scale.cpu()
        score = .5*((x@self.precision.cpu())*x).sum(1)+self.log_normalizer.cpu()
        return score.to(features.device)

class MixtureHead(nn.Module):
    """Normal semantic classes supervise components of one joint feature density.

    Labels are used only during normal fitting. Inference marginalizes all fitted
    components with their empirical normal priors, without query labels. Diagonal
    component covariance permits multi-modal support with bounded inference cost;
    shrinkage toward the global variance handles scarce normal classes.
    """
    def __init__(self, dimensions, shrinkage=.01):
        super().__init__()
        if not 0 < shrinkage <= 1:
            raise ValueError('Mixture covariance shrinkage must be in (0, 1]')
        self.shrinkage = shrinkage
        self.register_buffer('center', torch.zeros(19, dimensions, dtype=torch.float64))
        self.register_buffer('variance', torch.ones(19, dimensions, dtype=torch.float64))
        self.register_buffer('log_prior', torch.full((19,), -torch.inf, dtype=torch.float64))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, features, labels):
        self.fitted.fill_(False)
        x = features.detach().double().cpu()
        y = torch.as_tensor(labels, dtype=torch.long, device='cpu')
        if x.ndim != 2 or x.shape[1] != self.center.shape[1] or len(x) < 2 or y.shape != (len(x),) or not torch.isfinite(x).all() or ((y < 0) | (y >= 19)).any():
            raise ValueError('Mixture requires finite normal features and normal semantic labels')
        global_variance = x.var(0, correction=0).clamp_min(1e-12)
        self.log_prior.fill_(-torch.inf)
        for label in y.unique().tolist():
            part = x[y == label]
            self.center[label].copy_(part.mean(0))
            self.variance[label].copy_((1-self.shrinkage)*part.var(0, correction=0)+self.shrinkage*global_variance)
            self.log_prior[label] = math.log(len(part)/len(x))
        self.fitted.fill_(True)

    def forward(self, features):
        if not bool(self.fitted):
            raise ValueError('Unified Head requires normal mixture fitting')
        x = features.double().cpu()
        center, variance = self.center.cpu(), self.variance.cpu()
        precision = variance.reciprocal()
        # Quadratic expansion avoids N x classes x feature-dimension allocation.
        quadratic = x.square()@precision.T-2*x@(center*precision).T+(center.square()*precision).sum(1)
        log_likelihood = -.5*(quadratic+variance.log().sum(1)+x.shape[1]*math.log(2*math.pi))
        return -torch.logsumexp(log_likelihood+self.log_prior.cpu(),dim=1).to(features.device)

class MemoryHead(GaussianHead):
    """Local normal support in the learned unified Gaussian metric.

    A joint reference bank is inside the unified head; both upstream branch
    Memories remain independent and feed Fusion. The reference minimum is
    piecewise differentiable: nearest identities are discrete, but distances
    backpropagate to query features during joint normal optimization.
    """
    def __init__(self, dimensions, capacity=512, blocks=None):
        super().__init__(dimensions)
        if blocks is not None and (any(n <= 0 for n in blocks) or sum(blocks) != dimensions):
            raise ValueError('Covariance blocks must partition all feature coordinates')
        self.blocks = tuple(blocks) if blocks is not None else None
        self.capacity = capacity
        self.search_threads = 16
        self.register_buffer('transform', torch.eye(dimensions,dtype=torch.float64))
        self.register_buffer('bank', torch.zeros(capacity,dimensions,dtype=torch.float64))

    @torch.no_grad()
    def fit(self, features, labels=None, *, covariance_labels=None):
        if len(features) < self.capacity:
            raise ValueError('Joint normal Memory requires sufficient reference features')
        super().fit(features, covariance_labels=covariance_labels)
        if self.blocks is not None:
            # Preserve normal marginal coordinates and reference identities.
            # Removing cross-block covariance tests the metric alone, without
            # removing any feature or adding anomaly-dependent parameters.
            x = (features.detach().double().cpu()-self.center.cpu())/self.scale.cpu()
            covariance = (1-self.shrinkage)*(x.T@x)/len(x)+self.shrinkage*torch.eye(x.shape[1], dtype=x.dtype)
            block_covariance = torch.zeros_like(covariance)
            start = 0
            for width in self.blocks:
                stop = start+width
                block_covariance[start:stop,start:stop] = covariance[start:stop,start:stop]
                start = stop
            factor = torch.linalg.cholesky(block_covariance)
            self.precision.copy_(torch.cholesky_inverse(factor))
            self.log_normalizer.copy_(factor.diag().log().sum()+self.scale.cpu().log().sum()+x.shape[1]*math.log(2*math.pi)/2)
        transform = torch.linalg.cholesky(self.precision.cpu())
        x = ((features.detach().double().cpu()-self.center.cpu())/self.scale.cpu())@transform
        indices = np.random.default_rng(206).permutation(len(x))[:self.capacity]
        self.transform.copy_(transform)
        self.bank.copy_(x[indices])

    def forward(self, features, excluded_indices=None, *, references=False):
        from scipy.spatial.distance import cdist
        if not bool(self.fitted):
            raise ValueError('Unified Head requires normal Memory fitting')
        if references and self.capacity < 4:
            raise ValueError('Too few distinct joint references for conditional support')
        x = ((features.double().cpu()-self.center.cpu())/self.scale.cpu())@self.transform.cpu()
        bank = self.bank.cpu()
        if excluded_indices is not None:
            excluded_indices = np.asarray(excluded_indices,dtype=np.int64)
            if excluded_indices.shape != (len(x),) or np.any((excluded_indices < -1) | (excluded_indices >= self.capacity)):
                raise ValueError('Invalid joint Memory reference identities')
            if references and self.capacity==4 and np.any(excluded_indices>=0):
                raise ValueError('Too few distinct joint references after exclusion')
        query, reference = x.detach().numpy(), bank.detach().numpy()
        def nearest_block(start):
            distance = cdist(query[start:start+512],reference)
            if excluded_indices is not None:
                excluded = excluded_indices[start:start+512]
                rows = np.flatnonzero(excluded >= 0)
                distance[rows,excluded[rows]] = np.inf
            first = distance.argmin(1)
            if not references:
                return first
            # Repeated minima preserve the bank-order tie rule of the existing
            # nearest reference. Each subsequent identity is distinct.
            support = np.empty((len(first),4),dtype=np.int64)
            support[:,0] = first
            rows = np.arange(len(first))
            for k in range(1,4):
                distance[rows,support[:,k-1]] = np.inf
                support[:,k] = distance.argmin(1)
            return support
        starts = range(0,len(x),512)
        if self.search_threads == 1 or len(x) <= 512:
            indices = np.concatenate([nearest_block(start) for start in starts])
        else:
            # cdist releases the GIL. Independent rows retain the identical
            # FP64 kernel and tie order; at most sixteen 512-row blocks live.
            with ThreadPoolExecutor(max_workers=self.search_threads) as pool:
                indices = np.concatenate(list(pool.map(nearest_block,starts)))
        first = indices[:,0] if references else indices
        score = torch.linalg.vector_norm(x-bank[first],dim=1).to(features.device)
        if references:
            return score, torch.as_tensor(indices,device=features.device)
        return score

class TiedMixtureHead(MixtureHead):
    """Normal class mixture with one shared full within-class covariance.

    This separates normal class means while retaining cross-feature correlations.
    A shared covariance requires only one dense transform per query, unlike a
    separate full covariance for every class. The empirical normal priors and
    fixed shrinkage have the same meaning as in the diagonal mixture control.
    """
    def __init__(self, dimensions, rule="empirical"):
        super().__init__(dimensions)
        if rule not in ("empirical", "uniform", "support"):
            raise ValueError("Unknown tied normal support rule")
        self.rule = rule
        self.register_buffer('transform',torch.eye(dimensions,dtype=torch.float64))
        self.register_buffer('normalizer',torch.tensor(0.,dtype=torch.float64))

    @torch.no_grad()
    def fit(self, features, labels):
        super().fit(features,labels)
        x = features.detach().double().cpu()
        y = torch.as_tensor(labels,dtype=torch.long,device='cpu')
        scale = x.std(0,correction=0).clamp_min(1e-6)
        residual = (x-self.center.cpu()[y])/scale
        covariance = .99*(residual.T@residual/len(x))+.01*torch.eye(x.shape[1],dtype=x.dtype)
        factor = torch.linalg.cholesky(covariance)
        # x @ L^{-T} / coordinate scale is the whitened row representation.
        transform = torch.linalg.solve_triangular(factor,torch.eye(x.shape[1],dtype=x.dtype),upper=False).T/scale[:,None]
        self.transform.copy_(transform)
        self.normalizer.copy_(factor.diag().log().sum()+scale.log().sum()+x.shape[1]*math.log(2*math.pi)/2)

    def forward(self, features):
        if not bool(self.fitted):
            raise ValueError('Unified Head requires normal mixture fitting')
        x = features.double().cpu()@self.transform.cpu()
        centers = self.center.cpu()@self.transform.cpu()
        quadratic = x.square().sum(1,keepdim=True)-2*x@centers.T+centers.square().sum(1)
        logits=-.5*quadratic
        supported=torch.isfinite(self.log_prior.cpu())
        if self.rule == 'support':
            # Profile class-conditional normal likelihood: frequency is not
            # abnormality. Unobserved classes must never supply free support.
            score=-logits.masked_fill(~supported,-torch.inf).amax(1)
        else:
            prior=self.log_prior.cpu()
            if self.rule == 'uniform':
                prior=torch.where(supported,-torch.log(supported.sum().double()),-torch.inf)
            score=-torch.logsumexp(logits+prior,dim=1)
        return (score+self.normalizer.cpu()).to(features.device)

class SemanticHead(nn.Module):
    """Normal class discrimination on fused features, followed by logit contrast.

    Fit mean normal semantic cross entropy plus alpha/2 times squared weight
    norm. This is a discriminative normal objective, not anomaly supervision.
    The score mean(logits)-logsumexp(logits) cancels a common logit shift; it
    measures class contrast rather than an unidentifiable raw energy offset.
    Normal class confidence need not reject unknown objects: AP must test that
    hypothesis. Joint updates use semantic CE, never minimize this score itself.
    """
    def __init__(self, dimensions, alpha=.001):
        super().__init__()
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Semantic regularization must be positive')
        self.alpha = alpha
        self.register_buffer('center', torch.zeros(dimensions, dtype=torch.float64))
        self.register_buffer('scale', torch.ones(dimensions, dtype=torch.float64))
        self.register_buffer('weight', torch.zeros(19, dimensions, dtype=torch.float64))
        self.register_buffer('bias', torch.zeros(19, dtype=torch.float64))
        self.register_buffer('observed', torch.zeros(19, dtype=torch.bool))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, features, labels=None):
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        self.fitted.fill_(False)
        x = features.detach().double().cpu()
        y = np.asarray(labels)
        if (x.ndim != 2 or x.shape[1] != len(self.center) or len(x) < 2
                or not torch.isfinite(x).all() or y.shape != (len(x),)
                or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= 19)
                or len(np.unique(y)) < 2):
            raise ValueError('Semantic Head requires finite features and at least two normal classes')
        center, scale = x.mean(0), x.std(0, correction=0).clamp_min(1e-6)
        normalized = ((x-center)/scale).numpy()
        # sklearn minimizes mean CE + ||W||²/(2*C*n); C therefore preserves
        # the declared alpha independently of the number of normal queries.
        classifier = LogisticRegression(C=1/(self.alpha*len(x)), tol=1e-8,
                                        max_iter=5000, random_state=206)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            classifier.fit(normalized, y)
        probability = classifier.predict_proba(normalized)
        if len(classifier.classes_) == 2:
            residual = probability[:, 1] - (y == classifier.classes_[1])
            gradient = residual@normalized/len(x)+self.alpha*classifier.coef_[0]
            intercept_gradient = residual.mean()
        else:
            residual = probability.copy()
            residual[np.arange(len(x)), np.searchsorted(classifier.classes_, y)] -= 1
            gradient = residual.T@normalized/len(x)+self.alpha*classifier.coef_
            intercept_gradient = residual.mean(0)
        ce = -classifier.predict_log_proba(normalized)[np.arange(len(x)), np.searchsorted(classifier.classes_, y)].mean()
        diagnostics = dict(iterations=int(classifier.n_iter_.max()), alpha=self.alpha,
            mean_ce=float(ce), objective=float(ce+self.alpha*np.square(classifier.coef_).sum()/2),
            maximum_gradient=float(max(np.abs(gradient).max(), np.abs(intercept_gradient).max())),
            class_counts={str(int(k)):int((y == k).sum()) for k in classifier.classes_})
        if not all(math.isfinite(diagnostics[k]) for k in ('mean_ce', 'objective', 'maximum_gradient')):
            raise ValueError('Nonfinite normal semantic optimization diagnostics')
        coefficient, intercept = classifier.coef_, classifier.intercept_
        if len(classifier.classes_) == 2:
            # Binary sklearn uses one log-odds vector; symmetric logits give
            # exactly the same probabilities and remove the common offset.
            coefficient = np.concatenate((-coefficient/2, coefficient/2))
            intercept = np.r_[-intercept/2, intercept/2]
        self.center.copy_(center); self.scale.copy_(scale)
        self.weight.zero_(); self.bias.zero_(); self.observed.zero_()
        classes = torch.as_tensor(classifier.classes_, dtype=torch.long, device=self.weight.device)
        self.weight[classes] = torch.as_tensor(coefficient, device=self.weight.device)
        self.bias[classes] = torch.as_tensor(intercept, device=self.bias.device)
        self.observed[classes] = True
        self.fitted.fill_(True)
        # Verify both multiclass and binary storage against the fitted solver.
        logits = self.class_logits(features).detach().cpu()[:, self.observed.cpu()]
        np.testing.assert_allclose(logits.softmax(1).numpy(), classifier.predict_proba(normalized),
                                   atol=1e-12, rtol=0)
        return diagnostics

    def class_logits(self, features):
        if not bool(self.fitted):
            raise ValueError('Semantic Head requires fitting')
        x = (features.double().cpu()-self.center.cpu())/self.scale.cpu()
        logits = x@self.weight.cpu().T+self.bias.cpu()
        return logits.masked_fill(~self.observed.cpu(), -torch.inf).to(features.device)

    def forward(self, features):
        logits = self.class_logits(features)[:, self.observed.to(features.device)]
        return logits.mean(1)-torch.logsumexp(logits, dim=1)

    def normal_loss(self, features, labels):
        logits = self.class_logits(features)
        if labels.ndim == 2:
            return allowed_loss(logits, labels.to(features.device).bool())
        return torch.nn.functional.cross_entropy(logits, labels.to(features.device).long())

def reference_order(truth,seed=206):
    """Nested class-balanced reference banks, selected without anomaly data."""
    rng=np.random.default_rng(seed)
    groups=[rng.permutation(np.flatnonzero(truth==k)) for k in np.unique(truth)]
    return np.array([g[i] for i in range(max(map(len,groups))) for g in groups if i<len(g)],np.int64)

def nearest(x,bank,k=16,chunk=8192,workers=1):
    """Exact Euclidean distances; bounded chunks avoid a population-by-bank array."""
    result=np.empty((len(x),k),np.float64)
    def block(start):
        distances=cdist(x[start:start+chunk],bank,metric='euclidean')
        return start,np.sort(np.partition(distances,k-1,axis=1)[:,:k],axis=1)
    if workers == 1:
        for start in range(0,len(x),chunk):
            offset,value=block(start)
            result[offset:offset+len(value)]=value
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset,value in pool.map(block,range(0,len(x),chunk)):
                result[offset:offset+len(value)]=value
    return result

def retrieval_score(distances, operator='k4'):
    """Reduce sorted exact neighbors without changing their distance metric."""
    counts = {'nearest':1, 'k4':4, 'mean4':4, 'k16':16, 'mean16':16}
    if operator not in counts or distances.ndim != 2 or distances.shape[1] < counts[operator]:
        raise ValueError('Invalid retrieval operator or insufficient neighbors')
    count = counts[operator]
    return distances[:,:count].mean(1) if operator.startswith('mean') else distances[:,count-1]

def frame_scores(value,rank=False):
    """Label-free monotone frame transforms over all actual returns."""
    if not np.isfinite(value).all():raise ValueError('Nonfinite scan scores')
    low,center,high=np.quantile(value,[.25,.5,.75])
    if high-low<=1e-12:raise ValueError('Degenerate scan scale')
    scores=dict(center=value-center,iqr=(value-center)/(high-low))
    if rank:
        from scipy.stats import rankdata
        scores['rank']=rankdata(value,method='average')/(len(value)+1)
    original_order=np.argsort(value,kind='stable')
    ordered=value[original_order]
    for score in scores.values():
        differences=np.diff(score[original_order])
        if not np.isfinite(score).all() or np.any(differences<0):raise ValueError('Scan normalization reversed within-frame ordering')
        # Positive affine transforms can merge adjacent floats through rounding.
        # Stable argsort then changes their index order without reversing scores.
        # Keep the exact formula and reject collapses larger than roundoff.
        collapsed=(np.diff(ordered)>0)&(differences==0)
        scale=np.maximum(np.maximum(np.abs(ordered[:-1]),np.abs(ordered[1:])),abs(center))
        if np.any(np.diff(ordered)[collapsed]>8*np.spacing(scale)[collapsed]):raise ValueError('Scan normalization collapsed distinct scores beyond roundoff')
    return scores,dict(q25=float(low),median=float(center),q75=float(high))

def transforms(features):
    """Shrink normal covariance toward isotropy before exact whitening.

    The transform changes the distance metric, not the empirical support set.
    Positive shrinkage prevents amplification by zero-variance directions.
    No post-transform unit normalization is applied.
    """
    covariance=np.cov(features,rowvar=False);scale=np.trace(covariance)/features.shape[1]
    for family,matrix in [('diagonal',np.diag(np.diag(covariance))),('correlated',covariance)]:
        for shrink in [.01,.1,.5]:
            metric=(1-shrink)*matrix+shrink*scale*np.eye(features.shape[1])
            values,eigenvectors=np.linalg.eigh(metric)
            if np.any(values<=0):raise ValueError('Invalid normal metric')
            yield family,str(shrink),eigenvectors/np.sqrt(values)[None,:]

def calibration(distance,score,scheme):
    edges=np.array([10.,20.,35.]) if scheme=='physical' else np.quantile(distance,[.25,.5,.75])
    bins=np.searchsorted(edges,distance,side='right')
    centers=[];locations=[];scales=[];counts=[]
    for band in range(4):
        mask=bins==band
        if mask.sum()<32:raise ValueError('Insufficient normal range calibration')
        q=np.quantile(score[mask],[.25,.5,.75])
        if q[2]-q[0]<=1e-12:raise ValueError('Degenerate normal range scale')
        centers.append(float(np.median(distance[mask])))
        locations.append(float(q[1]));scales.append(float(q[2]-q[0]));counts.append(int(mask.sum()))
    if np.any(np.diff(centers)<=0):raise ValueError('Nonincreasing range calibration centers')
    return dict(edges=edges.tolist(),centers=centers,locations=locations,scales=scales,counts=counts)

def aggregate(scores, classes, neighbors, distances, k, radius, same_class, operator):
    """Include target explicitly; missing neighbors never alter its own support."""
    near=neighbors[:,:k];valid=distances[:,:k]<=radius
    if same_class:valid &= classes[near]==classes[:,None]
    values=np.where(valid,scores[near],np.nan)
    values=np.column_stack((scores,values))
    return {'mean':np.nanmean,'median':np.nanmedian,'max':np.nanmax}[operator](values,axis=1)

def other_neighbors(xyz,count):
    distances,near=cKDTree(xyz).query(xyz,k=count+1,eps=0,workers=4)
    self_entry=near==np.arange(len(xyz))[:,None]
    order=np.argsort(np.where(self_entry,np.inf,distances),axis=1,kind='stable')[:,:count]
    near=np.take_along_axis(near,order,axis=1).astype(np.int32)
    distances=np.take_along_axis(distances,order,axis=1)
    if (near==np.arange(len(xyz))[:,None]).any():raise ValueError('Self neighbor remained')
    return near,distances

def contextual_features(model, sample, positions=None, stage=4, detach=True):
    """Read aligned encoder taps from the same forward as decoded features.

    Pooling inverses compose root-to-leaf original-return voxel IDs. An integer
    stage preserves the historical raw tap. A stage tuple concatenates separately
    unit-normalized blocks with equal squared norm. Differentiable taps are used
    only when explicitly requested for branch-coordinated training.
    """
    stages=(stage,) if isinstance(stage,int) else tuple(stage)
    if not stages or len(set(stages))!=len(stages) or any(s not in [1,2,3,4] for s in stages):
        raise ValueError('Unsupported context stages')
    captured={};handles=[]
    def capture_at(selected_stage):
        def capture(module,args,point):
            chain=[];current=point
            while 'pooling_parent' in current:
                chain.append(current.pooling_inverse);current=current.pooling_parent
            if len(chain)!=selected_stage:raise ValueError('Unexpected encoder hierarchy')
            mapping=sample['inverse'] if positions is None else sample['inverse'][positions]
            for inverse in reversed(chain):mapping=inverse[mapping]
            value=point.feat[mapping]
            captured[selected_stage]=value.detach().cpu() if detach else value
        return capture
    try:
        for selected_stage in stages:
            handles.append(getattr(model.backbone.enc,f'enc{selected_stage}').register_forward_hook(capture_at(selected_stage)))
        raw=model.backbone_features(sample)
    finally:
        for handle in handles:handle.remove()
    if len(stages)==1:return raw,captured[stages[0]]
    context=torch.cat([torch.nn.functional.normalize(captured[s],dim=1) for s in stages],dim=1)/np.sqrt(len(stages))
    return raw,context

class GeometryHead(torch.nn.Module):
    """A dedicated normal-angle representation over frozen local/context taps."""
    def __init__(self,context_reference=None):
        super().__init__()
        self.encoder=torch.nn.Sequential(torch.nn.Linear(576,128),torch.nn.GELU(),torch.nn.Linear(128,64))
        self.decoder=torch.nn.Sequential(torch.nn.Linear(64,64),torch.nn.GELU(),torch.nn.Linear(64,33))
        self.register_buffer('context_reference',torch.zeros(504) if context_reference is None else context_reference.clone())

    def forward(self,value,local=False):
        if local:value=torch.cat((value[:,:72],self.context_reference.expand(len(value),-1)),1)
        return self.encoder(value)

    def angles(self,value,local=False):
        logits=self.decoder(self(value,local)).reshape(-1,3,11)
        return (logits.softmax(-1).sqrt()/np.sqrt(3.)).reshape(-1,33)

class SpatialGeometryHead(GeometryHead):
    """Read only the native spatial tap; decoded Appearance is a fit-only constant.

    This removes the decoded input path, not all semantic information in the
    shared encoder. The architecture and initialization match GeometryHead.
    """
    def __init__(self,context_reference=None,decoded_reference=None):
        super().__init__(context_reference)
        self.register_buffer('decoded_reference',torch.zeros(72) if decoded_reference is None else decoded_reference.clone())

    def forward(self,value,local=False):
        value=torch.cat((self.decoded_reference.expand(len(value),-1),value[:,72:]),1)
        return super().forward(value,local)

def geometric_relation_loss(latent,target):
    """Match normal pairwise Hellinger similarities, without anomaly negatives.

    Both spaces are unit-normalized; self pairs carry no relation information.
    The angular decoder is unused. Memory later fits its declared normal metric.
    """
    feature=torch.nn.functional.normalize(latent,dim=1)
    target=torch.nn.functional.normalize(target,dim=1)
    difference=feature@feature.T-target@target.T
    mask=~torch.eye(len(feature),device=feature.device,dtype=torch.bool)
    return difference[mask].square().mean()

def angular_distribution_loss(logits,target,kind):
    """Normal FPFH histograms: likelihood versus ordered-bin cumulative discrepancy.

    Targets contain three Hellinger-normalized11bin blocks. Cumulative squared
    loss respects the ordering within each angular histogram; it does not mix
    the three different physical angles or label any normal sample anomalous.
    """
    blocks=logits.shape[-1]//11 if logits.ndim==2 else logits.shape[-2]
    logits=logits.reshape(-1,blocks,11)
    probability=target.reshape(-1,blocks,11).square()*blocks
    if kind=='likelihood':return -(probability*logits.log_softmax(-1)).sum(-1).mean()
    if kind=='cumulative':return (logits.softmax(-1).cumsum(-1)-probability.cumsum(-1)).square().mean()
    raise ValueError('Unknown angular distribution objective')

def geometry_context(model,sample,positions,stage=4,detach=True):
    raw,context=contextual_features(model,sample,positions,stage=stage,detach=detach)
    # Zero padding keeps the declared head architecture and initialization fixed.
    # It adds no information; the actual stage width remains in the protocol.
    if context.shape[1]<504:
        context=torch.nn.functional.pad(context,(0,504-context.shape[1]))
    return raw,context

def descriptors(xyz,neighbors=64):
    import open3d as o3d
    if o3d.__version__!='0.20.0':raise ValueError('Unverified Open3D version')
    xyz=np.asarray(xyz,np.float64)
    if not isinstance(neighbors,int) or neighbors<3:raise ValueError('Invalid FPFH neighborhood')
    if len(xyz)<max(32,neighbors) or not np.isfinite(xyz).all():raise ValueError('Invalid FPFH population')
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=32),fast_normal_computation=False)
    cloud.orient_normals_towards_camera_location(np.zeros(3))
    raw=np.asarray(o3d.pipelines.registration.compute_fpfh_feature(cloud,o3d.geometry.KDTreeSearchParamKNN(knn=neighbors)).data).T.copy()
    if raw.dtype!=np.float64 or not np.isfinite(raw).all() or (raw<0).any():raise ValueError('Invalid official FPFH output')
    blocks=raw.reshape(-1,3,11);mass=blocks.sum(-1,keepdims=True)
    valid=(mass[:,:,0]>0).all(1)
    # Hellinger coordinates retain all33 angular bins; zero groups are unsupported.
    feature=np.sqrt(blocks/np.maximum(mass,1e-12)).reshape(-1,33)/np.sqrt(3.)
    return feature,valid

def ridge_predict(x, target, fit, alpha, parameters=False):
    """Mean squared error plus alpha times coefficient squared norm; free intercept."""
    center, mean = x[fit].mean(0), target[fit].mean(0)
    z, y = x[fit]-center, target[fit]-mean
    gram = z.T@z / len(z)
    gram.flat[::len(gram)+1] += alpha
    coefficient = np.linalg.solve(gram, z.T@y/len(z))
    if parameters:
        return coefficient, mean-center@coefficient
    return (x-center)@coefficient+mean

def conditional_log_variance(x, error, fit, alpha=.001):
    """Fit scalar normal residual variance by a convex log-link likelihood.

    error is mean squared vector prediction error. The per-output Gaussian
    negative log likelihood, omitting constants and factor1/2, is e*exp(-h)+h.
    A free intercept fits scale; positive ridge penalizes condition coefficients.
    This diagnostic models normal uncertainty, not anomaly labels.
    """
    from scipy.optimize import minimize
    x, error = np.asarray(x,np.float64), np.asarray(error,np.float64)
    if (x.ndim != 2 or error.shape != (len(x),) or not np.isfinite(x).all()
            or not np.isfinite(error).all() or np.any(error<0) or error[fit].mean()<=0
            or not np.isfinite(alpha) or alpha<=0):
        raise ValueError('Conditional variance requires finite normal inputs and positive mean error')
    center = x[fit].mean(0)
    design = np.c_[x-center,np.ones(len(x))]
    z, e = design[fit],error[fit]
    initial = np.zeros(z.shape[1]); initial[-1] = np.log(e.mean())
    def objective(parameter):
        h = z@parameter
        ratio = e*np.exp(-h)
        value = (ratio+h).mean()+alpha*np.square(parameter[:-1]).sum()
        gradient = z.T@(1-ratio)/len(z)
        gradient[:-1] += 2*alpha*parameter[:-1]
        return value,gradient
    result = minimize(objective,initial,jac=True,method='L-BFGS-B',
                      options=dict(maxiter=256,ftol=1e-12,gtol=1e-9))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Conditional variance fit failed: '+result.message)
    h = design@result.x
    if not np.isfinite(h).all():raise ValueError('Nonfinite conditional log variance')
    return h,dict(iterations=int(result.nit),objective=float(result.fun),
                  maximum_gradient=float(np.abs(result.jac).max()),alpha=alpha,
                  coefficient=result.x[:-1].tolist(),intercept=float(result.x[-1]-center@result.x[:-1]))

VERSION = 'SERVE-DUAL-MEMORY-1'

ARCHITECTURE = 'shared_multiscale_dual_memory'

SCORE_VERSION = 'normal_cross_branch_support'

def unit_numpy(value):
    value = np.asarray(value, np.float64)
    return value / np.linalg.norm(value, axis=1, keepdims=True).clip(1e-12)

def normal_excess(value, quantiles, scale=None):
    """Positive normalq99 excess in IQR or supplied normal-scale units, bounded to one."""
    width = quantiles[2]-quantiles[0] if scale is None else scale
    return ((value-quantiles[3])/width).clamp(0, 1)

def fit_centroids(points, centers):
    for _ in range(32):
        groups = cdist(points, centers, metric='sqeuclidean').argmin(1)
        counts = np.bincount(groups, minlength=len(centers))
        sums = np.zeros_like(centers)
        np.add.at(sums, groups, points)
        occupied = counts > 0
        updated = centers.copy()
        updated[occupied] = sums[occupied] / counts[occupied, None]
        if np.array_equal(updated, centers):
            break
        centers = updated
    return centers

class NormalMemory(nn.Module):
    """Normal references with the existing correlated .01 metric.

    Matching dispersion (d4-d1)/d4 is a descriptive reliability input, not a
    probability. No anomalies or query labels enter retrieval. Banks are fitted
    explicitly after representation updates and stored inside the checkpoint.
    """
    def __init__(self, dimensions, capacity=512, selection='class_balanced', retrieval='k4'):
        super().__init__()
        if dimensions < 1 or capacity < 4:
            raise ValueError('Memory requires positive dimensions and at least four references')
        if selection not in ('class_balanced', 'class_range', 'uniform'):
            raise ValueError('Unknown normal reference selection')
        if retrieval not in ('k4','nearest','mean4'):
            raise ValueError('Unknown normal retrieval operator')
        self.dimensions, self.capacity = dimensions, capacity
        self.selection = selection
        self.retrieval = retrieval
        self.search_threads = 16
        self.register_buffer('metric', torch.eye(dimensions, dtype=torch.float64))
        self.register_buffer('bank', torch.zeros(capacity, dimensions, dtype=torch.float64))
        self.register_buffer('classes', torch.full((capacity,), -1, dtype=torch.long))
        self.register_buffer('fitted', torch.tensor(False))

    @torch.no_grad()
    def fit(self, features, labels, seed=206, distance=None):
        x = unit_numpy(features.detach().cpu().numpy())
        y = np.asarray(labels, np.int64)
        if (x.shape != (len(y), self.dimensions) or len(y) < self.capacity
                or not np.isfinite(x).all() or np.any((y < 0) | (y >= 19))):
            raise ValueError('Memory fitting requires sufficient finite labeled normal features')
        metric = next(t for family, shrink, t in transforms(x)
                      if family == 'correlated' and shrink == '0.01')
        # Uniform sampling represents empirical frequency; class balancing
        # deliberately assigns a different reference prior. Both are normal-only.
        if self.selection == 'class_range':
            distance = np.asarray(distance, np.float64)
            if distance.shape != (len(y),) or not np.isfinite(distance).all() or np.any(distance < 0):
                raise ValueError('Class/range Memory requires finite nonnegative normal ranges')
            order = reference_order(y*4+np.digitize(distance,[10.,20.,35.]),seed)
        else:
            order = (reference_order(y, seed) if self.selection == 'class_balanced'
                     else np.random.default_rng(seed).permutation(len(y)))
        indices = order[:self.capacity]
        self.metric.copy_(torch.from_numpy(metric))
        self.bank.copy_(torch.from_numpy(x[indices] @ metric))
        self.classes.copy_(torch.from_numpy(y[indices]))
        self.fitted.fill_(True)
        return indices

    @torch.no_grad()
    def fit_within_class_metric(self, unit_features, labels, rotated=None):
        """Re-express existing support in the metric fitted to normal class residuals."""
        residual = unit_features.copy()
        for label in np.unique(labels):
            rows = labels == label
            residual[rows] -= unit_features[rows].mean(axis=0)
        metric = next(t for family, shrink, t in transforms(residual)
                      if family == 'correlated' and shrink == '0.01')
        if rotated is not None:
            # Half the paired second moment estimates single-view variation
            # under exchangeable heading noise. Add it to the whitened metric covariance.
            difference = (unit_features - rotated) @ metric
            noise, directions = np.linalg.eigh(difference.T @ difference / (2 * len(difference)))
            metric = (metric @ directions) / np.sqrt(1. + noise.clip(min=0.))
        support = np.linalg.solve(self.metric.cpu().numpy().T, self.bank.cpu().numpy().T).T
        self.bank.copy_(torch.from_numpy(support @ metric))
        self.metric.copy_(torch.from_numpy(metric))

    @torch.no_grad()
    def refine_class_prototypes(self, unit_features, labels):
        """Fit Geometry centroids within each normal class in retrieval coordinates."""
        x = unit_features @ self.metric.cpu().numpy()
        bank = self.bank.cpu().numpy().copy()
        classes = self.classes.cpu().numpy()
        for label in np.unique(labels):
            points = x[labels == label]
            indices = np.flatnonzero(classes == label)
            if not len(indices):
                raise ValueError('Missing Geometry support for a normal fitting class')
            bank[indices] = fit_centroids(points, bank[indices])
        self.bank.copy_(torch.from_numpy(bank))

    def distances(self, features, neighbors=4, excluded_indices=None):
        """Exact normal-reference neighbors, with the native FP64 transform."""
        if not bool(self.fitted):
            raise ValueError('Normal Memory must be rebuilt after representation changes')
        if features.ndim != 2 or features.shape[1] != self.dimensions:
            raise ValueError('Memory feature dimensions changed')
        x = unit_numpy(features.detach().cpu().numpy())
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite Memory query')
        if neighbors < 1 or neighbors > self.capacity:
            raise ValueError('Invalid Memory neighbor count')
        query = x @ self.metric.detach().cpu().numpy()
        bank = self.bank.detach().cpu().numpy()
        if excluded_indices is not None:
            from scipy.spatial.distance import cdist
            excluded = np.asarray(excluded_indices, dtype=np.int64)
            if excluded.shape != (len(x),) or np.any((excluded < -1) | (excluded >= self.capacity)) or neighbors >= self.capacity:
                raise ValueError('Invalid own-reference identities')
            distances = cdist(query, bank)
            rows = np.flatnonzero(excluded >= 0)
            distances[rows, excluded[rows]] = np.inf
            return np.sort(distances, axis=1)[:, :neighbors]
        return nearest(query, bank, k=neighbors, chunk=512, workers=self.search_threads)

    def forward(self, features, excluded_indices=None):
        distance = self.distances(features, excluded_indices=excluded_indices)
        dispersion = (distance[:, 3] - distance[:, 0]) / np.maximum(distance[:, 3], 1e-12)
        # Dispersion always describes the same four-neighbor support, including
        # when the matching scalar is nearest or mean4. Fusion is refitted after
        # changing retrieval; this ratio is not an anomaly probability.
        return torch.as_tensor(np.c_[retrieval_score(distance,self.retrieval), dispersion],
                               device=features.device, dtype=torch.float64)

class ComplementaryFusion(nn.Module):
    """Predict each normal representation from the other branch and its matching.

    Each direction excludes its prediction target from its inputs. The inputs
    still observe the same point through the shared backbone; this is cross-branch
    consistency, not target-excluded physical prediction. Stop-gradient targets
    allow a joint loss without making either branch its own regression target.
    """
    def __init__(self, appearance_dimensions=48, geometry_dimensions=64, direction='both', scaling='raw', hidden=0, semantic_features=False, feature_view='full'):
        super().__init__()
        if direction not in ('both','a_to_g','g_to_a'):
            raise ValueError('Unknown Fusion residual direction')
        if scaling not in ('raw','constant','conditional'):
            raise ValueError('Unknown Fusion residual scaling')
        self.direction, self.scaling = direction, scaling
        self.to_geometry = nn.Linear(appearance_dimensions + 2, geometry_dimensions)
        self.to_appearance = nn.Linear(geometry_dimensions + 2, appearance_dimensions)
        if hidden < 0:
            raise ValueError('Fusion hidden width must be nonnegative')
        self.hidden = hidden
        self.semantic_features = semantic_features
        sizes = dict(full=[appearance_dimensions+2, geometry_dimensions+2, geometry_dimensions, appearance_dimensions],
                     support=[appearance_dimensions+2, geometry_dimensions+2],
                     features=[appearance_dimensions, geometry_dimensions],
                     relations=[2, 2, geometry_dimensions, appearance_dimensions], memory=[2, 2])
        if feature_view not in sizes:
            raise ValueError('Unknown Fusion feature view')
        self.feature_view = feature_view
        self.feature_sizes = sizes[feature_view] + ([19] if semantic_features else [])
        if hidden:
            self.geometry_adapter = nn.Sequential(nn.Linear(appearance_dimensions+2,hidden),nn.GELU(),nn.Linear(hidden,geometry_dimensions))
            self.appearance_adapter = nn.Sequential(nn.Linear(geometry_dimensions+2,hidden),nn.GELU(),nn.Linear(hidden,appearance_dimensions))
            for adapter in (self.geometry_adapter,self.appearance_adapter):
                nn.init.zeros_(adapter[-1].weight)
                nn.init.zeros_(adapter[-1].bias)
        if scaling != 'raw':
            self.log_variance_g = nn.Linear(appearance_dimensions + 2, 1)
            self.log_variance_a = nn.Linear(geometry_dimensions + 2, 1)
        self.register_buffer('condition_center', torch.zeros(2))
        self.register_buffer('condition_scale', torch.ones(2))
        self.register_buffer('conditions_fitted', torch.tensor(False))

    @torch.no_grad()
    def fit_conditions(self, appearance_match, geometry_match):
        distances = torch.stack((appearance_match[:, 0], geometry_match[:, 0]), 1).double()
        q = torch.quantile(distances, distances.new_tensor([.25, .5, .75]), dim=0)
        if not bool(torch.isfinite(q).all()) or bool(((q[2]-q[0]) <= 1e-12).any()):
            raise ValueError('Degenerate normal Memory conditions')
        self.condition_center.copy_(q[1])
        self.condition_scale.copy_(q[2]-q[0])
        self.conditions_fitted.fill_(True)

    def inputs(self, appearance, geometry, appearance_match, geometry_match):
        """Native normalized features and fixed normal matching conditions."""
        if not bool(self.conditions_fitted):
            raise ValueError('Fusion conditions require normal training references')
        a, g = F.normalize(appearance, dim=1), F.normalize(geometry, dim=1)
        conditions = []
        for i, match in enumerate((appearance_match, geometry_match)):
            d = (match[:, 0].to(a) - self.condition_center[i]) / self.condition_scale[i]
            conditions.append(torch.stack((d, match[:, 1].to(a)), 1))
        return a, g, torch.cat((a, conditions[0]), 1), torch.cat((g, conditions[1]), 1)

    @torch.no_grad()
    def fit_linear(self, appearance, geometry, appearance_match, geometry_match, alpha=.001):
        """Normal-only ridge with a free intercept, solved in CPU FP64.

        Each output minimizes mean squared error plus alpha times coefficient
        squared norm. Native FP32 inputs and stored weights remain unchanged in
        precision; this changes fitting, not inference or the residual objective.
        """
        if self.hidden:
            raise ValueError('Nonlinear Fusion requires iterative normal fitting')
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Fusion ridge requires positive finite regularization')
        a, g, x, y = self.inputs(appearance, geometry, appearance_match, geometry_match)
        errors = []
        for layer, design, target in [(self.to_geometry,x,g),(self.to_appearance,y,a)]:
            design, target = design.double().cpu().numpy(), target.double().cpu().numpy()
            coefficient, intercept = ridge_predict(design,target,np.ones(len(design),bool),alpha,parameters=True)
            layer.weight.copy_(torch.from_numpy(coefficient.T))
            layer.bias.copy_(torch.from_numpy(intercept))
            errors.append(float(np.square(design@coefficient+intercept-target).mean()))
        details = dict(alpha=alpha, fitting_mse=errors, solver='CPU FP64 ridge; native FP32 input and parameter storage')
        if self.scaling != 'raw':
            # Fit uncertainty of the actually stored FP32 mean predictor. The
            # Gaussian likelihood's log-variance term prevents free inflation.
            residuals = self.components(appearance,geometry,appearance_match,geometry_match)[:2]
            details['variance'] = []
            for layer, design, residual in [(self.log_variance_g,x,residuals[0]),
                                           (self.log_variance_a,y,residuals[1])]:
                values = design.double().cpu().numpy()
                inputs = values if self.scaling == 'conditional' else values[:,:0]
                _, fitted = conditional_log_variance(inputs,residual.double().cpu().numpy(),
                                                    np.ones(len(values),bool),alpha)
                layer.weight.zero_()
                if self.scaling == 'conditional':
                    layer.weight.copy_(torch.tensor(fitted['coefficient'])[None])
                layer.bias.fill_(fitted['intercept'])
                details['variance'].append(fitted)
        return details

    def predictions(self, x, y):
        predicted_g, predicted_a = self.to_geometry(x), self.to_appearance(y)
        if self.hidden:
            predicted_g = predicted_g+self.geometry_adapter(x)
            predicted_a = predicted_a+self.appearance_adapter(y)
        return predicted_g, predicted_a

    def components(self, appearance, geometry, appearance_match, geometry_match):
        """Return A-to-G error, G-to-A error, and the original detached-target loss."""
        a, g, x, y = self.inputs(appearance,geometry,appearance_match,geometry_match)
        predicted_g, predicted_a = self.predictions(x,y)
        loss = ((predicted_g-g.detach()).square().mean() +
                (predicted_a-a.detach()).square().mean()) / 2
        return (predicted_g-g).square().mean(1), (predicted_a-a).square().mean(1), loss

    def features(self, appearance, geometry, appearance_match, geometry_match, semantic=None):
        """Unified features retain both representations, matching and innovations.

        Raw normalized branch features form residual connections: learning a
        cross-branch predictor cannot erase their independent normality evidence.
        The unified density, rather than a sum of calibrated branch scores,
        determines how these features contribute to final anomaly ranking.
        """
        a, g, x, y = self.inputs(appearance, geometry, appearance_match, geometry_match)
        # These fixed ablations isolate information supplied to the same normal
        # Head. They do not refit predictors or alter the branch Memory evidence.
        if self.feature_view in ('full', 'relations'):
            predicted_g, predicted_a = self.predictions(x,y)
            blocks = ([x,y] if self.feature_view == 'full' else [x[:,-2:],y[:,-2:]])
            blocks += [g-predicted_g,a-predicted_a]
        else:
            blocks = {'support':[x,y], 'features':[a,g], 'memory':[x[:,-2:],y[:,-2:]]}[self.feature_view]
        if self.semantic_features:
            if semantic is None or semantic.shape != (len(a),19):
                raise ValueError('Semantic Fusion requires all19normal class energies')
            blocks.append(semantic.to(a))
        return torch.cat(blocks, dim=1)

    def forward(self, appearance, geometry, appearance_match, geometry_match):
        geometry_error, appearance_error, loss = self.components(
            appearance, geometry, appearance_match, geometry_match)
        if self.scaling != 'raw':
            _, _, x, y = self.inputs(appearance,geometry,appearance_match,geometry_match)
            # Conditional conformance uses squared standardized innovations.
            # The normal likelihood trains variance; log variance is not added
            # to the anomaly score, which is calibrated on separate normal rows.
            geometry_error = geometry_error*torch.exp(-self.log_variance_g(x).squeeze(1))
            appearance_error = appearance_error*torch.exp(-self.log_variance_a(y).squeeze(1))
        residual = {'both':(geometry_error+appearance_error)/2,
                    'a_to_g':geometry_error, 'g_to_a':appearance_error}[self.direction]
        return residual, loss

class SERVE(nn.Module):
    """Single-pass model with serializable representations, references and Fusion."""
    def __init__(self, memory_size=512, stages=(1, 2, 3), appearance_layer='embedding', output_recipe='raw',
                 appearance_memory_selection='class_balanced', geometry_input='spatial',
                 geometry_memory_selection='class_balanced', geometry_retrieval='k4', fusion_direction='both', fusion_scaling='raw', anomaly_head='legacy', fusion_hidden=0, semantic_features=False, head_metric='full', head_capacity=512, feature_view='full', head_output='raw', geometry_calibration='global'):
        super().__init__()
        stages = tuple(stages)
        widths = {1: 72, 2: 144, 3: 252, 4: 504}
        if not stages or len(set(stages)) != len(stages) or any(s not in widths for s in stages):
            raise ValueError('Invalid Geometry feature stages')
        if sum(widths[s] for s in stages) > 504:
            raise ValueError('Selected spatial stages exceed the existing adapter input')
        if appearance_layer not in ('embedding','decoded') or output_recipe not in ('raw','spatial'):
            raise ValueError('Invalid Appearance layer or output recipe')
        if geometry_input not in ('spatial', 'decoded'):
            raise ValueError('Invalid Geometry input')
        self.stages = stages
        self.geometry_input = geometry_input
        self.appearance_layer, self.output_recipe = appearance_layer, output_recipe
        self.score_version = SCORE_VERSION + ('_decoded' if appearance_layer == 'decoded' else '') + ('_spatial' if output_recipe == 'spatial' else '')
        if geometry_input == 'decoded':
            self.score_version += '_local_geometry'
        if geometry_retrieval != 'k4':
            self.score_version += '_geometry_'+geometry_retrieval
        if fusion_direction != 'both':
            self.score_version += '_fusion_'+fusion_direction
        if fusion_scaling != 'raw':
            self.score_version += '_'+fusion_scaling+'_variance'
        dimensions = 72 if appearance_layer == 'decoded' else 48
        self.variant, self.mode = 'dual_memory', 'normal_dual_memory'
        self.appearance = NormalHypothesis('semantic')
        self.geometry = SpatialGeometryHead() if geometry_input == 'spatial' else GeometryHead()
        self.appearance_memory = NormalMemory(dimensions, memory_size, appearance_memory_selection)
        self.geometry_memory = NormalMemory(64, memory_size, geometry_memory_selection, geometry_retrieval)
        self.fusion = ComplementaryFusion(dimensions, 64, fusion_direction, fusion_scaling, fusion_hidden, semantic_features, feature_view)
        if feature_view != 'full' and anomaly_head == 'legacy':
            raise ValueError('Feature views require a unified Head')
        if fusion_hidden:
            self.score_version += '_fusion_mlp'+str(fusion_hidden)
        if semantic_features:
            if anomaly_head == 'legacy':
                raise ValueError('Semantic Fusion features require a unified Head')
            self.score_version += '_semantic_features'
        if anomaly_head not in ('legacy', 'gaussian', 'mixture', 'memory', 'tied', 'tied_uniform', 'tied_support', 'semantic', 'frontier'):
            raise ValueError('Unknown unified anomaly head')
        if head_metric not in ('full','blocks','diagonal') or (head_metric != 'full' and anomaly_head != 'memory'):
            raise ValueError('Restricted covariance requires a unified Memory Head')
        if head_capacity <= 0 or (head_capacity != 512 and anomaly_head != 'memory'):
            raise ValueError('Joint reference capacity requires a Memory Head')
        self.head_metric = head_metric
        self.anomaly_head = anomaly_head
        if head_output not in ('raw','local_frame','range_scale','range_center') or (anomaly_head == 'legacy' and head_output != 'raw'):
            raise ValueError('Invalid unified Head output recipe')
        self.head_output = head_output
        if geometry_calibration not in ('global','range_scale','range'):
            raise ValueError('Invalid Geometry calibration recipe')
        self.geometry_calibration = geometry_calibration
        if geometry_calibration != 'global':
            self.register_buffer('geometry_range_quantiles', torch.zeros(4,4,dtype=torch.float64))
            self.register_buffer('geometry_range_fitted', torch.tensor(False))
            self.score_version += '_gcal_'+geometry_calibration
        if anomaly_head != 'legacy':
            if anomaly_head.startswith('tied'):
                rule={'tied':'empirical','tied_uniform':'uniform','tied_support':'support'}[anomaly_head]
                self.head=TiedMixtureHead(sum(self.fusion.feature_sizes),rule=rule)
            else:
                self.head = {'gaussian':GaussianHead, 'mixture':MixtureHead, 'memory':MemoryHead, 'semantic':SemanticHead, 'frontier':FrontierHead}[anomaly_head](sum(self.fusion.feature_sizes))
            self.score_version += '_unified_'+anomaly_head
            if anomaly_head == 'memory':
                sizes = self.fusion.feature_sizes
                self.head = MemoryHead(sum(sizes), capacity=head_capacity, blocks=(sizes if head_metric == 'blocks' else [1]*sum(sizes)) if head_metric != 'full' else None)
                if head_metric != 'full':
                    self.score_version += '_'+head_metric
                if head_capacity != 512:
                    self.score_version += '_refs'+str(head_capacity)
            if feature_view != 'full':
                self.score_version += '_view_'+feature_view
            if head_output != 'raw':
                self.score_version += '_output_'+head_output
        if head_output.startswith('range_'):
            for name in ('centers','locations','scales'):
                self.register_buffer('head_range_'+name, torch.zeros(4,dtype=torch.float64))
            self.register_buffer('head_range_fitted', torch.tensor(False))

        self.register_buffer('score_quantiles', torch.zeros(4, 4, dtype=torch.float64))
        self.register_buffer('calibrated', torch.tensor(False))
        if output_recipe == 'spatial':
            self.register_buffer('range_centers', torch.zeros(4, dtype=torch.float64))
            self.register_buffer('range_scales', torch.ones(4, dtype=torch.float64))
            self.register_buffer('range_fitted', torch.tensor(False))

    def encode(self, sample, positions=None):
        # One native backbone pass supplies decoded Appearance and aligned taps.
        raw, context = geometry_context(self.appearance, sample, positions, self.stages, detach=False)
        appearance_full = self.appearance.appearance_features(sample, raw)
        energy_full = self.appearance.feature_energy(appearance_full)
        selected = slice(None) if positions is None else positions
        inputs = torch.cat((F.normalize(raw[selected], dim=1), F.normalize(context, dim=1)), 1)
        # The local ablation replaces context with its saved normal constant;
        # the spatial head replaces decoded features with its normal constant.
        geometry = self.geometry(inputs, local=self.geometry_input == 'decoded')
        return dict(appearance=raw[selected] if self.appearance_layer == 'decoded' else appearance_full[selected], geometry=geometry,
                    semantic=energy_full[selected], appearance_full=appearance_full,
                    semantic_full=energy_full, context=context)

    def loss(self, sample, *, angular_target=None, angular_valid=None, fusion_weight=0., geometry_objective='cdf', encoded=None):
        if geometry_objective not in ('cdf','relation'):
            raise ValueError('Unknown Geometry continuation objective')
        positions = sample['queries']
        if encoded is None:
            encoded = self.encode(sample, positions)
        native, terms = self.appearance.loss(sample, features=encoded['appearance_full'])
        if angular_target is None:
            target, valid = descriptors(sample['xyzi'].detach().cpu().numpy()[:, :3])
            angular_target = torch.as_tensor(target, device=positions.device, dtype=torch.float32)
            angular_valid = torch.as_tensor(valid, device=positions.device)
        valid = angular_valid[positions] & sample['allowed'][positions].any(1)
        if not bool(valid.any()):
            raise ValueError('No normal angular supervision in this batch')
        latent, target = encoded['geometry'][valid], angular_target[positions][valid]
        if geometry_objective == 'relation':
            if int(valid.sum()) < 2:
                raise ValueError('Normal relation supervision requires at least two valid queries')
            geometric = geometric_relation_loss(latent,target)
        else:
            geometric = angular_distribution_loss(self.geometry.decoder(latent),target,'cumulative')
        fusion_loss = native.new_zeros(())
        if fusion_weight:
            am = self.appearance_memory(encoded['appearance'])
            gm = self.geometry_memory(encoded['geometry'])
            _, fusion_loss = self.fusion(encoded['appearance'], encoded['geometry'], am, gm)
        total = native + geometric + fusion_weight*fusion_loss
        terms = dict(terms, geometry=geometric.detach(), fusion=fusion_loss.detach())
        if not self.training:
            self.development_prediction = encoded['semantic_full'].argmin(1).detach()
            self.development_semantic_prediction = self.development_prediction
            self.development_raw_score = encoded['semantic_full'].amin(1).detach()
            self.development_diagnostics = {}
        return total, terms

    def invalidate_references(self):
        """Call after an optimizer update affecting either representation."""
        self.appearance_memory.fitted.fill_(False)
        self.geometry_memory.fitted.fill_(False)
        self.fusion.conditions_fitted.fill_(False)
        self.calibrated.fill_(False)
        if self.anomaly_head != 'legacy':
            self.head.fitted.fill_(False)
        if self.output_recipe == 'spatial':
            self.range_fitted.fill_(False)
        if self.head_output.startswith('range_'):
            self.head_range_fitted.fill_(False)
        if self.geometry_calibration != 'global':
            self.geometry_range_fitted.fill_(False)

    @torch.no_grad()
    def fit_memories(self, appearance, geometry, labels, seed=206, distance=None):
        # A failed second fit must never leave mixed old/new references usable.
        self.invalidate_references()
        a = self.appearance_memory.fit(appearance, labels, seed)
        g = self.geometry_memory.fit(geometry, labels, seed, distance=distance)
        self.fusion.fit_conditions(self.appearance_memory(appearance), self.geometry_memory(geometry))
        self.calibrated.fill_(False)
        return dict(appearance_indices=a.tolist(), geometry_indices=g.tolist())

    @staticmethod
    def semantic_ambiguity(energy):
        energy = energy.double()
        return -energy.mean(1) - .1 * torch.logsumexp(-energy / .1, dim=1)

    def score_components(self, appearance, geometry, energy, include_support=False):
        am, gm = self.appearance_memory(appearance), self.geometry_memory(geometry)
        if self.anomaly_head == 'legacy':
            residual, _ = self.fusion(appearance, geometry, am, gm)
        else:
            residual = self.head(self.fusion.features(appearance, geometry, am, gm, energy))
        # Existing relative Appearance energy, evaluated in FP64 before calibration.
        relative = self.semantic_ambiguity(energy)
        values = torch.stack((relative, am[:, 0], gm[:, 0], residual.double()), 1)
        return torch.cat((values, am[:,1:2], gm[:,1:2]),1) if include_support else values

    @torch.no_grad()
    def fit_score_calibration(self, appearance, geometry, energy, distance=None):
        self.calibrated.fill_(False)
        values = self.score_components(appearance, geometry, energy)
        q = torch.quantile(values, values.new_tensor([.25, .5, .75, .99]), dim=0).T
        if not bool(torch.isfinite(q).all()) or bool(((q[:, 2]-q[:, 0]) <= 1e-12).any()):
            raise ValueError('Degenerate normal score calibration')
        self.score_quantiles.copy_(q)
        range_fit = None
        if self.output_recipe == 'spatial':
            self.range_fitted.fill_(False)
            if distance is None:
                raise ValueError('Spatial output requires normal range calibration')
            distance = np.asarray(distance, np.float64)
            if distance.shape != (len(values),) or not np.isfinite(distance).all() or np.any(distance <= 0):
                raise ValueError('Invalid normal calibration ranges')
            raw_appearance = ((values[:, :2]-q[:2, 1])/(q[:2, 2]-q[:2, 0])).sum(1).cpu().numpy()
            range_fit = calibration(distance, raw_appearance, 'physical')
            self.range_centers.copy_(torch.tensor(range_fit['centers'], dtype=torch.float64))
            self.range_scales.copy_(torch.tensor(range_fit['scales'], dtype=torch.float64))
            self.range_fitted.fill_(True)
        head_range_fit = None
        if self.head_output.startswith('range_'):
            self.head_range_fitted.fill_(False)
            distance = np.asarray(distance, np.float64)
            if distance.shape != (len(values),) or not np.isfinite(distance).all() or np.any(distance <= 0):
                raise ValueError('Invalid normal Head calibration ranges')
            # Match the FP32 raw scores emitted by native inference before the
            # inherited CPU spatial operators. Fit only held-out normal scans.
            head_range_fit = calibration(distance,values[:,3].float().double().cpu().numpy(),'physical')
            for name in ('centers','locations','scales'):
                getattr(self,'head_range_'+name).copy_(torch.tensor(head_range_fit[name],dtype=torch.float64))
            self.head_range_fitted.fill_(True)
        geometry_range_fit = None
        if self.geometry_calibration != 'global':
            self.geometry_range_fitted.fill_(False)
            distance = np.asarray(distance, np.float64)
            if distance.shape != (len(values),) or not np.isfinite(distance).all() or np.any(distance <= 0):
                raise ValueError('Invalid normal Geometry calibration ranges')
            bands = np.digitize(distance, [10.,20.,35.])
            rows, counts = [], []
            for band in range(4):
                mask = torch.as_tensor(bands == band, device=values.device)
                if int(mask.sum()) < 2:
                    raise ValueError('Insufficient normal Geometry range support')
                row = torch.quantile(values[mask,2], values.new_tensor([.25,.5,.75,.99]))
                if not bool(torch.isfinite(row).all()) or row[2]-row[0] <= 1e-12:
                    raise ValueError('Degenerate normal Geometry range calibration')
                rows.append(row); counts.append(int(mask.sum()))
            self.geometry_range_quantiles.copy_(torch.stack(rows))
            self.geometry_range_fitted.fill_(True)
            geometry_range_fit = dict(boundaries=[10.,20.,35.], counts=counts,
                quantiles=self.geometry_range_quantiles.cpu().tolist(), recipe=self.geometry_calibration)
        self.calibrated.fill_(True)
        return dict(component_quantiles=q.cpu().tolist(), range=range_fit, head_range=head_range_fit,
                    geometry_range=geometry_range_fit)

    def geometry_scores(self, matching, sample, encoded=None):
        """Normal-only physical-range calibration with the original bounded excess.

        Hard 10/20/35m bands match the historical Ordered Geometry recipe.
        range_scale changes only IQR; range also uses each band's normal q99.
        Branch features, Memory retrieval and Fusion feature inputs stay intact.
        """
        if self.geometry_calibration == 'global':
            return normal_excess(matching, self.score_quantiles[2])
        if not bool(self.geometry_range_fitted):
            raise ValueError('Geometry requires normal range calibration')
        distance = np.linalg.norm(sample['xyzi'][:,:3].detach().cpu().numpy().astype(np.float64),axis=1)
        bands = torch.as_tensor(np.digitize(distance,[10.,20.,35.]),device=matching.device)
        q = self.geometry_range_quantiles[bands]
        threshold = q[:,3] if self.geometry_calibration == 'range' else self.score_quantiles[2,3]
        return ((matching-threshold)/(q[:,2]-q[:,0])).clamp(0,1)

    def spatial_appearance(self, appearance, sample):
        """Apply the retained label-free range/median/max/frame-IQR recipe.

        Every actual return participates. Keep the original 32-neighbor query
        even though aggregation uses eight: changing query width can change ties.
        """
        if not bool(self.range_fitted):
            raise ValueError('Normal range calibration must be fitted')
        xyz = sample['xyzi'][:, :3].detach().cpu().numpy()
        distance = np.linalg.norm(xyz.astype(np.float64), axis=1)
        values = appearance.detach().cpu().numpy()/np.interp(distance,
            self.range_centers.cpu().numpy(), self.range_scales.cpu().numpy())
        return self.local_frame(values,sample).to(appearance.device)

    def local_frame(self, values, sample):
        """Inherited exact spatial operators over every actual scan return."""
        xyz = sample['xyzi'][:,:3].detach().cpu().numpy()
        if len(xyz) < 33:
            raise ValueError('Spatial output requires at least 33 actual returns')
        near, distances = sample['_spatial_neighbors'] if '_spatial_neighbors' in sample else other_neighbors(xyz, 32)
        classes = np.zeros(len(xyz), np.int8)
        median = aggregate(values, classes, near, distances, 8, 1., False, 'median')
        composed = aggregate(median, classes, near, distances, 8, .25, False, 'max')
        normalized, _ = frame_scores(composed)
        return torch.as_tensor(normalized['iqr'], device=sample['xyzi'].device, dtype=torch.float64)

    def unified_scores(self, raw, sample):
        """Own normal range calibration, then the fixed local/frame recipe.

        Range scale removes heteroscedastic normal score spread around the global
        normal median. Range center additionally removes the local normal median.
        Neither uses anomaly labels or the Appearance calibration parameters.
        """
        raw = raw.float()
        if self.head_output == 'raw':
            return raw
        values = raw.detach().double().cpu().numpy()
        if self.head_output.startswith('range_'):
            if not bool(self.head_range_fitted):
                raise ValueError('Unified Head requires normal range calibration')
            distance = np.linalg.norm(sample['xyzi'][:,:3].detach().cpu().numpy().astype(np.float64),axis=1)
            centers = self.head_range_centers.cpu().numpy()
            location = (np.interp(distance,centers,self.head_range_locations.cpu().numpy())
                        if self.head_output == 'range_center' else float(self.score_quantiles[3,1]))
            values = (values-location)/np.interp(distance,centers,self.head_range_scales.cpu().numpy())
        return self.local_frame(values,sample).to(raw.device)

    def joint_excess(self, values, sample, encoded):
        return normal_excess(values[:, 3], self.score_quantiles[3])

    def appearance_scores(self, values, sample):
        """Native raw/spatial Appearance scores, retaining FP64 until final fusion."""
        q = self.score_quantiles
        scale = q[:, 2]-q[:, 0]
        raw = ((values[:, :2]-q[:2, 1])/scale[:2]).sum(1)
        spatial = self.spatial_appearance(raw, sample) if self.output_recipe == 'spatial' else raw
        return raw, spatial

    def predict(self, sample, readout='joint', include_readouts=False, include_support=False, evidence=None):
        allowed = ('joint', 'appearance', 'geometry', 'fixed_fusion')
        if self.output_recipe == 'spatial':
            allowed += ('raw_joint','raw_appearance','raw_fixed_fusion')
        if readout not in allowed:
            raise ValueError('Unknown readout for this integrated SERVE configuration')
        if not bool(self.calibrated):
            raise ValueError('Rebuild both Memories, fit Fusion and calibrate before inference')
        encoded = self.encode(sample)
        if evidence is not None:
            encoded['evidence'] = evidence
        parts, reference_ids = [], []
        alternate = encoded.get('alternate_appearance')
        for start in range(0, len(encoded['appearance']), 8192):
            sl = slice(start,start+8192)
            inputs = encoded['appearance'][sl],encoded['geometry'][sl],encoded['semantic'][sl]
            if alternate is None:
                part = self.score_components(*inputs,include_support=include_support)
            else:
                part, ids = self.score_components(*inputs,include_support=include_support,
                                                  alternate=alternate[sl],references=True)
                reference_ids.append(ids)
            parts.append(part)
        if reference_ids:
            encoded['joint_references'] = torch.cat(reference_ids)
        values = torch.cat(parts)
        support = values if include_support else None
        values = values[:,:4]
        energy = encoded['semantic']
        if self.anomaly_head != 'legacy' and readout in ('joint','raw_joint') and not include_readouts and not include_support:
            # Deployment applies only the declared unified Head recipe. Legacy
            # controls are requested explicitly for ablation studies.
            score = values[:,3].float() if readout == 'raw_joint' else self.unified_scores(values[:,3],sample).float()
            confidence = (-energy).softmax(1).amax(1)
            return dict(score=score, raw_score=score, semantic=energy.argmin(1),
                        semantic_only=energy.argmin(1), confidence=confidence,
                        semantic_confidence=confidence, semantic_score=energy.amin(1))
        q = self.score_quantiles
        raw_appearance, appearance = self.appearance_scores(values, sample)
        geometry = self.geometry_scores(values[:, 2], sample, encoded)
        interaction = self.joint_excess(values, sample, encoded)
        # Spatial corroboration suppresses isolated high joint distances while
        # retaining the calibrated [0, 1] scale for coherent local evidence.
        xyz = sample['xyzi'][:, :3].detach().cpu().numpy()
        neighbors, distances = sample['_spatial_neighbors'] if '_spatial_neighbors' in sample else other_neighbors(xyz, 32)
        # Restrict corroboration to neighbors assigned the same semantic class.
        classes = energy.argmin(1).detach().cpu().numpy()
        local_joint = aggregate(interaction.detach().cpu().numpy(), classes,
                                neighbors, distances, 8, 1., True, 'median')
        interaction = torch.as_tensor(local_joint, device=interaction.device, dtype=interaction.dtype)
        scores = dict(joint=appearance+geometry+interaction, appearance=appearance,
                      geometry=geometry, fixed_fusion=appearance+geometry)
        if self.anomaly_head != 'legacy':
            scores['joint'] = self.unified_scores(values[:,3],sample)
        if self.output_recipe == 'spatial':
            scores.update(raw_joint=raw_appearance+geometry+interaction,
                          raw_appearance=raw_appearance, raw_fixed_fusion=raw_appearance+geometry)
            if self.anomaly_head != 'legacy':
                scores['raw_joint'] = values[:, 3]
        if evidence is not None:
            evidence.update(ambiguity=values[:, 0], appearance_radius=values[:, 1],
                            geometry_distance=values[:, 2], joint_distance=values[:, 3],
                            A=appearance, G=geometry, reference_ids=encoded['joint_references'],
                            interaction=interaction)
        score = scores[readout]
        energy = encoded['semantic']
        result = dict(score=score.float(), raw_score=score.float(), semantic=energy.argmin(1),
                    semantic_only=energy.argmin(1), confidence=(-energy).softmax(1).amax(1),
                    semantic_confidence=(-energy).softmax(1).amax(1), semantic_score=energy.amin(1),
                    appearance_score=appearance.float(), geometry_score=geometry.float(),
                    fixed_fusion_score=scores['fixed_fusion'].float(),
                    fusion_residual=interaction.float())
        if include_support:
            result['support_values'] = support
            result['appearance_support_score'] = appearance
            result['geometry_features'] = encoded['geometry']
        result.update({name+'_score':value.float() for name,value in scores.items() if name.startswith('raw_')})
        return result

    def forward(self, sample):
        return self.predict(sample)['score']

    def predict_readouts(self, sample):
        prediction = self.predict(sample, include_readouts=True)
        result = dict(joint=prediction,
            appearance=dict(prediction, score=prediction['appearance_score'], raw_score=prediction['appearance_score']),
            fixed_fusion=dict(prediction, score=prediction['fixed_fusion_score'], raw_score=prediction['fixed_fusion_score']),
            geometry=dict(prediction, score=prediction['geometry_score'], raw_score=prediction['geometry_score']))
        if self.output_recipe == 'spatial':
            for name in ('raw_joint','raw_appearance','raw_fixed_fusion'):
                result[name] = dict(prediction, score=prediction[name+'_score'], raw_score=prediction[name+'_score'])
        return result

    @staticmethod
    def from_checkpoint(saved, device):
        config = saved.get('config', {})
        if (saved.get('version') != VERSION or config.get('architecture') != ARCHITECTURE
                or config.get('variant') != 'dual_memory'):
            raise ValueError('Incompatible integrated SERVE checkpoint')
        model = SERVE(config['memory_size'], config['geometry_stages'],
                      config.get('appearance_layer','embedding'), config.get('output_recipe','raw'),
                      config.get('appearance_memory_selection','class_balanced'),
                      config.get('geometry_input','spatial'),
                      config.get('geometry_memory_selection','class_balanced'),
                      config.get('geometry_retrieval','k4'),config.get('fusion_direction','both'),config.get('fusion_scaling','raw'),config.get('anomaly_head','legacy'),config.get('fusion_hidden',0),config.get('semantic_features',False),config.get('head_metric','full'),config.get('head_capacity',512),config.get('feature_view','full'),config.get('head_output','raw'),config.get('geometry_calibration','global'))
        if config.get('score_version') != model.score_version:
            raise ValueError('Integrated SERVE score configuration changed')
        model.load_state_dict(saved['model'], strict=True)
        if model.anomaly_head != 'legacy' and not bool(model.head.fitted):
            raise ValueError('Integrated SERVE checkpoint lacks fitted Unified Head')
        if not all(bool(x) for x in [model.calibrated, model.appearance_memory.fitted,
                                    model.geometry_memory.fitted, model.fusion.conditions_fitted]):
            raise ValueError('Integrated SERVE checkpoint lacks fitted references')
        if model.output_recipe == 'spatial' and not bool(model.range_fitted):
            raise ValueError('Integrated SERVE checkpoint lacks normal range calibration')
        if model.head_output.startswith('range_') and not bool(model.head_range_fitted):
            raise ValueError('Integrated SERVE checkpoint lacks normal Head range calibration')
        if model.geometry_calibration != 'global' and not bool(model.geometry_range_fitted):
            raise ValueError('Integrated SERVE checkpoint lacks normal Geometry range calibration')
        return model.to(device).eval()

BACKBONE_MODULES = ()

MEMORY_SIZE = 512

READOUT = 'joint'

class GeometryOrbitAdapter(nn.Module):
    """Learn the normal eight-heading Geometry correction from two observed headings."""
    def __init__(self):
        super().__init__()
        self.network = nn.Linear(468, 64)
        nn.init.zeros_(self.network.weight)
        nn.init.zeros_(self.network.bias)
        self.register_buffer('geometry_weight', torch.zeros(64, 64))

    def forward(self, context, geometry):
        return self.network(context) + geometry @ self.geometry_weight

    @torch.no_grad()
    def fit(self, contexts, geometries):
        # Joint ridge fit gives observed Geometry and context equal mean channel variance.
        scale = (contexts.var((0, 1)).mean() / geometries.var((0, 1)).mean()).sqrt()
        inputs = torch.cat((contexts, geometries * scale), dim=-1)
        source = inputs.flatten(0, 1).double().cpu().numpy()
        correction = geometries.mean(1, keepdim=True) - geometries
        target = correction.flatten(0, 1).double().cpu().numpy()
        weight, bias = ridge_predict(source, target, slice(None), .01*source.var(0).mean(), parameters=True)
        self.network.weight.copy_(torch.from_numpy(weight[:contexts.shape[-1]].T))
        self.geometry_weight.copy_(torch.from_numpy(weight[contexts.shape[-1]:] * scale.item()))
        self.network.bias.copy_(torch.from_numpy(bias))

class SharedScene(nn.Module):
    """Two normal views learn a common code for the principal directions of fine structure."""
    def __init__(self):
        super().__init__()
        self.from_appearance = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 16))
        self.from_geometry = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))

        self.reliability = nn.Linear(32, 1)
        nn.init.zeros_(self.reliability.weight)
        nn.init.zeros_(self.reliability.bias)

    def fuse(self, a, g):
        weight = .25 + .5 * self.reliability(torch.cat((a, g), dim=1)).sigmoid()
        return torch.lerp(a, g, weight)

    def forward(self, appearance, geometry):
        a = self.from_appearance(F.normalize(appearance, dim=1) * math.sqrt(48))
        g = self.from_geometry(F.normalize(geometry, dim=1) * math.sqrt(64))
        return a, g

    @torch.enable_grad()
    def fit(self, appearance, geometry, context):
        # Anchor coordinates to standardized principal modes of normal fine structure.
        fine = context[:, :72].double()
        fine = fine - fine.mean(0)
        eigenvalues, axes = torch.linalg.eigh(fine.T @ fine / len(fine))
        target = ((fine @ axes[:, -16:]) / eigenvalues[-16:].clamp_min(1e-10).sqrt()).float()
        generator = torch.Generator(device=appearance.device).manual_seed(SEED)
        batches = (torch.randint(len(target), (256,), generator=generator, device=appearance.device)
                   for _ in range(512))
        self.optimize(appearance, geometry, target, batches)

    @torch.enable_grad()
    def optimize(self, appearance, geometry, target, batches, probe=None):
        best, flat = float("inf"), 0
        self.requires_grad_(True)
        optimizer = torch.optim.AdamW(self.parameters(), lr=.002)
        for step, idx in enumerate(batches):
            a, g = self(appearance[idx], geometry[idx])
            prediction = F.mse_loss(self.fuse(a, g), target[idx])
            agreement = F.mse_loss(a, g)
            loss = prediction + .1 * agreement
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step in (0, 255, 511):
                print(f'shared scene step {step+1}: prediction {prediction.item():.6f}, agreement {agreement.item():.6f}', flush=True)
            if probe is not None and (step+1)%512==0:
                with torch.no_grad():
                    left,right = self(appearance[probe],geometry[probe])
                    watched = (F.mse_loss(self.fuse(left,right),target[probe])+.1*F.mse_loss(left,right)).item()
                if watched < .995*best:
                    best,flat = watched,0
                else:
                    flat += 1
                print('shared scene step',step+1,'normal probe loss',watched,'flat windows',flat,flush=True)
                if flat>=3: break
        self.requires_grad_(False)

def surrounding_context(xyz, values, width, ids, observed=None):
    """Equal-weight neighboring occupied cells. Exclude the query cell in all directions."""
    cells=np.floor(xyz/width).astype(np.int64)
    cells-=cells.min(0)-1
    shape=tuple(cells.max(0)+2)
    keys=np.ravel_multi_index(cells.T,shape)
    unique,first,inverse=np.unique(keys,return_index=True,return_inverse=True)
    order=np.argsort(inverse,kind='stable')
    counts=np.bincount(inverse)
    starts=np.r_[0,np.cumsum(counts[:-1])]
    if observed is None:
        sums_by_cell=np.add.reduceat(values[order].astype(np.float64),starts,axis=0)
    else:
        counts=np.add.reduceat(observed[order].astype(np.int64),starts)
        sums_by_cell=np.add.reduceat((values*observed[:,None])[order].astype(np.float64),starts,axis=0)
    means=sums_by_cell/counts.clip(min=1)[:,None]
    requested=inverse[ids]
    bin_ids,reverse=np.unique(requested,return_inverse=True)
    coordinates=cells[first[bin_ids]]
    sums=np.zeros((len(bin_ids),values.shape[1]))
    mass=np.zeros(len(bin_ids),dtype=np.int64)
    # Each occupied face neighbor receives one vote, independent of return density.
    for axis in range(3):
        for sign in (-1,1):
            shifted=coordinates.copy()
            shifted[:,axis]+=sign
            wanted=np.ravel_multi_index(shifted.T,shape)
            idx=np.searchsorted(unique,wanted).clip(max=len(unique)-1)
            ok=(unique[idx]==wanted)&(counts[idx]>0)
            sums[ok]+=means[idx[ok]]
            mass+=ok
    return (sums/mass.clip(min=1)[:,None])[reverse],mass[reverse]

def neighbor_design(sample,encoded,ids,observed=None):
    xyz=sample['xyzi'][:,:3].detach().cpu().numpy()
    meanings=torch.softmax(-encoded['semantic_full'],dim=1).detach().cpu().numpy()
    if observed is not None:
        full=np.zeros((len(xyz),meanings.shape[1]),dtype=meanings.dtype)
        full[observed]=meanings
        meanings=full
    blocks=[]
    for width in (.75,2.25):
        context,count=surrounding_context(xyz,meanings,width,ids,observed)
        blocks.extend((context,count[:,None]/6))
    return np.column_stack(blocks)

def paired_context_permutation(frames,classes,bands):
    """Permute within observed frame/class/range strata, preserving singleton rows."""
    groups=torch.stack((frames,classes,bands),1).cpu().numpy()
    _,inverse=np.unique(groups,axis=0,return_inverse=True)
    order=np.argsort(inverse,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(inverse[order]))+1,len(order)]
    rng=np.random.default_rng(SEED)
    perm=np.arange(len(frames))
    for left,right in zip(starts[:-1],starts[1:]):
        group=rng.permutation(order[left:right])
        perm[group]=np.roll(group,1)
    return torch.from_numpy(perm).to(frames.device)

class ConditionalReferences(nn.Module):
    """Learn how a scene redistributes probability across the fixed joint Memory."""

    def __init__(self, capacity):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(41,64),nn.GELU(),nn.Linear(64,capacity))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer('log_prior',torch.full((4,capacity),-math.log(capacity)))
        self.register_buffer('quantiles',torch.zeros(4,dtype=torch.float64))

    @staticmethod
    def range_band(distance):
        return torch.bucketize(distance.contiguous(),distance.new_tensor([10.,20.,35.]),right=True)

    def logits(self, context, distance):
        # The normal fitting population spans 2.5 to 50 metres. The same
        # physical range bins provide the context-free comparison distribution.
        r = torch.log1p(distance.clamp(2.5,50.)) / math.log(51.)
        prior = self.log_prior[self.range_band(distance)]
        seen = (context[:,19]>0) | (context[:,39]>0)
        correction = self.network(torch.cat((context,r[:,None]),1))
        logits = prior + correction*seen[:,None]
        return logits,prior

    def surprise(self, context, distance, ids, *, weights=False):
        logits,prior = self.logits(context,distance)
        # The event is observing any of this query's four closest fixed normal
        # prototypes. Global rarity cancels in log P(event|r) - log P(event|c,r).
        marginal = torch.logsumexp(prior.gather(1,ids),1)
        conditional = torch.logsumexp(F.log_softmax(logits,1).gather(1,ids),1)
        surprise=marginal-conditional
        if weights:
            return surprise,logits.gather(1,ids).softmax(1)
        return surprise

    @torch.enable_grad()
    def fit(self, context, distance, ids, frames):
        probe_frames = torch.unique(frames,sorted=True)[4::8]
        probe = torch.isin(frames,probe_frames)
        train_ids = torch.where(~probe)[0]
        if not probe.any() or not len(train_ids):
            raise ValueError('Need separate normal fitting and probe frames')
        band = self.range_band(distance)
        for k in range(4):
            rows = train_ids[band[train_ids]==k]
            if not len(rows):
                raise ValueError('Normal fitting range band is empty')
            # One uniform pseudo-observation per prototype prevents log zero.
            counts = torch.bincount(ids[rows].reshape(-1),minlength=self.log_prior.shape[1]).float()+1
            self.log_prior[k].copy_((counts/counts.sum()).log())
        self.network.requires_grad_(True)
        optimizer = torch.optim.AdamW(self.network.parameters(),lr=.002)
        rng = torch.Generator(device=context.device).manual_seed(SEED)
        best, best_state, stale = float('inf'),None,0
        for epoch in range(32):
            order = train_ids[torch.randperm(len(train_ids),device=context.device,generator=rng)]
            for idx in order.split(1024):
                logits,_ = self.logits(context[idx],distance[idx])
                loss = -F.log_softmax(logits,1).gather(1,ids[idx]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                logits,_ = self.logits(context[probe],distance[probe])
                loss = -F.log_softmax(logits,1).gather(1,ids[probe]).mean().item()
            if not math.isfinite(loss):
                raise ValueError('Nonfinite normal reference prediction')
            if loss < best-.001:
                best,stale = loss,0
                best_state = {key:value.detach().clone() for key,value in self.network.state_dict().items()}
            else:
                stale += 1
                if stale>=4: break
        self.network.load_state_dict(best_state)
        self.network.requires_grad_(False)
        print('Normal reference support: epochs',epoch+1,'probe frames',len(probe_frames),
              'probe cross-entropy',best,flush=True)
        return best

class FineSupport(nn.Module):
    """Normal local shape codes, with repeatable variation inside semantic classes."""

    def __init__(self,joint_capacity):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(112,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,24))
        self.register_buffer('centers',torch.zeros(76,24,dtype=torch.float64))
        self.register_buffer('count',torch.tensor(0))
        self.register_buffer('quantiles',torch.zeros(4,dtype=torch.float64))
        self.register_buffer('local_prior',torch.zeros(4,76))
        self.register_buffer('local_given_joint',torch.zeros(4,joint_capacity,76))

    def codes(self, native, alternate):
        return self.encoder(native),self.encoder(alternate)

    @staticmethod
    def agreement(left,right,labels):
        # Center each view inside each observed normal class. Correlation of
        # the residual codes tests finer structure than class identity alone.
        indicator=F.one_hot(labels,19).to(left.dtype)
        count=indicator.sum(0).clamp_min(1)[:,None]
        def within(value):
            means=(indicator.T@value)/count
            return F.normalize(value-means[labels],dim=0)
        cross=within(left).T@within(right)
        diagonal=cross.diagonal()
        return (1-diagonal).square().mean()+(
            cross.square().sum()-diagonal.square().sum())/cross.numel()

    @torch.enable_grad()
    def fit(self,native,alternate,labels,frames):
        probe=torch.isin(frames,torch.unique(frames,sorted=True)[4::8])
        rows=torch.where(~probe)[0]
        observed=torch.bincount(labels[rows],minlength=19)>0
        probe &= observed[labels]
        if not probe.any() or not len(rows):
            raise ValueError('Need distinct fitting and probe frames with shared normal classes')
        self.encoder.requires_grad_(True)
        # This class readout supervises the encoder only. Deployment uses
        # normal feature centers fitted after restoring the selected encoder.
        classifier=nn.Linear(24,19,bias=False,device=native.device)
        optimizer=torch.optim.AdamW([*self.encoder.parameters(),*classifier.parameters()],lr=.001)
        generator=torch.Generator(device=native.device).manual_seed(SEED)
        def objective(idx):
            a,b=self.codes(native[idx],alternate[idx])
            weight=F.normalize(classifier.weight,dim=1)
            y=labels[idx]
            logits=16*torch.cat((F.normalize(a,dim=1),F.normalize(b,dim=1)))@weight.T
            semantic=F.cross_entropy(logits.masked_fill(~observed,-torch.inf),y.repeat(2))
            return semantic+self.agreement(a,b,y)
        best,params,stale=float('inf'),None,0
        for epoch in range(40):
            order=rows[torch.randperm(len(rows),generator=generator,device=rows.device)]
            for idx in order.split(512):
                loss=objective(idx)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                loss=objective(torch.where(probe)[0]).item()
            if not math.isfinite(loss):
                raise ValueError('Nonfinite shallow normal probe loss')
            if loss<best-.001:
                best,stale=loss,0
                params={k:v.detach().clone() for k,v in self.encoder.state_dict().items()}
            else:
                stale+=1
                if stale>=4: break
        self.encoder.load_state_dict(params)
        self.encoder.requires_grad_(False)
        with torch.no_grad():
            a,b=self.codes(native[rows],alternate[rows])
            midpoint=(F.normalize(a,dim=1).cpu().double()+F.normalize(b,dim=1).cpu().double())*.5
            x=midpoint.cpu().numpy(); y=labels[rows].cpu().numpy()
            rng=np.random.default_rng(SEED)
            modes=[]
            for label in np.unique(y):
                group=x[y==label]
                selected=rng.choice(len(group),min(4,len(group)),replace=False)
                modes.extend(fit_centroids(group,group[selected]))
            self.count.fill_(len(modes))
            self.centers[:len(modes)].copy_(torch.from_numpy(np.stack(modes)))
        print('Local normal codes: epochs',epoch+1,'probe objective',best,
              'fit/probe queries',len(rows),int(probe.sum()),'occupied centers',len(modes),flush=True)
        return best

    @torch.no_grad()
    def local_id(self,native,alternate):
        if not int(self.count):
            raise ValueError('Local normal reference centers require fitting')
        a,b=self.codes(native,alternate)
        a,b=(F.normalize(v,dim=1).cpu().double().numpy() for v in (a,b))
        # The nearest center under mean squared two-view distance is also
        # nearest to the midpoint. The view-separation term cancels for IDs.
        mid=(a+b)*.5
        centers=self.centers[:int(self.count)].cpu().numpy()
        ids=np.concatenate([cdist(mid[i:i+2048],centers).argmin(1) for i in range(0,len(mid),2048)])
        return torch.as_tensor(ids,device=native.device)

    def fit_pairing(self,local,refs,weights,bands):
        from scipy.optimize import minimize_scalar
        from scipy.special import gammaln
        K=int(self.count); R=self.local_given_joint.shape[1]
        k,j,w,r=(v.cpu().numpy() for v in (local,refs,weights,bands))
        counts=np.bincount(((r[:,None]*R+j)*K+k[:,None]).ravel(),weights=w.ravel(),
                           minlength=4*R*K).reshape(4,R,K)
        prior=counts.sum(1)+1.
        prior/=prior.sum(1,keepdims=True)
        total=counts.sum(2)
        # Empirical Bayes shrinkage of sparsely observed reference rows
        # toward the local-mode frequencies measured in their range band.
        def neg_log_evidence(log_alpha):
            alpha=np.exp(log_alpha); base=alpha*prior[:,None,:]
            return -((gammaln(alpha)-gammaln(alpha+total)).sum()
                     +(gammaln(base+counts)-gammaln(base)).sum())
        fit=minimize_scalar(neg_log_evidence,bounds=(-3,np.log(len(k))),method='bounded')
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError('Failed to fit normal reference shrinkage')
        alpha=np.exp(fit.x)
        posterior=(counts+alpha*prior[:,None,:])/(total[:,:,None]+alpha)
        self.local_prior[:,:K].copy_(torch.from_numpy(prior))
        self.local_given_joint[:,:,:K].copy_(torch.from_numpy(posterior))
        print('Local/joint normal reference concentration',alpha,flush=True)

    def pairing_surprise(self,local,refs,weights,bands):
        conditional=(self.local_given_joint[bands[:,None],refs,local[:,None]]*weights).sum(1)
        return self.local_prior[bands,local].log()-conditional.log()

class Model(SERVE):
    """Exact historical initializer with an editable deployable scoring method."""
    def __init__(self):
        super().__init__(memory_size=MEMORY_SIZE, appearance_memory_selection='uniform',
                         geometry_memory_selection='class_range', geometry_retrieval='nearest',
                         output_recipe='spatial', anomaly_head='legacy')
        saved = torch.load(INITIAL, map_location='cpu', weights_only=False)
        self.load_state_dict(saved['model'], strict=True)
        self.register_buffer('view_affine', torch.tensor([1.,0.],dtype=torch.float64))
        self.register_buffer('neighbor_weight',torch.zeros(40, 112))
        self.register_buffer('neighbor_bias',torch.zeros(112))
        self.register_buffer('neighbor_quantiles',torch.zeros(4,dtype=torch.float64))
        self.orbit_adapter = GeometryOrbitAdapter()
        self.fine_predictor = nn.Linear(316, 72)
        n_centers = math.isqrt(len(FIT_FRAMES) * QUERIES)
        self.register_buffer('fine_centers', torch.zeros(n_centers, 316))
        self.register_buffer('fine_bandwidth_squared', torch.ones(()))
        self.register_buffer('fine_local_weight', torch.zeros(n_centers, 72))
        self.register_buffer('fine_geometry_scale', torch.ones(()))
        self.fine_density = GaussianHead(72)
        self.register_buffer('fine_quantiles', torch.zeros(4, dtype=torch.float64))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.shared_scene = SharedScene()
        self.joint_memory = MemoryHead(self.appearance_memory.dimensions+self.geometry_memory.dimensions+16)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.conditional = ConditionalReferences(self.joint_memory.capacity)
            self.fine_support = FineSupport(self.joint_memory.capacity)
        self.appearance.configure_backbone(frozen=not BACKBONE_MODULES,
                                          trainable_modules=BACKBONE_MODULES or None, eval_mode=True)

    def encode_view(self,sample,positions):
        selected=slice(None) if positions is None else positions
        local=[]
        def capture(module,args,point):
            local.append(F.normalize(point.feat[sample['inverse'][selected]],dim=1))
        handle=self.appearance.backbone.enc.enc0.register_forward_hook(capture)
        try:
            encoded=super().encode(sample,positions)
        finally:
            handle.remove()
        # Aligned encoder levels at .05 and .10 m plus each original return's
        # remission and subvoxel position. No decoded or global feature enters.
        encoded['shallow']=torch.cat((local[0],encoded['context'][:,:72],
            sample['xyzi'][selected,3:4],sample['offset'][selected]),1)
        return encoded

    def encode(self, sample, positions=None):
        encoded = self.encode_view(sample,positions)
        # A half-turn around the sensor preserves range, height and point identity.
        # Revoxelize the rotated returns with the same native preprocessing.
        rotated = sample['xyzi'].detach().cpu().numpy().copy()
        rotated[:, :2] *= -1
        # A half-cell shift exposes a complementary grouping of the same returns.
        # Use it for the opposite heading in both teacher fitting and inference.
        view = voxelize(rotated, lattice_phase=.5)
        # Average over the observed returns in each complementary voxel.
        # Keep the original per-return coordinates, inverse map, and query identities.
        pointer = view['pointer'].numpy()
        ordered = rotated[view['order'].numpy()].astype(np.float64)
        means = np.add.reduceat(ordered, pointer[:-1], axis=0) / np.diff(pointer)[:, None]
        view['voxel_xyzi'] = torch.from_numpy(means.astype(np.float32))
        view = to_device(view, sample['xyzi'].device)
        alternate = self.encode_view(view,positions)
        encoded['alternate_shallow'] = alternate['shallow']
        encoded['alternate_appearance'] = alternate['appearance']
        # The two geometries refer to the same returns. Pool directions before
        # fitting normal support across complementary orientations and voxel boundaries.
        encoded['geometry'] = .5 * (F.normalize(encoded['geometry'], dim=1)
                                    + F.normalize(alternate['geometry'], dim=1))
        orbit_context = .5 * (encoded['context'][:, :468] + alternate['context'][:, :468])
        encoded['geometry'] = encoded['geometry'] + self.orbit_adapter(orbit_context, encoded['geometry'])
        if positions is not None:
            encoded['orbit_context'] = orbit_context
        energy = alternate['semantic_full']
        native = encoded['semantic_full']
        use_view = self.semantic_ambiguity(energy) < self.semantic_ambiguity(native)
        selected = torch.where(use_view[:, None], energy, native)
        encoded['semantic_full'] = selected
        encoded['semantic'] = selected if positions is None else selected[positions]
        return encoded

    def scale_inputs(self, context, geometry):
        # Balance typical per-channel variance before the joint ridge penalty.
        return torch.cat((context[:, 216:468], F.normalize(geometry, dim=1)*self.fine_geometry_scale), dim=1)

    def local_basis(self, inputs):
        distance = torch.cdist(inputs, self.fine_centers.to(inputs)).square()
        weights = torch.exp(-.5 * distance / self.fine_bandwidth_squared)
        # The extra unit mass makes corrections vanish outside normal coverage.
        return weights / (1 + weights.sum(1, keepdim=True))

    def joint_features(self, appearance, geometry):
        a, g = self.shared_scene(appearance, geometry)
        return torch.cat((F.normalize(appearance, dim=1), F.normalize(geometry, dim=1), a-g), dim=1)

    def scale_residual(self, context, geometry):
        inputs = self.scale_inputs(context, geometry)
        prediction = self.fine_predictor(inputs) + self.local_basis(inputs) @ self.fine_local_weight
        return context[:, :72] - prediction

    @torch.no_grad()
    def fit_scale_relation(self, fitting, calibration):
        device = self.fine_predictor.weight.device
        context, geometry = (fitting[key].to(device) for key in ('context', 'geometry'))
        coarse_variance = context[:, 216:468].double().var(0, correction=0).mean()
        geometry_variance = F.normalize(geometry, dim=1).double().var(0, correction=0).mean()
        self.fine_geometry_scale.copy_((coarse_variance / geometry_variance).sqrt())
        inputs = self.scale_inputs(context, geometry).double().cpu().numpy()
        indices = np.random.default_rng(SEED).choice(len(inputs), len(self.fine_centers), replace=False)
        centers = fit_centroids(inputs, inputs[indices])
        separation = cdist(centers, centers, metric='sqeuclidean')
        np.fill_diagonal(separation, np.inf)
        bandwidth = float(np.median(separation.min(1)))
        if bandwidth <= 0 or not np.isfinite(bandwidth):
            raise ValueError('Degenerate normal context centers')
        self.fine_centers.copy_(torch.from_numpy(centers))
        self.fine_bandwidth_squared.fill_(bandwidth)
        basis = self.local_basis(torch.from_numpy(inputs).to(device)).cpu().numpy()
        basis_scale = np.sqrt(coarse_variance.item() / basis.var(0).mean())
        design = np.column_stack((inputs, basis * basis_scale))
        weight, bias = ridge_predict(design, context[:, :72].double().cpu().numpy(), slice(None),
                                     .01*coarse_variance.item(), parameters=True)
        self.fine_predictor.weight.copy_(torch.from_numpy(weight[:inputs.shape[1]].T))
        self.fine_local_weight.copy_(torch.from_numpy(weight[inputs.shape[1]:] * basis_scale))
        self.fine_predictor.bias.copy_(torch.from_numpy(bias))
        self.fine_density.fit(self.scale_residual(context, geometry))
        distance = self.fine_density(self.scale_residual(calibration['context'].to(device),
                                                         calibration['geometry'].to(device)))
        q = torch.quantile(distance, distance.new_tensor([.25, .5, .75, .99]))
        if not q.isfinite().all() or q[2] <= q[0]:
            raise ValueError('Degenerate normal cross-scale residual calibration')
        self.fine_quantiles.copy_(q)
        print('cross-scale normal residual quantiles', q.tolist(), flush=True)

    def geometry_scores(self, matching, sample, encoded=None):
        geometry = super().geometry_scores(matching, sample)
        if encoded is None:
            return geometry
        residual = self.fine_density(self.scale_residual(encoded['context'], encoded['geometry']))
        if 'evidence' in encoded:
            encoded['evidence']['scale_error'] = residual
        return torch.maximum(geometry,normal_excess(residual,self.fine_quantiles))

    def paired_distances(self, appearance, alternate):
        """Exact RMS distance of two observed views to the same normal prototype."""
        memory = self.appearance_memory
        native = unit_numpy(appearance.detach().cpu().numpy())
        rotated = unit_numpy(alternate.detach().cpu().numpy())
        metric = memory.metric.cpu().numpy()
        # Mean squared distance to any reference equals squared distance to the
        # midpoint plus one quarter of the squared view separation. The second
        # term is reference-independent, preserving the exact neighbor order.
        midpoint = ((native + rotated) * .5) @ metric
        difference = ((native - rotated) * .5) @ metric
        radius = nearest(midpoint, memory.bank.cpu().numpy(), 4, 512, memory.search_threads)
        return np.sqrt(radius**2 + np.square(difference).sum(1,keepdims=True))

    def score_components(self, appearance, geometry, energy, include_support=False, *, alternate=None, references=False):
        if alternate is None:
            values = super().score_components(appearance, geometry, energy, include_support)
            values[:,3] = self.joint_memory(self.joint_features(appearance,geometry))
            return values
        distances = self.paired_distances(appearance,alternate)
        radius = torch.as_tensor(retrieval_score(distances,self.appearance_memory.retrieval),
                                 device=appearance.device)
        radius = radius*self.view_affine[0] + self.view_affine[1]
        gm = self.geometry_memory(geometry)
        match = self.joint_memory(self.joint_features(appearance,geometry),references=references)
        joint = match[0] if references else match
        values = torch.stack((self.semantic_ambiguity(energy),radius,gm[:,0],joint),1)
        if include_support:
            spread = (distances[:,3]-distances[:,0])/np.maximum(distances[:,3],1e-12)
            values = torch.cat((values,torch.as_tensor(spread,device=energy.device)[:,None],gm[:,1:2]),1)
        return (values,match[1]) if references else values

    def neighbor_residual(self, design, target):
        inputs = torch.as_tensor(design, device=target.device, dtype=torch.float32)
        expected = inputs @ self.neighbor_weight + self.neighbor_bias
        return (target - expected).square().sum(1)

    def joint_excess(self, values, sample, encoded):
        design = neighbor_design(sample, encoded, np.arange(len(values)))
        target = torch.cat([F.normalize(encoded[key], dim=1)
                            for key in ('appearance', 'geometry')], dim=1)
        context = torch.as_tensor(design,device=target.device,dtype=target.dtype)
        residual = self.neighbor_residual(context,target)
        distance = torch.linalg.vector_norm(sample['xyzi'][:,:3],dim=1)
        local=self.fine_support.local_id(encoded['shallow'],encoded['alternate_shallow'])
        bands=self.conditional.range_band(distance)
        scores=[]
        scenes, pairings = [], []
        for c,r,ids,k,band in zip(context.split(8192),distance.split(8192),
                encoded['joint_references'].split(8192),local.split(8192),bands.split(8192)):
            scene,weights=self.conditional.surprise(c,r,ids,weights=True)
            pairing=self.fine_support.pairing_surprise(k,ids,weights,band)
            if 'evidence' in encoded:
                scenes.append(scene)
                pairings.append(pairing)
            scores.append(torch.maximum(normal_excess(scene,self.conditional.quantiles),
                                        normal_excess(pairing,self.fine_support.quantiles)))
        support=torch.cat(scores)
        # Compete for the same one-unit contextual contribution. This lets
        # conditional support reach points missed by the linear predictor.
        distance_score = super().joint_excess(values,sample,encoded)
        error_score = normal_excess(residual,self.neighbor_quantiles)
        if 'evidence' in encoded:
            scene, pairing = torch.cat(scenes), torch.cat(pairings)
            encoded['evidence'].update(feature_error=residual, reference_surprise=scene,
                shape_surprise=pairing, D=distance_score, E=error_score,
                C=normal_excess(scene,self.conditional.quantiles),
                L=normal_excess(pairing,self.fine_support.quantiles))
        return distance_score + torch.maximum(error_score,support)

    def predict(self, sample, readout=None, **kwargs):
        sample=dict(sample)
        sample['_spatial_neighbors']=other_neighbors(sample['xyzi'][:,:3].detach().cpu().numpy(),32)
        return super().predict(sample, readout=READOUT if readout is None else readout, **kwargs)

class NeighborFit:
    """Predict the central joint representation from surrounding normal scene composition."""
    def __init__(self, split, *, refit_context=False):
        self.refit_context = refit_context
        self.fitting,self.calibration=split
        self.model=Model().cuda().eval().requires_grad_(False)

    def load_retained(self,weights):
        missing,extra=self.model.load_state_dict(weights,strict=False)
        context_keys = {'neighbor_weight', 'neighbor_bias', 'neighbor_quantiles'}
        conditional_keys = {'conditional.'+k for k in self.model.conditional.state_dict()}
        missing_conditional = set(missing) & conditional_keys
        if missing_conditional and missing_conditional!=conditional_keys:
            raise ValueError('Incomplete conditional reference state')
        fine_keys = {'fine_support.'+k for k in self.model.fine_support.state_dict()}
        missing_fine = set(missing) & fine_keys
        if missing_fine and missing_fine!=fine_keys:
            raise ValueError('Incomplete local feature support state')
        self.needs_fine_fit = bool(missing_fine)
        absent = set(missing) - {'view_affine'} - conditional_keys - fine_keys
        if extra or (absent and absent != context_keys):
            raise ValueError('Unexpected source for surrounding normal context')
        self.needs_context_fit = bool(absent) or self.refit_context
        self.needs_support_fit = bool(missing_conditional) or self.needs_context_fit
        self.needs_view_fit = 'view_affine' in missing

    @torch.no_grad()
    def warmup(self):
        sample=to_device(self.fitting[0],'cuda')
        self.model.encode(sample,sample['queries'])

    def collect(self,dataset,frames,calibrating, *, references=False):
        designs,targets=[],[]
        reference_ids, distances, classes, frame_ids = [],[],[],[]
        for j in range(frames):
            frame=(2*j+1)*len(dataset)//(2*frames)
            sample=dataset[frame]
            rng=np.random.default_rng([SEED,frame,941])
            observed=None
            if calibrating:
                slots=rng.choice(sample['slot_count'],min(512,sample['slot_count']),replace=False)
                ids=np.flatnonzero(sample['normal'].numpy() & np.isin(sample['slots'].numpy(),slots))
            else:
                eligible=np.flatnonzero(sample['allowed'].sum(1).numpy()==1)
                if j%2==0:
                    # Withhold complete central cells before encoding the surrounding scene.
                    xyz=sample['xyzi'][:,:3].numpy()
                    cells=np.floor(xyz/.75).astype(np.int64)
                    parity=cells[:,0]%2+2*(cells[:,1]%2)+4*(cells[:,2]%2)
                    observed=parity!=(j//2)%8
                    eligible=eligible[~observed[eligible]]
                ids=rng.choice(eligible,min(len(eligible),1536),replace=False)
            if not len(ids):continue
            sample=to_device(sample,'cuda')
            encoded=self.model.encode(sample,torch.as_tensor(ids,device='cuda'))
            context_encoded=encoded
            if observed is not None:
                cropped=voxelize(sample['xyzi'].cpu().numpy()[observed])
                context_encoded=self.model.encode(to_device(cropped,'cuda'))
            designs.append(neighbor_design(sample,context_encoded,ids,observed))
            if references:
                joint=self.model.joint_features(encoded['appearance'],encoded['geometry'])
                _,idx=self.model.joint_memory(joint,references=True)
                reference_ids.append(idx.cpu())
                distances.append(torch.linalg.vector_norm(sample['xyzi'][ids,:3],dim=1).cpu())
                if calibrating:
                    classes.append(encoded['semantic'].argmin(1).cpu())
                frame_ids.append(torch.full((len(ids),),frame,dtype=torch.long))
            if not references or calibrating:
                targets.append(torch.cat([F.normalize(encoded[key],dim=1)
                                          for key in ('appearance','geometry')],dim=1).cpu().numpy())
        if references:
            observations = (torch.from_numpy(np.concatenate(designs)).float().cuda(),
                            torch.cat(distances).cuda(),torch.cat(reference_ids).cuda(),torch.cat(frame_ids).cuda())
            if calibrating:
                return (*observations,torch.cat(classes).cuda(),torch.from_numpy(np.concatenate(targets)).cuda())
            return observations
        return np.concatenate(designs),np.concatenate(targets)

    @torch.no_grad()
    def step(self,step,elapsed):
        loss = self.fit_context()
        if self.needs_view_fit:
            self.fit_view_scale()
            self.stop_reason='Completed sequence-held-out paired Appearance calibration'
        if self.needs_support_fit:
            loss=self.fit_support(128,64)
            self.stop_reason='Completed conditional joint reference fit, normal probe stopping and calibration'
        if self.needs_fine_fit:
            loss=self.fit_fine_support()
            self.stop_reason='Completed local shape encoding, scene-conditioned local/joint support fit and normal calibration'
        return loss

    def fine_rows(self,dataset,frames,*,pairing=False,calibrating=False):
        rows=[]
        for j in range(frames):
            frame=(2*j+1)*len(dataset)//(2*frames)
            sample=dataset[frame]
            rng=np.random.default_rng([SEED,frame,941])
            if calibrating:
                slots=rng.choice(sample['slot_count'],min(512,sample['slot_count']),replace=False)
                ids=np.flatnonzero(sample['normal'].numpy() & np.isin(sample['slots'].numpy(),slots))
            elif pairing:
                eligible=np.flatnonzero(sample['allowed'].sum(1).numpy()==1)
                ids=rng.choice(eligible,min(1536,len(eligible)),replace=False)
            else:
                ids=sample['queries'].numpy()
                if not (sample['allowed'][ids].sum(1)==1).all():
                    raise ValueError('Local normal classes require singleton labels')
            if not len(ids): continue
            sample=to_device(sample,'cuda'); idx=torch.as_tensor(ids,device='cuda')
            e=self.model.encode(sample,idx)
            a,b=e['shallow'],e['alternate_shallow']
            f=torch.full_like(idx,frame)
            if not pairing:
                values=(a,b,sample['allowed'][idx].long().argmax(1),f)
            else:
                local=self.model.fine_support.local_id(a,b)
                joint=self.model.joint_features(e['appearance'],e['geometry'])
                dist,refs=self.model.joint_memory(joint,references=True)
                c=torch.as_tensor(neighbor_design(sample,e,ids),device='cuda',dtype=torch.float32)
                r=sample['xyzi'][idx,:3].norm(dim=1)
                scene,w=self.model.conditional.surprise(c,r,refs,weights=True)
                values=(local,refs,w,self.model.conditional.range_band(r))
                if calibrating:
                    target=torch.cat([F.normalize(e[k],dim=1) for k in ('appearance','geometry')],1)
                    quiet=(self.model.neighbor_residual(c,target)<=self.model.neighbor_quantiles[3])
                    quiet &= (scene<=self.model.conditional.quantiles[3]) & (dist<=self.model.score_quantiles[3,3])
                    values+= (quiet,e['semantic'].argmin(1),f)
            rows.append([v.cpu() for v in values])
        return [torch.cat(v).cuda() for v in zip(*rows)]

    def fit_fine_support(self,fit_frames=160,pair_frames=96,calibration_frames=64):
        head=self.model.fine_support
        loss=head.fit(*self.fine_rows(self.fitting,fit_frames))
        data=self.fine_rows(self.fitting,pair_frames,pairing=True)
        head.fit_pairing(*data)
        fit_count=len(data[0]); del data
        k,refs,w,bands,quiet,cls,frames=self.fine_rows(self.calibration,calibration_frames,pairing=True,calibrating=True)
        score=head.pairing_surprise(k,refs,w,bands)
        q=torch.from_numpy(np.quantile(score.cpu().numpy(),[.25,.5,.75,.99])).to(score.device)
        if not q.isfinite().all() or q[2]<=q[0] or q[3]<=0:
            raise ValueError('Degenerate local/joint pairing calibration')
        head.quantiles.copy_(q)
        perm=paired_context_permutation(frames,cls,bands)
        wrong=head.pairing_surprise(k[perm],refs,w,bands)
        valid=quiet & (k!=k[perm])
        print('Local/joint fit/calibration queries',fit_count,len(k),'quantiles',q.tolist(),
              'held-out log probability gain',-score.mean().item(),
              'changed quiet pairs',int(valid.sum()),'matched/mismatched above q99',
              int((valid & (score>q[3])).sum()),int((valid & (wrong>q[3])).sum()),flush=True)
        return loss

    def fit_support(self, fit_frames, calibration_frames):
        x,r,ids,frames=self.collect(self.fitting,fit_frames,False,references=True)
        loss=self.model.conditional.fit(x,r,ids,frames)
        fit_rows=len(x)
        del x,r,ids,frames
        c,d,refs,frames,classes,target=self.collect(self.calibration,calibration_frames,True,references=True)
        score=self.model.conditional.surprise(c,d,refs)
        q=torch.from_numpy(np.quantile(score.cpu().numpy(),[.25,.5,.75,.99])).to(score.device)
        if not q.isfinite().all() or q[2]<=q[0] or q[3]<=0:
            raise ValueError('Degenerate conditional support calibration')
        self.model.conditional.quantiles.copy_(q)
        # Only rearrange contexts of real inliers within a frame, predicted
        # class and physical range band. The target and its exact reference
        # distances stay fixed. Singleton strata provide no test of pairing.
        idx=paired_context_permutation(frames,classes,self.model.conditional.range_band(d))
        changed=(c!=c[idx]).any(1)
        if not changed.any():
            raise ValueError('No distinct normal contexts for the pairing control')
        mismatch=self.model.conditional.surprise(c[idx],d,refs)
        linear_q99=self.model.neighbor_quantiles[3]
        quiet=changed & (self.model.neighbor_residual(c,target)<=linear_q99)
        quiet &= self.model.neighbor_residual(c[idx],target)<=linear_q99
        logits,prior=self.model.conditional.logits(c,d)
        info=(F.log_softmax(logits,1)-prior).gather(1,refs).mean()
        print('Conditional reference fit/calibration queries',fit_rows,len(c),'quantiles',q.tolist(),
              'held-out log probability gain per reference',info.item(),flush=True)
        print('Within-frame/class/range changed pairs',int(changed.sum()),
              'matched/mismatched mean surprise',score[changed].mean().item(),mismatch[changed].mean().item(),
              'linear-inactive pairs',int(quiet.sum()),'matched/mismatched above normal q99',
              int((quiet & (score>q[3])).sum()),int((quiet & (mismatch>q[3])).sum()),flush=True)
        return loss

    def fit_view_scale(self):
        # Transport the new radius into the native distance units in which the
        # retained downstream range correction and frame composition operate.
        native,paired,ambiguity,ranges=[],[],[],[]
        for j in range(64):
            frame=(2*j+1)*len(self.calibration)//128
            sample=self.calibration[frame]
            rng=np.random.default_rng([SEED,frame,941])
            slots=rng.choice(sample['slot_count'],min(512,sample['slot_count']),replace=False)
            ids=np.flatnonzero(sample['normal'].numpy() & np.isin(sample['slots'].numpy(),slots))
            if not len(ids): continue
            encoded=self.model.encode(to_device(sample,'cuda'),torch.as_tensor(ids,device='cuda'))
            appearance=encoded['appearance']
            ranges.extend(np.linalg.norm(sample['xyzi'][ids,:3].numpy().astype(np.float64),axis=1))
            ambiguity.extend(self.model.semantic_ambiguity(encoded['semantic']).cpu().numpy())
            native.extend(self.model.appearance_memory(appearance)[:,0].cpu().numpy())
            distances=self.model.paired_distances(appearance,encoded['alternate_appearance'])
            paired.extend(retrieval_score(distances,self.model.appearance_memory.retrieval))
        q=np.quantile(np.column_stack((native,paired)),[.25,.5,.75],axis=0)
        widths=q[2]-q[0]
        if not np.isfinite(q).all() or min(widths)<=0:
            raise ValueError('Invalid paired Appearance distance calibration')
        scale=widths[0]/widths[1]
        self.model.view_affine.copy_(torch.tensor([scale,q[1,0]-scale*q[1,1]],dtype=torch.float64))
        # Propagate the change through the range correction. The paired ratio
        # estimates the change in spread on identical normal points per band.
        quant=self.model.score_quantiles.cpu().numpy()
        semantic=(np.asarray(ambiguity)-quant[0,1])/(quant[0,2]-quant[0,0])
        old=semantic+(np.asarray(native)-quant[1,1])/(quant[1,2]-quant[1,0])
        new=semantic+(np.asarray(paired)*scale+self.model.view_affine[1].item()-quant[1,1])/(quant[1,2]-quant[1,0])
        before=calibration(np.asarray(ranges),old,'physical')
        after=calibration(np.asarray(ranges),new,'physical')
        ratio=np.asarray(after['scales'])/before['scales']
        self.model.range_scales.mul_(torch.from_numpy(ratio).to(self.model.range_scales))
        print('Paired/native normal range scale ratios',ratio.tolist(),flush=True)
        print('Paired Appearance calibration',len(native),'queries; native/paired quartiles',q.tolist(),flush=True)

    def fit_context(self):
        if not self.needs_context_fit:
            self.stop_reason = 'Restored complete retained context predictor and calibration'
            return 0.
        x,y=self.collect(self.fitting,64,False)
        weight,bias=ridge_predict(x,y,slice(None),.01*x.var(0).mean(),parameters=True)
        self.model.neighbor_weight.copy_(torch.from_numpy(weight))
        self.model.neighbor_bias.copy_(torch.from_numpy(bias))
        a,b=self.collect(self.calibration,64,True)
        error=self.model.neighbor_residual(a,torch.from_numpy(b).cuda()).cpu().numpy()
        q=np.quantile(error,[.25,.5,.75,.99])
        if not np.isfinite(q).all() or q[2]<=q[0]:
            raise ValueError('Degenerate neighbor conditional error')
        self.model.neighbor_quantiles.copy_(torch.from_numpy(q))
        print('Surrounding context: fitting/calibration rows',len(x),len(a),'quantiles',q.tolist(),flush=True)
        self.stop_reason='Completed normal context ridge fit and sequence-held-out residual calibration'
        return float(np.square(x@weight+bias-y).sum(1).mean())

    def finish(self):
        pass


def load_model(checkpoint):
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Model().cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model


def prepare_input(path):
    raw = Path(path).read_bytes()
    if not raw or len(raw) % 16:
        raise ValueError("Expected nonempty little-endian float32 XYZI records")
    points = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite scan")
    actual = np.any(points[:, :3] != 0, axis=1)
    inputs = p.to_device(p.voxelize(points[actual]), "cuda") if actual.any() else None
    return actual, inputs


@torch.inference_mode()
def predict(model, path):
    actual, inputs = prepare_input(path)
    result = np.zeros(len(actual), "<f4")
    if inputs is not None:
        result[actual] = model.predict(inputs)["score"].float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


@torch.inference_mode()
def export_evidence(population, index, destination):
    """One retained-detector shard in actual-return order, with native precision."""
    if destination.exists():
        raise FileExistsError(destination)
    config = p.paper_config()
    raw, record = p.evidence_frame(population, index)
    sample = p.to_device(p.voxelize(raw["xyzi"]), "cuda")
    model = load_model(p.ROOT / "model.pt")
    p.record_evidence(model, sample, raw, record, population, index, destination, config["model_sha256"])


def refit(destination):
    if destination.exists():
        raise FileExistsError(destination)
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    experiment = NeighborFit(p.stu_normal_split())
    weights = torch.load(
        p.ROOT / "intermediate.pt", map_location="cpu", weights_only=True
    )
    experiment.load_retained(weights)
    if (
        experiment.needs_view_fit
        or experiment.needs_context_fit
        or not experiment.needs_support_fit
        or not experiment.needs_fine_fit
    ):
        raise ValueError("Unexpected intermediate checkpoint")
    experiment.warmup()
    experiment.step(0, 0)
    experiment.finish()
    with destination.open("xb") as handle:
        torch.save(experiment.model.state_dict(), handle)
    final = torch.load(p.ROOT / "model.pt", map_location="cpu", weights_only=True)
    state = experiment.model.cpu().state_dict()
    changed = [name for name in state if not torch.equal(state[name], final[name])]
    print(
        f"{len(state) - len(changed)}/{len(state)} tensors match the distributed final state."
    )
    if changed:
        raise ValueError("Refitted tensors differ: " + ", ".join(changed))


CALIBRATED = ("A", "G", "D", "E", "C", "L")
CONTINUOUS = CALIBRATED[:2] + ("joint_distance", "feature_error", "reference_surprise", "shape_surprise")
CAL_FRAMES = (np.arange(32) * 2 + 1) * 682 // 64


def spatial_support(xyzi, semantic):
    neighbors, distances = other_neighbors(xyzi[:, :3], 32)
    near = neighbors[:, :8]
    valid = (distances[:, :8] <= 1.) & (semantic[near] == semantic[:, None])
    return np.where(valid, near, -1)


def spatial_median(values, support):
    neighbors = np.where(support >= 0, values[support], np.nan)
    return np.nanmedian(np.column_stack((values, neighbors)), axis=1)


def publish_shard(path, arrays):
    """Atomically publish one NPZ without overwriting an existing shard."""
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez(tmp, **arrays)
        tmp.flush()
        os.link(tmp.name, path)


@torch.inference_mode()
def normal_cache(output):
    """Uniform valid normal returns within each fitting scan; all calibration normals on fixed time strata."""
    import time
    start = time.monotonic()
    cfg = p.paper_config()
    fit, cal = p.stu_normal_split()
    model = load_model(p.ROOT / "model.pt")
    output.mkdir(parents=True, exist_ok=True)
    p.disk_check(1_000_000_000, output)
    for role, records, indices in [('fit', fit.records, range(350)), ('calibration', cal.records, CAL_FRAMES)]:
        for i in indices:
            path = output / f"{role}-{i:04}.npz"
            record = records[i]
            meta = dict(scan=record['scan'], scan_sha256=record['scan_sha256'], label_sha256=record['label_sha256'],
                        checkpoint=cfg['model_sha256'], producer_source=p.producer_source(), prepare_source=p.legacy_reader_digest(),
                        producer_revision=p.PRODUCER_REVISION, population=role, index=i, seed=p.SEED)
            if path.exists():
                with np.load(path) as shard:
                    if any(shard[k].item() != v for k, v in meta.items()):
                        raise ValueError(f"Stale normal evidence {path}")
                continue
            raw = p.read_normal_record(record)
            evidence = {}
            result = model.predict(p.to_device(p.voxelize(raw['xyzi']), 'cuda'), evidence=evidence)
            rows = np.flatnonzero(raw['normal'])
            if role == 'fit':
                rng = np.random.default_rng([p.SEED, i])
                rows = np.sort(rng.choice(rows, min(4096, len(rows)), replace=False))
            else:
                meta.update(support=spatial_support(raw['xyzi'], result['semantic'].cpu().numpy()), eligible=rows)
                rows = np.arange(len(raw['slots']))
            arrays = {k: evidence[k].cpu().numpy()[rows] for k in dict.fromkeys(CALIBRATED + CONTINUOUS)}
            arrays.update(score=result['score'].cpu().numpy()[rows], slots=raw['slots'][rows])
            # Recheck host space per block; publish complete individual shards atomically.
            if i % 25 == 0 or role == 'calibration':
                p.disk_check(50_000_000, output)
                print(role, i, round(time.monotonic()-start, 1), flush=True)
            publish_shard(path, dict(meta, **arrays))


def development_support(anchor):
    """Reuse exact neighborhood membership for every readout; verify direct-score replay and original slots."""
    data = p.Scans(p.screen_population())
    cfg = p.paper_config()
    dest = anchor / 'support'
    dest.mkdir(exist_ok=True)
    p.disk_check(sum(36*r['points']+65536 for r in data.records), dest)
    labels, scores = [np.load(anchor / f'{name}.npy', mmap_mode='r') for name in ('labels', 'scores')]
    offset = 0
    for i, record in enumerate(data.records):
        raw = data[i]
        use = np.flatnonzero(raw['targets'] >= 0)
        sl = slice(offset, offset + len(use))
        with np.load(anchor / f'{i:04}.npz') as sh:
            expected = dict(scan_sha256=record['scan_sha256'], label_sha256=record['label_sha256'],
                            checkpoint=cfg['model_sha256'], producer_source=p.producer_source(), prepare_source=p.legacy_reader_digest(),
                            index=i, population='dev-192')
            if any(sh[k].item() != v for k,v in expected.items()) or not np.array_equal(sh['slots'], raw['slots']):
                raise ValueError(f"Invalid anchor identities at {i}")
            near = spatial_support(raw['xyzi'], sh['semantic'])
            inner = sh['D'] + np.maximum.reduce([sh[k] for k in 'ECL'])
            replay = (sh['A'] + sh['G'] + spatial_median(inner, near)).astype(np.float32)
            if not (np.array_equal(replay, sh['score']) and np.array_equal(replay[use], scores[sl])
                    and np.array_equal(raw['targets'][use], labels[sl])):
                raise ValueError(f"Replay or official population differs at {i}")
            if i % 25 == 0:
                p.disk_check(50_000_000, dest)
            publish_shard(dest / f'{i:04}.npz', dict(support=near, eligible=use, anchor_sha256=p.digest(anchor / f'{i:04}.npz')))
        offset = sl.stop
    if offset != len(labels) or offset != 18_904_679 or labels.sum() != 8450:
        raise ValueError("Pooled development identity differs")


def normal_rank_coordinates(x, tables):
    """Map each observation to its smoothed normal midrank, retaining ties and finite endpoint scores."""
    from scipy.special import ndtri
    out = np.empty_like(x)
    for j,(values,counts) in enumerate(tables):
        index = np.searchsorted(values, x[:,j])
        bounded = np.minimum(index, len(values)-1)
        equal = values[bounded] == x[:,j]
        below = counts[index]
        through = counts[index+equal]
        out[:,j] = ndtri((below + through + 1.) / (2.*(counts[-1]+1.)))
    return out


def fit_evidence(directory, fields, seed, family):
    """Estimate a Gaussian in standardized evidence coordinates, with a fixed covariance ridge."""
    import time
    start = time.perf_counter()
    batches = []
    records = p.stu_normal_split()[0].records
    expected = dict(producer_revision=p.PRODUCER_REVISION, producer_source=p.producer_source(),
                    prepare_source=p.legacy_reader_digest(), checkpoint=p.paper_config()['model_sha256'])
    for i in range(350):
        with np.load(directory / f'fit-{i:04}.npz') as shard:
            identity = dict(expected, population='fit', index=i, scan_sha256=records[i]['scan_sha256'],
                            label_sha256=records[i]['label_sha256'])
            if any(shard[k].item() != v for k,v in identity.items()):
                raise ValueError("Fitting evidence differs from declared producer or data")
            x = np.column_stack([shard[k] for k in fields])
            if seed is not None:
                x = x[np.random.default_rng([seed,i]).choice(len(x), len(x)//2, replace=False)]
            batches.append(x)
    x = np.concatenate(batches)
    tables = []
    if family == 'rank':
        for column in x.T:
            values, counts = np.unique(column, return_counts=True)
            tables.append((values,np.r_[0,counts.cumsum()]))
        x = normal_rank_coordinates(x, tables)
    center, scale = x.mean(axis=0), x.std(axis=0)
    # A constant channel carries no fitted variance. The shared ridge makes its score finite.
    scale[scale == 0] = 1.
    z = (x-center) / scale
    corr = z.T @ z / len(z)
    diagnostics = dict(rows=len(x), quantiles=np.quantile(x, [0,.25,.5,.75,.99,1], axis=0).tolist(),
                       zero=(x==0).mean(axis=0).tolist(), unit=(x==1).mean(axis=0).tolist(),
                       eigenvalues=np.linalg.eigvalsh(corr).tolist(), correlation=corr.tolist(),
                       center=center.tolist(), scale=scale.tolist())
    if family == 'distill':
        from scipy.optimize import nnls
        verifier = x[:,3:]
        target = verifier.max(axis=1)
        coefficients, _ = nnls(verifier, target)
        diagnostics.update(coefficients=coefficients.tolist(),
                           verifier_overlap=float(((verifier>0).sum(axis=1)>1).mean()),
                           inner_fit_rmse=float(np.sqrt(np.mean((verifier @ coefficients-target)**2))))
    covariance = corr + .001*np.eye(len(fields))
    diagnostics['rank_table_bytes'] = sum(a.nbytes+b.nbytes for a,b in tables)
    return center, scale, covariance, diagnostics, time.perf_counter()-start, tables


def evidence_scores(x, support, fit, orientation):
    """Split Gaussian discrepancy into the marginal A/G term and conditional local verification term.

    The independent control uses the same marginal variances. Only the local term is median filtered,
    exactly as in SERVE. The one-sided variant measures upward residuals in physical channel order
    before whitening; it is a directional discrepancy rather than a Gaussian likelihood.
    """
    center, scale, covariance = fit[:3]
    if fit[5]:
        x = normal_rank_coordinates(x, fit[5])
    z = (x-center)/scale
    results = {}
    for name, cov in [('independent', np.diag(np.diag(covariance))), ('joint', covariance)]:
        slope = np.linalg.solve(cov[:2,:2], cov[:2,2:])
        residual = z[:,2:] - z[:,:2] @ slope
        local_cov = cov[2:,2:] - cov[2:,:2] @ slope
        ag = z[:,:2]
        if orientation == 'upper':
            ag, residual = np.maximum(ag, 0.), np.maximum(residual, 0.)
        def squared_distance(rows, matrix):
            whitened = rows @ np.linalg.inv(np.linalg.cholesky(matrix)).T
            return np.einsum('ij,ij->i', whitened, whitened)
        outer = squared_distance(ag, cov[:2,:2])
        local = squared_distance(residual, local_cov)
        results[name] = (outer + spatial_median(local, support)).astype(np.float32)
    return results


def additive_scores(x, support, fit, orientation):
    """Distill only the max(E,C,L) term on normal data; fixed additive control uses unit coefficients."""
    results = {}
    for name, weights in [('sum', np.ones(3)), ('distilled', fit[3]['coefficients'])]:
        local = x[:,2] + x[:,3:] @ weights
        results[name] = (x[:,0] + x[:,1] + spatial_median(local, support)).astype(np.float32)
    return results


def capped_scores(x, support, fit, orientation):
    """Keep verifier multiplicity while restoring SERVE's one-unit contextual budget."""
    total = x[:,3:].sum(axis=1)
    return {name:(x[:,0]+x[:,1]+spatial_median(x[:,2]+local, support)).astype(np.float32)
            for name,local in [('sum',total),('capped',np.minimum(total,1.))]}


def fpr_cutoff(scores, labels, denominator=100):
    normal = scores[labels == 0]
    pivot = len(normal) - len(normal)//denominator - 1
    normal.partition(pivot)
    return normal[pivot]


def sequence_ap(scores, labels, slices, weights):
    """Exact pooled AP for resampled sequences, grouping tied anomaly thresholds before accumulation."""
    thresholds = np.unique(scores[labels == 1])
    pos, total = [], []
    for group in slices:
        x, y = scores[group], labels[group]
        pos.append(np.bincount(np.searchsorted(thresholds, x[y==1]), minlength=len(thresholds))[::-1])
        total.append((len(x)-np.searchsorted(np.sort(x), thresholds))[::-1])
    increments = weights @ np.asarray(pos, dtype=float)
    counts = weights @ np.asarray(total, dtype=float)
    precision = np.divide(increments.cumsum(axis=1), counts, out=np.zeros_like(counts), where=counts>0)
    return 100*(increments*precision).sum(axis=1)/increments.sum(axis=1)


def compare_readouts(anchor, normal, destination, inputs, orientation, seed, family):
    import subprocess, time
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    start = time.perf_counter()
    destination.mkdir(parents=True, exist_ok=False)
    fields = CALIBRATED if inputs == 'calibrated' else CONTINUOUS
    if family in ('distill','cap') and (inputs != 'calibrated' or orientation != 'two-sided'):
        raise ValueError("The distillation target requires the original calibrated channels")
    names = ('sum','distilled') if family == 'distill' else ('independent','joint')
    score_pair = additive_scores if family == 'distill' else evidence_scores
    if family == 'cap':
        names, score_pair = ('sum','capped'), capped_scores
    fit = fit_evidence(normal, fields, seed, family)
    labels, original = [np.load(anchor/f'{name}.npy', mmap_mode='r') for name in ('labels','scores')]
    records = p.screen_population()['records']
    offsets = np.r_[0,np.cumsum([r['anomaly']+r['normal'] for r in records])]
    scores = {name: np.empty(len(labels), np.float32) for name in names}
    controls = {k:np.empty(len(labels),np.float64) for k in ('A','G')}
    confident = np.empty(len(labels),bool)
    phase = time.perf_counter()
    for i in range(len(records)):
        path = anchor/f'{i:04}.npz'
        with np.load(path) as sh, np.load(anchor/'support'/path.name) as sp:
            if sp['anchor_sha256'].item() != p.digest(path) or sh['producer_source'].item() != p.producer_source():
                raise ValueError("Development cache identity changed")
            use, near = sp['eligible'], sp['support']
            sl = slice(offsets[i],offsets[i+1])
            res = score_pair(np.column_stack([sh[k] for k in fields]), near, fit, orientation)
            for name in scores:
                scores[name][sl] = res[name][use]
            for k in controls:
                controls[k][sl] = sh[k][use]
            confident[sl] = sh['confidence'][use] >= .9
    dev_seconds = time.perf_counter()-phase
    phase = time.perf_counter()
    calibration = {k:[] for k in ('original', *scores)}
    for i in CAL_FRAMES:
        with np.load(normal / f'calibration-{i:04}.npz') as sh:
            if sh['producer_source'].item() != p.producer_source() or sh['index'].item() != i:
                raise ValueError("Calibration producer or identity changed")
            res = score_pair(np.column_stack([sh[k] for k in fields]), sh['support'], fit, orientation)
            for k,x in dict(original=sh['score'],**res).items():
                calibration[k].append(x[sh['eligible']])
    cal_seconds = time.perf_counter()-phase
    phase = time.perf_counter()
    positive = labels == 1
    masks = {k:(v[positive] > fpr_cutoff(v, labels)) for k,v in controls.items()}
    a,g = masks.values()
    cohorts = dict(appearance_only=a&~g, geometry_only=g&~a, both=a&g, neither=~a&~g,
                   confident=confident[positive])
    first = np.flatnonzero(np.r_[True,np.diff([r['sequence'] for r in records])!=0,True])
    slices = [slice(offsets[a],offsets[b]) for a,b in zip(first[:-1],first[1:])]
    weights = np.random.default_rng(206).multinomial(len(slices), np.full(len(slices),1/len(slices)), size=1000)
    weights = np.vstack([np.ones(len(slices)),weights])
    boot, stats, detections, recall_boot = {}, {}, {}, {}
    for k,x in dict(original=original,**scores).items():
        calc = p.PointOODMetricsCalculator()
        calc.all_scores, calc.all_labels = [x], [labels]
        metrics = {key:float(v) for key,v in calc.compute_metrics().items()}
        cutoff = fpr_cutoff(x,labels)
        alarm = x > cutoff
        detects = alarm[positive]
        detections[k] = detects
        positives = np.array([positive[group].sum() for group in slices])
        recovered = np.array([(alarm[group] & positive[group]).sum() for group in slices])
        recall_boot[k] = 100*(weights @ recovered)/(weights @ positives)
        if k == 'original':
            anchor_alarm = alarm
        boot[k] = sequence_ap(x,labels,slices,weights)
        if abs(boot[k][0]-metrics['AP'])>1e-9:
            raise ValueError("Sequence recomputation differs from official AP")
        cx = np.concatenate(calibration[k])
        threshold = np.quantile(cx,.99,method='higher')
        by_frame = [float((v>threshold).mean()) for v in calibration[k]]
        # Alternate temporal strata to test transfer of the sampled normal cutoff.
        blocks = [np.concatenate(calibration[k][j::2]) for j in (0,1)]
        split_cutoffs = [float(np.quantile(b,.99,method='higher')) for b in blocks]
        transfer = [float((blocks[1-j]>v).mean()) for j,v in enumerate(split_cutoffs)]
        stats[k] = dict(metrics=metrics, empirical_cutoff=float(cutoff), false_positives=int(alarm[~positive].sum()),
                        added_fp=int((alarm & ~anchor_alarm & ~positive).sum()),
                        removed_fp=int((~alarm & anchor_alarm & ~positive).sum()),
                        ties=int((x[~positive]==cutoff).sum()), detected=int(detects.sum()),
                        new=int((detects&~detections['original']).sum()), lost=int((~detects&detections['original']).sum()),
                        cohorts={c:[int((m&detects).sum()),int(m.sum())] for c,m in cohorts.items()},
                        calibration=dict(points=len(cx),threshold=float(threshold), fpr=float((cx>threshold).mean()),
                                         frame_fpr_range=[min(by_frame),max(by_frame)],
                                         alternating_stratum_cutoffs=split_cutoffs,
                                         opposite_stratum_fpr=transfer,
                                         development_fp=int((x[~positive]>threshold).sum()),
                                         development_tp=int((x[positive]>threshold).sum())))
        if family in ('distill','cap'):
            strict = {}
            for denominator in (1000,10000):
                pivot = fpr_cutoff(x,labels,denominator)
                strict[str(denominator)] = dict(threshold=float(pivot), detected=int((x[positive]>pivot).sum()),
                                                false_positives=int((x[~positive]>pivot).sum()))
            stats[k]['strict_operating_points'] = strict
        if k == 'original':
            paper_cutoff = p.paper_config()['normal_score_cutoff']['threshold']
            stats[k]['archive_threshold'] = dict(threshold=paper_cutoff, calibration_fp=int((cx>paper_cutoff).sum()),
                                                  development_fp=int((x[~positive]>paper_cutoff).sum()),
                                                  development_tp=int((x[positive]>paper_cutoff).sum()))

    intervals = {a+'-'+b: np.quantile((boot[a]-boot[b])[1:],[.025,.5,.975]).tolist()
                 for a,b in [(names[0],'original'),(names[1],'original'),(names[1],names[0])]}
    recall_intervals = {a+'-'+b: np.quantile((recall_boot[a]-recall_boot[b])[1:],[.025,.5,.975]).tolist()
                        for a,b in [(names[0],'original'),(names[1],'original'),(names[1],names[0])]}
    result = dict(revision=revision,
                  checkpoint=p.paper_config()['model_sha256'], fields=fields, family=family, orientation=orientation, seed=seed,
                  normal_fit=fit[3], statistics=stats, paired_sequence_ap=intervals,
                  paired_recall_at_fixed_dev_cutoffs=recall_intervals,
                  joint_pair_new=int((detections[names[1]] & ~detections[names[0]]).sum()),
                  joint_pair_lost=int((~detections[names[1]] & detections[names[0]]).sum()),
                  fit_seconds=fit[4], development_seconds=dev_seconds, calibration_seconds=cal_seconds,
                  metric_seconds=time.perf_counter()-phase, wall_seconds=time.perf_counter()-start)
    p.write_json(destination/'result.json',result)
    print({k:s['metrics'] for k,s in stats.items()}, flush=True)


@torch.inference_mode()
def verification_rows(model, raw, rows, evidence, *, development=False, verify=False):
    """Recompute frozen observations, retaining only the requested original slots."""
    sample = p.to_device(p.voxelize(raw['xyzi']), 'cuda')
    encoded = model.encode(sample)
    row_ids = torch.as_tensor(rows, device='cuda')
    target = torch.cat([F.normalize(encoded[key], dim=1)[row_ids]
                        for key in ('appearance', 'geometry')], dim=1)
    context = neighbor_design(sample, encoded, rows)
    classes = encoded['semantic_full'].argmin(1)[row_ids].cpu()
    distance = torch.linalg.vector_norm(sample['xyzi'][row_ids, :3], dim=1)
    bands = ConditionalReferences.range_band(distance).cpu()
    if development:
        ids = evidence['reference_ids'][rows]
        if not np.array_equal(classes.numpy(), evidence['semantic'][rows]):
            raise ValueError('Host semantic predictions changed')
    if not development or verify:
        joint = model.joint_features(encoded['appearance'][row_ids], encoded['geometry'][row_ids])
        retrieved = np.concatenate([model.joint_memory(x, references=True)[1].cpu().numpy()
                                    for x in joint.split(8192)])
        if development and not np.array_equal(retrieved, ids):
            raise ValueError('Retrieved template identities changed')
        ids = retrieved
    if verify:
        error = model.neighbor_residual(context, target).cpu().numpy()
        if not np.allclose(error, evidence['feature_error'], rtol=2e-6, atol=1e-7):
            raise ValueError('Frozen target or neighborhood differs from the archive')
    # Bank coordinates already include the frozen center, scale and metric.
    # A linear map of the mean equals the mean of mapped references.
    template = model.joint_memory.bank.cpu().numpy()[ids].mean(1)
    return template, context, target.cpu().numpy(), classes, bands


def additive_verifier(shard):
    # Stage 1 stacked A/G/D/E/C/L before the unit-weight dot product.
    return np.column_stack([shard[k] for k in ('E','C','L')]).astype(np.float64)@np.ones(3)


def unified_verify(anchor, normal, destination, probe=False):
    """One normal-only multivariate ridge predictor; all interventions share its weights."""
    import subprocess, time
    start = time.perf_counter()
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    fit_data, cal_data = p.stu_normal_split()
    manifest = p.screen_population()
    dev_data = p.Scans(manifest)
    model = load_model(p.ROOT/'model.pt')
    checkpoint = p.digest(p.ROOT/'model.pt')
    source = p.producer_source()
    def inputs(role, i, verify=False):
        dev = role == 'dev'
        raw = dev_data[i] if dev else p.read_normal_record((fit_data if role=='fit' else cal_data).records[i])
        record = (dev_data if dev else fit_data if role=='fit' else cal_data).records[i]
        path = anchor/f'{i:04}.npz' if dev else normal/f'{role}-{i:04}.npz'
        with np.load(path) as sh:
            slots = sh['slots']
            rows = np.searchsorted(raw['slots'],slots)
            if (sh['scan_sha256'].item()!=record['scan_sha256'] or sh['checkpoint'].item()!=checkpoint
                    or sh['producer_source'].item()!=source or not np.array_equal(raw['slots'][rows],slots)):
                raise ValueError('Source scan, checkpoint, producer or slots changed')
            if role=='fit':
                eligible = np.flatnonzero(raw['normal'])
                expected = np.sort(np.random.default_rng([p.SEED,i]).choice(eligible,min(len(eligible),4096),replace=False))
                if not np.array_equal(expected, rows):
                    raise ValueError('Normal fitting queries changed')
            elif not np.array_equal(rows,np.arange(len(rows))) or len(rows)!=len(raw['slots']):
                raise ValueError('Expected all observed slots')
            return verification_rows(model,raw,rows,sh,development=dev,verify=verify)

    if probe:
        for role in ('fit','dev'):
            before = time.perf_counter()
            values = inputs(role,0,True)
            print(role,len(values[0]),'seconds',time.perf_counter()-before,
                  'peak CUDA allocated',torch.cuda.max_memory_allocated(),flush=True)
        return
    destination.mkdir(parents=True,exist_ok=False)
    p.disk_check(1_000_000_000,destination)
    # Sufficient statistics avoid storing the high-dimensional fitting set.
    gram = cross = None
    for i in range(350):
        template,context,target,_,_ = inputs('fit',i)
        design = np.column_stack((template,context,np.ones(len(target))))
        if gram is None:
            gram = np.zeros((design.shape[1],design.shape[1]))
            cross = np.zeros((design.shape[1],target.shape[1]))
        gram += design.T@design
        cross += design.T@target.astype(np.float64)
        if i%50==0:
            print('fit',i,round(time.perf_counter()-start,1),flush=True)
    # Ridge in centered unit-variance coordinates, with unpenalized intercept.
    n = gram[-1,-1]
    variance = np.maximum(gram.diagonal()[:-1] - gram[:-1,-1]**2/n,1e-10)
    gram.flat[::len(gram)+1] += np.r_[.001*variance,0.]
    weight = np.linalg.solve(gram,cross)
    np.save(destination/'weight.npy',weight)
    width = model.joint_memory.bank.shape[1]
    only_template = np.r_[np.arange(width),len(gram)-1]
    center_weight = np.linalg.solve(gram[np.ix_(only_template,only_template)],cross[only_template])
    np.save(destination/'template-only.npy',center_weight)
    fit_seconds = time.perf_counter()-start
    names = ('guided','shuffle_context','shuffle_template','template_only')
    def errors(role,i):
        template,context,target,classes,bands = inputs(role,i)
        perm = paired_context_permutation(torch.zeros_like(classes),classes,bands).numpy()
        t = template @ weight[:template.shape[1]]
        c = context @ weight[template.shape[1]:-1] + weight[-1]
        # Both unit-norm observation blocks contribute their squared error.
        return {name:np.square(target-prediction).sum(1) for name,prediction in
                zip(names,(t+c,t+c[perm],t[perm]+c,template@center_weight[:-1]+center_weight[-1]))}
    parent_cal = []
    samples = {k:[] for k in names}
    for i in CAL_FRAMES:
        parts = errors('calibration',i)
        publish_shard(destination/f'cal-{i}.npz',parts)
        with np.load(normal/f'calibration-{i:04}.npz') as sh:
            rows = sh['eligible']
            parent_cal.append(sum(sh[k][rows] for k in ('E','C','L')))
            for k in names:
                samples[k].append(parts[k][rows])
    # Match positive tails and zero mass on normal data. Repeated input
    # residuals use the same upper empirical rank, including at inference.
    target_distribution = np.sort(np.concatenate(parent_cal))
    sorted_errors = {k:np.sort(np.concatenate(samples[k])) for k in names}
    np.savez(destination/'calibration.npz',parent=target_distribution,**sorted_errors)
    def calibrated(k,x):
        rank = np.searchsorted(sorted_errors[k],x,side='right')-1
        return target_distribution[rank.clip(0,len(target_distribution)-1)]
    def score(sh,near,rows,parts):
        common = sh['A']+sh['G']
        d = sh['D']
        local = dict(additive=additive_verifier(sh),**{k:calibrated(k,x) for k,x in parts.items()})
        return {k:(common+spatial_median(d+x,near)).astype(np.float32)[rows] for k,x in local.items()}
    cal_scores = {k:[] for k in ('additive',*names)}
    for i in CAL_FRAMES:
        temporary = destination/f'cal-{i}.npz'
        with np.load(temporary) as parts,np.load(normal/f'calibration-{i:04}.npz') as sh:
            for k,x in score(sh,sh['support'],sh['eligible'],parts).items():
                cal_scores[k].append(x)
        temporary.unlink()
    calibration_seconds = time.perf_counter()-start-fit_seconds
    labels = np.load(anchor/'labels.npy',mmap_mode='r')
    scores = {k:np.lib.format.open_memmap(destination/f'{k}.npy',mode='w+',dtype='f4',shape=labels.shape)
              for k in cal_scores}
    offsets = [0]
    scan_instance = np.zeros(len(labels),np.int64)
    positive = labels==1
    masks = {k:np.zeros(len(labels),bool) for k in ('appearance','geometry','confident','multiple','boundary')}
    ag = {k:np.empty(len(labels)) for k in ('A','G')}
    for i,record in enumerate(dev_data.records):
        parts = errors('dev',i)
        path = anchor/f'{i:04}.npz'
        with np.load(path) as sh,np.load(anchor/'support'/path.name) as sp:
            if sp['anchor_sha256'].item()!=p.digest(path):
                raise ValueError('Spatial support producer changed')
            rows = sp['eligible']
            sl = slice(offsets[-1],offsets[-1]+len(rows))
            offsets.append(sl.stop)
            raw = dev_data[i]
            if not np.array_equal(raw['targets'][rows],labels[sl]):
                raise ValueError('Point labels or ordering changed')
            for k,x in score(sh,sp['support'],rows,parts).items():
                scores[k][sl] = x
            for k in ag:
                ag[k][sl] = sh[k][rows]
            masks['confident'][sl] = sh['confidence'][rows]>=.9
            masks['multiple'][sl] = sum((sh[k][rows]>0).astype(int) for k in ('E','C','L'))>=2
            inst = raw['instance'][rows]
            scan_instance[sl] = np.where(inst>0,(i+1)*65536+inst.astype(np.int64),0)
            # A boundary has another host-predicted class within the eight
            # closest neighbors and one meter, including across semantic classes.
            near,dist = other_neighbors(raw['xyzi'][:,:3],8)
            cls = sh['semantic']
            masks['boundary'][sl] = ((cls[near]!=cls[:,None])&(dist<=1.)).any(1)[rows]
        if i%32==0:
            p.disk_check(100_000_000,destination)
            print('dev',i,round(time.perf_counter()-start,1),flush=True)
    if offsets[-1]!=len(labels):
        raise ValueError('Incomplete development population')
    dev_seconds = time.perf_counter()-start-fit_seconds-calibration_seconds
    a,g = [x>fpr_cutoff(x,labels) for x in ag.values()]
    masks.update(appearance=a&~g,geometry=g&~a,both=a&g,neither=~a&~g)
    return verification_report(destination,anchor,scores,labels,offsets,dev_data.records,cal_scores,
                               masks,scan_instance,dict(revision=revision,checkpoint=checkpoint,
                               producer_source=source,producer_revision=p.PRODUCER_REVISION,queries=int(n),
                               weights=weight.size,fit_seconds=fit_seconds,calibration_seconds=calibration_seconds,
                               development_seconds=dev_seconds),start)


def resampled_strict_recall(scores,labels,slices,weights):
    """Exact 0.01% ceiling in every sequence bootstrap draw, including cutoff ties."""
    normals=[scores[g][labels[g]==0] for g in slices]
    positives=[np.sort(scores[g][labels[g]==1]) for g in slices]
    sizes=np.asarray([len(v) for v in normals])
    budgets=(weights@sizes).astype(np.int64)//10000
    # A represented sequence can contribute at most the whole draw's budget.
    # Retaining that many top returns plus the pivot covers every feasible cutoff.
    tails=[]
    for values in normals:
        take=min(len(values),int(budgets.max())+1)
        tails.append(np.sort(np.partition(values,len(values)-take)[-take:]))
    thresholds=np.unique(np.concatenate(tails))
    counts=np.stack([len(v)-np.searchsorted(v,thresholds,side='right') for v in tails])
    lo=np.zeros(len(weights),dtype=np.int64)
    hi=np.full_like(lo,len(thresholds)-1)
    while np.any(lo<hi):
        mid=(lo+hi)//2
        alarms=(counts[:,mid].T*weights).sum(1)
        hi=np.where(alarms<=budgets,mid,hi)
        lo=np.where(alarms>budgets,mid+1,lo)
    detected=np.stack([len(v)-np.searchsorted(v,thresholds[lo],side='right') for v in positives])
    return 100*(detected.T*weights).sum(1)/(weights@np.asarray([len(v) for v in positives]))


def verification_report(destination,anchor,scores,labels,offsets,records,cal_scores,masks,instances,meta,start,semantic=None):
    import resource,time
    metric_start = time.perf_counter()
    pos = labels==1
    scores = dict(original=np.load(anchor/'scores.npy',mmap_mode='r'),**scores)
    changes = np.flatnonzero(np.r_[True,np.diff([r['sequence'] for r in records])!=0,True])
    slices = [slice(offsets[a],offsets[b]) for a,b in zip(changes[:-1],changes[1:])]
    weights = np.random.default_rng(206).multinomial(len(slices),np.full(len(slices),1/len(slices)),size=1000)
    boot = {}
    stats = {}
    comparators = [k for k in ('original','additive','ec','distilled','point_parent','hard','soft','paired','separate','learned','unguided','genuine','donor','no_c') if k in scores]
    if meta.get('mode')=='reference':
        comparators=list(dict.fromkeys([*comparators,meta['primary'],'r1',*meta['fits']]))
    if meta.get('mode')=='interface':
        comparators=list(dict.fromkeys([*comparators,*meta.get('operating_comparators',
            ('joint-206','r3-206','r3-207','distance','independent','blind-206','msp'))]))
    cutoffs = {k:{n:fpr_cutoff(scores[k],labels,n) for n in (10000,1000,100)} for k in scores}
    for k,x in scores.items():
        if meta.get('donor_pairs') or meta.get('mode')=='interface':
            print(f'Computing paired metrics for {k}',flush=True)
        calc = p.PointOODMetricsCalculator()
        calc.all_scores,calc.all_labels = [x],[labels]
        metrics = {n:float(v) for n,v in calc.compute_metrics().items()}
        boot[k] = sequence_ap(x,labels,slices,np.vstack([np.ones(len(slices)),weights]))
        if abs(boot[k][0]-metrics['AP'])>1e-9:
            raise ValueError('Paired AP differs from official metric')
        stats[k] = dict(metrics=metrics,ceilings={})
        for denominator in (10000,1000,100):
            cutoff = cutoffs[k][denominator]
            alarm = x>cutoff
            counts = dict(threshold=float(cutoff),ties=int(((x==cutoff)&~pos).sum()),
                          detected=int((alarm&pos).sum()),alarms=int((alarm&~pos).sum()),
                          instances=int(len(np.unique(instances[alarm&pos&(instances!=0)]))),
                          boundary_alarms=int((alarm&~pos&masks['boundary']).sum()),
                          cohorts={n:int((alarm&pos&m).sum()) for n,m in masks.items() if n!='boundary'})
            if semantic is not None:
                counts['native_class_alarms'] = np.bincount(semantic[alarm&~pos],minlength=19).tolist()
            if 'projection_clipped' in masks:
                counts['projection_alarms']={m:int((alarm&~pos&masks[m]).sum())
                    for m in ('projection_clipped','projection_occluded')}
            for base in comparators:
                ref = scores[base]
                other = ref>cutoffs[base][denominator]
                hit = np.unique(instances[alarm&pos&(instances!=0)])
                other_hit = np.unique(instances[other&pos&(instances!=0)])
                counts[base]=dict(new_instances=int(np.setdiff1d(hit,other_hit).size),lost_instances=int(np.setdiff1d(other_hit,hit).size),new=int((alarm&~other&pos).sum()),lost=int((~alarm&other&pos).sum()),
                                  new_alarms=int((alarm&~other&~pos).sum()),lost_alarms=int((~alarm&other&~pos).sum()))
                if meta.get('mode') in ('reference','interface') and denominator==10000 and k in meta['fits']:
                    for label,changed in [('gained_ids',np.setdiff1d(hit,other_hit)),('lost_ids',np.setdiff1d(other_hit,hit))]:
                        counts[base][label]=[[int(records[v//65536-1]['sequence']),int(records[v//65536-1]['frame']),
                                             int(v%65536)] for v in changed]
            counts['recall_pct']=100*counts['detected']/int(pos.sum())
            stats[k]['ceilings'][str(denominator)]=counts
        if k in cal_scores:
            blocks=[np.concatenate(cal_scores[k][j::2]) for j in (0,1)]
            transfer_cutoffs=[np.quantile(b,.99,method='higher') for b in blocks]
            stats[k]['calibration']=dict(points=sum(map(len,blocks)),opposite_fpr=[
                float((blocks[1-j]>v).mean()) for j,v in enumerate(transfer_cutoffs)])
            if meta.get('mode') in ('reference','interface'):
                calibration=np.concatenate(blocks)
                threshold=np.quantile(calibration,.99,method='higher')
                stats[k]['calibration'].update(sampled_q99=float(threshold),
                    sampled_fpr=float((calibration>threshold).mean()),
                    dev_alarms=int(((x>threshold)&~pos).sum()),dev_hits=int(((x>threshold)&pos).sum()))
    if meta.get('mode') in (*SPATIAL_MODES,'reference','interface'):
        draws=np.vstack([np.ones(len(slices),dtype=int),weights])
        recall={}
        for name in dict.fromkeys(('additive',meta.get('primary','learned'),*meta.get('strict_comparators',()))):
            value=scores[name]
            recall[name]=resampled_strict_recall(value,labels,slices,draws)
            if abs(recall[name][0]-stats[name]['ceilings']['10000']['recall_pct'])>1e-9:
                raise ValueError('Strict recall differs from the official population replay')
            stats[name]['score_quantiles']={label:np.quantile(value[mask],[.5,.9,.99,.999,.9999]).tolist()
                                            for label,mask in [('inlier',~pos),('unknown',pos)]}
        meta['paired_strict_recall']={n+'-additive':np.quantile((v-recall['additive'])[1:],[.025,.5,.975]).tolist()
                                      for n,v in recall.items() if n!='additive'}
        if meta.get('mode') in ('reference','interface'):
            meta['paired_strict_contrasts']={k+'-'+b:np.quantile((recall[k]-recall[b])[1:],[.025,.5,.975]).tolist()
                                             for k in meta['fits'] for b in recall if k!=b}
    if meta.get('mode')=='interface':
        # Both host evaluations use identical ordered sequence draws. Keep their
        # paired AP and strict-recall estimates for cross-host effect contrasts.
        publish_shard(destination/'sequence-draws.npz',dict(weights=weights,
            **{'ap_'+k:v for k,v in boot.items()},**{'strict_'+k:v for k,v in recall.items()}))
    if meta.get('donor_pairs'):
        differences={}
        for left,right in meta['donor_pairs']:
            for kind in ('donor','template_donor'):
                a,b=f'{left}_{kind}',f'{right}_{kind}'
                entry={}
                for metric,samples in [('ap',boot),('strict_recall',recall)]:
                    delta=(samples[left]-samples[a])-(samples[right]-samples[b])
                    entry[metric]=dict(observed=float(delta[0]),interval=np.quantile(delta[1:],[.025,.975]).tolist())
                differences[f'{left}-{right}-{kind}']=entry
        meta['relationship_differences']=differences
    intervals={k+'-'+b:np.quantile((boot[k]-boot[b])[1:],[.025,.5,.975]).tolist()
               for k in boot for b in (boot if meta.get('mode')=='interface' else (*comparators,'guided','untied'))
               if k!=b and b in boot}
    p.write_json(destination/'result.json',dict(**meta,statistics=stats,paired_ap=intervals,
                 instances=int(len(np.unique(instances[pos&(instances!=0)]))),boundary_normals=int((~pos&masks['boundary']).sum()),
                 cohorts={k:int((m&pos).sum()) for k,m in masks.items() if k!='boundary'},
                 metric_seconds=time.perf_counter()-metric_start,wall_seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def verifier_latency(model, raw, weight, errors, contributions):
    """Paired local-head timing after the shared encoder and four-ID retrieval."""
    import time
    sample=p.to_device(p.voxelize(raw['xyzi']),'cuda')
    enc=model.encode(sample)
    n=len(raw['xyzi'])
    joint=model.joint_features(enc['appearance'],enc['geometry'])
    match=[model.joint_memory(x,references=True) for x in joint.split(8192)]
    ids=torch.cat([x[1] for x in match])
    enc['joint_references']=ids
    values=torch.zeros((n,4),device=ids.device,dtype=torch.float64)
    values[:,3]=torch.cat([x[0] for x in match])
    bank=model.joint_memory.bank.cpu().numpy()
    def original():
        enc['evidence']={}
        model.joint_excess(values,sample,enc)
        e=enc.pop('evidence')
        return (e['D']+e['E']+e['C']+e['L']).cpu().numpy()
    def guided():
        t=bank[ids.cpu().numpy()].mean(1)
        c=neighbor_design(sample,enc,np.arange(n))
        target=torch.cat([F.normalize(enc[k],dim=1) for k in ('appearance','geometry')],1).cpu().numpy()
        expected=t@weight[:t.shape[1]]+(c@weight[t.shape[1]:-1]+weight[-1])
        residual=np.square(target-expected).sum(1)
        rank=np.searchsorted(errors,residual,side='right')-1
        return SERVE.joint_excess(model,values,sample,enc).cpu().numpy()+contributions[rank.clip(0,len(errors)-1)]
    times={'additive':[],'guided':[]}
    for repeat in range(4):
        calls=[('guided',guided),('additive',original)]
        for name,fn in (calls if repeat%2 else reversed(calls)):
            torch.cuda.synchronize()
            before=time.perf_counter()
            output=fn()
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-before
            if not np.isfinite(output).all():
                raise ValueError('Nonfinite local verification score')
            if repeat:
                times[name].append(elapsed)
    return dict(points=n,seconds=times)


@torch.inference_mode()
def verifier_diagnostics(anchor, fitted, destination):
    """Measure target-excluded normal context and conditional verifier contributions."""
    import subprocess,time,resource
    start = time.perf_counter()
    destination.mkdir(parents=True,exist_ok=False)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    with (fitted/'result.json').open() as stream:
        import json
        parent=json.load(stream)
    model=load_model(p.ROOT/'model.pt')
    if parent['checkpoint']!=p.digest(p.ROOT/'model.pt') or parent['producer_source']!=p.producer_source():
        raise ValueError('Verifier fitted against a different producer')
    w=np.load(fitted/'weight.npy')
    cal=p.stu_normal_split()[1]
    with np.load(fitted/'calibration.npz') as tables:
        error_table, scale = tables['guided'], tables['parent']
    latency=[]
    masked=[]
    for j,i in enumerate(CAL_FRAMES):
        raw=p.read_normal_record(cal.records[i])
        if j in (0,len(CAL_FRAMES)//2,len(CAL_FRAMES)-1):
            latency.append(verifier_latency(model,raw,w,error_table,scale))
        xyz=raw['xyzi'][:,:3]
        parity=np.floor(xyz/.75).astype(np.int64)%2
        visible=parity@np.array([1,2,4])!=j%8
        rows=np.flatnonzero(raw['normal']&~visible)
        template,full,target,classes,bands=verification_rows(model,raw,rows,None)
        # Remove whole central cells before both frozen views are encoded.
        sample=p.to_device(p.voxelize(raw['xyzi'][visible]),'cuda')
        enc=model.encode(sample)
        context=neighbor_design({'xyzi':torch.from_numpy(raw['xyzi'])},enc,rows,visible)
        perm=paired_context_permutation(torch.zeros_like(classes),classes,bands).numpy()
        fixed=template@w[:template.shape[1]]+w[-1]
        def mse(c):
            return float(np.square(target-(fixed+c@w[template.shape[1]:-1])).sum()/len(rows))
        masked.append(dict(frame=int(i),rows=len(rows),full=mse(full),full_shuffled=mse(full[perm]),
                           masked=mse(context),masked_shuffled=mse(context[perm])))
    labels=np.load(anchor/'labels.npy',mmap_mode='r')
    exact=np.empty(len(labels),np.float32)
    names=('without_E','without_C','without_L')
    scores={k:np.empty(len(labels),np.float32) for k in names}
    records=p.screen_population()['records']
    offsets=[0]
    for i,record in enumerate(records):
        path=anchor/f'{i:04}.npz'
        with np.load(path) as sh,np.load(anchor/'support'/path.name) as sp:
            if sh['producer_source'].item()!=parent['producer_source'] or sp['anchor_sha256'].item()!=p.digest(path):
                raise ValueError('Legacy evidence or support mismatch')
            rows=sp['eligible']
            offsets.append(offsets[-1]+len(rows))
            base=sh['A']+sh['G']
            d=sh['D']
            channels={c:sh[c].astype(np.float64) for c in ('E','C','L')}
            exact[offsets[-2]:offsets[-1]]=(base+spatial_median(d+additive_verifier(sh),sp['support']))[rows]
            for name,c in zip(names,channels):
                active=sum(x for key,x in channels.items() if key!=c)
                scores[name][offsets[-2]:offsets[-1]]=(base+spatial_median(d+active,sp['support']))[rows]
    reference=np.load(fitted/'additive.npy',mmap_mode='r')
    groups=np.flatnonzero(np.r_[True,np.diff([r['sequence'] for r in records])!=0,True])
    slices=[slice(offsets[a],offsets[b]) for a,b in zip(groups[:-1],groups[1:])]
    rng=np.random.default_rng(206)
    weights=rng.multinomial(len(slices),np.full(len(slices),1/len(slices)),size=1000)
    calc=p.PointOODMetricsCalculator()
    calc.all_scores,calc.all_labels=[exact],[labels]
    metrics={k:float(v) for k,v in calc.compute_metrics().items()}
    baseline=sequence_ap(exact,labels,slices,weights)
    replay=dict(metrics=metrics,changed=int((exact!=reference).sum()),max_error=float(np.abs(exact-reference).max()),
                paired_ap={},changed_alarm_masks={})
    for den in (10000,1000,100):
        replay['changed_alarm_masks'][str(den)]=int(((exact>fpr_cutoff(exact,labels,den))!=
                                                    (reference>fpr_cutoff(reference,labels,den))).sum())
    for k in ('guided','shuffle_template','shuffle_context','template_only'):
        pooled=np.load(fitted/f'{k}.npy',mmap_mode='r')
        replay['paired_ap'][k]=np.quantile(sequence_ap(pooled,labels,slices,weights)-baseline,[.025,.5,.975]).tolist()
    reference=exact
    results={}
    pos=labels==1
    for name,x in scores.items():
        calc=p.PointOODMetricsCalculator()
        calc.all_scores,calc.all_labels=[x],[labels]
        ceilings={}
        for den in (10000,1000,100):
            cutoff=fpr_cutoff(x,labels,den)
            alarm=x>cutoff
            ref=reference>fpr_cutoff(reference,labels,den)
            ceilings[str(den)]=dict(tp=int((alarm&pos).sum()),fp=int((alarm&~pos).sum()),
                                    new=int((alarm&~ref&pos).sum()),lost=int((~alarm&ref&pos).sum()),
                                    added_fp=int((alarm&~ref&~pos).sum()),removed_fp=int((~alarm&ref&~pos).sum()),
                                    ties=int(((x==cutoff)&~pos).sum()))
        results[name]=dict(metrics={k:float(v) for k,v in calc.compute_metrics().items()},
                           paired_ap=np.quantile(sequence_ap(x,labels,slices,weights)-baseline,[.025,.5,.975]).tolist(),
                           ceilings=ceilings)
    p.write_json(destination/'result.json',dict(revision=revision,
                 source=parent['revision'],checkpoint=parent['checkpoint'],producer_source=parent['producer_source'],
                 parent_replay=replay,masked_context=masked,verifier_latency=latency,ablations=results,wall_seconds=time.perf_counter()-start,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


class AdditiveModel(Model):
    """Archive-compatible additive readouts. The E+C path omits local shape support."""

    def encode_view(self, sample, positions):
        if self.include_shape:
            return super().encode_view(sample,positions)
        encoded = SERVE.encode(self,sample,positions)
        # The two-view wrapper passes this field through. E+C has no shape consumer.
        encoded['shallow'] = None
        return encoded

    def joint_excess(self, values, sample, encoded):
        if self.include_shape:
            evidence = encoded.setdefault('evidence',{})
            super().joint_excess(values,sample,encoded)
            return evidence['D']+(evidence['E'].double()+evidence['C']+evidence['L'])
        rows = np.arange(len(values))
        design = neighbor_design(sample,encoded,rows)
        target = torch.cat([F.normalize(encoded[k],dim=1) for k in ('appearance','geometry')],dim=1)
        context = torch.as_tensor(design,device=target.device,dtype=target.dtype)
        error = normal_excess(self.neighbor_residual(context,target),self.neighbor_quantiles)
        distance = torch.linalg.vector_norm(sample['xyzi'][:,:3],dim=1)
        support = torch.cat([self.conditional.surprise(c,r,ids) for c,r,ids in zip(
            context.split(8192),distance.split(8192),encoded['joint_references'].split(8192))])
        return SERVE.joint_excess(self,values,sample,encoded)+(error.double()+normal_excess(support,self.conditional.quantiles))


class OrderedNeighborhood(nn.Module):
    """Interpolate the inherited order statistic toward the valid-neighbor mean."""
    def __init__(self):
        super().__init__()
        self.mean_shift = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, value, neighbors, valid, maximum=False):
        near = torch.as_tensor(neighbors, device=value.device)
        mask = torch.as_tensor(valid, device=value.device)
        values = torch.cat((value[:, None], value[near].masked_fill(~mask, torch.inf)), 1)
        ordered = values.sort(dim=1, stable=True).values
        count = mask.sum(1, keepdim=True) + 1
        if maximum:
            center = ordered.gather(1, count - 1)
        else:
            center = .5 * (ordered.gather(1, (count-1)//2) + ordered.gather(1, count//2))
        mean = (value[:, None] + value[near].masked_fill(~mask, 0).sum(1, keepdim=True)) / count
        return (center + self.mean_shift * (mean-center)).flatten()


class RuleTemplates(Model):
    """Three independent absolute metrics and contextual support in one pointwise graph."""
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        for name in ('geometry','orbit_adapter','shared_scene','conditional','fine_predictor'):
            getattr(self,name).requires_grad_(True)
        for module, names in ((self.appearance_memory, ('metric','bank')),
                              (self.geometry_memory, ('metric','bank')),
                              (self.joint_memory, ('transform','bank')),
                              (self, ('neighbor_weight','neighbor_bias','fine_local_weight'))):
            for name in names:
                setattr(module, name, nn.Parameter(getattr(module, name)))
        self.appearance_adapter = nn.Linear(48,48,bias=False)
        nn.init.zeros_(self.appearance_adapter.weight)
        self.neighborhood = nn.ModuleList(OrderedNeighborhood() for _ in range(3))
        self.calibration_shift = nn.Parameter(torch.zeros(6,dtype=torch.float64))
        self.calibration_log_scale = nn.Parameter(torch.zeros(6,dtype=torch.float64))
        self.appearance_log_weight = nn.Parameter(torch.zeros(2,dtype=torch.float64))
        self.support_gain = nn.Parameter(torch.ones(6,dtype=torch.float64))
        self.support_offset = nn.Parameter(torch.zeros(6,dtype=torch.float64))

    def excess(self,value,q,index):
        # Preserve native scalar promotion before applying an adjustable affine
        # calibration and the inherited positive, bounded support transformation.
        z = (value-q[3])/(q[2]-q[0])
        return (z*self.calibration_log_scale[index].to(z).exp()+self.calibration_shift[index].to(z)).clamp(0,1)

    @staticmethod
    def marginal(query, memory, alternate=None):
        # Bank ordering breaks exact ties. Only selected distances carry gradients.
        query = F.normalize(query.double().cpu(),dim=1)
        metric = memory.metric.cpu()
        if alternate is not None:
            other = F.normalize(alternate.double().cpu(),dim=1)
            displacement = ((query-other)*.5) @ metric
            query = (query+other)*.5
        query = query @ metric
        bank = memory.bank.cpu()
        x, b = query.detach().numpy(), bank.detach().numpy()
        count = 1 if memory.retrieval=='nearest' else 4
        def select(start):
            distances = cdist(x[start:start+512],b)
            ids = []
            rows = np.arange(len(distances))
            for _ in range(count):
                idx = distances.argmin(1)
                ids.append(idx)
                distances[rows,idx] = np.inf
            return np.stack(ids,axis=1)
        with ThreadPoolExecutor(max_workers=memory.search_threads) as pool:
            ids = torch.from_numpy(np.concatenate(list(pool.map(select,range(0,len(x),512)))))
        delta = query-bank[ids[:,-1]]
        if alternate is not None:
            delta = torch.cat((delta,displacement),1)
        return torch.linalg.vector_norm(delta,dim=1),ids

    def encode_view(self,sample,positions):
        if hasattr(self,'fine_support'):
            return super().encode_view(sample,positions)
        enc = SERVE.encode(self,sample,positions)
        enc['shallow'] = None
        return enc

    def encode(self,sample,positions=None):
        if hasattr(self,'geometry_transfer'):
            if positions is not None:
                raise ValueError('Geometry transfer uses full scans for spatial support')
            return transfer_features(self,geometry_observation(self,sample))
        encoded = super().encode(sample,positions)
        for key in ('appearance','alternate_appearance'):
            encoded[key] = encoded[key]+self.appearance_adapter(encoded[key])
        return encoded

    def predict(self,sample,*,evidence=None):
        return self.score_encoded(sample,self.encode(sample),evidence=evidence)

    def retrieve(self,enc):
        device = enc['semantic'].device
        parts, refs = [], []
        start = 0
        for a,g,alt in zip(*(enc[k].split(8192) for k in ('appearance','geometry','alternate_appearance'))):
            radius, _ = self.marginal(a,self.appearance_memory,alt)
            if 'view_variance' in enc:
                radius = (radius.square()+enc['view_variance'][start:start+len(a)].double().cpu()).sqrt()
            start += len(a)
            geo, _ = self.marginal(g,self.geometry_memory)
            joint, ids = self.joint_memory(self.joint_features(a,g),references=True)
            parts.append(torch.stack((radius.to(device)*self.view_affine[0]+self.view_affine[1],
                                      geo.to(device),joint),1))
            refs.append(ids)
        radius,geo,joint = torch.cat(parts).T
        return radius,geo,joint,torch.cat(refs)

    def score_encoded(self,sample,enc,*,evidence=None,retrieved=None):
        """Aligned A/G, two-view appearance and contextual taps from the current host adapter."""
        xyz = sample['xyzi'][:,:3].detach().cpu().numpy()
        energy = enc['semantic']
        device = energy.device
        radius,geo,joint,ids = self.retrieve(enc) if retrieved is None else retrieved
        values = torch.stack((self.semantic_ambiguity(energy),radius,geo,joint),1)
        q = self.score_quantiles
        raw = (((values[:,:2]-q[:2,1])/(q[:2,2]-q[:2,0]))*self.appearance_log_weight.exp()).sum(1)
        distance = np.linalg.norm(xyz.astype(np.float64),axis=1)
        near, dist = sample['_spatial_neighbors'] if '_spatial_neighbors' in sample else other_neighbors(xyz,32)
        near, dist = near[:,:8], dist[:,:8]
        scale = np.interp(distance,self.range_centers.cpu().numpy(),self.range_scales.cpu().numpy())
        smooth = self.neighborhood[0](raw/torch.as_tensor(scale,device=device),near,dist<=1.)
        composed = self.neighborhood[1](smooth,near,dist<=.25,maximum=True)
        low, mid, high = torch.quantile(composed,composed.new_tensor([.25,.5,.75]))
        if high-low <= 1e-12:
            raise ValueError('Degenerate scan scale')
        appearance = (composed-mid)/(high-low)
        if 'estimated_support' in enc:
            scale_support = enc['estimated_support']
        else:
            residual = self.fine_density(self.scale_residual(enc['context'],enc['geometry']))
            scale_support = self.excess(residual,self.fine_quantiles,1)
        geom = torch.maximum(self.excess(geo,q[2],0),scale_support)
        context = sample.get('_semantic_context')
        if context is None:
            design = neighbor_design(sample,enc,np.arange(len(xyz)))
            context = torch.as_tensor(design,device=device,dtype=energy.dtype)
        target = torch.cat([F.normalize(enc[k],dim=1) for k in ('appearance','geometry')],1)
        ranges = torch.linalg.vector_norm(sample['xyzi'][:,:3],dim=1)
        if hasattr(self,'shortlist'):
            physical = enc.get('physical')
            if physical is None:
                physical = rule_physical(sample['xyzi'])
            local_score = shortlist_local(self,enc,context,ranges,ids,joint,self.neighbor_residual(context,target),physical)
        else:
            if hasattr(self,'template_context'):
                physical = enc.get('physical')
                if physical is None:
                    physical = rule_physical(sample['xyzi']) if self.template_context.use_physical else context[:,:8]
                responses = [contextual_terms(self,*parts) for parts in zip(*(v.split(8192) for v in
                             (context,physical,ranges,ids,target)))]
                error,scene,_ = map(torch.cat,zip(*responses))
                shape = torch.zeros_like(error)
            else:
                error = self.neighbor_residual(context,target)
                modes = self.fine_support.local_id(enc['shallow'],enc['alternate_shallow'])
                scenes, shapes = [], []
                for c,r,j,k in zip(context.split(8192),ranges.split(8192),ids.split(8192),modes.split(8192)):
                    scene,weights = self.conditional.surprise(c,r,j,weights=True)
                    scenes.append(scene)
                    shapes.append(self.fine_support.pairing_surprise(k,j,weights,self.conditional.range_band(r)))
                scene = torch.cat(scenes)
                shape = self.excess(torch.cat(shapes),self.fine_support.quantiles,5)
            terms = (self.excess(joint,q[3],2),self.excess(error,self.neighbor_quantiles,3),
                     self.excess(scene,self.conditional.quantiles,4),shape)
            d,e,c,l = (x.double()*gain+offset for x,gain,offset in zip(terms,self.support_gain[2:],self.support_offset[2:]))
            local_score = d+(e+c+l)
            if evidence is not None:
                evidence.update(zip(('D','E','C','L'),terms))
        a = appearance*self.support_gain[0]+self.support_offset[0]
        g = geom*self.support_gain[1]+self.support_offset[1]
        semantic = energy.argmin(1)
        classes = semantic.cpu().numpy()
        local = self.neighborhood[2](local_score,near,(dist<=1.) & (classes[near]==classes[:,None]))
        if evidence is not None:
            evidence.update(A=appearance,G=geom,local_score=local_score,spatial=local)
            evidence.update(reference_ids=ids,appearance_radius=radius,geometry_distance=geo,joint_distance=joint)
        return dict(score=(a+g+local).float(),semantic=semantic,logits=-energy)


def load_rules(path=None,*,parent=None):
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = torch.load(path,map_location='cpu',weights_only=True) if path else None
    if saved and 'native_width' in saved:
        model = NativeRules(saved['native_width'],saved['use_physical'],saved['view']).cuda().eval()
    else:
        model = RuleTemplates().cuda().eval()
        if saved and 'mode' in saved:
            enable_context(model,saved['mode'])
        if saved and 'geometry_width' in saved:
            enable_geometry_transfer(model,saved['geometry_width'])
    if saved:
        if 'shortlist' in saved:
            state = {k.removeprefix('shortlist.'):v for k,v in saved['model'].items() if k.startswith('shortlist.')}
            install_shortlist(model,reference_from_config(dict(**saved['shortlist'],state=state)))
        for name in ('calibration_shift','calibration_log_scale','appearance_log_weight'):
            saved['model'].setdefault(name,getattr(model,name).detach())
        model.load_state_dict(saved['model'],strict=True)
        return model
    state = torch.load(parent or p.ROOT/'model.pt',map_location='cpu',weights_only=True)
    expected = {'appearance_adapter.weight','support_gain','support_offset','calibration_shift','calibration_log_scale','appearance_log_weight',
                *(f'neighborhood.{i}.mean_shift' for i in range(3))}
    missing, extra = model.load_state_dict(state,strict=False)
    if set(missing)!=expected or extra:
        raise ValueError('Additive parent differs from expected architecture')
    return model


@torch.inference_mode()
def rule_parity(destination):
    import time
    start = time.perf_counter()
    model = load_rules()
    anchor = p.ROOT/'assets/runs/anchor-192'
    population = p.screen_population()
    dataset = p.Scans(population)
    checkpoint = p.digest(p.ROOT/'model.pt')
    scores, parents, labels = [], [], []
    errors = {}
    for i,record in enumerate(dataset.records):
        raw = dataset[i]
        inputs = p.to_device(p.voxelize(raw['xyzi']),'cuda')
        evidence = {}
        result = model.predict(inputs,evidence=evidence)
        path = anchor/f'{i:04}.npz'
        with np.load(path) as sh, np.load(anchor/'support'/path.name) as sp:
            if (sh['scan_sha256'] != record['scan_sha256'] or sh['checkpoint'] != checkpoint
                or sp['anchor_sha256'] != p.digest(path) or sh['producer_source'] != p.producer_source()
                or not np.array_equal(sh['slots'],raw['slots'])
                or not np.array_equal(sh['semantic'],result['semantic'].cpu().numpy())):
                raise ValueError(f'Parent identity changed at frame {i}')
            for name,value in evidence.items():
                if name in ('local_score','spatial'):
                    continue
                x,y = value.cpu().numpy(),sh[name]
                delta = float(np.abs(x-y).max())
                errors[name] = max(delta,errors.get(name,0))
                if not np.allclose(x,y,rtol=2e-6,atol=1e-7) or (name=='reference_ids' and delta):
                    raise ValueError(f'Parent {name} changed at frame {i}: {delta}')
            ref = (sh['A']+sh['G']+spatial_median(sh['D']+additive_verifier(sh),sp['support'])).astype(np.float32)
            score = result['score'].cpu().numpy()
            ids = sp['eligible']
            if not np.array_equal(ids,np.flatnonzero(raw['targets']>=0)):
                raise ValueError('Eligible point identities changed')
            delta = float(np.max(np.abs(ref-score)))
            errors['score'] = max(delta,errors.get('score',0))
            if not np.allclose(score,ref,rtol=2e-6,atol=1e-7):
                raise ValueError(f'Point score changed at frame {i}: {delta}')
            scores.append(score[ids])
            parents.append(ref[ids])
            labels.append(raw['targets'][ids])
        if i%16==0:
            print('Live parity',i+1,'seconds',round(time.perf_counter()-start,1),errors,flush=True)
    pred,ref,y = map(np.concatenate,(scores,parents,labels))
    budgets = {}
    for cost in (10000,1000,100):
        alarm = pred>fpr_cutoff(pred,y,cost)
        if not np.array_equal(alarm,ref>fpr_cutoff(ref,y,cost)):
            raise ValueError(f'Operating identities changed at 1/{cost}')
        budgets[cost] = [int(alarm[y==label].sum()) for label in (0,1)]
    p.write_json(destination,dict(errors=errors,metrics=p.rank_metrics(pred[y==0],pred[y==1]),
        parent=p.rank_metrics(ref[y==0],ref[y==1]),budgets=budgets,eligible=len(y),anomalies=int(y.sum()),
        different_float32=int((ref!=pred).sum()),seconds=time.perf_counter()-start,
        gpu_peak=torch.cuda.max_memory_allocated()))


def rule_gradients(destination):
    """Use actual normal returns to check frozen semantics, both view taps and score gradients."""
    raw,_ = p.evidence_frame('fit',0)
    sample = p.to_device(p.voxelize(raw['xyzi']),'cuda')
    model = load_rules()
    parent = load_scoring_model(p.ROOT/'model.pt','additive')
    with torch.no_grad():
        actual,reference = model.encode(sample),parent.encode(sample)
        checked = {}
        for key in ('appearance','geometry','alternate_appearance','shallow','alternate_shallow','context','semantic_full'):
            if not torch.equal(actual[key],reference[key]):
                raise ValueError(f'Live representation changed: {key}')
            checked[key] = list(actual[key].shape)
        rows = torch.arange(0,len(raw['xyzi']),23,device='cuda')
        for name in ('appearance','geometry'):
            source = actual[name][rows]
            memory = getattr(parent,name+'_memory')
            query = unit_numpy(source.cpu().numpy())
            alt = actual['alternate_appearance'][rows] if name=='appearance' else None
            if alt is not None:
                query = .5*(query+unit_numpy(alt.cpu().numpy()))
            distance = cdist(query @ memory.metric.cpu().numpy(),memory.bank.cpu().numpy())
            _,ids = model.marginal(source,getattr(model,name+'_memory'),alt)
            expected = np.argsort(distance,axis=1,kind='stable')[:,:ids.shape[1]]
            if not np.array_equal(expected,ids.numpy()):
                raise ValueError(f'Independent {name} assignments changed')
            checked[name+'_ids'] = list(ids.shape)
    del actual,reference,parent
    # Differentiate the complete score, including global frame quantiles, on a normal scan.
    score = model.predict(sample)['score']
    score.square().mean().backward()
    groups = ('appearance_adapter','geometry','orbit_adapter','shared_scene','conditional','neighbor_weight',
              'appearance_memory','geometry_memory','joint_memory','support_gain','neighborhood','fine_predictor')
    norms = {k:sum(float(v.grad.detach().double().square().sum()) for n,v in model.named_parameters()
                   if n.split('.')[0]==k and v.grad is not None)**.5 for k in groups}
    if any(not math.isfinite(v) or v<=0 for v in norms.values()) or any(v.grad is not None for v in model.appearance.parameters()):
        raise ValueError(f'Invalid score gradients: {norms}')
    p.write_json(destination,dict(frame=0,population='fit',points=len(score),representations=checked,
                                 gradient_norms=norms,gpu_peak=torch.cuda.max_memory_allocated()))


class TemplateContext(nn.Module):
    """Predict normal modality coordinates from a distribution over normal templates."""
    def __init__(self, memory, use_physical):
        super().__init__()
        self.use_physical = use_physical
        # Undo the inherited joint metric to initialize each value in actual A/G coordinates.
        with torch.no_grad():
            values = torch.linalg.solve(memory.transform.cpu().T,memory.bank.cpu().T).T
            values = values*memory.scale.cpu()+memory.center.cpu()
        self.values = nn.Parameter(values[:,:112].float().contiguous())
        self.physical = network(8,48,512)
        nn.init.zeros_(self.physical[-1].weight)
        nn.init.zeros_(self.physical[-1].bias)
        self.amplitude = nn.Parameter(torch.zeros(112))
        self.register_buffer('mean',torch.zeros(8))
        self.register_buffer('scale',torch.ones(8))

    def forward(self, conditional, context, ranges, physical):
        logits,prior = conditional.logits(context,ranges)
        if self.use_physical:
            logits = logits+self.physical(((physical-self.mean)/self.scale).clamp(-12,12))
        posterior = F.log_softmax(logits,1)
        delta = (posterior.exp()-prior.softmax(1)) @ self.values
        return posterior,prior,delta*self.amplitude


def rule_physical(xyzi,rows=None):
    raw = xyzi.detach().cpu().numpy()
    moments = np.column_stack((raw[:,2:4],raw[:,2:4]**2))
    rows = np.arange(len(raw)) if rows is None else rows
    return torch.as_tensor(np.column_stack([surrounding_context(raw[:,:3],moments,width,rows)[0]
                            for width in (.75,2.25)]),device=xyzi.device,dtype=xyzi.dtype)


def contextual_terms(model,context,physical,ranges,ids,target):
    posterior,prior,delta = model.template_context(model.conditional,context,ranges,physical)
    error = (target-(context@model.neighbor_weight+model.neighbor_bias+delta)).square().sum(1)
    assigned = posterior.gather(1,ids)
    surprise = prior.gather(1,ids).logsumexp(1)-assigned.logsumexp(1)
    return error,surprise,-assigned.mean(1)


def enable_context(model,mode):
    model.template_context = TemplateContext(model.joint_memory,mode!='semantic').to(model.neighbor_bias.device)
    del model.fine_support
    return model


def rule_observations(rich):
    return np.column_stack((rich['context'],rich['physical'],rich['ranges'],rich['center'])).astype(np.float32)


def rule_batch(model,x,ids):
    return contextual_terms(model,x[:,:40],x[:,40:48],x[:,48],ids,x[:,49:])


def rule_fit(destination,mode,steps,seed):
    import time
    start = time.perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    runs = p.ROOT/'assets/runs'
    model = enable_context(load_rules(),mode)
    p.seed_all(seed)
    rows, probe = [],[]
    for i in range(350):
        with np.load(runs/'normal-192'/f'fit-{i:04}.npz') as sh, checked_reference(runs/'r2-observations','fit',i,sh) as rich:
            (probe if i%10==9 else rows).append((rule_observations(rich),rich['ids'],rich['semantic']))
    def pack(dataset):
        return [torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*dataset)]
    x,ids,classes = pack(rows)
    h,j,_ = pack(probe)
    ids,j = ids.long(),j.long()
    del rows,probe
    model.template_context.mean.copy_(x[:,40:48].mean(0))
    model.template_context.scale.copy_(x[:,40:48].std(0).clamp_min(1e-5))
    params = [model.neighbor_weight,model.neighbor_bias,*model.template_context.parameters(),
              *model.conditional.network.parameters()]
    optimizer = torch.optim.AdamW(params,lr=.0003,weight_decay=0.)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    def diagnostic():
        with torch.no_grad():
            return (torch.stack([torch.stack([v.double().sum() for v in rule_batch(model,h[z],j[z].long())])
                for z in torch.arange(len(h),device='cuda').split(1024)]).sum(0)/len(h)).tolist()
    history = [diagnostic()]
    if mode=='balanced':
        groups = [torch.where(classes==k)[0] for k in classes.unique()]
    prep = time.perf_counter()-start
    for step in range(steps):
        idx = torch.randint(len(x),(512,),generator=rng,device='cuda')
        if mode=='balanced':
            # Retain empirical normals in half the batch and share half among native classes.
            n = 256//len(groups)
            idx[:n*len(groups)] = torch.cat([g[torch.randint(len(g),(n,),generator=rng,device='cuda')] for g in groups])
        error,_,ce = rule_batch(model,x[idx],ids[idx].long())
        loss = error.mean()+.1*ce.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step+1 in (steps//2,steps):
            history.append(diagnostic())
    destination.mkdir(parents=True)
    torch.save(dict(mode=mode,model=model.state_dict()),destination/'model.pt')
    p.write_json(destination/'fit.json',dict(mode=mode,seed=seed,steps=steps,batch=512,fit=len(x),
        probe=len(h),probe_error_surprise_crossentropy=history,amplitude_norm=float(model.template_context.amplitude.detach().norm()),
        preparation_seconds=prep,seconds=time.perf_counter()-start))


@torch.inference_mode()
def rule_compare(destination,paths):
    import time
    start = time.perf_counter()
    runs = p.ROOT/'assets/runs'
    if destination.exists():
        raise FileExistsError(destination)
    models = {path.name:load_rules(path/'model.pt') for path in paths}
    parents = {f'r3-{seed}':restore_reference(runs/f'r3-matching-{seed}')[0].eval() for seed in (206,207)}
    scales = evidence_scales()
    primary = paths[0].name
    donors = [primary+'-donor'] if models[primary].template_context.use_physical else []
    names = [*models,*parents,*donors]
    live = []
    def contributions(role,i,raw,sh):
        with checked_reference(runs/'r2-observations',role,i,sh) as rich:
            inputs = torch.from_numpy(rule_observations(rich)).cuda()
            ids = torch.from_numpy(rich['ids'].astype(np.int64)).cuda()
            classes = torch.from_numpy(rich['semantic']).long()
            reference = torch.from_numpy(reference_inputs(rich)).cuda()
        out = {}
        z = torch.from_numpy(integration_observations(sh,scales)[:,:4].astype(np.float32)).cuda()
        for name,parent in parents.items():
            out[name] = torch.cat([parent(b,j,e) for b,j,e in zip(reference.split(4096),ids.split(4096),
                                                                  z.split(4096))]).double().cpu().numpy()
        for name in [*models,*donors]:
            model = models[primary if name in donors else name]
            measurement = inputs
            if name in donors:
                measurement = inputs.clone()
                perm = paired_context_permutation(torch.zeros_like(classes),classes,
                    ConditionalReferences.range_band(inputs[:,48]).cpu())
                measurement[:,40:48] = inputs[perm,40:48]
            chunks = []
            for x,j in zip(measurement.split(8192),ids.split(8192)):
                err,surprise,_ = rule_batch(model,x,j)
                chunks.append((normal_excess(err,model.neighbor_quantiles).double()
                               +normal_excess(surprise,model.conditional.quantiles)).cpu().numpy())
            out[name] = sh['D']+np.concatenate(chunks)
            if role=='dev' and i in (0,96,191) and name in models:
                with np.load(runs/'anchor-192'/'support'/f'{i:04}.npz') as sp:
                    expected = (sh['A']+sh['G']+spatial_median(out[name],sp['support'])).astype(np.float32)
                begin = time.perf_counter()
                pred = model.predict(p.to_device(p.voxelize(raw['xyzi']),'cuda'))
                score = pred['score'].cpu().numpy()
                delta = float(np.max(np.abs(score-expected)))
                if not np.allclose(score,expected,rtol=2e-6,atol=1e-7) or not np.array_equal(pred['semantic'].cpu(),classes):
                    raise ValueError(f'Live {name} differs from cached inputs on {i}: {delta}')
                live.append(dict(name=name,index=i,max_error=delta,seconds=time.perf_counter()-begin))
        return out
    confirm_ec(runs/'anchor-192',runs/'normal-192',destination,contributions=contributions,
        meta=dict(mode='interface',primary=primary,fits=list(models),operating_comparators=names,
                  file_parity=live,strict_comparators=names),start=start,component='local',names=names)


class GeometryTransfer(nn.Module):
    """Recover independent physical support coordinates from native features and raw returns."""
    def __init__(self,width):
        super().__init__()
        self.point = network(6,48,48)
        self.register_buffer('location',torch.zeros(width+8))
        self.register_buffer('scale',torch.ones(width+8))
        self.affine = nn.Linear(width+8,64)
        self.hidden = nn.Sequential(nn.Linear(width+8+96,192),nn.LayerNorm(192),nn.GELU(),
                                    nn.Linear(192,192),nn.LayerNorm(192),nn.GELU())
        self.direction = nn.Linear(192,64)
        self.excess = nn.Linear(192,1)
        nn.init.zeros_(self.direction.weight)
        nn.init.zeros_(self.direction.bias)
        nn.init.zeros_(self.excess.weight)
        nn.init.zeros_(self.excess.bias)

    def forward(self,x,patch):
        x = ((x-self.location)/self.scale).clamp(-16,16)
        tokens = self.point(patch)
        h = self.hidden(torch.cat((x,tokens.mean(1),tokens.amax(1)),1))
        return F.normalize(self.affine(x)+self.direction(h),dim=1),self.excess(h).flatten()


def enable_geometry_transfer(model,width):
    model.geometry_transfer = GeometryTransfer(width).to(model.neighbor_weight.device)
    for name in ('geometry','orbit_adapter','fine_predictor','fine_centers','fine_bandwidth_squared',
                 'fine_local_weight','fine_geometry_scale','fine_density','fine_quantiles'):
        delattr(model,name)


def geometry_observation(model,sample):
    """The native head still evaluates its two deployed views. No encoder tap is captured."""
    xyzi = sample['xyzi']
    decoded = model.appearance.backbone_features(sample)
    a = model.appearance.appearance_features(sample,decoded)
    alternate = model.appearance.features(complementary_view(sample))
    left,right = (model.appearance.feature_energy(x) for x in (a,alternate))
    energy = torch.where((model.semantic_ambiguity(right)<model.semantic_ambiguity(left))[:,None],right,left)
    rows = np.arange(len(xyzi))
    patch = torch.as_tensor(raw_patch(xyzi.detach().cpu().numpy(),rows),device=xyzi.device)
    physical = rule_physical(xyzi)
    return dict(appearance=a,alternate_appearance=alternate,semantic=energy,semantic_full=energy,
                physical=physical,coordinates=torch.cat((decoded,physical),1),patch=patch)


def transfer_features(model,obs):
    parts = [model.geometry_transfer(x,h) for x,h in zip(obs['coordinates'].split(8192),obs['patch'].split(8192))]
    g,s = map(torch.cat,zip(*parts))
    return dict(obs,appearance=obs['appearance']+model.appearance_adapter(obs['appearance']),
                alternate_appearance=obs['alternate_appearance']+model.appearance_adapter(obs['alternate_appearance']),
                geometry=g,estimated_support=s.clamp(0,1))


def geometry_fit(parent,destination,objective,steps,seed):
    import time
    start = time.perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    runs = p.ROOT/'assets/runs'
    ck = parent/'model.pt'
    saved = torch.load(ck,map_location='cpu',weights_only=True)
    mode = saved['mode']
    del saved
    model = load_rules(ck).requires_grad_(False)
    p.seed_all(seed)
    rows,probe = [],[]
    for i in range(350):
        name = f'fit-{i:04}.npz'
        norm = runs/'normal-192'/name
        richpath = runs/'r2-observations'/name
        with np.load(norm) as sh,checked_reference(runs/'r2-observations','fit',i,sh) as rich,np.load(runs/'r4-interface'/name) as interface:
            if (interface['normal']!=p.digest(norm) or interface['rich']!=p.digest(richpath)
                or interface['checkpoint']!=sh['checkpoint'] or not np.array_equal(interface['slots'],sh['slots'])):
                raise ValueError('Changed geometry-transfer queries')
            x = np.column_stack((interface['lite'],rich['physical'])).astype(np.float32)
            (probe if i%10==9 else rows).append((x,interface['patch'],rich['center'],sh['G'].astype(np.float32)))
    def pack(data):
        return [torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*data)]
    x,patch,target,excess = pack(rows)
    hold = pack(probe)
    del rows,probe
    width = x.shape[1]-8
    enable_geometry_transfer(model,width)
    head = model.geometry_transfer
    head.location.copy_(x.mean(0))
    head.scale.copy_(x.std(0).clamp_min(1e-5))
    # Fit the affine starting direction on normal rows of the training split only.
    design = ((x[::8]-head.location)/head.scale).clamp(-16,16).double()
    design = torch.cat((design,torch.ones_like(design[:,:1])),1)
    ridge = torch.eye(design.shape[1],dtype=design.dtype,device=design.device)*(.001*len(design))
    coefficient = torch.linalg.solve(design.T@design+ridge,design.T@target[::8,48:].double())
    with torch.no_grad():
        head.affine.weight.copy_(coefficient[:-1].T)
        head.affine.bias.copy_(coefficient[-1])
    gm = model.geometry_memory
    metric,bank = gm.metric.float(),gm.bank.float()
    jm = model.joint_memory
    joint_metric = jm.transform.float()/jm.scale.float()[:,None]
    def losses(x,patch,target,excess):
        pred,s = head(x,patch)
        a,g = target[:,:48],target[:,48:]
        error = pred-g
        direction = error.square().sum(1)
        physical = (error@metric).square().mean(1)
        joint = ((model.joint_features(a,pred)-model.joint_features(a,g)) @ joint_metric).square().mean(1)
        radius = torch.cdist(pred@metric,bank).amin(1)
        q = model.score_quantiles[2].float()
        support = torch.maximum(((radius-q[3])/(q[2]-q[0])).clamp(0,1),s)
        # Positive calibrated normal tails receive greater weight, including boundary errors.
        excess_loss = (1+15*excess)*(support-excess).square()
        return torch.stack((direction,physical,joint,excess_loss),1)
    @torch.no_grad()
    def diagnose():
        return (torch.stack([losses(*(v[sl] for v in hold)).double().sum(0)
             for sl in torch.arange(len(hold[0]),device='cuda').split(1024)]).sum(0)/len(hold[0])).tolist()
    rng = torch.Generator(device='cuda').manual_seed(seed)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.0004,weight_decay=.0001)
    history = [diagnose()]
    prep = time.perf_counter()-start
    for step in range(steps):
        idx = torch.randint(len(x),(512,),generator=rng,device='cuda')
        components = losses(x[idx],patch[idx],target[idx],excess[idx]).mean(0)
        loss = components[0]+components[3]
        if objective=='metric':
            loss = loss+components[1]+components[2]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step+1 in (steps//2,steps):
            history.append(diagnose())
    destination.mkdir(parents=True)
    torch.save(dict(mode=mode,geometry_width=width,model=model.state_dict()),destination/'model.pt')
    p.write_json(destination/'fit.json',dict(parent=parent.name,parent_checkpoint=p.digest(ck),objective=objective,
        steps=steps,batch=512,seed=seed,normal_fit=len(x),normal_probe=len(hold[0]),probe_losses=history,
        preparation_seconds=prep,seconds=time.perf_counter()-start))


@torch.inference_mode()
def geometry_compare(destination,paths,donor=False):
    import time
    start = time.perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    runs = p.ROOT/'assets/runs'
    labels = [path.name for path in paths]
    reserved = {'original','ec','additive'}
    if donor:
        reserved.update(('r3-206','inherit-A','inherit-G','inherit-local',labels[0]+'-donor'))
    if len(set(labels))!=len(labels) or reserved.intersection(labels):
        raise ValueError('Comparison models need distinct names separate from their controls')
    models = {path.name:load_rules(path/'model.pt') for path in paths}
    primary = paths[0].name
    host = interface_host('lite') if any(isinstance(m,NativeRules) for m in models.values()) else None
    if donor and not isinstance(models[primary],NativeRules):
        raise ValueError('Physical donor requires the native observation graph')
    diagnostics = [primary+'-donor','inherit-A','inherit-G','inherit-local','r3-206'] if donor else []
    names = [*models,*diagnostics]
    identity = {k:dict(points=0,same_first=0,shared_identities=0) for k in ('normal','outlier')}
    if donor:
        control,_ = restore_reference(runs/'r3-matching-206')
        scales = evidence_scales()
    # Reuse only bitwise-identical encoders and memories on the same observed frame.
    groups = []
    sources = {}
    prefixes = ('detail','embedding','appearance_adapter','alternate','input_mean','input_scale','geometry_transfer',
                'appearance_memory','geometry_memory','joint_memory','shared_scene','view_affine')
    for name,model in models.items():
        if isinstance(model,NativeRules):
            state = {k:v for k,v in model.state_dict().items() if k.split('.')[0] in prefixes}
            for owner,members in groups:
                other = sources[owner]
                if model.view==models[owner].view and state.keys()==other.keys() and all(
                        torch.equal(v,other[k]) for k,v in state.items()):
                    members.append(name)
                    break
            else:
                sources[name] = state
                groups.append((name,[name]))
    cal = p.stu_normal_split()[1].records
    def scores(role,i,raw,sh):
        if role=='calibration':
            raw = p.read_normal_record(cal[i])
        if not np.array_equal(raw['slots'],sh['slots']):
            raise ValueError('Geometry transfer point mapping changed')
        neighbors = other_neighbors(raw['xyzi'][:,:3],32)
        sample,obs,native,measurements = None,None,None,None
        if any(not isinstance(m,NativeRules) for m in models.values()):
            sample = p.to_device(p.voxelize(raw['xyzi']),'cuda')
            sample['_spatial_neighbors'] = neighbors
            provider = next((m for m in models.values() if hasattr(m,'geometry_transfer') and not isinstance(m,NativeRules)),None)
            if provider:
                obs = geometry_observation(provider,sample)
        if host:
            native = p.adapted_observations(host,raw['xyzi'],raw['slots'])
            if role=='dev' and not np.array_equal(native.logits.argmax(1).cpu(),sh['semantic']):
                raise ValueError('Native observation class differs from the fixed host')
            measurements = native_measurements(native,np.arange(len(native.ids)))
        shared_context = None
        if host and sum(len(members) for _,members in groups)>1:
            # These neighborhoods depend only on raw XYZ and frozen native logits.
            design = neighbor_design(dict(xyzi=measurements[2]),dict(semantic_full=-native.logits),
                                     np.arange(len(native.ids)))
            shared_context = torch.as_tensor(design,device=native.logits.device,dtype=native.logits.dtype)
        output = {}
        for owner,members in groups:
            model = models[owner]
            batch,encoded = model.encode_measurements(native,measurements,neighbors)
            batch['_semantic_context'] = shared_context
            retrieved = model.retrieve(encoded)
            for name in members:
                evidence = {} if donor and name==primary else None
                pred = models[name].score_encoded(batch,encoded,retrieved=retrieved,evidence=evidence)
                if evidence is not None:
                    primary_evidence = evidence
                output[name] = pred['score'].cpu().numpy()
                if (role=='dev' and i in (0,96,191)) or (shared_context is not None and role=='calibration' and i==CAL_FRAMES[0]):
                    single = models[name].predict(native)
                    if not torch.equal(single['score'],pred['score']) or not torch.equal(single['semantic'],native.logits.argmax(1)):
                        raise ValueError('Shared native computations changed live inference')
        for name,model in models.items():
            if isinstance(model,NativeRules):
                continue
            if hasattr(model,'geometry_transfer'):
                pred = model.score_encoded(sample,transfer_features(model,obs))
            else:
                pred = model.predict(sample)
            if role=='dev' and not np.array_equal(pred['semantic'].cpu(),sh['semantic']):
                raise ValueError('Geometry transfer changed native semantics')
            output[name] = pred['score'].cpu().numpy()
        if donor:
            x,patch,points = measurements
            cls = native.logits.argmax(1)
            bands = ConditionalReferences.range_band(patch[:,0,-1]*50)
            perm = paired_context_permutation(torch.zeros_like(cls),cls,bands)
            altered,local = x.clone(),patch.clone()
            altered[:,-8:] = x[perm,-8:]
            # Keep the center and metric query location. Exchange only observed
            # neighbors and the two surrounding physical summaries in the same stratum.
            local[:,1:,:4] = patch[perm,1:,:4]
            pred = models[primary].predict_measurements(native,(altered,local,points),neighbors)
            output[primary+'-donor'] = pred['score'].cpu().numpy()
            # Intervene on one inherited measurement at a time. All local
            # interactions are aggregated before exchanging independent marginals.
            with checked_reference(runs/'r2-observations',role,i,sh) as rich:
                old_x = torch.as_tensor(reference_inputs(rich),device='cuda')
                old_ids = torch.as_tensor(rich['ids'].astype(np.int64),device='cuda')
            old_z = torch.as_tensor(integration_observations(sh,scales)[:,:4].astype(np.float32),device='cuda')
            old_local = torch.cat([control(v,j,e) for v,j,e in zip(old_x.split(4096),old_ids.split(4096),
                                                                    old_z.split(4096))]).double().cpu().numpy()
            output['r3-206'] = old_local
            near,dist = neighbors
            classes = cls.cpu().numpy()
            valid = (dist[:,:8]<=1.) & (classes[near[:,:8]]==classes[:,None])
            support = np.where(valid,near[:,:8],-1)
            ea,eg = [(primary_evidence[k]*models[primary].support_gain[j]+models[primary].support_offset[j]).cpu().numpy()
                     for j,k in enumerate(('A','G'))]
            spatial = primary_evidence['spatial'].cpu().numpy()
            output['inherit-A'] = sh['A']+eg+spatial
            output['inherit-G'] = ea+sh['G']+spatial
            output['inherit-local'] = ea+eg+spatial_median(old_local,support)
            if role=='dev':
                new = primary_evidence['reference_ids'].cpu().numpy()
                old = old_ids.cpu().numpy()
                shared = (new[:,:,None]==old[:,None,:]).any(2).sum(1)
                for label,key in enumerate(('normal','outlier')):
                    mask = raw['targets']==label
                    identity[key]['points'] += int(mask.sum())
                    identity[key]['same_first'] += int((new[mask,0]==old[mask,0]).sum())
                    identity[key]['shared_identities'] += int(shared[mask].sum())
        if role=='dev' and i%32==0:
            print('Geometry transfer development',i,round(time.perf_counter()-start),flush=True)
        return output
    confirm_ec(runs/'anchor-192',runs/'normal-192',destination,contributions=scores,
        meta=dict(mode='interface',primary=primary,fits=list(models),class_alarms=True,joint_identity=identity if donor else None,strict_comparators=names,
                  operating_comparators=names),start=start,component='interface',names=names,pointwise=tuple(models))


@torch.inference_mode()
def rule_targets(destination):
    """Spatial R3 normal targets in the original fixed fitting and probe slots."""
    import time
    start = time.perf_counter()
    runs = p.ROOT/'assets/runs'
    reference = runs/'r3-matching-206'
    if destination.exists():
        raise FileExistsError(destination)
    model = load_reference_model(reference,None,p.ROOT/'model.pt')
    checkpoint = p.digest(p.ROOT/'model.pt')
    records = p.stu_normal_split()[0].records[:350]
    targets, slots, alternate = [],[],[]
    for i,record in enumerate(records):
        raw = p.read_normal_record(record)
        with np.load(runs/'normal-192'/f'fit-{i:04}.npz') as sh:
            rows = assignment_rows('fit',i,record,raw,sh,checkpoint,p.producer_source())
            slots.append(sh['slots'])
        sample = p.to_device(p.voxelize(raw['xyzi']),'cuda')
        views = []
        handle = model.appearance.embedding.register_forward_hook(
            lambda module,args,out: views.append(out[rows].cpu().numpy()))
        try:
            targets.append(model.predict(sample)['score'][rows].cpu().numpy())
        finally:
            handle.remove()
        if len(views)!=2:
            raise ValueError('Expected the two deployed host embeddings')
        with checked_reference(runs/'r2-observations','fit',i,dict(checkpoint=np.asarray(checkpoint),
                scan_sha256=np.asarray(record['scan_sha256']),slots=slots[-1])) as rich:
            if not np.allclose(unit_numpy(views[0]),rich['center'][:,:48],rtol=2e-6,atol=1e-7):
                raise ValueError('First native view differs from the retained representation')
        alternate.append(views[1])
        if i%50==0:
            print('Normal R3 targets',i,round(time.perf_counter()-start),flush=True)
    publish_shard(destination,dict(target=np.stack(targets),slots=np.stack(slots),alternate=np.stack(alternate),source=p.producer_source(),
        scans=[r['scan_sha256'] for r in records],checkpoint=checkpoint,core=p.digest(reference/'core.pt'),
        seconds=time.perf_counter()-start))


def rule_joint(parent,targets,destination,scope,epochs,seed):
    """Learn on complete scan graphs with losses only on the declared normal queries."""
    import time
    start = time.perf_counter()
    if destination.exists() or epochs<1:
        raise ValueError('Expected a fresh joint fit and positive exposure')
    runs = p.ROOT/'assets/runs'
    records = p.stu_normal_split()[0].records[:350]
    with np.load(targets) as data:
        if (not np.array_equal(data['scans'],[r['scan_sha256'] for r in records])
                or data['source']!=p.producer_source() or data['checkpoint']!=p.digest(p.ROOT/'model.pt')
                or data['core']!=p.digest(runs/'r3-matching-206/core.pt')):
            raise ValueError('R3 normal target provenance changed')
        teacher,slots = data['target'],data['slots']
    ck = parent/'model.pt'
    saved = torch.load(ck,map_location='cpu',weights_only=True)
    config = {k:v for k,v in saved.items() if k!='model'}
    del saved
    model = load_rules(ck)
    p.seed_all(seed)
    host = interface_host('lite') if isinstance(model,NativeRules) else None
    # Keep the native task and its point mapping immutable. Slow steps upstream
    # protect absolute support. Separate gains can adapt the units of each modality.
    groups = [[],[],[]]
    for name,value in model.named_parameters():
        root = name.split('.')[0]
        if root in ('support_gain','support_offset','neighborhood','appearance_log_weight','calibration_log_scale','calibration_shift'):
            group = 2
        elif root in ('template_context','conditional','neighbor_weight','neighbor_bias'):
            group = 1
        else:
            group = 0
        if scope=='readout' and group!=2:
            value.requires_grad_(False)
        if value.requires_grad:
            groups[group].append(value)
    optimizer = torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,(3e-6,1e-4,3e-4)) if g],
                                  weight_decay=0.)
    def batch(i):
        raw = p.read_normal_record(records[i])
        with np.load(runs/'normal-192'/f'fit-{i:04}.npz') as sh:
            rows = assignment_rows('fit',i,records[i],raw,sh,p.paper_config()['model_sha256'],p.producer_source())
            if not np.array_equal(sh['slots'],slots[i]):
                raise ValueError('Normal teacher and learner slots changed')
            a0,g0 = (torch.as_tensor(sh[k],device='cuda') for k in ('A','G'))
        data = (p.adapted_observations(host,raw['xyzi'],raw['slots']) if host else
                p.to_device(p.voxelize(raw['xyzi']),'cuda'))
        evidence = {}
        pred = model.predict(data,evidence=evidence)['score'][rows]
        residual = pred-torch.as_tensor(teacher[i],device='cuda')
        a = model.support_gain[0]*evidence['A'][rows]+model.support_offset[0]
        g = model.support_gain[1]*evidence['G'][rows]+model.support_offset[1]
        return torch.stack((residual.square().mean(),(a-a0).square().mean(),(g-g0).square().mean()))
    before = {n:v.detach().cpu().clone() for n,v in model.named_parameters() if v.requires_grad}
    fit = np.asarray([i for i in range(350) if i%10!=9])
    probe = np.arange(9,350,10)
    @torch.no_grad()
    def diagnostic():
        return torch.stack([batch(int(i)) for i in probe]).mean(0).cpu().tolist()
    history = [diagnostic()]
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(epochs):
        observed = []
        for step,i in enumerate(rng.permutation(fit)):
            losses = batch(int(i))
            loss = losses[0]+.5*(losses[1]+losses[2])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([v for g in groups for v in g],2.,error_if_nonfinite=True)
            optimizer.step()
            observed.append(losses.detach().cpu())
            if step%50==0:
                print('Joint update',step,losses.detach().tolist(),'gradient',float(grad),'seconds',
                      round(time.perf_counter()-start),flush=True)
        trace.append(torch.stack(observed).mean(0).tolist())
        history.append(diagnostic())
    delta = {}
    for n,v in model.named_parameters():
        if n in before:
            root = n.split('.')[0]
            delta[root] = delta.get(root,0.)+float((v.detach().cpu()-before[n]).double().square().sum())
    destination.mkdir(parents=True)
    torch.save(dict(**config,model=model.state_dict()),destination/'model.pt')
    p.write_json(destination/'fit.json',dict(parent=parent.name,scope=scope,seed=seed,epochs=epochs,
        parent_checkpoint=p.digest(ck),steps=int(epochs*len(fit)),batch=4096,fit=len(fit)*4096,probe=len(probe)*4096,
        normal_teacher='r3-matching-206',normal_probe_score_A_G=history,train_score_A_G=trace,
        changes={k:math.sqrt(v) for k,v in delta.items()},peak_gpu=torch.cuda.max_memory_allocated(),
        seconds=time.perf_counter()-start))


class NativeRules(RuleTemplates):
    """Independent enhancement over point-aligned native features, logits and raw returns."""
    def __init__(self,width,physical,view):
        nn.Module.__init__(self)
        self.native_width,self.use_physical,self.view = width,physical,view
        self.detail = mlp(7,32,32)
        self.embedding = mlp(width+32,96,48)
        self.appearance_adapter = nn.Linear(48,48,bias=False)
        self.geometry_transfer = GeometryTransfer(width)
        if view=='moment':
            self.alternate = network(75,192,49)
            nn.init.zeros_(self.alternate[-1].weight)
            nn.init.zeros_(self.alternate[-1].bias)
            self.register_buffer('input_mean',torch.zeros(75))
            self.register_buffer('input_scale',torch.ones(75))
        self.appearance_memory = NormalMemory(48,selection='uniform')
        self.geometry_memory = NormalMemory(64,selection='class_range',retrieval='nearest')
        self.joint_memory = MemoryHead(128)
        self.shared_scene = SharedScene()
        self.conditional = ConditionalReferences(512)
        self.template_context = TemplateContext(self.joint_memory,physical)
        self.neighbor_weight = nn.Parameter(torch.empty(40,112))
        self.neighbor_bias = nn.Parameter(torch.empty(112))
        for name,shape in [('view_affine',(2,)),('range_centers',(4,)),('range_scales',(4,)),
                           ('score_quantiles',(4,4)),('neighbor_quantiles',(4,))]:
            self.register_buffer(name,torch.empty(shape,dtype=torch.float64))
        self.neighborhood = nn.ModuleList(OrderedNeighborhood() for _ in range(3))
        self.calibration_shift = nn.Parameter(torch.zeros(6,dtype=torch.float64))
        self.calibration_log_scale = nn.Parameter(torch.zeros(6,dtype=torch.float64))
        self.appearance_log_weight = nn.Parameter(torch.zeros(2,dtype=torch.float64))
        self.support_gain = nn.Parameter(torch.ones(6,dtype=torch.float64))
        self.support_offset = nn.Parameter(torch.zeros(6,dtype=torch.float64))
        for memory,fields in [(self.appearance_memory,('bank','metric')),(self.geometry_memory,('bank','metric')),
                              (self.joint_memory,('bank','transform'))]:
            for name in fields:
                setattr(memory,name,nn.Parameter(getattr(memory,name)))

    def other_view(self,a,logits,physical):
        if self.view=='single':
            return a,None
        unit = F.normalize(a,dim=1)
        x = torch.cat((unit,logits,physical),1)
        correction = self.alternate(((x-self.input_mean)/self.input_scale).clamp(-16,16))
        # The squared RMS radius can include positive conditional view variance.
        return F.normalize(unit+correction[:,:48],dim=1),correction[:,48].clamp_min(0)

    def predict(self,observations,*,evidence=None):
        inputs = native_measurements(observations,np.arange(len(observations.ids)))
        return self.predict_measurements(observations,inputs,evidence=evidence)

    def encode_measurements(self,obs,inputs,neighbors=None):
        if obs.features.shape[1]!=self.native_width or obs.logits.shape[1]!=19:
            raise ValueError('Native features or vocabulary differ from this fitted semantic adapter')
        x,patch,points = inputs
        values = [native_components(self,u,v) for u,v in zip(x.split(8192),patch.split(8192))]
        a,b,g,s = (torch.cat([r[j] for r in values]) for j in range(4))
        enc = dict(appearance=a,alternate_appearance=b,geometry=g,estimated_support=s.clamp(0,1),
                   semantic=-obs.logits,semantic_full=-obs.logits,physical=x[:,-8:])
        if self.view=='moment':
            enc['view_variance'] = torch.cat([r[4] for r in values])
        sample = dict(xyzi=points)
        if neighbors is not None:
            sample['_spatial_neighbors'] = neighbors
        return sample,enc

    def predict_measurements(self,obs,inputs,neighbors=None,*,evidence=None):
        sample,enc = self.encode_measurements(obs,inputs,neighbors)
        pred = self.score_encoded(sample,enc,evidence=evidence)
        pred['slots'] = obs.ids
        return pred


def native_detail(point,xyz):
    xyz = xyz.astype(np.float64)
    offset = ((xyz-(np.floor(xyz/GRID_SIZE)+.5)*GRID_SIZE)/GRID_SIZE).astype(np.float32)
    return torch.cat((point[:,:3]/50,point[:,3:],torch.as_tensor(offset,device=point.device)),1)


def native_measurements(obs,rows,context=False):
    """Raw and native measurements before learned projections, in the requested point order."""
    intensity = np.zeros(len(obs.ids),np.float32) if obs.intensity is None else obs.intensity
    xyzi = np.column_stack((obs.xyz,intensity))
    device = obs.features.device
    points = torch.as_tensor(xyzi,device=device)
    detail = native_detail(points[rows],obs.xyz[rows])
    physical = rule_physical(points,rows)
    patch = torch.as_tensor(raw_patch(xyzi,rows),device=device)
    columns = [obs.features[rows],detail,obs.logits[rows],physical]
    if context:
        surroundings = neighbor_design(dict(xyzi=points),dict(semantic_full=-obs.logits),rows)
        columns.append(torch.as_tensor(surroundings,dtype=detail.dtype,device=device))
    return torch.cat(columns,1),patch,points


def native_components(model,x,patch):
    width = model.native_width
    detail = model.detail(x[:,width:width+7])
    a = model.embedding(torch.cat((x[:,:width],detail),1))
    logits = x[:,width+7:width+26]
    physical = x[:,width+26:width+34]
    b,v = model.other_view(a,logits,physical)
    g,s = model.geometry_transfer(torch.cat((x[:,:width],physical),1),patch)
    return a+model.appearance_adapter(a),b+model.appearance_adapter(b),g,s,v


def cached_native_measurements(i,raw,rows,record):
    """Read only native predictions, raw measurements and target-excluding semantic context."""
    import hashlib,inspect
    runs = p.ROOT/'assets/runs'
    name = f'fit-{i:04}.npz'
    norm,rich_path = runs/'normal-192'/name,runs/'r2-observations'/name
    source = hashlib.sha256(''.join(inspect.getsource(v) for v in
        (lite_interface,complementary_view,raw_patch,other_neighbors,SqueezeHost,interface_cache)).encode()).hexdigest()
    with np.load(norm) as sh,checked_reference(runs/'r2-observations','fit',i,sh) as rich, \
            np.load(runs/'r4-interface'/name) as interface,np.load(runs/'strong-inputs'/name) as native:
        ids = raw['slots'][rows]
        if (any(not np.array_equal(s['slots'],ids) for s in (sh,interface,native))
            or any(s['scan']!=record['scan_sha256'] for s in (rich,interface,native))
            or native['source']!=strong_source() or interface['source']!=source
            or native['host']!=p.adapted_host_digest() or interface['checkpoint']!=native['host']
            or rich['checkpoint']!=native['host'] or interface['rich']!=p.digest(rich_path)
            or interface['normal']!=p.digest(norm)):
            raise ValueError('Cached native observations differ in host, scan, source or sampled slots')
        observed = raw['xyzi'][rows]
        detail = native_detail(torch.as_tensor(observed,device='cuda'),observed[:,:3]).cpu().numpy()
        x = np.column_stack((interface['lite'],detail,native['semantic'][:,:19],rich['physical'],rich['context']))
        return torch.from_numpy(x.astype(np.float32,copy=False)),torch.from_numpy(interface['patch'])


def native_learning(parent,destination,anchored,steps,seed,control=None,cached=False):
    """Normal-only learning on native observations and known classes without a SERVE teacher."""
    import time
    start = time.perf_counter()
    if destination.exists() or (control and (control.exists() or control==destination)):
        raise FileExistsError(destination)
    model = load_rules(parent/'model.pt')
    if not isinstance(model,NativeRules):
        raise ValueError('Expected an independent native enhancement')
    host = interface_host('lite')
    p.seed_all(seed)
    rows,probe = [],[]
    for i,record in enumerate(p.stu_normal_split()[0].records[:350]):
        raw = p.read_normal_record(record)
        selected = np.sort(np.random.default_rng([SEED,i]).choice(np.flatnonzero(raw['normal']),4096,replace=False))
        if cached:
            x,patch = cached_native_measurements(i,raw,selected,record)
        if not cached or i in (0,179,349):
            with torch.no_grad():
                obs = p.adapted_observations(host,raw['xyzi'],raw['slots'])
                actual,actual_patch,_ = native_measurements(obs,selected,context=True)
            if cached and not (torch.equal(x,actual.cpu()) and torch.equal(patch,actual_patch.cpu())):
                raise ValueError(f'Cached native coordinates differ from the live host at {i}')
            x,patch = actual,actual_patch
        allowed = raw['allowed'][selected]
        if np.any(allowed.sum(1)>1):
            raise ValueError('Expected singleton supervision or a normal point of unknown fine class')
        labels = np.where(allowed.any(1),allowed.argmax(1),-1)
        (probe if i%10==9 else rows).append((x.cpu(),patch.cpu(),torch.from_numpy(labels)))
    def pack(data):
        return [torch.cat(v).cuda() for v in zip(*data)]
    x,patch,y = pack(rows)
    h,hp,hy = pack(probe)
    del rows,probe,host
    data_seconds = time.perf_counter()-start
    fits = [(destination,anchored)] if control is None else [(destination,anchored),(control,not anchored)]
    for fit_path,use_anchor in fits:
        train_native_objective(parent,fit_path,use_anchor,steps,seed,(x,patch,y),(h,hp,hy),data_seconds,cached)


def train_native_objective(parent,destination,anchored,steps,seed,fit,probe,data_seconds,cached):
    import time
    start = time.perf_counter()
    x,patch,y = fit
    h,hp,hy = probe
    model = load_rules(parent/'model.pt')
    p.seed_all(seed)
    memories = (model.appearance_memory,model.geometry_memory)
    membership = [F.one_hot(m.classes,19).double() for m in memories]
    scales = [(q[2]-q[0]).float() for q in model.score_quantiles]
    def losses(x,patch,y):
        a,b,g,shape,v = native_components(model,x,patch)
        raw_a,raw_g = a,g
        ua,ub,ug = (F.normalize(z.double(),dim=1) for z in (a,b,g))
        classification,absolute = [],[]
        radii = []
        geometric_support = None
        for j,(q,m,labels) in enumerate(zip(((ua+ub)*.5,ug),memories,membership)):
            metric = m.metric
            d = torch.cdist(q@metric,m.bank)
            if j==0:
                square = (((ua-ub)*.5)@metric).square().sum(1)
                d = (d.square()+square[:,None]+(0 if v is None else v[:,None])).clamp_min(1e-12).sqrt()
            radius = d.topk(4 if j==0 else 1,largest=False).values[:,-1]
            radii.append(radius/scales[j+1])
            if j==1:
                geometric_support = torch.maximum(model.excess(radius,model.score_quantiles[2],0),shape.clamp(0,1))
            counts = labels.sum(0)
            # Equal class prior across the existing occupied references.
            z = -d/scales[j+1] - counts[m.classes].log()
            prob = z.softmax(1)@labels
            valid = (y>=0)&(counts[y.clamp_min(0)]>0)
            correct = prob.gather(1,y.clamp_min(0)[:,None]).flatten()
            classification.append((-correct.clamp_min(1e-12).log()*valid).sum()/valid.sum().clamp_min(1))
            absolute.append(radius.mean()/scales[j+1])
        memory = model.joint_memory
        query = ((model.joint_features(raw_a,raw_g).double()-memory.center)/memory.scale)@memory.transform
        d = torch.cdist(query,memory.bank)
        joint,ids = d.topk(4,largest=False)
        radii.append(joint[:,0]/scales[3])
        width = model.native_width
        context = x[:,width+34:]
        physical = x[:,width+26:width+34]
        ranges = patch[:,0,-1]*50
        center = torch.cat((F.normalize(raw_a,dim=1),F.normalize(raw_g,dim=1)),1)
        if hasattr(model,'shortlist'):
            inputs = torch.cat((context,physical,ranges[:,None],torch.log1p(joint).float()),1)
            ranking = model.shortlist.verifier.normal_rank_logits(inputs,ids)
            ce = -F.log_softmax(ranking,1)[:,0]
            error = model.neighbor_residual(context,center)
            q,e = model.score_quantiles[3],model.neighbor_quantiles
            d = (joint[:,0]-q[3])/(q[2]-q[0])
            z = torch.stack((torch.zeros_like(d),torch.zeros_like(d),d,(error-e[3])/(e[2]-e[0])),1).float()
            local = model.shortlist(inputs,ids,z)
        else:
            error,surprise,ce = contextual_terms(model,context,physical,ranges,ids,center)
            local = (model.excess(joint[:,0],model.score_quantiles[3],2)
                     +model.excess(error,model.neighbor_quantiles,3).double()
                     +model.excess(surprise,model.conditional.quantiles,4))
        # Normal target prediction constrains joint keys through absolute distance
        # and constrains selection through the observed four-identity event.
        objective = sum(classification)+.02*(sum(absolute)+radii[-1].mean())+error.mean()+.1*ce.mean()
        return objective,torch.stack([*radii,geometric_support,local],1)
    reference = None
    if anchored:
        with torch.no_grad():
            reference = torch.cat([losses(x[z],patch[z],y[z])[1] for z in torch.arange(len(x),device='cuda').split(1024)])
    @torch.no_grad()
    def diagnose():
        values = [losses(h[z],hp[z],hy[z]) for z in torch.arange(len(h),device='cuda').split(1024)]
        return dict(objective=float(torch.stack([v[0] for v in values]).mean()),
                    mean_normal_coordinates=torch.cat([v[1] for v in values]).mean(0).tolist())
    initial = {k:v.detach().cpu().clone() for k,v in model.named_parameters() if v.requires_grad}
    history = [diagnose()]
    prep = time.perf_counter()-start
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(len(x),(512,),generator=rng,device='cuda')
        loss,radii = losses(x[idx],patch[idx],y[idx])
        if anchored:
            loss = loss+F.mse_loss(radii,reference[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
        optimizer.step()
        if step+1 in (steps//2,steps):
            history.append(diagnose())
    destination.mkdir(parents=True)
    config = torch.load(parent/'model.pt',map_location='cpu',weights_only=True)
    config['model'] = model.state_dict()
    torch.save(config,destination/'model.pt')
    changes = {}
    for name,value in model.named_parameters():
        if name in initial:
            root = name.split('.')[0]
            changes[root] = changes.get(root,0.)+float((value.detach().cpu()-initial[name]).double().square().sum())

    p.write_json(destination/'fit.json',dict(parent=parent.name,parent_checkpoint=p.digest(parent/'model.pt'),seed=seed,steps=steps,batch=512,
        normal_fit=len(x),normal_probe=len(h),anchor_normal_support=anchored,normal_learning=history,
        coordinates=["appearance_radius_iqr","geometry_radius_iqr","joint_radius_iqr","G","local_interaction"],
        fit_class_counts=torch.bincount(y[y>=0],minlength=19).tolist(),
        changes={k:math.sqrt(v) for k,v in changes.items()},occupied_classes=[torch.where(k.sum(0)>0)[0].tolist() for k in membership],
        cached_native_observations=cached,shared_data_seconds=data_seconds,preparation_seconds=prep,seconds=time.perf_counter()-start))




def native_fit(parent,targets,destination,view,steps,seed):
    import time
    start = time.perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    runs = p.ROOT/'assets/runs'
    original = load_rules(parent/'model.pt')
    width = original.geometry_transfer.location.numel()-8
    p.seed_all(seed)
    model = NativeRules(width,original.template_context.use_physical,view).cuda()
    inherited = original.state_dict()
    for prefix in ('detail','embedding'):
        inherited.update({prefix+'.'+k:v for k,v in getattr(original.appearance,prefix).state_dict().items()})
    required = model.state_dict().keys()
    common = {k:v for k,v in inherited.items() if k in required}
    missing,_ = model.load_state_dict(common,strict=False)
    if any(not k.startswith(('alternate.','input_mean','input_scale')) for k in missing):
        raise ValueError(f'Incomplete native enhancement initialization: {missing}')
    del original,inherited,common
    history = []
    prep = time.perf_counter()-start
    if view=='moment':
        with np.load(targets) as t:
            if t['source']!=p.producer_source() or t['checkpoint']!=p.adapted_host_digest():
                raise ValueError('Unverified view targets')
            alternates,slots,scans = t['alternate'],t['slots'],t['scans']
        train,probe = [],[]
        for i in range(350):
            name = f'fit-{i:04}.npz'
            with np.load(runs/'normal-192'/name) as sh,checked_reference(runs/'r2-observations','fit',i,sh) as rich,np.load(runs/'strong-inputs'/name) as native:
                if (scans[i]!=sh['scan_sha256'] or native['scan']!=scans[i] or native['source']!=strong_source()
                    or native['host']!=p.adapted_host_digest() or not np.array_equal(native['slots'],slots[i])
                    or not np.array_equal(sh['slots'],slots[i])):
                    raise ValueError('Changed native transfer query identities')
                x = np.column_stack((rich['center'][:,:48],native['semantic'][:,:19],rich['physical'])).astype(np.float32)
                (probe if i%10==9 else train).append((x,alternates[i]))
        def pack(data):
            return [torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*data)]
        x,y = pack(train)
        h,t = pack(probe)
        del train,probe,alternates
        model.input_mean.copy_(x.mean(0))
        model.input_scale.copy_(x.std(0).clamp_min(1e-5))
        metric = model.appearance_memory.metric.detach().float()
        bank = model.appearance_memory.bank.detach().float()
        q = model.score_quantiles[1].float()
        def radius(a,b,variance):
            mid = ((a+b)*.5)@metric
            diff = ((a-b)*.5)@metric
            r = torch.cdist(mid,bank).topk(4,largest=False).values[:,3]
            return (r.square()+diff.square().sum(1)+variance).sqrt()
        def losses(x,y):
            a = x[:,:48]
            b = F.normalize(y,dim=1)
            pred,v = model.other_view(a,x[:,48:67],x[:,67:])
            err = ((pred-b)@metric).square().mean(1)
            observed = radius(a,b,0)
            discrepancy = (radius(a,pred,v)-observed)/(q[2]-q[0])
            return torch.stack((err,discrepancy.square()),1)
        @torch.no_grad()
        def diagnostic():
            return (torch.stack([losses(a,b).double().sum(0) for a,b in zip(h.split(1024),t.split(1024))]).sum(0)/len(h)).tolist()
        history.append(diagnostic())
        prep = time.perf_counter()-start
        opt = torch.optim.AdamW(model.alternate.parameters(),lr=.0004,weight_decay=.0001)
        rng = torch.Generator(device='cuda').manual_seed(seed)
        for step in range(steps):
            idx = torch.randint(len(x),(512,),generator=rng,device='cuda')
            loss = losses(x[idx],y[idx]).mean(0).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step+1 in (steps//2,steps):
                history.append(diagnostic())
    destination.mkdir(parents=True)
    torch.save(dict(native_width=width,use_physical=model.use_physical,view=view,model=model.state_dict()),destination/'model.pt')
    p.write_json(destination/'fit.json',dict(parent=parent.name,parent_checkpoint=p.digest(parent/'model.pt'),
        view=view,seed=seed,steps=steps if view=='moment' else 0,batch=512,probe_view_metric_and_radius=history,
        preparation_seconds=prep,seconds=time.perf_counter()-start))


def shortlist_local(model,enc,context,ranges,ids,joint,error,physical):
    """Verify the four current joint templates with separate appearance and physical queries."""
    memory = model.joint_memory
    features = model.joint_features(enc['appearance'],enc['geometry']).double().cpu()
    query = ((features-memory.center.cpu())/memory.scale.cpu())@memory.transform.cpu()
    distances = torch.cat([(x[:,None]-memory.bank.cpu()[j.cpu()]).norm(dim=2)
                           for x,j in zip(query.split(4096),ids.split(4096))]).to(context.device)
    x = torch.cat((context,physical,ranges[:,None],torch.log1p(distances).float()),1)
    q = model.score_quantiles[3]
    e = model.neighbor_quantiles
    d = (joint-q[3])/(q[2]-q[0])
    residual = (error-e[3])/(e[2]-e[0])
    z = torch.stack((torch.zeros_like(d),torch.zeros_like(d),d,residual),1).float()
    return torch.cat([model.shortlist(a,j,c) for a,j,c in zip(x.split(4096),ids.split(4096),z.split(4096))]).double()


def install_shortlist(model,core):
    for name in ('fine_support','conditional','template_context'):
        if hasattr(model,name):
            delattr(model,name)
    model.shortlist = core


def shortlist_init(parent,reference,destination):
    import time
    start = time.perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    if parent.name=='additive':
        model,config = load_rules(),{}
    else:
        ck = parent/'model.pt'
        metadata = torch.load(ck,map_location='cpu',weights_only=True)
        config = {k:v for k,v in metadata.items() if k!='model'}
        del metadata
        model = load_rules(ck)
    core,definition = restore_reference(reference)
    if not isinstance(core,JointVerifier) or not isinstance(core.verifier,TemplateVerifier):
        raise ValueError('Expected an R3 template initializer')
    install_shortlist(model,core)
    # R3 was fitted with the inherited affine E measurement on both modalities.
    state = torch.load(p.ROOT/'model.pt',map_location='cpu',weights_only=True)
    with torch.no_grad():
        for name in ('neighbor_weight','neighbor_bias'):
            getattr(model,name).copy_(state[name])
    config['shortlist'] = {k:v for k,v in definition.items() if k!='state'}
    destination.mkdir(parents=True)
    torch.save(dict(**config,model=model.state_dict()),destination/'model.pt')
    p.write_json(destination/'fit.json',dict(parent=parent.name,initialization=reference.name,
        core_sha256=p.digest(reference/'core.pt'),seconds=time.perf_counter()-start))


@torch.inference_mode()
def rule_cost(paths,destination):
    """Independent single-scan deployment, slot alignment and warm costs on normal probe scans."""
    import subprocess,sys,tempfile,time
    models = {path.name:load_rules(path/'model.pt') for path in paths}
    host = interface_host('lite') if any(isinstance(m,NativeRules) for m in models.values()) else None
    records = p.stu_normal_split()[0].records
    results = {name:dict(parameters=sum(v.numel() for v in m.parameters()),state_bytes=sum(
        t.numel()*t.element_size() for t in m.state_dict().values()),scans=[]) for name,m in models.items()}
    for i in (9,179,349):
        raw = p.read_normal_record(records[i])
        sample = p.to_device(p.voxelize(raw['xyzi']),'cuda')
        obs = p.adapted_observations(host,raw['xyzi'],raw['slots']) if host else None
        for path in paths:
            model = models[path.name]
            native = isinstance(model,NativeRules)
            data = obs if native else sample
            pred = model.predict(data)
            if native and (not torch.equal(pred['logits'],obs.logits) or not np.array_equal(pred['slots'],obs.ids)):
                raise ValueError('Native semantic or point mapping changed')
            if 'shortlist' in model._modules and path.name.startswith('r3-init-'):
                parent = load_reference_model(p.ROOT/'assets/runs'/('r3-matching-'+path.name.split('-')[-1]),
                                              None,p.ROOT/'model.pt')
                expected = parent.predict(sample)
                if not torch.equal(pred['semantic'],expected['semantic']) or not torch.allclose(
                        pred['score'],expected['score'],rtol=2e-6,atol=1e-7):
                    raise ValueError('Inherited R3 scoring changed')
                del parent
            times = []
            for _ in range(2):
                torch.cuda.synchronize()
                start = time.perf_counter()
                if native:
                    observed = p.adapted_observations(host,raw['xyzi'],raw['slots'])
                    torch.cuda.synchronize()
                    host_seconds = time.perf_counter()-start
                    out = model.predict(observed)
                else:
                    host_seconds = None
                    out = model.predict(p.to_device(p.voxelize(raw['xyzi']),'cuda'))
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                if not torch.equal(pred['score'],out['score']):
                    raise ValueError('Repeated deployment score changed')
                times.append(dict(seconds=seconds,host_seconds=host_seconds))
            results[path.name]['scans'].append(dict(index=i,observed=len(pred['score']),repeats=times))
            if i==9:
                with tempfile.TemporaryDirectory() as temp:
                    output = Path(temp)/'score.bin'
                    side = Path(temp)/'native.npz'
                    subprocess.run([sys.executable,str(p.ROOT/'train.py'),'predict',str(p.data_path(records[i]['scan'])),
                        str(output),'--rules',str(path/'model.pt'),'--native-output',str(side)],check=True)
                    with np.load(side) as original:
                        score = np.zeros(raw['slot_count'],np.float32)
                        score[raw['slots']] = pred['score'].cpu().numpy()
                        if (not np.array_equal(score,np.fromfile(output,'<f4')) or not np.array_equal(original['slots'],raw['slots'])
                            or not np.array_equal(original['logits'],pred['logits'].cpu().numpy())):
                            raise ValueError('CLI changed scores or native logits')
                    if native:
                        import shutil
                        isolated = Path(temp)/'source'
                        isolated.mkdir()
                        for source in ('train.py','prepare.py'):
                            shutil.copyfile(p.ROOT/source,isolated/source)
                        (isolated/'vendor').symlink_to(p.ROOT/'vendor',target_is_directory=True)
                        packet = Path(temp)/'observations.npz'
                        np.savez(packet,xyz=obs.xyz,ids=obs.ids,features=obs.features.cpu().numpy(),
                            logits=obs.logits.cpu().numpy(),vocabulary=obs.vocabulary,intensity=obs.intensity,
                            expected=pred['score'].cpu().numpy())
                        # This source tree has no bootstrap checkpoint, dataset,
                        # teacher, historical normal bank or separate host model.
                        script = """import sys,numpy as np,torch,train
with torch.inference_mode(),np.load(sys.argv[2]) as sh,train.threadpool_limits(limits=train.p.THREADS):
    model=train.load_rules(sys.argv[1])
    obs=train.p.PointObservations(sh['xyz'],sh['ids'],torch.from_numpy(sh['features']).cuda(),
        torch.from_numpy(sh['logits']).cuda(),tuple(sh['vocabulary']),sh['intensity'])
    out=model.predict(obs)
    if not np.array_equal(out['score'].cpu(),sh['expected']) or not np.array_equal(out['slots'],obs.ids):
        raise ValueError('Isolated native enhancement differs')
"""
                        subprocess.run([sys.executable,'-c',script,str((path/'model.pt').resolve()),str(packet)],
                                       cwd=isolated,check=True)
                        results[path.name]['standalone_points'] = len(obs.ids)
                results[path.name]['cli_slots'] = raw['slot_count']
    p.write_json(destination,results)


def load_scoring_model(checkpoint, verification, core_path=None):
    if verification == 'rules':
        return load_rules(parent=checkpoint)
    if core_path is not None:
        p.seed_all(p.SEED)
        torch.set_num_threads(p.THREADS)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        model=LearnedModel().cuda().eval()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        model.r1=load_evidence_core(core_path)
        return model
    if verification=='original':
        return load_model(checkpoint)
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AdditiveModel().cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model.include_shape = verification=='additive'
    if not model.include_shape:
        del model.fine_support
    return model


def assignment_membership(memory,joint,spacing):
    query = ((joint.double()-memory.center)/memory.scale) @ memory.transform
    weights = torch.empty((len(query), memory.capacity), device='cuda', dtype=torch.float64)
    ids = torch.empty((len(query), 4), device='cuda', dtype=torch.long)
    for start in range(0, len(query), 4096):
        sl = slice(start,start+4096)
        # FP64 squared Euclidean distances in the frozen whitened coordinates.
        distance = torch.cdist(query[sl], memory.bank).square()
        nearest, order = distance.topk(4, largest=False)
        ids[sl] = order
        membership = (1-(distance-nearest[:,:1])/spacing).clamp_min_(0)
        weights[sl] = membership/membership.sum(1,keepdim=True)
    return ids,weights


@torch.no_grad()
def assignment_observations(model, raw, rows, shard, spacing, check):
    sample = p.to_device(p.voxelize(raw['xyzi']), 'cuda')
    encoded = model.encode(sample)
    idx = torch.as_tensor(rows, device='cuda')
    joint = model.joint_features(encoded['appearance'][idx], encoded['geometry'][idx])
    memory = model.joint_memory
    context = torch.as_tensor(neighbor_design(sample, encoded, rows), device='cuda', dtype=torch.float32)
    ranges = torch.linalg.vector_norm(sample['xyzi'][idx,:3], dim=1)
    classes = encoded['semantic_full'][idx].argmin(1)
    if 'semantic' in shard and not np.array_equal(classes.cpu().numpy(), shard['semantic']):
        raise ValueError('Host predictions changed')
    ids,weights = assignment_membership(memory,joint,spacing)
    if check:
        query = ((joint[:4096].double()-memory.center)/memory.scale) @ memory.transform
        direct, expected = memory(joint[:4096],references=True)
        if not torch.equal(ids[:4096],expected) or not torch.allclose(
                (query[:4096]-memory.bank[expected[:,0]]).norm(dim=1),direct,rtol=1e-12,atol=1e-12):
            raise ValueError('Frozen metric or identities changed')
    if 'reference_ids' in shard and not np.array_equal(ids.cpu().numpy(),shard['reference_ids']):
        raise ValueError('Retrieved identities differ from anchor')
    return context, ranges, classes, ids, weights


def fit_assignment(context, ranges, ids, membership, train, probe, seed):
    p.seed_all(seed)
    head = ConditionalReferences(512).cuda()
    optimizer = torch.optim.AdamW(head.parameters(),lr=.002)
    bands = head.range_band(ranges)
    for band in range(4):
        counts = torch.ones(512,device='cuda',dtype=torch.float64)
        for idx in train[bands[train]==band].split(4096):
            if membership is None:
                counts += torch.bincount(ids[idx].flatten(),minlength=512)
            else:
                counts += 4*membership[idx].sum(0)  # same total pseudo-count scale
        head.log_prior[band] = (counts/counts.sum()).log()
    def loss(idx):
        logits,_ = head.logits(context[idx],ranges[idx])
        log_prob = logits.log_softmax(1)
        if membership is None:
            return -log_prob.gather(1,ids[idx]).mean()
        return -(membership[idx]*log_prob).sum(1).mean()
    generator = torch.Generator(device='cuda').manual_seed(seed)
    best, stale, history = float('inf'), 0, []
    for epoch in range(32):
        order = train[torch.randperm(len(train),device='cuda',generator=generator)]
        for idx in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss(idx).backward()
            optimizer.step()
        with torch.no_grad():
            value = sum(loss(idx).item()*len(idx) for idx in probe.split(4096))/len(probe)
        history.append(value)
        if not math.isfinite(value):
            raise ValueError('Invalid held-out normal loss')
        if value < best-.001:
            best, stale = value, 0
            state = {k:v.detach().clone() for k,v in head.state_dict().items()}
        else:
            stale += 1
            if stale==4:
                break
    head.load_state_dict(state)
    return head.eval(), history


def assignment_rows(role,i,record,raw,shard,checkpoint,source):
    rows = np.arange(len(raw['slots']))
    if role=='fit':
        valid = np.flatnonzero(raw['normal'])
        rows = np.sort(np.random.default_rng([SEED,i]).choice(valid,4096,replace=False))
    if (not np.array_equal(raw['slots'][rows],shard['slots']) or shard['scan_sha256'].item()!=record['scan_sha256']
            or shard['producer_source'].item()!=source or shard['checkpoint'].item()!=checkpoint):
        raise ValueError('Evidence provenance or rows changed')
    return rows


def assignment_campaign(anchor,normal,destination):
    import time
    start = time.perf_counter()
    fit,cal = p.stu_normal_split()
    manifest = p.screen_population()
    dev = p.Scans(manifest)
    checkpoint = p.digest(p.ROOT/'model.pt')
    source = p.producer_source()
    model = load_scoring_model(p.ROOT/'model.pt','ec')
    bank = model.joint_memory.bank
    spacing = torch.cdist(bank,bank).square().fill_diagonal_(float('inf')).amin(1).quantile(.5)
    destination.mkdir(parents=True,exist_ok=False)
    p.disk_check(800_000_000,destination)
    meta = dict(manifest=manifest['sha256'],spacing=float(spacing),seed=SEED,producer=source)
    def observations(role,i,raw,shard):
        record = {'fit':fit,'calibration':cal,'dev':dev}[role].records[i]
        rows = assignment_rows(role,i,record,raw,shard,checkpoint,source)
        return assignment_observations(model,raw,rows,shard,spacing,i==0)
    size = 350*4096
    weights = torch.empty((size,512),device='cuda',dtype=torch.float64)
    contexts, ranges, ids, classes = [], [], [], []
    for i in range(350):
        with np.load(normal/f'fit-{i:04}.npz') as sh:
            c,r,cls,j,w = observations('fit',i,p.read_normal_record(fit.records[i]),sh)
        weights[i*4096:(i+1)*4096] = w
        contexts.append(c)
        ranges.append(r)
        ids.append(j)
        classes.append(cls)
        if i%50==0:
            print('fit scan',i,round(time.perf_counter()-start,2),flush=True)
    context,ranges,ids,classes = map(torch.cat,(contexts,ranges,ids,classes))
    meta['encode_fit_seconds'] = time.perf_counter()-start
    distribution = weights.sum(0)/size
    entropy = sum(float(torch.special.entr(x).sum()) for x in weights.split(4096))/size
    meta['utilization'] = dict(mean_positive=sum(int((x>0).sum()) for x in weights.split(4096))/size,
        entropy_nats=entropy,soft_mass=distribution.tolist(),hard_counts=torch.bincount(ids.flatten(),minlength=512).tolist(),
        class_queries=torch.bincount(classes,minlength=19).tolist())
    frames = torch.arange(350,device='cuda').repeat_interleave(4096)
    probe = torch.isin(frames,torch.arange(4,350,8,device='cuda'))
    heads = {}
    for name,membership in [('hard',None),('soft',weights)]:
        before = time.perf_counter()
        heads[name],history = fit_assignment(context,ranges,ids,membership,torch.where(~probe)[0],torch.where(probe)[0],SEED)
        meta[name]=dict(probe_loss=history,seconds=time.perf_counter()-before)
        torch.save(heads[name].state_dict(),destination/(name+'.pt'))
        print(name,meta[name],flush=True)
    del weights, membership
    @torch.no_grad()
    def surprises(role,i,raw,shard):
        c,r,cls,j,w = observations(role,i,raw,shard)
        perm = paired_context_permutation(torch.zeros_like(cls),cls,ConditionalReferences.range_band(r))
        output = {k:[] for k in ('hard','soft','shuffled')}
        for idx in torch.arange(len(c),device='cuda').split(4096):
            output['hard'].append(heads['hard'].surprise(c[idx],r[idx],j[idx]).cpu().numpy())
            logits,prior = heads['soft'].logits(c[idx],r[idx])
            for key,rows in [('soft',idx),('shuffled',perm[idx])]:
                # Dot products retain the identity of each reference in the event.
                weight = w[rows]
                a = (weight*prior.double().exp()).sum(1)
                b = (weight*logits.double().softmax(1)).sum(1)
                output[key].append((a.log()-b.log()).cpu().numpy())
        return {k:np.concatenate(v) for k,v in output.items()}
    compare_template_evidence(anchor,normal,destination,cal,surprises,'C',meta,start)


class PairedTemplates:
    """Match the two marginal views of each normal exemplar in their native marginal metrics."""

    def __init__(self, memory, appearance_width, geometry_width):
        widths = (appearance_width, geometry_width)
        self.slices = [slice(0,widths[0]),slice(widths[0],sum(widths))]
        # Recover standardized normal exemplars before the full precision transform.
        centers = torch.linalg.solve_triangular(memory.transform.T,memory.bank.T,upper=True).T
        covariance = torch.cholesky_inverse(memory.transform)
        self.factors = [torch.linalg.cholesky(torch.linalg.inv(covariance[s,s])) for s in self.slices]
        self.mean, self.scale = memory.center, memory.scale
        self.original = tuple(centers[:,s] @ f for s,f in zip(self.slices,self.factors))
        self.counts = {k:np.zeros(len(centers),np.int64) for k in ('paired','appearance','geometry')}
        self.sums = {k:[np.zeros(b.shape) for b in self.original] for k in ('paired','independent')}

    def features(self,model,raw,rows,shard):
        sample = p.to_device(p.voxelize(raw['xyzi']), 'cuda')
        encoded = model.encode(sample)
        idx = torch.as_tensor(rows,device='cuda')
        if 'semantic' in shard and not np.array_equal(encoded['semantic_full'][idx].argmin(1).cpu(),shard['semantic']):
            raise ValueError('Changed host predictions')
        return tuple(((F.normalize(encoded[k][idx],dim=1).double()-self.mean[s])/self.scale[s]) @ f
                     for k,s,f in zip(('appearance','geometry'),self.slices,self.factors))

    @staticmethod
    def distances(x,bank):
        return [torch.cdist(v,b).square() for v,b in zip(x,bank)]

    def update(self,x):
        # One Lloyd update keeps each initialized identity and allows multiple normal modes.
        a,g = self.distances(x,self.original)
        groups = [(a+g).argmin(1),a.argmin(1),g.argmin(1)]
        joint,appearance,geometry = [v.cpu().numpy() for v in groups]
        for key,v in zip(self.counts,(joint,appearance,geometry)):
            self.counts[key] += np.bincount(v,minlength=len(self.counts[key]))
        for i,idx in enumerate((appearance,geometry)):
            values = x[i].cpu().numpy()
            np.add.at(self.sums['paired'][i],joint,values)
            np.add.at(self.sums['independent'][i],idx,values)

    def finalize(self):
        def centers(key,groups):
            result = []
            for old,total,name in zip(self.original,self.sums[key],groups):
                n = self.counts[name][:,None]
                value = np.divide(total,n,out=old.cpu().numpy().copy(),where=n>0)
                result.append(torch.as_tensor(value,device=old.device))
            return result
        self.learned = centers('paired',('paired','paired'))
        self.independent = centers('independent',('appearance','geometry'))

    def score(self,x):
        output = {k:[] for k in ('paired','separate','learned','untied','unguided')}
        for block in zip(*(v.split(4096) for v in x)):
            for bank,joint,ind in ((self.original,'paired','separate'),(self.learned,'learned','untied'),
                                   (self.independent,None,'unguided')):
                a,g = self.distances(block,bank)
                if joint:
                    output[joint].append((a+g).amin(1).cpu().numpy())
                output[ind].append((a.amin(1)+g.amin(1)).cpu().numpy())
        return {k:np.concatenate(v) for k,v in output.items()}


@torch.inference_mode()
def prototype_campaign(anchor,normal,destination,centers=None):
    import time
    start = time.perf_counter()
    fit,cal = p.stu_normal_split()
    model = load_scoring_model(p.ROOT/'model.pt','ec')
    templates = PairedTemplates(model.joint_memory,model.appearance_memory.dimensions,model.geometry_memory.dimensions)
    destination.mkdir(parents=True,exist_ok=False)
    p.disk_check(1_000_000_000,destination)
    dev = p.Scans(p.screen_population())
    checkpoint,source = p.digest(p.ROOT/'model.pt'),p.producer_source()
    def features(role,i,raw,shard):
        dataset = {'fit':fit,'calibration':cal,'dev':dev}[role]
        rows = assignment_rows(role,i,dataset.records[i],raw,shard,checkpoint,source)
        return templates.features(model,raw,rows,shard),rows
    probe = []
    for i in (range(4,350,8) if centers else range(350)):
        with np.load(normal/f'fit-{i:04}.npz') as sh:
            raw = p.read_normal_record(fit.records[i])
            x,rows = features('fit',i,raw,sh)
            if i%8==4:
                allowed = raw['allowed'][rows]
                fine = np.where(allowed.sum(1)==1,allowed.argmax(1),19)
                probe.append((x,fine))
            else:
                templates.update(x)
        if i%50==0:
            print('prototype fit frame',i,time.perf_counter()-start,flush=True)
    if centers is None:
        templates.finalize()
        centers = destination/'centers.npz'
        np.savez(centers,**{k+str(i):v.cpu().numpy() for k,b in
                 [('paired',templates.learned),('independent',templates.independent)] for i,v in enumerate(b)})
    else:
        with np.load(centers) as saved:
            for key,name in [('paired','learned'),('independent','independent')]:
                bank = [torch.from_numpy(saved[key+str(i)]).to(b.device) for i,b in enumerate(templates.original)]
                if any(v.shape!=b.shape or v.dtype!=b.dtype or not v.isfinite().all() for v,b in zip(bank,templates.original)):
                    raise ValueError('Invalid fitted centers')
                setattr(templates,name,bank)
    losses = [templates.score(x) for x,_ in probe]
    usage = {}
    for name,bank in [('original',templates.original),('learned',templates.learned)]:
        counts = np.zeros((20,len(bank[0])),np.int64)
        for x,fine in probe:
            a,g = templates.distances(x,bank)
            np.add.at(counts,(fine,(a+g).argmin(1).cpu().numpy()),1)
        usage[name] = dict(hits=counts.sum(0).tolist(),queries_per_class=counts.sum(1).tolist(),
                           active_per_class=(counts>0).sum(1).tolist())

    meta = dict(probe_distortion={k:float(np.mean([v[k].mean() for v in losses])) for k in losses[0]},
                probe_usage=usage,probe_frames_improved=sum(v['learned'].mean()<v['paired'].mean() for v in losses).item(),
                centers_sha256=p.digest(centers),fit_or_probe_seconds=time.perf_counter()-start,
                manifest=p.screen_population()['sha256'],seed=SEED)
    del probe
    meta['matching_seconds'] = {}
    meta['encoding_seconds'] = {}
    def measure(role,i,raw,sh):
        before = time.perf_counter()
        x,_ = features(role,i,raw,sh)
        torch.cuda.synchronize()
        split = time.perf_counter()
        scores = templates.score(x)
        meta['encoding_seconds'][role] = meta['encoding_seconds'].get(role,0)+split-before
        meta['matching_seconds'][role] = meta['matching_seconds'].get(role,0)+time.perf_counter()-split
        scores['distance'] = sh['joint_distance']
        return scores
    compare_template_evidence(anchor,normal,destination,cal,measure,'D',meta,start)


@torch.inference_mode()
def guidance_campaign(anchor,normal,destination):
    """Break only the local context-to-reference relationship in the retained C."""
    import time
    start = time.perf_counter()
    _,cal = p.stu_normal_split()
    dev = p.Scans(p.screen_population())
    model = load_scoring_model(p.ROOT/'model.pt','ec')
    source,checkpoint = p.producer_source(),p.digest(p.ROOT/'model.pt')
    memory = model.joint_memory
    spacing = torch.cdist(memory.bank,memory.bank).square().fill_diagonal_(float('inf')).amin(1).quantile(.5)
    destination.mkdir(parents=True,exist_ok=False)
    p.disk_check(500_000_000,destination)
    meta = dict(seed=SEED,manifest=p.screen_population()['sha256'],retrieval=[],moved={})
    def measure(role,i,raw,sh):
        data = dev if role=='dev' else cal
        rows = assignment_rows(role,i,data.records[i],raw,sh,checkpoint,source)
        sample = p.to_device(p.voxelize(raw['xyzi']),'cuda')
        encoded = model.encode(sample)
        c = torch.as_tensor(neighbor_design(sample,encoded,rows),device='cuda',dtype=torch.float32)
        r = torch.linalg.vector_norm(sample['xyzi'][:,:3],dim=1)
        cls = encoded['semantic_full'].argmin(1)
        if role=='dev':
            if not np.array_equal(cls.cpu().numpy(),sh['semantic']):
                raise ValueError('Changed semantic identity')
            ids = torch.as_tensor(sh['reference_ids'],device='cuda')
        else:
            joint = model.joint_features(encoded['appearance'],encoded['geometry'])
            def original():
                return torch.cat([memory(x,references=True)[1] for x in joint.split(8192)])
            ids = original()
            if i in CAL_FRAMES[[0,len(CAL_FRAMES)//2,-1]]:
                # Both timed paths start at the same frozen joint descriptors.
                for repeat in range(3):
                    for name in (('soft','hard') if repeat%2 else ('hard','soft')):
                        torch.cuda.synchronize()
                        before = time.perf_counter()
                        if name=='hard':
                            result = original()
                        else:
                            result,weight = assignment_membership(memory,joint,spacing)
                            del weight
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter()-before
                        if not torch.equal(result,ids):
                            raise ValueError('Hard identity parity in timing probe failed')
                        if repeat:
                            meta['retrieval'].append(dict(frame=int(i),points=len(joint),path=name,seconds=elapsed))
        perm = paired_context_permutation(torch.zeros_like(cls),cls,ConditionalReferences.range_band(r))
        moved = meta['moved'].setdefault(role,[0,0])
        moved[0] += int((perm!=torch.arange(len(perm),device=perm.device)).sum())
        moved[1] += len(perm)
        def surprise(ctx):
            return torch.cat([model.conditional.surprise(a,b,j) for a,b,j in
                              zip(ctx.split(8192),r.split(8192),ids.split(8192))]).cpu().numpy()
        genuine = surprise(c)
        if not np.allclose(genuine,sh['reference_surprise'],atol=1e-6,rtol=1e-6):
            raise ValueError('Changed retained conditional score before intervention')
        return dict(genuine=genuine,donor=surprise(c[perm]))
    compare_template_evidence(anchor,normal,destination,cal,measure,'C',meta,start,model.conditional.quantiles.cpu())


def compare_template_evidence(anchor,normal,destination,cal,measure,component,meta,start,native_quantiles=None):
    import time
    before = time.perf_counter()
    tables = {}
    for i in CAL_FRAMES:
        with np.load(normal/f'calibration-{i:04}.npz') as sh:
            raw = p.read_normal_record(cal.records[i])
            parts = measure('calibration',i,raw,sh)
            for k,v in dict(parent=sh[component],**parts).items():
                tables.setdefault(k,[]).append(v[sh['eligible']])
            publish_shard(destination/f'cal-{i}.npz',parts)
    tables = {k:np.sort(np.concatenate(v)) for k,v in tables.items()}
    np.savez(destination/'tables.npz',**tables)
    meta['calibration_seconds'] = time.perf_counter()-before
    def contributions(role,i,raw,sh):
        if role=='dev':
            parts = measure(role,i,raw,sh)
        else:
            path = destination/f'cal-{i}.npz'
            with np.load(path) as saved:
                parts = dict(saved)
            path.unlink()
        mapped = {k:tables['parent'][np.maximum(0,tables[k].searchsorted(v,side='right')-1)] for k,v in parts.items()}
        if native_quantiles is not None:
            mapped['native_donor'] = normal_excess(torch.from_numpy(parts['donor']),native_quantiles).numpy()
            mapped['no_c'] = np.zeros_like(mapped['native_donor'])
        return mapped
    names = tuple(k for k in tables if k!='parent')
    if native_quantiles is not None:
        names += ('native_donor','no_c')
    confirm_ec(anchor,normal,destination,contributions,meta,start,component,names)


@torch.inference_mode()
def confirm_ec(anchor,normal,destination,contributions=None,meta=None,start=None,component=None,names=(),pointwise=()):
    """Score the E+C ablation with fixed evidence; check live inference against its replay."""
    import subprocess,time
    start=time.perf_counter() if start is None else start
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    destination.mkdir(parents=True,exist_ok=contributions is not None)
    manifest=p.screen_population()
    dataset=p.Scans(manifest)
    labels=np.load(anchor/'labels.npy',mmap_mode='r')
    models={k:load_scoring_model(p.ROOT/'model.pt',k) for k in ('ec','additive') if contributions is None}
    scores={k:np.empty(len(labels),np.float32) for k in ('ec','additive',*names)}
    def evaluate(sh,near,role,i,raw=None):
        base=sh['A']+sh['G']
        error = sh['E'].astype(np.float64)
        ec = error+sh['C']
        local = dict(ec=sh['D']+ec,additive=sh['D']+additive_verifier(sh))
        if component=='interface':
            results={k:(base+spatial_median(v,near)).astype(np.float32) for k,v in local.items()}
            values=contributions(role,i,raw,sh)
            parent_local=spatial_median(values['r3-206'],near) if any(k.startswith('replace-') and k not in pointwise for k in values) else None
            for k,v in values.items():
                if k in pointwise:
                    results[k]=v.astype(np.float32)
                elif k.startswith('replace-'):
                    channel='A' if k.startswith('replace-a-') else 'G'
                    results[k]=(base-sh[channel]+v+parent_local).astype(np.float32)
                elif k.startswith('r3-'):
                    results[k]=(base+spatial_median(v,near)).astype(np.float32)
                else:
                    results[k]=v.astype(np.float32)
            return results
        if contributions:
            for k,v in contributions(role,i,raw,sh).items():
                local[k] = sh['D']+(error+v) if component=='C' else (v if component=='local' else v+ec)
        return {k:(base+(v if k in pointwise else spatial_median(v,near))).astype(np.float32) for k,v in local.items()}
    cal_start=time.perf_counter()
    calibration={k:[] for k in scores}
    calibration_records=p.stu_normal_split()[1].records if component in ('local','interface') else None
    for i in CAL_FRAMES:
        with np.load(normal/f'calibration-{i:04}.npz') as sh:
            if calibration_records is not None:
                rec=calibration_records[i]
                expected=dict(index=i,population='calibration',scan_sha256=rec['scan_sha256'],
                              label_sha256=rec['label_sha256'],checkpoint=p.paper_config()['model_sha256'],
                              prepare_source=p.legacy_reader_digest())
                if any(sh[k].item()!=v for k,v in expected.items()):
                    raise ValueError('Calibration population changed')
            if sh['producer_source'].item()!=p.producer_source():
                raise ValueError('Calibration producer changed')
            for k,x in evaluate(sh,sh['support'],'calibration',i).items():
                calibration[k].append(x[sh['eligible']])
    if meta is not None and component in ('local','interface'):
        meta['calibration_seconds']=time.perf_counter()-cal_start
    semantics = np.empty(len(labels),np.uint8) if meta and meta.get('class_alarms') else None
    offsets=[0]
    masks={k:np.empty(len(labels),bool) for k in ('multiple','confident','boundary')}
    ag={k:np.empty(len(labels)) for k in ('A','G')}
    instances=np.empty(len(labels),np.int64)
    verified=[]
    score_start=time.perf_counter()
    for i,record in enumerate(dataset.records):
        if meta and meta.get('donor_pairs') and i%48==0:
            print(f'Paired donor scoring: {i}/{len(dataset)} scans complete',flush=True)
        path=anchor/f'{i:04}.npz'
        raw=dataset[i]
        with np.load(path) as sh,np.load(anchor/'support'/path.name) as sp:
            if (sp['anchor_sha256'].item()!=p.digest(path) or sh['producer_source'].item()!=p.producer_source()
                    or not np.array_equal(sh['slots'],raw['slots'])):
                raise ValueError('Cached evidence differs from frozen observations')
            rows=sp['eligible']
            offsets.append(offsets[-1]+len(rows))
            sl=slice(offsets[-2],offsets[-1])
            if not np.array_equal(raw['targets'][rows],labels[sl]):
                raise ValueError('Eligible rows changed')
            near,dist=other_neighbors(raw['xyzi'][:,:3],8)
            raw['spacing']=dist[:,7]
            full=evaluate(sh,sp['support'],'dev',i,raw)
            for name,mask in raw.get('interface_masks',{}).items():
                if name not in masks:
                    masks[name]=np.empty(len(labels),bool)
                masks[name][sl]=mask[rows]
            for k,x in full.items():
                scores[k][sl]=x[rows]
            cls=sh['semantic']
            if semantics is not None:
                semantics[sl] = cls[rows]
            masks['boundary'][sl]=((cls[near]!=cls[:,None])&(dist<=1.)).any(1)[rows]
            masks['multiple'][sl]=sum((sh[k][rows]>0).astype(int) for k in ('E','C','L'))>=2
            masks['confident'][sl]=sh['confidence'][rows]>=.9
            for k in ag:
                ag[k][sl]=sh[k][rows]
            ids=raw['instance'][rows].astype(np.int64)
            instances[sl]=np.where(ids>0,(i+1)*65536+ids,0)
            if models and i in (0,len(dataset)//2,len(dataset)-1):
                sample=p.to_device(p.voxelize(raw['xyzi']),'cuda')
                for repeat in range(3):
                    for k in (tuple(models) if repeat%2 else reversed(models)):
                        torch.cuda.synchronize()
                        before=time.perf_counter()
                        pred=models[k].predict(sample)
                        torch.cuda.synchronize()
                        elapsed=time.perf_counter()-before
                        if not (np.array_equal(pred['score'].cpu().numpy(),full[k])
                                and np.array_equal(pred['semantic'].cpu().numpy(),cls)):
                            raise ValueError(f'Live {k} differs from frozen replay on scan {i}')
                        if repeat:
                            verified.append(dict(scan=i,points=len(cls),model=k,seconds=elapsed))
    if meta is not None:
        meta['dev_seconds']=time.perf_counter()-score_start
    if offsets[-1]!=len(labels):
        raise ValueError('Incomplete Dev-192')
    a,g=[v>fpr_cutoff(v,labels) for v in ag.values()]
    masks.update(appearance=a&~g,geometry=g&~a,both=a&g,neither=~a&~g)
    if component=='interface' and 'appearance-206' in scores:
        # Define modality cohorts with their own independently fitted alarms,
        # at the strict 0.01% ceiling. Historical A/G cohorts use 1%.
        a,g=[scores[k]>fpr_cutoff(scores[k],labels,10000) for k in ('appearance-206','geometry-206')]
        masks.update(host_appearance_only=a&~g,host_geometry_only=g&~a,host_both=a&g,host_neither=~a&~g)
    verification_report(destination,anchor,scores,labels,offsets,dataset.records,calibration,masks,instances,
                        dict(**(meta or {}),checkpoint=p.paper_config()['model_sha256'],
                             producer_source=p.producer_source(),live=verified,revision=(meta or {}).get('launch_revision',revision)),start,semantics)



def evidence_scales():
    state=torch.load(p.ROOT/'model.pt',map_location='cpu',weights_only=True)
    banks=[state['score_quantiles'][3],state['neighbor_quantiles'],
           state['conditional.quantiles'],state['fine_support.quantiles']]
    return [(float(q[3]),float(q[2]-q[0])) for q in banks]


def integration_observations(sh, scales, *, check=False):
    # Respect each producer's native precision when standardizing raw measurements.
    cols=[]
    for field,name,(offset,width) in zip(CONTINUOUS[2:],CALIBRATED[2:],scales):
        raw=sh[field]
        z=(raw-raw.dtype.type(offset))/raw.dtype.type(width)
        if check and not np.array_equal(z.clip(0,1),sh[name]):
            raise ValueError(f'Raw {field} failed to reproduce calibrated {name}')
        cols.append(z)
    return np.column_stack([sh['A'],sh['G'],*cols])


QUALITY_MODES=('quality','quality-blind')
SPATIAL_MODES=('spatial','hinge','marginal-hinge',*QUALITY_MODES)


def observation_quality(xyzi,rows=slice(None),spacing=None):
    """Log range and eighth-other-return spacing in meters, before semantic filtering."""
    xyz=xyzi[:,:3]
    points=xyz[rows]
    if spacing is None:
        spacing=cKDTree(xyz).query(points,k=[9],workers=p.THREADS)[0][:,0]
    return np.log1p(np.column_stack((np.linalg.norm(points,axis=1),spacing)))


class SpatialEvidenceCore(nn.Module):
    """Learn how much of a point's mismatch would persist under spatial corroboration.

    The unrestricted model predicts an additive correction. The structured model
    shifts the four calibrated hinge inputs jointly. Saturated evidence survives
    moderate shifts. Both start at the exact native additive function.
    """
    def __init__(self, mode, center, scale, width):
        super().__init__()
        self.mode=mode
        if mode=='marginal-hinge':
            self.register_buffer('mask',torch.eye(6)[2:])
        elif mode=='quality-blind':
            self.register_buffer('mask',torch.tensor([1,1,1,1,1,1,0,0],dtype=torch.float32))
        self.register_buffer('center',center)
        self.register_buffer('scale',scale)
        self.hidden=nn.Sequential(nn.Linear(len(center),width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.output=nn.Linear(width,4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def features(self,x):
        z=(x-self.center)/self.scale
        if self.mode=='quality-blind':
            z=z*self.mask
        if self.mode=='marginal-hinge':
            z=z[:,None,:]*self.mask
        return self.hidden(z)

    def forward(self,x):
        shift=self.output(self.features(x))
        if self.mode=='marginal-hinge':
            shift=shift.diagonal(dim1=1,dim2=2)
        if self.mode!='spatial':
            z=x[:,2:6]
            shift=(z+shift).clamp(0,1)-z.clamp(0,1)
        return shift.sum(1,keepdim=True)


class EvidenceCore(nn.Module):
    """Predict three verifier responses on normal points with one nonlinear integration core.

    Each output sees A/G/D. Conditional prediction hides that verifier's own calibrated
    and continuous measurements. Transfer predicts all three calibrations from raw inputs.
    """
    def __init__(self, fields, mode, center, scale, width):
        super().__init__()
        masks = torch.ones(3, len(fields))
        for j, name in enumerate(('E', 'C', 'L')):
            if mode == 'marginal':
                masks[j].zero_()
                masks[j,fields.index(CONTINUOUS[3+j])]=1
            elif mode == 'transfer':
                masks[:, fields.index(name)] = 0
            else:
                masks[j, fields.index(name)] = 0
                raw = CONTINUOUS[3+j]
                if raw in fields:
                    masks[j, fields.index(raw)] = 0
        self.register_buffer('mask', masks)
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        self.hidden = nn.Sequential(nn.Linear(len(fields)+3,width),nn.SiLU(),
                                    nn.Linear(width,width),nn.SiLU())
        self.output = nn.Linear(width,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer('identity',torch.eye(3))

    def features(self, x):
        normalized = ((x-self.center)/self.scale)[:,None,:]*self.mask
        return self.hidden(torch.cat((normalized,self.identity.expand(len(x),-1,-1)),dim=-1))

    def forward(self, x):
        return self.output(self.features(x)).squeeze(-1)


def r1_inputs(sh,fields,mode,scales,quality):
    if scales is not None:
        data=integration_observations(sh,scales)
        return np.column_stack((data,quality)) if mode in QUALITY_MODES else data
    # The distilled head never observes the calibrated teacher outputs at inference.
    zero=np.zeros_like(sh['D']) if mode in ('transfer','marginal') else None
    return np.column_stack([zero if mode in ('transfer','marginal') and k in ('E','C','L')
                            else sh[k] for k in fields])


def r1_readouts(mode,data,pred):
    if mode in SPATIAL_MODES:
        local=data[:,2:6].clip(0,1)
        base=local[:,0]+local[:,1:].sum(1)
        value=base+pred[:,0]
        return dict(learned=value,point=value,point_parent=base)
    if mode in ('transfer','marginal'):
        return dict(learned=data[:,2]+pred.sum(1),bounded=data[:,2]+pred.clip(0,1).sum(1))
    obs=data[:,3:6]
    base=obs.sum(1)
    return dict(learned=data[:,2]+(base-(obs*pred).sum(1)),
                centered=data[:,2]+(base-pred.sum(1)))


def load_evidence_core(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    fields,mode,width=cfg['fields'],cfg['mode'],cfg['width']
    state=cfg['state']
    center,scale=state['center'],state['scale']
    core=(SpatialEvidenceCore(mode,center,scale,width) if mode in SPATIAL_MODES else
          EvidenceCore(fields,mode,center,scale,width))
    core.load_state_dict(state,strict=True)
    return core.cuda().eval(),fields,mode,cfg.get('scales')


@torch.no_grad()
def neural_local(sh,loaded,quality=None):
    core,fields,mode,scales=loaded
    data=r1_inputs(sh,fields,mode,scales,quality)
    pred=core(torch.as_tensor(data,device='cuda',dtype=torch.float32)).cpu().numpy().astype(np.float64)
    return r1_readouts(mode,data,pred)


class LearnedModel(Model):
    """Use a fitted R1 readout within the host's single prediction and spatial pass."""
    def appearance_scores(self,values,sample):
        raw,appearance=super().appearance_scores(values,sample)
        sample['_r1_appearance']=appearance
        return raw,appearance

    def geometry_scores(self,matching,sample,encoded=None):
        geometry=super().geometry_scores(matching,sample,encoded)
        sample['_r1_geometry']=geometry
        return geometry

    def joint_excess(self,values,sample,encoded):
        evidence=encoded.setdefault('evidence',{})
        super().joint_excess(values,sample,encoded)
        evidence.update(A=sample['_r1_appearance'],G=sample['_r1_geometry'],joint_distance=values[:,3])
        fields=self.r1[1]
        inputs={k:evidence[k].detach().cpu().numpy() for k in fields if k in evidence
                if self.r1[2] not in ('transfer','marginal') or k not in CALIBRATED[3:]}
        quality=None
        if self.r1[2] in QUALITY_MODES:
            quality=observation_quality(sample['xyzi'].cpu().numpy(),spacing=sample['_spatial_neighbors'][1][:,7])
        value=neural_local(inputs,self.r1,quality)['learned']
        return torch.as_tensor(value,device=values.device)


def r1_campaign(anchor,normal,destination,mode,seed,steps,width,batch,probe,compare_cores):
    import json,subprocess,time
    launch_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter()
    fields = CALIBRATED if mode=='clipped' else tuple(dict.fromkeys(CALIBRATED+CONTINUOUS))
    spatial=mode in SPATIAL_MODES
    scales=evidence_scales() if spatial else None
    if spatial:
        fields=CONTINUOUS+(('log_range','log_spacing') if mode in QUALITY_MODES else ())
    records=p.stu_normal_split()[0].records
    model_id=p.paper_config()['model_sha256']
    source=p.producer_source()
    prep=p.legacy_reader_digest()
    train, held=[],[]
    for i in range(350):
        with np.load(normal/f'fit-{i:04}.npz') as sh:
            expected=dict(index=i,population='fit',seed=SEED,producer_source=source,
                          checkpoint=model_id,prepare_source=prep,scan_sha256=records[i]['scan_sha256'],
                          label_sha256=records[i]['label_sha256'])
            if any(sh[k].item()!=v for k,v in expected.items()):
                raise ValueError('Incorrect fitting evidence identity')
            if i in (0,175,349) or mode in QUALITY_MODES:
                raw=p.read_normal_record(records[i])
                rows=assignment_rows('fit',i,records[i],raw,sh,model_id,source)
            if spatial:
                data=integration_observations(sh,scales,check=True)
                local=data[:,2:6].clip(0,1)
                teacher=sh['score'].astype(np.float64)-data[:,0]-data[:,1]
                # Remove the original local maximum before learning the spatial
                # correction. Simultaneous responses remain in the additive skip.
                correction=teacher-(local[:,0]+local[:,1:].max(1))
                if mode in QUALITY_MODES:
                    data=np.column_stack((data,observation_quality(raw['xyzi'],rows)))
                data=np.column_stack((data,correction))
            else:
                data=np.column_stack([sh[k] for k in fields])
            (held if i%10==9 else train).append(data)
    def tensor(parts):
        return torch.from_numpy(np.concatenate(parts)).to('cuda',torch.float32)
    x,h=tensor(train),tensor(held)
    del train,held
    torch.manual_seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    d=len(fields)
    center=x[:,:d].mean(0).cpu()
    scale=x[:,:d].std(0).clamp_min(1e-6).cpu()
    core=(SpatialEvidenceCore(mode,center,scale,width) if spatial else
          EvidenceCore(fields,mode,center,scale,width)).cuda()
    opt=torch.optim.AdamW(core.parameters(),lr=.001,weight_decay=.0001)
    target=slice(d,d+1) if spatial else slice(3,6)
    # E/C/L are archived float32. The enclosing additive readout stays native precision.
    if core(h[:4096,:d]).count_nonzero().item()!=0:
        raise ValueError('Residual initialization changed additive evidence')
    trace=[]
    @torch.no_grad()
    def diagnostics(step):
        losses=[]
        for part in h.split(8192):
            losses.append((core(part[:,:d])-part[:,target]).square().sum(0))
        z=core.features(h[:4096,:d]).reshape(-1,width)
        eig=torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
        mass=eig/eig.sum().clamp_min(1e-20)
        pred=core(h[:4096,:d])
        return dict(step=step,pred_mean=pred.mean(0).tolist(),pred_sd=pred.std(0).tolist(),probe_mse=(sum(losses)/len(h)).tolist(),
                    effective_rank=float(torch.exp(-torch.special.xlogy(mass,mass).sum())),
                    feature_variance=float(z.var(0).mean()))
    # At zero output, both residual readouts must reproduce the full native
    # additive score after the actual spatial median, including tied values.
    with np.load(normal/f'calibration-{CAL_FRAMES[0]:04}.npz') as sh:
        data=(integration_observations(sh,scales,check=True) if spatial else
              np.column_stack([sh[k] for k in fields]))
        if mode in QUALITY_MODES:
            cal=p.read_normal_record(p.stu_normal_split()[1].records[CAL_FRAMES[0]])
            data=np.column_stack((data,observation_quality(cal['xyzi'])))
        with torch.no_grad():
            initial=core(torch.as_tensor(data,device='cuda',dtype=torch.float32)).cpu().numpy()
        local=additive_verifier(sh)
        near=sh['support']
        reference=(sh['A']+sh['G']+spatial_median(sh['D']+local,near)).astype(np.float32)
        adjustments=[initial.sum(1)]
        if not spatial:
            adjustments.append((initial*data[:,target]).sum(1))
        for adjustment in adjustments:
            replay=(sh['A']+sh['G']+spatial_median(sh['D']+(local-adjustment),near)).astype(np.float32)
            if not np.array_equal(reference,replay):
                raise ValueError('Initial residual changed deployed score')
    trace.append(diagnostics(0))
    torch.cuda.synchronize()
    phase=time.perf_counter()
    prepare_seconds=phase-start
    for step in range(1,steps+1):
        rows=torch.randint(len(x),(batch,),generator=gen,device='cuda')
        obs=x[rows]
        loss=F.mse_loss(core(obs[:,:d]),obs[:,target])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,steps//4,steps//2,steps):
            trace.append(dict(**diagnostics(step),batch_mse=float(loss.detach()),
                              output_gradient=float(core.output.weight.grad.norm()),
                              hidden_gradient=float(core.hidden[0].weight.grad.norm()),
                              weight_update=float(core.output.weight.detach().norm())))
    torch.cuda.synchronize()
    fit_seconds=time.perf_counter()-phase
    print(dict(mode=mode,steps=steps,seconds=fit_seconds,trace=trace),flush=True)
    if probe:
        return
    destination.mkdir(parents=True,exist_ok=False)
    torch.save(dict(fields=fields,mode=mode,width=width,scales=scales,state=core.state_dict()),destination/'core.pt')
    meta=dict(launch_revision=launch_revision,mode=mode,fields=fields,seed=seed,width=width,batch=batch,steps=steps,
              fit_rows=len(x),probe_rows=len(h),samples=steps*batch,epochs=steps*batch/len(x),
              parameters=sum(t.numel() for t in core.parameters()),trace=trace,
              prepare_seconds=prepare_seconds,fit_seconds=fit_seconds,head_seconds=0.,
              head_points=0,head_scans=0)
    with torch.enable_grad():
        sample=h[:4096,:d].detach().requires_grad_()
        response=core(sample)
        meta['sensitivity']=[torch.autograd.grad(response[:,j].sum(),sample,retain_graph=j+1<response.shape[1])[0]
                             .abs().mean(0).tolist() for j in range(response.shape[1])]
    del x,h
    if p.screen_population()['sha256']!='d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf':
        raise ValueError('Unexpected development population')
    coeff=np.asarray(json.loads((p.ROOT/'assets/runs/distilled/result.json').read_text())['normal_fit']['coefficients'])
    names=('learned','bounded','distilled') if mode in ('transfer','marginal') else ('learned','centered','distilled')
    if spatial:
        names=('learned','point','point_parent','distilled')
    others={path.parent.name:load_evidence_core(path) for path in compare_cores}
    if len(others)!=len(compare_cores) or set(others).intersection(names):
        raise ValueError('Comparison checkpoints require distinct run names')
    names=(*names,*others)
    if mode=='quality':
        names=(*names,'donor')
    needs_quality=mode in QUALITY_MODES or any(v[2] in QUALITY_MODES for v in others.values())
    cal_recs=p.stu_normal_split()[1].records if needs_quality else None
    meta['compared_cores']=[str(path) for path in compare_cores]
    meta['strict_comparators']=list(others)
    @torch.no_grad()
    def contributions(role,i,raw,sh):
        t0=time.perf_counter()
        quality=None
        if needs_quality:
            if raw is None:
                raw=p.read_normal_record(cal_recs[i])
                if not np.array_equal(raw['slots'],sh['slots']):
                    raise ValueError('Mismatched calibration quality observations')
            quality=observation_quality(raw['xyzi'],spacing=raw.get('spacing'))
        current=(core,fields,mode,scales)
        out=neural_local(sh,current,quality)
        if role=='dev':
            meta['head_seconds']+=time.perf_counter()-t0
            meta['head_points']+=len(out['learned'])
            meta['head_scans']+=1
        out['distilled']=sh['D']+np.column_stack([sh[k] for k in CALIBRATED[3:]]).astype(np.float64)@coeff
        out.update({k:neural_local(sh,model,quality)['learned'] for k,model in others.items()})
        if mode=='quality':
            perm=np.random.default_rng([SEED,i]).permutation(len(quality))
            out['donor']=neural_local(sh,current,quality[perm])['learned']
        return out
    confirm_ec(anchor,normal,destination,contributions,meta,start,'local',names,
               pointwise=('point','point_parent') if spatial else ())


@torch.inference_mode()
def reference_observations(model, raw, rows, shard):
    """Keep the individual normal relationships before excess calibration or pooling."""
    sample = p.to_device(p.voxelize(raw['xyzi']), 'cuda')
    encoded = model.encode(sample)
    idx = torch.as_tensor(rows, device='cuda')
    app, geom = [encoded[k][idx] for k in ('appearance', 'geometry')]
    joint = model.joint_features(app, geom)
    memory = model.joint_memory
    # Use the archival CPU transform and its bank-order tie convention.
    query = ((joint.double().cpu()-memory.center.cpu())/memory.scale.cpu()) @ memory.transform.cpu()
    ids = (torch.from_numpy(shard['reference_ids']).long() if 'reference_ids' in shard
           else torch.cat([memory(x, references=True)[1].cpu() for x in joint.split(8192)]))
    bank = memory.bank.cpu()
    distances = torch.cat([(q[:, None]-bank[j]).norm(dim=2) for q,j in zip(query.split(4096),ids.split(4096))])
    semantic = encoded['semantic_full'].argmin(1)[idx].cpu().numpy()
    if 'semantic' in shard and not np.array_equal(semantic, shard['semantic']):
        raise ValueError('Host predictions changed')
    context = neighbor_design(sample, encoded, rows).astype(np.float32)
    center = torch.cat([F.normalize(x, dim=1) for x in (app,geom)],1)
    if not np.allclose(model.neighbor_residual(context,center).cpu(),shard['feature_error'],rtol=2e-6,atol=1e-7):
        raise ValueError('Center or semantic context changed')
    xyz = raw['xyzi'][:,:3]
    # Moments of raw height and remission exclude the entire query cell.
    # They do not inherit the semantic encoder receptive field.
    physical = raw['xyzi'][:,2:4]
    moments = np.column_stack((physical,physical**2))
    local = [surrounding_context(xyz,moments,width,rows)[0] for width in (.75,2.25)]
    ranges = sample['xyzi'][idx,:3].norm(dim=1)
    surprise = torch.cat([model.conditional.surprise(c,r,j) for c,r,j in zip(
        torch.as_tensor(context,device='cuda').split(8192),ranges.split(8192),ids.cuda().split(8192))])
    if not np.allclose(surprise.cpu(),shard['reference_surprise'],rtol=2e-6,atol=2e-6):
        raise ValueError('Conditional identity replay changed')
    return dict(context=context, physical=np.column_stack(local), center=center.cpu().numpy(),
                ranges=ranges.cpu().numpy(), ids=ids.numpy().astype(np.uint16),
                distances=distances.numpy(), semantic=semantic.astype(np.uint8))


def reference_cache(anchor, normal, destination):
    import hashlib, inspect, subprocess, time
    start = time.monotonic()
    manifest = p.screen_population()
    fit,cal = p.stu_normal_split()
    dev = p.Scans(manifest)
    source = p.producer_source()
    checkpoint = p.digest(p.ROOT/'model.pt')
    producer = hashlib.sha256(''.join(inspect.getsource(f) for f in (
        reference_observations,assignment_rows,AdditiveModel.encode_view)).encode()).hexdigest()
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    model = load_scoring_model(p.ROOT/'model.pt','ec')
    destination.mkdir(exist_ok=True,parents=True)
    for role,records,indices in [('fit',fit.records,range(350)),('calibration',cal.records,CAL_FRAMES),
                                 ('dev',dev.records,range(len(dev.records)))]:
        for i in indices:
            record = records[i]
            path = destination/f'{role}-{i:04}.npz'
            parent = anchor/f'{i:04}.npz' if role=='dev' else normal/path.name
            identity = dict(checkpoint=checkpoint,source=source,producer=producer,prepare=p.legacy_reader_digest(),
                            parent=p.digest(parent),scan=record['scan_sha256'],population=role,index=i)
            if path.exists():
                with np.load(path) as saved:
                    if any(saved[k].item()!=v for k,v in identity.items()):
                        raise ValueError(f'Stale rich observations at {path}')
                continue
            if i%10==0 or role=='calibration':
                p.disk_check(1_300_000_000,destination)
            raw = dev[i] if role=='dev' else p.read_normal_record(record)
            with np.load(parent) as sh:
                rows = assignment_rows(role,i,record,raw,sh,checkpoint,source)
                arrays = reference_observations(model,raw,rows,sh)
                publish_shard(path,dict(**identity,revision=revision,slots=sh['slots'],**arrays))
            if i%20==0:
                print(role,i,'seconds',round(time.monotonic()-start,1),'bytes',path.stat().st_size,flush=True)


def masked_reference_context(normalized,mode):
    context=normalized[:,:-4]
    if mode in ('semantic','bank-semantic'):
        context=context.clone()
        context[:,-9:-1]=0
    return context


class ReferenceVerifier(nn.Module):
    """A contextual query scores four separate normal references in their frozen metric."""
    def __init__(self,bank,mean,scale,width,mode):
        super().__init__()
        self.mode = mode
        self.register_buffer('bank',bank)
        self.register_buffer('mean',mean)
        self.register_buffer('scale',scale)
        self.query = nn.Sequential(nn.Linear(len(mean)-4,width),nn.SiLU(),nn.Linear(width,width))
        self.key = nn.Sequential(nn.Linear(bank.shape[1],width),nn.SiLU(),nn.Linear(width,width))
        self.distance = nn.Linear(1,width)
        self.match = nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,2))
        self.readout = nn.Sequential(nn.Linear(width+2,width),nn.SiLU(),nn.Linear(width,1))

    def template_keys(self):
        return self.key(self.bank)

    def pooling_weights(self,z,keys,logits):
        return logits.softmax(1)

    def relations(self,x,ids):
        z = (x-self.mean)/self.scale
        q = self.query(masked_reference_context(z,self.mode))
        # In the blind fit each rank receives a fixed descriptor for every query.
        if self.mode=='blind':
            ids = torch.arange(ids.shape[1],device=ids.device).expand_as(ids)
        keys = self.template_keys()[ids]
        distance = self.distance(z[:,-4:,None])
        query = q[:,None,:].expand_as(keys)
        pair = self.match(torch.cat((query*keys,keys-query,distance),dim=-1))
        support = pair[:,:,0]
        attention = self.pooling_weights(z,keys,pair[:,:,1])
        return q,support,attention

    def forward(self,x,ids):
        q,support,attention=self.relations(x,ids)
        return self.readout(torch.cat((q,(attention*support).sum(1,keepdim=True),
                                       support.mean(1,keepdim=True)),1)).flatten()


TEMPLATE_MODES=('fixed','direct','frozen','native','code','matching','supported','token-only','reset-native','reset-code')


class TemplateVerifier(ReferenceVerifier):
    """Keep R2's deployed keys at initialization, then learn their normal relationships."""
    def __init__(self,parent,mode):
        # Reuse the trained query, distance, pair and readout exactly. Retrieval
        # continues to use the frozen host metric, separate from these verification keys.
        nn.Module.__init__(self)
        self.mode=mode
        for name in ('query','distance','match','readout'):
            setattr(self,name,getattr(parent,name))
        self.register_buffer('mean',parent.mean)
        self.register_buffer('scale',parent.scale)
        keys=parent.template_keys().detach()
        if mode.startswith('reset-'):
            keys=keys.mean(0,keepdim=True).expand_as(keys).clone()
        self.register_buffer('initial_keys',keys)
        if mode in ('fixed','direct','token-only'):
            self.tokens=nn.Parameter(keys.clone(),requires_grad=mode!='fixed')
        else:
            bank=parent.bank.detach().clone()
            if mode in ('code','reset-code'):
                order=torch.randperm(len(bank),generator=torch.Generator().manual_seed(907))
                bank=bank[order]
            self.tokens=nn.Parameter(bank,requires_grad=mode!='frozen')
            width=keys.shape[1]
            self.project=nn.Sequential(nn.Linear(bank.shape[1],width),nn.SiLU(),nn.Linear(width,width))
            nn.init.zeros_(self.project[-1].weight)
            nn.init.zeros_(self.project[-1].bias)
            if mode in ('matching','supported'):
                # Each observation can favor a different candidate. The common
                # rank logit and unnormalized support branch remain available.
                self.semantic_query=nn.Linear(len(parent.mean)-13,width)
                self.physical_query=nn.Linear(8,width)
                for query in (self.semantic_query,self.physical_query):
                    nn.init.zeros_(query.weight)
                    nn.init.zeros_(query.bias)

    def template_keys(self):
        if hasattr(self,'deployed_keys'):
            return self.deployed_keys
        if self.mode in ('fixed','direct','token-only'):
            return self.tokens
        return self.initial_keys+self.project(self.tokens)

    @torch.no_grad()
    def materialize_keys(self):
        # No observation enters this projection. Evaluate it once at deployment.
        self.register_buffer('deployed_keys',self.template_keys().detach())
        del self.tokens,self.initial_keys
        if hasattr(self,'project'):
            del self.project

    def context_logits(self,z,keys):
        semantic=self.semantic_query(z[:,:-13])
        physical=self.physical_query(z[:,-13:-5])
        return tuple((q[:,None]*keys).sum(-1)/math.sqrt(keys.shape[-1]) for q in (semantic,physical))

    def pooling_weights(self,z,keys,logits):
        if self.mode not in ('matching','supported'):
            return super().pooling_weights(z,keys,logits)
        return sum((logits+q).softmax(1) for q in self.context_logits(z,keys))*.5

    def normal_rank_logits(self,x,ids):
        # Candidate order is equivariant. Neither query sees distances or rank
        # coordinates. Rank zero is the frozen metric's nearest normal identity.
        return sum(self.context_logits((x-self.mean)/self.scale,self.template_keys()[ids]))*.5


class ContextualBank(nn.Module):
    """Conditional categorical distribution with one learned key per normal descriptor.

    The original context network supplies the initial query-to-bank logits. A shared
    descriptor projection then lets neighboring semantic and physical observations
    change the relative support of every bank identity. The retrieved event enters
    only after the distribution has been predicted.
    """
    def __init__(self,bank,mean,scale,width,mode):
        super().__init__()
        self.mode = mode
        self.register_buffer('bank',bank)
        self.register_buffer('mean',mean)
        self.register_buffer('scale',scale)
        self.conditional = ConditionalReferences(len(bank))
        self.query = nn.Sequential(nn.Linear(len(mean)-4,width),nn.SiLU(),nn.Linear(width,width))
        self.key = nn.Sequential(nn.Linear(bank.shape[1],width),nn.SiLU(),nn.Linear(width,width))
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    def distribution(self,x):
        c,r = x[:,:-13],x[:,-5]
        logits,prior = self.conditional.logits(c,r)
        z = masked_reference_context((x-self.mean)/self.scale,self.mode)
        correction = self.query(z) @ self.key(self.bank).T / math.sqrt(self.key[-1].out_features)
        return (logits+correction).log_softmax(1),prior

    def forward(self,x,ids):
        log_prob,prior = self.distribution(x)
        return prior.gather(1,ids).logsumexp(1)-log_prob.gather(1,ids).logsumexp(1)


class DescriptorDistribution(nn.Module):
    """Predict every normal reference's support from a shared query and descriptor key."""
    def __init__(self,bank,mean,scale,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('bank',bank)
        self.register_buffer('mean',mean)
        self.register_buffer('scale',scale)
        self.register_buffer('prior',torch.zeros(4,len(bank)))
        self.query=nn.Sequential(nn.Linear(len(mean)-4,width),nn.SiLU(),nn.Linear(width,width))
        self.key=nn.Sequential(nn.Linear(bank.shape[1],width),nn.SiLU(),nn.Linear(width,width))
        # The initial distribution is the normal range prior.
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    def distribution(self,x):
        prior=self.prior[ConditionalReferences.range_band(x[:,-5])]
        q=self.query(masked_reference_context((x-self.mean)/self.scale,self.mode))
        logits=prior+q@self.key(self.bank).T/math.sqrt(q.shape[1])
        return logits.log_softmax(1),prior

    def forward(self,x,ids):
        logp,prior=self.distribution(x)
        return prior.gather(1,ids).logsumexp(1)-logp.gather(1,ids).logsumexp(1)


def reference_inputs(sh):
    return np.column_stack((sh['context'],sh['physical'],sh['ranges'],np.log1p(sh['distances']))).astype(np.float32)


def checked_reference(cache,role,i,sh):
    path = cache/f'{role}-{i:04}.npz'
    rich = np.load(path)
    if (rich['source'].item()!=p.producer_source() or rich['checkpoint'].item()!=sh['checkpoint'].item()
            or rich['scan'].item()!=sh['scan_sha256'].item() or not np.array_equal(rich['slots'],sh['slots'])):
        rich.close()
        raise ValueError(f'Rich observations do not align with {role} scan {i}')
    return rich


def fit_reference(normal,cache,destination,mode,steps,width,batch,seed):
    import time,subprocess
    start = time.perf_counter()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if destination.exists():
        raise FileExistsError(destination)
    p.seed_all(seed)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    train,hold = [],[]
    producer = None
    for i in range(350):
        with np.load(normal/f'fit-{i:04}.npz') as sh,checked_reference(cache,'fit',i,sh) as rich:
            if producer is not None and producer!=rich['producer'].item():
                raise ValueError('Mixed observation producers')
            producer = rich['producer'].item()
            data = reference_inputs(rich)
            (hold if i%10==9 else train).append((data,rich['ids'],sh['reference_surprise']))
    def tensors(rows):
        x,ids,y = [torch.from_numpy(np.concatenate(a)).cuda() for a in zip(*rows)]
        return x,ids.long(),y
    x,j,y = tensors(train)
    h,k,t = tensors(hold)
    del train,hold
    state = torch.load(p.ROOT/'model.pt',map_location='cpu',weights_only=True)
    bank = state['joint_memory.bank'].float().cuda()
    distill = mode.startswith('distribution')
    categorical = mode.startswith('bank') or distill
    architecture = DescriptorDistribution if distill else ContextualBank if categorical else ReferenceVerifier
    if mode=='distribution-permuted':
        perm=torch.randperm(len(bank),generator=torch.Generator().manual_seed(907))
        bank=bank[perm]
    model = architecture(bank,x.mean(0),x.std(0).clamp_min(1e-5),width,mode).cuda()
    if distill:
        teacher=ConditionalReferences(len(bank)).cuda().eval()
        teacher.load_state_dict({k.removeprefix('conditional.'):v for k,v in state.items() if k.startswith('conditional.')})
        teacher.requires_grad_(False)
        model.prior.copy_(teacher.log_prior)
    elif categorical:
        model.conditional.load_state_dict({k.removeprefix('conditional.'):v for k,v in state.items()
                                           if k.startswith('conditional.')})
        with torch.no_grad():
            replay = torch.cat([model(a,b) for a,b in zip(h.split(4096),k.split(4096))])
            if not torch.allclose(replay,t,atol=2e-6,rtol=2e-6):
                raise ValueError('Inherited conditional support failed on held-out normal scans')
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    trace=[]
    def diagnostics(step):
        with torch.no_grad():
            pred = torch.cat([model(a,b) for a,b in zip(h.split(4096),k.split(4096))])
            latent = model.query(masked_reference_context((h[:4096]-model.mean)/model.scale,model.mode))
            spectrum = torch.linalg.svdvals(latent-latent.mean(0)).square()
            probs = spectrum/spectrum.sum().clamp_min(1e-12)
            identity_loss = (sum(-model.distribution(a)[0].gather(1,b).mean().item()*len(a)
                                 for a,b in zip(h.split(4096),k.split(4096)))/len(h) if categorical else None)
            trace.append(dict(step=step,identity_nll=identity_loss,probe_mse=F.mse_loss(pred,t).item(),probe_std=pred.std().item(),
                              effective_rank=torch.special.entr(probs).sum().exp().item() if spectrum.sum().item()>0 else 0.))
            if distill:
                total=0.
                for a in h.split(4096):
                    target=teacher.logits(a[:,:-13],a[:,-5])[0].log_softmax(1)
                    total+=F.kl_div(model.distribution(a)[0],target,reduction='sum',log_target=True).item()
                trace[-1]['probe_kl']=total/len(h)
    diagnostics(0)
    torch.cuda.synchronize()
    before = time.perf_counter()
    for step in range(1,steps+1):
        idx = torch.randint(len(y),(batch,),generator=generator,device='cuda')
        if distill:
            features=x[idx]
            with torch.no_grad():
                teacher_logp=teacher.logits(features[:,:-13],features[:,-5])[0].log_softmax(1)
            loss=F.kl_div(model.distribution(features)[0],teacher_logp,reduction='batchmean',log_target=True)
        elif categorical:
            loss = -model.distribution(x[idx])[0].gather(1,j[idx]).mean()
        else:
            loss = F.mse_loss(model(x[idx],j[idx]),y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,steps//4,steps//2,steps):
            diagnostics(step)
            trace[-1].update(train_loss=float(loss.detach()),key_grad=model.key[0].weight.grad.norm().item())
            print(mode,trace[-1],flush=True)
    torch.cuda.synchronize()
    if not math.isfinite(trace[-1]['probe_mse']):
        raise ValueError('Nonfinite reference fit')
    with torch.no_grad():
        # Probe feature sensitivity using adjacent probe rows only as numerical perturbations.
        # Formal contextual interventions below use same-scan/class/range compatible donors.
        a,b=h[:4096],k[:4096]
        base=model(a,b)
        interventions={}
        for label,block in [('context',slice(None,-13)),('physical',slice(-13,-5)),('distances',slice(-4,None))]:
            other=a.clone()
            other[:,block]=a[:,block].roll(1,0)
            interventions[label]=(model(other,b)-base).abs().mean().item()
        interventions['identities']=(model(a,b.roll(1,0))-base).abs().mean().item()
        if categorical:
            probs=model.distribution(a)[0].exp()
            interventions['effective_reference_count']=torch.special.entr(probs).sum(1).mean().exp().item()
    destination.mkdir(parents=True,exist_ok=False)
    torch.save(dict(state=model.state_dict(),mode=mode,width=width,producer=producer),destination/'core.pt')
    p.write_json(destination/'fit.json',dict(revision=revision,
        seed=seed,mode=mode,steps=steps,batch=batch,width=width,train=len(x),probe=len(h),samples=batch*steps,
        optimizer='AdamW',lr=.001,weight_decay=.0001,probe_interventions=interventions,
        passes=batch*steps/len(x),parameters=sum(v.numel() for v in model.parameters()),trace=trace,
        prepare_seconds=before-start,train_seconds=time.perf_counter()-before,producer=producer,
        peak_device_bytes=torch.cuda.max_memory_allocated()))


class CrossModalVerifier(nn.Module):
    """Score normal appearance and geometry under mixtures over the original paired bank.

    Each distribution is conditioned on the neighborhood and optionally the opposite
    modality. Its observed modality enters only through its distance to each fixed
    normal descriptor. Modalities can choose different plausible explanations.
    """
    def __init__(self,appearance,geometry,bandwidth,context_mean,context_scale,width,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('appearance',appearance)
        self.register_buffer('geometry',geometry)
        self.register_buffer('bandwidth',bandwidth)
        self.register_buffer('context_mean',context_mean)
        self.register_buffer('context_scale',context_scale)
        self.queries=nn.ModuleList()
        self.keys=nn.ModuleList()
        for target,other in ((appearance,geometry),(geometry,appearance)):
            self.keys.append(nn.Sequential(nn.Linear(target.shape[1],width),nn.SiLU(),nn.Linear(width,width)))
            self.queries.append(nn.Sequential(nn.Linear(len(context_mean)+other.shape[1],width),
                                              nn.SiLU(),nn.Linear(width,width)))

    def energy(self,context,center,conditioning_center=None):
        z=(context-self.context_mean)/self.context_scale
        split=(self.appearance.shape[1],self.geometry.shape[1])
        sources=center.split(split,1)
        supports=(center if conditioning_center is None else conditioning_center).split(split,1)
        losses=[]
        for i,templates in enumerate((self.appearance,self.geometry)):
            opposite=supports[1-i]
            if self.mode=='independent':
                opposite=torch.zeros_like(opposite)
            query=self.queries[i](torch.cat((z,opposite),1))
            logits=query @ self.keys[i](templates).T/math.sqrt(query.shape[1])
            # Both sides have unit length. Squared distance retains absolute support
            # even when a soft assignment would concentrate on a distant reference.
            squared=(sources[i].square().sum(1,keepdim=True)+templates.square().sum(1)
                     -2*sources[i]@templates.T).clamp_min(0)
            losses.append(-(logits.log_softmax(1)-squared/self.bandwidth[i]).logsumexp(1))
        return torch.stack(losses,1)


def fit_cross_modal(normal,cache,destination,mode,steps,width,batch,seed):
    import subprocess,time
    start=time.perf_counter()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    p.seed_all(seed)
    train,probe=[],[]
    producer=None
    for i in range(350):
        with np.load(normal/f'fit-{i:04}.npz') as sh,checked_reference(cache,'fit',i,sh) as rich:
            if producer is not None and producer!=rich['producer'].item():
                raise ValueError('Mixed observation producers')
            producer=rich['producer'].item()
            (probe if i%10==9 else train).append((reference_inputs(rich)[:,:-4],rich['center']))
    def tensors(rows):
        return [torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*rows)]
    x,y=tensors(train)
    h,t=tensors(probe)
    del train,probe
    state=torch.load(p.ROOT/'model.pt',map_location='cpu',weights_only=True)
    bank=state['joint_memory.bank']
    transform=state['joint_memory.transform']
    original=torch.linalg.solve_triangular(transform.T,bank.T,upper=True).T*state['joint_memory.scale']+state['joint_memory.center']
    if not torch.allclose(((original-state['joint_memory.center'])/state['joint_memory.scale'])@transform,bank,atol=1e-10,rtol=1e-10):
        raise ValueError('Could not recover original feature coordinates')
    widths=[state[k+'_memory.bank'].shape[1] for k in ('appearance','geometry')]
    templates=original[:,:sum(widths)].float().cuda().split(widths,1)
    # Fixed normal-only scale: median fourth-neighbor squared distance on an
    # evenly spaced subset of training queries. Never fit kernel scales on Dev.
    bandwidth=torch.stack([torch.cat([torch.cdist(a.contiguous(),b.contiguous()).square().kthvalue(4).values
                           for a in v.split(4096)]).median() for v,b in zip(y[::16].split(widths,1),templates)])
    if torch.any(bandwidth<=0):
        raise ValueError('Degenerate marginal reference dispersion')
    core=CrossModalVerifier(*templates,bandwidth,x.mean(0),x.std(0).clamp_min(1e-5),width,mode).cuda()
    opt=torch.optim.AdamW(core.parameters(),lr=.001,weight_decay=.0001)
    generator=torch.Generator(device='cuda').manual_seed(seed)
    history=[]
    @torch.no_grad()
    def diagnose(step):
        pred=torch.cat([core.energy(a,b) for a,b in zip(h.split(4096),t.split(4096))])
        history.append(dict(step=step,probe_energy=pred.mean(0).tolist(),std=pred.std(0).tolist()))
    diagnose(0)
    before=time.perf_counter()
    for step in range(1,steps+1):
        ix=torch.randint(len(x),(batch,),device='cuda',generator=generator)
        loss=core.energy(x[ix],y[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,steps//4,steps//2,steps):
            diagnose(step)
            history[-1].update(train_loss=loss.item(),grad=core.queries[0][0].weight.grad.norm().item())
            print(mode,history[-1],flush=True)
    if not np.isfinite(history[-1]['probe_energy']).all():
        raise ValueError('Nonfinite modality support')
    destination.mkdir(parents=True,exist_ok=False)
    torch.save(dict(state=core.state_dict(),mode=mode,width=width,producer=producer),destination/'core.pt')
    p.write_json(destination/'fit.json',dict(revision=revision,mode=mode,seed=seed,steps=steps,width=width,batch=batch,
        train=len(x),probe=len(h),samples=steps*batch,passes=steps*batch/len(x),parameters=sum(v.numel() for v in core.parameters()),
        bandwidth=bandwidth.tolist(),trace=history,prepare_seconds=before-start,train_seconds=time.perf_counter()-before,
        producer=producer,peak_device_bytes=torch.cuda.max_memory_allocated()))


class JointVerifier(nn.Module):
    """A learned C replaces the original C inside a shape-free R1 marginal readout."""
    def __init__(self,verifier,readout,offset,width):
        super().__init__()
        self.verifier=verifier
        self.readout=readout
        self.register_buffer('offset',torch.as_tensor(offset))
        self.register_buffer('width',torch.as_tensor(width))

    def forward(self,x,ids,evidence):
        return self.integrate(self.verifier(x,ids),evidence)

    def integrate(self,surprise,evidence):
        c=(surprise-self.offset)/self.width
        # R1's fourth (shape) branch is absent, including its learned shift.
        z=torch.cat((evidence,c[:,None],torch.zeros_like(c[:,None])),1)
        shifts=self.readout.output(self.readout.features(z)).diagonal(dim1=1,dim2=2)
        return (z[:,2:5]+shifts[:,:3]).clamp(0,1).sum(1)


def reference_network(state,mode):
    architecture=(DescriptorDistribution if mode.startswith('distribution') else
                  ContextualBank if mode.startswith('bank') else ReferenceVerifier)
    return architecture(state['bank'],state['mean'],state['scale'],state['query.0.weight'].shape[0],mode)


def restore_reference(path):
    cfg=torch.load(path/'core.pt',map_location='cuda',weights_only=True)
    return reference_from_config(cfg,path),cfg


def reference_from_config(cfg,path=None):
    state,mode=cfg['state'],cfg['mode']
    if mode in ('cross','independent'):
        core=CrossModalVerifier(state['appearance'],state['geometry'],state['bandwidth'],state['context_mean'],
                                state['context_scale'],cfg['width'],mode)
    elif mode in ('staged','joint','template'):
        verifier_mode=cfg.get('verifier_mode')
        if verifier_mode is None:
            # The first two joint checkpoints stored architecture metadata in the parent fit.
            import json
            verifier_mode=json.loads((path.parent/cfg['parent']/'fit.json').read_text())['mode']
        weights={k.removeprefix('verifier.'):v for k,v in state.items() if k.startswith('verifier.')}
        if mode=='template':
            # Reconstruct module shapes from this checkpoint alone.
            width=weights['initial_keys'].shape[1]
            base=ReferenceVerifier(torch.zeros_like(weights['tokens']),weights['mean'],weights['scale'],width,'genuine').cuda()
            verifier=TemplateVerifier(base,verifier_mode)
        else:
            verifier=reference_network(weights,verifier_mode)
        readout=SpatialEvidenceCore('marginal-hinge',state['readout.center'],state['readout.scale'],
                                    state['readout.hidden.0.weight'].shape[0])
        core=JointVerifier(verifier,readout,state['offset'],state['width'])
    else:
        core=reference_network(state,mode)
    core=core.cuda()
    core.load_state_dict(state)
    return core


def fit_joint_reference(normal,cache,parent,destination,mode,steps,batch,seed,lr_scale=1.):
    import json,time,subprocess
    if destination.exists():
        raise FileExistsError(destination)
    start=time.perf_counter()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    p.seed_all(seed)
    inherited,cfg=restore_reference(parent)
    template=mode in TEMPLATE_MODES
    readout,_,_,scales=load_evidence_core(p.ROOT/'assets/runs/r1-marginal-hinge/core.pt')
    continuation=(cfg['mode']=='template' and cfg['verifier_mode']=='matching' and mode in ('supported','matching'))
    if continuation:
        core=inherited
        verifier,readout=core.verifier,core.readout
        verifier.mode=mode
    elif template:
        if cfg['mode']!='joint':
            raise ValueError('Template training requires a joint R2 parent')
        verifier=TemplateVerifier(inherited.verifier,mode).cuda()
        readout=inherited.readout
        core=JointVerifier(verifier,readout,inherited.offset,inherited.width).cuda()
    else:
        verifier=inherited
        core=JointVerifier(verifier,readout,*scales[2]).cuda()
        verifier.requires_grad_(mode=='joint')
    if mode=='token-only':
        core.requires_grad_(False)
        verifier.tokens.requires_grad_(True)
    train,probe=[],[]
    for i in range(350):
        with np.load(normal/f'fit-{i:04}.npz') as sh,checked_reference(cache,'fit',i,sh) as rich:
            if rich['producer'].item()!=cfg['producer']:
                raise ValueError('Verifier producer mismatch')
            data=integration_observations(sh,scales)
            local=data[:,2:6].clip(0,1)
            spatial=sh['score'].astype(np.float64)-data[:,:2].sum(1)-local[:,0]-local[:,1:].max(1)
            target=local[:,:3].sum(1)+spatial
            (probe if i%10==9 else train).append((reference_inputs(rich),rich['ids'],data[:,:4].astype(np.float32),target.astype(np.float32)))
    def tensors(rows):
        x,j,e,y=[torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*rows)]
        return x,j.long(),e,y
    x,j,e,y=tensors(train)
    h,k,f,t=tensors(probe)
    del train,probe
    reset=mode.startswith('reset-')
    if reset:
        # Compute the normal teacher once before updating the shared verifier layers.
        with torch.no_grad():
            def teacher_surprise(samples,identities):
                return torch.cat([inherited.verifier(a,b) for a,b in zip(samples.split(4096),identities.split(4096))])
            teacher_train=teacher_surprise(x,j)
            teacher_probe=teacher_surprise(h,k)
    groups=[dict(params=readout.parameters(),lr=.0003)]
    if template:
        groups.append(dict(params=[v for n,v in verifier.named_parameters() if n!='tokens'],lr=.0001))
        if verifier.tokens.requires_grad:
            groups.append(dict(params=[verifier.tokens],lr=.0003))
    if mode=='joint':
        groups.append(dict(params=verifier.parameters(),lr=.0001))
    for group in groups:
        group['lr']*=lr_scale
    opt=torch.optim.AdamW(groups,weight_decay=.0001)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    history=[]
    @torch.no_grad()
    def diagnose(step):
        predicted=torch.cat([core(a,b,c) for a,b,c in zip(h.split(4096),k.split(4096),f.split(4096))])
        history.append(dict(step=step,probe_mse=(predicted-t).square().mean().item(),std=predicted.std().item()))
        if reset:
            pred=torch.cat([verifier(a,b) for a,b in zip(h.split(4096),k.split(4096))])
            history[-1]['teacher_probe_mae']=((pred-teacher_probe)/core.width).abs().mean().item()
            if step==0:
                import hashlib
                history[-1]['initial_output_sha256']=hashlib.sha256(predicted.cpu().numpy().tobytes()).hexdigest()
        if mode in ('supported','matching'):
            logits=torch.cat([verifier.normal_rank_logits(a,b) for a,b in zip(h.split(4096),k.split(4096))])
            best=logits==logits.max(1,keepdim=True).values
            history[-1].update(rank_nll=-logits.log_softmax(1)[:,0].mean().item(),
                               nearest_fraction=(best[:,0]/best.sum(1)).mean().item(),
                               distinct_best=(logits.max(1).values>logits.min(1).values).float().mean().item())
    diagnose(0)
    if reset:
        keys=verifier.template_keys().detach()
        if not torch.equal(keys,keys[:1].expand_as(keys)):
            raise ValueError('Identity reset retained individual keys')
    if template and not continuation and not reset:
        with torch.no_grad():
            for a,b,c in zip(h.split(4096),k.split(4096),f.split(4096)):
                if not torch.equal(core(a,b,c),inherited(a,b,c)):
                    raise ValueError('Initial template scores differ from R2')
    if template:
        initial_tokens=verifier.tokens.detach().clone()
        counts=torch.bincount(j.flatten(),minlength=len(initial_tokens))
    before=time.perf_counter()
    for step in range(1,steps+1):
        idx=torch.randint(len(x),(batch,),device='cuda',generator=gen)
        if reset:
            surprise=verifier(x[idx],j[idx])
            loss=F.mse_loss(core.integrate(surprise,e[idx]),y[idx])
            transfer_weight=.01*max(0.,1-step/(.75*steps))
            loss=loss+transfer_weight*F.smooth_l1_loss((surprise-teacher_train[idx])/core.width,
                                                       torch.zeros_like(surprise))
        else:
            loss=F.mse_loss(core(x[idx],j[idx],e[idx]),y[idx])
        if mode=='supported':
            logits=verifier.normal_rank_logits(x[idx],j[idx])
            # Order-only supervision from true normal retrieval. 0.002 gives the
            # initial four-way loss the same scale as the inherited spatial MSE.
            loss=loss-.002*logits.log_softmax(1)[:,0].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,steps//4,steps//2,steps):
            diagnose(step)
            history[-1].update(train_loss=loss.item(),readout_gradient=readout.output.weight.grad.norm().item() if mode!='token-only' else 0.)
            if template:
                with torch.no_grad():
                    keys=verifier.template_keys()
                    spectrum=torch.linalg.svdvals(keys-keys.mean(0)).square()
                    prob=spectrum/spectrum.sum()
                    history[-1].update(key_rank=(-torch.special.xlogy(prob,prob).sum()).exp().item(),
                        used_ids=int((counts>0).sum()),min_id_draws=int(counts.min()),
                        token_rms=(verifier.tokens-initial_tokens).square().mean().sqrt().item(),
                        key_rms=(keys-verifier.initial_keys).square().mean().sqrt().item(),
                        token_gradient=verifier.tokens.grad.norm().item() if verifier.tokens.requires_grad else 0.)
            if mode=='joint' or (template and mode!='token-only'):
                history[-1]['verifier_gradient']=verifier.query[0].weight.grad.norm().item()
            print(mode,history[-1],flush=True)
    if not math.isfinite(history[-1]['probe_mse']):
        raise ValueError('Nonfinite joint fit')
    destination.mkdir(parents=True,exist_ok=False)
    torch.save(dict(state=core.state_dict(),parent=parent.name,verifier_mode=mode if template else cfg['mode'],mode='template' if template else mode,producer=cfg['producer']),destination/'core.pt')
    p.write_json(destination/'fit.json',dict(revision=revision,
        mode=mode,lr_scale=lr_scale,parent=parent.name,parent_checkpoint=p.digest(parent/'core.pt'),seed=seed,steps=steps,batch=batch,
        train=len(x),probe=len(h),samples=steps*batch,passes=steps*batch/len(x),parameters=sum(v.numel() for v in core.parameters()),
        trainable=sum(v.numel() for v in core.parameters() if v.requires_grad),trace=history,
        prepare_seconds=before-start,train_seconds=time.perf_counter()-before,producer=cfg['producer'],
        peak_device_bytes=torch.cuda.max_memory_allocated()))


@torch.inference_mode()
def evaluate_references(anchor,normal,cache,destination,paths,donor_pairs=()):
    import json,subprocess,time
    start = time.perf_counter()
    destination.mkdir(parents=True,exist_ok=False)
    p.disk_check(600_000_000+(120_000_000*len(paths) if donor_pairs else 0),destination)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    cores, fits = {},{}
    for path in paths:
        core,_=restore_reference(path)
        if isinstance(core,JointVerifier):
            scales=evidence_scales()
            if donor_pairs and isinstance(core.verifier,TemplateVerifier):
                core.verifier.materialize_keys()
        name = path.name.removeprefix('r2-')
        if name in cores:
            raise ValueError('Duplicate candidate name')
        cores[name] = core.eval()
        fits[name] = dict(**json.loads((path/'fit.json').read_text()),checkpoint=p.digest(path/'core.pt'))
    main = next(iter(cores))
    joint_primary=isinstance(cores[main],JointVerifier)
    cross = isinstance(cores[main],CrossModalVerifier)
    if any(isinstance(c,CrossModalVerifier)!=cross for c in cores.values()):
        raise ValueError('Compare cross-modal E replacements in a separate group')
    intervention_name='cross_donor' if cross else 'template_donor'
    if donor_pairs and (not all(isinstance(c,JointVerifier) for c in cores.values())
                        or any(n not in cores for pair in donor_pairs for n in pair)):
        raise ValueError('Paired donors require named joint cores from the evaluation list')
    def label_for(name,kind):
        return f'{name}_{kind}' if donor_pairs else kind
    recipients=list(cores) if donor_pairs else ([main] if joint_primary else [])
    donor_owner={label_for(n,kind):n for n in recipients for kind in ('donor','template_donor')}
    control_paths=[('r1','r1-marginal-hinge')]
    if isinstance(getattr(cores[main],'verifier',None),TemplateVerifier):
        control_paths.append(('r1-repeat','r1-marginal-repeat'))
    else:
        control_paths.extend([('r1joint','r1-hinge'),('r1transfer','r1-transfer')])
    controls={name:load_evidence_core(p.ROOT/'assets/runs'/path/'core.pt') for name,path in control_paths}
    has_joint=any(isinstance(core,JointVerifier) for core in cores.values())
    def read_evidence(sh):
        return torch.from_numpy(integration_observations(sh,scales)[:,:4].astype(np.float32)).cuda()
    def predict(role,i,sh,e=None):
        if has_joint and e is None:
            e=read_evidence(sh)
        with checked_reference(cache,role,i,sh) as rich:
            if any(f['producer']!=rich['producer'].item() for f in fits.values()):
                raise ValueError('Rich observation producer changed since fitting')
            x = torch.as_tensor(reference_inputs(rich),device='cuda')
            center=torch.from_numpy(rich['center']).cuda() if cross else None
            j = torch.as_tensor(rich['ids'].astype(np.int64),device='cuda')
            cls = torch.as_tensor(rich['semantic'].astype(np.int64),device='cuda')
        bands = ConditionalReferences.range_band(x[:,-5])
        perm = paired_context_permutation(torch.zeros_like(cls),cls,bands)
        outputs = {}
        for name,core in cores.items():
            if isinstance(core,CrossModalVerifier):
                for intervention in ([name,'donor',intervention_name] if name==main else [name]):
                    values=[]
                    for ix in torch.arange(len(j),device='cuda').split(4096):
                        context=x[ix,:-4]
                        if intervention=='donor':
                            context[:,:-1]=x[perm[ix],:-5]
                        opposite=center[perm[ix]] if intervention==intervention_name else center[ix]
                        values.append(core.energy(context,center[ix],opposite).mean(1))
                    outputs[intervention]=torch.cat(values).cpu().numpy()
                continue
            if isinstance(core,JointVerifier):
                raw_c=torch.cat([core.verifier(a,b) for a,b in zip(x.split(4096),j.split(4096))])
                outputs[name]=torch.cat([core.integrate(a,b) for a,b in zip(raw_c.split(4096),e.split(4096))]).cpu().numpy()
                if name in recipients:
                    if role=='calibration':
                        outputs[label_for(name,'recipient')]=raw_c.cpu().numpy()
                    for label in ('donor','template_donor'):
                        values=[]
                        for ix in torch.arange(len(x),device='cuda').split(4096):
                            a,b=x[ix],j[ix]
                            if label=='donor':
                                a[:,:-5]=x[perm[ix],:-5]
                            elif label=='template_donor':
                                b=j[perm[ix]]
                            values.append(core.verifier(a,b))
                        outputs[label_for(name,label)]=torch.cat(values).cpu().numpy()
                continue
            outputs[name] = torch.cat([core(a,b) for a,b in zip(x.split(4096),j.split(4096))]).cpu().numpy()
            if name==main:
                for intervention in ('donor','template_donor'):
                    chunks=[]
                    for ix in torch.arange(len(j),device='cuda').split(4096):
                        a,b = x[ix],j[ix]
                        if intervention=='donor':
                            a[:,:-5] = x[perm[ix],:-5]
                        else:
                            b = j[perm[ix]]
                        chunks.append(core(a,b))
                    outputs[intervention] = torch.cat(chunks).cpu().numpy()
        return outputs
    tables={}
    for i in CAL_FRAMES:
        with np.load(normal/f'calibration-{i:04}.npz') as sh:
            outputs=predict('calibration',i,sh)
            for name,v in dict(parent=sh['E' if cross else 'C'],**outputs).items():
                if not isinstance(cores.get(name),JointVerifier):
                    tables.setdefault(name,[]).append(v[sh['eligible']])
            publish_shard(destination/f'cal-{i}.npz',outputs)
    tables = {k:np.sort(np.concatenate(v)) for k,v in tables.items()}
    # Store only the knots needed to reproduce the zero-inflated clipped parent.
    parent=tables.pop('parent')
    positions=np.r_[0,np.flatnonzero(np.diff(parent))+1]
    maps={}
    recipient_tables={n:tables.pop(label_for(n,'recipient')) for n in recipients}
    for name,values in tables.items():
        if name in donor_owner:
            recipient=recipient_tables[donor_owner[name]]
            changed=np.r_[0,np.flatnonzero(np.diff(recipient))+1]
            maps[name]=(values[changed],recipient[changed])
            continue
        knots=values[positions]
        # searchsorted(right) must include the last tied knot at inference.
        maps[name]=(knots,parent[positions])
    del tables,parent,recipient_tables
    np.savez(destination/'scales.npz',**{name:np.stack(v) for name,v in maps.items()})
    recipient_labels={label_for(n,'recipient') for n in recipients}
    def contributions(role,i,raw,sh):
        e=read_evidence(sh) if has_joint else None
        if role=='calibration':
            path=destination/f'cal-{i}.npz'
            with np.load(path) as saved:
                outputs=dict(saved)
            path.unlink()
        else:
            outputs=predict(role,i,sh,e)
        base=sh['E'].astype(np.float64)
        local={}
        for name,raw_score in outputs.items():
            if name in recipient_labels:
                continue
            if name in donor_owner:
                # Normal-rank match raw C before the nonlinear readout, leaving
                # the recipient's D, E and their readout branches untouched.
                table,levels=maps[name]
                v=levels[(table.searchsorted(raw_score,side='right')-1).clip(min=0)]
                z=torch.as_tensor(v,device='cuda')
                local[name]=torch.cat([cores[donor_owner[name]].integrate(a,b) for a,b in zip(z.split(4096),e.split(4096))]).cpu().numpy().astype(np.float64)
                continue
            if isinstance(cores.get(name),JointVerifier):
                local[name]=raw_score.astype(np.float64)
                continue
            knots,levels=maps[name]
            c=levels[(knots.searchsorted(raw_score,side='right')-1).clip(min=0)]
            local[name]=sh['D']+(c.astype(np.float64)+sh['C'] if cross else base+c)
        for name,core in controls.items():
            local[name]=neural_local(sh,core)['learned']
        return local
    donor_names=tuple(donor_owner) if joint_primary else ('donor',intervention_name)
    names=(*cores,*donor_names,*controls)
    meta=dict(mode='reference',fits=fits,main=main,calibration_fit_seconds=time.perf_counter()-start,
              launch_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              strict_comparators=list(names),primary=main,donor_pairs=donor_pairs)
    confirm_ec(anchor,normal,destination,contributions,meta,start,'local',names)


class ReferenceModel(AdditiveModel):
    """Shape-free scoring with the selected R2 verifier replacing its archived operation."""
    def joint_excess(self,values,sample,encoded):
        rows=np.arange(len(values))
        context=neighbor_design(sample,encoded,rows).astype(np.float32)
        xyzi=sample['xyzi'].detach().cpu().numpy()
        physical=xyzi[:,2:4]
        moments=np.column_stack((physical,physical**2))
        neighborhood=np.column_stack([surrounding_context(xyzi[:,:3],moments,width,rows)[0]
                                      for width in (.75,2.25)])
        ids=encoded['joint_references']
        ranges=sample['xyzi'][:,:3].norm(dim=1)
        verifier=self.core.verifier if isinstance(self.core,JointVerifier) else self.core
        distances=np.zeros((len(rows),ids.shape[1]))
        if isinstance(verifier,ReferenceVerifier):
            memory=self.joint_memory
            joint=self.joint_features(encoded['appearance'],encoded['geometry'])
            transformed=((joint.double().cpu()-memory.center.cpu())/memory.scale.cpu()) @ memory.transform.cpu()
            bank=memory.bank.cpu()
            distances=torch.cat([(q[:,None]-bank[j]).norm(dim=2) for q,j in
                                 zip(transformed.split(4096),ids.cpu().split(4096))]).numpy()
        x=torch.as_tensor(reference_inputs(dict(context=context,physical=neighborhood,ranges=ranges.cpu().numpy(),
                                                distances=distances)),device=values.device)
        center=torch.cat([F.normalize(encoded[k],dim=1) for k in ('appearance','geometry')],dim=1)
        if isinstance(self.core,CrossModalVerifier):
            pred=torch.cat([self.core.energy(a[:,:-4],b).mean(1) for a,b in zip(x.split(4096),center.split(4096))])
            knots,levels=self.normal_map
            e=torch.from_numpy(levels[(knots.searchsorted(pred.cpu().numpy(),side='right')-1).clip(min=0)]).to(values.device)
            semantic=torch.as_tensor(context,device=values.device)
            surprise=torch.cat([self.conditional.surprise(c,r,j) for c,r,j in
                                zip(semantic.split(8192),ranges.split(8192),ids.split(8192))])
            return SERVE.joint_excess(self,values,sample,encoded)+(e.double()+normal_excess(surprise,self.conditional.quantiles))
        error=self.neighbor_residual(context,center)
        if isinstance(self.core,JointVerifier):
            d=(values[:,3]-self.score_quantiles[3,3])/(self.score_quantiles[3,2]-self.score_quantiles[3,0])
            e=(error-self.neighbor_quantiles[3])/(self.neighbor_quantiles[2]-self.neighbor_quantiles[0])
            # Each marginal shift sees only its own channel. A/G never enter these three branches.
            z=torch.stack((torch.zeros_like(d),torch.zeros_like(d),d,e),1).float()
            return torch.cat([self.core(a,b,c) for a,b,c in zip(x.split(4096),ids.split(4096),z.split(4096))]).double()
        pred=torch.cat([self.core(a,b) for a,b in zip(x.split(4096),ids.split(4096))]).cpu().numpy()
        knots,levels=self.normal_map
        c=torch.from_numpy(levels[(knots.searchsorted(pred,side='right')-1).clip(min=0)]).to(values.device)
        return SERVE.joint_excess(self,values,sample,encoded)+(normal_excess(error,self.neighbor_quantiles).double()+c)


def load_reference_model(path,scales,checkpoint):
    import json
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=ReferenceModel().cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    if p.digest(checkpoint)!=p.paper_config()['model_sha256']:
        raise ValueError('Reference learner expects the retained frozen host')
    model.include_shape=False
    del model.fine_support
    model.core,_=restore_reference(path)
    if isinstance(model.core,JointVerifier) and isinstance(model.core.verifier,TemplateVerifier):
        model.core.verifier.materialize_keys()
    if not isinstance(model.core,CrossModalVerifier):
        del model.conditional
    if not isinstance(model.core,JointVerifier):
        name=path.name.removeprefix('r2-')
        if scales is None:
            raise ValueError('This verifier requires --reference-scales from its matched normal calibration')
        report=json.loads((scales.parent/'result.json').read_text())
        if report['fits'][name]['checkpoint']!=p.digest(path/'core.pt'):
            raise ValueError('Normal scale map belongs to another verifier')
        with np.load(scales) as archive:
            model.normal_map=archive[name]
    return model.eval()


@torch.inference_mode()
def check_template_models(anchor,normal,cache,destination,paths):
    """Check shortlist weights on normal scans and deployed point scores against rich-cache replay."""
    import resource,time
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    held=[]
    nearest=np.zeros(512,np.int64)
    memberships=np.zeros_like(nearest)
    for i in range(350):
        with np.load(normal/f'fit-{i:04}.npz') as sh,checked_reference(cache,'fit',i,sh) as rich:
            ids=rich['ids']
            if i%10!=9:
                nearest+=np.bincount(ids[:,0],minlength=len(nearest))
                memberships+=np.bincount(ids.flatten(),minlength=len(nearest))
                continue
            x=torch.as_tensor(reference_inputs(rich),device='cuda')
            cls=torch.as_tensor(rich['semantic'].astype(np.int64),device='cuda')
            donor=paired_context_permutation(torch.zeros_like(cls),cls,ConditionalReferences.range_band(x[:,-5]))
            held.append((x,torch.as_tensor(ids.astype(np.int64),device='cuda'),x[donor]))
    h,k,donor=[torch.cat(v) for v in zip(*held)]
    def top_one(logits):
        tied=logits==logits.max(1,keepdim=True).values
        return (tied[:,0]/tied.sum(1)).mean().item()
    propensity=torch.as_tensor(nearest/memberships.clip(min=1),device='cuda')
    dataset=p.Scans(p.screen_population())
    report={}
    for path in paths:
        core,cfg=restore_reference(path)
        parent=path.parent/cfg['parent'] if cfg['mode']=='template' else path
        base,base_cfg=restore_reference(parent)
        if base_cfg['mode']=='template':
            base,_=restore_reference(parent.parent/base_cfg['parent'])
        weights,reference=[],[]
        for a,b in zip(h.split(4096),k.split(4096)):
            weights.append(core.verifier.relations(a,b)[2])
            reference.append(base.verifier.relations(a,b)[2])
        w=torch.cat(weights)
        prior=torch.cat(reference)
        mass=torch.bincount(k.flatten(),weights=w.flatten(),minlength=512)/len(w)
        record=dict(checkpoint=p.digest(path/'core.pt'),normal_queries=len(w),
                    argmax_agreement=(w.argmax(1)==prior.argmax(1)).float().mean().item(),
                    mean_weight_tv=(w-prior).abs().sum(1).mean().item()*.5,
                    mean_entropy=(-torch.special.xlogy(w,w)).sum(1).mean().item(),
                    effective_ids=(-torch.special.xlogy(mass,mass)).sum().exp().item(),
                    frames=[])
        if hasattr(core.verifier,'semantic_query'):
            record['normal_nearest']={'identity_frequency':top_one(propensity[k])}
            for label,inputs in [('recipient',h),('context_donor',donor)]:
                # These logits consume only semantic and physical neighborhoods.
                logits=torch.cat([core.verifier.normal_rank_logits(a,b) for a,b in zip(inputs.split(4096),k.split(4096))])
                record['normal_nearest'][label]=dict(fraction=top_one(logits),
                    nll=-logits.log_softmax(1)[:,0].mean().item())
        model=load_reference_model(path,None,p.ROOT/'model.pt')
        record['live_core_parameters']=sum(v.numel() for v in model.core.parameters())
        record['live_core_buffers']=sum(v.numel() for v in model.core.buffers())
        for i in (0,96,191):
            raw=dataset[i]
            sample=p.to_device(p.voxelize(raw['xyzi']),'cuda')
            with np.load(anchor/f'{i:04}.npz') as sh,np.load(anchor/'support'/f'{i:04}.npz') as support,checked_reference(cache,'dev',i,sh) as rich:
                x=torch.as_tensor(reference_inputs(rich),device='cuda')
                ids=torch.as_tensor(rich['ids'].astype(np.int64),device='cuda')
                e=torch.as_tensor(integration_observations(sh,evidence_scales())[:,:4].astype(np.float32),device='cuda')
                local=torch.cat([core(a,b,c) for a,b,c in zip(x.split(4096),ids.split(4096),e.split(4096))])
                replay=(sh['A']+sh['G']+spatial_median(local.double().cpu().numpy(),support['support'])).astype(np.float32)
                if not np.array_equal(sh['slots'],raw['slots']):
                    raise ValueError('Dev point order changed')
                times=[]
                for repeat in range(3):
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    live=model.predict(sample)
                    torch.cuda.synchronize()
                    if repeat:
                        times.append(time.perf_counter()-start)
                    if not (np.array_equal(live['score'].cpu().numpy(),replay)
                            and np.array_equal(live['semantic'].cpu().numpy(),sh['semantic'])):
                        raise ValueError(f'Live template scores or native semantics differ on frame {i}')
                if i==0:
                    expected=np.zeros(raw['slot_count'],dtype=np.float32)
                    expected[raw['slots']]=replay
                    if not np.array_equal(predict(model,p.data_path(dataset.records[i]['scan'])),expected):
                        raise ValueError('Single-scan prediction changed native slot scores')
                    record['checked_native_slots']=len(expected)
                record['frames'].append(dict(index=i,observed=len(replay),seconds=times))
        report[path.name]=record
        print(f'Verified native scores, semantics and slots for {path.name}',flush=True)
    p.write_json(destination,dict(models=report,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def anchor_diagnostics(directory):
    """Evaluate fixed A/G controls and describe verifier overlap on the same official point identities."""
    labels = np.load(directory/'labels.npy', mmap_mode='r')
    original = np.load(directory/'scores.npy', mmap_mode='r')
    positive = labels == 1
    controls = {k:np.empty(len(labels),np.float64) for k in 'AG'}
    overlap = np.empty(len(labels), np.uint8)
    data = p.Scans(p.screen_population())
    ranges, instances, scan_ids = [], [], []
    offset = 0
    for i in range(len(data)):
        raw = data[i]
        with np.load(directory / f'{i:04}.npz') as sh:
            good = raw['targets'] >= 0
            stop = offset+good.sum()
            if not np.array_equal(sh['slots'], raw['slots']) or not np.array_equal(labels[offset:stop],raw['targets'][good]):
                raise ValueError("Misaligned anchor diagnostics")
            for key in controls:
                controls[key][offset:stop] = sh[key][good]
            overlap[offset:stop] = np.sum([sh[k][good]>0 for k in 'ECL'],axis=0)
            mask = raw['targets'] == 1
            ranges.append(np.linalg.norm(raw['xyzi'][mask,:3],axis=1))
            instances.append(raw['instance'][mask])
            scan_ids.append(np.full(mask.sum(),i))
            offset = stop
    r = np.concatenate(ranges)
    ids = np.column_stack((np.concatenate(scan_ids),np.concatenate(instances)))
    valid_id = ids[:,1] > 0
    controls['A+G'] = controls['A'] + controls['G']
    stats = {}
    for name, x in dict(controls, original=original).items():
        metrics = p.rank_metrics(x[~positive],x[positive])
        cutoff = fpr_cutoff(x,labels)
        hits = x[positive] > cutoff
        stats[name] = dict(metrics=metrics, recovered=int(hits.sum()), false_alarms=int((x[~positive]>cutoff).sum()),
                           median_range_detected_m=float(np.median(r[hits])) if hits.any() else None,
                           median_range_missed_m=float(np.median(r[~hits])) if (~hits).any() else None,
                           instances_with_hit=len(np.unique(ids[valid_id & hits],axis=0)),
                           total_nonzero_instances=len(np.unique(ids[valid_id],axis=0)))
    p.write_json(directory/'controls.json',dict(readouts=stats, verifier_active_count={
        k:np.bincount(overlap[mask],minlength=4).tolist() for k,mask in [('normal',~positive),('anomaly',positive)]}))



R4_RUNS = p.ROOT / 'assets/runs'
SQUEEZE_REVISION = '99b827f0228ff0e997473ac8e2cecbaa4af7d7c7'


class SqueezeHost(nn.Module):
    """Use the checkpoint's native projection, decoder, classifier and pixel inverse."""
    def __init__(self):
        import subprocess, sys, tarfile, yaml
        super().__init__()
        source = R4_RUNS/'lidar-bonnetal'
        if (subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()!=SQUEEZE_REVISION
                or subprocess.check_output(['git','-C',source,'diff','HEAD','--','train'])):
            raise ValueError('SqueezeSeg source differs from the verified author release')
        sys.path.insert(0,str(source/'train'))
        from common.laserscan import LaserScan
        from backbones.squeezeseg import Backbone
        from tasks.semantic.decoders.squeezeseg import Decoder
        archive = R4_RUNS/'readiness/squeezeseg.tar.gz'
        if p.digest(archive)!='c07213a246ccf1dedd3cc0b3b76b365a7f14c982c5d165e3e1b9a7eddf5379ea':
            raise ValueError('SqueezeSeg archive changed')
        import io
        with tarfile.open(archive) as tar:
            def member(name):
                return tar.extractfile('squeezeseg/'+name).read()
            cfg=yaml.safe_load(member('arch_cfg.yaml'))
            self.labels=yaml.safe_load(member('data_cfg.yaml'))
            if any(self.labels['learning_map'][k]!=v+1 for k,v in p.STU_NORMAL_SEMANTICS.items()):
                raise ValueError('Incompatible fine semantic vocabulary')
            if any(o['use'] for o in cfg['post'].values()):
                raise ValueError('Unsupported native postprocessing')
            self.sensor=cfg['dataset']['sensor']
            self.encoder=Backbone(cfg['backbone'])
            h,w=(self.sensor['img_prop'][k] for k in ('height','width'))
            self.scan=LaserScan(True,h,w,self.sensor['fov_up'],self.sensor['fov_down'])
            _,skips=self.encoder.eval()(torch.zeros(1,5,h,w))
            self.decoder=Decoder(cfg['decoder'],skips,cfg['backbone']['OS'],self.encoder.get_last_depth())
            self.head=nn.Sequential(nn.Dropout2d(cfg['head']['dropout']),nn.Conv2d(self.decoder.get_last_depth(),20,3,padding=1))
            for m,name in ((self.encoder,'backbone'),(self.decoder,'segmentation_decoder'),(self.head,'segmentation_head')):
                m.load_state_dict(torch.load(io.BytesIO(member(name)),map_location='cpu',weights_only=True),strict=True)
        self.requires_grad_(False).eval().cuda()

    def project(self,xyzi):
        s=self.scan
        s.set_points(xyzi[:,:3],xyzi[:,3])
        frame=torch.from_numpy(np.concatenate((s.proj_range[None],s.proj_xyz.transpose(2,0,1),s.proj_remission[None])))
        mean,std=(torch.tensor(self.sensor[k])[:,None,None] for k in ('img_means','img_stds'))
        return ((frame-mean)/std*torch.from_numpy(s.proj_mask)).unsqueeze(0).cuda()

    def forward(self,xyzi):
        x=self.project(xyzi)
        z,skips=self.encoder(x)
        features=self.decoder(z,skips)
        logits=self.head(features)
        y,x=(torch.from_numpy(v).long().cuda() for v in (self.scan.proj_y,self.scan.proj_x))
        return features[0,:,y,x].T.contiguous(),logits[0,:,y,x].T.contiguous()


def complementary_view(sample):
    # A half-turn around the sensor preserves range, height and point identity.
    # Revoxelize the rotated returns with the same native preprocessing.
    rotated = sample['xyzi'].detach().cpu().numpy().copy()
    rotated[:, :2] *= -1
    # A half-cell shift exposes a complementary grouping of the same returns.
    # Use it for the opposite heading in both teacher fitting and inference.
    view = voxelize(rotated, lattice_phase=.5)
    # Average over the observed returns in each complementary voxel.
    # Keep the original per-return coordinates, inverse map, and query identities.
    pointer = view['pointer'].numpy()
    ordered = rotated[view['order'].numpy()].astype(np.float64)
    means = np.add.reduceat(ordered, pointer[:-1], axis=0) / np.diff(pointer)[:, None]
    view['voxel_xyzi'] = torch.from_numpy(means.astype(np.float32))
    return to_device(view, sample['xyzi'].device)


def lite_interface(host,xyzi):
    sample=p.to_device(p.voxelize(xyzi),'cuda')
    # Native-view decoded features precede the host-specific detail embedding.
    feature=host.backbone_features(sample)
    energy=host.feature_energy(host.appearance_features(sample,feature))
    alternate=complementary_view(sample)
    second=host.feature_energy(host.features(alternate))
    use=SERVE.semantic_ambiguity(second)<SERVE.semantic_ambiguity(energy)
    return feature, -torch.where(use[:,None],second,energy)


def raw_patch(xyzi,rows):
    # Four actual neighbors and the query share one point MLP. Each token
    # carries relative XYZ, native remission, height and range of the query.
    near,_=other_neighbors(xyzi[:,:3],4)
    ids=np.column_stack((rows,near[rows]))
    points=xyzi[ids].copy()
    points[:,:,:3]-=xyzi[rows,None,:3]
    center=xyzi[rows,:3]
    loc=np.column_stack((center[:,2],np.linalg.norm(center,axis=1)/50))
    return np.concatenate((points,np.broadcast_to(loc[:,None],(*ids.shape,2))),axis=2)


@torch.inference_mode()
def interface_cache(destination):
    import inspect,hashlib,time
    before=time.perf_counter()
    fit=p.stu_normal_split()[0].records
    lite=load_model(p.ROOT/'model.pt').appearance
    squeeze=SqueezeHost()
    source=hashlib.sha256(''.join(inspect.getsource(v) for v in
        (lite_interface,complementary_view,raw_patch,other_neighbors,SqueezeHost,interface_cache)).encode()).hexdigest()
    checkpoint=p.digest(p.ROOT/'model.pt')
    if checkpoint!=p.paper_config()['model_sha256']:
        raise ValueError('LitePT weights changed')
    parents=[restore_reference(R4_RUNS/f'r3-matching-{seed}')[0].eval() for seed in (206,207)]
    parent_hash=[p.digest(R4_RUNS/f'r3-matching-{seed}/core.pt') for seed in (206,207)]
    scales=evidence_scales()
    destination.mkdir(exist_ok=True,parents=True)
    for i,rec in enumerate(fit[:350]):
        if i%25==0:
            p.disk_check((350-i)*4_500_000+20_000_000,destination)
        path=destination/f'fit-{i:04}.npz'
        normal=R4_RUNS/'normal-192'/path.name
        richpath=R4_RUNS/'r2-observations'/path.name
        identity=dict(scan=rec['scan_sha256'],normal=p.digest(normal),rich=p.digest(richpath),
                      source=source,parents=parent_hash,checkpoint=checkpoint)
        if path.exists():
            with np.load(path) as sh:
                if any(not np.array_equal(sh[k],v) for k,v in identity.items()):
                    raise ValueError(f'Stale interface evidence at {path}')
            continue
        raw=p.read_normal_record(rec)
        with np.load(normal) as sh, checked_reference(R4_RUNS/'r2-observations','fit',i,sh) as rich:
            rows=assignment_rows('fit',i,rec,raw,sh,checkpoint,p.producer_source())
            a,logit=lite_interface(lite,raw['xyzi'])
            b,second=squeeze(raw['xyzi'])
            if not np.array_equal(logit.argmax(1)[rows].cpu(),rich['semantic']):
                raise ValueError('Native LitePT output changed')
            if i==0:
                check_squeeze_native(squeeze,raw,second,destination)
            x=torch.from_numpy(reference_inputs(rich)).cuda()
            ids=torch.from_numpy(rich['ids'].astype(np.int64)).cuda()
            z=torch.from_numpy(integration_observations(sh,scales)[:,:4].astype(np.float32)).cuda()
            y=torch.stack([c(x,ids,z)+z[:,:2].sum(1) for c in parents],1)
            publish_shard(path,dict(**identity,slots=sh['slots'],lite=a[rows].cpu().numpy(),
                squeeze=b[rows].cpu().numpy(),patch=raw_patch(raw['xyzi'],rows),target=y.cpu().numpy(),ids=rich['ids'][:,0]))
        if i%25==0:
            print('interface normal',i,round(time.perf_counter()-before,2),flush=True)


def check_squeeze_native(host,raw,logits,destination):
    from tasks.semantic.dataset.kitti.parser import SemanticKitti
    import tempfile
    xyzi=raw['xyzi']
    with tempfile.TemporaryDirectory() as temp:
        scans=Path(temp)/'sequences/00/velodyne'
        scans.mkdir(parents=True)
        xyzi.tofile(scans/'000000.bin')
        official=SemanticKitti(temp,[0],host.labels['labels'],host.labels['color_map'],
            host.labels['learning_map'],host.labels['learning_map_inv'],host.sensor,gt=False)[0]
        image=official[0][None].cuda()
        z,skips=host.encoder(image)
        native=host.head(host.decoder(z,skips)).softmax(1)[0].argmax(0)
        x,y=(official[j][:len(xyzi)].cuda() for j in (6,7))
        if not (torch.equal(image,host.project(xyzi)) and torch.equal(native[y,x],logits.argmax(1))):
            raise ValueError('SqueezeSeg native projection or unprojection changed')
        pixels=torch.unique(y*image.shape[-1]+x).numel()
        pitch=np.rad2deg(np.arcsin(xyzi[:,2]/np.linalg.norm(xyzi[:,:3],axis=1)))
        pred=logits.argmax(1).cpu().numpy()
        labeled=raw['allowed'].sum(1)==1
        p.write_json(destination/'squeeze-probe.json',dict(scan='206/000000',returns=len(xyzi),pixels=pixels,
            clipped=int(((pitch>3)|(pitch< -25)).sum()),ignore_predictions=int((pred==0).sum()),
            fine_labeled=int(labeled.sum()),fine_correct=int((pred[labeled]==1+raw['allowed'][labeled].argmax(1)).sum()),
            remission_quantiles=np.quantile(xyzi[:,3],[0,.5,.99,1]).tolist(),source=SQUEEZE_REVISION))



INTERFACE_MODES=('joint','fixed','blind','unguided','appearance','geometry','transfer','legacy','replace-a','replace-g',
                 'extended','absolute','latent')


class InterfaceCore(nn.Module):
    """Predict normal compatibility from two query tokens and four explained identities."""
    def __init__(self,mean,scale,centers,keys,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mean',mean)
        self.register_buffer('scale',scale)
        self.register_buffer('centers',centers)
        self.keys=nn.Parameter(keys,requires_grad=mode!='fixed')
        self.adapter=mlp(len(mean),64,64)
        self.points=mlp(6,32,64)
        self.match=mlp(4*64+1,64,2)
        self.readout=mlp(64*2+3,64,1)
        if mode=='absolute':
            self.support_weight=nn.Parameter(torch.zeros(()))

    def fit_support(self,a,patch,ids):
        # Within-identity scatter defines directions of normal variability.
        # Preserve absolute radii in each modality before combining identities.
        coordinates=torch.cat((a,self.patch_coordinates(patch)),1)
        order=ids.argsort(stable=True)
        ptr=F.pad(ids.bincount(minlength=len(self.keys)).cumsum(0),(1,0))
        centers=segment_csr(coordinates[order].double(),ptr,reduce='mean')
        matrices=[]
        for left,right in ((0,a.shape[1]),(a.shape[1],coordinates.shape[1])):
            scatter=centers.new_zeros(right-left,right-left)
            for ix in torch.arange(len(a),device=a.device).split(16384):
                residual=coordinates[ix,left:right].double()-centers[ids[ix],left:right]
                scatter+=residual.T@residual
            covariance=scatter/len(a)
            std=covariance.diag().sqrt().clamp_min(.0001)
            corr=covariance/std[:,None]/std
            eye=torch.eye(len(std),device=a.device,dtype=corr.dtype)
            transform=torch.linalg.solve_triangular(torch.linalg.cholesky(.95*corr+.05*eye),eye,upper=False).T
            matrices.append(transform/std[:,None])
        transform=torch.block_diag(*matrices)
        self.register_buffer('support_transform',transform.float())
        self.register_buffer('support_bank',(centers@transform).float())

    @staticmethod
    def patch_coordinates(patch):
        neighbors=patch[:,1:]
        return torch.cat((neighbors[:,:,:3].abs().mean(1),neighbors[:,:,:3].abs().amax(1),
                          patch[:,0,3:],neighbors[:,:,3].mean(1,keepdim=True)),1)

    def radii(self,a,patch):
        x=torch.cat((a,self.patch_coordinates(patch)),1)@self.support_transform
        width=a.shape[1]
        return (torch.cdist(x[:,:width],self.support_bank[:,:width])/math.sqrt(width),
                torch.cdist(x[:,width:],self.support_bank[:,width:])/math.sqrt(x.shape[1]-width))

    def forward(self,a,patch,donor=None):
        z=(a-self.mean)/self.scale
        # Distances in native standardized appearance coordinates anchor absolute
        # support even when all candidates are poor. The geometric branch has
        # its own learned identity support and sees no appearance observations.
        q=self.adapter(z)
        g=self.points(patch).amax(1)
        d=torch.cdist(z,self.centers).square()/z.shape[1]
        if self.mode in ('geometry','replace-g'):
            q=torch.zeros_like(q)
            d=torch.zeros_like(d)
        if self.mode in ('appearance','replace-a'):
            g=torch.zeros_like(g)
        if self.mode in ('absolute','latent'):
            da,dg=self.radii(a,patch)
            d=(da+dg)*.5
        logits=(q+g)@self.keys.T/8-d
        ids=logits.topk(4,dim=1).indices
        if donor is not None:
            ids=donor
        distances=d.gather(1,ids)
        if self.mode=='unguided':
            distances=torch.zeros_like(distances)
        if self.mode in ('blind','unguided'):
            # Same selector and absolute distances. Rank tokens cannot tell the
            # compatibility MLP which normal exemplar produced a distance.
            ids=torch.arange(4,device=q.device).expand_as(ids)
        return self.compatibility(q,g,ids,distances),logits,ids

    def compatibility(self,q,g,ids,distances):
        keys=self.keys[ids]
        pair=self.match(torch.cat((q[:,None]*keys,g[:,None]*keys,q[:,None]-keys,
                                   g[:,None]-keys,distances[:,:,None]),2))
        value,weight=pair.unbind(2)
        summary=torch.stack(((value*weight.softmax(1)).sum(1),value.mean(1),distances.amin(1)),1)
        score=self.readout(torch.cat((q,g,summary),1)).flatten()
        if self.mode=='absolute':
            # A positive absolute-support term survives normalization in the
            # learned MLP. Both constituent radii name the same plausible ID.
            score=score+F.softplus(self.support_weight)*distances.amin(1)
        return score


def interface_training(cache,host,legacy):
    shards=[[],[]]
    parent_hash=[p.digest(R4_RUNS/f'r3-matching-{seed}/core.pt') for seed in (206,207)]
    records=p.stu_normal_split()[0].records
    source=None
    for i in range(350):
        name=f'fit-{i:04}.npz'
        with np.load(cache/name) as sh:
            if source is None:
                source=sh['source'].item()
            if (sh['scan'].item()!=records[i]['scan_sha256'] or sh['source'].item()!=source
                    or not np.array_equal(sh['parents'],parent_hash)):
                raise ValueError('Mixed fitting populations or producers')
            a=sh[host]
            if legacy:
                with np.load(R4_RUNS/'r2-observations'/name) as rich:
                    if not np.array_equal(sh['slots'],rich['slots']):
                        raise ValueError('Legacy center slots changed')
                    a=rich['center'][:,:48]
            with np.load(R4_RUNS/'normal-192'/name) as normal:
                if not np.array_equal(sh['slots'],normal['slots']):
                    raise ValueError('Normal replacement target slots changed')
                target=np.column_stack((sh['target'],normal['A'],normal['G'])).astype(np.float32)
            shards[int(i%10==9)].append((a,sh['patch'],sh['ids'].astype(np.int64),target))
    return [tuple(torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*group)) for group in shards],source


def fit_interface(cache,host,seed,modes,steps,batch,destination):
    import time,subprocess
    if not set(modes)<=set(INTERFACE_MODES) or (('legacy' in modes) and (host!='lite' or len(modes)!=1)):
        raise ValueError('Legacy inputs require a separate LitePT fit')
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    before=time.perf_counter()
    ((a,g,ids,y),(ha,hg,hid,hy)),source=interface_training(cache,host,modes==['legacy'])
    mean=a.mean(0)
    scale=a.std(0).clamp_min(.01)
    # Sorting makes classwise sums deterministic on CUDA. Each ID denotes
    # the same fitted normal event for both hosts; no development labels enter.
    order=ids.argsort(stable=True)
    counts=ids.bincount(minlength=512)
    if not counts.all():
        raise ValueError('Unobserved R3 template')
    centers=segment_csr(a[order].double(),F.pad(counts.cumsum(0),(1,0)),reduce='mean').float()
    centers=(centers-mean)/scale
    parent=R4_RUNS/f'r3-matching-{seed}'
    inherited,_=restore_reference(parent)
    keys=inherited.verifier.template_keys().detach()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    targets,probe_targets=y,hy
    prep=time.perf_counter()-before
    for mode in modes:
        column={'replace-a':2,'replace-g':3}.get(mode,seed-206)
        y,hy=targets[:,column],probe_targets[:,column]
        path=destination/f'{host}-{mode}-{seed}'
        if path.exists():
            raise FileExistsError(path)
        p.seed_all(seed)
        core=InterfaceCore(mean,scale,centers,keys.clone(),mode).cuda()
        if mode in ('absolute','latent'):
            core.fit_support(a,g,ids)
        opt=torch.optim.AdamW(core.parameters(),lr=.0006,weight_decay=.0001)
        gen=torch.Generator(device='cuda').manual_seed(seed)
        start=time.perf_counter()
        trace=[]
        for step in range(steps+1):
            if step in (0,256,steps//2,steps):
                with torch.no_grad():
                    sq,correct=0.,0
                    for ix in torch.arange(len(ha),device='cuda').split(2048):
                        score,logits,_=core(ha[ix],hg[ix])
                        sq+=(score-hy[ix]).square().sum().item()
                        correct+=(logits.argmax(1)==hid[ix]).sum().item()
                    trace.append(dict(step=step,mse=sq/len(ha),accuracy=correct/len(ha)))
                if step==steps:
                    break
            ix=torch.randint(len(a),(batch,),generator=gen,device='cuda')
            score,logits,_=core(a[ix],g[ix])
            loss=F.mse_loss(score,y[ix])
            if mode!='transfer':
                loss=loss+.1*F.cross_entropy(logits,ids[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(),5.)
            opt.step()
        if not all(math.isfinite(r['mse']) for r in trace):
            raise ValueError('Nonfinite interface fit')
        path.mkdir(parents=True,exist_ok=False)
        torch.save(dict(state=core.state_dict(),mode=mode,host=host),path/'core.pt')
        p.write_json(path/'fit.json',dict(host=host,mode=mode,seed=seed,steps=steps,batch=batch,
            train=len(a),probe=len(ha),trace=trace,source=source,revision=revision,parent=p.digest(parent/'core.pt'),
            parameters=sum(v.numel() for v in core.parameters()),train_seconds=time.perf_counter()-start,
            prepare_seconds=prep,peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        print(path,trace,flush=True)


def load_interface(path):
    cfg=torch.load(path/'core.pt',map_location='cuda',weights_only=True)
    state=cfg['state']
    core=InterfaceCore(*(state[k] for k in ('mean','scale','centers','keys')),cfg['mode']).cuda().eval()
    for name in ('support_transform','support_bank'):
        if name in state:
            core.register_buffer(name,state[name])
    core.load_state_dict(state)
    return core,cfg['host']



class LiteHost(nn.Module):
    """Return point-aligned decoded features and unchanged two-view class logits."""
    def __init__(self):
        super().__init__()
        path=p.ROOT/'model.pt'
        if p.digest(path)!=p.adapted_host_digest():
            raise ValueError('Frozen LitePT weights changed')
        self.semantic=NormalHypothesis('semantic')
        state=torch.load(path,map_location='cpu',weights_only=True)
        self.semantic.load_state_dict({k.removeprefix('appearance.'):v for k,v in state.items() if k.startswith('appearance.')})
        self.semantic.configure_backbone(frozen=True,eval_mode=True)
        self.cuda().eval().requires_grad_(False)

    def forward(self,xyzi):
        return lite_interface(self.semantic,xyzi)


def interface_host(name):
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return {'lite':LiteHost,'squeeze':SqueezeHost}[name]()


def live_interface_inputs(host,xyzi):
    a,logits=host(xyzi)
    if a.ndim!=2 or logits.ndim!=2 or len(a)!=len(xyzi) or len(logits)!=len(xyzi):
        raise ValueError('Host features and native logits must follow the original observed return order')
    patch=torch.from_numpy(raw_patch(xyzi,np.arange(len(xyzi)))).cuda()
    return a,patch,logits


def interface_scores(core,a,g,donor=None):
    scores,ids=[],[]
    for ix in torch.arange(len(a),device=a.device).split(4096):
        if core.mode=='unguided':
            # This fit used identities for auxiliary training. Its deployed
            # compatibility has four constant rank keys and zero distances.
            q=core.adapter((a[ix]-core.mean)/core.scale)
            physical=core.points(g[ix]).amax(1)
            selected=torch.arange(4,device=a.device).expand(len(ix),4)
            score=core.compatibility(q,physical,selected,q.new_zeros(selected.shape))
        else:
            score,_,selected=core(a[ix],g[ix],None if donor is None else donor[ix])
        scores.append(score)
        ids.append(selected)
    return torch.cat(scores),torch.cat(ids)


@torch.inference_mode()
def predict_interface(path,scan):
    core,name=load_interface(path)
    if core.mode in ('legacy','replace-a','replace-g'):
        raise ValueError('Transitional controls require the archived parent scoring path')
    xyzi=np.fromfile(scan,dtype='<f4').reshape(-1,4)
    mask=(xyzi[:,:3]!=0).any(1)
    values=np.zeros(len(mask),dtype='<f4')
    if mask.any():
        a,g,_=live_interface_inputs(interface_host(name),xyzi[mask])
        values[mask]=interface_scores(core,a,g)[0].cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite interface score')
    return values


@torch.inference_mode()
def evaluate_interface(paths,destination):
    import json,time,subprocess
    start=time.perf_counter()
    destination.mkdir(parents=True,exist_ok=False)
    cores={}
    fits={}
    fit_paths={}
    host_names=set()
    for path in paths:
        core,host_name=load_interface(path)
        host_names.add(host_name)
        name=path.name.removeprefix(host_name+'-')
        cores[name]=core
        fit_paths[name]=path
        fits[name]=json.loads((path/'fit.json').read_text())
    if len(host_names)!=1:
        raise ValueError('Evaluate each host against its own baselines')
    host=interface_host(host_names.pop())
    squeeze=isinstance(host,SqueezeHost)
    primary='joint-206'
    parents={f'r3-{seed}':restore_reference(R4_RUNS/f'r3-matching-{seed}')[0].eval() for seed in (206,207)}
    scales=evidence_scales()
    cal=p.stu_normal_split()[1].records
    names=(*cores,'independent','msp','energy','distance','max_compatibility','donor','context_donor',*parents)
    if 'absolute-206' in cores:
        names+=('whitened','physical_radius','joint_radius')
    times=[]
    coverage={}
    parity=[]
    records=p.screen_population()['records']
    def predict(role,i,raw,sh):
        if role=='calibration':
            raw=p.read_normal_record(cal[i])
        elif i%32==0:
            print('Streaming interface scan',i,flush=True)
        if not np.array_equal(raw['slots'],sh['slots']):
            raise ValueError('Interface observation mapping changed')
        xyzi=raw['xyzi']
        torch.cuda.synchronize()
        before=time.perf_counter()
        a,g,logit=live_interface_inputs(host,xyzi)
        cls=logit.argmax(1)
        initial,_=interface_scores(cores[primary],a,g)
        torch.cuda.synchronize()
        times.append(dict(role=role,index=int(i),seconds=time.perf_counter()-before,returns=len(a)))
        with checked_reference(R4_RUNS/'r2-observations',role,i,sh) as rich:
            if not squeeze and not np.array_equal(cls.cpu(),rich['semantic']):
                raise ValueError('Frozen semantic prediction changed')
            legacy=torch.from_numpy(rich['center'][:,:48]).cuda() if 'legacy-206' in cores else None
            x=torch.from_numpy(reference_inputs(rich)).cuda()
            j=torch.from_numpy(rich['ids'].astype(np.int64)).cuda()
        if squeeze:
            pixels=np.unique(host.scan.proj_y.astype(np.int64)*2048+host.scan.proj_x)
            elev=np.rad2deg(np.arcsin(xyzi[:,2]/np.linalg.norm(xyzi[:,:3],axis=1)))
            if role=='dev':
                idx=host.scan.proj_idx[host.scan.proj_y,host.scan.proj_x]
                raw['interface_masks']=dict(clipped=(elev>3)|(elev< -25),occluded=idx!=np.arange(len(a)))
            c=coverage.setdefault(role,dict(returns=0,pixels=0,clipped=0,ignore=0))
            for k,v in zip(c,(len(a),len(pixels),((elev>3)|(elev< -25)).sum(),(cls==0).sum().item())):
                c[k]+=int(v)
        if role=='dev':
            raw.setdefault('interface_masks',{})['host_confident']=(logit.softmax(1).amax(1)>=.9).cpu().numpy()
        outputs=dict(msp=1-logit.softmax(1).amax(1),energy=-logit.logsumexp(1))
        bands=ConditionalReferences.range_band(g[:,0,-1]*50)
        perm=paired_context_permutation(torch.zeros_like(cls),cls,bands)
        for name,core in cores.items():
            if name=='absolute-206':
                radii=[core.radii(a[ix],g[ix]) for ix in torch.arange(len(a),device='cuda').split(4096)]
                outputs['whitened']=torch.cat([da.amin(1) for da,dg in radii])
                outputs['physical_radius']=torch.cat([dg.amin(1) for da,dg in radii])
                outputs['joint_radius']=torch.cat([((da+dg)*.5).amin(1) for da,dg in radii])
                del radii
            scores,ids=interface_scores(core,legacy if core.mode=='legacy' else a,g)
            outputs[name]=scores
            if name==primary:
                if not torch.equal(initial,scores):
                    raise ValueError('Repeated live scoring changed')
                outputs['donor']=interface_scores(core,a,g,ids[perm])[0]
                outputs['context_donor']=interface_scores(core,a,g[perm])[0]
                z=(a-core.mean)/core.scale
                outputs['distance']=torch.cat([torch.cdist(b,core.centers).amin(1) for b in z.split(4096)])
                outputs['max_compatibility']=torch.cat([-core(a[ix],g[ix])[1].amax(1)
                    for ix in torch.arange(len(a),device='cuda').split(4096)])
        outputs['independent']=(outputs['appearance-206']+outputs['geometry-206'])*.5
        e=torch.from_numpy(integration_observations(sh,scales)[:,:4].astype(np.float32)).cuda()
        for name,parent in parents.items():
            outputs[name]=torch.cat([parent(b,k,z) for b,k,z in zip(x.split(4096),j.split(4096),e.split(4096))]).double()
        if role=='dev' and i in (0,96,191):
            scan=p.data_path(records[i]['scan'])
            for name in (primary,'absolute-206'):
                if name not in cores:
                    continue
                expected=np.zeros(raw['slot_count'],np.float32)
                expected[raw['slots']]=outputs[name].cpu().numpy()
                file_score=predict_interface(fit_paths[name],scan)
                if not np.array_equal(file_score,expected):
                    raise ValueError(f'Single-scan output changed for {name} on {scan}')
                parity.append(dict(index=int(i),core=name,slots=len(expected),observed=len(a)))
        return {k:v.cpu().numpy() for k,v in outputs.items()}
    meta=dict(mode='interface',fits=fits,primary=primary,strict_comparators=list(names),
              timing=times,coverage=coverage,file_parity=parity,launch_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    confirm_ec(R4_RUNS/'anchor-192',R4_RUNS/'normal-192',destination,predict,meta,start,'interface',names)



@torch.inference_mode()
def confirm_interface(fitted,destination):
    """Repeat the guidance contrast and isolate native-semantic spatial pooling."""
    import json,time,subprocess
    start=time.perf_counter()
    destination.mkdir(parents=True,exist_ok=False)
    hosts={k:interface_host(k) for k in ('lite','squeeze')}
    cores={}
    fits={}
    for host in hosts:
        for mode in ('joint','unguided'):
            for seed in (206,207):
                name=f'{host}-{mode}-{seed}'
                cores[name]=load_interface(fitted/name)[0]
                fits[name]=json.loads((fitted/name/'fit.json').read_text())
    names=list(cores)+['spatial-'+k for k in cores]+[h+'-'+k for h in hosts for k in ('donor-207','context-207')]
    cal=p.stu_normal_split()[1].records
    def score(role,i,raw,sh):
        if role=='calibration':
            raw=p.read_normal_record(cal[i])
        if not np.array_equal(raw['slots'],sh['slots']):
            raise ValueError('Confirmation return mapping changed')
        xyzi=raw['xyzi']
        patch=torch.from_numpy(raw_patch(xyzi,np.arange(len(xyzi)))).cuda()
        bands=ConditionalReferences.range_band(patch[:,0,-1]*50)
        results={}
        mode_check=role=='dev' and i in (0,96,191)
        for host,network in hosts.items():
            a,logits=network(xyzi)
            cls=logits.argmax(1)
            if host=='squeeze' and role=='dev':
                height=np.rad2deg(np.arcsin(xyzi[:,2]/np.linalg.norm(xyzi[:,:3],axis=1)))
                pixel_id=network.scan.proj_idx[network.scan.proj_y,network.scan.proj_x]
                raw['interface_masks']=dict(projection_clipped=(height>3)|(height< -25),
                    projection_occluded=pixel_id!=np.arange(len(a)))
            near=spatial_support(xyzi,cls.cpu().numpy())
            perm=paired_context_permutation(torch.zeros_like(cls),cls,bands)
            for name,core in cores.items():
                if not name.startswith(host+'-'):
                    continue
                v,ids=interface_scores(core,a,patch)
                if mode_check and core.mode=='unguided':
                    dense=torch.cat([core(a[ix],patch[ix])[0] for ix in torch.arange(len(a),device='cuda').split(4096)])
                    if not torch.equal(v,dense):
                        raise ValueError('Eliminating the unused selector changed the unguided score')
                results[name]=v.cpu().numpy()
                results['spatial-'+name]=spatial_median(results[name],near)
                if name==host+'-joint-207':
                    results[host+'-donor-207']=interface_scores(core,a,patch,ids[perm])[0].cpu().numpy()
                    results[host+'-context-207']=interface_scores(core,a,patch[perm])[0].cpu().numpy()
        if role=='dev' and i%48==0:
            print('Paired confirmation scan',i,flush=True)
        return results
    meta=dict(mode='interface',fits=fits,primary='lite-joint-207',strict_comparators=names,
              operating_comparators=list(cores),launch_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    confirm_ec(R4_RUNS/'anchor-192',R4_RUNS/'normal-192',destination,score,meta,start,'interface',names)



@torch.inference_mode()
def interface_cost(fitted,destination):
    """Compare actual warm inference from the same in-memory native observations."""
    import time,resource
    if destination.exists():
        raise FileExistsError(destination)
    data=p.Scans(p.screen_population())
    parent=load_reference_model(R4_RUNS/'r3-matching-206',None,p.ROOT/'model.pt')
    hosts={k:interface_host(k) for k in ('lite','squeeze')}
    cores={f'{h}-{m}':load_interface(fitted/f'{h}-{m}-206')[0] for h in hosts for m in ('joint','unguided')}
    timings=[]
    for i in (0,96,191):
        xyzi=data[i]['xyzi']
        native=None
        for repeat in range(3):
            order=['r3',*cores]
            if repeat%2:
                order.reverse()
            for name in order:
                torch.cuda.synchronize()
                t=time.perf_counter()
                if name=='r3':
                    sample=p.to_device(p.voxelize(xyzi),'cuda')
                    output=parent.predict(sample)
                    semantic=output['semantic']
                    score=output['score']
                else:
                    host=name.split('-')[0]
                    a,g,logits=live_interface_inputs(hosts[host],xyzi)
                    semantic=logits.argmax(1)
                    score=interface_scores(cores[name],a,g)[0]
                torch.cuda.synchronize()
                duration=time.perf_counter()-t
                if not torch.isfinite(score).all():
                    raise ValueError('Nonfinite live benchmark score')
                if name=='r3':
                    native=semantic
                if name.startswith('lite') and not torch.equal(native,semantic):
                    raise ValueError('Native LitePT classes changed during live timing')
                if repeat:
                    timings.append(dict(index=i,returns=len(xyzi),name=name,repeat=repeat,seconds=duration))
    p.write_json(destination,dict(timings=timings,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated()))



def forward_inputs(host, xyzi, rows):
    """Use the native single-view feature and two shells of real returns in metric XYZ."""
    with torch.inference_mode():
        sample = p.to_device(p.voxelize(xyzi), 'cuda')
        appearance = host.semantic.backbone_features(sample)[rows].cpu().numpy()
    # Query only requested centers. Remove self even with coincident returns.
    distance, ids = cKDTree(xyzi[:, :3]).query(xyzi[rows, :3], k=33, workers=4)
    order = np.argsort(np.where(ids == rows[:, None], np.inf, distance), axis=1, kind='stable')
    ranks = [0, 1, 2, 3, 5, 7, 11, 15, 19, 23, 27, 31]
    near = np.take_along_axis(ids, order[:, ranks], axis=1)
    points = xyzi[near].copy()
    points[:, :, :3] -= xyzi[rows, None, :3]
    # Retain metric displacement at short and long spacing without a range cutoff.
    points[:, :, :3] = np.arcsinh(points[:, :, :3])
    return appearance, points


def forward_data(destination):
    import json
    destination.mkdir(parents=True, exist_ok=True)
    host = interface_host('lite')
    records = p.stu_normal_split()[0].records[:350]
    for i, record in enumerate(records):
        if i % 50 == 0:
            p.disk_check((350-i)*2_200_000, destination)
        path = destination / f'fit-{i:04}.npz'
        raw = p.read_normal_record(record)
        rows = np.sort(np.random.default_rng([SEED, i]).choice(np.flatnonzero(raw['normal']), 4096, replace=False))
        identity = dict(scan=record['scan_sha256'], labels=record['label_sha256'],
                        slots=raw['slots'][rows], producer=forward_source(), host=p.adapted_host_digest())
        if path.exists():
            with np.load(path) as sh:
                if any(not np.array_equal(sh[k], v) for k,v in identity.items()):
                    raise ValueError(f'Stale forward data at {path}')
            continue
        a, g = forward_inputs(host, raw['xyzi'], rows)
        if i == 0 and (R4_RUNS/'r4-interface'/path.name).exists():
            with np.load(R4_RUNS/'r4-interface'/path.name) as old:
                if not np.array_equal(old['slots'], identity['slots']) or not np.array_equal(old['lite'], a):
                    raise ValueError('Frozen feature or slot parity failed')
        allowed = raw['allowed'][rows]
        if allowed.sum(1).max() > 1:
            raise ValueError('Class template fitting requires singleton known labels')
        labels = np.where(allowed.any(1), allowed.argmax(1), -1)
        publish_shard(path, dict(**identity, a=a, g=g, y=labels))
        if i % 50 == 0:
            print('Forward normal inputs', i, flush=True)


def forward_source():
    import hashlib, inspect
    return hashlib.sha256((inspect.getsource(forward_inputs)+inspect.getsource(NormalHypothesis.backbone_features)
                           +inspect.getsource(p.voxelize)).encode()).hexdigest()


class ForwardTemplates(nn.Module):
    """Class-anchored normal templates. Absolute distances survive softmax assignment."""
    def __init__(self, inputs, classes, mode, width=64):
        super().__init__()
        self.mode = mode
        self.appearance = network(inputs, width*2, width)
        self.point = network(4, width, width)
        self.geometry = network(width*2, width*2, width)
        self.templates = nn.Parameter(torch.randn(classes, width)/math.sqrt(width))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.update = network(width, width*2, width)
        self.register_buffer('center', torch.zeros(inputs))
        self.register_buffer('scale', torch.ones(inputs))

    def forward(self, a, g, disrupt=False):
        tokens = []
        if self.mode != 'geometry':
            tokens.append(self.appearance((a-self.center)/self.scale))
        if self.mode != 'appearance':
            points = self.point(g)
            tokens.append(self.geometry(torch.cat((points[:, :6].amax(1), points[:, 6:].amax(1)), 1)))
        queries = torch.stack(tokens, 1)
        # Shared sample-conditioned update. Unguided uses observation tokens only.
        values = queries
        if self.mode != 'unguided':
            values = torch.cat((queries, self.templates.expand(len(a), -1, -1)), 1)
        update = self.attention(queries, values, values, need_weights=False)[0]
        query = queries + update
        query = query + self.update(self.norm(query))
        differences = F.normalize(query, dim=-1) @ F.normalize(self.templates, dim=-1).T
        if disrupt and differences.shape[1] == 2:
            differences = torch.stack((differences[:, 0], differences[:, 1].roll(1, -1)), 1)
        return (1-differences).mean(1)



class ConditionalTemplates(nn.Module):
    """Predict observed coordinates with class templates and target-excluding context.

    The outer shell explains center semantics. The outer shell and center semantics
    explain near-shell geometry. For each target, its value enters only the residual.
    The two mean Student-t losses give equal weight to the two observation spaces.
    """
    def __init__(self, inputs, classes, mode, width=32):
        super().__init__()
        self.mode = mode
        self.appearance = network(inputs,width*2,width)
        self.point = network(4,width,width)
        self.templates = nn.Parameter(torch.randn(classes,width)/math.sqrt(width))
        self.attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.update = network(width,width*2,width)
        self.semantic_shift = nn.Linear(width,inputs)
        self.physical_shift = nn.Linear(width,6)
        for head in (self.semantic_shift,self.physical_shift):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer('center',torch.zeros(inputs))
        self.register_buffer('scale',torch.ones(inputs))
        self.register_buffer('locations',torch.zeros(classes,inputs+6))
        self.register_buffer('spreads',torch.ones(classes,inputs+6))

    @staticmethod
    def measured_geometry(g):
        # Near-shell mean and variation of horizontal extent, vertical offset and remission.
        xyz = g[:,:6,:3].sinh()
        observed = torch.stack((xyz[:,:,:2].norm(dim=-1).asinh(),g[:,:6,2],g[:,:6,3]),-1)
        return torch.cat((observed.mean(1),observed.std(1,unbiased=False)),1)

    @torch.no_grad()
    def initialize(self,a,g,y,classes):
        z = torch.cat(((a-self.center)/self.scale,self.measured_geometry(g)),1)
        population = z[y>=0].var(0,unbiased=False)
        for j,c in enumerate(classes):
            values = z[y==c]
            self.locations[j] = values.mean(0)
            self.spreads[j] = (.95*values.var(0,unbiased=False)+.05*population).clamp_min(1e-8).sqrt()

    def condition(self,observations):
        batch = len(observations)
        templates = self.templates.expand(batch,-1,-1)
        tokens = torch.cat((templates,observations),1)
        attended = self.attention(tokens,tokens,tokens,need_weights=False)[0]
        state = (tokens+attended)[:,:templates.shape[1]]
        return state+self.update(state)

    def forward(self,a,g,disrupt=False):
        a = (a-self.center)/self.scale
        geom = self.measured_geometry(g)
        outer = self.point(g[:,6:,:4]).amax(1)
        appearance = self.appearance(a)
        hidden_a = self.condition(outer[:,None])
        hidden_g = self.condition(torch.stack((outer,appearance),1))
        shift = torch.cat((self.semantic_shift(hidden_a),self.physical_shift(hidden_g)),-1)
        z = torch.cat((a,geom),1)
        residual = (z[:,None]-self.locations)/self.spreads-shift
        # Student-t (three degrees of freedom), omitting only the shared normalizer.
        nll = 2*torch.log1p(residual.square()/3)+self.spreads.log()
        da = nll[:,:,:a.shape[1]].mean(-1)
        dg = nll[:,:,a.shape[1]:].mean(-1)
        if disrupt:
            dg = dg.roll(1,-1)
        return (da+dg)*.5



def context_features(xyzi,features,rows):
    """Two leave-one-return-out averages of native features over occupied metric cells."""
    xyz = xyzi[:,:3].astype(np.float64)
    # A scan-level length depends only on measured spacing and never on query selection.
    anchor = np.linspace(0,len(xyz)-1,min(2048,len(xyz)),dtype=np.int64)
    distances = cKDTree(xyz).query(xyz[anchor],k=min(9,len(xyz)),workers=4)[0]
    radius = np.median(np.atleast_2d(distances)[:,-1])
    output = []
    for width in (4*radius,12*radius):
        cell = np.floor(xyz/max(width,1e-6)).astype(np.int64)
        order = np.lexsort(cell.T)
        ordered = cell[order]
        starts = np.r_[True,np.any(ordered[1:]!=ordered[:-1],axis=1)]
        begin = np.flatnonzero(starts)
        ids = np.empty(len(xyz),np.int64)
        ids[order] = np.cumsum(starts)-1
        counts = np.diff(np.r_[begin,len(xyz)])[ids[rows]]-1
        sums = np.add.reduceat(features[order],begin,axis=0,dtype=np.float64)[ids[rows]]
        output.append(((sums-features[rows])/counts.clip(1)[:,None]).astype(np.float32))
    return np.concatenate(output,axis=1)


@torch.inference_mode()
def cache_forward_context(cache,destination):
    import inspect,hashlib
    destination.mkdir(parents=True,exist_ok=True)
    host = interface_host('lite')
    for i,record in enumerate(p.stu_normal_split()[0].records[:350]):
        if i%50==0:
            p.disk_check((350-i)*2_500_000,destination)
        path = destination/f'fit-{i:04}.npz'
        with np.load(cache/path.name) as sh:
            if sh['producer']!=forward_source() or sh['scan']!=record['scan_sha256']:
                raise ValueError('Native observation producer changed')
            source = hashlib.sha256(inspect.getsource(context_features).encode()).hexdigest()
            identity = dict(source=source,scan=record['scan_sha256'],slots=sh['slots'],host=sh['host'])
            if path.exists():
                with np.load(path) as old:
                    if any(not np.array_equal(old[k],v) for k,v in identity.items()):
                        raise ValueError('Context identities changed')
                continue
            raw = p.read_normal_record(record)
            rows = np.searchsorted(raw['slots'],sh['slots'])
            sample = p.to_device(p.voxelize(raw['xyzi']),'cuda')
            a = host.semantic.backbone_features(sample).cpu().numpy()
            if not np.array_equal(sh['a'],a[rows]):
                raise ValueError('Context and cached center features disagree')
            publish_shard(path,dict(**identity,context=context_features(raw['xyzi'],a,rows)))
        if i%50==0:
            print('Forward context scan',i,flush=True)


class ContextTemplates(nn.Module):
    """Multiple normal modes per class with a fixed observed-coordinate residual.

    Angular feature normalization precedes pooled within-class whitening. A local
    set of normal templates competes with raw physical and contextual semantic tokens.
    Positive query-template distances can add across modalities without an upper cap.
    """
    def __init__(self,inputs,classes,mode,width=64):
        super().__init__()
        self.mode = mode
        self.native = inputs//3
        self.classes = classes
        self.components = 8
        self.register_buffer('center',torch.zeros(inputs))
        self.register_buffer('scale',torch.ones(inputs))
        self.register_buffer('whiten',torch.eye(self.native))
        self.keys = nn.Parameter(torch.zeros(classes*self.components,self.native))
        self.descriptor = network(self.native,width*2,width)
        self.physical = network(7 if mode.endswith('-wide') else 4,width,width)
        self.geometry = network((4 if mode.endswith('-wide') else 2)*width,width,width)
        self.attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.update = network(width,width*2,width)
        self.physical_key = nn.Linear(width,width)
        self.semantic_key = nn.Linear(width,width)

    @torch.no_grad()
    def initialize(self,a,g,y,classes):
        z = F.normalize(a[:,:self.native]).double()
        cov = z.new_zeros((self.native,self.native))
        for c in classes:
            values = z[y==c]
            residual = values-values.mean(0)
            cov += residual.T@residual
        cov /= (y>=0).sum()
        eig,vec = torch.linalg.eigh(cov)
        self.whiten.copy_((vec*(.98*eig+.02*eig.mean()).rsqrt())@vec.T)
        z = z.float()@self.whiten
        for j,c in enumerate(classes):
            values = z[y==c]
            indices = torch.linspace(0,len(values)-1,self.components,device=z.device).long()
            centers = values[indices]
            for _ in range(8):
                assignment = torch.cdist(values,centers).argmin(1)
                centers = torch.stack([values[assignment==k].mean(0) if (assignment==k).any() else center
                                       for k,center in enumerate(centers)])
            self.keys[j*self.components:(j+1)*self.components].copy_(centers)

    def forward(self,a,g,disrupt=False):
        native = F.normalize(a.reshape(len(a),3,self.native),dim=-1)@self.whiten
        center = native[:,0]
        raw = torch.cdist(center,self.keys).square()/self.native
        selected = raw.topk(6,largest=False).indices
        desc = self.descriptor(self.keys)
        tokens = self.descriptor(native)
        if self.mode in ('center-modes','public-mode-center'):
            tokens = tokens[:,:1]
        if self.mode.endswith('-wide'):
            geometry = wide_token(g,self.physical,self.geometry)
        else:
            point = self.physical(g[:,:,:4])
            geometry = self.geometry(torch.cat((point[:,:6].amax(1),point[:,6:].amax(1)),1))
        # All selected template, semantic and physical tokens share the attention block.
        observations = torch.cat((tokens,geometry[:,None]),1)
        joined = observations if self.mode in ("unguided-modes","public-mode-unguided") else torch.cat((observations,desc[selected]),1)
        state = joined+self.attention(joined,joined,joined,need_weights=False)[0]
        state = state+self.update(state)
        da = (F.normalize(self.semantic_key(state[:,0]),dim=-1)@F.normalize(desc,dim=-1).T)
        dg = (F.normalize(self.physical_key(state[:,observations.shape[1]-1]),dim=-1)@F.normalize(desc,dim=-1).T)
        if disrupt:
            dg = dg.roll(self.components,-1)
        # Preserve the absolute residual to real normal descriptors at every update.
        energy = raw + (1-da) + (1-dg)
        return energy.reshape(len(a),self.classes,self.components).amin(-1)



def public_batch(obs,rows):
    """Build multiscale point evidence using only the documented host-independent interface."""
    xyz = obs.xyz
    n = len(xyz)
    k = min(33,n)
    dist,idx = cKDTree(xyz).query(xyz[rows],k=np.arange(1,k+1),workers=4)
    order = np.argsort(np.where(idx==rows[:,None],np.inf,dist),axis=1,kind='stable')
    ranks = np.minimum([0,1,2,3,5,7,11,15,19,23,27,31],max(0,k-2))
    ids = np.take_along_axis(idx,order[:,ranks],axis=1)
    strength = np.zeros(n,np.float32) if obs.intensity is None else obs.intensity
    geo = np.concatenate((np.arcsinh(xyz[ids]-xyz[rows,None]),strength[ids,None]),axis=-1)
    sensor = obs.sensor
    acquisition = np.zeros((len(rows),4),np.float32)
    if sensor.beam_count is not None:
        acquisition[:,0] = np.log1p(sensor.beam_count)
    if sensor.ring_ids is not None and sensor.beam_count:
        acquisition[:,1] = (sensor.ring_ids[rows]+.5)/sensor.beam_count
    if sensor.vertical_fov_deg is not None:
        acquisition[:,2] = np.deg2rad(np.ptp(sensor.vertical_fov_deg))
    if sensor.vertical_angles_deg is not None and sensor.ring_ids is not None:
        acquisition[:,3] = np.deg2rad(np.asarray(sensor.vertical_angles_deg)[sensor.ring_ids[rows]])
    g = np.concatenate((geo,np.broadcast_to(acquisition[:,None],geo.shape[:2]+(4,))),axis=-1)
    f = obs.features.cpu().numpy()
    a = np.concatenate((f[rows],context_features(xyz,f,rows)),axis=1)
    return a,g


def public_source():
    import inspect,hashlib
    return hashlib.sha256(''.join(inspect.getsource(v) for v in
        (p.PublicLitePT,p.voxelize,public_batch,context_features,public_observe)).encode()).hexdigest()


def public_observe(host,raw):
    xyzi = raw['xyzi']
    return host(xyzi[:,:3],raw['slots'],xyzi[:,3],p.SensorSpec(beam_count=128))


def public_cache(destination):
    host = p.PublicLitePT()
    destination.mkdir(parents=True,exist_ok=True)
    for i,rec in enumerate(p.stu_normal_split()[0].records[:350]):
        if i%50==0:
            p.disk_check((350-i)*5_300_000,destination)
        raw = p.read_normal_record(rec)
        rows = np.sort(np.random.default_rng([SEED,i]).choice(np.flatnonzero(raw['normal']),4096,replace=False))
        identity = dict(scan=rec['scan_sha256'],labels=rec['label_sha256'],slots=raw['slots'][rows],
                        host=p.PUBLIC_SHA,producer=public_source())
        path = destination/f'fit-{i:04}.npz'
        if path.exists():
            with np.load(path) as old:
                if any(not np.array_equal(old[k],v) for k,v in identity.items()):
                    raise ValueError(f'Stale public-host observations at {path}')
            continue
        obs = public_observe(host,raw)
        a,g = public_batch(obs,rows)
        allowed = raw['allowed'][rows]
        if (allowed.sum(1)>1).any():
            raise ValueError('Expected singleton or missing fine labels')
        y = np.where(allowed.any(1),allowed.argmax(1),-1)
        publish_shard(path,dict(**identity,a=a,g=g,y=y))
        if i%50==0:
            print('Public host normal inputs',i,flush=True)


class PublicJoint(nn.Module):
    def __init__(self,inputs,classes,mode,width=48):
        super().__init__()
        self.mode = mode
        self.native = inputs//3
        self.templates = nn.Parameter(torch.randn(classes,width)/math.sqrt(width))
        self.appearance = network(self.native,width*2,width)
        self.point = network(7 if mode.endswith('-wide') else 8,width,width)
        self.geometry = network(width*(4 if mode.endswith('-wide') else 2),width*2,width)
        self.attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.residual = network(width,width*2,width)
        self.register_buffer('center',torch.zeros(inputs))
        self.register_buffer('scale',torch.ones(inputs))
        self.register_buffer('reference',torch.zeros(classes,self.native))

    @torch.no_grad()
    def initialize(self,a,g,y,classes):
        z = (a[:,:self.native]-self.center[:self.native])/self.scale[:self.native]
        for i,c in enumerate(classes):
            self.reference[i] = z[y==c].mean(0)

    def forward(self,a,g,disrupt=False):
        tokens = []
        if self.mode!='public-geometry':
            tokens.extend(self.appearance(((a-self.center)/self.scale).reshape(len(a),3,-1)).unbind(1))
        if self.mode.endswith('-wide'):
            tokens.append(wide_token(g,self.point,self.geometry))
        elif self.mode!='public-appearance':
            if self.mode!='public-metadata':
                g = F.pad(g[:,:,:4],(0,4))
            local = self.point(g)
            tokens.append(self.geometry(torch.cat((local[:,:6].amax(1),local[:,6:].amax(1)),1)))
        obs = torch.stack(tokens,1)
        templates = self.templates.expand(len(a),-1,-1)
        joined = obs if self.mode=='public-unguided' else torch.cat((obs,templates),1)
        shared = joined+self.attention(joined,joined,joined,need_weights=False)[0]
        shared = shared+self.residual(shared)
        if self.mode!='public-unguided':
            templates = templates+.25*(shared[:,len(tokens):]-templates)
        keys = F.normalize(templates,dim=-1)
        da = 1-(F.normalize(shared[:,0],dim=-1)[:,None]*keys).sum(-1)
        if self.mode in ('public-appearance','public-geometry'):
            return da
        dg = 1-(F.normalize(shared[:,len(tokens)-1],dim=-1)[:,None]*keys).sum(-1)
        return (da+(dg.roll(1,-1) if disrupt else dg))*.5



def wide_patch(xyzi,rows):
    """Select eight real neighboring cell representatives at each of two broader scales."""
    xyz = xyzi[:,:3].astype(np.float64)
    probe = np.linspace(0,len(xyz)-1,min(2048,len(xyz)),dtype=np.int64)
    distances = cKDTree(xyz).query(xyz[probe],k=[min(9,len(xyz))],workers=2)[0]
    spacing = max(float(np.median(distances)),1e-6)
    neighborhoods = []
    for width in (4*spacing,12*spacing):
        grid = np.floor(xyz/width).astype(np.int64)
        offset = xyz/width-grid-.5
        # Closest real return to each cell center, with input index as final tie breaker.
        order = np.lexsort((np.arange(len(xyz)),np.square(offset).sum(1),*grid.T))
        first = np.r_[True,np.any(np.diff(grid[order],axis=0)!=0,axis=1)]
        reps = order[first]
        ranks = np.minimum(np.arange(1,9),len(reps))
        ids = reps[cKDTree(xyz[reps]).query(xyz[rows],k=ranks,workers=2)[1]]
        values = xyzi[ids].copy()
        values[:,:,:3] = np.arcsinh(values[:,:,:3]-xyzi[rows,None,:3])
        neighborhoods.append(values)
    position = np.column_stack((np.arcsinh(xyzi[rows,2]),np.arcsinh(np.linalg.norm(xyz[rows],axis=1)),
                                xyzi[rows,3])).astype(np.float32)
    return np.concatenate(neighborhoods,axis=1),position


def wide_inputs(g,broad,position):
    broad = np.pad(broad,((0,0),(0,0),(0,4)))
    geometry = np.concatenate((g,broad),axis=1)
    return np.concatenate((geometry,np.broadcast_to(position[:,None],geometry.shape[:2]+(3,))),axis=-1)


def wide_source():
    import inspect,hashlib
    return hashlib.sha256(inspect.getsource(wide_patch).encode()).hexdigest()


def cache_wide(destination):
    destination.mkdir(parents=True,exist_ok=True)
    for i,rec in enumerate(p.stu_normal_split()[0].records[:350]):
        if i%100==0:
            p.disk_check((350-i)*1_200_000,destination)
        raw = p.read_normal_record(rec)
        rows = np.sort(np.random.default_rng([SEED,i]).choice(np.flatnonzero(raw['normal']),4096,replace=False))
        identity = dict(scan=rec['scan_sha256'],slots=raw['slots'][rows],source=wide_source())
        path = destination/f'fit-{i:04}.npz'
        if path.exists():
            with np.load(path) as old:
                if any(not np.array_equal(old[k],v) for k,v in identity.items()):
                    raise ValueError('Broad geometry population or producer differs')
            continue
        broad,position = wide_patch(raw['xyzi'],rows)
        publish_shard(path,dict(**identity,broad=broad,position=position))


def wide_token(g,encoder,projection):
    # World-up coordinate is sensor-frame Z on this dataset. Express the raw
    # differences, query height/range/remission and three extents in a shared MLP.
    points = encoder(torch.cat((g[:,:,:4],g[:,:,8:]),-1))
    return projection(torch.cat([group.amax(1) for group in points.split((6,6,8,8),dim=1)],1))



def semantic_context(observations, rows):
    logits = observations.logits.cpu().numpy()
    return np.concatenate((logits[rows],context_features(observations.xyz,logits,rows)),axis=1)


def strong_source():
    import hashlib,inspect
    return hashlib.sha256(''.join(inspect.getsource(v) for v in
        (lite_interface,complementary_view,semantic_context,context_features,p.adapted_observations)).encode()).hexdigest()


@torch.inference_mode()
def strong_cache(destination):
    import time
    start = time.perf_counter()
    host = interface_host('lite')
    destination.mkdir(parents=True,exist_ok=True)
    for i,rec in enumerate(p.stu_normal_split()[0].records[:350]):
        if i%50==0:
            p.disk_check((350-i)*1_100_000,destination)
        raw = p.read_normal_record(rec)
        rows = np.sort(np.random.default_rng([SEED,i]).choice(np.flatnonzero(raw['normal']),4096,replace=False))
        path = destination/f'fit-{i:04}.npz'
        identity = dict(scan=rec['scan_sha256'],slots=raw['slots'][rows],source=strong_source(),host=p.adapted_host_digest())
        if path.exists():
            with np.load(path) as old:
                if any(not np.array_equal(old[k],v) for k,v in identity.items()):
                    raise ValueError('Frozen semantic context producer differs')
            continue
        obs = p.adapted_observations(host,raw['xyzi'],raw['slots'])
        with np.load(R4_RUNS/'forward-inputs'/path.name) as old:
            if not np.array_equal(old['a'],obs.features[rows].cpu()) or not np.array_equal(old['slots'],identity['slots']):
                raise ValueError('Native features or fitting identities changed')
        publish_shard(path,dict(**identity,semantic=semantic_context(obs,rows),native_width=obs.features.shape[1]))
        if i%50==0:
            print('Learned host inputs',i,flush=True)
    p.write_json(destination/'cost.json',dict(seconds=time.perf_counter()-start))


class StrongTemplates(nn.Module):
    """Absolute normal support in two observed spaces, with target-excluding context."""
    def __init__(self, inputs, classes, mode, native_width):
        super().__init__()
        self.mode, self.native, self.classes = mode, native_width, classes
        self.logits = (inputs-native_width)//3
        self.adim = native_width+self.logits
        self.components = 16
        n = classes*self.components
        w = 128
        self.keys_a = nn.Parameter(torch.zeros(n,self.adim))
        self.keys_g = nn.Parameter(torch.zeros(n,15))
        self.register_buffer('cue',torch.zeros(n,self.logits))
        self.register_buffer('cue_g',torch.zeros(n,8))
        self.register_buffer('center',torch.zeros(inputs))
        self.register_buffer('scale',torch.ones(inputs))
        for key,dim in [('a',self.adim),('g',15)]:
            self.register_buffer('mean_'+key,torch.zeros(dim))
            self.register_buffer('zca_'+key,torch.eye(dim))
        self.register_buffer('radius',torch.ones(2))
        self.context_a = network(self.logits,w,w)
        self.point = network(4,w,w)
        self.template = network(self.adim+15,w,w)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(w,4,2*w,dropout=0.,activation='gelu',
                                   batch_first=True,norm_first=True) for _ in range(3))
        self.shift_a = nn.Linear(w,self.adim)
        self.shift_g = nn.Linear(w,15)
        for head in (self.shift_a,self.shift_g):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def observations(self,a,g):
        # Signed height, horizontal displacement and remission in two fine shells.
        near = g[:,:12]
        physical = torch.stack((near[:,:,:2].sinh().norm(dim=-1).asinh(),near[:,:,2],near[:,:,3]),-1)
        stats = [v for shell in physical.split(6,1) for v in (shell.mean(1),shell.std(1,unbiased=False))]
        target_g = torch.cat((*stats,g[:,0,8:11]),1)
        target_a = torch.cat((F.normalize(a[:,:self.native])*math.sqrt(self.native),a[:,self.native:self.adim]),1)
        context = ((a[:,self.adim:]-self.center[self.adim:])/self.scale[self.adim:]).reshape(len(a),2,self.logits)
        outer = g[:,12:,:4]
        return target_a,target_g,context,outer

    @torch.no_grad()
    def initialize(self,a,g,y,classes):
        # Systematic normal fit queries, plus at least one observation per rare class.
        ix = torch.cat((torch.where(y>=0)[0][::8],torch.stack([torch.where(y==c)[0][0] for c in classes]))).unique()
        va,vg,ctx,outer = self.observations(a[ix],g[ix])
        label = y[ix]
        for key,values in [('a',va),('g',vg)]:
            mean = values.mean(0)
            std = values.std(0).clamp_min(1e-4)
            z = ((values-mean)/std).double()
            cov = z.new_zeros(z.shape[1],z.shape[1])
            for c in classes:
                group = z[label==c]
                centered = group-group.mean(0)
                cov += centered.T@centered
            eig,vec = torch.linalg.eigh(cov/len(z))
            mat = (vec*(.97*eig+.03*eig.mean()).clamp_min(1e-5).rsqrt())@vec.T
            getattr(self,'mean_'+key).copy_(mean)
            getattr(self,'zca_'+key).copy_(mat/std[:,None])
        za,zg = (va-self.mean_a)@self.zca_a,(vg-self.mean_g)@self.zca_g
        ra,rg = [],[]
        physical_cue = outer.reshape(len(ix),2,8,4).mean(2).flatten(1)
        for j,c in enumerate(classes):
            take = label==c
            a_c,g_c = za[take],zg[take]
            both = torch.cat((a_c/math.sqrt(self.adim),g_c/math.sqrt(15)),1)
            if self.mode=='strong-appearance':
                both = a_c
            if self.mode=='strong-geometry':
                both = g_c
            sel = torch.linspace(0,len(both)-1,self.components,device=a.device).long()
            centers = both[sel]
            for _ in range(12):
                assignment = torch.cdist(both,centers).argmin(1)
                centers = torch.stack([both[assignment==k].mean(0) if (assignment==k).any() else v for k,v in enumerate(centers)])
            for k in range(self.components):
                points = torch.where(assignment==k)[0]
                if not len(points):
                    points = sel[k:k+1]
                t = j*self.components+k
                self.keys_a[t].copy_(a_c[points].mean(0))
                self.keys_g[t].copy_(g_c[points].mean(0))
                self.cue[t].copy_(ctx[take][points].mean((0,1)))
                self.cue_g[t].copy_(physical_cue[take][points].mean(0))
            sl = slice(j*self.components,(j+1)*self.components)
            ra.append(self.distance(a_c,self.keys_a[sl]).amin(1))
            rg.append(self.distance(g_c,self.keys_g[sl]).amin(1))
        self.radius.copy_(torch.stack([torch.cat(v).quantile(.9) for v in (ra,rg)]).clamp_min(.001))

    @staticmethod
    def distance(x,keys):
        return torch.cdist(x,keys).square()/x.shape[1]

    def energies(self,a,g,disrupt=False):
        va,vg,ctx,outer = self.observations(a,g)
        za,zg = (va-self.mean_a)@self.zca_a,(vg-self.mean_g)@self.zca_g
        da,dg = self.distance(za,self.keys_a),self.distance(zg,self.keys_g)
        sa = self.distance(ctx.mean(1),self.cue)
        sg = self.distance(outer.reshape(len(a),2,8,4).mean(2).flatten(1),self.cue_g)
        appearance = self.mode!='strong-geometry'
        geometry = self.mode!='strong-appearance'
        selected = (sa*appearance+sg*geometry).topk(3,largest=False).indices
        tokens = []
        if appearance:
            tokens.append(self.context_a(ctx))
        if geometry:
            points = self.point(outer).reshape(len(a),2,8,-1).amax(2)
            tokens.append(points)
        context = torch.cat(tokens,1)
        if self.mode!='strong-unguided':
            keys = torch.cat((self.keys_a*appearance,self.keys_g*geometry),1)
            context = torch.cat((context,self.template(keys)[selected]),1)
        for block in self.blocks:
            context = block(context)
        # Both queries omit center features, center coordinates and the two near shells.
        # Whitening fixes the observed coordinates. The learned shift cannot shrink the metric.
        ca = self.distance(za-self.shift_a(context[:,0]).tanh(),self.keys_a)
        cg = self.distance(zg-self.shift_g(context[:,(2 if appearance else 0) if geometry else 0]).tanh(),self.keys_g)
        ea = torch.log1p((da+ca)*.5/self.radius[0])
        eg = torch.log1p((dg+cg)*.5/self.radius[1])
        if disrupt:
            eg = eg.roll(self.components,1)
        energy = (ea*appearance+eg*geometry)/(int(appearance)+int(geometry))
        return energy.reshape(len(a),self.classes,self.components).amin(-1),ea,eg,da,dg

    def winning_modes(self,a,g):
        _,ea,eg,_,_ = self.energies(a,g)
        if self.mode=='strong-appearance':
            return ea.argmin(1)
        if self.mode=='strong-geometry':
            return eg.argmin(1)
        return (ea+eg).argmin(1)

    def forward(self,a,g,disrupt=False):
        return self.energies(a,g,disrupt)[0]



class RelationalTemplates(StrongTemplates):
    """Learn class-discriminative residual coordinates while retaining measured support."""
    def __init__(self,inputs,classes,mode,native_width):
        super().__init__(inputs,classes,mode,native_width)
        del self.shift_a,self.shift_g
        self.center_a = network(self.adim,256,128)
        self.center_g = network(15,256,128)
        self.read_a = nn.LayerNorm(128)
        self.read_g = nn.LayerNorm(128)
        # Softplus keeps a positive contribution from each observed-coordinate radius.
        self.anchor_weight = nn.Parameter(torch.full((2,),-3.))
        self.register_buffer('tail_location',torch.zeros(classes))
        self.register_buffer('tail_scale',torch.ones(classes))

        if mode=='strong-relation-prior':
            self.prior_query = network(256,256,128)

    @torch.no_grad()
    def fit_normal_scale(self,a,g):
        # Cross-class comparability diagnostic on real fit normals only. The
        # monotone transform leaves within-winning-class score ordering intact.
        distances = torch.cat([self(a[ix],g[ix]) for ix in torch.arange(0,len(a),8,device=a.device).split(512)])
        values,ids = distances.min(1)
        levels = values.new_tensor([.5,.95])
        pooled = values.quantile(levels)
        for c in range(self.classes):
            group = values[ids==c]
            weight = len(group)/(len(group)+64)
            q = torch.lerp(pooled,group.quantile(levels),weight) if len(group) else pooled
            self.tail_location[c] = q[0]
            self.tail_scale[c] = (q[1]-q[0]).clamp_min(1e-5)

    def normal_scaled(self,distances):
        values,ids = distances.min(1)
        return (values-self.tail_location[ids])/self.tail_scale[ids]

    def energies(self,a,g,disrupt=False,details=False,embeddings=False,mode_indices=False):
        va,vg,ctx,outer = self.observations(a,g)
        za,zg = (va-self.mean_a)@self.zca_a,(vg-self.mean_g)@self.zca_g
        da,dg = self.distance(za,self.keys_a),self.distance(zg,self.keys_g)
        ra,rg = torch.log1p(da/self.radius[0]),torch.log1p(dg/self.radius[1])
        shortlist = (ra+rg).topk(3,largest=False).indices
        keys = self.template(torch.cat((self.keys_a,self.keys_g),1))
        local = self.point(outer).reshape(len(a),2,8,-1).amax(2)
        qa,qg = self.center_a(za),self.center_g(zg)
        contextual_a = self.context_a(ctx)
        tokens = torch.cat((qa[:,None],qg[:,None],contextual_a,local),1)
        if self.mode not in ('strong-relation-blind','strong-latent-blind'):
            tokens = torch.cat((tokens,keys[shortlist]),1)
        for block in self.blocks:
            tokens = block(tokens)
        ha = F.normalize(self.read_a(qa+tokens[:,0]),dim=-1)
        hg = F.normalize(self.read_g(qg+tokens[:,1]),dim=-1)
        if embeddings:
            return ha,hg,da,dg
        ka = F.normalize(self.center_a(self.keys_a)+keys,dim=-1)
        kg = F.normalize(self.center_g(self.keys_g)+keys,dim=-1)
        angle_a = 1-ha@ka.T
        angle_g = 1-hg@kg.T
        weight = F.softplus(self.anchor_weight)+.01
        ea,eg = angle_a+weight[0]*ra,angle_g+weight[1]*rg
        cost = (ea+(eg.roll(self.components,1) if disrupt else eg))*.5
        extra = {}
        if self.mode=='strong-relation-prior':
            # Predict the prior without the center query or the target-selected shortlist.
            query = self.prior_query(torch.cat((contextual_a.mean(1),local.mean(1)),1))
            log_prior = (12*F.normalize(query,dim=1)@F.normalize(keys,dim=1).T).log_softmax(1)
            def marginal(energy,prior):
                return -(prior-16*energy).reshape(len(a),self.classes,self.components).logsumexp(-1)/16
            result = marginal(cost,log_prior)
            if mode_indices:
                # The winning class integrates modes. Report its most supported posterior mode.
                posterior = (log_prior-16*cost).reshape(len(a),self.classes,self.components)
                winner = result.argmin(1)
                return self.components*winner+posterior[torch.arange(len(a),device=a.device),winner].argmax(1)
            if details:
                extra['uniform-prior'] = marginal(cost,-math.log(keys.shape[0])).amin(1)
                extra['shifted-prior'] = marginal(cost,log_prior.roll(self.components,1)).amin(1)
                extra['misaligned'] = marginal((ea+eg.roll(self.components,1))*.5,log_prior).amin(1)
        else:
            result = cost.reshape(len(a),self.classes,self.components).amin(-1)
        outputs = (result,ea,eg,da,dg)
        return (*outputs,extra) if details else outputs

    def winning_modes(self,a,g):
        if self.mode=='strong-relation-prior':
            return self.energies(a,g,mode_indices=True)
        return super().winning_modes(a,g)


class LatentSupport(RelationalTemplates):
    """Absolute semantic support in learned coordinates with a physical identity prior."""
    def __init__(self,inputs,classes,mode,native_width):
        super().__init__(inputs,classes,mode,native_width)
        for suffix in ('a','g'):
            self.register_buffer('latent_mean_'+suffix,torch.zeros(128))
            self.register_buffer('latent_zca_'+suffix,torch.eye(128))
            setattr(self,'latent_keys_'+suffix,nn.Parameter(torch.zeros(classes*self.components,128)))
        self.latent_native_keys = nn.Parameter(torch.zeros(classes*self.components,native_width))
        self.register_buffer('latent_radius',torch.ones(3))

    @torch.no_grad()
    def initialize_latent(self,a,g,y,classes):
        ids = torch.cat((torch.where(y>=0)[0][::8],torch.stack([torch.where(y==c)[0][0] for c in classes]))).unique()
        chunks = [super(LatentSupport,self).energies(a[ix],g[ix],embeddings=True)[:2] for ix in ids.split(512)]
        label = y[ids]
        coordinates = []
        for suffix,chunk in zip(('a','g'),zip(*chunks)):
            values = torch.cat(chunk)
            mean = values.mean(0)
            residual = values.double()
            for c in classes:
                group = label==c
                residual[group] -= residual[group].mean(0)
            eig,vec = torch.linalg.eigh(residual.T@residual/len(values))
            metric = ((vec*(.9*eig+.1*eig.mean()).clamp_min(1e-8).rsqrt())@vec.T).float()
            getattr(self,'latent_mean_'+suffix).copy_(mean)
            getattr(self,'latent_zca_'+suffix).copy_(metric)
            coordinates.append((values-mean)@metric)
        # Standardized native amplitudes retain the information lost in unit query vectors.
        native = (a[ids,:self.native]-self.center[:self.native])/self.scale[:self.native]
        radii = [[],[],[]]
        for j,c in enumerate(classes):
            va,vg = [v[label==c] for v in coordinates]
            sel = torch.linspace(0,len(va)-1,self.components,device=a.device).long()
            centers = va[sel]
            for _ in range(12):
                assignment = torch.cdist(va,centers).argmin(1)
                centers = torch.stack([va[assignment==k].mean(0) if (assignment==k).any() else v for k,v in enumerate(centers)])
            sl = slice(j*self.components,(j+1)*self.components)
            self.latent_keys_a[sl].copy_(centers)
            self.latent_keys_g[sl].copy_(torch.stack([vg[assignment==k].mean(0) if (assignment==k).any() else vg[sel[k]] for k in range(self.components)]))
            obs = native[label==c]
            self.latent_native_keys[sl].copy_(torch.stack([obs[assignment==k].mean(0) if (assignment==k).any() else obs[sel[k]] for k in range(self.components)]))
            for k,(v,keys) in enumerate(((va,self.latent_keys_a),(vg,self.latent_keys_g),(obs,self.latent_native_keys))):
                radii[k].append(self.distance(v,keys[sl]).amin(1))
        self.latent_radius.copy_(torch.stack([torch.cat(v).quantile(.9) for v in radii]).clamp_min(1e-5))

    def energies(self,a,g,disrupt=False,details=False):
        ha,hg,da,dg = super().energies(a,g,embeddings=True)
        va = (ha-self.latent_mean_a)@self.latent_zca_a
        vg = (hg-self.latent_mean_g)@self.latent_zca_g
        ra = torch.log1p(self.distance(va,self.latent_keys_a)/self.latent_radius[0])
        rg = torch.log1p(self.distance(vg,self.latent_keys_g)/self.latent_radius[1])
        native = (a[:,:self.native]-self.center[:self.native])/self.scale[:self.native]
        rn = torch.log1p(self.distance(native,self.latent_native_keys)/self.latent_radius[2])
        ea = rn if self.mode=='strong-latent-native' else (ra+rn)*.5
        eg = -(-8*rg).log_softmax(1)/8
        cost = (ea+(eg.roll(self.components,1) if disrupt else eg))*.5
        result = cost.reshape(len(a),self.classes,self.components).amin(2)
        outputs = result,ea,eg,da,dg
        if details:
            return (*outputs,{'latent-semantic':ea.amin(1),'symmetric-latent':((ea+rg)*.5).amin(1),
                              'native-amplitude':rn.amin(1),'without-native':((ra+eg)*.5).amin(1)})
        return outputs


def strong_observed_inputs(obs,rows):
    # The native logits and their measured neighborhood means share the stable sensor interface.
    from dataclasses import replace
    semantic,g = public_batch(replace(obs,features=obs.logits),rows)
    a = np.concatenate((obs.features[rows].cpu().numpy(),semantic),1)
    intensity = np.zeros(len(obs.ids),np.float32) if obs.intensity is None else obs.intensity
    xyzi = np.column_stack((obs.xyz,intensity))
    g = wide_inputs(g,*wide_patch(xyzi,rows))
    return torch.from_numpy(a).cuda(),torch.from_numpy(g).cuda()


def make_forward(inputs,classes,mode,native_width=None):
    if mode in ('strong-latent','strong-latent-blind','strong-latent-native'):
        return LatentSupport(inputs,classes,mode,native_width)
    if mode.startswith('strong-relation'):
        return RelationalTemplates(inputs,classes,mode,native_width)
    if mode.startswith('strong-'):
        return StrongTemplates(inputs,classes,mode,native_width)
    if mode.startswith('public-'):
        if mode in ('public-modes','public-mode-unguided','public-mode-center','public-modes-wide'):
            return ContextTemplates(inputs,classes,mode)
        if mode=='public-conditional':
            return ConditionalTemplates(inputs,classes,mode)
        return PublicJoint(inputs,classes,mode)
    if mode in ('context-modes','center-modes','unguided-modes'):
        return ContextTemplates(inputs,classes,mode)
    if mode=='conditional':
        return ConditionalTemplates(inputs,classes,mode)
    return ForwardTemplates(inputs,classes,mode)


def fit_forward(cache, destination, mode, seed, steps, compact, classification, context=None, parent=None, learning_rate=None):
    import time, json, subprocess, resource
    start = time.perf_counter()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    p.seed_all(seed)
    torch.set_num_threads(p.THREADS)
    groups = [[], []]
    records = p.stu_normal_split()[0].records
    public = mode.startswith('public-')
    strong = mode.startswith('strong-')
    native_width = None
    source = public_source() if public else forward_source()
    host_id = p.PUBLIC_SHA if public else p.adapted_host_digest()
    for i in range(350):
        with np.load(cache/f'fit-{i:04}.npz') as sh:
            if (sh['scan'] != records[i]['scan_sha256'] or sh['labels'] != records[i]['label_sha256']
                    or sh['producer'] != source or sh['host'] != host_id):
                raise ValueError('Forward input producer or normal population changed')
            a = sh['a']
            if strong:
                with np.load(context/f'fit-{i:04}.npz') as extra:
                    if (not np.array_equal(sh['slots'],extra['slots']) or sh['host']!=extra['host']
                            or sh['scan']!=extra['scan'] or extra['source']!=strong_source()):
                        raise ValueError('Native feature and context identities differ')
                    native_width = a.shape[1]
                    a = np.concatenate((a,extra['semantic']),1)
            if mode in ('context-modes','center-modes','unguided-modes'):
                import inspect,hashlib
                with np.load(context/f'fit-{i:04}.npz') as extra:
                    if (not np.array_equal(sh['slots'],extra['slots']) or sh['host']!=extra['host']
                            or sh['scan']!=extra['scan'] or extra['source']!=hashlib.sha256(inspect.getsource(context_features).encode()).hexdigest()):
                        raise ValueError('Context cache and normal queries differ')
                    a = np.concatenate((a,extra['context']),axis=1)
            g = sh['g']
            if mode.endswith('-wide') or strong:
                physical_cache = R4_RUNS/'public-wide-inputs' if strong else context
                if strong:
                    g = np.pad(g,((0,0),(0,0),(0,4)))
                with np.load(physical_cache/f'fit-{i:04}.npz') as extra:
                    if (not np.array_equal(extra['slots'],sh['slots']) or extra['scan']!=sh['scan']
                            or extra['source']!=wide_source()):
                        raise ValueError('Broad and local geometry do not match')
                    g = wide_inputs(g,extra['broad'],extra['position'])
            groups[int(i%10 == 9)].append((a,g,sh['y']))
    train, probe = [tuple(torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*group)) for group in groups]
    del groups
    a,g,y = train
    classes = y[y>=0].unique()
    model = make_forward(a.shape[1], len(classes), mode,native_width).cuda()
    model.center.copy_(a.mean(0))
    model.scale.copy_(a.std(0).clamp_min(1e-5))
    if parent is not None:
        saved = torch.load(parent/'core.pt',map_location='cpu',weights_only=True)
        enroll = (mode,saved['mode']) in (('strong-latent','strong-relation'),('strong-latent-blind','strong-relation-blind'))
        native_readout = mode=='strong-latent-native' and saved['mode']=='strong-latent'
        if ((saved['mode']!=mode and not (enroll or native_readout)) or saved['host']!=host_id or saved['inputs']!=a.shape[1]
                or not torch.equal(classes.cpu(),saved['classes'])):
            raise ValueError('Parent model, vocabulary or host differs')
        missing,unexpected = model.load_state_dict(saved['state'],strict=not enroll)
        if enroll:
            if unexpected or set(missing)!={k for k in model.state_dict() if k.startswith('latent_')}:
                raise ValueError('Incomplete relational parent')
            model.eval().initialize_latent(a,g,y,classes)
            model.train()
    elif mode in ('strong-latent','strong-latent-blind','strong-latent-native'):
        raise ValueError('Latent support requires a normal-trained relational initialization')
    elif hasattr(model,"initialize"):
        model.initialize(a,g,y,classes)
    lr = learning_rate if learning_rate is not None else (.0003 if strong else .001)
    opt = torch.optim.AdamW(model.parameters(),lr=lr)
    def labeled(data):
        labels = data[-1]
        return torch.where(torch.isin(labels, classes))[0]
    fit_ids, probe_ids = labeled(train), labeled(probe)
    probe_ids = probe_ids[::max(1,len(probe_ids)//8192)]
    def losses(data, ix):
        distances = model(data[0][ix],data[1][ix])
        target = torch.searchsorted(classes,data[2][ix])
        positive = distances.gather(1,target[:,None]).mean()
        return F.cross_entropy(-16*distances,target), positive, (distances.argmin(1)==target).float().mean()
    history = []
    torch.cuda.synchronize()
    prepared = time.perf_counter()
    generator = torch.Generator(device='cuda').manual_seed(seed+(1000003 if parent else 0))
    for step in range(steps+1):
        if step in (0, steps//4, steps//2, steps):
            with torch.no_grad():
                values = torch.stack([torch.stack(losses(probe,ix))*len(ix) for ix in probe_ids.split(1024)]).sum(0)/len(probe_ids)
            history.append([step,*values.tolist()])
        if step == steps:
            break
        ix = fit_ids[torch.randint(len(fit_ids),(512,),device='cuda',generator=generator)]
        ce, positive, _ = losses(train,ix)
        loss = classification*ce + compact*positive
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite forward fit')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if strong:
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
    if isinstance(model,RelationalTemplates):
        model.eval().fit_normal_scale(a,g)
    destination.mkdir(parents=True, exist_ok=False)
    torch.save(dict(state=model.state_dict(),classes=classes.cpu(),inputs=a.shape[1],mode=mode,host=host_id,native_width=native_width),destination/'core.pt')
    meta = dict(seed=seed,steps=steps,batch=512,compact=compact,classification=classification,seconds=time.perf_counter()-start,
                fit_labeled=len(fit_ids),probe_n=len(probe_ids),classes=classes.tolist(),history=history,
                revision=revision,host=host_id,parent=str(parent) if parent else None,learning_rate=lr,prepare_seconds=prepared-start,passes=steps*512/len(fit_ids),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                parameters=sum(v.numel() for v in model.parameters()),cuda_bytes=torch.cuda.max_memory_allocated())
    (destination/'fit.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)



def restore_forward(path):
    state = torch.load(path/'core.pt',weights_only=True,map_location='cpu')
    model = make_forward(state['inputs'],len(state['classes']),state['mode'],state.get('native_width'))
    model.load_state_dict(state['state'])
    return model.cuda().eval()


@torch.inference_mode()
def forward_score(model,a,g,disrupt=False):
    if model.mode.startswith('public-') and not model.mode.endswith('-wide'):
        g = g[:,:12,:8]
    distances = torch.cat([model(a[ix],g[ix],disrupt) for ix in torch.arange(len(a),device=a.device).split(2048)])
    return distances


def forward_observation_batch(host,xyzi,rows,model):
    if isinstance(model,StrongTemplates):
        return strong_observed_inputs(p.adapted_observations(host,xyzi,np.arange(len(xyzi))),rows)
    if isinstance(model,ContextTemplates):
        a,g = forward_inputs(host,xyzi,np.arange(len(xyzi)))
        context = context_features(xyzi,a,rows)
        a,g = np.concatenate((a[rows],context),axis=1),g[rows]
    else:
        a,g = forward_inputs(host,xyzi,rows)
    return torch.from_numpy(a).cuda(),torch.from_numpy(g).cuda()


def observation_tensors(model,observations,rows):
    if isinstance(model,StrongTemplates):
        return strong_observed_inputs(observations,rows)
    a,g = public_batch(observations,rows)
    if model.mode.endswith('-wide'):
        intensity = np.zeros(len(observations.ids),np.float32) if observations.intensity is None else observations.intensity
        g = wide_inputs(g,*wide_patch(np.column_stack((observations.xyz,intensity)),rows))
    return torch.from_numpy(a).cuda(),torch.from_numpy(g).cuda()


@torch.inference_mode()
def public_prediction(model,observations):
    a,g = observation_tensors(model,observations,np.arange(len(observations.ids)))
    return dict(ids=observations.ids,score=forward_score(model,a,g).amin(1).cpu().numpy(),
                semantic=observations.logits.argmax(1).cpu().numpy(),logits=observations.logits.cpu().numpy())


@torch.inference_mode()
def evaluate_forward(paths,destination):
    import time, resource, subprocess
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    start = time.perf_counter()
    destination.mkdir(parents=True,exist_ok=False)
    models = {path.name:restore_forward(path) for path in paths}
    primary = next(iter(models))
    strong = isinstance(models[primary],StrongTemplates)
    public = models[primary].mode.startswith('public-')
    if any(m.mode.startswith('public-')!=public for m in models.values()):
        raise ValueError('Cannot mix frozen hosts in a matched comparison')
    host = p.PublicLitePT() if public else interface_host('lite')
    names = [*models,'relative','misaligned','donor']
    if isinstance(models[primary],RelationalTemplates):
        names += ['class-scaled']
    if isinstance(models[primary],LatentSupport):
        names += ['latent-semantic','symmetric-latent','native-amplitude','without-native']
    if models[primary].mode=='strong-relation-prior':
        names += ['uniform-prior','shifted-prior']
    if strong:
        names += ['raw-joint','raw-semantic','raw-physical','separate','native-msp','native-energy']
    if public:
        names += ['native-msp','native-energy']
        if isinstance(models[primary],PublicJoint):
            names.append('feature-distance')
    multimode = isinstance(models[primary], ContextTemplates)
    if multimode:
        names += ['context-donor','native-radius']
    if 'appearance-206' in models and 'geometry-206' in models:
        names.append('independent')
    manifest = p.screen_population()
    scans = p.Scans(manifest)
    if public:
        if manifest['sha256']!='d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf':
            raise ValueError('Development manifest differs')
        truth = np.empty(sum(r['normal']+r['anomaly'] for r in scans.records),np.int8)
    else:
        truth = np.load(R4_RUNS/'anchor-192'/'labels.npy',mmap_mode='r')
    if len(truth)!=18904679 or len(scans)!=192:
        raise ValueError('Dev-192 population changed')
    scores = {k:np.empty(len(truth),np.float32) for k in names}
    calibration = {k:[] for k in names}
    instance = np.empty(len(truth),np.int64)
    offsets = [0]
    seconds = []
    native_ids = np.empty(len(truth),np.int16) if strong else None
    def measure(raw,rows,dev_slice=None):
        t = time.perf_counter()
        if strong:
            observed = p.adapted_observations(host,raw['xyzi'],raw['slots'])
            a,g = strong_observed_inputs(observed,rows)
        elif public:
            observed = public_observe(host,raw)
            a,g = public_batch(observed,rows)
            if any(m.mode.endswith('-wide') for m in models.values()):
                g = wide_inputs(g,*wide_patch(raw['xyzi'],rows))
            a,g = torch.from_numpy(a).cuda(),torch.from_numpy(g).cuda()
        else:
            a,g = forward_observation_batch(host,raw['xyzi'],rows,models[primary])
        extra = {}
        if strong:
            core = models[primary]
            chunks = []
            prior_chunks = []
            for ix in torch.arange(len(a),device=a.device).split(2048):
                if core.mode=='strong-relation-prior' or isinstance(core,LatentSupport):
                    d,ea,eg,da,dg,terms = core.energies(a[ix],g[ix],details=True)
                    prior_chunks.append(terms)
                else:
                    d,ea,eg,da,dg = core.energies(a[ix],g[ix])
                ra,rg = torch.log1p(da/core.radius[0]),torch.log1p(dg/core.radius[1])
                chunks.append((d,(ra+rg).amin(1)*.5,ra.amin(1),rg.amin(1),
                               (ea.amin(1)+eg.amin(1))*.5,(ea+eg.roll(core.components,1)).amin(1)*.5))
            d,*diagnostics = [torch.cat(v) for v in zip(*chunks)]
            extra.update(zip(('raw-joint','raw-semantic','raw-physical','separate','misaligned'),diagnostics))
            if isinstance(core,RelationalTemplates):
                extra['class-scaled'] = core.normal_scaled(d)
            if prior_chunks:
                extra.update({k:torch.cat([v[k] for v in prior_chunks]) for k in prior_chunks[0]})
        else:
            d = forward_score(models[primary],a,g)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter()-t)
        out = {primary:d.amin(1),'relative':1-(-16*d).softmax(1).amax(1)}
        out.update(extra)
        if public or strong:
            logits = observed.logits[rows]
            if strong and dev_slice is not None:
                native_ids[dev_slice] = logits.argmax(1).cpu().numpy()
            out.update({'native-msp':1-logits.softmax(1).amax(1),'native-energy':-logits.logsumexp(1)})
            if 'feature-distance' in names:
                core = models[primary]
                z = (a[:,:core.native]-core.center[:core.native])/core.scale[:core.native]
                out['feature-distance'] = torch.cdist(z,core.reference).amin(1)
        for name,model in list(models.items())[1:]:
            out[name] = forward_score(model,a,g).amin(1)
        # Within-scan intervention matched on the genuine predicted identity.
        ids = d.argmin(1)
        order = torch.argsort(ids,stable=True)
        perm = torch.arange(len(a),device=a.device)
        for group in order.split(torch.bincount(ids).tolist()):
            if len(group)>1:
                perm[group] = group.roll(len(group)//2)
        if multimode:
            core = models[primary]
            corrupted = torch.cat((a[:,:core.native],a[perm,core.native:]),1)
            out['context-donor'] = forward_score(core,corrupted,g).amin(1)
            native = F.normalize(a[:,:core.native])@core.whiten
            out['native-radius'] = torch.cat([torch.cdist(chunk,core.keys).square().amin(1)/core.native
                                             for chunk in native.split(2048)])
        out['donor'] = forward_score(models[primary],a,g[perm]).amin(1)
        if not strong:
            out['misaligned'] = forward_score(models[primary],a,g,True).amin(1)
        if 'independent' in names:
            out['independent'] = (out['appearance-206']+out['geometry-206'])/2
        return {k:v.cpu().numpy() for k,v in out.items()}
    records = p.stu_normal_split()[1].records
    for i in CAL_FRAMES:
        raw = p.read_normal_record(records[i])
        for name,value in measure(raw,np.flatnonzero(raw['normal'])).items():
            calibration[name].append(value)
    for i,raw in enumerate(scans):
        rows = np.flatnonzero(raw['targets']>=0)
        sl = slice(offsets[-1],offsets[-1]+len(rows))
        offsets.append(sl.stop)
        if public:
            truth[sl] = raw['targets'][rows]
        elif not np.array_equal(truth[sl],raw['targets'][rows]):
            raise ValueError('Eligible development identities changed')
        for name,value in measure(raw,rows,sl).items():
            scores[name][sl] = value
        ids = raw['instance'][rows]
        instance[sl] = np.where(ids>0,(i+1)*65536+ids.astype(np.int64),0)
        if i%32==0:
            print('Forward development',i,flush=True)
    if offsets[-1]!=len(truth) or truth.sum()!=8450:
        raise ValueError('Incomplete development population')
    breaks = np.flatnonzero(np.r_[True,np.diff([r['sequence'] for r in scans.records])!=0,True])
    slices = [slice(offsets[l],offsets[r]) for l,r in zip(breaks,breaks[1:])]
    weights = np.random.default_rng(206).multinomial(len(slices),np.full(len(slices),1/len(slices)),size=1000)
    parents = {}
    if not public:
        with np.load(R4_RUNS/'r4-lite'/'sequence-draws.npz') as old:
            if not np.array_equal(weights,old['weights']):
                raise ValueError('Paired sequence draws changed')
            parents = {(k if k.startswith('r3') else 'r4-'+k):old['ap_'+k] for k in ('r3-206','r3-207','joint-206','joint-207')}
            if strong:
                parents.update({k:old['ap_'+k] for k in ('original','additive')})
    draws = np.vstack((np.ones(len(slices)),weights))
    stats,boot,hits = {},{},{}
    pos = truth==1
    for name,x in scores.items():
        metrics = p.rank_metrics(x[~pos],x[pos])
        boot[name] = sequence_ap(x,truth,slices,draws)
        if abs(metrics['AP']-boot[name][0])>1e-8:
            raise ValueError('Independent AP mismatch')
        cal = np.concatenate(calibration[name])
        q99 = float(np.quantile(cal,.99,method='higher'))
        ceilings = {}
        for den in (10000,1000,100):
            t = fpr_cutoff(x,truth,den)
            alarm = x>t
            hit = alarm & pos
            ceilings[den] = dict(hits=int(hit.sum()),alarms=int(alarm.sum()-hit.sum()),
                                 instances=int(len(np.unique(instance[hit & (instance>0)]))),
                                 cutoff=float(t),ties=int(((x==t)&~pos).sum()))
            if den==10000:
                hits[name] = hit[pos]
                if strong:
                    ceilings[den]['by_native_class'] = {
                        'false_alarms':np.bincount(native_ids[alarm & ~pos],minlength=19).tolist(),
                        'hits':np.bincount(native_ids[hit],minlength=19).tolist()}
                    ceilings[den]['by_sequence'] = [[int(scans.records[np.searchsorted(offsets,group.start)]['sequence']),
                        int(hit[group].sum()),int((alarm[group] & ~pos[group]).sum())] for group in slices]
        stats[name] = dict(**metrics,ceilings=ceilings,q99=q99,cal_points=len(cal),
                           cal_fpr=float((cal>q99).mean()),transfer_alarms=int((x[~pos]>q99).sum()),
                           transfer_hits=int((x[pos]>q99).sum()))
    contrasts = {}
    for name,samples in {**boot,**parents}.items():
        diff = boot[primary]-samples
        contrasts[name] = dict(delta=float(diff[0]),interval=np.quantile(diff[1:],[.025,.975]).tolist())
        if name in hits:
            contrasts[name].update(gained=int((hits[primary]&~hits[name]).sum()),lost=int((~hits[primary]&hits[name]).sum()))
    publish_shard(destination/'sequence-draws.npz',dict(weights=weights,**boot))
    p.write_json(destination/'result.json',dict(statistics=stats,primary=primary,contrasts=contrasts,revision=revision,
                 manifest=manifest['sha256'],median_primary_seconds=float(np.median(seconds[len(CAL_FRAMES):])),
                 seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 cuda_bytes=torch.cuda.max_memory_allocated()))



@torch.inference_mode()
def public_cost(path,destination):
    """Measure the frozen host and deployed enhancement on matched normal scans."""
    import time, resource
    model = restore_forward(path)
    strong = isinstance(model,StrongTemplates)
    host = interface_host('lite') if strong else p.PublicLitePT()
    timings = []
    records = p.stu_normal_split()[0].records
    for i in (9,179,349):
        raw = p.read_normal_record(records[i])
        measured = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            observations = p.adapted_observations(host,raw['xyzi'],raw['slots']) if strong else public_observe(host,raw)
            torch.cuda.synchronize()
            host_end = time.perf_counter()
            pred = public_prediction(model,observations)
            torch.cuda.synchronize()
            measured.append([host_end-start,time.perf_counter()-host_end])
        rows = np.arange(0,len(raw['slots']),17)
        a,g = observation_tensors(model,observations,rows)
        score = forward_score(model,a,g).amin(1).cpu().numpy()
        delta = float(np.abs(score-pred['score'][rows]).max())
        if (not np.array_equal(pred['ids'],raw['slots'])
                or not np.array_equal(pred['semantic'],observations.logits.argmax(1).cpu().numpy())
                or not np.array_equal(pred['logits'],observations.logits.cpu().numpy())
                or not np.isfinite(pred['score']).all() or not np.allclose(score,pred['score'][rows],atol=1e-5,rtol=1e-5)):
            raise ValueError('Deployment scores, point order, or native output changed')
        timings.append(dict(scan=i,returns=len(raw['slots']),warm_seconds=measured[1:],max_subset_delta=delta))
    p.write_json(destination,dict(checkpoint=str(path),timings=timings,cuda_bytes=torch.cuda.max_memory_allocated(),
                                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def probe_forward(cache, paths, destination, context=None):
    """Measure fitted class coverage and representation variation on held-out normal scans."""
    torch.set_num_threads(2)
    strong = torch.load(paths[0]/'core.pt',map_location='cpu',weights_only=True)['mode'].startswith('strong-')
    host_id = p.adapted_host_digest() if strong else p.PUBLIC_SHA
    source = forward_source() if strong else public_source()
    groups = []
    for i in range(9,350,10):
        with np.load(cache/f'fit-{i:04}.npz') as sh:
            if sh['host']!=host_id or sh['producer']!=source:
                raise ValueError('Probe host or observation producer changed')
            a,g,y = (sh[k][::16] for k in ('a','g','y'))
            if strong:
                with np.load(context/f'fit-{i:04}.npz') as sem:
                    if sem['source']!=strong_source() or sem['scan']!=sh['scan'] or not np.array_equal(sem['slots'],sh['slots']):
                        raise ValueError('Semantic probe sample changed')
                    a = np.concatenate((a,sem['semantic'][::16]),1)
                    g = np.pad(g,((0,0),(0,0),(0,4)))
            if context:
                physical_cache = R4_RUNS/'public-wide-inputs' if strong else context
                with np.load(physical_cache/f'fit-{i:04}.npz') as extra:
                    if (extra['scan']!=sh['scan'] or extra['source']!=wide_source()
                            or not np.array_equal(extra['slots'],sh['slots'])):
                        raise ValueError('Broad probe sample changed')
                    g = wide_inputs(g,extra['broad'][::16],extra['position'][::16])
            groups.append((a,g,y))
    a,g,y = (torch.from_numpy(np.concatenate(group)) for group in zip(*groups))
    results = {}
    for path in paths:
        state = torch.load(path/'core.pt',map_location='cpu',weights_only=True)
        if state['host']!=host_id:
            raise ValueError('Probe checkpoint host differs')
        model = make_forward(state['inputs'],len(state['classes']),state['mode'],state.get('native_width')).eval()
        model.load_state_dict(state['state'])
        cls = state['classes']
        physical = g if strong or model.mode.endswith('-wide') else g[:,:12,:8]
        valid = torch.isin(y,cls)
        with torch.no_grad():
            d = torch.cat([model(a[ix],physical[ix]) for ix in torch.where(valid)[0].split(256)])
            target = torch.searchsorted(cls,y[valid])
            hit = d.argmin(1)==target
            by_class = {}
            for j,c in enumerate(cls.tolist()):
                keep = target==j
                by_class[c] = [int(keep.sum()),int(hit[keep].sum()),int((d.argmin(1)==j).sum())]
            singular = torch.linalg.svdvals((d-d.mean(0)).double()).square()
            prob = singular/singular.sum()
            stats = dict(eligible=int(valid.sum()),observed=len(y),per_class=by_class,
                         accuracy=float(hit.float().mean()),assigned_templates=int(d.argmin(1).unique().numel()),
                         effective_rank=float(torch.special.entr(prob).sum().exp()),
                         absolute_quantiles=d.amin(1).quantile(torch.tensor([.5,.9,.99])).tolist())
            if strong:
                mode_ids = torch.cat([model.winning_modes(a[ix],physical[ix]) for ix in torch.where(valid)[0].split(256)])
                if not torch.equal(mode_ids//model.components,d.argmin(1)):
                    raise ValueError('Winning component does not explain the selected class')
                counts = torch.bincount(mode_ids,minlength=len(cls)*model.components).reshape(len(cls),model.components)
                fraction = counts/counts.sum(1,keepdim=True).clamp_min(1)
                stats['component_assignments'] = counts.tolist()
                stats['occupied_components'] = int((counts>0).sum())
                stats['effective_modes_by_assigned_class'] = torch.where(counts.sum(1)>0,
                    torch.special.entr(fraction).sum(1).exp(),0.).tolist()
        # Gradient through each input on the same real probes, normalized per query.
        ix = torch.where(valid)[0][:128]
        x = a[ix].clone().requires_grad_()
        z = physical[ix].clone().requires_grad_()
        loss = model(x,z).gather(1,torch.searchsorted(cls,y[ix])[:,None]).sum()
        grads = torch.autograd.grad(loss,(x,z),allow_unused=True)
        stats['input_gradient_norms'] = [None if v is None else float(v.flatten(1).norm(dim=1).mean()) for v in grads]
        results[path.name] = stats
    p.write_json(destination,results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    score = tasks.add_parser("predict", help="Score one XYZI scan in its original slot order")
    score.add_argument("scan", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("--checkpoint", type=Path, default=p.ROOT / "model.pt")
    readout=score.add_mutually_exclusive_group()
    readout.add_argument("--reference-core",type=Path,help="Use the fitted R2 verifier directory")
    readout.add_argument("--rules",type=Path,help="Use a trained rule-inclusive checkpoint")
    score.add_argument("--reference-scales",type=Path,help="Normal C scale map from the matched R2 evaluation")
    readout.add_argument("--core",type=Path,help="Use a normal-trained R1 core")
    readout.add_argument("--verification",choices=("original","additive","ec","rules"),default="original")
    tasks.add_parser("refit", help="Reproduce the final fitting stages").add_argument("checkpoint", type=Path)
    validate = tasks.add_parser("validate", help="Evaluate the retained checkpoint on a fixed population")
    validate.add_argument("directory", type=Path)
    validate.add_argument("--population", choices=("archive", "dev-192"), default="dev-192")
    validate.add_argument("--save-evidence", action="store_true", help="Cache per-frame readout inputs during development evaluation")
    evidence = tasks.add_parser("evidence", help="Export one native-resolution evidence shard")
    evidence.add_argument("population", choices=("fit", "calibration", "dev-192"))
    evidence.add_argument("index", type=int)
    evidence.add_argument("output", type=Path)
    tasks.add_parser("normal-cache").add_argument("directory", type=Path)
    tasks.add_parser("development-support").add_argument("directory", type=Path)
    tasks.add_parser("anchor-diagnostics").add_argument("directory", type=Path)
    diagnostics = tasks.add_parser("verify-diagnostics")
    for name in ("anchor","fitted","destination"):
        diagnostics.add_argument(name,type=Path)
    confirm = tasks.add_parser("confirm-ec")
    for name in ("anchor","normal","destination"):
        confirm.add_argument(name,type=Path)
    guidance = tasks.add_parser("guidance")
    for name in ("anchor","normal","destination"):
        guidance.add_argument(name,type=Path)
    prototype = tasks.add_parser("prototype")
    for name in ("anchor","normal","destination"):
        prototype.add_argument(name,type=Path)
    prototype.add_argument("--centers",type=Path,help="Evaluate paired and independent centers already fitted on these normal queries and feature coordinates")
    assignment = tasks.add_parser("assignment")
    for name in ("anchor","normal","destination"):
        assignment.add_argument(name,type=Path)
    cross = tasks.add_parser("cross-fit")
    for name in ("normal","cache","destination"):
        cross.add_argument(name,type=Path)
    cross.add_argument("--mode",choices=("cross","independent"),required=True)
    cross.add_argument("--steps",type=int,default=16384)
    cross.add_argument("--batch",type=int,default=1024)
    cross.add_argument("--width",type=int,default=64)
    cross.add_argument("--seed",type=int,default=206)
    joint = tasks.add_parser("reference-joint")
    for name in ("normal","cache","parent","destination"):
        joint.add_argument(name,type=Path)
    joint.add_argument("--mode",choices=("staged","joint",*TEMPLATE_MODES),required=True)
    joint.add_argument("--steps",type=int,default=8192)
    joint.add_argument("--batch",type=int,default=1024)
    joint.add_argument("--seed",type=int,default=206)
    joint.add_argument("--lr-scale",type=float,default=1.)
    evaluation = tasks.add_parser("reference-evaluate")
    for name in ("anchor","normal","cache","destination"):
        evaluation.add_argument(name,type=Path)
    evaluation.add_argument("fits",type=Path,nargs="+")
    evaluation.add_argument("--donor-pair",nargs=2,action="append",default=[],
                            help="Compare the genuine-minus-donor effects of two named joint fits")
    check = tasks.add_parser("template-check")
    for name in ("anchor","normal","cache","destination"):
        check.add_argument(name,type=Path)
    check.add_argument("fits",type=Path,nargs="+")
    ref = tasks.add_parser("reference-fit")
    for name in ("normal","cache","destination"):
        ref.add_argument(name,type=Path)
    ref.add_argument("--mode",choices=("genuine","blind","semantic","bank","bank-semantic","distribution","distribution-permuted"),required=True)
    ref.add_argument("--steps",type=int,default=32768)
    ref.add_argument("--batch",type=int,default=1024)
    ref.add_argument("--width",type=int,default=64)
    ref.add_argument("--seed",type=int,default=206)
    cache = tasks.add_parser("reference-cache")
    for name in ("anchor","normal","destination"):
        cache.add_argument(name,type=Path)
    r1 = tasks.add_parser("r1")
    for name in ("anchor","normal","destination"):
        r1.add_argument(name,type=Path)
    r1.add_argument("--mode",choices=("clipped","continuous","transfer","marginal","spatial","hinge","marginal-hinge","quality","quality-blind"),required=True)
    r1.add_argument("--steps",type=int,required=True)
    r1.add_argument("--seed",type=int,default=206)
    r1.add_argument("--width",type=int,default=32)
    r1.add_argument("--batch",type=int,default=4096)
    r1.add_argument("--compare-core",type=Path,action="append",default=[])
    r1.add_argument("--probe",action="store_true")
    verifier = tasks.add_parser("verify")
    for name in ("anchor","normal","destination"):
        verifier.add_argument(name,type=Path)
    verifier.add_argument("--probe",action="store_true")
    compare = tasks.add_parser("compare")
    compare.add_argument("anchor", type=Path)
    compare.add_argument("normal", type=Path)
    compare.add_argument("destination", type=Path)
    compare.add_argument("--inputs", choices=("calibrated","continuous"), default="calibrated")
    compare.add_argument("--orientation", choices=("two-sided","upper"), default="two-sided")
    compare.add_argument("--family", choices=("gaussian", "distill", "rank", "cap"), default="gaussian")
    compare.add_argument("--half-seed", type=int)
    tasks.add_parser("interface-cache").add_argument("destination",type=Path)
    fit = tasks.add_parser("interface-fit")
    fit.add_argument("cache",type=Path)
    fit.add_argument("destination",type=Path)
    fit.add_argument("host",choices=("lite","squeeze"))
    fit.add_argument("modes",nargs="+",choices=INTERFACE_MODES)
    fit.add_argument("--seed",type=int,choices=(206,207),default=206)
    fit.add_argument("--steps",type=int,default=4096)
    fit.add_argument("--batch",type=int,default=1024)
    run=tasks.add_parser("interface-evaluate")
    run.add_argument("destination",type=Path)
    run.add_argument("fits",nargs="+",type=Path)
    readout.add_argument("--interface-core",type=Path)
    readout.add_argument("--forward-core",type=Path)
    score.add_argument("--beam-count",type=int,help="Acquisition metadata for a public-host scan, when available")
    score.add_argument("--native-output",type=Path,help="Also save frozen host logits and semantics at original observed slots")
    paired=tasks.add_parser("interface-confirm")
    paired.add_argument("fitted",type=Path)
    paired.add_argument("destination",type=Path)
    timing=tasks.add_parser("interface-cost")
    timing.add_argument("fitted",type=Path)
    timing.add_argument("destination",type=Path)
    wide = tasks.add_parser("public-wide-cache")
    wide.add_argument("destination",type=Path)
    strong_data = tasks.add_parser("strong-cache")
    strong_data.add_argument("destination",type=Path)
    pub = tasks.add_parser("public-cache")
    pub.add_argument("destination",type=Path)
    forward_cache = tasks.add_parser("forward-cache")
    forward_cache.add_argument("destination",type=Path)
    forward_fit = tasks.add_parser("forward-fit")
    forward_fit.add_argument("cache",type=Path)
    forward_fit.add_argument("destination",type=Path)
    forward_fit.add_argument("mode",choices=("joint","appearance","geometry","unguided","conditional","context-modes","center-modes","unguided-modes","public-joint","public-appearance","public-geometry","public-unguided","public-metadata","public-modes","public-mode-unguided","public-mode-center","public-conditional","public-wide","public-modes-wide","strong-joint","strong-unguided","strong-appearance","strong-geometry","strong-relation","strong-relation-blind","strong-relation-prior","strong-latent","strong-latent-blind","strong-latent-native"))
    forward_fit.add_argument("--steps",type=int,default=2048)
    forward_fit.add_argument("--context",type=Path)
    forward_fit.add_argument("--parent",type=Path)
    forward_fit.add_argument("--lr",type=float)
    forward_fit.add_argument("--classification",type=float,default=1.)
    forward_fit.add_argument("--compact",type=float,default=1.)
    forward_fit.add_argument("--seed",type=int,default=206)
    cost = tasks.add_parser("forward-cost",aliases=["public-cost"])
    cost.add_argument("fit",type=Path)
    cost.add_argument("destination",type=Path)
    diag = tasks.add_parser("forward-probe")
    diag.add_argument("cache",type=Path)
    diag.add_argument("destination",type=Path)
    diag.add_argument("fits",type=Path,nargs="+")
    diag.add_argument("--context",type=Path)
    ctx = tasks.add_parser("forward-context")
    ctx.add_argument("cache",type=Path)
    ctx.add_argument("destination",type=Path)
    forward_eval = tasks.add_parser("forward-evaluate")
    forward_eval.add_argument("destination",type=Path)
    forward_eval.add_argument("fits",type=Path,nargs="+")
    tasks.add_parser("rule-parity").add_argument("destination",type=Path)
    tasks.add_parser("rule-gradients").add_argument("destination",type=Path)
    fit_rules = tasks.add_parser("rule-fit")
    fit_rules.add_argument("destination",type=Path)
    fit_rules.add_argument("mode",choices=("physical","semantic","balanced"))
    fit_rules.add_argument("--steps",type=int,default=8192)
    fit_rules.add_argument("--seed",type=int,default=206)
    compare_rules = tasks.add_parser("rule-compare")
    compare_rules.add_argument("destination",type=Path)
    compare_rules.add_argument("paths",type=Path,nargs="+")
    transfer = tasks.add_parser("geometry-transfer")
    transfer.add_argument("parent",type=Path)
    transfer.add_argument("destination",type=Path)
    transfer.add_argument("objective",choices=("direction","metric"))
    transfer.add_argument("--steps",type=int,default=16384)
    transfer.add_argument("--seed",type=int,default=206)
    compare_geometry = tasks.add_parser("geometry-compare")
    compare_geometry.add_argument("destination",type=Path)
    compare_geometry.add_argument("paths",type=Path,nargs="+")
    compare_geometry.add_argument("--physical-donor",action="store_true")
    tasks.add_parser("rule-targets").add_argument("destination",type=Path)
    joint_rules = tasks.add_parser("rule-joint")
    joint_rules.add_argument("parent",type=Path)
    joint_rules.add_argument("targets",type=Path)
    joint_rules.add_argument("destination",type=Path)
    joint_rules.add_argument("scope",choices=("joint","readout"))
    joint_rules.add_argument("--epochs",type=int,default=1)
    joint_rules.add_argument("--seed",type=int,default=206)
    native_rules = tasks.add_parser("native-rules")
    native_rules.add_argument("parent",type=Path)
    native_rules.add_argument("targets",type=Path)
    native_rules.add_argument("destination",type=Path)
    native_rules.add_argument("view",choices=("single","moment"))
    native_rules.add_argument("--steps",type=int,default=16384)
    native_rules.add_argument("--seed",type=int,default=206)
    learn_native = tasks.add_parser("native-learn")
    learn_native.add_argument("parent",type=Path)
    learn_native.add_argument("destination",type=Path)
    learn_native.add_argument("--anchored",action="store_true")
    learn_native.add_argument("--cached-observations",action="store_true",help="Reuse verified measurements of the same frozen native host")
    learn_native.add_argument("--control",type=Path,help="Fit the opposite anchoring condition on the identical observed tensors")
    learn_native.add_argument("--steps",type=int,default=8192)
    learn_native.add_argument("--seed",type=int,default=206)
    shortlist = tasks.add_parser("rule-shortlist")
    shortlist.add_argument("parent",type=Path)
    shortlist.add_argument("reference",type=Path)
    shortlist.add_argument("destination",type=Path)
    rule_timing = tasks.add_parser("rule-cost")
    rule_timing.add_argument("destination",type=Path)
    rule_timing.add_argument("paths",type=Path,nargs="+")
    args = parser.parse_args()
    with threadpool_limits(limits=p.THREADS):
        if args.task == "rule-cost":
            rule_cost(args.paths,args.destination)
        elif args.task == "rule-shortlist":
            shortlist_init(args.parent,args.reference,args.destination)
        elif args.task == "native-learn":
            native_learning(args.parent,args.destination,args.anchored,args.steps,args.seed,args.control,args.cached_observations)
        elif args.task == "native-rules":
            native_fit(args.parent,args.targets,args.destination,args.view,args.steps,args.seed)
        elif args.task == "rule-targets":
            rule_targets(args.destination)
        elif args.task == "rule-joint":
            rule_joint(args.parent,args.targets,args.destination,args.scope,args.epochs,args.seed)
        elif args.task == "geometry-transfer":
            geometry_fit(args.parent,args.destination,args.objective,args.steps,args.seed)
        elif args.task == "geometry-compare":
            geometry_compare(args.destination,args.paths,args.physical_donor)
        elif args.task == "rule-gradients":
            rule_gradients(args.destination)
        elif args.task == "rule-fit":
            rule_fit(args.destination,args.mode,args.steps,args.seed)
        elif args.task == "rule-compare":
            rule_compare(args.destination,args.paths)
        elif args.task == "rule-parity":
            rule_parity(args.destination)
        elif args.task == "strong-cache":
            strong_cache(args.destination)
        elif args.task == "public-wide-cache":
            cache_wide(args.destination)
        elif args.task == "public-cache":
            public_cache(args.destination)
        elif args.task == "forward-cache":
            forward_data(args.destination)
        elif args.task in ("public-cost","forward-cost"):
            public_cost(args.fit,args.destination)
        elif args.task == "forward-probe":
            probe_forward(args.cache,args.fits,args.destination,args.context)
        elif args.task == "forward-context":
            cache_forward_context(args.cache,args.destination)
        elif args.task == "forward-evaluate":
            evaluate_forward(args.fits,args.destination)
        elif args.task == "forward-fit":
            fit_forward(args.cache,args.destination,args.mode,args.seed,args.steps,args.compact,args.classification,args.context,args.parent,args.lr)
        elif args.task == "interface-cache":
            interface_cache(args.destination)
        elif args.task == "interface-cost":
            interface_cost(args.fitted,args.destination)
        elif args.task == "interface-confirm":
            confirm_interface(args.fitted,args.destination)
        elif args.task == "interface-evaluate":
            evaluate_interface(args.fits,args.destination)
        elif args.task == "interface-fit":
            fit_interface(args.cache,args.host,args.seed,args.modes,args.steps,args.batch,args.destination)
        elif args.task == "anchor-diagnostics":
            anchor_diagnostics(args.directory)
        elif args.task == "verify-diagnostics":
            verifier_diagnostics(args.anchor,args.fitted,args.destination)
        elif args.task == "guidance":
            guidance_campaign(args.anchor,args.normal,args.destination)
        elif args.task == "prototype":
            prototype_campaign(args.anchor,args.normal,args.destination,args.centers)
        elif args.task == "assignment":
            assignment_campaign(args.anchor,args.normal,args.destination)
        elif args.task == "confirm-ec":
            confirm_ec(args.anchor,args.normal,args.destination)
        elif args.task == "cross-fit":
            fit_cross_modal(args.normal,args.cache,args.destination,args.mode,args.steps,args.width,args.batch,args.seed)
        elif args.task == "reference-joint":
            fit_joint_reference(args.normal,args.cache,args.parent,args.destination,args.mode,args.steps,args.batch,args.seed,args.lr_scale)
        elif args.task == "template-check":
            check_template_models(args.anchor,args.normal,args.cache,args.destination,args.fits)
        elif args.task == "reference-evaluate":
            evaluate_references(args.anchor,args.normal,args.cache,args.destination,args.fits,args.donor_pair)
        elif args.task == "reference-fit":
            fit_reference(args.normal,args.cache,args.destination,args.mode,args.steps,args.width,args.batch,args.seed)
        elif args.task == "reference-cache":
            reference_cache(args.anchor,args.normal,args.destination)
        elif args.task == "r1":
            if min(args.steps,args.width,args.batch)<=0:
                parser.error("R1 requires positive steps, width and batch")
            r1_campaign(args.anchor,args.normal,args.destination,args.mode,args.seed,args.steps,args.width,args.batch,args.probe,args.compare_core)
        elif args.task == "verify":
            unified_verify(args.anchor,args.normal,args.destination,args.probe)
        elif args.task == "compare":
            compare_readouts(args.anchor,args.normal,args.destination,args.inputs,args.orientation,args.half_seed,args.family)
        elif args.task == "normal-cache":
            normal_cache(args.directory)
        elif args.task == "development-support":
            development_support(args.directory)
        elif args.task == "predict":
            if args.forward_core or args.interface_core:
                if args.forward_core:
                    points = np.fromfile(args.scan,dtype='<f4').reshape(-1,4)
                    observed = (points[:,:3]!=0).any(1)
                    scores = np.zeros(len(points),np.float32)
                    if observed.any():
                        rows = np.arange(observed.sum())
                        model = restore_forward(args.forward_core)
                        if isinstance(model,StrongTemplates):
                            obs = p.adapted_observations(interface_host('lite'),points[observed],np.flatnonzero(observed),
                                                         p.SensorSpec(beam_count=args.beam_count))
                            pred = public_prediction(model,obs)
                            scores[observed] = pred['score']
                            if args.native_output:
                                publish_shard(args.native_output,dict(**pred,slot_count=len(observed)))
                        elif model.mode.startswith('public-'):
                            raw = dict(xyzi=points[observed],slots=np.flatnonzero(observed))
                            sensor = p.SensorSpec(beam_count=args.beam_count)
                            host_inputs = p.PublicLitePT()(raw['xyzi'][:,:3],raw['slots'],raw['xyzi'][:,3],sensor)
                            pred = public_prediction(model,host_inputs)
                            scores[observed] = pred['score']
                            if args.native_output:
                                publish_shard(args.native_output,dict(**pred,slot_count=len(observed)))
                        else:
                            a,g = forward_observation_batch(interface_host('lite'),points[observed],rows,model)
                            scores[observed] = forward_score(model,a,g).amin(1).cpu().numpy()
                else:
                    scores=predict_interface(args.interface_core,args.scan)
                with args.output.open("xb") as handle:
                    scores.tofile(handle)
                raise SystemExit(0)
            if args.rules:
                model=load_rules(args.rules)
            elif args.reference_core:
                model=load_reference_model(args.reference_core,args.reference_scales,args.checkpoint)
            else:
                model=load_scoring_model(args.checkpoint,args.verification,args.core)
            if isinstance(model,RuleTemplates):
                observed,sample = prepare_input(args.scan)
                ids = np.flatnonzero(observed)
                scores = np.zeros(len(observed),np.float32)
                logits = np.empty((0,19),np.float32)
                if len(ids):
                    sample['sensor'] = p.SensorSpec(beam_count=args.beam_count)
                    with torch.inference_mode():
                        if isinstance(model,NativeRules):
                            obs = p.adapted_observations(interface_host('lite'),sample['xyzi'].cpu().numpy(),ids,sample['sensor'])
                            pred = model.predict(obs)
                        else:
                            pred = model.predict(sample)
                    logits = pred['logits'].cpu().numpy()
                    scores[ids] = pred['score'].cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError('Nonfinite rule-inclusive scores')
                if args.native_output:
                    publish_shard(args.native_output,dict(slots=ids,slot_count=len(scores),logits=logits,
                        semantic=logits.argmax(1),score=scores[ids]))
            else:
                scores = predict(model,args.scan)
            with args.output.open("xb") as handle:
                scores.tofile(handle)
        elif args.task == "validate":
            record = p.paper_config()
            p.validate(load_model(p.ROOT / "model.pt"), args.directory.resolve(), record, args.population, save_evidence=args.save_evidence)
        elif args.task == "evidence":
            export_evidence(args.population, args.index, args.output)
        else:
            record = p.paper_config()
            if p.digest(p.ROOT / "intermediate.pt") != record["intermediate_sha256"]:
                raise ValueError("Intermediate weights changed")
            refit(args.checkpoint)
