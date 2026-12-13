"""Train and deploy the joint normal-template A/T/G detector on LiDAR returns."""

import argparse
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import prepare as p
from prepare import GRID_SIZE, SEED

PARENT = p.ROOT / "assets/runs/reliability-207/model.pt"
DEFAULT_CHECKPOINT = p.ROOT / "assets/runs/joint/initial.pt"
OBJECTIVE = "joint-explanation"
APPEARANCE_SOURCE_SHA = "d7e523eca37570d3ed4e103fe74e72d10e69badaf0480aec725e25b0e8cc9c33"


def network(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, outputs)
    )


def other_neighbors(xyz, count):
    distances, near = cKDTree(xyz).query(xyz, k=count + 1, eps=0, workers=4)
    self_entry = near == np.arange(len(xyz))[:, None]
    order = np.argsort(np.where(self_entry, np.inf, distances), axis=1, kind="stable")[:, :count]
    near = np.take_along_axis(near, order, axis=1).astype(np.int32)
    distances = np.take_along_axis(distances, order, axis=1)
    if (near == np.arange(len(xyz))[:, None]).any():
        raise ValueError("Self neighbor remained")
    return near, distances


def surrounding_context(xyz, values, width, ids):
    """Equal-weight neighboring occupied cells. Exclude the query cell in all directions."""
    cells = np.floor(xyz / width).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    keys = np.ravel_multi_index(cells.T, shape)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    sums_by_cell = np.add.reduceat(values[order].astype(np.float64), starts, axis=0)
    means = sums_by_cell / counts.clip(min=1)[:, None]
    requested = inverse[ids]
    bin_ids, reverse = np.unique(requested, return_inverse=True)
    coordinates = cells[first[bin_ids]]
    sums = np.zeros((len(bin_ids), values.shape[1]))
    mass = np.zeros(len(bin_ids), dtype=np.int64)
    # Each occupied face neighbor receives one vote, independent of return density.
    for axis in range(3):
        for sign in (-1, 1):
            shifted = coordinates.copy()
            shifted[:, axis] += sign
            wanted = np.ravel_multi_index(shifted.T, shape)
            idx = np.searchsorted(unique, wanted).clip(max=len(unique) - 1)
            ok = (unique[idx] == wanted) & (counts[idx] > 0)
            sums[ok] += means[idx[ok]]
            mass += ok
    return (sums / mass.clip(min=1)[:, None])[reverse], mass[reverse]


def neighbor_design(sample, encoded, ids):
    xyz = sample["xyzi"][:, :3].detach().cpu().numpy()
    meanings = torch.softmax(-encoded["semantic_full"], dim=1).detach().cpu().numpy()
    blocks = []
    for width in (0.75, 2.25):
        context, count = surrounding_context(xyz, meanings, width, ids)
        blocks.extend((context, count[:, None] / 6))
    return np.column_stack(blocks)


def raw_patch(xyzi, rows):
    # Four actual neighbors and the query share one point MLP. Each token
    # carries relative XYZ, native remission, height and range of the query.
    near, _ = other_neighbors(xyzi[:, :3], 4)
    ids = np.column_stack((rows, near[rows]))
    points = xyzi[ids].copy()
    points[:, :, :3] -= xyzi[rows, None, :3]
    center = xyzi[rows, :3]
    loc = np.column_stack((center[:, 2], np.linalg.norm(center, axis=1) / 50))
    return np.concatenate((points, np.broadcast_to(loc[:, None], (*ids.shape, 2))), axis=2)


def rule_physical(xyzi, rows=None):
    raw = xyzi.detach().cpu().numpy()
    moments = np.column_stack((raw[:, 2:4], raw[:, 2:4] ** 2))
    rows = np.arange(len(raw)) if rows is None else rows
    return torch.as_tensor(
        np.column_stack([surrounding_context(raw[:, :3], moments, width, rows)[0] for width in (0.75, 2.25)]),
        device=xyzi.device,
        dtype=xyzi.dtype,
    )


def native_detail(point, xyz):
    xyz = xyz.astype(np.float64)
    offset = ((xyz - (np.floor(xyz / GRID_SIZE) + 0.5) * GRID_SIZE) / GRID_SIZE).astype(np.float32)
    return torch.cat((point[:, :3] / 50, point[:, 3:], torch.as_tensor(offset, device=point.device)), 1)


def native_measurements(obs, rows):
    """Raw and native measurements before learned projections, in the requested point order."""
    intensity = np.zeros(len(obs.ids), np.float32) if obs.intensity is None else obs.intensity
    xyzi = np.column_stack((obs.xyz, intensity))
    device = obs.features.device
    points = torch.as_tensor(xyzi, device=device)
    detail = native_detail(points[rows], obs.xyz[rows])
    physical = rule_physical(points, rows)
    patch = torch.as_tensor(raw_patch(xyzi, rows), device=device)
    columns = [obs.features[rows], detail, obs.logits[rows], physical]
    return torch.cat(columns, 1), patch, points


def native_components(model, x, patch, extensions=None):
    width = model.native_width
    if model.detail is None:
        a = F.normalize(model.embedding(x[:,:width]),dim=1)
    else:
        detail = model.detail(x[:, width : width + 7])
        a = model.embedding(torch.cat((x[:, :width], detail), 1))
    logits = x[:, width + 7 : width + 7 + model.classes]
    physical = x[:, width + 7 + model.classes : width + 15 + model.classes]
    b, v = model.other_view(a, logits, physical, None if extensions is None else extensions["variance"])
    g, s = model.geometry_transfer(torch.cat((x[:, :width], physical), 1), patch,
                                   None if extensions is None else extensions["geometry"])
    if model.appearance_adapter is not None:
        a, b = a + model.appearance_adapter(a), b + model.appearance_adapter(b)
    if extensions is not None:
        a = a + extensions["appearance"]
        b = b + extensions["alternate"]
        s = s + extensions["support"].reshape_as(s)
    return a, b, g, s, v


class RegionStatistics(torch.autograd.Function):
    """Historical FP64 reductions, with derivatives for the selected order statistics.

    Group and rank are discrete. At a tie use the original stable row order as
    the selected subgradient. A constant group's standard deviation has zero
    subgradient. All reductions run on CPU in original point order.
    """

    @staticmethod
    def forward(ctx, score, group, counts):
        values = score.detach().numpy()
        mean = np.bincount(group, weights=values) / counts
        variance = np.bincount(group, weights=values.astype(np.float64)**2) / counts - mean**2
        std = np.sqrt(np.maximum(variance, 0))
        order = np.lexsort((values, group))
        starts = np.r_[0, np.cumsum(counts[:-1])]
        ranks = ((counts[:, None] - 1) * np.array([0.25, 0.5, 0.75])).astype(int)
        selected = order[starts[:, None] + ranks]
        ctx.save_for_backward(score, *(torch.from_numpy(v) for v in
                              (group.astype(np.int64, copy=False), counts, mean, std, selected)))
        return torch.from_numpy(np.column_stack((mean, std, values[selected])).astype(np.float32))

    @staticmethod
    def backward(ctx, grad):
        score, group, count, mean, std, selected = ctx.saved_tensors
        g = grad.double()
        scaled = torch.where(std > 0, g[:, 1] / std, 0.)
        derivative = (g[group, 0] + scaled[group] * (score.double() - mean[group])) / count[group]
        derivative.index_add_(0, selected.flatten(), g[:, 2:].reshape(-1))
        return derivative.to(score), None, None


def region_structure(xyz, semantic, *, grid_xyz=None):
    """Identify fixed native-semantic surface components and measure their extents.

    A voxel belongs to one native class. Touching occupied voxels of that class
    form a component. Positions are in meters and all actual returns contribute
    once. Query-specific scores and coordinates are addressed by original row.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Membership can be measured in a second sensor grid while physical extents stay in source axes.
    cells = np.floor((xyz if grid_xyz is None else grid_xyz) / 0.3).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    stride = int(np.prod(shape))
    keys = semantic.astype(np.int64) * stride + np.ravel_multi_index(cells.T, shape)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    sources, targets = [], []
    for dx in range(2):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                shift = (dx * shape[1] + dy) * shape[2] + dz
                wanted = unique + shift
                hit = np.searchsorted(unique, wanted).clip(max=len(unique)-1)
                valid = unique[hit] == wanted
                sources.append(np.flatnonzero(valid))
                targets.append(hit[valid])
    src = np.concatenate(sources)
    graph = coo_matrix((np.ones(len(src), dtype=bool), (src, np.concatenate(targets))),
                       shape=(len(unique), len(unique)))
    n, group = connected_components(graph, directed=False)
    group = group[inverse]
    counts = np.bincount(group)
    order = np.argsort(group, kind="stable")
    start = np.r_[0, np.cumsum(counts[:-1])]
    extent = np.maximum.reduceat(xyz[order],start,axis=0) - np.minimum.reduceat(xyz[order],start,axis=0)
    shape_features = np.column_stack((np.log1p(counts), np.log1p(np.linalg.norm(extent[:, :2], axis=1)),
                                      np.log1p(extent[:, 2]))).astype(np.float32)
    return torch.from_numpy(shape_features), group, counts


def region_features(structure, score):
    """Recompute score-dependent statistics on the fixed same-class surface components."""
    shape_features, group, counts = structure
    statistics = RegionStatistics.apply(torch.as_tensor(score).cpu(), group, counts)
    features = torch.cat((shape_features, statistics), dim=1)[group]
    return features.to(score.device) if torch.is_tensor(score) else features.numpy()


class RegionReadout(nn.Module):
    """Select support across an entire physical component for a single return."""

    def __init__(self):
        super().__init__()
        self.weights = network(12, 64, 4)
        nn.init.zeros_(self.weights[-1].weight)
        nn.init.zeros_(self.weights[-1].bias)

    def forward(self, point, region, delta=None):
        # The bounded residual is zero at initialization. The mean and inner
        # quartiles provide four estimates of the region's persistent support.
        representatives = region[:, [3, 5, 6, 7]]
        logits = self.weights(torch.cat((point,region),1))
        shifts = (logits if delta is None else logits + delta).tanh()
        return point[:,0] + ((representatives-point[:,:1])*shifts).mean(1)


class GeometryTransfer(nn.Module):
    """Recover independent physical support coordinates from native features and raw returns."""

    def __init__(self, width):
        super().__init__()
        self.point = network(6, 48, 48)
        self.register_buffer("location", torch.zeros(width + 8))
        self.register_buffer("scale", torch.ones(width + 8))
        self.affine = nn.Linear(width + 8, 64)
        self.hidden = nn.Sequential(
            nn.Linear(width + 8 + 96, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.direction = nn.Linear(192, 64)
        self.excess = nn.Linear(192, 1)
        nn.init.zeros_(self.direction.weight)
        nn.init.zeros_(self.direction.bias)
        nn.init.zeros_(self.excess.weight)
        nn.init.zeros_(self.excess.bias)

    def forward(self, x, patch, direction_delta=None):
        x = ((x - self.location) / self.scale).clamp(-16, 16)
        tokens = self.point(patch)
        h = self.hidden(torch.cat((x, tokens.mean(1), tokens.amax(1)), 1))
        direction = self.affine(x) + self.direction(h)
        if direction_delta is not None:
            direction = direction + direction_delta
        return F.normalize(direction, dim=1), self.excess(h).flatten()


class OrderedNeighborhood(nn.Module):
    """Interpolate the inherited order statistic toward the valid-neighbor mean."""

    def __init__(self):
        super().__init__()
        self.mean_shift = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, value, neighbors, valid, maximum=False, order_weights=None):
        near = torch.as_tensor(neighbors, device=value.device)
        mask = torch.as_tensor(valid, device=value.device)
        values = torch.cat((value[:, None], value[near].masked_fill(~mask, torch.inf)), 1)
        ordered = values.sort(dim=1, stable=True).values
        count = mask.sum(1, keepdim=True) + 1
        if maximum:
            center = ordered.gather(1, count - 1)
        else:
            center = 0.5 * (ordered.gather(1, (count - 1) // 2) + ordered.gather(1, count // 2))
        mean = (value[:, None] + value[near].masked_fill(~mask, 0).sum(1, keepdim=True)) / count
        base = center + self.mean_shift * (mean - center)
        if order_weights is not None:
            logits, fraction = order_weights
            invalid = torch.arange(ordered.shape[1], device=value.device) >= count
            weights = logits.expand_as(ordered).masked_fill(invalid, -torch.inf).softmax(1)
            learned = (weights * ordered.masked_fill(invalid, 0)).sum(1, keepdim=True)
            base = base + fraction * (learned - base)
        return base.flatten()


class RankAttention(nn.Module):
    """Mix ordered observations conditional on the number of valid returns, preserving constants."""
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(2, 9, 9, dtype=torch.float64))

    @torch.no_grad()
    def inherit(self, model):
        for stage, pool in enumerate(model.neighborhood):
            logits, mix = model.extension_readout.order(stage)
            for count in range(1, 10):
                base = torch.zeros(count, dtype=logits.dtype, device=logits.device)
                if stage:
                    base[-1] = 1
                else:
                    base[(count-1)//2] += .5
                    base[count//2] += .5
                base += pool.mean_shift * (1/count - base)
                self.weights[stage,count-1,:count].copy_(base + mix * (logits[:count].softmax(0)-base))

    def forward(self, stage, value, neighbors, valid):
        near = torch.as_tensor(neighbors, device=value.device)
        mask = torch.as_tensor(valid, device=value.device)
        x = torch.cat((value[:,None],value[near].masked_fill(~mask,torch.inf)),1).sort(1).values
        count = mask.sum(1) + 1
        valid_rank = torch.arange(x.shape[1],device=value.device)[None] < count[:,None]
        w = self.weights[stage,count-1,:x.shape[1]].masked_fill(~valid_rank,0)
        # Affine projection preserves an input shift at every learned setting.
        w = w + valid_rank * ((1-w.sum(1))/count)[:,None]
        return (w*x.masked_fill(~valid_rank,0)).sum(1)


def reference_indices(query, bank, count, threads):
    """Stable nearest normal identities for each role, with gradients on selected distances."""
    x, b = query.detach().numpy(), bank.detach().numpy()
    def select(start):
        distances = cdist(x[start:start+512], b)
        rows = np.arange(len(distances))
        ids = np.empty((len(rows),count),np.int64)
        for k in range(count):
            ids[:,k] = distances.argmin(1)
            distances[rows,ids[:,k]] = np.inf
        return ids

    if len(x)<=512:
        return torch.from_numpy(select(0))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return torch.from_numpy(np.concatenate(list(pool.map(select,range(0,len(x),512)))))


class NormalMemory(nn.Module):
    def __init__(self, dimensions, retrieval):
        super().__init__()
        self.search_threads = 16
        self.retrieval = retrieval
        self.metric = nn.Parameter(torch.eye(dimensions, dtype=torch.float64))
        self.bank = nn.Parameter(torch.empty(512, dimensions, dtype=torch.float64))
        self.register_buffer("classes", torch.empty(512, dtype=torch.long))


class JointMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.search_threads = 16
        self.bank = nn.Parameter(torch.empty(512, 128, dtype=torch.float64))
        self.transform = nn.Parameter(torch.eye(128, dtype=torch.float64))
        self.register_buffer("center", torch.zeros(128, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(128, dtype=torch.float64))

    def coordinates(self, features, residual=None):
        query = ((features.double().cpu() - self.center.cpu()) / self.scale.cpu()) @ self.transform.cpu()
        return query if residual is None else query + residual.double().cpu()

    def forward(self, features, *, all_distances=False, residual=None):
        x = self.coordinates(features,residual)
        bank = self.bank.cpu()
        indices = reference_indices(x,bank,4,self.search_threads)
        if all_distances:
            distances = torch.linalg.vector_norm(x[:,None]-bank[indices],dim=2).to(features.device)
            return distances[:,0],indices.to(features.device),distances
        score = torch.linalg.vector_norm(x-bank[indices[:,0]],dim=1).to(features.device)
        return score,indices.to(features.device)


class SharedScene(nn.Module):
    def __init__(self):
        super().__init__()
        self.from_appearance = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 16))
        self.from_geometry = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))

    def forward(self, appearance, geometry):
        a = self.from_appearance(F.normalize(appearance, dim=1) * math.sqrt(48))
        g = self.from_geometry(F.normalize(geometry, dim=1) * math.sqrt(64))
        return a, g


class ReferenceProjection(nn.Module):
    """One two-output projection over hidden pair evidence and measured physical evidence.

    The physical block contracts measurement features with three reference conditions
    before the final sum. This order exactly represents the fitted legacy projection.
    Both the response and routing rows can now use both feature blocks.
    """

    def __init__(self, learned):
        super().__init__()
        self.learned = learned
        self.measured = nn.Parameter(torch.zeros(2, 3, 17))

    def forward(self, hidden, physical=None, condition=None):
        learned = self.learned(hidden)
        if physical is None:
            return learned, None, learned
        # Preserve reduction order independently for each output, including when only
        # the response row occupies the physical block in a migrated checkpoint.
        contributions = torch.stack([((condition @ w) * physical).sum(2) for w in self.measured], dim=2)
        return learned + contributions, contributions, learned

    def anchor(self, hidden, physical, condition):
        # Only the 232 original output coefficients need a frozen copy. Both
        # projections use the same queried keys, pair units and measurements.
        learned = F.linear(hidden, self.anchor_weight, self.anchor_bias)
        return learned + torch.stack([((condition @ w) * physical).sum(2)
                                      for w in self.anchor_measured], dim=2)


RESPONSE_MODES = ("full", "common", "contrast", "routing", "contrast-routing")
INTRINSIC = "intrinsic"


class CenteredUtility(nn.Module):
    """A scalar utility on the four candidates with a fixed inherited level and route.

    Over the reals the response is mean(base) + utility - mean(utility). Evaluate
    that centering about the original four responses to preserve the FP32 function
    of already fitted contrast checkpoints, including near ranking and clipping ties.
    """

    def __init__(self, source):
        super().__init__()
        self.measured = nn.Parameter(source.measured[0].detach().flatten()[1:].clone())
        self.weight = nn.Parameter(source.learned.weight[0].detach().clone())
        self.register_buffer("level_and_route", source.anchor_weight)
        self.register_buffer("offset", source.anchor_bias)
        self.register_buffer("level_physical", source.anchor_measured[0].clone())
        if torch.count_nonzero(source.anchor_measured[1]):
            self.register_buffer("route_physical", source.anchor_measured[1].clone())
        if (not torch.equal(source.learned.weight[1], source.anchor_weight[1])
                or not torch.equal(source.learned.bias[1], source.anchor_bias[1])
                or not torch.equal(source.measured[1], source.anchor_measured[1])):
            # Legacy host-free calls use the raw routing row. Production contrast
            # fits leave this row equal to the inherited route and share its storage.
            self.register_buffer("raw_route", torch.cat((source.learned.weight[1], source.learned.bias[1:],
                                                         source.measured[1].flatten())).detach())
        # These two constant utility terms cancel under centering over the reals.
        # Carry their inherited values solely to reproduce addition rounding.
        self.register_buffer("constant", torch.stack((source.learned.bias[0], source.measured[0, 0, 0])).detach())

    def forward(self, hidden, modulated, physical, condition, *, centered=True):
        design = torch.cat((self.constant[1:], self.measured)).reshape(3, 17)
        if not centered:
            route_weight, route_bias = self.level_and_route[1], self.offset[1:]
            route_physical = getattr(self, "route_physical", None)
            if hasattr(self, "raw_route"):
                route_weight, route_bias, coefficients = self.raw_route.split((self.weight.numel(), 1, 51))
                route_physical = coefficients.reshape(3, 17)
            pair = F.linear(hidden, torch.stack((self.weight, route_weight)),
                            torch.cat((self.constant[:1], route_bias)))
            learned, route = pair.unbind(2)
            if physical is None:
                return learned, route, None, learned
            observed = ((condition @ design) * physical).sum(2)
            if route_physical is not None:
                route = route + ((condition @ route_physical) * physical).sum(2)
            return learned + observed, route, observed, learned

        level, route = F.linear(hidden, self.level_and_route, self.offset).unbind(2)
        # Keep the original matrix product width for reproducible CPU/CUDA GEMM.
        # Padding has no learned coefficient or route, and only column zero is read.
        weight = F.pad(self.weight[None], (0, 0, 0, 1))
        bias = F.pad(self.constant[:1], (0, 1))
        learned = F.linear(modulated, weight, bias)[:, :, 0]
        observed = torch.zeros_like(learned)
        if physical is not None:
            level = level + ((condition @ self.level_physical) * physical).sum(2)
            if hasattr(self, "route_physical"):
                route = route + ((condition @ self.route_physical) * physical).sum(2)
            observed = ((condition @ design) * physical).sum(2)
        change = (learned + observed) - level
        response = level + (change - change.mean(1, keepdim=True))
        return response, route, observed, learned


class TemplateVerifier(nn.Module):
    def __init__(self, context, width=64):
        super().__init__()
        inputs = context + 13
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.register_buffer("initial_keys", torch.zeros(512, width))
        self.tokens = nn.Parameter(torch.zeros(512, 128))
        self.project = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.query = nn.Sequential(nn.Linear(inputs - 4, width), nn.SiLU(), nn.Linear(width, width))
        self.distance = nn.Linear(1, width)
        self.semantic_query = nn.Linear(context, width)
        self.physical_query = nn.Linear(8, width)
        self.match = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 2))
        self.readout = nn.Sequential(nn.Linear(width + 2, width), nn.SiLU(), nn.Linear(width, 1))

    def enable_joint_projection(self, classes):
        # Move the original rank-two projection into the common pair output. Neither
        # its parameter tensors nor their initialization are duplicated.
        self.output = ReferenceProjection(self.match[2])
        self.match = self.match[:2]
        self.compatibility = PhysicalProfile()
        self.relation = TemplateMeasure(classes, self.output.learned.in_features)
        self.response_mode = "full"

    def constrain_response(self, mode):
        if self.response_mode != "full" or mode not in RESPONSE_MODES[1:]:
            raise ValueError("A response constraint needs an unconstrained physical starting point")
        self.response_mode = mode
        self.register_buffer("response_mode_id", torch.tensor(RESPONSE_MODES.index(mode)))
        self.output.register_buffer("anchor_weight", self.output.learned.weight.detach().clone())
        self.output.register_buffer("anchor_bias", self.output.learned.bias.detach().clone())
        self.output.register_buffer("anchor_measured", self.output.measured.detach().clone())

    def use_centered_utility(self):
        if self.response_mode == "full":
            if self.relation.modulation.any() or self.relation.confidence.any():
                raise ValueError("Learned full response and routing cannot migrate to a fixed-route utility")
            self.constrain_response("contrast")
        if self.response_mode != "contrast":
            raise ValueError("Only a fixed-route contrast can migrate to the centered utility")
        self.output = CenteredUtility(self.output)
        self.relation.modulation = nn.Parameter(self.relation.modulation[:, :-1].detach().clone())
        del self.relation.confidence
        self.response_mode = INTRINSIC
        self.response_mode_id.fill_(len(RESPONSE_MODES))

    def template_keys(self):
        return self.initial_keys + self.project(self.tokens)

    def context_logits(self, z, keys):
        semantic = self.semantic_query(z[:, :-13])
        physical = self.physical_query(z[:, -13:-5])
        return tuple((q[:, None] * keys).sum(-1) / math.sqrt(keys.shape[-1]) for q in (semantic, physical))

    def pooling_weights(self, z, keys, logits):
        return sum((logits + q).softmax(1) for q in self.context_logits(z, keys)) * 0.5

    def relation_inputs(self, x, ids, query_delta=None, key_delta=None):
        z = (x - self.mean) / self.scale
        q = self.query(z[:, :-4])
        keys = self.template_keys()[ids]
        if query_delta is not None:
            q = q + query_delta
            keys = keys + key_delta
        return q, keys

    def pair_state(self, x, ids, q, keys, *, measured=None, neighborhood=None, host_prob=None, record=None):
        """Form the two coupled pair outputs and their measure from the same A/T/G state."""
        z = (x - self.mean) / self.scale
        distance = self.distance(z[:, -4:, None])
        query = q[:, None, :].expand_as(keys)
        interactions = torch.cat((query * keys, keys - query, distance), dim=-1)
        hidden = self.match[1](self.match[0](interactions))
        initial_hidden = hidden
        intrinsic = getattr(self, "response_mode", None) == INTRINSIC
        log_mass = None
        if host_prob is not None:
            features = self.relation.features(ids, host_prob, x[:, :-13], z[:, -4:],
                                              self.compatibility, measured, neighborhood)
            # Multiplicative modulation changes the original response and routing units.
            # A zero log-scale leaves the existing activation exactly representable.
            modulation = self.relation.modulation
            if intrinsic:
                modulation = F.pad(modulation, (0, 1))
            changes = (features @ modulation).tanh()
            hidden = hidden * changes[:, :, :-1].exp()
            log_mass = changes[:, :, -1]
        if hasattr(self, "output"):
            physical = condition = None
            if measured is not None:
                physical = self.compatibility.design(measured, neighborhood, ids)
                condition = torch.stack((torch.ones_like(z[:, -4:]), z[:, -4:],
                                         F.cosine_similarity(q[:, None], keys, dim=2)), dim=2)
            if intrinsic:
                surprise, relative, correction, base = self.output(initial_hidden, hidden, physical, condition,
                                                                    centered=host_prob is not None)
            else:
                pair, observed, learned = self.output(hidden, physical, condition)
                if record is not None and measured is not None:
                    correction, base = observed[:, :, 0], learned[:, :, 0]
        else:
            pair = self.match[2](hidden)
        if not intrinsic:
            surprise, relative = pair.unbind(2)
        if intrinsic and host_prob is not None:
            log_mass = torch.zeros_like(relative)
            absolute = self.relation.logits(surprise)
        elif log_mass is not None:
            mode = self.response_mode
            if mode == "full":
                route_response = surprise
            else:
                # Project the *change* from the frozen physical responses. A
                # common change can depend on all four template observations.
                base_response, base_route = self.output.anchor(initial_hidden, physical, condition).unbind(2)
                change = surprise - base_response
                mean_change = change.mean(1, keepdim=True)
                if mode == "common":
                    surprise = base_response + mean_change
                elif mode == "routing":
                    surprise = base_response
                else:
                    surprise = base_response + (change - mean_change)
                route_response = base_response
            if mode in ("common", "contrast"):
                relative = base_route
                log_mass = torch.zeros_like(relative)
            else:
                # In constrained modes an updated response cannot leak back
                # into either normalized set of weights through log q.
                log_mass = log_mass + self.relation.confidence.tanh() * F.logsigmoid(self.relation.logits(route_response))
                relative = relative + log_mass
            absolute = self.relation.logits(surprise)
        attention = self.pooling_weights(z, keys, relative)
        if log_mass is None:
            average = surprise.mean(1, keepdim=True)
        else:
            # Only relative mass enters this mean. Subtracting a shared log mass
            # preserves its value when an absolute compatibility logit is extreme.
            mass = (log_mass - log_mass.amax(1,keepdim=True)).exp()
            average = ((mass / mass.mean(1, keepdim=True)) * surprise).mean(1, keepdim=True)
        if measured is not None and record is not None:
            prior = self.compatibility.agreement(measured, ids)
            physical_logit = torch.logit(prior.double(), eps=1.e-12).to(correction) - correction
            entry = dict(logits=-surprise, anchored_logits=physical_logit, physical_prior=prior,
                         correction=correction, base=-base, surprise=surprise, attention=attention,
                         distance=x[:, -4:], query=q, measured=measured, neighborhood=neighborhood, keys=keys)
            if log_mass is not None:
                entry.update(semantic_match_logits=absolute, relation_mass=mass)
            record.append(entry)
        return surprise, attention, average

    def relations(self, x, ids, query_delta=None, key_delta=None, **inputs):
        q, keys = self.relation_inputs(x, ids, query_delta, key_delta)
        response, attention, _ = self.pair_state(x, ids, q, keys, **inputs)
        return q, response, attention

    def forward(self, x, ids, query_delta=None, key_delta=None, **inputs):
        q, keys = self.relation_inputs(x, ids, query_delta, key_delta)
        surprise, attention, average = self.pair_state(x, ids, q, keys, **inputs)
        return self.readout(torch.cat((q, (attention * surprise).sum(1, keepdim=True), average), 1)).flatten()


def enrolled_class_profiles(counts, global_counts):
    """Class probabilities for a random enrolled draw given each reference identity."""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    global_counts = torch.as_tensor(global_counts, dtype=torch.float64, device=counts.device)
    if (counts.ndim != 2 or global_counts.shape != counts.shape[1:] or (counts < 0).any()
            or (global_counts < 0).any() or global_counts.sum() <= 0):
        raise ValueError("Expected nonnegative enrollment class counts and at least one mapped observation")
    population = (global_counts + .5) / (global_counts.sum() + .5 * len(global_counts))
    return ((counts + 8 * population) / (counts.sum(1, keepdim=True) + 8)).float()


class TemplateMeasure(nn.Module):
    """A reference's class and physical agreement conditions both matching and evidence pooling."""

    def __init__(self, classes, width):
        super().__init__()
        self.register_buffer("classes", torch.full((512, classes), 1. / classes))
        self.register_buffer("location", torch.zeros(()))
        self.register_buffer("scale", torch.ones(()))
        self.modulation = nn.Parameter(torch.zeros(7, width + 1))
        self.confidence = nn.Parameter(torch.zeros(()))

    def logits(self, surprise):
        return (self.location - surprise) / self.scale

    def features(self, ids, host_prob, context, distance, physical, measured, neighborhood):
        profile = self.classes[ids]
        a = 2 * (host_prob[:, None] * profile).sum(2) - 1
        cells = context.reshape(len(context), 2, host_prob.shape[1] + 1)
        coverage = cells[:, :, -1:]
        # Occupied neighboring faces at the two spatial scales vote for the context class.
        surrounding = (cells[:, :, :-1] * coverage).sum(1) / coverage.sum(1).clamp_min(1.e-12)
        c = (2 * (surrounding[:, None] * profile).sum(2) - 1) * (coverage.sum(1) > 0)
        g = 2 * physical.agreement(measured, ids) - 1
        h = 2 * physical.agreement(neighborhood, ids) - 1
        return torch.stack((a, c, g, h, a*g, c*h, distance.tanh()), dim=2)


class MarginalReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.eye(6)[2:])
        self.register_buffer("center", torch.zeros(6))
        self.register_buffer("scale", torch.ones(6))
        self.hidden = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.output = nn.Linear(32, 4)

    def features(self, x):
        z = (x - self.center) / self.scale
        return self.hidden(z[:, None, :] * self.mask)


class EvidenceInteraction(nn.Module):
    """One learnable map of absolute joint distance, context discrepancy and template response."""
    def __init__(self, source):
        super().__init__()
        dims = slice(2,5)
        self.location = nn.Parameter(source.center[dims].clone())
        self.width = nn.Parameter(source.scale[dims].clone())
        first, _, self.shared, _ = source.hidden
        h = first.out_features
        self.input = nn.Linear(3,3*h).to(first.weight)
        self.output = nn.Linear(3*h,3).to(first.weight)
        with torch.no_grad():
            self.input.weight.copy_(torch.block_diag(*(first.weight[:,j:j+1] for j in range(2,5))))
            self.input.bias.copy_(first.bias.repeat(3))
            self.output.weight.copy_(torch.block_diag(*(source.output.weight[j:j+1] for j in range(3))))
            self.output.bias.copy_(source.output.bias[:3])
        self.hidden_width = h

    def forward(self,x):
        z = (x-self.location)/self.width.clamp_min(1.e-8)
        hidden = F.silu(self.input(z)).reshape(-1,3,self.hidden_width)
        return x + self.output(F.silu(self.shared(hidden)).flatten(1))


class JointVerifier(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.verifier = TemplateVerifier(context)
        self.readout = MarginalReadout()
        self.register_buffer("offset", torch.zeros(()))
        self.register_buffer("width", torch.ones(()))

    def forward(self, x, ids, evidence):
        return self.integrate(self.verifier(x, ids), evidence)

    def integrate(self, surprise, evidence, readout=None, *, term_blocks=None):
        c = (surprise - self.offset) / self.width.clamp_min(1.e-8)
        # R1's fourth (shape) branch is absent, including its learned shift.
        if isinstance(self.readout, EvidenceInteraction):
            values = self.readout(torch.cat((evidence[:,2:4],c[:,None]),1))
        else:
            z = torch.cat((evidence, c[:, None], torch.zeros_like(c[:, None])), 1)
            shifts = self.readout.output(self.readout.features(z)).diagonal(dim1=1, dim2=2)
            values = z[:, 2:5] + shifts[:, :3]
        terms = values.clamp(0, 1) if readout is None else readout.calibrate(values, slice(0, 3))
        if term_blocks is not None:
            term_blocks.append(terms)
        return terms.sum(1)


def shortlist_local(model, enc, context, ranges, ids, joint, error, physical, *, term_blocks=None, record=None, distances=None):
    """Verify the four current joint templates with separate appearance and physical queries."""
    if distances is None:
        memory = model.joint_memory
        delta = enc.get("joint_residual")
        metric = hasattr(model, "bank_coordinates")
        features = model.joint_features(enc["appearance"],enc["geometry"],None if metric else delta)
        query = memory.coordinates(features,delta if metric else None)
        distances = torch.cat(
            [
                (x[:, None] - memory.bank.cpu()[j.cpu()]).norm(dim=2)
                for x, j in zip(query.split(4096), ids.split(4096))
            ]
        ).to(context.device)
    x = torch.cat((context, physical, ranges[:, None], torch.log1p(distances).float()), 1)
    if hasattr(model, "evidence_location"):
        d = model.standardize(joint, 3)
        residual = model.standardize(error, 4)
    else:
        q = model.score_quantiles[3]
        e = model.neighbor_quantiles
        d = (joint - q[3]) / (q[2] - q[0])
        residual = (error - e[3]) / (e[2] - e[0])
    z = torch.stack((torch.zeros_like(d), torch.zeros_like(d), d, residual), 1).float()
    scores, states = [], []
    for start in range(0, len(x), 4096):
        block = slice(start, start + 4096)
        inputs, ordered, evidence = x[block], ids[block], z[block]
        if "atg" in enc:
            dq, dk, state = model.post_interaction(enc["atg"][block], ordered, context[block],
                                                   physical[block], ranges[block])
            response = model.shortlist.verifier(inputs, ordered, dq, dk, measured=enc["observed_support"][block],
                                               neighborhood=enc["neighbor_support"][block],
                                               host_prob=enc["host_prob"][block], record=record)
            states.append(state)
        else:
            response = model.shortlist.verifier(inputs, ordered)
        scores.append(model.shortlist.integrate(response, evidence, getattr(model, "extension_readout", None),
                                               term_blocks=term_blocks))
    return torch.cat(scores).double(), torch.cat(states) if states else None


class LearnableReadout(nn.Module):
    """Extend bounded evidence calibration, ordered spatial pooling and region selection.

    Each calibrated channel interpolates between two monotone clipped ramps.
    The mixing weights include the boundary zero exactly. The first ramp uses
    the original shifts and scales upstream. Spatial changes are internal to
    the inherited softmax and tanh, keeping their original ranges.
    """

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(4))
        self.center = nn.Parameter(torch.full((4,), -0.25))
        self.log_scale = nn.Parameter(torch.full((4,), math.log(1.5)))
        self.geometry_mix = nn.Parameter(torch.zeros(()))
        self.order_logits = nn.Parameter(torch.zeros(2, 9, dtype=torch.float64))
        self.order_mix = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.edge_embed = nn.Linear(width, 16)
        self.edge_gate = nn.Linear(32, 1, bias=False)
        self.region_gate = nn.Linear(width, 4)
        nn.init.zeros_(self.edge_gate.weight)
        nn.init.zeros_(self.region_gate.weight)
        nn.init.zeros_(self.region_gate.bias)

    def calibrate(self, z, channels):
        base = z.clamp(0, 1)
        scale = self.log_scale[channels].clamp(-8, 8).exp().to(z)
        other = ((z - self.center[channels].to(z)) / scale).clamp(0, 1)
        return base + self.mix[channels].clamp(0, 1).to(z) * (other - base)

    def order(self, index):
        return self.order_logits[index], self.order_mix[index].clamp(0, 1)

    def edge_delta(self, h, rows, neighbors):
        center, other = h[rows, None], h[neighbors]
        pair = torch.cat((center * other, other - center), dim=-1)
        return self.edge_gate(pair).squeeze(-1)


class NativeR3(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.native_width, self.classes = width, classes
        self.detail = network(7, 32, 32)
        self.embedding = network(width + 32, 96, 48)
        self.appearance_adapter = nn.Linear(48, 48, bias=False)
        self.geometry_transfer = GeometryTransfer(width)
        self.region_readout = RegionReadout()
        self.alternate = network(48 + classes + 8, 192, 49)
        nn.init.zeros_(self.alternate[-1].weight)
        nn.init.zeros_(self.alternate[-1].bias)
        self.register_buffer("input_mean", torch.zeros(48 + classes + 8))
        self.register_buffer("input_scale", torch.ones(48 + classes + 8))
        self.appearance_memory = NormalMemory(48, retrieval="k4")
        self.geometry_memory = NormalMemory(64, retrieval="nearest")
        self.joint_memory = JointMemory()
        self.shared_scene = SharedScene()
        self.shortlist = JointVerifier(2 * (classes + 1))
        self.neighbor_weight = nn.Parameter(torch.empty(2 * (classes + 1), 112))
        self.neighbor_bias = nn.Parameter(torch.empty(112))
        for name, shape in [
            ("view_affine", (2,)),
            ("range_centers", (4,)),
            ("range_scales", (4,)),
            ("score_quantiles", (4, 4)),
            ("neighbor_quantiles", (4,)),
        ]:
            self.register_buffer(name, torch.empty(shape, dtype=torch.float64))
        self.neighborhood = nn.ModuleList(OrderedNeighborhood() for _ in range(2))
        self.edge_attention = network(7, 32, 1)
        nn.init.zeros_(self.edge_attention[-1].weight)
        nn.init.zeros_(self.edge_attention[-1].bias)
        self.calibration_shift = nn.Parameter(torch.zeros(6, dtype=torch.float64))
        self.calibration_log_scale = nn.Parameter(torch.zeros(6, dtype=torch.float64))
        self.appearance_log_weight = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.support_gain = nn.Parameter(torch.ones(6, dtype=torch.float64))
        self.support_offset = nn.Parameter(torch.zeros(6, dtype=torch.float64))

    @staticmethod
    def edge_features(points, probs, rows, neighbors):
        # Pairwise cues are observed at deployment. The target local verifier
        # score never enters the affinity network.
        delta = points[neighbors] - points[rows, None]
        query, surrounding = probs[rows, None], probs[neighbors]
        overlap = torch.minimum(query, surrounding).sum(-1)
        return torch.stack((
            delta[:, :, :2].norm(dim=2).log1p(), delta[:, :, 2].abs().log1p(),
            delta[:, :, 3].abs(), overlap, query.amax(-1).expand_as(overlap),
            surrounding.amax(-1), points[rows, :3].norm(dim=1)[:, None].expand_as(overlap) / 50,
        ), -1)

    def spatial_prediction(self, logits, scores, delta=None, *, weight_blocks=None):
        weights = (logits if delta is None else logits + delta).softmax(-1)
        if weight_blocks is not None:
            weight_blocks.append(weights)
        return (weights * scores).sum(-1)

    def other_view(self, a, logits, physical, variance_delta=None):
        unit = F.normalize(a, dim=1)
        x = torch.cat((unit, logits, physical), 1)
        correction = self.alternate(((x - self.input_mean) / self.input_scale).clamp(-16, 16))
        # The squared RMS radius can include positive conditional view variance.
        variance = correction[:, 48]
        if variance_delta is not None:
            variance = variance + variance_delta.reshape_as(variance)
        return F.normalize(unit + correction[:, :48], dim=1), variance.clamp_min(0)

    def predict(self, observations, *, evidence=None, decomposition=None):
        inputs = native_measurements(observations, np.arange(len(observations.ids)))
        return self.predict_measurements(observations, inputs, evidence=evidence, decomposition=decomposition)

    def encode_measurements(self, obs, inputs, extensions=None):
        if obs.features.shape[1] != self.native_width or obs.logits.shape[1] != self.classes:
            raise ValueError("Native features or vocabulary differ from this fitted semantic adapter")
        x, patch, points = inputs
        values = []
        for start in range(0, len(x), 8192):
            block = slice(start, start + 8192)
            delta = None if extensions is None else {k: v[block] for k, v in extensions.items()}
            values.append(native_components(self, x[block], patch[block], delta))
        a, b, g, s = (torch.cat([r[j] for r in values]) for j in range(4))
        enc = dict(
            appearance=a,
            alternate_appearance=b,
            geometry=g,
            estimated_support=s.clamp(0, 1),
            semantic=-obs.logits,
            semantic_full=-obs.logits,
            physical=x[:, -8:],
        )
        enc["view_variance"] = torch.cat([r[4] for r in values])
        sample = dict(xyzi=points)
        return sample, enc

    def predict_measurements(self, obs, inputs, *, evidence=None, decomposition=None, reference_context=None, rays=None):
        sample, enc = self.encode_measurements(obs, inputs) if rays is None else self.encode_measurements(obs, inputs, rays=rays)
        if reference_context is not None:
            if reference_context.shape != (len(obs.ids), 2 * (self.classes + 1)):
                raise ValueError("Precomputed full-scan reference context is not aligned with source rows")
            enc["reference_context"] = reference_context
        pred = self.score_encoded(sample, enc, evidence=evidence, decomposition=decomposition)
        pred["slots"] = obs.ids
        return pred

    def excess(self, value, q, index, readout=None):
        # Preserve native scalar promotion before applying an adjustable affine
        # calibration and the inherited positive, bounded support transformation.
        z = (value - q[3]) / (q[2] - q[0])
        z = z * self.calibration_log_scale[index].to(z).exp() + self.calibration_shift[index].to(z)
        return z.clamp(0, 1) if readout is None else readout.calibrate(z, 3)

    @staticmethod
    def appearance_coordinates(first, alternate, memory):
        a, b = (F.normalize(v.double().cpu(),dim=1) for v in (first, alternate))
        metric = memory.metric.cpu()
        return ((a+b)*.5) @ metric, ((a-b)*.5) @ metric

    @staticmethod
    def marginal(query, memory, alternate=None):
        # Bank ordering breaks exact ties. Only selected distances carry gradients.
        if alternate is not None:
            query, displacement = NativeR3.appearance_coordinates(query, alternate, memory)
        else:
            query = F.normalize(query.double().cpu(),dim=1) @ memory.metric.cpu()
        bank = memory.bank.cpu()
        count = 1 if memory.retrieval == "nearest" else 4
        ids = reference_indices(query,bank,count,memory.search_threads)
        delta = query - bank[ids[:, -1]]
        if alternate is not None:
            delta = torch.cat((delta, displacement), 1)
        return torch.linalg.vector_norm(delta, dim=1), ids

    def retrieve(self, enc, *, with_distances=False):
        device = enc["semantic"].device
        parts, refs, distances = [], [], []
        start = 0
        for a, g, alt in zip(
            *(enc[k].split(8192) for k in ("appearance", "geometry", "alternate_appearance"))
        ):
            radius, _ = self.marginal(a, self.appearance_memory, alt)
            radius = (radius.square() + enc["view_variance"][start : start + len(a)].double().cpu()).sqrt()
            geo, _ = self.marginal(g, self.geometry_memory)
            delta = enc["joint_residual"][start:start + len(a)] if "joint_residual" in enc else None
            metric = hasattr(self, "bank_coordinates")
            features = self.joint_features(a,g,None if metric else delta)
            residual = delta if metric else None
            selected = self.joint_memory(features,all_distances=with_distances,residual=residual)
            joint,ids = selected[:2]
            if with_distances:
                distances.append(selected[2])
            start += len(a)
            parts.append(
                torch.stack(
                    (radius.to(device) * self.view_affine[0] + self.view_affine[1], geo.to(device), joint), 1
                )
            )
            refs.append(ids)
        radius, geo, joint = torch.cat(parts).T
        result = (radius,geo,joint,torch.cat(refs))
        return (*result,torch.cat(distances)) if with_distances else result

    def joint_features(self, appearance, geometry, delta=None):
        a, g = self.shared_scene(appearance, geometry)
        features = torch.cat((F.normalize(appearance, dim=1), F.normalize(geometry, dim=1), a - g), dim=1)
        return features if delta is None else features + delta

    def neighbor_residual(self, design, target):
        inputs = torch.as_tensor(design, device=target.device, dtype=torch.float32)
        expected = inputs @ self.neighbor_weight + self.neighbor_bias
        return (target - expected).square().sum(1)

    def score_encoded(self, sample, enc, *, evidence=None, decomposition=None, appearance_quantiles=None):
        """Pool marginal appearance, geometry support and four-template compatibility per return."""
        xyz = sample["xyzi"][:, :3].detach().cpu().numpy()
        energy = enc["semantic"]
        device = energy.device
        selected = self.retrieve(enc,with_distances=hasattr(self,"rank_attention"))
        radius,geo,joint,ids = selected[:4]
        context = enc.get("reference_context")
        if context is None:
            design = neighbor_design(sample, enc, np.arange(len(xyz)))
            context = torch.as_tensor(design, device=device, dtype=energy.dtype)
        ranges = torch.linalg.vector_norm(sample["xyzi"][:, :3], dim=1)
        ambiguity = p.semantic_ambiguity(energy)
        values = torch.stack((ambiguity, radius, geo, joint), 1)
        normalized = self.standardize(values[:, :2], slice(0, 2))
        raw = (normalized * self.appearance_log_weight.exp()).sum(1)
        distance = np.linalg.norm(xyz.astype(np.float64), axis=1)
        near, dist = enc["spatial_index"] if "spatial_index" in enc else other_neighbors(xyz, 32)
        near, dist = near[:, :8], dist[:, :8]
        readout = getattr(self, "extension_readout", None)
        knots = self.range_centers
        r = torch.as_tensor(distance, device=knots.device).clamp(knots[0],knots[-1])
        hi = torch.searchsorted(knots,r).clamp(1,len(knots)-1)
        lo = hi-1
        slope = (self.range_scales[hi]-self.range_scales[lo])/(knots[hi]-knots[lo])
        scale = (self.range_scales[lo]+slope*(r-knots[lo])).clamp_min(1.e-8)
        smooth = self.rank_attention(0, raw/scale, near, dist <= 1.)
        composed = self.rank_attention(1, smooth, near, dist <= .25)
        if appearance_quantiles is None:
            appearance_quantiles = torch.quantile(composed, composed.new_tensor([0.25, 0.5, 0.75]))
        low, mid, high = appearance_quantiles
        if evidence is not None:
            evidence["appearance_quantiles"] = appearance_quantiles
        if high - low <= 1e-12:
            raise ValueError("Degenerate scan scale")
        appearance = (composed - mid) / (high - low)
        scale_support = enc["estimated_support"]
        z = self.standardize(geo, 2) * self.calibration_log_scale[0].to(geo).exp() + self.calibration_shift[0].to(geo)
        distance_support = readout.calibrate(z, 3)
        geom = torch.maximum(distance_support, scale_support)
        if readout is not None:
            mean = (distance_support + scale_support) * 0.5
            geom = geom + readout.geometry_mix.clamp(0, 1) * (mean - geom)
        target = torch.cat([F.normalize(enc[k], dim=1) for k in ("appearance", "geometry")], 1)
        neighbors = torch.as_tensor(near, device=device, dtype=torch.long)
        probs = (-energy).softmax(1)
        enc["host_prob"] = probs
        row_blocks = torch.arange(len(xyz), device=device).split(8192)
        # Compute the eight shared affinities once. Before verification these weights pool
        # observations, independent of template and score. The inherited spatial readout
        # can subsequently refine the same logits with the verifier's joint relation.
        logits = torch.cat([self.edge_attention(self.edge_features(sample["xyzi"], probs, rows, neighbors[rows])
                                                ).squeeze(-1) for rows in row_blocks])
        if "observed_support" in enc:
            enc["neighbor_support"] = torch.cat([(logits[rows].softmax(1)[:, :, None]
                                                  * enc["observed_support"][neighbors[rows]]).sum(1)
                                                 for rows in row_blocks])
        term_blocks = [] if decomposition is not None else None
        record = [] if evidence is not None else None
        local_score, relation = shortlist_local(
            self, enc, context, ranges, ids, joint, self.neighbor_residual(context, target), enc["physical"],
            term_blocks=term_blocks, record=record, distances=selected[4] if len(selected)>4 else None
        )
        if "explanation" in enc:
            # The joint posterior affects point evidence, learned neighborhood
            # weights and regional gains in the same graph as inherited evidence.
            dense = enc["explanation"]
            local_score = local_score + dense["score"]
            relation = relation + dense["message"]
            if evidence is not None:
                evidence["explanation"] = dense
        delta = readout.region_gate(relation) if relation is not None else None
        gain = self.point_gain * (1 + delta[:,:3].double().tanh())
        a = appearance * gain[:,0] + self.point_offset[0]
        g = geom * gain[:,1] + self.point_offset[1]
        delta = delta[:,3:]
        semantic = energy.argmin(1)
        edge_state = readout.edge_embed(relation) if relation is not None else None
        blocks = []
        weight_blocks = [] if decomposition is not None else None
        for rows in row_blocks:
            ids_near = neighbors[rows]
            edge_delta = readout.edge_delta(edge_state, rows, ids_near) if relation is not None else None
            blocks.append(self.spatial_prediction(logits[rows], local_score[ids_near], edge_delta, weight_blocks=weight_blocks))
        local = torch.cat(blocks)
        if hasattr(self, "rank_attention"):
            local = local * gain[:,2]
        if evidence is not None:
            evidence.update({k: enc[k] for k in ("appearance", "alternate_appearance", "geometry",
                                                  "estimated_support", "view_variance", "physical")})
            if "joint_residual" in enc:
                evidence["joint_residual"] = enc["joint_residual"]
            if record:
                evidence["compatibility"] = {k: torch.cat([r[k] for r in record]) for k in record[0]}
            evidence.update(reference_context=context, range=ranges, estimated_support=scale_support)
            evidence["neighbors"] = neighbors
            evidence.update(A=appearance, G=geom, local_score=local_score, spatial=local)
            evidence.update(
                reference_ids=ids, appearance_radius=radius, geometry_distance=geo, joint_distance=joint
            )
        score = (a + g + local).float()
        point = torch.stack((score, a.float(), g.float(), local.float()), 1)
        structure = region_structure(xyz, semantic.detach().cpu().numpy())
        region = region_features(structure, score)
        score = self.region_readout(point, region, delta)
        if evidence is not None:
            evidence.update(point_before_region=point, region=region, region_groups=structure[1])
        if decomposition is not None:
            decomposition.update(region_structure=structure, region_delta=delta, local_terms=torch.cat(term_blocks),
                                 edge_weights=torch.cat(weight_blocks))
        return dict(score=score, semantic=semantic, logits=-energy)


def attention_block(width, heads):
    return nn.TransformerEncoderLayer(width, heads, 3 * width, dropout=0., activation="gelu",
                                      batch_first=True, norm_first=True)


class RelativeMetric(nn.Module):
    """Change a fitted metric W to W(I+D), with ||D||_2 < 1/2."""

    def __init__(self, width):
        super().__init__()
        self.displacement = nn.Parameter(torch.zeros(width, width, dtype=torch.float64))

    def forward(self, original):
        delta = self.displacement
        return original + original @ (0.5 * delta / (1 + torch.linalg.vector_norm(delta)))


def occupied_cells(xyz, meters):
    cells = np.floor(xyz.astype(np.float64) / meters).astype(np.int64)
    cells -= cells.min(0)
    key = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    return inverse, counts, order


def cell_support(xyz, inverse, counts, order):
    """Cell count, horizontal extent, vertical relief and RMS orthogonal plane departure (metres).

    The minimum eigenvalue of centered metric covariance is the least-squares plane residual variance.
    Fewer than four returns always admit a plane through every observed point.
    """
    starts = np.r_[0, counts.cumsum()[:-1]]
    ordered = xyz[order].astype(np.float64)
    center = np.add.reduceat(ordered, starts, axis=0) / counts[:, None]
    offsets = ordered - np.repeat(center, counts, axis=0)
    outer = offsets[:, :, None] * offsets[:, None, :]
    covariance = np.add.reduceat(outer, starts, axis=0) / counts[:, None, None]
    spread = covariance.diagonal(axis1=1, axis2=2)
    thickness = np.zeros(len(counts))
    valid = counts >= 4
    thickness[valid] = np.sqrt(np.linalg.eigvalsh(covariance[valid])[:, 0].clip(min=0))
    evidence = np.column_stack((np.log1p(counts), np.sqrt(spread[:, :2].sum(1)), np.sqrt(spread[:, 2]), thickness))
    return evidence[inverse].astype(np.float32)


def measured_support(xyz):
    return np.column_stack([cell_support(xyz, *occupied_cells(xyz, width)) for width in (0.35, 1.4)])


class PhysicalProfile(nn.Module):
    """A template’s enrolled physical profile supplies the measured block of the joint projection."""

    def __init__(self):
        super().__init__()
        self.register_buffer("profiles", torch.zeros(512, 8))
        self.register_buffer("scale", torch.ones(8))

    def agreement(self, measured, ids):
        residual = (measured[:, None] - self.profiles[ids]) / self.scale
        return (-0.5 * residual.square().mean(2)).exp()

    def design(self, measured, neighborhood, ids):
        means = self.profiles[ids]
        center_delta = (measured[:, None] - means) / self.scale
        neighbor_delta = (neighborhood[:, None] - means) / self.scale
        return F.pad(torch.cat((center_delta.square(), neighbor_delta.square()), 2), (1, 0), value=1.)


class ScanHierarchy(nn.Module):
    """Aggregate learned appearance and raw-return states within nested metric cells."""

    def __init__(self, native_width, classes, width):
        super().__init__()
        self.appearance = network(native_width + classes + 7, 2 * width, width)
        self.point = network(6, width, width)
        self.local = network(2 * width, 2 * width, width)
        self.appearance_levels = nn.ModuleList(network(2 * width + 4, 2 * width, width) for _ in range(2))
        self.physical_levels = nn.ModuleList(network(2 * width + 4, 2 * width, width) for _ in range(2))

    def forward(self, observations, inputs):
        measured, patch, points = inputs
        # Omit the eight inherited physical moments from the appearance input.
        appearance = self.appearance(measured[:, :-8])
        local = []
        for block in patch.split(2048):
            fine = self.point(block)
            local.append(self.local(torch.cat((fine.mean(1), fine.amax(1)), 1)))
        geometry = torch.cat(local)
        xyz = observations.xyz
        support = []
        for meters, appearance_level, physical_level in zip(
            (0.35, 1.4), self.appearance_levels, self.physical_levels
        ):
            inverse, counts, indices = occupied_cells(xyz, meters)
            support.append(cell_support(xyz, inverse, counts, indices))
            order = torch.as_tensor(indices, device=points.device)
            group = torch.as_tensor(inverse, device=points.device)
            count = torch.as_tensor(counts, device=points.device)
            features = torch.cat((appearance, geometry, points[:, :3]), 1)
            mean = torch.segment_reduce(features[order], "mean", lengths=count)[group]
            a, g, center = mean.split((appearance.shape[1], geometry.shape[1], 3), dim=1)
            location = torch.cat(((points[:, :3] - center) / meters, count[group, None].log1p()), 1)
            # Each scale conveys its own surface state and position within the cell.
            # Appearance and raw geometry stay independent until template interaction.
            appearance = appearance + appearance_level(torch.cat((appearance, a, location), 1))
            geometry = geometry + physical_level(torch.cat((geometry, g, location), 1))
        return torch.stack((appearance, geometry), 1), torch.as_tensor(np.column_stack(support), device=points.device)


def angular_context(xyz, count=8):
    """Leave the entire target direction out before encoding any return.

    Work on the unit sphere, so no distance-dependent index or host receptive
    field can disclose the target range. Group repeated rays at float32
    directional resolution. Each distinct direction contributes one mean.
    """
    points = xyz.astype(np.float64)
    depth = np.linalg.norm(points, axis=1)
    if not (np.isfinite(depth) & (depth > 0)).all():
        raise ValueError("Return prediction requires finite positive ranges")
    directions, inverse = np.unique(np.round(points / depth[:, None], 6), axis=0, return_inverse=True)
    observed = np.log(depth)
    if len(directions) == 1:
        return np.zeros((len(xyz), 1, 6), np.float32), observed, False
    neighbors, _ = other_neighbors(directions, min(count, len(directions) - 1))
    means = np.bincount(inverse, weights=observed) / np.bincount(inverse)
    nearby = means[neighbors]
    center = nearby.mean(1, keepdims=True)
    context = np.concatenate(
        (
            directions[neighbors] - directions[:, None],
            (nearby - center)[..., None],
            nearby[..., None],
            np.broadcast_to(nearby.std(1, keepdims=True), nearby.shape)[..., None],
        ),
        axis=2,
    )
    return context[inverse].astype(np.float32), observed, True


class JointExplanation(nn.Module):
    """Dense normal explanations with a common latent identity for A, T and G.

    Every parameter starts from a fitted tensor, a deterministic expansion
    or a neutral coordinate. The four 64-wide groups carry distinct inputs.
    The block-diagonal initial weights are dense trainable matrices thereafter.
    """

    def __init__(self, source, depth=15):
        super().__init__()
        from copy import deepcopy

        width = source.width
        self.layers = nn.ModuleList(attention_block(4 * width, 16) for _ in range(depth))
        original = source.interaction.state_dict()
        with torch.no_grad():
            for layer in self.layers:
                for name, parameter in layer.named_parameters():
                    tensor = original[name]
                    # MultiheadAttention packs Q, K and V consecutively.
                    parts = tensor.chunk(3) if "in_proj" in name else (tensor,)
                    expanded = torch.cat(
                        [
                            torch.block_diag(*([part] * 4)) if part.ndim == 2 else part.repeat(4)
                            for part in parts
                        ]
                    )
                    if "out_proj" in name or "linear2" in name:
                        expanded = expanded / math.sqrt(depth)
                    parameter.copy_(expanded)
        self.ray = deepcopy(source.hierarchy.point)
        self.shape = deepcopy(source.hierarchy.local)
        self.location = nn.Parameter(source.interaction.self_attn.in_proj_weight[:width].detach().clone())
        self.spread = nn.Parameter(
            source.interaction.self_attn.in_proj_weight[width : 2 * width].detach().clone()
        )
        self.log_precision = nn.Parameter(torch.zeros(2))
        # Preserve all inherited metric coordinates, edge logits and point
        # scores exactly while allowing nonzero derivatives into these maps.
        self.coordinates = nn.Linear(4 * width, 128, bias=False)
        self.message = nn.Linear(4 * width, width, bias=False)
        self.support = nn.Linear(4, 1, bias=False)
        for head in (self.coordinates, self.message, self.support):
            nn.init.zeros_(head.weight)

    def ray_query(self, context):
        # Only neighboring raw rays and global normal keys enter here.
        # A Student-t(3) per template models log range in metres. The local
        # spread is positive even for constant-depth or single-ray context.
        features = self.ray(context)
        return self.shape(torch.cat((features.mean(1), features.amax(1)), 1))

    def predict_rays(self, context, query, dictionary):
        base = context[:, :, 4].mean(1, keepdim=True)
        scale = context[:, :, 5].mean(1, keepdim=True) + torch.finfo(context.dtype).eps ** 0.5
        normalized = F.normalize(query)
        mu = base + scale * ((normalized @ self.location) @ dictionary)
        sigma = scale * F.softplus((normalized @ self.spread) @ dictionary)
        return mu, sigma

    def forward(self, rays, independent, tokens, keys, summaries, near, interaction):
        context, observed, available = rays
        context = torch.as_tensor(context, device=keys.device)
        observed = torch.as_tensor(observed, device=keys.device, dtype=keys.dtype)
        # Only the verification path can attend across observed returns.
        # Each center role queries A, T and G of every metric neighbor.
        # Use the inherited projections once per point, not once per edge.
        dictionary = F.normalize(keys).T
        queries = torch.cat([self.ray_query(c) for c in context.split(2048)])
        priors = (F.normalize(queries) @ dictionary * math.sqrt(keys.shape[1])).log_softmax(1)
        if not available:
            priors = torch.full_like(priors, -math.log(len(keys)))
        templates = priors.exp() @ keys
        roles = torch.stack((independent[:, 0], templates, independent[:, 1]), 1)
        attention = interaction.self_attn
        qkv = F.linear(interaction.norm1(roles), attention.in_proj_weight, attention.in_proj_bias)
        q, k, values = (t.unflatten(-1, (attention.num_heads, -1)) for t in qkv.chunk(3, -1))
        outputs = []
        for start in range(0, len(context), 2048):
            rows = slice(start, start + 2048)
            prior, query = priors[rows], queries[rows]
            mu, sigma = self.predict_rays(context[rows], query, dictionary)
            if available:
                z = (observed[rows, None] - mu) / sigma
                nll = math.log(math.pi * math.sqrt(3) / 2) + sigma.log() + 2 * torch.log1p(z.square() / 3)
            else:
                nll = torch.zeros_like(prior)
            # A and G preserve their independent states. T is a soft read
            # over every joint identity, without aligning marginal bank rows.
            template = templates[rows]
            a, g = independent[rows].unbind(1)
            u, v = tokens[rows].unbind(1)

            def neighbors(value):
                return value[near[rows]].flatten(1, 2).transpose(1, 2)

            attended = F.scaled_dot_product_attention(
                q[rows].transpose(1, 2), neighbors(k), neighbors(values)
            )
            spatial = attention.out_proj(attended.transpose(1, 2).flatten(2))
            sa, st, sg = (spatial + summaries[[0, 2, 1]]).unbind(1)
            x = torch.stack(
                (
                    torch.cat((a, u, sa, a - u), 1),
                    torch.cat((template, query, st, template - st), 1),
                    torch.cat((g, v, sg, g - v), 1),
                ),
                1,
            )
            for layer in self.layers:
                x = layer(x)
            app, latent, geom = x.unbind(1)
            # Both energies use the same identity j. Softmax is over the
            # context prior only. Do not normalize away absolute mismatch.
            precision = self.log_precision.exp()

            def energy(state, scale):
                embedding = state.unflatten(1, (4, -1)).mean(1)
                return scale * (1 - F.normalize(embedding) @ dictionary)

            ea, eg = energy(app, precision[0]), energy(geom, precision[1])
            log_physical = prior - nll
            joint = log_physical - ea - eg

            def cost(log_mass):
                return -torch.logsumexp(log_mass, 1)

            physical = cost(log_physical)
            support = torch.stack((cost(joint), cost(prior - ea), cost(prior - eg), physical), 1)
            state = (app + latent + geom) / 3
            result = (self.coordinates(state), self.message(state), self.support(support).flatten(), support)
            if torch.is_grad_enabled():
                result += (prior, joint)
            outputs.append(result)
        names = ("coordinates", "message", "score", "costs", "prior", "joint")
        return {name: torch.cat(parts) for name, parts in zip(names, zip(*outputs, strict=True))}


class FunctionPreservingATG(NativeR3):
    """Joint template inference with inherited sparse coordinates and dense verification."""

    def __init__(self, native_width, classes, width=64):
        super().__init__(native_width, classes)
        self.width = width
        self.hierarchy = ScanHierarchy(native_width, classes, width)
        self.bank_projection = nn.ModuleList(nn.Linear(size, width) for size in (48, 64, 128))
        self.template_identity = nn.Parameter(torch.randn(3, 512, width) * 0.02)
        self.template_pool = nn.Parameter(torch.randn(3, width) * 0.02)
        self.role = nn.Parameter(torch.randn(6, width) * 0.02)
        self.interaction = attention_block(width, 4)
        self.expansion = nn.ModuleDict({
            "appearance": nn.Linear(width, 48), "alternate": nn.Linear(width, 48),
            "variance": nn.Linear(width, 1), "geometry": nn.Linear(width, 64),
            "support": nn.Linear(width, 1), "joint_residual": nn.Linear(2 * width, 128),
        })
        self.blind_semantic = network(2 * (classes + 1), width, width)
        self.blind_physical = network(9, width, width)
        self.blind_query = nn.Linear(2 * width, width)
        self.query_delta = nn.Linear(width + 1, 64)
        self.key_delta = nn.Linear(width + 1, 64)
        self.extension_readout = LearnableReadout(width)
        self.shortlist.verifier.enable_joint_projection(classes)
        self.register_buffer("reference_prior", torch.full((4, 512), 1. / 512))
        for head in (*self.expansion.values(), self.query_delta, self.key_delta):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for memory, name in self.metric_parameters():
            size = getattr(memory, name).shape[1]
            nn.utils.parametrize.register_parametrization(memory, name, RelativeMetric(size))
            memory.parametrizations[name].original.requires_grad_(False)

    def learn_pooling(self):
        if hasattr(self, "rank_attention"):
            return
        self.rank_attention = RankAttention().to(self.range_scales.device)
        self.rank_attention.inherit(self)
        # One relation query controls both the three point evidence coordinates
        # and the four regional representatives. Preserve the fitted regional rows.
        old = self.extension_readout.region_gate
        gate = nn.Linear(old.in_features,7).to(old.weight)
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.zero_()
            gate.weight[3:].copy_(old.weight)
            gate.bias[3:].copy_(old.bias)
        self.extension_readout.region_gate = gate
        self.point_gain = nn.Parameter(torch.cat((self.support_gain[:2].detach(), self.support_gain.new_ones(1))))
        self.point_offset = nn.Parameter(self.support_offset[:2].detach().clone())
        del self.support_gain, self.support_offset
        self.shortlist.readout = EvidenceInteraction(self.shortlist.readout)
        del self.neighborhood, self.extension_readout.order_logits, self.extension_readout.order_mix
        scales = self.range_scales
        del self.range_scales
        self.range_scales = nn.Parameter(scales)
        output = self.shortlist.verifier.output
        output.level_physical = nn.Parameter(output.level_physical)
        self.shortlist.offset = nn.Parameter(self.shortlist.offset)
        self.shortlist.width = nn.Parameter(self.shortlist.width)

    def learn_evidence_scale(self):
        q = torch.cat((self.score_quantiles, self.neighbor_quantiles[None]))
        self.evidence_location = nn.Parameter(torch.cat((q[:2, 1], q[2:, 3])))
        self.evidence_width = nn.Parameter(q[:, 2] - q[:, 0])
        del self.score_quantiles, self.neighbor_quantiles

    def standardize(self, observation, index):
        return (observation - self.evidence_location[index]) / self.evidence_width[index].clamp_min(1.e-8)

    def metric_parameters(self):
        return ((self.appearance_memory, "metric"), (self.geometry_memory, "metric"),
                (self.joint_memory, "transform"))

    @torch.no_grad()
    def learn_direct_summaries(self, summaries=None):
        """Initialize the two sufficient vectors from live pools or a serialized reduced field."""
        if summaries is None:
            _, pooled = self.template_tokens()
            summaries = pooled[:2]
        self.marginal_summaries = nn.Parameter(summaries.detach().clone())
        self.joint_template_projection = self.bank_projection[2]
        self.joint_identity = nn.Parameter(self.template_identity[2].detach().clone())
        self.joint_pool = nn.Parameter(self.template_pool[2].detach().clone())
        self.role = nn.Parameter(torch.cat((self.role[:2], self.role[-2:])).detach())
        del self.bank_projection, self.template_identity, self.template_pool

    def template_tokens(self):
        if hasattr(self, "marginal_summaries"):
            keys = self.joint_template_projection(self.joint_memory.bank.float()) + self.joint_identity + self.role[-2]
            weights = (keys*self.joint_pool).sum(1).div(math.sqrt(self.width)).softmax(0)
            # The native batched CUDA reduction uses a different FP32 sum order
            # for a singleton batch. A stride-zero view retains exact initialization.
            weighted_keys = keys * weights[:,None]
            pooled = weighted_keys.expand(2,-1,-1).sum(1)[0]
            return keys, torch.cat((self.marginal_summaries,pooled[None]))
        banks = (self.appearance_memory.bank, self.geometry_memory.bank, self.joint_memory.bank)
        keys = torch.stack([project(bank.float()) for project, bank in zip(self.bank_projection, banks)])
        keys = keys + self.template_identity + self.role[2:5, None]
        # One bank-wide normal knowledge token per role, independent of the scan.
        weights = (keys * self.template_pool[:, None]).sum(2).div(math.sqrt(self.width)).softmax(1)
        return keys[2], (keys * weights[:, :, None]).sum(1)

    def pre_interaction(self, tokens, global_templates):
        roles = tokens + self.role[None, :2]
        inputs = torch.cat((roles, global_templates.expand(len(tokens), -1, -1)), 1)
        return self.interaction(inputs)[:, :2]

    def encode_measurements(self, obs, inputs, *, rays=None):
        independent, measured = self.hierarchy(obs, inputs)
        a, g = independent.unbind(1)
        keys, global_templates = self.template_tokens()
        tokens = torch.cat([self.pre_interaction(block, global_templates) for block in independent.split(1024)])
        # The two absolute metrics keep their own observation paths even after
        # fitting. Shared template knowledge changes the joint query and verifier.
        extensions = {name: self.expansion[name](a) for name in ("appearance", "alternate", "variance")}
        extensions.update({name: self.expansion[name](g) for name in ("geometry", "support")})
        for name in ("variance", "support"):
            extensions[name] = extensions[name].flatten()
        sample, enc = super().encode_measurements(obs, inputs, extensions=extensions)
        enc["atg"] = tokens
        enc["observed_support"] = measured
        enc["joint_residual"] = self.expansion["joint_residual"](tokens.flatten(1))
        if hasattr(self,"explanation"):
            enc["spatial_index"] = other_neighbors(obs.xyz, 32)
            near = torch.as_tensor(enc["spatial_index"][0][:,:8],device=a.device,dtype=torch.long)
            dense = self.explanation(angular_context(obs.xyz) if rays is None else rays,
                                     independent, tokens, keys, global_templates, near, self.interaction)
            enc["explanation"] = dense
            enc["joint_residual"] = enc["joint_residual"] + dense["coordinates"]
            enc["atg"] = tokens + dense["message"][:,None]
        return sample, enc

    def reference_range_bin(self, ranges):
        cuts = (self.range_centers[1:] + self.range_centers[:-1]) * 0.5
        return torch.bucketize(ranges.flatten().contiguous(), cuts.to(ranges))

    def blind_context(self, context, physical, ranges, global_templates):
        # The semantic and physical inputs are surrounding-cell statistics. Neither
        # the center coordinate being matched nor its retrieved identities enter.
        a = self.blind_semantic(context)
        g = self.blind_physical(torch.cat((physical, ranges.reshape(-1, 1) / 50), 1))
        tokens = self.pre_interaction(torch.stack((a, g), 1), global_templates)
        return self.blind_query(tokens.flatten(1))

    def context_distribution(self, context, physical, ranges, keys, global_templates):
        query = self.blind_context(context, physical, ranges, global_templates)
        log_prior = self.reference_prior[self.reference_range_bin(ranges)].log()
        logits = log_prior + (query @ keys.T) / math.sqrt(self.width)
        return query, log_prior, logits

    def context_logits(self, context, physical, ranges):
        return self.context_distribution(context, physical, ranges, *self.template_tokens())[2]

    def post_interaction(self, tokens, ids, context, physical, ranges):
        keys, global_templates = self.template_tokens()
        query, log_prior, logits = self.context_distribution(context, physical, ranges, keys, global_templates)
        conditional = logits.log_softmax(1)
        ratio = (log_prior.gather(1, ids) - conditional.gather(1, ids)).unsqueeze(2)
        # The same interaction weights now verify the four actual retrieved events.
        # Query-conditioned token copies cannot modify a persistent metric coordinate.
        joint = torch.cat((tokens, query[:, None] + self.role[-1], keys[ids]), 1)
        result = self.interaction(joint)
        shared = result[:, 2]
        q_delta = self.query_delta(torch.cat((shared, ratio.mean(1)), 1))
        k_delta = self.key_delta(torch.cat((result[:, 3:], ratio), 2))
        return q_delta, k_delta, shared



def restore_unified(model, state):
    """Restore the direct-summary field in its original optimizer parameter order."""
    model.learn_direct_summaries(state["marginal_summaries"])
    model.register_buffer("bank_coordinates", state["bank_coordinates"].clone())
    model.learn_evidence_scale()
    model.shortlist.verifier.use_centered_utility()
    model.learn_pooling()
    if "explanation.log_precision" in state:
        model.explanation = JointExplanation(model)
    model.load_state_dict(state, strict=True)


def load_model(path=DEFAULT_CHECKPOINT, *, init_seed=SEED, device="cuda"):
    """Load the unified pointwise detector for prediction or official evaluation."""
    p.configure_runtime()
    p.seed_all(init_seed)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("kind") not in ("function-preserving-atg", OBJECTIVE):
        raise ValueError("Expected a function-preserving A/T/G checkpoint")
    model = FunctionPreservingATG(saved["native_width"], saved["classes"], width=saved["width"])
    restore_unified(model, saved["model"])
    if (saved["kind"] == OBJECTIVE) != hasattr(model, "explanation"):
        raise ValueError("Inconsistent model and checkpoint kind")
    model.to(device).eval()
    return model


def physical_patches(obs, rows):
    """Gather relative returns at the fine, part and region scales for physical supervision."""
    xyzi = obs.metric_returns()
    rows = np.asarray(rows, dtype=np.int64)
    xyz = xyzi[:, :3]
    query = xyz[rows]
    references = [np.arange(len(xyz))]
    for width in (0.35, 1.4):
        cells = np.floor(xyz / width).astype(np.int64)
        _, ids = np.unique(cells, axis=0, return_index=True)
        references.append(ids)
    patches = []
    for refs in references:
        # Keep the original neighbor query size and order, including equal-distance ties.
        tree = cKDTree(xyz[refs])
        k = min(len(refs), 65)
        _, order = tree.query(query, k=np.arange(1, k + 1), workers=1)
        ids = refs[order]
        other = ids != rows[:, None]
        select = np.argsort(~other, axis=1, kind="stable")[:, :16]
        chosen = np.take_along_axis(ids, select, axis=1)
        valid = np.take_along_axis(other, select, axis=1)
        patch = np.zeros((len(rows), 16, 6), np.float32)
        values = xyzi[chosen].copy()
        values[:, :, :3] -= query[:, None]
        n = chosen.shape[1]
        patch[:, :n, :4] = values * valid[:, :, None]
        patch[:, :n, 4] = valid * float(obs.intensity is not None)
        patch[:, :n, 5] = valid
        patches.append(patch)
    return torch.as_tensor(np.stack(patches, axis=1), device=obs.features.device)


def normal_fit_groups(fit):
    """Separate template, scale and optimizer scans in blocks of consecutive fit frames."""
    blocks = ([], [], [])
    for frame, record in fit:
        role = min((frame // 10) % 7, 2)
        blocks[role].append((frame, record))
    return blocks


def surface_planes(patches):
    """Local planes from actual fine returns. Reject edges, poor extent and noisy fits."""
    xyz = patches[:, :, :3].astype(np.float64)
    keep = (patches[:, :, 5] > 0) & ((xyz*xyz).sum(2) <= 0.6**2)
    n = keep.sum(1).clip(min=1)
    mean = (xyz * keep[:, :, None]).sum(1) / n[:, None]
    delta = (xyz - mean[:, None]) * keep[:, :, None]
    variance = delta.transpose(0, 2, 1) @ delta / n[:, None, None]
    eigen, vectors = np.linalg.eigh(variance)
    center_in_plane = np.einsum("bi,bij->bj", mean, vectors)
    eccentricity = (center_in_plane[:, 1:]**2 / eigen[:, 1:].clip(min=1e-10)).sum(1)
    valid = ((n >= 7) & (eigen[:, 1] > 0.012**2) & (eigen[:, 0] < 0.12*eigen[:, 1])
             & (np.abs(center_in_plane[:, 0]) <= .035) & (eccentricity <= 1.5))
    return vectors[:, :, 0], valid


def surface_repeats(data, labels):
    """Adjacent observations on a mutually registered, planar surface over three frames.

    Require a closed correspondence triangle, agreement of both observed tangent
    planes, and unambiguous mutual-nearest association. These are surface
    correspondences; lidar and ego poses alone cannot establish material identity.
    Unknown fine labels may match each other without creating a new class.
    """
    frames = data["frame"]
    world, normal = data["world"], data["normal_world"]
    valid = data["surface_valid"]
    order = np.argsort(frames, kind="stable")
    frame, starts = np.unique(frames[order], return_index=True)
    indices = dict(zip(frame, np.split(order, starts[1:])))
    trees = {f: cKDTree(world[rows]) for f, rows in indices.items()}

    def pair(a, b):
        left, right = indices[a], indices[b]
        dist, dst = trees[b].query(world[left], k=2)
        back, src = trees[a].query(world[right], k=2)
        local = dst[:, 0]
        j = right[local]
        offset = world[left]-world[j]
        gate = ((np.arange(len(left)) == src[local, 0]) & (dist[:, 0] <= .15)
                & (dist[:, 0] < .8*dist[:, 1]) & (back[local, 0] < .8*back[local, 1])
                & valid[left] & valid[j] & (labels[left] == labels[j])
                & (np.abs((normal[left]*normal[j]).sum(1)) >= .95)
                & (np.abs((offset*normal[left]).sum(1)) <= .035)
                & (np.abs((offset*normal[j]).sum(1)) <= .035))
        return np.where(gate, local, -1)

    adjacent = {f: pair(f, f+1) for f in frame if f+1 in indices}
    pairs = []
    for f, first in adjacent.items():
        if f+1 not in adjacent:
            continue
        second, cross = adjacent[f+1], pair(f, f+2)
        ok = (first >= 0) & (cross >= 0) & (second[first.clip(min=0)] == cross)
        if ok.any():
            a, b, c = indices[f][ok], indices[f+1][first[ok]], indices[f+2][cross[ok]]
            pairs.extend((np.stack((a, b), 1), np.stack((b, c), 1)))
    return np.unique(np.concatenate(pairs), axis=0) if pairs else np.empty((0, 2), dtype=np.int64)


def unified_crop(raw, full, world_center):
    """Use the same physical location across frames. Retain scan-order IDs and full-host features."""
    rotation, translation = raw["pose"][:3, :3], raw["pose"][:3, 3]
    center = (world_center - translation) @ rotation
    radius2 = np.square(full.xyz - center).sum(1)
    # Keep surrounding observations available to inference, supervise the inner half only.
    nearest = np.argsort(radius2, kind="stable")[:2048]
    rows = np.sort(nearest)
    interior = np.isin(rows, nearest[:len(rows)//2]) & raw["normal"][rows]
    obs = p.PointObservations(full.xyz[rows], full.ids[rows], full.features[rows], full.logits[rows],
                              full.vocabulary, None if full.intensity is None else full.intensity[rows])
    allowed = raw["allowed"][rows]
    labels = np.where(allowed.any(1), allowed.argmax(1), -1)
    return obs, labels, interior


@torch.no_grad()
def unified_correspondences(frames, crops, records):
    """Reuse the three-frame reciprocal plane check before supervising shared surface scores."""
    parts = []
    for frame, (obs, _, inside), (raw, _) in zip(frames, crops, records):
        patches = physical_patches(obs, np.arange(len(obs.ids)))
        plane, valid = surface_planes(patches[:, 0].cpu().numpy())
        rotation, translation = raw["pose"][:3, :3], raw["pose"][:3, 3]
        parts.append(dict(world=obs.xyz @ rotation.T + translation, normal_world=plane @ rotation.T,
                          surface_valid=valid & inside, frame=np.full(len(obs.ids), frame)))
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    matches = surface_repeats(data, np.concatenate([crop[1] for crop in crops]))
    first, second = len(crops[0][0].ids), len(crops[1][0].ids)
    matches = matches[(matches[:, 0] < first) & (matches[:, 1] >= first) & (matches[:, 1] < first+second)]
    left, right = matches.T
    right = right - first
    eligible = crops[0][2][left] & crops[1][2][right]
    return left[eligible], right[eligible]


def save_unified(model, path, seed, steps, **details):
    temp = path.with_suffix(".tmp")
    try:
        torch.save(
            dict(
                kind=OBJECTIVE,
                native_width=model.native_width,
                classes=model.classes,
                width=model.width,
                model=model.state_dict(),
                seed=seed,
                steps=steps,
                source_sha256=APPEARANCE_SOURCE_SHA,
                region_pooling="connected",
                **details,
            ),
            temp,
        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def reference_query(model, evidence, rows):
    residual = evidence["joint_residual"][rows]
    metric = hasattr(model, "bank_coordinates")
    features = model.joint_features(
        evidence["appearance"][rows], evidence["geometry"][rows], None if metric else residual
    )
    return model.joint_memory.coordinates(features, residual if metric else None)


def reference_boundary(parent, evidence, rows):
    """Compare each selected reference with its closest outside competitor on normal crops."""
    distances = torch.cdist(reference_query(parent, evidence, rows), parent.joint_memory.bank.cpu())
    ids = evidence["reference_ids"][rows].cpu()
    competitor = distances.scatter(1, ids, float("inf")).argmin(1, keepdim=True)
    ids = torch.cat((ids, competitor), 1)
    selected = distances.gather(1, ids)
    gap = (selected[:, 4:] - selected[:, 3:4]).clamp_min(1.0e-7)
    return ids, gap, ((selected[:, 4:] - selected[:, :4]) / gap).sigmoid()


def migrate(parent):
    """Expand a fully restored CPU parent. No random tensor survives construction."""
    if hasattr(parent, "explanation"):
        raise ValueError("Expected the original reliability parent")
    parent.explanation = JointExplanation(parent)
    return parent.eval()


def importance_weights(parent, adam):
    """Use the parent's second moments as sensitivity proxies, not Fisher estimates."""
    ids = adam["param_groups"][0]["params"]
    weights = {}
    for (name, parameter), index in zip(parent.named_parameters(), ids, strict=True):
        state = adam["state"].get(index)
        if state is not None and parameter.requires_grad:
            rms = state["exp_avg_sq"].sqrt().to(parameter)
            if rms.shape != parameter.shape:
                raise ValueError("Parent optimizer order differs from the restored model")
            weights[name] = rms
    mass = sum(w.sum() for w in weights.values())
    if not torch.isfinite(mass) or mass <= 0:
        raise ValueError("Invalid parent optimizer sensitivity")
    return {name: w / mass for name, w in weights.items()}


def peak_loss(groups, inside, score, target):
    """Distill one teacher peak per observed component to avoid weighting by surface area."""
    rows = np.flatnonzero(inside)
    ranks = target.detach().cpu().numpy()[rows]
    order = np.lexsort((-ranks, groups[rows]))
    ordered = rows[order]
    peaks = ordered[np.r_[True, np.diff(groups[ordered]) != 0]]
    teacher = target[peaks].double().log_softmax(0)
    student = score[peaks].double().log_softmax(0)
    return (teacher.exp() * (teacher - student)).sum()


def explanation_losses(dense, rows, ids, allowed, profiles):
    """Supervise context and posterior on the same frozen identities.

    Absolute log-range likelihood is computed before the center enters the
    transformer. Set-valued semantics use the enrolled class law of each
    joint template. No unmapped normal is assigned a fabricated class.
    """
    log_q = dense["joint"][rows].log_softmax(1)
    prior = dense["prior"][rows]
    selected = ids[:, :4].to(log_q.device)
    terms = {
        "context": -prior.gather(1, selected).mean(),
        "identity": -log_q.gather(1, selected).mean(),
        "range": dense["costs"][rows, 3].mean(),
    }
    valid = allowed.any(1)
    if valid.any():
        mass = allowed[valid].float() @ profiles.T
        terms["template_class"] = -torch.logsumexp(log_q[valid] + mass.log(), 1).mean()
    return terms


def fit_joint(destination, checkpoint, steps, seed, seconds, *, check=False):
    """Export at zero steps, run backward only with --check, otherwise fit jointly."""
    if destination.exists() or steps < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a fresh output, nonnegative steps and positive finite seconds")
    if check and steps != 0:
        raise ValueError("A backward check requires --steps 0")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    teacher_digest = p.digest(PARENT)
    if saved["kind"] == OBJECTIVE:
        if saved["field_teacher_digest"] != teacher_digest:
            raise ValueError("The original parent changed")
        completed = saved["field_draws"]
        if completed and saved["seed"] != seed:
            raise ValueError("Resume with the saved seed")
        model = load_model(checkpoint, device="cpu")
    else:
        if p.digest(checkpoint) != teacher_digest or saved.get("objective") != "semantic-reliability":
            raise ValueError("Initialization requires the selected Reliability 207 checkpoint")
        model = migrate(load_model(checkpoint, device="cpu"))
        completed = 0
    details = dict(
        objective=OBJECTIVE,
        normal_initialization=False,
        starting_checkpoint=p.digest(checkpoint),
        field_teacher=str(PARENT.relative_to(p.ROOT)),
        field_teacher_digest=teacher_digest,
        field_optimizer="adam",
    )
    if completed:
        details["optimizer_state"] = saved["optimizer_state"]
    destination.mkdir(parents=True)
    saved_steps = saved["steps"]
    if not check:
        save_unified(model, destination / "initial.pt", seed, saved_steps, field_draws=completed, **details)
        if not steps:
            return
    parent = load_model(PARENT)
    teacher_state = torch.load(PARENT, map_location="cpu", weights_only=True)
    importance = importance_weights(parent, teacher_state["optimizer_state"])
    parent.requires_grad_(False).train()  # Match student attention kernels. Dropout is zero.
    anchor = dict(parent.named_parameters())
    model.cuda().train()
    # The new loss has a different scale and parameterization. Start fresh
    # Adam moments and use a smaller step on the inherited coordinates.
    inherited_lr = 1.0e-5
    optimizer = torch.optim.Adam(
        [
            dict(params=[v for k, v in model.named_parameters() if k in anchor], lr=inherited_lr),
            dict(params=model.explanation.parameters(), lr=1.0e-4),
        ]
    )
    if completed:
        optimizer.load_state_dict(details.pop("optimizer_state"))
    fit = dict(normal_fit_groups(p.normal_populations()[0])[2])
    starts = [i for i in fit if i < 207 and i + 1 in fit and i + 2 in fit]
    host = p.FrozenHost()
    started = time.perf_counter()
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    max_gradient = {k: 0.0 for k in initial}
    history = []
    semantic_history = []
    losses = []
    for step in range(completed, completed + (1 if check else steps)):
        if history and time.perf_counter() - started >= seconds:
            break
        rng = np.random.default_rng([seed, step, 1181])
        frame = int(rng.choice(starts))
        frames = range(frame, frame + 3)
        with torch.no_grad():
            records = []
            for f in frames:
                raw = p.read_normal_record(fit[f])
                records.append((raw, p.adapted_observations(host, raw["xyzi"], raw["slots"])))
            raw, full = records[0]
            center = (
                full.xyz[rng.choice(p.normal_queries(frame, raw))] @ raw["pose"][:3, :3].T
                + raw["pose"][:3, 3]
            )
            crops = [unified_crop(r, o, center) for r, o in records]
            left, right = unified_correspondences(frames, crops, records)
            obs, _, inside = crops[0]
            rows = np.flatnonzero(inside)
            rows = np.sort(rng.choice(rows, min(256, len(rows)), replace=False))
            fixed = {}
            target = parent.predict(obs, evidence=fixed)["score"]
            teacher_ids, gap, probability = reference_boundary(parent, fixed, rows)
            if len(right):
                peer_raw, peer_obs = records[1]
                slots = crops[1][0].ids[right]
                peer_rows = np.searchsorted(peer_obs.ids, slots)
                if (
                    not np.array_equal(peer_raw["slots"][peer_rows], slots)
                    or not peer_raw["normal"][peer_rows].all()
                ):
                    raise ValueError("Independent peer mark requires an aligned real inlier")
                physical_peer = torch.as_tensor(
                    measured_support(peer_obs.xyz)[peer_rows], device=obs.features.device
                )
                allowed_peer = torch.as_tensor(peer_raw["allowed"][peer_rows], device=obs.features.device)
        e = {}
        # Select rays on the full scan before the metric crop can reveal
        # the target distance through its neighbor inclusion boundary.
        full_rows = np.searchsorted(full.ids, obs.ids)
        if not np.array_equal(full.ids[full_rows], obs.ids):
            raise ValueError("Crop and full-scan rays differ")
        context, observed, available = angular_context(full.xyz)
        inputs = native_measurements(obs, np.arange(len(obs.ids)))
        score = model.predict_measurements(
            obs, inputs, evidence=e, rays=(context[full_rows], observed[full_rows], available)
        )["score"]
        if (
            not completed
            and not history
            and (
                not torch.equal(score, target) or not torch.equal(e["reference_ids"], fixed["reference_ids"])
            )
        ):
            raise ValueError(f"Initial normal differences: max score {(score-target).abs().max().item()}, IDs {(e['reference_ids']!=fixed['reference_ids']).sum().item()}")
        terms = {
            "anchor": F.smooth_l1_loss(score[rows], target[rows]),
            "peaks": peak_loss(fixed["region_groups"], inside, score, target),
        }
        terms["feature"] = sum(
            F.smooth_l1_loss(e[k][rows], fixed[k][rows]) for k in ("appearance", "geometry")
        )
        # Normalize by the cumulative displacement of a unit Adam
        # direction over the planned 192-update migration horizon.
        terms["retention"] = (
            sum(
                (importance[k] * (v - anchor[k]).square()).sum()
                for k, v in model.named_parameters()
                if k in importance
            )
            / (inherited_lr * 192) ** 2
        )
        slots = obs.ids[rows]
        pos = np.searchsorted(raw["slots"], slots)
        if not np.array_equal(raw["slots"][pos], slots) or not raw["normal"][pos].all():
            raise ValueError("Semantic reliability requires verified normal source slots")
        allowed = torch.as_tensor(raw["allowed"][pos], device=score.device)

        def semantic_loss(indices, mask):
            # A higher score softens the categorical law. Marginalize the
            # class likelihood over all fine-to-native admissible classes.
            use = mask.any(1)
            scaled = obs.logits[indices][use] * torch.exp(-0.5 * torch.asinh(score[indices][use]))[:, None]
            logp = scaled.log_softmax(1)
            return -logp.masked_fill(~mask[use], -torch.inf).logsumexp(1).mean()

        semantic_losses = []
        if allowed.any():
            semantic_losses.append(semantic_loss(rows, allowed))
        peer_count = 0
        if len(left):
            peer_count = int(allowed_peer.any(1).sum())
            if peer_count:
                semantic_losses.append(semantic_loss(left, allowed_peer))
        semantic = torch.stack(semantic_losses).mean() if semantic_losses else score.new_zeros(())
        terms["semantic"] = semantic
        terms.update(
            explanation_losses(
                e["explanation"], rows, teacher_ids, allowed, parent.shortlist.verifier.relation.classes
            )
        )
        semantic_history.append([int(allowed.any(1).sum()), peer_count, float(semantic.detach())])
        query = reference_query(model, e, rows)
        distances = (query[:, None] - model.joint_memory.bank.cpu()[teacher_ids]).norm(dim=2)
        logits = (distances[:, 4:] - distances[:, :4]) / gap
        boundary = F.binary_cross_entropy_with_logits(logits, probability).to(score.device)
        # Bound this teacher term before combining it with independent
        # supervision. A small teacher gap cannot consume the whole clip.
        active = [v for v in model.parameters() if v.requires_grad]
        gradients = torch.autograd.grad(boundary, active, allow_unused=True, retain_graph=True)
        norm = torch.stack(
            [g.detach().double().norm().to(score.device) for g in gradients if g is not None]
        ).norm()
        boundary = boundary / norm.clamp_min(1.0)
        semantic_history[-1].append(float(norm))
        terms["boundary"] = boundary
        if len(left):
            profile = model.shortlist.verifier.compatibility
            ids = e["reference_ids"][left]
            agreement = profile.agreement(physical_peer, ids).detach()
            v = model.shortlist.verifier
            prediction = v.relation.logits(e["compatibility"]["surprise"][left])
            physical_loss = F.binary_cross_entropy_with_logits(prediction, agreement)
            terms["peer"] = physical_loss
        loss = sum(terms.values())
        losses.append({name: float(value.detach()) for name, value in terms.items()})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                max_gradient[name] = max(max_gradient[name], float(parameter.grad.norm()))
        if not check:
            optimizer.step()
        history.append([frame, len(rows), len(left), float(loss.detach())])
    if check:
        for prefix in (
            "hierarchy.appearance",
            "hierarchy.point",
            "joint_identity",
            "explanation.ray",
            "explanation.coordinates",
            "explanation.message",
            "explanation.support",
            "region_readout",
            *(f"explanation.layers.{i}." for i in range(len(model.explanation.layers))),
        ):
            if not any(value > 0 for key, value in max_gradient.items() if key.startswith(prefix)):
                raise ValueError(f"No gradient for {prefix}")
        if any(not torch.equal(initial[k], v) for k, v in model.named_parameters()):
            raise ValueError("Backward check modified parameters")
        p.write_json(
            destination / "check.json",
            dict(
                history=history,
                terms=losses,
                gradients=max_gradient,
                seconds=time.perf_counter() - started,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            ),
        )
        return
    details["optimizer_state"] = optimizer.state_dict()
    save_unified(
        model,
        destination / "model.pt",
        seed,
        saved_steps + len(history),
        field_draws=completed + len(history),
        **details,
    )
    p.write_json(destination / "semantic-supervision.json", semantic_history)
    p.write_json(
        destination / "fit.json",
        dict(
            history=history,
            terms=losses,
            max_gradient=max_gradient,
            seconds=time.perf_counter() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            updates={k: float((v.detach() - initial[k]).norm()) for k, v in model.named_parameters()},
        ),
    )


@torch.inference_mode()
def predict_scan(model, scan, output, native_output):
    p.check_inference_path(scan)
    points = np.frombuffer(scan.read_bytes(), dtype="<f4").reshape(-1, 4)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite, nonempty XYZI data")
    ids = np.flatnonzero(np.any(points[:, :3] != 0, axis=1))
    scores = np.zeros(len(points), "<f4")
    logits = np.empty((0, model.classes), np.float32)
    if len(ids):
        observations = p.adapted_observations(p.FrozenHost(), points[ids], ids)
        result = model.predict(observations)
        scores[ids] = result["score"].cpu().numpy()
        logits = result["logits"].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    if native_output and (native_output.exists() or native_output.resolve() == output.resolve()):
        raise FileExistsError(native_output)
    with output.open("xb") as stream:
        scores.tofile(stream)
    if native_output:
        with native_output.open("xb") as stream:
            np.savez(
                stream,
                slots=ids,
                slot_count=len(points),
                logits=logits,
                semantic=logits.argmax(1),
                score=scores[ids],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit a detector on real STU inliers")
    train.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/candidate")
    train.add_argument(
        "--steps", type=int, default=48, help="Additional updates, or 0 to export initialization"
    )
    train.add_argument(
        "--check", action="store_true", help="With --steps 0 run a single backward pass without updates"
    )
    train.add_argument("--seconds", type=float, default=300)
    train.add_argument("--seed", type=int, default=207)
    score = commands.add_parser("evaluate", help="Evaluate on fixed Dev-192 with sampled normal calibration")
    score.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/evaluation")
    score.add_argument("--parent", type=Path, help="Completed parent evaluation for paired comparisons")
    predict = commands.add_parser("predict", help="Write little-endian float32 scores in original slot order")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    for command in (train, score, predict):
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    p.configure_runtime()
    if args.command == "train":
        fit_joint(args.destination, args.checkpoint, args.steps, args.seed, args.seconds, check=args.check)
    elif args.command == "evaluate":
        p.evaluate(load_model(args.checkpoint), args.checkpoint, args.destination, args.parent)
    else:
        predict_scan(load_model(args.checkpoint), args.scan, args.output, args.native_output)
