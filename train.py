"""Template-guided complementary support for pointwise LiDAR anomaly ranking.

NativeR3 supplies the frozen appearance-transfer coordinate. The V1 model learns
normal appearance, physical and relational support and returns the Euclidean
norm of their positive standardized deficits alongside unchanged host semantics.
"""

import argparse
import hashlib
import math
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

ACCEPTED = p.ROOT / "assets/runs/v1/model.pt"
APPEARANCE_SOURCE = p.ROOT / "assets/appearance-source.pt"
APPEARANCE_SOURCE_SHA = "d7e523eca37570d3ed4e103fe74e72d10e69badaf0480aec725e25b0e8cc9c33"
SUPPORT_CONTROLS = ("reference-compatible", "marginal", "donor-context", "donor-reference")
OBJECTIVE_NAMES = ("disc", "cover", "rel", "support", "pres")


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


def native_measurements(obs, rows, context=False):
    """Raw and native measurements before learned projections, in the requested point order."""
    intensity = np.zeros(len(obs.ids), np.float32) if obs.intensity is None else obs.intensity
    xyzi = np.column_stack((obs.xyz, intensity))
    device = obs.features.device
    points = torch.as_tensor(xyzi, device=device)
    detail = native_detail(points[rows], obs.xyz[rows])
    physical = rule_physical(points, rows)
    patch = torch.as_tensor(raw_patch(xyzi, rows), device=device)
    columns = [obs.features[rows], detail, obs.logits[rows], physical]
    if context:
        surroundings = neighbor_design(dict(xyzi=points), dict(semantic_full=-obs.logits), rows)
        columns.append(torch.as_tensor(surroundings, dtype=detail.dtype, device=device))
    return torch.cat(columns, 1), patch, points


def native_components(model, x, patch, extensions=None):
    width = model.native_width
    detail = model.detail(x[:, width : width + 7])
    a = model.embedding(torch.cat((x[:, :width], detail), 1))
    logits = x[:, width + 7 : width + 7 + model.classes]
    physical = x[:, width + 7 + model.classes : width + 15 + model.classes]
    b, v = model.other_view(a, logits, physical, None if extensions is None else extensions["variance"])
    g, s = model.geometry_transfer(torch.cat((x[:, :width], physical), 1), patch,
                                   None if extensions is None else extensions["geometry"])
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


def region_measurements(xyz, semantic, score, *, voxel=False):
    """Describe connected native-semantic surfaces and their pointwise support.

    A voxel belongs to one native class. Touching occupied voxels of that class
    form a component. Positions are in meters and all actual returns contribute
    once. Query-specific scores and coordinates are addressed by original row.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor(xyz / 0.3).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    stride = int(np.prod(shape))
    keys = semantic.astype(np.int64) * stride + np.ravel_multi_index(cells.T, shape)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if voxel:
        group = inverse
    else:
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
    statistics = RegionStatistics.apply(torch.as_tensor(score).cpu(), group, counts)
    features = torch.cat((torch.from_numpy(shape_features), statistics), dim=1)[group]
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

    def forward(self, features):
        x = ((features.double().cpu() - self.center.cpu()) / self.scale.cpu()) @ self.transform.cpu()
        bank = self.bank.cpu()
        query, reference = x.detach().numpy(), bank.detach().numpy()

        def nearest_block(start):
            distance = cdist(query[start : start + 512], reference)
            first = distance.argmin(1)
            # Repeated minima preserve the bank-order tie rule of the existing
            # nearest reference. Each subsequent identity is distinct.
            support = np.empty((len(first), 4), dtype=np.int64)
            support[:, 0] = first
            rows = np.arange(len(first))
            for k in range(1, 4):
                distance[rows, support[:, k - 1]] = np.inf
                support[:, k] = distance.argmin(1)
            return support

        starts = range(0, len(x), 512)
        if len(x) <= 512:
            indices = np.concatenate([nearest_block(start) for start in starts])
        else:
            # cdist releases the GIL. Independent rows retain the identical
            # FP64 kernel and tie order; at most sixteen 512-row blocks live.
            with ThreadPoolExecutor(max_workers=self.search_threads) as pool:
                indices = np.concatenate(list(pool.map(nearest_block, starts)))
        first = indices[:, 0]
        score = torch.linalg.vector_norm(x - bank[first], dim=1).to(features.device)
        return score, torch.as_tensor(indices, device=features.device)


class SharedScene(nn.Module):
    def __init__(self):
        super().__init__()
        self.from_appearance = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 16))
        self.from_geometry = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))

    def forward(self, appearance, geometry):
        a = self.from_appearance(F.normalize(appearance, dim=1) * math.sqrt(48))
        g = self.from_geometry(F.normalize(geometry, dim=1) * math.sqrt(64))
        return a, g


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

    def template_keys(self):
        return self.initial_keys + self.project(self.tokens)

    def context_logits(self, z, keys):
        semantic = self.semantic_query(z[:, :-13])
        physical = self.physical_query(z[:, -13:-5])
        return tuple((q[:, None] * keys).sum(-1) / math.sqrt(keys.shape[-1]) for q in (semantic, physical))

    def normal_rank_logits(self, x, ids):
        # Candidate order is equivariant. Neither query sees distances or rank
        # coordinates. Rank zero is the frozen metric's nearest normal identity.
        return sum(self.context_logits((x - self.mean) / self.scale, self.template_keys()[ids])) * 0.5

    def pooling_weights(self, z, keys, logits):
        return sum((logits + q).softmax(1) for q in self.context_logits(z, keys)) * 0.5

    def relations(self, x, ids, query_delta=None, key_delta=None):
        z = (x - self.mean) / self.scale
        q = self.query(z[:, :-4])
        keys = self.template_keys()[ids]
        if query_delta is not None:
            q = q + query_delta
            keys = keys + key_delta
        distance = self.distance(z[:, -4:, None])
        query = q[:, None, :].expand_as(keys)
        pair = self.match(torch.cat((query * keys, keys - query, distance), dim=-1))
        support = pair[:, :, 0]
        attention = self.pooling_weights(z, keys, pair[:, :, 1])
        return q, support, attention

    def forward(self, x, ids, query_delta=None, key_delta=None):
        q, support, attention = self.relations(x, ids, query_delta, key_delta)
        return self.readout(
            torch.cat((q, (attention * support).sum(1, keepdim=True), support.mean(1, keepdim=True)), 1)
        ).flatten()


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


class JointVerifier(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.verifier = TemplateVerifier(context)
        self.readout = MarginalReadout()
        self.register_buffer("offset", torch.zeros(()))
        self.register_buffer("width", torch.ones(()))

    def forward(self, x, ids, evidence):
        return self.integrate(self.verifier(x, ids), evidence)

    def integrate(self, surprise, evidence, readout=None):
        c = (surprise - self.offset) / self.width
        # R1's fourth (shape) branch is absent, including its learned shift.
        z = torch.cat((evidence, c[:, None], torch.zeros_like(c[:, None])), 1)
        shifts = self.readout.output(self.readout.features(z)).diagonal(dim1=1, dim2=2)
        values = z[:, 2:5] + shifts[:, :3]
        terms = values.clamp(0, 1) if readout is None else readout.calibrate(values, slice(0, 3))
        return terms.sum(1)


def shortlist_local(model, enc, context, ranges, ids, joint, error, physical):
    """Verify the four current joint templates with separate appearance and physical queries."""
    memory = model.joint_memory
    features = model.joint_features(enc["appearance"], enc["geometry"], enc.get("joint_residual")).double().cpu()
    query = ((features - memory.center.cpu()) / memory.scale.cpu()) @ memory.transform.cpu()
    distances = torch.cat(
        [
            (x[:, None] - memory.bank.cpu()[j.cpu()]).norm(dim=2)
            for x, j in zip(query.split(4096), ids.split(4096))
        ]
    ).to(context.device)
    x = torch.cat((context, physical, ranges[:, None], torch.log1p(distances).float()), 1)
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
            response = model.shortlist.verifier(inputs, ordered, dq, dk)
            scores.append(model.shortlist.integrate(response, evidence, model.extension_readout))
            states.append(state)
        else:
            scores.append(model.shortlist(inputs, ordered, evidence))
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
        self.use_region = False
        self.voxel_control = False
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

    def to_complementary(self, *, modes=512):
        """Switch from the exact reference state to a separately enrolled support model.

        Only the first-view appearance coordinate is shared across these two
        definitions. The physical anchor is raw-only and the new banks and
        scales must be estimated on their assigned normal fit groups.
        """
        candidate = ComplementaryATG(self.native_width, self.classes, inherited=True, modes=modes)
        candidate = candidate.to(self.input_mean.device)
        candidate.encoders.transfer_appearance(self)
        return candidate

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

    def spatial_prediction(self, edges, scores, delta=None):
        logits = self.edge_attention(edges).squeeze(-1)
        weights = (logits if delta is None else logits + delta).softmax(-1)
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

    def predict(self, observations, *, evidence=None):
        inputs = native_measurements(observations, np.arange(len(observations.ids)))
        return self.predict_measurements(observations, inputs, evidence=evidence)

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

    def predict_measurements(self, obs, inputs, *, evidence=None):
        sample, enc = self.encode_measurements(obs, inputs)
        pred = self.score_encoded(sample, enc, evidence=evidence)
        pred["slots"] = obs.ids
        return pred

    def excess(self, value, q, index, readout=None):
        # Preserve native scalar promotion before applying an adjustable affine
        # calibration and the inherited positive, bounded support transformation.
        z = (value - q[3]) / (q[2] - q[0])
        z = z * self.calibration_log_scale[index].to(z).exp() + self.calibration_shift[index].to(z)
        return z.clamp(0, 1) if readout is None else readout.calibrate(z, 3)

    @staticmethod
    def marginal(query, memory, alternate=None):
        # Bank ordering breaks exact ties. Only selected distances carry gradients.
        query = F.normalize(query.double().cpu(), dim=1)
        metric = memory.metric.cpu()
        if alternate is not None:
            other = F.normalize(alternate.double().cpu(), dim=1)
            displacement = ((query - other) * 0.5) @ metric
            query = (query + other) * 0.5
        query = query @ metric
        bank = memory.bank.cpu()
        x, b = query.detach().numpy(), bank.detach().numpy()
        count = 1 if memory.retrieval == "nearest" else 4

        def select(start):
            distances = cdist(x[start : start + 512], b)
            ids = []
            rows = np.arange(len(distances))
            for _ in range(count):
                idx = distances.argmin(1)
                ids.append(idx)
                distances[rows, idx] = np.inf
            return np.stack(ids, axis=1)

        with ThreadPoolExecutor(max_workers=memory.search_threads) as pool:
            ids = torch.from_numpy(np.concatenate(list(pool.map(select, range(0, len(x), 512)))))
        delta = query - bank[ids[:, -1]]
        if alternate is not None:
            delta = torch.cat((delta, displacement), 1)
        return torch.linalg.vector_norm(delta, dim=1), ids

    def retrieve(self, enc):
        device = enc["semantic"].device
        parts, refs = [], []
        start = 0
        for a, g, alt in zip(
            *(enc[k].split(8192) for k in ("appearance", "geometry", "alternate_appearance"))
        ):
            radius, _ = self.marginal(a, self.appearance_memory, alt)
            radius = (radius.square() + enc["view_variance"][start : start + len(a)].double().cpu()).sqrt()
            geo, _ = self.marginal(g, self.geometry_memory)
            delta = enc["joint_residual"][start:start + len(a)] if "joint_residual" in enc else None
            joint, ids = self.joint_memory(self.joint_features(a, g, delta))
            start += len(a)
            parts.append(
                torch.stack(
                    (radius.to(device) * self.view_affine[0] + self.view_affine[1], geo.to(device), joint), 1
                )
            )
            refs.append(ids)
        radius, geo, joint = torch.cat(parts).T
        return radius, geo, joint, torch.cat(refs)

    def joint_features(self, appearance, geometry, delta=None):
        a, g = self.shared_scene(appearance, geometry)
        features = torch.cat((F.normalize(appearance, dim=1), F.normalize(geometry, dim=1), a - g), dim=1)
        return features if delta is None else features + delta

    def neighbor_residual(self, design, target):
        inputs = torch.as_tensor(design, device=target.device, dtype=torch.float32)
        expected = inputs @ self.neighbor_weight + self.neighbor_bias
        return (target - expected).square().sum(1)

    def score_encoded(self, sample, enc, *, evidence=None):
        """Pool marginal appearance, geometry support and four-template compatibility per return."""
        xyz = sample["xyzi"][:, :3].detach().cpu().numpy()
        energy = enc["semantic"]
        device = energy.device
        radius, geo, joint, ids = self.retrieve(enc)
        values = torch.stack((p.semantic_ambiguity(energy), radius, geo, joint), 1)
        q = self.score_quantiles
        raw = (((values[:, :2] - q[:2, 1]) / (q[:2, 2] - q[:2, 0])) * self.appearance_log_weight.exp()).sum(1)
        distance = np.linalg.norm(xyz.astype(np.float64), axis=1)
        near, dist = other_neighbors(xyz, 32)
        near, dist = near[:, :8], dist[:, :8]
        scale = np.interp(distance, self.range_centers.cpu().numpy(), self.range_scales.cpu().numpy())
        readout = getattr(self, "extension_readout", None)
        order = (None, None) if readout is None else (readout.order(0), readout.order(1))
        smooth = self.neighborhood[0](raw / torch.as_tensor(scale, device=device), near, dist <= 1.0,
                                      order_weights=order[0])
        composed = self.neighborhood[1](smooth, near, dist <= 0.25, maximum=True, order_weights=order[1])
        low, mid, high = torch.quantile(composed, composed.new_tensor([0.25, 0.5, 0.75]))
        if high - low <= 1e-12:
            raise ValueError("Degenerate scan scale")
        appearance = (composed - mid) / (high - low)
        scale_support = enc["estimated_support"]
        distance_support = self.excess(geo, q[2], 0, readout)
        geom = torch.maximum(distance_support, scale_support)
        if readout is not None:
            mean = (distance_support + scale_support) * 0.5
            geom = geom + readout.geometry_mix.clamp(0, 1) * (mean - geom)
        design = neighbor_design(sample, enc, np.arange(len(xyz)))
        context = torch.as_tensor(design, device=device, dtype=energy.dtype)
        target = torch.cat([F.normalize(enc[k], dim=1) for k in ("appearance", "geometry")], 1)
        ranges = torch.linalg.vector_norm(sample["xyzi"][:, :3], dim=1)
        local_score, relation = shortlist_local(
            self, enc, context, ranges, ids, joint, self.neighbor_residual(context, target), enc["physical"]
        )
        a = appearance * self.support_gain[0] + self.support_offset[0]
        g = geom * self.support_gain[1] + self.support_offset[1]
        semantic = energy.argmin(1)
        neighbors = torch.as_tensor(near, device=device, dtype=torch.long)
        probs = (-energy).softmax(1)
        edge_state = readout.edge_embed(relation) if relation is not None else None
        blocks = []
        for rows in torch.arange(len(xyz), device=device).split(8192):
            ids_near = neighbors[rows]
            edges = self.edge_features(sample["xyzi"], probs, rows, ids_near)
            delta = readout.edge_delta(edge_state, rows, ids_near) if relation is not None else None
            blocks.append(self.spatial_prediction(edges, local_score[ids_near], delta))
        local = torch.cat(blocks)
        if evidence is not None:
            evidence.update({k: enc[k] for k in ("appearance", "alternate_appearance", "geometry",
                                                  "estimated_support", "view_variance", "physical")})
            evidence.update(reference_context=context, range=ranges)
            evidence["neighbors"] = neighbors
            evidence.update(A=appearance, G=geom, local_score=local_score, spatial=local)
            evidence.update(
                reference_ids=ids, appearance_radius=radius, geometry_distance=geo, joint_distance=joint
            )
        score = (a + g + local).float()
        if self.use_region:
            point = torch.stack((score, a.float(), g.float(), local.float()), 1)
            region = region_measurements(xyz, semantic.detach().cpu().numpy(), score, voxel=self.voxel_control)
            delta = readout.region_gate(relation) if relation is not None else None
            score = self.region_readout(point, region, delta)
            if evidence is not None:
                evidence.update(point_before_region=point, region=region)
        return dict(score=score, semantic=semantic, logits=-energy)


def load_model(path=ACCEPTED, *, init_seed=SEED):
    p.configure_runtime()
    p.seed_all(init_seed)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    kind = saved.get("kind")
    if kind == "function-preserving-atg":
        model = FunctionPreservingATG(saved["native_width"], saved["classes"], width=saved["width"])
        model.load_state_dict(saved["model"])
        return model.cuda().eval()
    if kind == "normal-verification":
        model = NormalVerification(saved["native_width"], saved["classes"], modes=saved["modes"],
                                   width=saved["width"])
        model.load_state_dict(saved["model"])
        return model.cuda().eval()
    if kind == "complementary-support":
        model = ComplementaryATG(saved["native_width"], saved["classes"],
                                 inherited=saved["inherited"], modes=saved["modes"])
        model.load_state_dict(saved["model"])
        # Existing checkpoints fitted their context scales with uniform event mass.
        model.support.weighted_event = saved.get("weighted_event", False)
        model.control = saved.get("control", "full")
        if model.control == "reference-compatible":
            reference = NativeR3(model.native_width, model.classes)
            reference.load_state_dict(saved["reference_model"])
            reference.use_region = True
            model.reference_readout = reference.requires_grad_(False)
        elif model.control not in ("full", *SUPPORT_CONTROLS):
            raise ValueError(f"Unknown support control {model.control}")
        return model.cuda().eval()
    if kind == "unified-atg":
        raise ValueError("This is an archived density checkpoint. Use train.py at revision 36f23ca.")
    state = saved["model"]
    classes = state["input_mean"].numel() - 48 - 8
    model = NativeR3(saved["native_width"], classes).cuda().eval()
    # The original export also carried unused Gaussian-fit statistics and a scene gate.
    retired = {
        "appearance_memory.fitted",
        "geometry_memory.fitted",
        "joint_memory.fitted",
        "joint_memory.precision",
        "joint_memory.log_normalizer",
        "shared_scene.reliability.weight",
        "shared_scene.reliability.bias",
    }
    weights = {k: v for k, v in state.items() if k not in retired}
    if "edge_attention.0.weight" not in weights and p.digest(path) == "3275fe114dbc0a026f08abc93432f5635da2e9bca73f6a2323413deb3fd4ead0":
        weights.pop("neighborhood.2.mean_shift")
        weights.update({k: v for k, v in model.state_dict().items() if k.startswith("edge_attention.")})
    model.use_region = "region_readout.weights.0.weight" in weights
    if not model.use_region:
        weights.update({k: v for k, v in model.state_dict().items() if k.startswith("region_readout.")})
    model.voxel_control = saved.get("region_pooling", "connected") == "voxel"
    model.load_state_dict(weights)
    return model


def export_control(source, destination, control):
    """Export one fixed-weight intervention for evaluation with unchanged prepare.py."""
    if control not in SUPPORT_CONTROLS or destination.exists():
        raise ValueError("Choose a supported control and a fresh checkpoint path")
    # An optimizer can atomically replace training.pt. Read and identify one open file.
    with source.open("rb") as stream:
        source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    if saved.get("kind") != "complementary-support" or saved.get("control", "full") != "full":
        raise ValueError("A control requires a full complementary-support checkpoint")
    fields = ("kind", "native_width", "classes", "inherited", "modes", "model",
              "initialization", "steps", "seed", "loss_weights")
    payload = {key: saved[key] for key in fields if key in saved}
    payload.update(control=control, weighted_event=saved.get("weighted_event", False),
                   source_checkpoint=source_digest)
    if control == "reference-compatible":
        if not saved["inherited"] or p.digest(APPEARANCE_SOURCE) != APPEARANCE_SOURCE_SHA:
            raise ValueError("Reference compatibility requires the frozen appearance source checkpoint")
        ref = load_model(APPEARANCE_SOURCE).cpu()
        for name in ("detail", "embedding", "appearance_adapter"):
            for key, tensor in getattr(ref, name).state_dict().items():
                if not torch.equal(tensor, saved["model"][f"encoders.{name}.{key}"]):
                    raise ValueError("The candidate's fixed appearance coordinate differs from the reference")
        payload.update(reference_model=ref.state_dict(), reference_checkpoint=APPEARANCE_SOURCE_SHA)
    with destination.open("xb") as stream:
        try:
            torch.save(payload, stream)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def euclidean_rows(query, bank):
    # Direct differences retain small distances between nearly equal coordinates.
    return torch.cdist(query, bank, compute_mode="donot_use_mm_for_euclid_dist")


def anchored_distance(base, learned):
    # At equal inputs the RMS and arithmetic mean have identical value and
    # first derivatives. The mean reproduces the anchor exactly in floating point.
    rms = torch.linalg.vector_norm(torch.stack((base, learned)), dim=0) / math.sqrt(2)
    return torch.where(base == learned, base * .5 + learned * .5, rms)


def mode_occupancy(ids, groups, modes):
    """Count assigned returns and distinct source scans for every bank identity."""
    scans, inverse = groups.unique(sorted=True, return_inverse=True)
    counts = torch.bincount(ids * len(scans) + inverse, minlength=modes * len(scans))
    counts = counts.reshape(modes, len(scans))
    return dict(points=counts.sum(1).tolist(), scans=(counts > 0).sum(1).tolist(),
                total_points=len(ids), total_scans=len(scans))


class AnchoredMetric(nn.Module):
    """An absolute metric on one role, initialized to its fixed Euclidean anchor."""

    def __init__(self, dims, modes):
        super().__init__()
        self.register_buffer("anchors", torch.zeros(modes, dims))
        self.register_buffer("radius", torch.zeros(modes))
        self.register_buffer("spread", torch.ones(modes))
        self.register_buffer("available", torch.tensor(True))
        self.register_buffer("pooled_spread", torch.tensor(1.))
        self.transform = nn.Parameter(torch.zeros(dims, dims))
        self.offset = nn.Parameter(torch.zeros(modes, dims))

    def adapted(self, coordinates):
        # L = I + W/(1+||W||_F). Its spectral norm is bounded by two.
        return coordinates + coordinates @ (self.transform / (1 + self.transform.norm()))

    def forward(self, coordinates, residual):
        base = euclidean_rows(coordinates, self.anchors)
        learned = euclidean_rows(self.adapted(coordinates) + residual,
                                 self.adapted(self.anchors) + self.offset)
        # eta = 1/2. Vector norm has a defined zero subgradient at exact matches.
        distance = anchored_distance(base, learned)
        return distance, (distance - self.radius) / self.spread, base

    def preservation(self, coordinates, residual):
        if len(coordinates) < 2:
            return residual.sum() * 0
        old = torch.linalg.vector_norm(coordinates - coordinates.roll(1, 0), dim=1)
        adapted = self.adapted(coordinates) + residual
        new = torch.linalg.vector_norm(adapted - adapted.roll(1, 0), dim=1)
        distance = anchored_distance(old, new)
        return ((distance - old) / self.pooled_spread).square().mean()

    @torch.no_grad()
    def calibrate(self, coordinates, group):
        # Assign independent scale-fold observations to their nearest frozen anchor.
        winners, distances = [], []
        for batch in coordinates.split(512):
            best = euclidean_rows(batch, self.anchors).min(1)
            winners.append(best.indices)
            distances.append(best.values)
        winners, distances = torch.cat(winners), torch.cat(distances)
        radius, spread, source = pooled_support_scale(distances)
        self.available.fill_(spread > 0)
        self.pooled_spread.fill_(spread if spread > 0 else 1.)
        self.radius.fill_(radius)
        self.spread.fill_(self.pooled_spread.item())
        coverage = mode_occupancy(winners, group, len(self.anchors))
        reasons = []
        for mode, scans in enumerate(coverage["scans"]):
            reason = "unobserved" if scans == 0 else "fewer_than_20_scans"
            if scans >= 20:
                upper, scale = support_quantiles(distances[winners == mode])
                reason = "zero_mode_iqr"
                if scale > 0:
                    self.radius[mode], self.spread[mode] = upper, scale
                    reason = "individual"
            reasons.append(reason)
        individual = reasons.count("individual")
        return dict(available=bool(self.available), individual_modes=individual,
                    pooled_modes=len(self.anchors)-individual, pooled_spread=spread, pooled_estimator=source,
                    pooled_radius=radius, occupancy=coverage, scale_reason=reasons,
                    radius=self.radius.tolist(), spread=self.spread.tolist())


def support_quantiles(values):
    """Upper normal tolerance uses higher empirical q95, spread uses the IQR."""
    if not len(values):
        return 0., 0.
    if not values.isfinite().all():
        raise ValueError("Nonfinite normal support measurement")
    radius = torch.quantile(values, .95, interpolation="higher")
    q = torch.quantile(values, values.new_tensor([.25, .75]))
    return float(radius), float(q[1] - q[0])


def pooled_support_scale(values):
    radius, spread = support_quantiles(values)
    if spread > 0:
        return radius, spread, "iqr"
    # In particular, the exact pairing gap can vanish for a majority of real
    # normals. A nonconstant tail still supplies measurable normal variation.
    if len(values) and values.max() > values.min():
        spread = float(values.double().std(unbiased=False))
        if spread > 0:
            return radius, spread, "standard_deviation"
    return radius, 0., "unavailable"


def normal_exemplars(values, labels, modes):
    """Choose actual returns near within-class centers, including untyped inliers."""
    groups, counts = labels.unique(sorted=True, return_counts=True)
    if len(values) < modes or len(groups) > modes:
        raise ValueError("Need at least one normal observation per mode and one mode per represented class")
    # Square-root allocation retains rare known modes and abundant within-class variation.
    size = counts.cpu().numpy()
    allocation = np.ones(len(groups), dtype=int)
    for _ in range(modes - len(groups)):
        weight = np.where(allocation < size, np.sqrt(size) / (allocation + 1), -1.)
        allocation[weight.argmax()] += 1
    exemplars = []
    for label, count in zip(groups, allocation):
        rows = torch.where(labels == label)[0]
        x = values[rows]
        index = torch.linspace(0, len(x)-1, int(count), device=x.device).long()
        centers = x[index]
        for _ in range(4):
            nearest = euclidean_rows(x, centers).argmin(1)
            mass = torch.bincount(nearest, minlength=int(count))
            total = torch.zeros_like(centers).index_add_(0, nearest, x)
            centers = torch.where(mass[:, None] > 0, total / mass.clamp_min(1)[:, None], centers)
        # Choose one observed representative for each center, without reusing a slot.
        distances = euclidean_rows(centers, x)
        chosen = []
        for k in range(int(count)):
            i = distances[k].argmin()
            chosen.append(i)
            distances[:, i] = torch.inf
        exemplars.append(rows[torch.stack(chosen)])
    return torch.cat(exemplars)


class SupportSystem(nn.Module):
    """Independent normal supports, observed pair constraint and blind event comparison."""

    def __init__(self, a_dims, g_dims, width, classes, modes=512):
        super().__init__()
        self.modes, self.classes = modes, classes
        self.weighted_event = True
        self.a = AnchoredMetric(a_dims, modes)
        self.g = AnchoredMetric(g_dims, modes)
        self.register_buffer("joint_anchors", torch.zeros(modes, a_dims + g_dims))
        self.register_buffer("class_a", torch.full((modes,), -1, dtype=torch.long))
        self.register_buffer("class_g", torch.full((modes,), -1, dtype=torch.long))
        self.register_buffer("role_pair", torch.zeros(2, modes, dtype=torch.long))
        self.register_buffer("edges", torch.empty(2, 0, dtype=torch.long))
        self.register_buffer("class_edges", torch.empty(classes, 0, dtype=torch.bool))
        self.register_buffer("range_cuts", torch.zeros(3))
        self.register_buffer("prior", torch.full((4, modes), 1. / modes))
        self.register_buffer("rel_radius", torch.zeros(2))
        self.register_buffer("rel_spread", torch.ones(2))
        self.register_buffer("rel_available", torch.ones(2, dtype=torch.bool))
        self.embeddings = nn.Parameter(torch.empty(3, modes, width))
        nn.init.normal_(self.embeddings, std=.02)
        self.projections = nn.ModuleList(nn.Linear(d, width) for d in (a_dims, g_dims, a_dims + g_dims))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Edge counts are determined by the enrollment fold, not network width.
        for name in ("edges", "class_edges"):
            if prefix + name in state_dict:
                getattr(self, name).resize_(state_dict[prefix + name].shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def keys(self):
        banks = (self.a.anchors + self.a.offset, self.g.anchors + self.g.offset, self.joint_anchors)
        return tuple(self.embeddings[i] + project(bank)
                     for i, (project, bank) in enumerate(zip(self.projections, banks)))

    @staticmethod
    def joint_coordinates(a0, g0):
        # Each modality supplies its mean squared anchored-coordinate discrepancy.
        return torch.cat((a0 / math.sqrt(a0.shape[1]), g0 / math.sqrt(g0.shape[1])), 1)

    @torch.no_grad()
    def enroll(self, a0, g0, labels, ranges, groups=None):
        labels, ranges = labels.long().flatten(), ranges.flatten()
        if not (len(a0) == len(g0) == len(labels) == len(ranges)) or (
                (labels < -1) | (labels >= self.classes)).any():
            raise ValueError("Invalid normal enrollment identities")
        if not all(value.isfinite().all() for value in (a0, g0, ranges)):
            raise ValueError("Nonfinite normal enrollment observations")
        joint = self.joint_coordinates(a0, g0)
        exemplars = []
        for values, bank, tags in ((a0, self.a.anchors, self.class_a),
                                   (g0, self.g.anchors, self.class_g)):
            rows = normal_exemplars(values, labels, self.modes)
            bank.copy_(values[rows])
            tags.copy_(labels[rows])
            exemplars.append(rows)
        joint_rows = normal_exemplars(joint, labels, self.modes)
        self.joint_anchors.copy_(joint[joint_rows])
        exemplars.append(joint_rows)
        assignments = []
        for values, bank in ((a0, self.a.anchors), (g0, self.g.anchors), (joint, self.joint_anchors)):
            assignments.append(torch.cat([euclidean_rows(b, bank).argmin(1) for b in values.split(512)]))
        aid, gid, rid = assignments
        self.role_pair.copy_(torch.stack((aid[joint_rows], gid[joint_rows])))
        all_edges = [aid * self.modes + gid]
        class_pairs = {}
        # For the class comparison, estimate correspondences on exactly the same
        # eligible mode subsets as its restricted independent marginal minima.
        for k in labels[labels >= 0].unique().tolist():
            mask = labels == k
            a_ids = torch.where(self.class_a == k)[0]
            g_ids = torch.where(self.class_g == k)[0]
            a = torch.cat([a_ids[euclidean_rows(x, self.a.anchors[a_ids]).argmin(1)]
                           for x in a0[mask].split(512)])
            g = torch.cat([g_ids[euclidean_rows(x, self.g.anchors[g_ids]).argmin(1)]
                           for x in g0[mask].split(512)])
            class_pairs[k] = (a * self.modes + g).unique()
            all_edges.append(class_pairs[k])
        observed = torch.cat(all_edges).unique(sorted=True)
        self.edges = torch.stack((observed // self.modes, observed % self.modes))
        self.class_edges = torch.zeros((self.classes, len(observed)), device=observed.device, dtype=torch.bool)
        for k, pairs in class_pairs.items():
            self.class_edges[k, torch.searchsorted(observed, pairs)] = True
        self.range_cuts.copy_(torch.quantile(ranges, ranges.new_tensor([.25, .5, .75])))
        bins = torch.bucketize(ranges.contiguous(), self.range_cuts)
        hist = torch.bincount(bins * self.modes + rid, minlength=4*self.modes).reshape(4, self.modes)
        # Jeffreys smoothing gives every reference positive mass even in an empty range bin.
        self.prior.copy_((hist + .5) / (hist.sum(1, keepdim=True) + self.modes * .5))
        report = dict(templates_per_role=self.modes, pairs=len(observed), represented_classes=len(class_pairs),
                      occupied_joint=int(rid.unique().numel()), range_cuts=self.range_cuts.tolist())
        if groups is not None:
            report["occupancy"] = {
                role: dict(**mode_occupancy(ids, groups, self.modes), source_frame=groups[rows].tolist(),
                           source_row=rows.tolist(), source_class=labels[rows].tolist())
                for role, ids, rows in zip(("appearance", "geometry", "joint"), assignments, exemplars)}
        return report

    @torch.no_grad()
    def fit_marginal_scales(self, a0, g0, group):
        return dict(appearance=self.a.calibrate(a0, group), geometry=self.g.calibrate(g0, group))

    @torch.no_grad()
    def fit_relation_scales(self, gap, context_ratio, context_valid, group):
        summary = {}
        for j, (name, values, valid) in enumerate((
                ("pair", gap, torch.ones_like(gap, dtype=torch.bool)),
                ("context", context_ratio, context_valid.bool()))):
            radius, spread, source = pooled_support_scale(values[valid])
            available = spread > 0 and (j != 0 or bool(self.a.available & self.g.available))
            self.rel_radius[j], self.rel_spread[j] = radius, spread if spread > 0 else 1.
            self.rel_available[j] = available
            summary[name] = dict(available=available, radius=radius, spread=spread, estimator=source,
                                 observations=int(valid.sum()), groups=int(group[valid].unique().numel()))
        return summary

    def marginals(self, a0, g0, ha, hg):
        da, za, base_a = self.a(a0, ha)
        dg, zg, base_g = self.g(g0, hg)
        joint_distance = euclidean_rows(self.joint_coordinates(a0, g0), self.joint_anchors)
        return dict(da=da, dg=dg, za=za, zg=zg, base_a=base_a, base_g=base_g, joint_distance=joint_distance)

    def retrieve(self, a0, g0, marginals):
        return tuple(v.argsort(dim=1, stable=True)[:, :min(4, self.modes)]
                     for v in (marginals["za"], marginals["zg"], marginals["joint_distance"]))

    @staticmethod
    def pair_gap(za, zg, edges, best_a, best_g):
        # Subtract each independent minimum before adding. All costs are then
        # nonnegative even for strong normal matches with negative z.
        if edges.shape[1] == 0:
            return torch.zeros_like(best_a)
        parts = []
        for a, g in edges.split(2048, dim=1):
            parts.append(((za[:, a] - best_a[:, None]) + (zg[:, g] - best_g[:, None])).amin(1))
        return torch.stack(parts).amin(0)

    @staticmethod
    def log_event(log_probability, event):
        return torch.logsumexp(log_probability.gather(1, event), dim=1)

    def forward(self, a0, g0, ha, hg, a_token, g_token, joint, ctx, ranges, ctx_valid=None,
                *, marginals=None, retrieved=None, donor_event=None):
        m = self.marginals(a0, g0, ha, hg) if marginals is None else marginals
        restricted = self.retrieve(a0, g0, m) if retrieved is None else retrieved
        za, zg = m["za"], m["zg"]
        av, aid = za.min(1)
        gv, gid = zg.min(1)
        gap = self.pair_gap(za, zg, self.edges, av, gv)
        ka, kg, kr = self.keys()
        factor = math.sqrt(ka.shape[1])
        # The source token in each conditional is blind to the opposite modality.
        log_g = (a_token @ kg.T / factor).log_softmax(1)
        log_a = (g_token @ ka.T / factor).log_softmax(1)
        joint_logits = (joint @ kr.T / factor - m["joint_distance"] +
                        log_a[:, self.role_pair[0]] + log_g[:, self.role_pair[1]])
        routing = joint_logits if self.weighted_event else joint_logits.log_softmax(1)
        event = routing.argsort(dim=1, descending=True, stable=True)[:, :min(4, self.modes)]
        # A randomly retained member of the retrieved set defines a weighted
        # event. Uniform mass keeps every selected normal explanation present.
        # Both measures below use exactly the same query-specific memberships.
        membership = joint_logits.gather(1, event).softmax(1) * .5 + .5 / event.shape[1]
        if donor_event is not None:
            event, membership = event[donor_event], membership[donor_event]
        bins = torch.bucketize(ranges.flatten().contiguous(), self.range_cuts)
        log_prior = self.prior[bins].log()
        log_ctx = (log_prior + ctx @ kr.T / factor).log_softmax(1)
        if self.weighted_event:
            log_weight = membership.log()
            prior_mass = torch.logsumexp(log_prior.gather(1, event) + log_weight, dim=1)
            context_mass = torch.logsumexp(log_ctx.gather(1, event) + log_weight, dim=1)
            ratio = prior_mass - context_mass
        else:
            # Checkpoints fitted to the original set-mass witness retain its scale.
            ratio = self.log_event(log_prior, event) - self.log_event(log_ctx, event)
        if ctx_valid is None:
            ctx_valid = torch.ones_like(ratio, dtype=torch.bool)
        ctx_valid = ctx_valid.reshape(-1).bool()
        rel = (torch.stack((gap, ratio), dim=1) - self.rel_radius) / self.rel_spread
        flags = torch.stack((self.a.available, self.g.available, self.rel_available[0],
                             self.rel_available[1])).expand(len(av), -1).clone()
        flags[:, 2] &= self.a.available & self.g.available & bool(self.edges.shape[1])
        flags[:, 3] &= ctx_valid
        deficits = torch.cat((av[:, None], gv[:, None], rel), 1).masked_fill(~flags, 0.)
        return dict(score=torch.linalg.vector_norm(deficits.relu(), dim=1), deficits=deficits,
                    available=flags, aid=aid, gid=gid, gap=gap, context_ratio=ratio, context_valid=ctx_valid,
                    event=event, membership=membership, joint_logits=joint_logits,
                    log_ctx=log_ctx, log_a=log_a, log_g=log_g,
                    target_event=restricted[2], target_a=m["base_a"].argmin(1),
                    target_g=m["base_g"].argmin(1), za=za, zg=zg, a0=a0, g0=g0, ha=ha, hg=hg)

    def objective(self, out, labels, tau=.5, weights=None):
        """Five real-normal objectives, with no independent anomaly classification head."""
        labels = labels.long().flatten()
        if (labels < -1).any() or (labels >= self.classes).any():
            raise ValueError("Invalid normal fine-class index")
        za, zg = out["za"], out["zg"]
        av, gv = za.amin(1), zg.amin(1)
        # All comparable classes use the same available A/G/pair witnesses. No
        # class-conditional context probability is estimated from the enrollment.
        covered = (self.class_edges.any(1)).nonzero().flatten()
        energies = []
        for k in covered:
            a = za[:, self.class_a == k].amin(1)
            g = zg[:, self.class_g == k].amin(1)
            gap = self.pair_gap(za, zg, self.edges[:, self.class_edges[k]], a, g)
            v = torch.stack((a, g, (gap - self.rel_radius[0]) / self.rel_spread[0]), 1)
            soft = tau * F.softplus(v / tau)
            energies.append((soft.square() * out["available"][:, :3]).sum(1))
            av = torch.where(labels == k, a, av)
            gv = torch.where(labels == k, g, gv)
        valid = torch.isin(labels, covered)
        zero = za.sum() * 0
        disc = zero
        if len(covered) > 1 and valid.any():
            logits = -torch.stack(energies, dim=1)
            disc = F.cross_entropy(logits[valid], torch.searchsorted(covered, labels[valid]))
        marg = torch.stack((av, gv), 1)
        cover = (tau * F.softplus(marg / tau) * out["available"][:, :2]).sum(1).mean()
        full = tau * F.softplus(out["deficits"] / tau)
        support = (full.square() * out["available"]).sum(1).mean()
        # Use observed opposite-modality assignments and the surrounding-only
        # predictor. The center stream sees the retrieved references directly.
        event = out["target_event"]
        a_to_g = F.nll_loss(out["log_g"], out["target_g"])
        g_to_a = F.nll_loss(out["log_a"], out["target_a"])
        context_rows = out["context_valid"]
        context = zero
        if context_rows.any():
            context = -self.log_event(out["log_ctx"][context_rows], event[context_rows]).mean()
        rel = g_to_a + a_to_g + context
        pres = (self.a.preservation(out["a0"], out["ha"]) +
                self.g.preservation(out["g0"], out["hg"]))
        terms = dict(disc=disc, cover=cover, rel=rel, support=support, pres=pres)
        weights = objective_weights(weights)
        loss = sum(weights[name] * terms[name] for name in OBJECTIVE_NAMES)
        return dict(loss=loss, **terms, rel_a_to_g=a_to_g, rel_g_to_a=g_to_a, rel_context=context,
                    disc_points=valid.sum() if len(covered) > 1 else valid.new_zeros((), dtype=torch.long),
                    context_points=context_rows.sum())


class MetricNeighborhoods:
    """Metric query patches and separate surroundings, indexed in original observed rows."""

    def __init__(self, obs):
        self.xyzi = obs.metric_returns()
        self.native = torch.cat((obs.features, obs.logits), 1).detach()
        self.has_intensity = float(obs.intensity is not None)
        xyz = self.xyzi[:, :3]
        self.references = [np.arange(len(xyz))]
        for width in (0.35, 1.4):
            cells = np.floor(xyz / width).astype(np.int64)
            _, ids = np.unique(cells, axis=0, return_index=True)
            self.references.append(ids)
        self.trees = [cKDTree(xyz[ids]) for ids in self.references]

    def measurements(self, rows):
        """Tensors for a batch on the frozen host's device; rows may repeat."""
        rows = np.asarray(rows, dtype=np.int64)
        points = self.xyzi[rows]
        xyz = points[:, :3]
        neighbors, patches, observed_ids = [], [], []
        for refs, tree in zip(self.references, self.trees):
            # Up to 48 patch IDs plus the center may be excluded from the
            # context pool. Query another 16 representatives for that pool.
            k = min(len(refs), 65)
            _, order = tree.query(xyz, k=np.arange(1, k + 1), workers=1)
            ids = refs[order]
            neighbors.append(ids)
            other = ids != rows[:, None]
            select = np.argsort(~other, axis=1, kind="stable")[:, :16]
            chosen = np.take_along_axis(ids, select, axis=1)
            valid = np.take_along_axis(other, select, axis=1)
            observed_ids.append(np.where(valid, chosen, -1))
            patch = np.zeros((len(rows), 16, 6), np.float32)
            values = self.xyzi[chosen].copy()
            values[:, :, :3] -= xyz[:, None]
            n = chosen.shape[1]
            patch[:, :n, :4] = values * valid[:, :, None]
            patch[:, :n, 4] = valid * self.has_intensity
            patch[:, :n, 5] = valid
            patches.append(patch)

        blocked = np.concatenate([rows[:, None], *observed_ids], axis=1)
        semantics, context_geometry, context_valid = [], [], []
        for ids in neighbors:
            # No central observation, patch return or retrieved reference is
            # supplied to the context-event predictor. Native features at other
            # points can still overlap the center's host receptive field.
            ok = ~(ids[:, :, None] == blocked[:, None, :]).any(2)
            select = np.argsort(~ok, axis=1, kind="stable")[:, :16]
            chosen = np.take_along_axis(ids, select, axis=1)
            valid = np.take_along_axis(ok, select, axis=1)
            weight = valid[:, :, None] / valid.sum(1).clip(min=1)[:, None, None]
            weight = weight.astype(np.float32)
            indices = torch.as_tensor(chosen, device=self.native.device)
            semantics.append((self.native[indices] * self.native.new_tensor(weight)).sum(1))
            values = self.xyzi[chosen].copy()
            values[:, :, :3] -= xyz[:, None]
            mean = (values * weight).sum(1)
            spread = np.sqrt(((values - mean[:, None]) ** 2 * weight).sum(1))
            context_geometry.append(np.column_stack((mean, spread)))
            context_valid.append(valid.any(1))

        device = self.native.device
        points = torch.as_tensor(points, device=device)
        remission = points[:, 3]
        return dict(native=self.native[rows], detail=native_detail(points, xyz),
                    center=torch.stack((remission, torch.full_like(remission, self.has_intensity)), 1),
                    range=torch.linalg.vector_norm(points[:, :3], dim=1),
                    semantic=torch.stack(semantics, 1),
                    physical=torch.as_tensor(np.stack(patches, axis=1), device=device),
                    context_geometry=torch.as_tensor(np.stack(context_geometry, axis=1), device=device),
                    context_valid=torch.as_tensor(np.stack(context_valid, axis=1), device=device))


def attention_block(width, heads):
    return nn.TransformerEncoderLayer(width, heads, 3 * width, dropout=0., activation="gelu",
                                      batch_first=True, norm_first=True)


class PointAttention(nn.Module):
    """Multihead point attention with a learned metric length for each head."""

    def __init__(self, width, heads, meters):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.log_length = nn.Parameter(torch.full((heads,), math.log(meters)))
        self.norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                 nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, query, xyz, source, source_xyz, valid):
        def heads(x):
            return x.reshape(*x.shape[:2], self.heads, -1).transpose(1, 2)

        # Actual meter offsets provide direction in the input tokens. This
        # term lets each head attend preferentially to its own spatial scale.
        distance = torch.cdist(xyz, source_xyz, compute_mode="donot_use_mm_for_euclid_dist")
        bias = -distance[:, None] / self.log_length.clamp(-5, 5).exp()[None, :, None, None]
        bias = bias.masked_fill(~valid[:, None, None, :], -torch.inf)
        q = heads(self.query(self.norm(query)))
        source = self.norm(source)
        value = F.scaled_dot_product_attention(q, heads(self.key(source)),
                                               heads(self.value(source)), attn_mask=bias)
        out = query + self.output(value.transpose(1, 2).reshape_as(query))
        return out + self.ffn(out)


class PhysicalEncoder(nn.Module):
    """Pool real fine returns into parts and regions, then propagate to the query."""

    def __init__(self, width):
        super().__init__()
        self.point = network(5, width, width)
        self.acquisition = nn.Linear(2, width)
        self.level = nn.Parameter(torch.randn(3, width) * 0.02)
        self.within = nn.ModuleList(PointAttention(width, 4, r) for r in (0.25, 0.7, 2.5))
        self.pool = nn.ModuleList(PointAttention(width, 4, r) for r in (0.7, 2.5))
        self.propagate = PointAttention(width, 4, 1.4)

    def forward(self, batch):
        raw = batch["physical"]
        origin = raw.new_zeros((len(raw), 1, 3))
        center = torch.cat((origin[:, 0], batch["center"]), 1)
        location = torch.stack((batch["detail"][:, 2], batch["range"] / 50), 1)
        center = (self.point(center) + self.acquisition(location))[:, None]
        tokens, positions, masks = [], [], []
        for level in range(3):
            patch = raw[:, level]
            xyz = torch.cat((origin, patch[:, :, :3]), 1)
            valid = F.pad(patch[:, :, 5].bool(), (1, 0), value=True)
            h = torch.cat((center, self.point(patch[:, :, :5])), 1) + self.level[level]
            if level:
                h = self.pool[level - 1](h, xyz, tokens[-1], positions[-1], masks[-1])
            h = self.within[level](h, xyz, h, xyz, valid)
            tokens.append(h)
            positions.append(xyz)
            masks.append(valid)
        # Retain a distinct fine-scale query and residual while propagating
        # part and region structure before any template match is calculated.
        query = self.propagate(tokens[0][:, :1], origin, torch.cat(tokens[1:], 1),
                               torch.cat(positions[1:], 1), torch.cat(masks[1:], 1))
        return query[:, 0], torch.stack([x[:, 0] for x in tokens], 1)


class SupportEncoders(nn.Module):
    """Fixed reference coordinates and independent learned appearance/physical paths."""

    def __init__(self, native_width, classes, width, inherited):
        super().__init__()
        self.native_width = native_width
        self.inherited = inherited
        n = native_width + classes
        if inherited:
            self.detail = network(7, 32, 32).requires_grad_(False)
            self.embedding = network(native_width + 32, 96, 48).requires_grad_(False)
            self.appearance_adapter = nn.Linear(48, 48, bias=False).requires_grad_(False)
        else:
            self.register_buffer("native_mean", torch.zeros(n))
            self.register_buffer("native_scale", torch.ones(n))
            self.register_buffer("basis", torch.zeros(n, 48))
        self.semantic = network(n, width, width)
        self.a_reference = nn.Linear(48, width)
        self.semantic_attention = attention_block(width, 4)
        self.physical = PhysicalEncoder(width)
        self.g_reference = nn.Linear(32, width)
        self.a_residual = nn.Linear(width, 48)
        self.g_residual = nn.Linear(width, 32)
        for head in (self.a_residual, self.g_residual):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @torch.no_grad()
    def fit_appearance(self, native):
        """Use only the enrollment partition to establish a frozen host coordinate system."""
        if self.inherited or len(native) < 2:
            raise ValueError("Independent appearance initialization requires at least two normal returns")
        x = native.double()
        self.native_mean.copy_(x.mean(0))
        self.native_scale.copy_(x.std(0).clamp_min(1e-4))
        x = (x - self.native_mean) / self.native_scale
        values, axes = torch.linalg.eigh(x.T @ x / (len(x) - 1))
        count = min(len(values), self.basis.shape[1])
        self.basis.zero_()
        self.basis[:, :count].copy_(axes[:, -count:] / values[-count:].clamp_min(1e-4).sqrt())

    def transfer_appearance(self, reference):
        if not self.inherited or reference.native_width != self.native_width:
            raise ValueError("Accepted appearance transfer requires the matching inherited host width")
        for name in ("detail", "embedding", "appearance_adapter"):
            getattr(self, name).load_state_dict(getattr(reference, name).state_dict())

    def anchors(self, batch):
        native = batch["native"]
        if self.inherited:
            a = self.embedding(torch.cat((native[:, :self.native_width], self.detail(batch["detail"])), 1))
            a = a + self.appearance_adapter(a)
        else:
            a = ((native - self.native_mean) / self.native_scale) @ self.basis
        patch = batch["physical"]
        xyz = patch[..., :3]
        weights = patch[..., 5:6] / patch[..., 5:6].sum(2, keepdim=True).clamp_min(1)
        mean = (xyz * weights).sum(2)
        offset = xyz - mean[:, :, None]
        spread = (offset.square() * weights).sum(2).sqrt()
        cross = offset[..., [0, 0, 1]] * offset[..., [1, 2, 2]]
        covariance = (cross * weights).sum(2)
        cross_spread = covariance.sign() * covariance.abs().sqrt()
        remission = (patch[..., 3:4] * weights).sum(2)
        shape = torch.cat((mean, spread, cross_spread, remission), dim=2).flatten(1)
        return a, torch.cat((shape, batch["center"]), 1)

    def appearance_features(self, batch, a0):
        center = self.semantic(batch["native"])
        neighbors = self.semantic(batch["semantic"])
        valid = F.pad(batch["context_valid"], (1, 0), value=True)
        appearance = self.semantic_attention(torch.cat((center[:, None], neighbors), 1),
                                             src_key_padding_mask=~valid)
        a = appearance[:, 0] + self.a_reference(a0)
        return a, appearance, self.a_residual(a)

    def forward(self, batch):
        a0, g0 = self.anchors(batch)
        a, appearance, ha = self.appearance_features(batch, a0)
        g, scales = self.physical(batch)
        g = g + self.g_reference(g0)
        return a0, g0, ha, self.g_residual(g), a, g, appearance, scales


class RelativeMetric(nn.Module):
    """Change a fitted metric W to W(I+D), with ||D||_2 < 1/2."""

    def __init__(self, width):
        super().__init__()
        self.displacement = nn.Parameter(torch.zeros(width, width, dtype=torch.float64))

    def forward(self, original):
        delta = self.displacement
        return original + original @ (0.5 * delta / (1 + torch.linalg.vector_norm(delta)))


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
        for meters, appearance_level, physical_level in zip(
            (0.35, 1.4), self.appearance_levels, self.physical_levels
        ):
            cells = np.floor(xyz.astype(np.float64) / meters).astype(np.int64)
            cells -= cells.min(0)
            key = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
            _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
            order = torch.as_tensor(np.argsort(inverse, kind="stable"), device=points.device)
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
        return torch.stack((appearance, geometry), 1)


class FunctionPreservingATG(NativeR3):
    """One native scoring graph with learned expansions before and after hard retrieval."""

    def __init__(self, native_width, classes, width=64):
        super().__init__(native_width, classes)
        self.width = width
        self.use_region = True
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
        self.register_buffer("reference_prior", torch.full((4, 512), 1. / 512))
        for head in (*self.expansion.values(), self.query_delta, self.key_delta):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for memory, name in self.metric_parameters():
            size = getattr(memory, name).shape[1]
            nn.utils.parametrize.register_parametrization(memory, name, RelativeMetric(size))
            memory.parametrizations[name].original.requires_grad_(False)

    def metric_parameters(self):
        return ((self.appearance_memory, "metric"), (self.geometry_memory, "metric"),
                (self.joint_memory, "transform"))

    @classmethod
    def from_reference(cls, reference, width=64, *, seed=SEED):
        """Copy the full fitted graph, leaving expansion initialization reproducible."""
        if type(reference) is not NativeR3 or not reference.use_region or reference.voxel_control:
            raise ValueError("Unified initialization requires the connected-surface Native R3 model")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = cls(reference.native_width, reference.classes, width)
        state = model.state_dict()
        source = reference.state_dict()
        for key, value in source.items():
            if key in ("appearance_memory.metric", "geometry_memory.metric", "joint_memory.transform"):
                module, name = key.split(".")
                key = f"{module}.parametrizations.{name}.original"
            state[key] = value
        model.load_state_dict(state, strict=True)
        return model.to(reference.input_mean.device).train(reference.training)

    def template_tokens(self):
        banks = (self.appearance_memory.bank, self.geometry_memory.bank, self.joint_memory.bank)
        keys = torch.stack([project(bank.float()) for project, bank in zip(self.bank_projection, banks)])
        keys = keys + self.template_identity + self.role[2:5, None]
        # One bank-wide normal knowledge token per role, independent of the scan.
        weights = (keys * self.template_pool[:, None]).sum(2).div(math.sqrt(self.width)).softmax(1)
        return keys, (keys * weights[:, :, None]).sum(1)

    def pre_interaction(self, tokens, global_templates):
        roles = tokens + self.role[None, :2]
        inputs = torch.cat((roles, global_templates.expand(len(tokens), -1, -1)), 1)
        return self.interaction(inputs)[:, :2]

    def encode_measurements(self, obs, inputs):
        independent = self.hierarchy(obs, inputs)
        a, g = independent.unbind(1)
        _, global_templates = self.template_tokens()
        tokens = torch.cat([self.pre_interaction(block, global_templates) for block in independent.split(1024)])
        # The two absolute metrics keep their own observation paths even after
        # fitting. Shared template knowledge changes the joint query and verifier.
        extensions = {name: self.expansion[name](a) for name in ("appearance", "alternate", "variance")}
        extensions.update({name: self.expansion[name](g) for name in ("geometry", "support")})
        for name in ("variance", "support"):
            extensions[name] = extensions[name].flatten()
        sample, enc = super().encode_measurements(obs, inputs, extensions=extensions)
        enc["atg"] = tokens
        enc["joint_residual"] = self.expansion["joint_residual"](tokens.flatten(1))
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
        logits = log_prior + (query @ keys[2].T) / math.sqrt(self.width)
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
        joint = torch.cat((tokens, query[:, None] + self.role[5], keys[2][ids]), 1)
        result = self.interaction(joint)
        shared = result[:, 2]
        q_delta = self.query_delta(torch.cat((shared, ratio.mean(1)), 1))
        k_delta = self.key_delta(torch.cat((result[:, 3:], ratio), 2))
        return q_delta, k_delta, shared


class ComplementaryATG(nn.Module):
    """Four absolute support inequalities on aligned frozen-host and raw LiDAR observations."""

    def __init__(self, native_width, classes, *, inherited=False, modes=512):
        super().__init__()
        self.native_width, self.classes = native_width, classes
        self.inherited, self.modes = inherited, modes
        self.control = "full"
        width = 96
        self.encoders = SupportEncoders(native_width, classes, width, inherited)
        self.support = SupportSystem(48, 32, width, classes, modes=modes)
        self.role = nn.Parameter(torch.randn(5, width) * 0.02)  # A, G, T_A, T_G, T_R
        self.interaction = nn.ModuleList(attention_block(width, 4) for _ in range(3))
        self.joint = nn.Sequential(nn.LayerNorm(5 * width), nn.Linear(5 * width, width))
        self.context_geometry = network(8, width, width)
        self.context_range = network(1, width, width)
        self.context_norm = nn.LayerNorm(width)

    def predict_reference(self, observations, *, evidence=None):
        """Use the candidate's first-view appearance inside the accepted operator graph.

        In this comparison both searches and the joint verifier see the adapted
        first view. The alternate view, physical coordinates, reference banks and
        spatial operators retain their accepted definitions. Zero residual makes
        every downstream input identical, including before hard retrieval.
        """
        ref = self.reference_readout
        rows = np.arange(len(observations.ids))
        sample, enc = ref.encode_measurements(observations, native_measurements(observations, rows))
        patches = MetricNeighborhoods(observations)
        adapted = []
        for start in range(0, len(rows), 256):
            block = rows[start:start+256]
            base = enc["appearance"][block]
            _, _, delta = self.encoders.appearance_features(patches.measurements(block), base)
            adapted.append(base + delta)
        enc["appearance"] = torch.cat(adapted)
        if evidence is not None:
            evidence["first_view"] = enc["appearance"]
        result = ref.score_encoded(sample, enc, evidence=evidence)
        result["slots"] = observations.ids
        return result

    def interact(self, a, g, keys, retrieved, valid):
        # Attention updates query-specific copies. Persistent normal keys and
        # the fixed part of each absolute distance remain outside this path.
        templates = [key[ids] + self.role[j+2] for j, (key, ids) in enumerate(zip(keys, retrieved))]
        tokens = torch.cat((a + self.role[0], g + self.role[1], *templates), dim=1)
        valid = F.pad(valid, (0, tokens.shape[1] - valid.shape[1]), value=True)
        for block in self.interaction:
            tokens = block(tokens, src_key_padding_mask=~valid)
        g_start = a.shape[1]
        t_start = g_start + g.shape[1]
        spans = tokens[:, t_start:].split([x.shape[1] for x in templates], dim=1)
        summary = torch.cat([tokens[:, 0], tokens[:, g_start], *(x.mean(1) for x in spans)], 1)
        return self.joint(summary)

    def forward(self, batch, *, donor_context=None, donor_event=None):
        a0, g0, ha, hg, a, g, appearance, scales = self.encoders(batch)
        marginal = self.support.marginals(a0, g0, ha, hg)
        retrieved = self.support.retrieve(a0, g0, marginal)
        keys = self.support.keys()
        a_tokens = torch.cat((a[:, None], appearance[:, 1:]), 1)
        g_tokens = torch.cat((g[:, None], scales), 1)
        valid = batch["context_valid"]
        joint = self.interact(a_tokens, g_tokens, keys, retrieved, F.pad(valid, (1, 4), value=True))

        # Infer a separate shortlist solely from surrounding returns and range.
        # This invokes the same attention and projection on blind observations,
        # so even hard observed-event retrieval leaves a continuous score path.
        surroundings = slice(None) if donor_context is None else donor_context
        ctx_a = self.encoders.semantic(batch["semantic"][surroundings])
        ctx_g = self.context_geometry(batch["context_geometry"][surroundings])
        ctx_valid = valid[surroundings]
        r = self.context_range(batch["range"][:, None] / 50)
        weights = ctx_valid.to(r.dtype)
        weights = (weights / weights.sum(1, keepdim=True).clamp_min(1))[:, :, None]
        a_mean = (ctx_a * weights).sum(1) + r
        g_mean = (ctx_g * weights).sum(1) + r

        def shortlist(sources):
            return tuple((source @ key.T).argsort(dim=1, descending=True, stable=True)[:, :min(4, len(key))]
                         for source, key in zip(sources, keys))

        ctx_ids = shortlist((a_mean, g_mean, (a_mean + g_mean) / 2))
        blind_a = torch.cat((a_mean[:, None], ctx_a), 1)
        blind_g = torch.cat((g_mean[:, None], ctx_g), 1)
        blind_valid = F.pad(ctx_valid, (1, 0), value=True).repeat(1, 2)
        ctx = self.context_norm(self.interact(blind_a, blind_g, keys, ctx_ids, blind_valid))
        # Cross-role conditionals reuse the same trained interaction as the
        # full observation, with the entire target modality absent. Persistent
        # normal keys are legal inputs; its target point's winning IDs are not.
        a_ids = shortlist((appearance[:, 0] + r,) * 3)
        g_ids = shortlist((g + r,) * 3)
        a_valid = F.pad(valid, (1, 1), value=True)
        g_valid = valid.new_ones((len(valid), 1 + g_tokens.shape[1]))
        from_a = self.interact(appearance, r[:, None], keys, a_ids, a_valid)
        from_g = self.interact(r[:, None], g_tokens, keys, g_ids, g_valid)
        return self.support(a0, g0, ha, hg, from_a, from_g, joint, ctx, batch["range"],
                            ctx_valid.any(1), marginals=marginal, retrieved=retrieved, donor_event=donor_event)

    def predict(self, observations):
        if observations.features.shape[1] != self.native_width or observations.logits.shape[1] != self.classes:
            raise ValueError("Frozen host dimensions differ from the fitted support model")
        n = len(observations.ids)
        logits = observations.logits
        scores = logits.new_empty(n)
        result = dict(score=scores, logits=logits, semantic=logits.argmax(1), slots=observations.ids)
        is_donor = self.control.startswith("donor-")
        if is_donor:
            result["donor_matched"] = np.zeros(n, dtype=bool)
        if not n:
            return result
        if self.control == "reference-compatible":
            return self.predict_reference(observations)
        if self.control not in ("full", *SUPPORT_CONTROLS):
            raise ValueError(f"Unknown support control {self.control}")
        patches = MetricNeighborhoods(observations)
        if is_donor:
            # At most 49 IDs are excluded (center plus three 16-point
            # patches). A scale with more references always has usable context.
            # For small clouds match the complete scale-availability pattern.
            availability = np.full(n, 7 if self.support.rel_available[1] else 0, dtype=np.uint8)
            if availability[0] and min(map(len, patches.references)) <= 49:
                for i in range(0, n, 256):
                    rows = np.arange(i, min(i + 256, n))
                    valid = patches.measurements(rows)["context_valid"].cpu().numpy()
                    availability[rows] = valid @ np.array([1, 2, 4], dtype=np.uint8)
            # Use the identical device, dtype and range calculation as measurements().
            xyz = torch.as_tensor(patches.xyzi[:, :3], device=logits.device)
            ranges = torch.linalg.vector_norm(xyz, dim=1)
            bins = torch.bucketize(ranges, self.support.range_cuts)
            batches = matched_donor_batches(observations.ids, observations.xyz, ranges.cpu().numpy(),
                                           bins.cpu().numpy(), availability)
        else:
            batches = ((np.arange(i, min(i + 256, n)), None) for i in range(0, n, 256))
        for rows, donor in batches:
            args = {}
            if is_donor:
                result["donor_matched"][rows] = donor != np.arange(len(rows))
                key = "donor_context" if self.control == "donor-context" else "donor_event"
                args[key] = torch.as_tensor(donor, device=logits.device)
            out = self(patches.measurements(rows), **args)
            if self.control == "marginal":
                scores[rows] = torch.linalg.vector_norm(out["deficits"][:, :2].relu(), dim=1)
            else:
                scores[rows] = out["score"]
        return result


def matched_donor_batches(slots, xyz, ranges, bins, availability, batch_size=256):
    """Keep scan-level donor matches fixed under batching and preserve slot identity.

    For each context mask and acquisition bin, split range-sorted returns into windows of at
    most 64. Half-rotate the azimuth order within a window. Unavailable rows
    and singletons retain genuine inputs. No labels or scores enter matching.
    """
    if batch_size < 64:
        raise ValueError("Each inference batch must hold a complete 64-return matching window")
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    chunks, permutations, count = [], [], 0
    for pattern in np.unique(availability):
        for bucket in np.unique(bins[availability == pattern]):
            ids = np.flatnonzero((bins == bucket) & (availability == pattern))
            ids = ids[np.lexsort((slots[ids], ranges[ids]))]
            for window in np.array_split(ids, math.ceil(len(ids) / 64)):
                if count + len(window) > batch_size:
                    yield np.concatenate(chunks), np.concatenate(permutations)
                    chunks, permutations, count = [], [], 0
                window = window[np.lexsort((slots[window], azimuth[window]))]
                index = np.arange(len(window)) + count
                permutations.append(np.roll(index, len(window) // 2) if pattern else index)
                chunks.append(window)
                count += len(window)
    if chunks:
        yield np.concatenate(chunks), np.concatenate(permutations)


def normal_fit_groups(fit):
    """Separate template, scale and optimizer scans in blocks of consecutive fit frames."""
    blocks = ([], [], [])
    for frame, record in fit:
        role = min((frame // 10) % 7, 2)
        blocks[role].append((frame, record))
    return blocks


@torch.no_grad()
def normal_measurements(records, host, per_scan=4096):
    """Cache only input observations, frozen host outputs and mapped class targets in RAM."""
    data, widths = {}, None
    labels = np.empty(len(records) * per_scan, dtype=np.int64)
    for index, (frame, record) in enumerate(records):
        # The reader rejects any explicit anomaly in the entire scan before context is built.
        raw = p.read_normal_record(record)
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        interface = (obs.features.shape[1], len(obs.vocabulary))
        if widths is not None and widths != interface:
            raise ValueError("Native interface changed within the normal fit population")
        widths = interface
        queries = p.normal_queries(frame, raw)
        if per_scan < len(queries):
            rng = np.random.default_rng([SEED, frame, 1])
            queries = np.sort(rng.choice(queries, per_scan, replace=False))
        if len(queries) != per_scan or not raw["normal"][queries].all():
            raise ValueError("Normal query population changed")
        allowed = raw["allowed"][queries]
        if (allowed.sum(1) > 1).any():
            raise ValueError("Ambiguous normal fine-class mapping")
        start = index * per_scan
        labels[start:start + per_scan] = np.where(allowed.any(1), allowed.argmax(1), -1)
        neighborhoods = MetricNeighborhoods(obs)
        for offset in range(0, per_scan, 256):
            batch = neighborhoods.measurements(queries[offset:offset + 256])
            for name, value in batch.items():
                value = value.detach().cpu().numpy()
                if name not in data:
                    data[name] = np.empty((len(labels), *value.shape[1:]), dtype=value.dtype)
                data[name][start + offset:start + offset + len(value)] = value
        if (index + 1) % 50 == 0:
            print(f"Prepared frozen normal scans {index + 1}/{len(records)}", flush=True)
    return data, labels, widths


class VerificationPatches(MetricNeighborhoods):
    """Complete scan, shared 0.35/0.7/1.4 m voxel tree, and point/context witnesses."""

    def __init__(self, obs, frame=None):
        super().__init__(obs)
        self.frame = frame
        xyz = self.xyzi[:, :3].astype(np.float64)
        leaf = np.floor(xyz / 0.35).astype(np.int64)
        cells, inverse, mass = np.unique(leaf, axis=0, return_inverse=True, return_counts=True)
        # Each occupied leaf records centered XYZ, spread, remission and log occupancy.
        # Working in cell-relative coordinates avoids cancellation at long range.
        offset = xyz / 0.35 - (leaf + 0.5)
        mean = np.stack([np.bincount(inverse, weights=v) / mass for v in offset.T], 1)
        centered = offset - mean[inverse]
        std = np.stack([np.sqrt(np.bincount(inverse, weights=v*v) / mass) for v in centered.T], 1)
        remission = np.bincount(inverse, weights=self.xyzi[:, 3]) / mass
        features = np.column_stack((mean, std, remission, np.log1p(mass))).astype(np.float32)
        regions, region = np.unique(cells // 4, axis=0, return_inverse=True)
        bits = np.array([4, 2, 1], dtype=np.int64)
        part = ((cells // 2) % 2) @ bits
        child = (cells % 2) @ bits
        self.tree = np.zeros((len(regions), 8, 8, 8), dtype=np.float32)
        self.tree[region, part, child] = features
        self.region = region[inverse]
        self.part = part[inverse]
        self.offset = offset.astype(np.float32)
        if frame is not None and not (0 <= frame < 2**31-1 and len(regions) < 2**32):
            raise ValueError("Frame or region identifier outside the shared tree index")

    def measurements(self, rows):
        # V1's full-resolution return patches and disjoint surrounding witnesses are
        # independent of its learned model and are identical for train and deployment.
        batch = super().measurements(rows)
        rows = np.asarray(rows, dtype=np.int64)
        region = self.region[rows]
        device = self.native.device
        # Negative IDs are local to a single deployed scan; training-bank IDs
        # include the physical scan identity even when mixing reference rows.
        region_id = -(region + 1) if self.frame is None else (int(self.frame) << 32) + region
        batch.update(octree=torch.as_tensor(self.tree[region], device=device),
                     region_id=torch.as_tensor(region_id, device=device),
                     part_index=torch.as_tensor(self.part[rows], device=device),
                     point_offset=torch.as_tensor(self.offset[rows], device=device))
        return batch


class VerificationGeometry(nn.Module):
    """Point, part and region coordinates propagated from a shared measured hierarchy."""

    def __init__(self, width):
        super().__init__()
        self.point = network(5, width, width)
        self.fine = network(2*width + 5, width, width)
        self.leaf = network(11, width, width)
        self.part = network(2*width, width, width)
        self.locate = network(width + 3, width, width)
        self.region = network(2*width, width, width)
        corners = torch.tensor([[a, b, c] for a in (-.25, .25)
                                          for b in (-.25, .25) for c in (-.25, .25)])
        self.register_buffer("corners", corners)

    @staticmethod
    def pool(values, mask):
        """Concatenate the empirical mean and maximum over occupied children."""
        keep = mask.unsqueeze(-1)
        mean = values.masked_fill(~keep, 0.).sum(-2) / keep.sum(-2).clamp_min(1)
        largest = values.masked_fill(~keep, torch.finfo(values.dtype).min).amax(-2)
        return torch.cat((mean, torch.where(mask.any(-1, keepdim=True), largest, 0.)), -1)

    def forward(self, batch):
        near = batch["physical"][:, 0]
        point = self.fine(torch.cat((self.pool(self.point(near[:, :, :5]), near[:, :, 5].bool()),
                                     batch["point_offset"], batch["center"]), -1))
        # One encoding per distinct full region in this batch, regardless of queried
        # points. Child order is the octant's actual position inside the parent.
        order = torch.argsort(batch["region_id"], stable=True)
        _, counts = torch.unique_consecutive(batch["region_id"][order], return_counts=True)
        first = counts.cumsum(0) - counts
        inverse = torch.empty_like(order)
        inverse[order] = torch.repeat_interleave(torch.arange(len(counts), device=order.device),
                                                 counts, output_size=len(order))
        cells = batch["octree"][order[first]]
        occupied = cells[..., 7] > 0
        offsets = self.corners.expand(*cells.shape[:-2], -1, -1)
        leaves = self.leaf(torch.cat((cells, offsets), -1))
        parts = self.part(self.pool(leaves, occupied))
        located = self.locate(torch.cat((parts, self.corners.expand(len(parts), -1, -1)), -1))
        region = self.region(self.pool(located, occupied.any(-1)))
        return torch.cat((point, parts[inverse, batch["part_index"]], region[inverse]), -1)


def verification_surface(patches):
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


@torch.no_grad()
def verification_measurements(records, host, per_scan=4096):
    """Read the fixed normal queries and record their physical slot and frame provenance."""
    if not records or not 1 <= per_scan <= 4096:
        raise ValueError("Verification requires nonempty normal frames and 1..4096 queries per scan")
    data, widths = {}, None
    size = len(records) * per_scan
    labels = np.empty(size, np.int64)
    for index, (frame, record) in enumerate(records):
        raw = p.read_normal_record(record)
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        interface = (obs.features.shape[1], len(obs.vocabulary))
        if widths is not None and widths != interface:
            raise ValueError("Native interface changed within normal observations")
        widths = interface
        rows = p.normal_queries(frame, raw)
        if per_scan < len(rows):
            rng = np.random.default_rng([SEED, frame, 1])
            rows = np.sort(rng.choice(rows, per_scan, replace=False))
        allowed = raw["allowed"][rows]
        if len(rows) != per_scan or not raw["normal"][rows].all() or (allowed.sum(1) > 1).any():
            raise ValueError("Invalid normal query or ambiguous fine-class mapping")
        block = slice(index*per_scan, (index+1)*per_scan)
        label = np.where(allowed.any(1), allowed.argmax(1), -1)
        labels[block] = label
        patches = VerificationPatches(obs, frame=frame)
        for start in range(0, len(rows), 256):
            subset = rows[start:start+256]
            batch = patches.measurements(subset)
            values = {key: v.cpu().numpy() for key, v in batch.items()}
            normals, valid = verification_surface(values["physical"][:, 0])
            rotation, translation = raw["pose"][:3, :3], raw["pose"][:3, 3]
            values.update(frame=np.full(len(subset), frame, dtype=np.int64),
                          slot=obs.ids[subset], world=obs.xyz[subset] @ rotation.T + translation,
                          normal_world=(normals @ rotation.T).astype(np.float32), surface_valid=valid)
            for key, v in values.items():
                if key not in data:
                    data[key] = np.empty((size, *v.shape[1:]), dtype=v.dtype)
                offset = block.start + start
                data[key][offset:offset+len(v)] = v
        if (index + 1) % 50 == 0:
            print(f"Prepared normal verification scans {index + 1}/{len(records)}", flush=True)
    return data, labels, widths


def verification_repeats(data, labels):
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


def physical_targets(left_batch, right_batch):
    """Squared Gaussian MMD of actual metric return offsets at each shared scale.

    The biased empirical kernel mean distance includes each set's diagonal
    terms. Empty scales supply no witness. A pair with no common scale gets NaN.
    """
    left, right = left_batch["physical"], right_batch["physical"]
    x, y = left[..., :3], right[..., :3]
    a, b = left[..., 5], right[..., 5]
    wa = a / a.sum(-1, keepdim=True).clamp_min(1)
    wb = b / b.sum(-1, keepdim=True).clamp_min(1)
    bandwidth = x.new_tensor((.2, .7, 2.0))[None, :, None, None]

    def kernel(s, t, u, v):
        d = torch.cdist(s, t, compute_mode="donot_use_mm_for_euclid_dist")
        k = torch.exp(-.5 * (d / bandwidth).square())
        return (k * u.unsqueeze(-1) * v.unsqueeze(-2)).sum((-2, -1))

    value = (kernel(x, x, wa, wa) + kernel(y, y, wb, wb) - 2*kernel(x, y, wa, wb)).clamp_min(0)
    valid = a.any(-1) & b.any(-1)
    count = valid.sum(-1)
    return torch.where(count > 0, (value*valid).sum(-1) / count.clamp_min(1), torch.nan)


def normal_batch(data, rows, device):
    return {key: torch.from_numpy(values[rows]).to(device) for key, values in data.items()}


class NormalVerification(nn.Module):
    """Continuous verification against actual typed and untyped normal observations."""

    def __init__(self, native_width, classes, modes=128, width=32):
        super().__init__()
        self.native_width, self.classes = native_width, classes
        self.modes, self.width = modes, width
        n = native_width + classes
        self.register_buffer("native_mean", torch.zeros(n + 1))
        self.register_buffer("whitener", torch.eye(n + 1))
        self.geometry = VerificationGeometry(width)
        self.geometry_anchor = VerificationGeometry(width).requires_grad_(False)
        self.register_buffer("geometry_frozen", torch.tensor(False))
        self.register_buffer("units_sq", torch.ones(3))
        self.register_buffer("range_cuts", torch.zeros(3))
        self.register_buffer("prior", torch.full((4, modes), 1. / modes))
        self.register_buffer("gamma", torch.tensor(0.))
        self.fusion_logit = nn.Parameter(torch.tensor(0.))
        self.appearance_input = nn.Linear(n + 1, width)
        self.neighbor_input = nn.Linear(n, width)
        self.appearance_block = attention_block(width, 4)
        self.appearance_delta = nn.Linear(width, n + 1)
        nn.init.zeros_(self.appearance_delta.weight)
        nn.init.zeros_(self.appearance_delta.bias)
        self.shape_token = nn.Linear(width, width)
        self.reference_token = nn.Linear(n + 1 + 3 * width, width)
        self.template_identity = nn.Parameter(torch.zeros(modes, width))
        self.reference_attention = attention_block(width, 4)
        self.local_attention = attention_block(width, 4)
        self.role_code = nn.Parameter(torch.randn(7, width) * .02)
        self.read_reference = nn.MultiheadAttention(width, 4, batch_first=True, dropout=0.)
        self.relation = nn.Sequential(nn.LayerNorm(3 * width), nn.Linear(3 * width, width))
        # Native features of surrounding points can encode the center through
        # the frozen host. Use disjoint measured returns and range for the
        # reference-identity predictor; appearance attention can still use native features.
        self.context = network(3 * (8 + 1) + 1, 2 * width, modes)
        self.raw_keys = ("native", "detail", "center", "range", "semantic", "physical",
                         "context_geometry", "context_valid", "octree", "region_id", "part_index", "point_offset")
        self.dynamic = [f"ref_{key}" for key in self.raw_keys] + [
            "reference_label", "geometry_class", "ref_a0", "ref_g0"]
        for key in self.dynamic:
            dtype = torch.bool if key in ("ref_context_valid", "geometry_class") else torch.float32
            if key in ("reference_label", "ref_region_id", "ref_part_index"):
                dtype = torch.long
            self.register_buffer(key, torch.empty(0, dtype=dtype))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key in self.dynamic:
            if prefix + key in state_dict:
                getattr(self, key).resize_(state_dict[prefix + key].shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def lambda_value(self):
        return self.fusion_logit.sigmoid()

    def _native_vector(self, native):
        logits = native[..., self.native_width:]
        ambiguity = p.semantic_ambiguity(-logits).to(native.dtype)
        return torch.cat((native, ambiguity[:, None]), dim=1)

    @torch.no_grad()
    def fit_native(self, batch):
        native = torch.as_tensor(batch["native"], device=self.native_mean.device)
        if len(native) < 2:
            raise ValueError("Normal whitening requires at least two enrollment observations")
        x = self._native_vector(native).double()
        self.native_mean.copy_(x.mean(0))
        x = x - self.native_mean.double()
        cov = x.T @ x / (len(x) - 1)
        eig, basis = torch.linalg.eigh(cov)
        ridge = max(1e-6, float(cov.diag().mean()) * .01)
        self.whitener.copy_((basis * (eig.clamp_min(0) + ridge).rsqrt()) @ basis.T)
        return dict(dimensions=x.shape[1], observations=len(x), covariance_ridge=ridge)

    def _appearance_anchor(self, batch):
        return (self._native_vector(batch["native"]) - self.native_mean) @ self.whitener

    @torch.no_grad()
    def freeze_geometry(self):
        self.geometry_anchor.load_state_dict(self.geometry.state_dict())
        self.geometry_anchor.requires_grad_(False).eval()
        self.geometry_frozen.fill_(True)

    def _encode(self, batch, anchors=None):
        a0, g0 = anchors if anchors is not None else (
            self._appearance_anchor(batch), self.geometry_anchor(batch))
        keep = F.pad(batch["context_valid"], (1, 0), value=True)
        nodes = torch.cat((self.appearance_input(a0)[:, None], self.neighbor_input(batch["semantic"])), 1)
        nodes = self.appearance_block(nodes, src_key_padding_mask=~keep)
        adapted = a0 + self.appearance_delta(nodes[:, 0])
        g = self.geometry(batch)
        tokens = torch.cat((nodes, self.shape_token(g.reshape(len(g), 3, self.width))), 1) + self.role_code
        return (a0, adapted, g0, g), tokens, F.pad(keep, (0, 3), value=True)

    def _relation(self, tokens, keep, memory):
        local = self.local_attention(tokens, src_key_padding_mask=~keep)
        center = local[:, 0]
        physical = local[:, 4:].mean(1)
        # All queries read the same complete memory. Placing the independent
        # point queries in the sequence dimension avoids replicating the bank.
        read = self.read_reference(((center + physical) / 2)[None], memory, memory,
                                   need_weights=False)[0][0]
        return self.relation(torch.cat((center, physical, read), 1))

    def _bank(self):
        raw = {key: getattr(self, "ref_" + key) for key in self.raw_keys}
        coord, tokens, keep = self._encode(raw, (self.ref_a0, self.ref_g0))
        memory = self.reference_token(torch.cat((coord[1], coord[3]), 1))[None]
        memory = self.reference_attention(memory + self.template_identity[None, :memory.shape[1]])
        return coord, memory, self._relation(tokens, keep, memory)

    @staticmethod
    def _distances(left, right):
        return euclidean_rows(left.contiguous(), right.contiguous()).square()

    def _raw_distances(self, batch, bank):
        coord, tokens, keep = self._encode(batch)
        refs, memory, ref_relation = bank
        a0, a, g0, g = coord
        da = .5 * (self._distances(a0, refs[0]) + self._distances(a, refs[1]))
        dg = .5 * (self._distances(g0, refs[2]) + self._distances(g, refs[3]))
        dr = self._distances(self._relation(tokens, keep, memory), ref_relation)
        return da, dg, dr, g

    def _context_logits(self, batch):
        valid = batch["context_valid"]
        surroundings = batch["context_geometry"]
        x = torch.cat((surroundings * valid[..., None], valid[..., None].to(surroundings)), 2)
        return self.context(torch.cat((x.flatten(1), batch["range"][:, None] / 50.), 1))[:, :len(self.reference_label)]

    def _forward(self, batch, bank, typed):
        da, dg, dr, geometry = self._raw_distances(batch, bank)
        a, g, rel = (torch.log1p(d / self.units_sq[k]) for k, d in enumerate((da, dg, dr)))
        center = a + g + rel
        context_logits = self._context_logits(batch)
        with torch.no_grad():
            prior = self.prior[torch.bucketize(batch["range"], self.range_cuts), :len(self.reference_label)]
            mixture = (1 - self.gamma) * prior + self.gamma * context_logits.softmax(1)
            penalty = (prior.log() - mixture.log()).clamp_min(0) * batch["context_valid"].any(1)[:, None]
        joint_energy = center + penalty
        amin, ai = a.min(1)
        gmin, gi = g.min(1)
        joint, ji = joint_energy.min(1)
        lam = self.lambda_value()
        out = dict(score=(1 - lam) * (amin + gmin) + lam * joint, a=amin, g=gmin, joint=joint,
                   center=center, context_logits=context_logits, geometry=geometry)
        if typed:
            membership = self.reference_label[:, None] == torch.arange(self.classes, device=a.device)
            # Every typed joint reference's own A/G projection belongs to its
            # class. Geometry can additionally be shared across observed classes.
            def restricted(energy, members):
                return energy[:, :, None].masked_fill(~members, torch.inf).min(dim=1).values
            ca = restricted(a, membership)
            cg = restricted(g, self.geometry_class)
            cj = restricted(joint_energy, membership)
            valid = membership.any(0)
            # Compute on finite placeholders at unavailable classes. Masking a
            # later loss alone would leave 0 * inf in the fusion-logit gradient.
            finite = lambda x: x.masked_fill(~valid, 0.)
            cs = ((1 - lam) * (finite(ca) + finite(cg)) + lam * finite(cj)).masked_fill(~valid, torch.inf)
            out.update(class_score=cs, class_a=ca, class_u=ca + cg, class_joint=cj, class_valid=valid,
                       winner_a=ai, winner_g=gi, winner_joint=ji,
                       winner_a_class=self.reference_label[ai], winner_g_class=self.reference_label[gi],
                       winner_joint_class=self.reference_label[ji])
        return out

    def forward(self, batch, *, typed=False):
        if not len(self.reference_label):
            raise ValueError("Register actual normal references before verification")
        return self._forward(batch, self._bank(), typed)

    @torch.no_grad()
    def targets(self, batch):
        # These observed center assignments define BOTH the categorical prior
        # and supervision. They stay fixed throughout subsequent optimization.
        a0, g0 = self._appearance_anchor(batch), self.geometry_anchor(batch)
        return self._anchor_targets(a0, g0)

    def _anchor_targets(self, a0, g0):
        return (torch.log1p(self._distances(a0, self.ref_a0) / self.units_sq[0]) +
                torch.log1p(self._distances(g0, self.ref_g0) / self.units_sq[1])).argmin(1)

    @staticmethod
    def _farthest(coords, labels, modes):
        # Class-stratified farthest-first in a fixed Euclidean product
        # coordinate. Each selected identity is a real joint observation; the
        # 2-approximation applies within each stratum with its assigned budget.
        groups, counts = np.unique(labels, return_counts=True)
        if len(groups) > modes or len(labels) == 0:
            raise ValueError("The normal reference budget must cover every observed stratum")
        quota = np.ones(len(groups), dtype=np.int64)
        for _ in range(min(modes, len(labels)) - len(groups)):
            priority = np.where(quota < counts, np.sqrt(counts) / (quota + 1), -np.inf)
            quota[int(priority.argmax())] += 1
        output = []
        for group, count in zip(groups, quota):
            ids = np.flatnonzero(labels == group)
            x = coords[torch.as_tensor(ids, device=coords.device)]
            chosen = (x - x.mean(0)).square().sum(1).argmin()
            dist = x.new_full((len(x),), torch.inf)
            selected = []
            for _ in range(count):
                selected.append(chosen)
                dist = torch.minimum(dist, (x - x[chosen]).square().sum(1))
                dist[chosen] = -1  # Preserve distinct rows even when coordinates coincide.
                chosen = dist.argmax()
            output.extend(ids[torch.stack(selected).cpu().numpy()].tolist())
        return np.asarray(output, dtype=np.int64)

    @torch.no_grad()
    def enroll(self, enrollment_data, labels, scale_data, scale_labels, device):
        if not bool(self.geometry_frozen):
            raise ValueError("Freeze the pretrained geometry coordinate before enrollment")
        labels = np.asarray(labels)
        if len(labels) != len(enrollment_data["native"]) or len(scale_labels) != len(scale_data["native"]):
            raise ValueError("Reference rows require aligned normal labels")
        def batches(data):
            for i in range(0, len(data["native"]), 512):
                yield normal_batch(data, slice(i, i + 512), device)
        aa, gg = [], []
        for b in batches(enrollment_data):
            aa.append(self._appearance_anchor(b))
            gg.append(self.geometry_anchor(b))
        aa, gg = torch.cat(aa), torch.cat(gg)
        def install(rows):
            raw = normal_batch(enrollment_data, rows, device)
            for key in self.raw_keys:
                setattr(self, "ref_" + key, raw[key])
            indices = torch.as_tensor(rows, device=device)
            self.ref_a0, self.ref_g0 = aa[indices], gg[indices]
            self.reference_label = torch.as_tensor(labels[rows], dtype=torch.long, device=device)

        def role_scale(x):
            return x.var(0, unbiased=False).sum().clamp_min(1e-12).sqrt()

        # R needs a reference memory of its own. Hold the A/G provisional
        # memory fixed while encoding EVERY candidate, so relation distances
        # throughout the final farthest-first search share one coordinate.
        scales = [role_scale(x) for x in (aa, gg)]
        ag = torch.cat((aa / scales[0], gg / scales[1]), dim=1)
        provisional = self._farthest(ag, labels, self.modes)
        install(provisional)
        memory = self._bank()[1]
        relations = []
        for b, a0, g0 in zip(batches(enrollment_data), aa.split(512), gg.split(512)):
            _, tokens, keep = self._encode(b, (a0, g0))
            relations.append(self._relation(tokens, keep, memory))
        rr = torch.cat(relations)
        scales.append(role_scale(rr))
        coords = torch.cat((ag, rr / scales[2]), dim=1)
        selected = self._farthest(coords, labels, self.modes)
        install(selected)

        # Use each stratum's own references, including untyped inliers. The
        # joint radius is measured in the normalized registration coordinate;
        # each role's radii are in its original Euclidean coordinate units.
        coverage = {}
        for stratum in np.unique(labels):
            members = torch.as_tensor(np.flatnonzero(labels == stratum), device=device)
            refs = torch.as_tensor(selected[labels[selected] == stratum], device=device)
            distances_by_role = {}
            for name, values in (("appearance", aa), ("geometry", gg), ("relation", rr), ("joint", coords)):
                centers = values[refs]
                nearest = torch.cat([euclidean_rows(values[block], centers).amin(1) for block in members.split(512)])
                quantiles = torch.quantile(nearest, nearest.new_tensor([.95, .99]), interpolation="higher")
                distances_by_role[name] = dict(q95=float(quantiles[0]), q99=float(quantiles[1]),
                                               max=float(nearest.max()))
            coverage[str(int(stratum))] = dict(points=len(members), references=len(refs), radii=distances_by_role)
        bank = self._bank()
        distances = [[], [], []]
        for b in batches(scale_data):
            da, dg, dr, _ = self._raw_distances(b, bank)
            for acc, d in zip(distances, (da, dg, dr)):
                acc.append(d.min(1).values)
        distributions = [torch.cat(acc) for acc in distances]
        units = torch.stack([torch.quantile(v, .95, interpolation="higher") for v in distributions])
        # An exactly constant role contributes zero at enrollment. One squared
        # coordinate unit keeps its expression defined for new observations.
        self.units_sq.copy_(torch.where(units > 0, units, torch.ones_like(units)))
        ranges = torch.as_tensor(enrollment_data["range"], device=device)
        self.range_cuts.copy_(torch.quantile(ranges, ranges.new_tensor([.25, .5, .75])))
        bins = torch.bucketize(ranges, self.range_cuts)
        ref_count = len(selected)
        # Observed assignments allow geometry modes to recur across semantic classes.
        class_ids = torch.arange(self.classes, device=device)
        membership = self.reference_label[:, None] == class_ids
        assigned, g_ids = [], []
        for a0, g0 in zip(aa.split(512), gg.split(512)):
            assigned.append(self._anchor_targets(a0, g0))
            g_ids.append(self._distances(g0, self.ref_g0).argmin(1))
        assigned, g_ids = torch.cat(assigned), torch.cat(g_ids)
        y = torch.as_tensor(labels, device=device)
        typed = y >= 0
        observed = torch.bincount(g_ids[typed] * self.classes + y[typed], minlength=ref_count * self.classes)
        self.geometry_class = membership | (observed.reshape(ref_count, self.classes) > 0)
        hist = torch.bincount(bins * ref_count + assigned, minlength=4 * ref_count).reshape(4, ref_count)
        smooth = hist.float() + .5
        self.prior.zero_()
        self.prior[:, :ref_count].copy_(smooth / smooth.sum(1, keepdim=True))
        return dict(count=ref_count, template_rows=selected.tolist(), labels=self.reference_label.tolist(),
                    provisional_template_rows=provisional.tolist(), registration_role_scales=[float(s) for s in scales],
                    registration_coverage=coverage, relation_registration="fixed provisional memory before relation training",
                    squared_scales=self.units_sq.tolist(), scale_points=len(scale_labels),
                    degenerate_scale_roles=(units == 0).tolist(), prior_counts=hist.tolist(),
                    geometry_class=self.geometry_class.int().tolist(), covered_classes=membership.any(0).tolist())

    @torch.no_grad()
    def fit_gamma(self, scale_data, device):
        # Held-out normals compare conditional and prior probability for the
        # same frozen identity. Minimize convex mixture NLL on [0, 0.99].
        priors, conditionals, anchor_floor = [], [], []
        for i in range(0, len(scale_data["native"]), 512):
            b = normal_batch(scale_data, slice(i, i + 512), device)
            da = self._distances(self._appearance_anchor(b), self.ref_a0) / self.units_sq[0]
            dg = self._distances(self.geometry_anchor(b), self.ref_g0) / self.units_sq[1]
            target = (torch.log1p(da) + torch.log1p(dg)).argmin(1, keepdim=True)
            # The nonnegative learned distances and joint costs cannot reduce
            # a return below this floor, whatever the subsequent parameters.
            floor = torch.log1p(.5 * da.amin(1)) + torch.log1p(.5 * dg.amin(1))
            anchor_floor.append(floor)
            prior = self.prior[torch.bucketize(b["range"], self.range_cuts)].gather(1, target)[:, 0]
            cond = self._context_logits(b).double().softmax(1).gather(1, target)[:, 0]
            priors.append(prior.double())
            conditionals.append(torch.where(b["context_valid"].any(1), cond, prior))
        p0, pc = torch.cat(priors), torch.cat(conditionals)
        diff = pc - p0
        def slope(value):
            return float((-diff / (p0 + value * diff)).mean())
        lo, hi = 0., .99
        if slope(lo) >= 0:
            hi = lo
        elif slope(hi) <= 0:
            lo = hi
        else:
            for _ in range(32):
                mid = (lo + hi) / 2
                if slope(mid) <= 0:
                    lo = mid
                else:
                    hi = mid
        self.gamma.fill_((lo + hi) / 2)
        floor = torch.cat(anchor_floor).double().cpu().numpy()
        q99 = float(np.quantile(floor, .99, method="inverted_cdf"))
        return dict(gamma=float(self.gamma), points=len(p0), prior_nll=float(-p0.log().mean()),
                    anchor_floor_q99=q99, anchor_floor_cvar99=float(q99 + np.maximum(floor - q99, 0).mean() / .01),
                    mixture_nll=float(-(p0 + self.gamma * diff).log().mean()))

    @torch.inference_mode()
    def predict(self, observations):
        logits = observations.logits
        if logits.shape[1] != self.classes or observations.features.shape[1] != self.native_width:
            raise ValueError("Host interface changed since normal reference enrollment")
        scores = logits.new_empty(len(observations.ids))
        if len(scores):
            patches = VerificationPatches(observations)
            # Compute current shared coordinates once for this immutable
            # inference call; no bank cache can survive a parameter update.
            bank = self._bank()
            for i in range(0, len(scores), 512):
                rows = np.arange(i, min(i + 512, len(scores)))
                scores[i:i + len(rows)] = self._forward(patches.measurements(rows), bank, False)["score"]
        return dict(score=scores, logits=logits, semantic=logits.argmax(1), slots=observations.ids)


@torch.no_grad()
def fit_normal_support(model, enrollment, statistics, bank_frames, stat_frames, device):
    stored, labels, _ = enrollment
    if not model.inherited:
        model.encoders.fit_appearance(torch.from_numpy(stored["native"]).to(device))

    def anchors(data):
        a, g = [], []
        for offset in range(0, len(data["native"]), 256):
            batch = normal_batch(data, slice(offset, offset + 256), device)
            appearance, geometry = model.encoders.anchors(batch)
            a.append(appearance)
            g.append(geometry)
        return torch.cat(a), torch.cat(g)

    def scan_groups(labels, frames):
        per_scan, remainder = divmod(len(labels), len(frames))
        if remainder or len(set(frames)) != len(frames):
            raise ValueError("Normal observations lost their source scan identity")
        return torch.tensor(frames, device=device).repeat_interleave(per_scan)

    if set(bank_frames) & set(stat_frames):
        raise ValueError("Enrollment and scale observations must come from disjoint scans")
    model.eval()
    a, g = anchors(stored)
    banks = model.support.enroll(a, g, torch.from_numpy(labels).to(device),
                                 torch.from_numpy(stored["range"]).reshape(-1).to(device),
                                 groups=scan_groups(labels, bank_frames))
    data, stat_labels, _ = statistics
    groups = scan_groups(stat_labels, stat_frames)
    a, g = anchors(data)
    margins = model.support.fit_marginal_scales(a, g, groups)
    values = {key: [] for key in ("gap", "context_ratio", "context_valid")}
    for offset in range(0, len(stat_labels), 128):
        out = model(normal_batch(data, slice(offset, offset + 128), device))
        for key in values:
            values[key].append(out[key])
    relations = model.support.fit_relation_scales(*(torch.cat(v) for v in values.values()), groups)
    return dict(templates=banks, marginal_scales=margins, relation_scales=relations)


def objective_weights(values=None):
    if values is None:
        return dict.fromkeys(OBJECTIVE_NAMES, 1.)
    if isinstance(values, dict):
        if set(values) != set(OBJECTIVE_NAMES):
            raise ValueError("Expected a weight for each of the five normal objectives")
        values = [values[key] for key in OBJECTIVE_NAMES]
    weights = dict(zip(OBJECTIVE_NAMES, map(float, values), strict=True))
    if not any(weights.values()) or not all(math.isfinite(v) and v >= 0 for v in weights.values()):
        raise ValueError("Objective weights must be finite and nonnegative with at least one positive weight")
    return weights


class ObjectiveStep:
    """Measure the five task gradients on one optimizer batch and the ensuing parameter displacement."""

    def __init__(self, model, terms):
        groups = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            parts = name.split(".")
            role = parts[0]
            if role == "encoders":
                role = "geometry" if parts[1] in {"physical", "g_reference", "g_residual"} else "appearance"
            elif role == "support":
                role = "metric_" + parts[1] if parts[1] in {"a", "g"} else "templates"
            elif role in {"interaction", "joint", "role"}:
                role = "shared_interaction"
            elif role.startswith("context_"):
                role = "context"
            groups.setdefault(role, []).append(param)
        self.sizes = {role: sum(p.numel() for p in params) for role, params in groups.items()}
        self.params = [p for params in groups.values() for p in params]
        self.before = torch.cat([p.detach().flatten() for p in self.params])
        gradients = []
        for name in OBJECTIVE_NAMES:
            # autograd.grad leaves optimizer .grad fields untouched. Unused
            # parameters contribute zeros in the common parameter coordinate system.
            derivatives = (torch.autograd.grad(terms[name], self.params, allow_unused=True, retain_graph=True)
                           if terms[name].requires_grad else [None] * len(self.params))
            gradients.append(torch.cat([(torch.zeros_like(p) if d is None else d).flatten()
                                        for p, d in zip(self.params, derivatives)]))
        self.gradients = torch.stack(gradients)

    @torch.no_grad()
    def report(self, weights):
        # AdamW's observed descent includes clipping, moment history and weight decay.
        # Its cosine with a task gradient is positive for local first-order descent.
        descent = self.before - torch.cat([p.detach().flatten() for p in self.params])
        vectors = torch.cat((self.gradients, descent[None]), dim=0)
        grams = {}
        for (role, _), part in zip(self.sizes.items(), vectors.split(list(self.sizes.values()), dim=1)):
            part = part.double()
            grams[role] = (part @ part.T).cpu().numpy()
        grams["all"] = sum(grams.values())
        reports = {}
        for role, gram in grams.items():
            norms = np.sqrt(np.diag(gram).clip(0))
            def cosine(i, j):
                denominator = norms[i] * norms[j]
                return float(np.clip(gram[i, j] / denominator, -1, 1)) if denominator > 0 else None
            reports[role] = dict(
                gradient_norm={name: float(norms[i]) for i, name in enumerate(OBJECTIVE_NAMES)},
                weighted_gradient_norm={name: float(norms[i] * weights[name]) for i, name in enumerate(OBJECTIVE_NAMES)},
                gradient_cosine={f"{left}/{right}": cosine(i, j) for i, left in enumerate(OBJECTIVE_NAMES)
                                 for j, right in enumerate(OBJECTIVE_NAMES) if j > i},
                update_norm=float(norms[-1]),
                descent_cosine={name: cosine(i, -1) for i, name in enumerate(OBJECTIVE_NAMES)})
        return reports


def fit_complementary(destination, seed, steps, seconds, resume=None, initialization=None, loss_weights=None):
    """Fit one declared normal-only candidate. Formal development evaluation is separate."""
    import resource
    import time

    if destination.exists() or steps < 0 or not math.isfinite(seconds) or seconds <= 0 or (resume and steps == 0):
        raise ValueError("Use a fresh destination, positive finite seconds, and positive steps for a resume")
    saved = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    weights = objective_weights(loss_weights)
    if initialization == "reference":  # Legacy spelling for partial appearance transfer.
        initialization = "appearance-transfer"
    if saved is not None:
        enrolled = saved.get("stage") == "enrolled" and saved.get("steps") == 0
        if (saved.get("kind") != "complementary-support" or saved.get("seed") != seed
                or saved.get("control", "full") != "full" or not (enrolled or "optimizer" in saved)):
            raise ValueError("Resume requires an enrolled or optimizer checkpoint from the same seed")
        previous_weights = objective_weights(saved.get("loss_weights"))
        if "optimizer" in saved and loss_weights is not None and weights != previous_weights:
            raise ValueError("Objective weights cannot change when resuming an optimizer")
        if loss_weights is None:
            weights = previous_weights
        saved_init = saved["initialization"]
        if saved_init == "reference":
            saved_init = "appearance-transfer"
        if initialization is not None and initialization != saved_init:
            raise ValueError("Initialization cannot change when resuming")
        initialization = saved_init
    initialization = initialization or "appearance-transfer"
    if initialization not in {"appearance-transfer", "independent"}:
        raise ValueError("Unknown initialization")

    p.seed_all(seed)
    start = time.perf_counter()
    fit, probe, _ = p.normal_populations()
    enrollment, statistics, optimizer_scans = normal_fit_groups(fit)
    populations = {k: [frame for frame, _ in rows] for k, rows in
                   (("enrollment", enrollment), ("scale", statistics), ("optimizer", optimizer_scans), ("probe", probe))}
    device = torch.device("cuda")
    host = p.FrozenHost()
    modes = saved["modes"] if saved is not None else 512
    if saved is None:
        bank_data = normal_measurements(enrollment, host, 1024)
        scale_data = normal_measurements(statistics, host, 1024)
        widths = bank_data[2]
        if scale_data[2] != widths:
            raise ValueError("Native interface changed between template and scale groups")
        if initialization == "appearance-transfer":
            if p.digest(APPEARANCE_SOURCE) != APPEARANCE_SOURCE_SHA:
                raise ValueError("Frozen appearance source checkpoint changed")
            model = load_model(APPEARANCE_SOURCE, init_seed=seed).to_complementary(modes=modes).to(device)
        else:
            model = ComplementaryATG(*widths, modes=modes).to(device)
        if widths != (model.native_width, model.classes):
            raise ValueError("Reference and frozen normal observations disagree on the native interface")
        enrollment_report = fit_normal_support(model, bank_data, scale_data, populations["enrollment"],
                                               populations["scale"], device)
        del bank_data, scale_data
    else:
        if saved["populations"] != populations or saved["inherited"] != (initialization == "appearance-transfer"):
            raise ValueError("Normal fit populations or initialization changed since the checkpoint")
        widths = (saved["native_width"], saved["classes"])
        model = ComplementaryATG(*widths, inherited=saved["inherited"], modes=modes).to(device)
        model.load_state_dict(saved["model"])
        model.support.weighted_event = saved.get("weighted_event", False)
        enrollment_report = saved["enrollment"]

    destination.mkdir(parents=True)
    metadata = dict(kind="complementary-support", native_width=widths[0], classes=widths[1], loss_weights=weights,
                    modes=modes, inherited=model.inherited, initialization=initialization,
                    weighted_event=model.support.weighted_event)
    def save(name, step, **extra):
        path = destination / name
        tmp = path.with_suffix(".tmp")
        try:
            torch.save(dict(**metadata, model=model.state_dict(), seed=seed, steps=step, **extra), tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    if saved is None:
        save("initial.pt", 0, stage="enrolled", populations=populations, enrollment=enrollment_report,
             torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device))
        if steps == 0:
            return
    fit_data, fit_labels, fit_widths = normal_measurements(optimizer_scans, host)
    probe_data, probe_labels, probe_widths = normal_measurements(probe, host)
    del host
    if fit_widths != widths or probe_widths != widths:
        raise ValueError("Native interface changed across normal groups")
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad),
                                  lr=0.00025, weight_decay=0.01)
    previous_steps = 0
    objective_steps = []
    if saved is not None:
        if "optimizer" in saved:
            optimizer.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["rng"]
        previous_steps = saved["steps"]
        objective_steps = saved.get("objective_steps", [])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved

    # Use the same randomly selected slots of every probe scan for intermediate diagnostics.
    probe_rows = np.concatenate([i * 4096 + np.sort(np.random.default_rng([SEED, frame, 2])
                                 .choice(4096, 64, replace=False)) for i, (frame, _) in enumerate(probe)])
    batch_size = 128

    @torch.no_grad()
    def diagnose(rows, detailed=False):
        model.eval()
        values = {k: [] for k in ("score", "available", "deficits", "aid", "gid")}
        for block in np.array_split(rows, math.ceil(len(rows) / batch_size)):
            out = model(normal_batch(probe_data, block, device))
            for key, column in values.items():
                column.append(out[key].detach().cpu().numpy())
        score, available, deficits, aid, gid = (np.concatenate(v) for v in values.values())
        positive = (deficits > 0) & available

        def summary(mask):
            scores = score[mask]
            return dict(points=len(scores), mean_score=float(scores.mean(dtype=np.float64)) if len(scores) else None,
                        zero_scores=int((scores == 0).sum()), available=available[mask].sum(0).tolist(),
                        positive_deficits=positive[mask].sum(0).tolist())

        result = summary(slice(None))
        result["occupied"] = [int(np.unique(ids).size) for ids in (aid, gid)]
        if detailed:
            labels = probe_labels[rows]
            mapped = labels >= 0
            native = probe_data["native"][rows, widths[0]:].argmax(1)
            result["strata"] = {name: summary(mask) for name, mask in (
                ("mapped", mapped), ("unmapped", ~mapped), ("native_correct", mapped & (native == labels)),
                ("native_wrong", mapped & (native != labels)))}
            result["mapped_classes"] = {k: summary(labels == k) for k in range(widths[1])}
            result["marginal_modes"] = {}
            for j, (name, ids) in enumerate((("appearance", aid), ("geometry", gid))):
                result["marginal_modes"][name] = {
                    key: np.bincount(ids[mask], minlength=modes).tolist() for key, mask in
                    (("selected", slice(None)), ("available", available[:, j]), ("positive_deficits", positive[:, j]))}
                scan_mode = (rows // 4096) * modes + ids
                result["marginal_modes"][name]["distinct_scans"] = np.bincount(
                    np.unique(scan_mode) % modes, minlength=modes).tolist()
            result["scans"] = int(np.unique(rows // 4096).size)
        return result

    before = {n: v.detach().cpu().clone() for n, v in model.named_parameters() if v.requires_grad}
    def role(name):
        return ".".join(name.split(".")[:2])
    gradients = {role(n): 0. for n in before}
    history = [dict(step=previous_steps, optimizer_seconds=0., probe=diagnose(probe_rows, detailed=True))]
    prep = time.perf_counter() - start
    elapsed = last_report = 0.
    for local_step in range(1, steps + 1):
        step = previous_steps + local_step
        begin = time.perf_counter()
        model.train()
        rows = rng.integers(len(fit_labels), size=batch_size)
        for group in optimizer.param_groups:
            group["lr"] = 0.00025 * min(step / 128, 1.)
        optimizer.zero_grad(set_to_none=True)
        output = model(normal_batch(fit_data, rows, device))
        terms = model.support.objective(output, torch.from_numpy(fit_labels[rows]).to(device), weights=weights)
        # Geometrically spaced diagnostics reuse this exact training batch and graph.
        # Charge their extra backwards to wall time outside the optimizer-time budget.
        measurement = None
        diagnostic_seconds = 0.
        if step in (1, 8, 32, 128, 512, 2048, 8192, 32768, 65536) or local_step in (1, steps):
            torch.cuda.synchronize()
            diagnostic_start = time.perf_counter()
            measurement = ObjectiveStep(model, terms)
            torch.cuda.synchronize()
            diagnostic_seconds = time.perf_counter() - diagnostic_start
        terms["loss"].backward()
        preclip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        if local_step in (1, 8, 32, 128) or local_step % 512 == 0:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    key = role(name)
                    gradients[key] = max(gradients[key], param.grad.detach().norm().item())
        optimizer.step()
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - begin - diagnostic_seconds
        if measurement is not None:
            diagnostic_start = time.perf_counter()
            entry = dict(step=step, points=len(rows), objectives={k: v.detach().item() for k, v in terms.items()},
                         preclip_norm=preclip_norm.item(), clip_limit=5., groups=measurement.report(weights))
            entry["measurement_seconds"] = diagnostic_seconds + time.perf_counter() - diagnostic_start
            objective_steps.append(entry)
            del measurement
        if local_step == 1 or elapsed - last_report >= 60 or elapsed >= seconds or local_step == steps:
            diagnostic = diagnose(probe_rows, detailed=(elapsed >= seconds or local_step == steps))
            history.append(dict(step=step, optimizer_seconds=elapsed, probe=diagnostic,
                                objectives={k: float(v.detach()) for k, v in terms.items()}))
            print(f"Complementary support update {step}, optimizer {elapsed:.1f}s, "
                  f"normal probe score {diagnostic['mean_score']:.4f}", flush=True)
            save("training.pt", step, optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                 torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device),
                 enrollment=enrollment_report, populations=populations, objective_steps=objective_steps)
            last_report = elapsed
        if elapsed >= seconds:
            break
    final = diagnose(np.arange(len(probe_labels)), detailed=True)
    changes = dict.fromkeys(gradients, 0.)
    for name, param in model.named_parameters():
        if param.requires_grad:
            changes[role(name)] += float((param.detach().cpu() - before[name]).square().sum())
    save("model.pt", step)
    p.write_json(destination / "fit.json", dict(seed=seed, steps=local_step, cumulative_steps=step,
        loss_weights=weights, objective_steps=objective_steps,
        initialization=initialization, enrollment=enrollment_report, scans=populations, batch=batch_size,
        template_points=len(enrollment)*1024, scale_points=len(statistics)*1024, optimizer_points=len(fit_labels),
        probe_points=len(probe_labels), mapped_fit=int((fit_labels >= 0).sum()),
        mapped_probe=int((probe_labels >= 0).sum()), examples=local_step*batch_size,
        equivalent_passes=local_step*batch_size/len(fit_labels), resume=str(resume) if resume else None,
        parameters=sum(v.numel() for v in model.parameters() if v.requires_grad), gradients=gradients,
        updates={k: math.sqrt(v) for k, v in changes.items()}, curve=history, final=final,
        prep_seconds=prep, optimizer_seconds=elapsed, wall_seconds=time.perf_counter()-start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


@torch.no_grad()
def unified_prior(model, reference, host, enrollment, seed):
    """Estimate the range-conditioned frequency of a uniformly drawn top-four identity."""
    counts = torch.full_like(model.reference_prior, .5, dtype=torch.float64)
    for frame, record in enrollment:
        raw = p.read_normal_record(record)
        full = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rng = np.random.default_rng([seed, frame, 31])
        center = full.xyz[rng.choice(p.normal_queries(frame, raw))]
        center = center @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
        obs, _, inside = unified_crop(raw, full, center)
        rows = np.flatnonzero(inside)
        inputs = native_measurements(obs, np.arange(len(obs.ids)))
        sample, enc = reference.encode_measurements(obs, inputs)
        _, ids = reference.joint_memory(reference.joint_features(enc["appearance"], enc["geometry"]))
        ids = ids[rows]
        bins = model.reference_range_bin(sample["xyzi"][rows, :3].norm(dim=1))
        indices = (bins[:, None] * counts.shape[1] + ids).flatten().cpu()
        counts += torch.bincount(indices, minlength=counts.numel()).reshape_as(counts).to(counts) / 4
    model.reference_prior.copy_(counts / counts.sum(1, keepdim=True))


@torch.no_grad()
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
        patches = MetricNeighborhoods(obs)
        normals, valid = [], []
        for rows in np.array_split(np.arange(len(obs.ids)), math.ceil(len(obs.ids) / 256)):
            physical = patches.measurements(rows)["physical"][:, 0].cpu().numpy()
            plane, keep = verification_surface(physical)
            normals.append(plane)
            valid.append(keep)
        rotation, translation = raw["pose"][:3, :3], raw["pose"][:3, 3]
        parts.append(dict(world=obs.xyz @ rotation.T + translation, normal_world=np.concatenate(normals) @ rotation.T,
                          surface_valid=np.concatenate(valid) & inside, frame=np.full(len(obs.ids), frame)))
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    matches = verification_repeats(data, np.concatenate([crop[1] for crop in crops]))
    first, second = len(crops[0][0].ids), len(crops[1][0].ids)
    matches = matches[(matches[:, 0] < first) & (matches[:, 1] >= first) & (matches[:, 1] < first+second)]
    left, right = matches.T
    right = right - first
    eligible = crops[0][2][left] & crops[1][2][right]
    return left[eligible], right[eligible]


def unified_metric_drift(current, fixed, rows, widths):
    """RMS change of each deployed distance in units of its inherited normal interquartile width."""
    names = ("appearance_radius", "geometry_distance", "joint_distance")
    differences = torch.stack([(current[k][rows] - fixed[k][rows]) / w for k, w in zip(names, widths)])
    return differences.square().mean(1).sqrt()


def fit_unified(destination, seed, steps, seconds, checkpoint=None):
    """Fit one stage with fixed reference identities on real normal observations from the optimizer split."""
    import time

    if destination.exists() or steps < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a fresh destination, nonnegative steps and positive finite seconds")
    if p.digest(APPEARANCE_SOURCE) != APPEARANCE_SOURCE_SHA:
        raise ValueError("Function-preserving initialization requires the exact connected Native R3 source")
    reference = load_model(APPEARANCE_SOURCE).eval().requires_grad_(False)
    model = FunctionPreservingATG.from_reference(reference, seed=seed).eval()
    device = reference.input_mean.device
    completed = 0
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved.get("kind") != "function-preserving-atg" or saved.get("source_sha256") != APPEARANCE_SOURCE_SHA
                or saved.get("seed") != seed or steps == 0):
            raise ValueError("Resume requires a function-preserving checkpoint from this source and seed")
        model.load_state_dict(saved["model"], strict=True)
        completed = int(saved["steps"])
    destination.mkdir(parents=True)

    def save(name, updates):
        temp = destination / (name + ".tmp")
        try:
            torch.save(dict(kind="function-preserving-atg", native_width=model.native_width, classes=model.classes,
                            width=model.width, model=model.state_dict(), seed=seed, steps=updates,
                            source_sha256=APPEARANCE_SOURCE_SHA, region_pooling="connected"), temp)
            temp.replace(destination / name)
        finally:
            temp.unlink(missing_ok=True)

    if steps == 0:
        save("initial.pt", 0)
        return
    host = p.FrozenHost()
    enrollment, _, fit = normal_fit_groups(p.normal_populations()[0])
    if completed == 0:
        unified_prior(model, reference, host, enrollment, seed)
    fit = dict(fit)
    starts = sorted(i for i in fit if i+1 in fit and i+2 in fit)
    if not starts:
        raise ValueError("No consecutive optimizer-frame triple for normal surface supervision")
    widths = (reference.score_quantiles[1:, 2] - reference.score_quantiles[1:, 0]).detach()
    if not torch.all(widths > 0):
        raise ValueError("Invalid source distance widths")
    # Only the active three scans and their current crop are retained. The host is frozen.
    parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.SGD(parameters.values(), lr=1.e-3)
    initial = {k: v.detach().cpu().clone() for k, v in parameters.items()}
    tasks = ("reference", "physical", "appearance", "repeat")
    counts = {k: dict(proposals=0, accepted=0, observations=0, loss_sum=0.) for k in tasks}
    group_gradients, seen, last_window = {}, set(), None
    peak_drift = torch.zeros_like(widths)
    ordered_changes, membership_changes, checked = 0, 0, 0
    largest_score_shift = 0.
    optimizer_seconds = 0.
    started = time.perf_counter()
    for step in range(completed, completed+steps):
        window = step // len(tasks)
        # One measured crop shared across four objectives. A checkpoint resumes at the same crop.
        if last_window != window:
            rng = np.random.default_rng([seed, window])
            first = int(rng.choice(starts))
            frames = (first, first+1, first+2)
            seen.update(frames)
            records = []
            with torch.no_grad():
                for frame in frames:
                    raw = p.read_normal_record(fit[frame])
                    records.append((raw, p.adapted_observations(host, raw["xyzi"], raw["slots"])))
                raw, full = records[0]
                center = full.xyz[rng.choice(p.normal_queries(first, raw))]
                center = center @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
                crops = [unified_crop(raw, full, center) for raw, full in records]
                left, right = unified_correspondences(frames, crops, records)
                obs, fine, inside = crops[0]
                rows = np.flatnonzero(inside)
                rows = np.sort(rng.choice(rows, size=min(128, len(rows)), replace=False))
                if len(rows) < 2:
                    raise ValueError("Normal crop lacks two eligible interior observations")
                fixed = {}
                fixed_score = reference.predict(obs, evidence=fixed)["score"]
                repeat_target = reference.predict(crops[1][0])["score"][right] if len(left) else None
                physical = MetricNeighborhoods(obs).measurements(rows)["physical"]
                measured = physical_targets({"physical": physical}, {"physical": physical.roll(1, 0)})
                labels = torch.as_tensor(fine[rows], device=device)
                del records, raw, full, crops
            last_window = window
        torch.cuda.synchronize(device)
        before_update = time.perf_counter()
        evidence = {}
        prediction = model.predict(obs, evidence=evidence)
        with torch.no_grad():
            drift_before = unified_metric_drift(evidence, fixed, rows, widths)
        task = tasks[step % len(tasks)]
        if task == "reference":
            # Last column of each of the two surroundings blocks counts occupied neighboring cells.
            context = evidence["reference_context"][rows]
            available = (context[:, model.classes] > 0) | (context[:, -1] > 0)
            logits = model.context_logits(context, evidence["physical"][rows], evidence["range"][rows])
            terms = -logits.log_softmax(1).gather(1, fixed["reference_ids"][rows]).mean(1)[available]
        elif task == "physical":
            geom = evidence["geometry"][rows]
            d2 = (geom - geom.roll(1, 0)).square().sum(1)
            valid = measured.isfinite()
            terms = F.smooth_l1_loss(d2[valid], measured[valid], reduction="none")
        elif task == "appearance":
            mapped = labels >= 0
            a = F.normalize(evidence["appearance"][rows][mapped], dim=1)
            same = labels[mapped, None] == labels[mapped][None, :]
            eye = torch.eye(len(a), device=device, dtype=torch.bool)
            same = same & ~eye
            valid = same.any(1) & (~same & ~eye).any(1)
            logits = (a @ a.T) / .2
            terms = (logits.masked_fill(eye, -torch.inf)[valid].logsumexp(1)
                     - logits.masked_fill(~same, -torch.inf)[valid].logsumexp(1))
        else:
            # Distinct registered observations. The partner's fixed source score anchors its scale and level.
            terms = (F.smooth_l1_loss(prediction["score"][left], repeat_target, reduction="none")
                     if repeat_target is not None else prediction["score"].new_empty(0))
        report = counts[task]
        if terms.numel():
            loss = terms.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters.values(), 5., error_if_nonfinite=True)
            changed = {k: v.detach().clone() for k, v in parameters.items() if v.grad is not None}
            for name in changed:
                group = name.split(".")[0]
                norm = float(parameters[name].grad.detach().norm())
                group_gradients[group] = max(group_gradients.get(group, 0.), norm)
            optimizer.step()
            with torch.no_grad():
                proposed = {}
                proposed_score = model.predict(obs, evidence=proposed)["score"]
                drift = unified_metric_drift(proposed, fixed, rows, widths)
                # On this observed crop, respect 0.1 source IQR per role. When the current state
                # already exceeds that budget on a new crop, an update may not increase that error.
                accepted = bool(torch.isfinite(proposed_score).all() & torch.isfinite(drift).all()
                                & (drift <= drift_before.clamp_min(.1)).all())
                if not accepted:
                    for name, old in changed.items():
                        parameters[name].copy_(old)
                peak_drift = torch.maximum(peak_drift, drift if accepted else drift_before)
                retained = (proposed if accepted else evidence)["reference_ids"][rows]
                original = fixed["reference_ids"][rows]
                ordered_changes += int((retained != original).any(1).sum())
                membership_changes += int((retained.sort(1).values != original.sort(1).values).any(1).sum())
                checked += len(rows)
                score = proposed_score if accepted else prediction["score"]
                largest_score_shift = max(largest_score_shift, float((score[rows] - fixed_score[rows]).abs().max()))
            report["accepted"] += int(accepted)
            report["proposals"] += 1
            report["observations"] += len(terms)
            report["loss_sum"] += float(loss.detach())
        torch.cuda.synchronize(device)
        optimizer_seconds += time.perf_counter() - before_update
        if optimizer_seconds >= seconds:
            break
    updates = {}
    for name, value in parameters.items():
        group = name.split(".")[0]
        updates[group] = updates.get(group, 0.) + (value.detach().cpu()-initial[name]).double().square().sum().item()
    save("model.pt", step+1)
    p.write_json(destination / "fit.json", dict(seed=seed, steps=step+1, starting_step=completed,
                 source_sha256=APPEARANCE_SOURCE_SHA, tasks=counts, enrollment=[i for i, _ in enrollment],
                 optimizer_frames=sorted(seen), source_distance_rms_budget_iqr=.1,
                 reference_checks=checked, ordered_identity_changes=ordered_changes,
                 top_four_membership_changes=membership_changes, largest_observed_normal_score_shift=largest_score_shift,
                 observed_peak_rms_iqr=peak_drift.tolist(), maximum_clipped_parameter_grad=group_gradients,
                 group_update_l2={k: math.sqrt(v) for k, v in updates.items()},
                 crop_returns=2048, inner_returns=1024, primary_queries=128,
                 optimizer="SGD", learning_rate=.001, gradient_clip=5., optimizer_seconds=optimizer_seconds,
                 seconds=time.perf_counter()-started))


class VerificationSampler:
    """Balance normal query classes and frames. Pair geometry within a scan and range stratum."""
    def __init__(self, data, labels, repeats):
        frames = np.asarray(data["frame"]).reshape(-1)
        distances = np.asarray(data["range"]).reshape(-1)
        self.labels = labels
        self.repeats = repeats
        self.groups = []
        self.strata = np.empty(len(labels), dtype=np.int32)
        self.neighbors = []
        for frame in np.unique(frames):
            rows = np.flatnonzero(frames == frame)
            order = rows[np.argsort(distances[rows], kind="stable")]
            for block in np.array_split(order, min(8, len(order) // 2 or 1)):
                self.strata[block] = len(self.neighbors)
                self.neighbors.append(block)
        classes = np.unique(labels)
        # Left queries have proposal 1 / (K F_y n_yf). Correct back to a uniform
        # normal return conditional on observing a genuine neighborhood. The
        # exact population denominator avoids self-normalization within a minibatch.
        observed = data["context_valid"].any(axis=1)
        self.context_available = int(observed.sum())
        self.context_importance = np.zeros(len(labels), dtype=np.float32)
        for label in classes:
            rows = np.flatnonzero(labels == label)
            frame_groups = [rows[frames[rows] == frame] for frame in np.unique(frames[rows])]
            self.groups.append(frame_groups)
            if self.context_available:
                for group in frame_groups:
                    weight = len(classes)*len(frame_groups)*len(group)/self.context_available
                    self.context_importance[group[observed[group]]] = weight
        if any(len(block) < 2 for block in self.neighbors):
            raise ValueError("A physical observation stratum needs two distinct normal queries")

    def draw(self, rng):
        # Each batch has 128 actual observations. Repeat pairs and physical pairs use disjoint
        # roles, although a sampled observation can recur. Both repeat directions are eligible.
        n = 32 if len(self.repeats) else 64
        left = np.empty(n, dtype=np.int64)
        for i, index in enumerate(rng.integers(len(self.groups), size=n)):
            group = self.groups[index]
            scene = group[rng.integers(len(group))]
            left[i] = scene[rng.integers(len(scene))]
        right = np.empty(n, dtype=np.int64)
        for i, row in enumerate(left):
            block = self.neighbors[self.strata[row]]
            choice = block[rng.integers(len(block))]
            while choice == row:
                choice = block[rng.integers(len(block))]
            right[i] = choice
        if not len(self.repeats):
            return np.concatenate((left, right)), n
        pair = self.repeats[rng.integers(len(self.repeats), size=n)]
        reverse = rng.integers(2, size=n).astype(bool)
        return np.concatenate((left, right, np.where(reverse, pair[:, 1], pair[:, 0]),
                               np.where(reverse, pair[:, 0], pair[:, 1]))), n


def verification_class_loss(score, labels, valid, epsilon=1.e-4):
    """Bernoulli log loss of absolute normal support, with one true class per mapped query."""
    valid_rows = (labels >= 0) & valid[labels.clamp_min(0)]
    values = score[valid_rows][:, valid]
    if values.numel() == 0:
        return None
    matches = labels[valid_rows, None] == torch.where(valid)[0][None, :]
    positive = values[matches]
    log_q = math.log1p(-epsilon) - values
    negative = -torch.log(-torch.expm1(log_q[~matches]))
    if not negative.numel():
        return None
    # Use the same uniform per-class BCE as the mathematical verification objective.
    bce = ((positive - math.log1p(-epsilon)).sum() + negative.sum()) / values.numel()
    return bce, positive, negative


def fit_verification(destination, seed, seconds, steps):
    """One normal-only fit. Optimizer seconds cover all four stages; fixed probes never select weights."""
    import resource
    import time

    if destination.exists() or steps < 4 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Choose a fresh destination, positive finite seconds, and at least four updates")
    start = time.perf_counter()
    device = torch.device("cuda")
    p.seed_all(seed)
    fit, probe, _ = p.normal_populations()
    enrollment, scales, optimizer_frames = normal_fit_groups(fit)
    host = p.FrozenHost()
    bank, bank_y, widths = verification_measurements(enrollment, host, 1024)
    scale, scale_y, scale_widths = verification_measurements(scales, host, 1024)
    data, labels, fit_widths = verification_measurements(optimizer_frames, host, 4096)
    probe_data, probe_y, probe_widths = verification_measurements(probe, host, 4096)
    del host
    if not widths == scale_widths == fit_widths == probe_widths:
        raise ValueError("Normal groups have inconsistent native interfaces")
    destination.mkdir(parents=True)
    model = NormalVerification(*widths, modes=128, width=32).to(device)
    native_report = model.fit_native(bank)
    # Evaluation mode keeps bank/query computations deterministic while gradients remain active.
    model.eval()
    repeats = verification_repeats(data, labels)
    sampler = VerificationSampler(data, labels, repeats)
    rng = np.random.default_rng(seed)
    panel_rng = np.random.default_rng([seed, 31])
    panel = [sampler.draw(panel_rng) for _ in range(32)]
    group_frames = {name: [frame for frame, _ in records] for name, records in
                    (("enrollment", enrollment), ("scale", scales), ("optimizer", optimizer_frames), ("probe", probe))}
    metadata = dict(kind="normal-verification", native_width=widths[0], classes=widths[1],
                    modes=128, width=32, seed=seed)
    stage_reports, constraints, reports = [], {}, {"native_fit": native_report}
    geometry_names = set()
    fixed_targets = None
    epsilon = 1.e-4
    quantile = 0.99
    step = 0

    def save(name, completed_stage):
        tmp = destination / (name + ".tmp")
        try:
            torch.save(dict(**metadata, model=model.state_dict(), steps=step, completed_stage=completed_stage), tmp)
            tmp.replace(destination / name)
        finally:
            tmp.unlink(missing_ok=True)

    def snapshot():
        return {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def restore(values):
        for name, weight in model.named_parameters():
            if name in values:
                weight.copy_(values[name])

    def batch_terms(rows, n, stage, frozen_bank=None):
        batch = normal_batch(data, rows, device)
        y = torch.as_tensor(labels[rows], device=device)
        out = None
        if stage != "physical":
            out = (model(batch, typed=stage != "relations") if frozen_bank is None else
                   model._forward(batch, frozen_bank, typed=stage != "relations"))
        geometry = model.geometry(batch) if out is None else out["geometry"]
        left = {k: v[:n] for k, v in batch.items()}
        right = {k: v[n:2*n] for k, v in batch.items()}
        target = physical_targets(left, right).detach()
        mask = torch.isfinite(target)
        distance = (geometry[:n] - geometry[n:2*n]).square().sum(1)
        risks = {}
        if mask.any():
            risks["physical"] = (distance[mask] - target[mask]).square()
        repeated = len(rows) > 2*n
        if repeated:
            risks["repeat"] = (geometry[2*n:3*n] - geometry[3*n:]).square().sum(1)
        if out is not None:
            identities = torch.as_tensor(fixed_targets[rows], device=device, dtype=torch.long)
            if sampler.context_available:
                weights = torch.as_tensor(sampler.context_importance[rows[:n]], device=device)
                risks["context"] = weights * F.cross_entropy(out["context_logits"][:n], identities[:n],
                                                             reduction="none")
            if repeated:
                partner = torch.cat((identities[3*n:], identities[2*n:3*n]))
                center = out["center"][2*n:]
                risks["relation"] = F.cross_entropy(-center, partner, reduction="none")
                untyped = y[2*n:] < 0
                if untyped.any():
                    risks["untyped"] = center.gather(1, partner[:, None]).squeeze(1)[untyped]
        if stage in ("physical", "relations"):
            return risks, None
        full = verification_class_loss(out["class_score"], y, out["class_valid"], epsilon)
        appearance = verification_class_loss(out["class_a"], y, out["class_valid"], epsilon)
        if full is None or appearance is None:
            return risks, None
        risks["negative"] = full[2]
        return risks, (full[0]+appearance[0], full[1])

    @torch.no_grad()
    def measure(physical_only=False):
        # All before/after comparisons use the same optimizer-only observations and frozen targets.
        sums, counts, positives, verification_sum = {}, {}, [], 0.
        score_bank = None if physical_only else model._bank()
        for rows, n in panel:
            risks, verification = batch_terms(rows, n, "physical" if physical_only else "verify", score_bank)
            for name, values in risks.items():
                sums[name] = sums.get(name, 0.) + values.double().sum().item()
                counts[name] = counts.get(name, 0) + values.numel()
            if verification is not None:
                bce, pos = verification
                verification_sum += bce.item()*len(pos)
                positives.extend(pos.cpu().tolist())
        result = {k: sums[k]/counts[k] for k in sums}
        if physical_only:
            return result, counts
        if not positives:
            raise ValueError("No covered mapped positive/negative normal classes in fixed risk panel")
        positive = np.asarray(positives)
        cutoff = float(np.quantile(positive, quantile, method="inverted_cdf"))
        result.update(verify_bce=verification_sum/len(positive), positive_energy=float(positive.mean()),
                      q99=cutoff, cvar=float(cutoff+np.maximum(positive-cutoff, 0.).mean()/(1-quantile)))
        counts["mapped_positive"] = len(positive)
        return result, counts

    @torch.no_grad()
    def stratified_probe():
        # Unrestricted and same-class explanations can use different joint and marginal identities.
        columns = {}
        score_bank = model._bank()
        for rows in np.array_split(np.arange(len(probe_y)), math.ceil(len(probe_y)/128)):
            batch = normal_batch(probe_data, rows, device)
            out = model._forward(batch, score_bank, typed=True)
            ac, gc = out["winner_a_class"], out["winner_g_class"]
            both = (ac >= 0) & (gc >= 0)
            cross = both & (ac != gc)
            prior = model.prior[torch.bucketize(batch["range"], model.range_cuts), :len(model.reference_label)]
            target = model.targets(batch)[:,None]
            p0 = prior.gather(1,target).squeeze(1)
            pc = out["context_logits"].softmax(1).gather(1,target).squeeze(1)
            available = batch["context_valid"].any(1)
            mixture = torch.where(available,(1-model.gamma)*p0+model.gamma*pc,p0)
            values = dict(score=out["score"], class_gap=out["class_score"].min(1).values-out["score"],
                          joint_excess=out["joint"]-out["a"]-out["g"], both=both, cross=cross,
                          shared=cross & model.geometry_class[out["winner_g"], ac.clamp_min(0)],
                          untyped_a=ac<0, untyped_g=gc<0, untyped_joint=out["winner_joint_class"]<0,
                          context_available=available, prior_nll=-p0.log(), mixture_nll=-mixture.log())
            for k,v in values.items():
                columns.setdefault(k,[]).append(v.cpu().numpy())
        columns = {k:np.concatenate(parts) for k,parts in columns.items()}
        def summarize(mask):
            selected = {k:v[mask] for k,v in columns.items()}
            result = dict(points=int(mask.sum()))
            for key in ("score","class_gap","joint_excess"):
                values = selected[key]
                result[key] = dict(mean=float(values.mean(dtype=np.float64)),
                                   quantiles=np.quantile(values,(0,.5,.9,.99,1)).tolist())
            result["zero_scores"] = int((selected["score"]==0).sum())
            for key in ("both","cross","shared","untyped_a","untyped_g","untyped_joint","context_available"):
                result[key] = int(selected[key].sum())
            result["cross_class_fraction_of_both_typed"] = (result["cross"]/result["both"] if result["both"] else None)
            result["shared_geometry_fraction_of_cross"] = (result["shared"]/result["cross"] if result["cross"] else None)
            result["prior_nll"] = float(selected["prior_nll"].mean(dtype=np.float64))
            result["mixture_nll"] = float(selected["mixture_nll"].mean(dtype=np.float64))
            return result
        return {name:summarize(mask) for name,mask in (("all",np.ones(len(probe_y),dtype=bool)),
                    ("mapped",probe_y>=0),("unmapped",probe_y<0)) if mask.any()}

    @torch.no_grad()
    def feasible_segment(origin, previous, objective, allow_gate):
        endpoint = snapshot()
        result = dict(start=previous, start_fusion=float(torch.sigmoid(origin["fusion_logit"])),
                      endpoint_fusion=model.lambda_value().detach().item())
        best_values, best, retained, direction = origin, previous, 0., "origin"
        for power in (0, 1, 3, 5, 8):
            fraction = 2.**(-power)
            if power:
                restore({k: torch.lerp(origin[k],endpoint[k],fraction) for k in origin})
            candidate, _ = measure()
            if power == 0:
                result["unrestricted"] = candidate
            if all(candidate[k] <= bound+1.e-7*max(1.,abs(bound)) for k,bound in constraints.items()) and (
                    candidate[objective] < best[objective]):
                best_values, best, retained, direction = snapshot(), candidate, fraction, "joint"
                break
        restore(best_values)
        if direction == "origin" and allow_gate:
            # For a fixed representation, only fusion changes. All prelearning risks are
            # invariant, and typed BCE is convex in lambda. Use direct bounded minimization
            # on normal typed energies with the exact epsilon, including its finite derivative.
            score_bank = model._bank()
            sources, flags = [], []
            for rows,n in panel:
                out = model._forward(normal_batch(data,rows,device),score_bank,typed=True)
                valid = out["class_valid"]
                labels_block = torch.as_tensor(labels[rows],device=device)
                keep = (labels_block>=0) & valid[labels_block.clamp_min(0)]
                if not keep.any():
                    continue
                u = out["class_u"][keep][:,valid]
                j = out["class_joint"][keep][:,valid]
                sources.append(torch.stack((u,j-u)).double())
                flags.append(labels_block[keep,None] == torch.where(valid)[0][None,:])
            u, delta = torch.cat(sources,1).unbind()
            match = torch.cat(flags)
            def slope(lam):
                logq = math.log1p(-epsilon)-u-lam*delta
                negative_slope = -logq.exp()/(-torch.expm1(logq))
                return float((delta*torch.where(match,1.,negative_slope)).mean())
            lo, hi = 1.e-5, 1.-1.e-5
            for _ in range(24):
                mid = (lo+hi)/2
                if slope(mid)>0:
                    hi=mid
                else:
                    lo=mid
            lam = (lo+hi)/2
            model.fusion_logit.fill_(math.log(lam/(1-lam)))
            candidate,_ = measure()
            if candidate[objective] < previous[objective] and all(
                    candidate[k] <= bound+1.e-7*max(1.,abs(bound)) for k,bound in constraints.items()):
                best, direction = candidate, "fusion"
            else:
                restore(origin)
        result.update(accepted=best, step_fraction=retained, direction=direction,
                      retained_fusion=model.lambda_value().detach().item())
        return result

    fractions = (.15, .15, .5, .2)
    # Allocate the step ceiling too, preserving one step per stage for an execution smoke.
    boundaries = np.rint(np.cumsum(fractions)*(steps-4)).astype(int) + np.arange(1, 5)
    stage_steps = np.diff(np.r_[0, boundaries])
    stages = ("physical", "relations", "verify", "tail")
    threshold = None
    for index, stage in enumerate(stages):
        if stage == "relations":
            model.freeze_geometry()
            reports["enrollment"] = model.enroll(bank, bank_y, scale, scale_y, device)
            # The teacher is the enrolled snapshot. Later query/metric updates cannot move identities.
            with torch.no_grad():
                fixed_targets = np.empty(len(labels), dtype=np.int64)
                for rows in np.array_split(np.arange(len(labels)), math.ceil(len(labels)/256)):
                    fixed_targets[rows] = model.targets(normal_batch(data, rows, device)).cpu().numpy()
            del bank, bank_y
        if stage == "verify":
            reports["context_calibration"] = model.fit_gamma(scale, device)
            # Gamma and the independent conditional it calibrates remain paired.
            model.context.requires_grad_(False)
            reports["context_calibration"]["predictor_frozen_after_calibration"] = True
            del scale, scale_y
            risks, counts = measure()
            constraints = {k:risks[k] for k in ("physical","repeat","relation","context","untyped") if k in risks}
            reports["prelearned_constraints"] = dict(risks=constraints.copy(), observations=counts)
        if stage == "tail":
            risks, counts = measure()
            cutoff, cvar = risks["q99"], risks["cvar"]
            constraints["negative"] = risks["negative"]
            threshold = nn.Parameter(torch.as_tensor(cutoff, dtype=torch.float32, device=device))
            reports["tail_reference"] = dict(negative=risks["negative"], points=counts["negative"],
                                             threshold=cutoff, cvar=cvar)
        initial = snapshot()
        initial_panel, _ = measure(physical_only=stage=="physical")
        segment_origin, segment_start = initial, initial_panel
        segments = []
        monitored = "verify_bce" if stage == "verify" else "cvar"
        initial_fusion = model.lambda_value().detach().item()
        trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
        if stage == "tail":
            trainable.append(threshold)
        optimizer = torch.optim.AdamW(trainable, lr=0.00025, weight_decay=0.0)
        multipliers = dict.fromkeys(constraints, 1.)
        elapsed, last_report, updates = 0., 0., 0
        selection_seconds, last_selection_seconds = 0., 0.
        sums, counts, means = {}, {}, {}
        for _ in range(int(stage_steps[index])):
            tick = time.perf_counter()
            rows, n = sampler.draw(rng)
            risks, verification = batch_terms(rows, n, stage)
            means = {key: v.mean() for key, v in risks.items()}
            if stage == "physical":
                loss = sum(v for k,v in means.items() if k in ("physical","repeat"))
            elif stage == "relations":
                loss = sum(v for k,v in means.items() if k in ("relation","context","untyped"))
            elif verification is not None:
                loss = verification[0] if stage == "verify" else threshold + F.relu(
                    verification[1]-threshold).mean()/(1-quantile)
            else:
                loss = torch.zeros((), device=device)
            residuals = {}
            for key, bound in constraints.items():
                if key in means:
                    # Nondimensional violations make the dual step comparable across measured risks.
                    residual = (means[key]-bound)/max(bound, 1.e-6)
                    loss = loss + multipliers[key]*residual
                    residuals[key] = residual.detach()
            if not isinstance(loss, torch.Tensor) or not loss.requires_grad:
                raise ValueError(f"No valid normal supervision for stage {stage}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if stage == "physical":
                geometry_names.update(k for k,v in model.named_parameters() if v.grad is not None)
            if stage == "relations":
                for name, weight in model.named_parameters():
                    if name in geometry_names:
                        weight.grad = None
            torch.nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=True)
            optimizer.step()
            numbers = {k:v.detach().item() for k,v in means.items()}
            for key, residual in residuals.items():
                multipliers[key] = max(0., multipliers[key] + .01*residual.item())
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-tick
            updates += 1
            step += 1
            for key,value in risks.items():
                sums[key] = sums.get(key,0.) + numbers[key]*value.numel()
                counts[key] = counts.get(key,0) + value.numel()
            if updates == 1 or elapsed-last_report>=60:
                print(f"Normal verification {stage}: {updates} updates, {elapsed:.1f} optimizer seconds", flush=True)
                last_report = elapsed
            budget = seconds*fractions[index]
            # Charge feasible line search and the constrained normal fusion solve to this
            # stage; leave time for one more measured feasibility check at its endpoint.
            ending = updates==stage_steps[index] or elapsed+last_selection_seconds>=budget
            progress = max(elapsed/budget, updates/stage_steps[index])
            if constraints and (progress >= (len(segments)+1)/6 or ending):
                selection_start = time.perf_counter()
                segment = feasible_segment(segment_origin, segment_start, monitored, stage=="verify")
                segments.append(segment)
                segment_origin, segment_start = snapshot(), segment["accepted"]
                if segment["direction"] != "joint" or segment["step_fraction"] < 1.:
                    # Adam moments and the CVaR threshold belong to the unretracted endpoint.
                    optimizer.state.clear()
                    if threshold is not None:
                        with torch.no_grad():
                            threshold.fill_(segment_start["q99"])
                torch.cuda.synchronize()
                last_selection_seconds = time.perf_counter()-selection_start
                elapsed += last_selection_seconds
                selection_seconds += last_selection_seconds
            if ending or elapsed >= budget:
                break
        report = dict(stage=stage, steps=updates, examples=128*updates, optimizer_seconds=elapsed,
                      train_risks={k:sums[k]/counts[k] for k in sums}, observations=counts,
                      adam_seconds=elapsed-selection_seconds, feasibility_seconds=selection_seconds)
        endpoint_risks, _ = measure(physical_only=stage=="physical")
        report.update(start_panel=initial_panel, endpoint_risks=endpoint_risks,
                      initial_fusion=initial_fusion, final_fusion=model.lambda_value().detach().item())
        if constraints:
            report.update(segments=segments, objective=monitored,
                          deviations={k:endpoint_risks[k]-bound for k,bound in constraints.items()},
                          dual_weights=multipliers)
        changes = {}
        for name, value in model.named_parameters():
            if name in initial:
                role = name.split(".")[0]
                changes[role] = changes.get(role,0.) + (value.detach()-initial[name]).square().sum().item()
        report["updates_l2"] = {k:math.sqrt(v) for k,v in changes.items()}
        stage_reports.append(report)
        if stage != "physical":
            save("partial.pt", stage)
        print(f"Completed {stage}: {updates} updates in {elapsed:.2f} optimizer seconds", flush=True)
    final_risks, final_counts = measure()
    report = dict(**reports, seed=seed, steps=step, batch=128, examples=128*step, stages=stage_reports,
                  populations=group_frames, optimizer_points=len(labels), probe_points=len(probe_y),
                  template_points=len(enrollment)*1024, scale_points=len(scales)*1024,
                  repeat_pairs=len(repeats), target_populations=np.bincount(fixed_targets,minlength=128).tolist(),
                  fit_sampling="uniform observed class then frame; within-frame range octile physical pairs; uniform reciprocal repeat pairs with random direction",
                  context_sampling=dict(proposal="left queries only, uniform class then frame then query",
                      target="uniform optimizer query conditional on available surroundings",
                      available=sampler.context_available, population=len(labels),
                      draws_per_batch=32 if len(repeats) else 64),
                  equivalent_passes=128*step/len(labels), seconds_budget=seconds, step_limit=steps,
                  optimizer_seconds=sum(r["optimizer_seconds"] for r in stage_reports), risk_panel_batches=len(panel),
                  final_risks=final_risks, final_risk_counts=final_counts, final_cvar=final_risks["cvar"],
                  final_normal_probe=stratified_probe(), epsilon=epsilon, quantile=quantile, dual_lr=.01,
                  lr=.00025, gradient_clip=5., fractions=list(fractions),
                  parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, wall_seconds=time.perf_counter()-start)
    save("model.pt", "tail")
    p.write_json(destination/"fit.json", report)
    (destination/"partial.pt").unlink(missing_ok=True)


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
    train = commands.add_parser(
        "train", help="Fit a detector on real STU inliers"
    )
    train.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/candidate")
    train.add_argument("--method", choices=("support", "verification", "unified"), default="support",
                       help="Fit complementary support, normal verification or function-preserving A/T/G")
    train.add_argument("--steps", type=int, default=65536, help="Use 0 to export only the enrolled initial state")
    train.add_argument("--seconds", type=float, default=1800)
    train.add_argument("--checkpoint", type=Path, help="Start from an enrolled initial.pt or resume training.pt")
    train.add_argument("--loss-weights", type=float, nargs=5, metavar=tuple(name.upper() for name in OBJECTIVE_NAMES),
                       help="Declared loss weights (default: all ones; resume reuses checkpoint weights)")
    train.add_argument("--initialization", choices=("appearance-transfer", "independent", "reference"),
                       help="Transfer only first-view appearance (default) or use independent normal initialization")
    train.add_argument("--seed", type=int, default=SEED)
    control = commands.add_parser("control", help="Export a fixed-weight comparison for the official evaluator")
    control.add_argument("source", type=Path)
    control.add_argument("output", type=Path)
    control.add_argument("--view", required=True, choices=SUPPORT_CONTROLS)
    score = commands.add_parser("evaluate", help="Evaluate on fixed Dev-192 with sampled normal calibration")
    score.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/evaluation")
    score.add_argument("--parent", type=Path, help="Completed parent evaluation for paired comparisons")
    predict = commands.add_parser("predict", help="Write little-endian float32 scores in original slot order")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    for command in (score, predict):
        command.add_argument("--checkpoint", type=Path, default=ACCEPTED)
    args = parser.parse_args()
    p.configure_runtime()
    if args.command == "train":
        if args.method == "unified":
            if args.loss_weights is not None or args.initialization is not None:
                parser.error("Unified A/T/G uses its native reference state and normal relation objectives")
            fit_unified(args.destination, args.seed, args.steps, args.seconds, args.checkpoint)
        elif args.method == "verification":
            if any(x is not None for x in (args.checkpoint, args.loss_weights, args.initialization)):
                parser.error("Verification fits its own normal anchors, references and constraint risks")
            fit_verification(args.destination, args.seed, args.seconds, args.steps)
        else:
            fit_complementary(args.destination, args.seed, args.steps, args.seconds, args.checkpoint,
                              args.initialization, args.loss_weights)
    elif args.command == "control":
        export_control(args.source, args.output, args.view)
    elif args.command == "evaluate":
        p.evaluate(load_model(args.checkpoint), args.checkpoint, args.destination, args.parent)
    else:
        predict_scan(load_model(args.checkpoint), args.scan, args.output, args.native_output)
