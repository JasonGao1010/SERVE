"""Native R3 pointwise enhancement and normal-only learning."""

import argparse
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

ACCEPTED = p.ROOT / "assets/runs/spatial-attention/model.pt"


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


def surface_shape(xyz, rows):
    """Metric extent and orientation of 8- and 32-return neighborhoods.

    Rotation around vertical leaves these descriptors unchanged. The spectrum
    measures thickness in the two minor axes relative to the major axis.
    """
    near, _ = other_neighbors(xyz, 32)
    chunks = []
    for block in np.array_split(rows, max(1, math.ceil(len(rows) / 8192))):
        delta = xyz[near[block]] - xyz[block, None]
        values = []
        for size in (8, 32):
            patch = delta[:, :size].astype(np.float64)
            patch -= patch.mean(1, keepdims=True)
            cov = patch.transpose(0, 2, 1) @ patch / size
            eig = np.maximum(np.linalg.eigvalsh(cov), 0)
            major = eig[:, 2] + 1e-6
            values.extend((np.log(major), np.log((eig[:, 1] + 1e-6) / major),
                           np.log((eig[:, 0] + 1e-6) / major),
                           cov[:, 2, 2] / (eig.sum(1) + 1e-6)))
        chunks.append(np.stack(values, axis=1).astype(np.float32))
    return np.concatenate(chunks)


class SurfaceSupport(nn.Module):
    """Conditional mixture over real normal surface measurements."""

    def __init__(self, width):
        super().__init__()
        self.predictor = network(width + 1, 96, 4 * 17)
        self.register_buffer("center", torch.zeros(8))
        self.register_buffer("scale", torch.ones(8))
        self.register_buffer("quantiles", torch.zeros(2))

    def surprisal(self, context, shape):
        params = self.predictor(context).reshape(-1, 4, 17)
        log_prior = params[:, :, 0].log_softmax(1)
        scale = F.softplus(params[:, :, 9:]) + 0.05
        residual = ((shape - self.center) / self.scale)[:, None] - params[:, :, 1:9]
        log_density = -((residual / scale).abs() + (2 * scale).log()).sum(-1)
        return -torch.logsumexp(log_prior + log_density, 1)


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


def native_components(model, x, patch):
    width = model.native_width
    detail = model.detail(x[:, width : width + 7])
    a = model.embedding(torch.cat((x[:, :width], detail), 1))
    logits = x[:, width + 7 : width + 7 + model.classes]
    physical = x[:, width + 7 + model.classes : width + 15 + model.classes]
    b, v = model.other_view(a, logits, physical)
    g, s = model.geometry_transfer(torch.cat((x[:, :width], physical), 1), patch)
    return a + model.appearance_adapter(a), b + model.appearance_adapter(b), g, s, v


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

    def forward(self, x, patch):
        x = ((x - self.location) / self.scale).clamp(-16, 16)
        tokens = self.point(patch)
        h = self.hidden(torch.cat((x, tokens.mean(1), tokens.amax(1)), 1))
        return F.normalize(self.affine(x) + self.direction(h), dim=1), self.excess(h).flatten()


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
            center = 0.5 * (ordered.gather(1, (count - 1) // 2) + ordered.gather(1, count // 2))
        mean = (value[:, None] + value[near].masked_fill(~mask, 0).sum(1, keepdim=True)) / count
        return (center + self.mean_shift * (mean - center)).flatten()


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

    def relations(self, x, ids):
        z = (x - self.mean) / self.scale
        q = self.query(z[:, :-4])
        keys = self.template_keys()[ids]
        distance = self.distance(z[:, -4:, None])
        query = q[:, None, :].expand_as(keys)
        pair = self.match(torch.cat((query * keys, keys - query, distance), dim=-1))
        support = pair[:, :, 0]
        attention = self.pooling_weights(z, keys, pair[:, :, 1])
        return q, support, attention

    def forward(self, x, ids):
        q, support, attention = self.relations(x, ids)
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

    def integrate(self, surprise, evidence):
        c = (surprise - self.offset) / self.width
        # R1's fourth (shape) branch is absent, including its learned shift.
        z = torch.cat((evidence, c[:, None], torch.zeros_like(c[:, None])), 1)
        shifts = self.readout.output(self.readout.features(z)).diagonal(dim1=1, dim2=2)
        return (z[:, 2:5] + shifts[:, :3]).clamp(0, 1).sum(1)


def shortlist_local(model, enc, context, ranges, ids, joint, error, physical):
    """Verify the four current joint templates with separate appearance and physical queries."""
    memory = model.joint_memory
    features = model.joint_features(enc["appearance"], enc["geometry"]).double().cpu()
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
    return torch.cat(
        [model.shortlist(a, j, c) for a, j, c in zip(x.split(4096), ids.split(4096), z.split(4096))]
    ).double()


class NativeR3(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.native_width, self.classes = width, classes
        self.detail = network(7, 32, 32)
        self.embedding = network(width + 32, 96, 48)
        self.appearance_adapter = nn.Linear(48, 48, bias=False)
        self.geometry_transfer = GeometryTransfer(width)
        self.surface = SurfaceSupport(width)
        self.use_surface = False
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

    def spatial_prediction(self, edges, scores):
        weights = self.edge_attention(edges).squeeze(-1).softmax(-1)
        return (weights * scores).sum(-1)

    def other_view(self, a, logits, physical):
        unit = F.normalize(a, dim=1)
        x = torch.cat((unit, logits, physical), 1)
        correction = self.alternate(((x - self.input_mean) / self.input_scale).clamp(-16, 16))
        # The squared RMS radius can include positive conditional view variance.
        return F.normalize(unit + correction[:, :48], dim=1), correction[:, 48].clamp_min(0)

    def predict(self, observations, *, evidence=None):
        inputs = native_measurements(observations, np.arange(len(observations.ids)))
        return self.predict_measurements(observations, inputs, evidence=evidence)

    def encode_measurements(self, obs, inputs):
        if obs.features.shape[1] != self.native_width or obs.logits.shape[1] != self.classes:
            raise ValueError("Native features or vocabulary differ from this fitted semantic adapter")
        x, patch, points = inputs
        values = [native_components(self, u, v) for u, v in zip(x.split(8192), patch.split(8192))]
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
        if self.use_surface:
            rows = np.arange(len(obs.ids))
            shape = torch.as_tensor(surface_shape(obs.xyz, rows), device=x.device)
            context = torch.cat((obs.features, points[:, :3].norm(dim=1, keepdim=True).log1p()), 1)
            nll = self.surface.surprisal(context, shape)
            low, high = self.surface.quantiles
            enc["estimated_support"] = ((nll - low) / (high - low)).clamp(0, 1)
        enc["view_variance"] = torch.cat([r[4] for r in values])
        sample = dict(xyzi=points)
        return sample, enc

    def predict_measurements(self, obs, inputs, *, evidence=None):
        sample, enc = self.encode_measurements(obs, inputs)
        pred = self.score_encoded(sample, enc, evidence=evidence)
        pred["slots"] = obs.ids
        return pred

    def excess(self, value, q, index):
        # Preserve native scalar promotion before applying an adjustable affine
        # calibration and the inherited positive, bounded support transformation.
        z = (value - q[3]) / (q[2] - q[0])
        return (
            z * self.calibration_log_scale[index].to(z).exp() + self.calibration_shift[index].to(z)
        ).clamp(0, 1)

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
            start += len(a)
            geo, _ = self.marginal(g, self.geometry_memory)
            joint, ids = self.joint_memory(self.joint_features(a, g))
            parts.append(
                torch.stack(
                    (radius.to(device) * self.view_affine[0] + self.view_affine[1], geo.to(device), joint), 1
                )
            )
            refs.append(ids)
        radius, geo, joint = torch.cat(parts).T
        return radius, geo, joint, torch.cat(refs)

    def joint_features(self, appearance, geometry):
        a, g = self.shared_scene(appearance, geometry)
        return torch.cat((F.normalize(appearance, dim=1), F.normalize(geometry, dim=1), a - g), dim=1)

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
        smooth = self.neighborhood[0](raw / torch.as_tensor(scale, device=device), near, dist <= 1.0)
        composed = self.neighborhood[1](smooth, near, dist <= 0.25, maximum=True)
        low, mid, high = torch.quantile(composed, composed.new_tensor([0.25, 0.5, 0.75]))
        if high - low <= 1e-12:
            raise ValueError("Degenerate scan scale")
        appearance = (composed - mid) / (high - low)
        scale_support = enc["estimated_support"]
        geom = torch.maximum(self.excess(geo, q[2], 0), scale_support)
        design = neighbor_design(sample, enc, np.arange(len(xyz)))
        context = torch.as_tensor(design, device=device, dtype=energy.dtype)
        target = torch.cat([F.normalize(enc[k], dim=1) for k in ("appearance", "geometry")], 1)
        ranges = torch.linalg.vector_norm(sample["xyzi"][:, :3], dim=1)
        local_score = shortlist_local(
            self, enc, context, ranges, ids, joint, self.neighbor_residual(context, target), enc["physical"]
        )
        a = appearance * self.support_gain[0] + self.support_offset[0]
        g = geom * self.support_gain[1] + self.support_offset[1]
        semantic = energy.argmin(1)
        neighbors = torch.as_tensor(near, device=device, dtype=torch.long)
        probs = (-energy).softmax(1)
        blocks = []
        for rows in torch.arange(len(xyz), device=device).split(8192):
            ids_near = neighbors[rows]
            edges = self.edge_features(sample["xyzi"], probs, rows, ids_near)
            blocks.append(self.spatial_prediction(edges, local_score[ids_near]))
        local = torch.cat(blocks)
        if evidence is not None:
            evidence["neighbors"] = neighbors
            evidence.update(A=appearance, G=geom, local_score=local_score, spatial=local)
            evidence.update(
                reference_ids=ids, appearance_radius=radius, geometry_distance=geo, joint_distance=joint
            )
        return dict(score=(a + g + local).float(), semantic=semantic, logits=-energy)


def load_model(path=ACCEPTED):
    p.configure_runtime()
    saved = torch.load(path, map_location="cpu", weights_only=True)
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
    model.use_surface = "surface.center" in weights
    if not model.use_surface:
        weights.update({k: v for k, v in model.state_dict().items() if k.startswith("surface.")})
    model.load_state_dict(weights)
    return model


def native_learning(parent, destination, steps, seed):
    """Fit conditional geometry likelihood exclusively on fixed normal fit slots."""
    import time
    import resource

    if destination.exists() or steps < 1:
        raise ValueError("Training needs a fresh destination and positive update count")
    p.seed_all(seed)
    start = time.perf_counter()
    model = load_model(parent)
    surface = model.surface
    host = p.FrozenHost()
    fit, probe, _ = p.normal_populations()

    @torch.no_grad()
    def collect(records):
        contexts, shapes = [], []
        for i, record in records:
            raw = p.read_normal_record(record)
            rows = np.sort(np.random.default_rng([SEED, i]).choice(
                np.flatnonzero(raw["normal"]), 4096, replace=False))
            obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
            xyz = torch.as_tensor(obs.xyz[rows], device="cuda")
            contexts.append(torch.cat((obs.features[rows], xyz.norm(dim=1, keepdim=True).log1p()), 1))
            shapes.append(torch.as_tensor(surface_shape(obs.xyz, rows), device="cuda"))
        return torch.cat(contexts), torch.cat(shapes)

    x, y = collect(fit)
    px, py = collect(probe)
    del host
    surface.center.copy_(y.mean(0))
    surface.scale.copy_(y.std(0).clamp_min(1e-3))

    @torch.no_grad()
    def losses(context, shape):
        return torch.cat([surface.surprisal(a, b) for a, b in zip(context.split(8192), shape.split(8192))])

    initial = float(losses(px, py).mean())
    before = [v.detach().clone() for v in surface.parameters()]
    optimizer = torch.optim.AdamW(surface.parameters(), lr=0.0005)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    history = []
    prep = time.perf_counter() - start
    begin = time.perf_counter()
    for step in range(1, steps + 1):
        rows = torch.randint(len(x), (1024,), generator=rng, device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = surface.surprisal(x[rows], y[rows]).mean()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == steps:
            history.append([step, float(loss)])
            if time.perf_counter() - begin >= 300:
                break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    trained = float(losses(px, py).mean())
    # Rotate context inside each probe scan to preserve the scene and its marginal distribution.
    donor = px.reshape(len(probe), 4096, -1).roll(2048, 1).reshape_as(px)
    shuffled = float(losses(donor, py).mean())
    surface.quantiles.copy_(torch.quantile(losses(x, y), x.new_tensor([0.75, 0.99])))
    updates = [float((v.detach() - old).norm()) for v, old in zip(surface.parameters(), before)]
    if not all(np.isfinite([initial, trained, shuffled, *updates])) or not all(updates):
        raise ValueError("Invalid normal likelihood or parameter update")
    destination.mkdir()
    p.write_json(destination / "fit.json", dict(
        parent_checkpoint=p.digest(parent), seed=seed, steps=step, batch=1024, fit=len(x), probe=len(px),
        probe_initial=initial, probe_trained=trained, probe_donor=shuffled, updates=updates,
        fit_quantiles=surface.quantiles.tolist(), learning_curve=history,
        preparation_seconds=prep, optimizer_seconds=elapsed, wall_seconds=time.perf_counter()-start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    if trained >= min(initial, shuffled):
        raise ValueError("Normal probe does not support conditional learning")
    torch.save(dict(native_width=model.native_width, model=model.state_dict()), destination / "model.pt")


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
        "train", help="Continue normal-only learning from the accepted initialization"
    )
    train.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/candidate")
    train.add_argument("--steps", type=int, default=8192)
    train.add_argument("--seed", type=int, default=SEED)
    score = commands.add_parser("evaluate", help="Evaluate on fixed Dev-192 with sampled normal calibration")
    score.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/evaluation")
    score.add_argument("--parent", type=Path, help="Completed parent evaluation for paired comparisons")
    predict = commands.add_parser("predict", help="Write little-endian float32 scores in original slot order")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    for command in (train, score, predict):
        command.add_argument("--checkpoint", type=Path, default=ACCEPTED)
    args = parser.parse_args()
    p.configure_runtime()
    if args.command == "train":
        native_learning(args.checkpoint, args.destination, args.steps, args.seed)
    elif args.command == "evaluate":
        p.evaluate(load_model(args.checkpoint), args.checkpoint, args.destination, args.parent)
    else:
        predict_scan(load_model(args.checkpoint), args.scan, args.output, args.native_output)
