"""ATGFormer for single-scan LiDAR anomaly segmentation.

Frozen sensor and normal measurements retain SERVE precision and tie rules.
The trainable network predicts the center, reference identities and local shape
from surrounding cells. A second prediction reveals just the opposite stream.
"""

import argparse
import hashlib
import inspect
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

import prepare as p
from spatial import (
    Neighborhood,
    expected_order,
    neighbor_index,
    region_relation,
    scan_iqr,
)

PAPER = p.RUNS / "recovery/paper/model.pt"
INITIAL = p.RUNS / "atg/initial.pt"
CHUNK = 8192
NREF = 512
BANDS = (10.0, 20.0, 35.0)
ENROLLMENT = (0, 56, 116, 176, 236, 296, 356, 416)


def excess(x, q):
    """Use the original measurement dtype for scalar quantile arithmetic."""
    return ((x - q[3]) / (q[2] - q[0])).clamp(0, 1)


def normalized_numpy(tensor):
    values = tensor.detach().cpu().numpy().astype(np.float64, copy=False)
    return values / np.linalg.norm(values, axis=1, keepdims=True).clip(1e-12)


def neighbors(query, bank, pool, *, identities=False):
    """Exact Euclidean search in bounded FP64 blocks with bank-order ties."""

    def search(start):
        distances = cdist(query[start : start + 512], bank)
        if not identities:
            return np.sort(np.partition(distances, 3, axis=1)[:, :4], axis=1)
        # Partition is insufficient for the four ordered *identities*.
        ids = np.empty((len(distances), 4), dtype=np.int64)
        rows = np.arange(len(ids))
        for j in range(4):
            ids[:, j] = distances.argmin(1)
            distances[rows, ids[:, j]] = np.inf
        return ids

    return np.concatenate(list(pool.map(search, range(0, len(query), 512))))


def face_cells(xyz, probability, width, indices):
    """Compute 6 occupied face neighbors, excluding the query cell.

    Each occupied cell has one vote. Order is -x,+x,-y,+y,-z,+z. Keep the
    historical FP64 mean separate from the individual tokens for attention.
    """
    cells = np.floor(xyz / width).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    keys = np.ravel_multi_index(cells.T, shape)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    means = (
        np.add.reduceat(probability[order].astype(np.float64), starts, axis=0)
        / counts[:, None]
    )
    bins, back = np.unique(inverse[indices], return_inverse=True)
    coords = cells[first[bins]]
    sums = np.zeros((len(bins), 19))
    count = np.zeros(len(bins), np.int64)
    tokens = np.zeros((len(bins), 6, 20), np.float32)
    for axis in range(3):
        for side, step in enumerate((-1, 1)):
            shifted = coords.copy()
            shifted[:, axis] += step
            wanted = np.ravel_multi_index(shifted.T, shape)
            idx = np.searchsorted(unique, wanted).clip(max=len(unique) - 1)
            ok = unique[idx] == wanted
            values = means[idx[ok]]
            sums[ok] += values
            count += ok
            tokens[ok, 2 * axis + side, :19] = values
            tokens[ok, 2 * axis + side, 19] = 1
    design = np.column_stack((sums / count.clip(min=1)[:, None], count / 6))
    return design[back].astype(np.float32), tokens, back.astype(np.int32)


def recovered_rows(source):
    """Undo joint whitening without changing row identities or nearest search."""
    matrix = source["joint_memory.transform"]
    bank = source["joint_memory.bank"]
    vectors = torch.linalg.solve_triangular(matrix.T, bank.T, upper=True).T
    torch.testing.assert_close(vectors @ matrix, bank, rtol=1e-12, atol=1e-12)
    raw = vectors * source["joint_memory.scale"] + source["joint_memory.center"]
    if raw.shape != (NREF, 128):
        raise ValueError("Unexpected joint dictionary")
    for block in (raw[:, :48], raw[:, 48:112]):
        torch.testing.assert_close(
            block.norm(dim=1), torch.ones(len(bank), dtype=raw.dtype), atol=2e-6, rtol=0
        )
    return raw[:, :112].contiguous()


class NormalMemory:
    """Absolute support in the two marginal banks and the paired dictionary."""

    def __init__(self, source):
        self.am = source["appearance_memory.metric"].numpy()
        self.gm = source["geometry_memory.metric"].numpy()
        self.appearance = source["appearance_memory.bank"].numpy()
        self.geometry = source["geometry_memory.bank"].numpy()
        self.center = source["joint_memory.center"]
        self.scale = source["joint_memory.scale"]
        self.transform = source["joint_memory.transform"]
        self.joint = source["joint_memory.bank"]
        rows = recovered_rows(source).numpy()
        self.a_keys = rows[:, :48] @ self.am
        self.g_keys = rows[:, 48:] @ self.gm
        self.pool = ThreadPoolExecutor(max_workers=16)

    def retrieve(self, appearance, alternate, geometry, joint, *, all_scores):
        """Marginal target sets use the paired rows, not separate cluster numbers."""
        device = joint.device
        parts = []
        for start in range(0, len(joint), CHUNK):
            sl = slice(start, start + CHUNK)
            a = normalized_numpy(appearance[sl])
            g = normalized_numpy(geometry[sl])
            qa, qg = a @ self.am, g @ self.gm
            x = ((joint[sl].double().cpu() - self.center) / self.scale) @ self.transform
            ids = neighbors(x.numpy(), self.joint.numpy(), self.pool, identities=True)
            block = dict(
                reference_ids=torch.from_numpy(ids),
                a_ids=torch.from_numpy(
                    neighbors(qa, self.a_keys, self.pool, identities=True)
                ),
                g_ids=torch.from_numpy(
                    neighbors(qg, self.g_keys, self.pool, identities=True)
                ),
            )
            if all_scores:
                b = normalized_numpy(alternate[sl])
                # Both observed views must approach the same appearance prototype.
                midpoint = ((a + b) * 0.5) @ self.am
                difference = ((a - b) * 0.5) @ self.am
                distance = neighbors(midpoint, self.appearance, self.pool)
                rms = np.sqrt(distance**2 + np.square(difference).sum(1, keepdims=True))
                block.update(
                    paired=torch.from_numpy(rms[:, 3]),
                    geometry_distance=torch.from_numpy(
                        neighbors(qg, self.geometry, self.pool)[:, 0]
                    ),
                    joint_distance=torch.linalg.vector_norm(
                        x - self.joint[ids[:, 0]], dim=1
                    ),
                )
            parts.append(block)
        return {k: torch.cat([b[k] for b in parts]).to(device) for k in parts[0]}


def source_weights(state):
    """Extract just the deployed measurements. Leave archived training heads out."""
    path = p.ROOT / "assets/host.pt"
    if p.digest(path) != p.HOST_SHA:
        raise ValueError("Changed adapted host")
    for k, v in torch.load(path, map_location="cpu", weights_only=True).items():
        key = "hypotheses.queries" if k == "queries" else k
        if not torch.equal(v.cpu(), state["appearance." + key]):
            raise ValueError(f"Host mismatch at {key}")
    flags = (
        "calibrated",
        "range_fitted",
        "appearance_memory.fitted",
        "geometry_memory.fitted",
        "fine_density.fitted",
        "joint_memory.fitted",
    )
    if not all(bool(state[k]) for k in flags):
        raise ValueError("Incomplete historical detector")
    keep = [
        "range_centers",
        "range_scales",
        "view_affine",
        "score_quantiles",
        "fine_centers",
        "fine_bandwidth_squared",
        "fine_local_weight",
        "fine_geometry_scale",
        "fine_quantiles",
        "geometry.decoded_reference",
        "orbit_adapter.geometry_weight",
        "appearance_memory.metric",
        "appearance_memory.bank",
        "geometry_memory.metric",
        "geometry_memory.bank",
        "fine_density.center",
        "fine_density.scale",
        "fine_density.precision",
        "fine_density.log_normalizer",
        "joint_memory.bank",
        "joint_memory.transform",
        "joint_memory.center",
        "joint_memory.scale",
        "fine_support.centers",
        "fine_support.count",
    ]
    keep.extend(
        k
        for k in state
        if k.startswith(
            (
                "geometry.encoder.",
                "orbit_adapter.network.",
                "shared_scene.from_appearance.",
                "shared_scene.from_geometry.",
                "fine_predictor.",
                "fine_support.encoder.",
            )
        )
    )
    return {k: state[k] for k in keep}


def edge_features(xyzi, ids, metric, features, probability, semantic):
    """One observed token per adjacent return. No target label or anomaly score enters.

    Positions use the sensor frame in metres. Project separation into its
    radial and remaining components. Remission contrast uses a bounded ratio
    because the two data sources have different intensity ranges.
    """
    rows, cols = ids[:, :1], ids[:, 1:]
    distance = metric[:, 1:]
    x = xyzi.astype(np.float64)
    r = np.linalg.norm(x[:, :3], axis=1)
    radial = r[cols] - r[rows]
    lateral = np.sqrt(np.maximum(distance**2 - radial**2, 0.0))
    dz = x[cols, 2] - x[rows, 2]
    i, j = x[rows, 3], x[cols, 3]
    contrast = np.abs(i - j) / (np.abs(i) + np.abs(j) + 1e-8)
    physical = np.stack(
        (
            distance,
            lateral,
            radial,
            np.abs(radial) / distance.clip(min=1e-9),
            dz,
            np.abs(dz),
            np.broadcast_to(r[rows] / 50, distance.shape),
            contrast,
        ),
        axis=2,
    )
    cues = []
    device = features.device
    confidence = probability.amax(1)
    for group in torch.as_tensor(ids, device=device).split(CHUNK):
        left, right = group[:, :1], group[:, 1:]
        similarity = features[left] * features[right]
        a, b = semantic[left], semantic[right]
        cues.append(
            torch.stack(
                (
                    similarity[:, :, :48].sum(2),
                    similarity[:, :, 48:].sum(2),
                    (probability[left] * probability[right]).sum(2),
                    probability[left, b],
                    probability[right, a],
                    confidence[left].expand_as(b),
                    confidence[right],
                    (a == b).float(),
                ),
                dim=2,
            )
        )
    return torch.cat(
        (
            torch.as_tensor(physical, dtype=torch.float32, device=device),
            torch.cat(cues),
        ),
        dim=2,
    )


class Sensor(nn.Module):
    """The immutable adapted host, physical taps and normal calibration."""

    def __init__(self, host, weights):
        super().__init__()
        self.host = host
        self.memory = NormalMemory(weights)
        self.weights = weights
        self.geometry = nn.Sequential(
            nn.Linear(576, 128), nn.GELU(), nn.Linear(128, 64)
        )
        self.orbit = nn.Linear(468, 64)
        self.scene_a = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 16))
        self.scene_g = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))
        self.fine = nn.Linear(316, 72)
        self.local = nn.Sequential(
            nn.Linear(112, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 24)
        )
        for module, prefix in (
            (self.geometry, "geometry.encoder"),
            (self.orbit, "orbit_adapter.network"),
            (self.scene_a, "shared_scene.from_appearance"),
            (self.scene_g, "shared_scene.from_geometry"),
            (self.fine, "fine_predictor"),
            (self.local, "fine_support.encoder"),
        ):
            module.load_state_dict(
                {k: weights[f"{prefix}.{k}"] for k in module.state_dict()}
            )
        for key in (
            "geometry.decoded_reference",
            "orbit_adapter.geometry_weight",
            "fine_centers",
            "fine_bandwidth_squared",
            "fine_local_weight",
            "fine_geometry_scale",
            "view_affine",
            "score_quantiles",
            "fine_quantiles",
        ):
            self.register_buffer(key.split(".")[-1], weights[key])
        self.requires_grad_(False).eval()

    def view(self, sample, idx):
        # Pooling inverses restore the same original points at each encoder scale.
        captured = {}

        def capture(stage):
            def hook(module, args, point):
                chain = []
                node = point
                while "pooling_parent" in node:
                    chain.append(node.pooling_inverse)
                    node = node.pooling_parent
                if len(chain) != stage:
                    raise ValueError("Unexpected encoder hierarchy")
                mapping = sample["inverse"][idx]
                for inverse in reversed(chain):
                    mapping = inverse[mapping]
                captured[stage] = F.normalize(point.feat[mapping], dim=1)

            return hook

        hooks = []
        try:
            for i in range(4):
                hooks.append(
                    getattr(self.host.backbone.enc, f"enc{i}").register_forward_hook(
                        capture(i)
                    )
                )
            raw = self.host.backbone_features(sample)
        finally:
            for hook in hooks:
                hook.remove()
        appearance = self.host.appearance_features(sample, raw)
        energy = self.host.feature_energy(appearance)
        context = F.pad(
            torch.cat([captured[i] for i in (1, 2, 3)], 1) / np.sqrt(3.0), (0, 36)
        )
        # The spatial head uses a fixed normal decoded vector, not the query's decoder output.
        features = torch.cat(
            (
                self.decoded_reference.expand(len(context), -1),
                F.normalize(context, dim=1),
            ),
            1,
        )
        geometry = self.geometry(features)
        shallow = torch.cat(
            (
                captured[0],
                context[:, :72],
                sample["xyzi"][idx, 3:4],
                sample["offset"][idx],
            ),
            1,
        )
        return appearance[idx], energy, context, geometry, shallow

    def local_ids(self, first, second):
        a, b = [
            F.normalize(self.local(x), dim=1).cpu().double().numpy()
            for x in (first, second)
        ]
        count = int(self.weights["fine_support.count"])
        centers = self.weights["fine_support.centers"][:count].numpy()
        mid = (a + b) * 0.5
        ids = np.concatenate(
            [
                cdist(mid[i : i + 2048], centers).argmin(1)
                for i in range(0, len(mid), 2048)
            ]
        )
        return torch.as_tensor(ids, device=first.device)

    def scale_error(self, context, geometry):
        features = torch.cat(
            (
                context[:, 216:468],
                F.normalize(geometry, dim=1) * self.fine_geometry_scale,
            ),
            1,
        )
        squared = torch.cdist(features, self.fine_centers).square()
        weights = torch.exp(-0.5 * squared / self.fine_bandwidth_squared)
        # The unit background mass turns off local corrections outside normal support.
        basis = weights / (1 + weights.sum(1, keepdim=True))
        pred = self.fine(features) + basis @ self.fine_local_weight
        residual = (context[:, :72] - pred).double().cpu()
        w = self.weights
        x = (residual - w["fine_density.center"]) / w["fine_density.scale"]
        score = (
            0.5 * ((x @ w["fine_density.precision"]) * x).sum(1)
            + w["fine_density.log_normalizer"]
        )
        return score.to(context.device)

    @torch.no_grad()
    def observe(self, xyzi, indices=None, *, graph=None):
        """Encode every return. A fitting query subset only restricts pointwise targets."""
        full = indices is None
        choose = slice(None) if full else indices
        sample = p.to_device(p.voxelize(xyzi), "cuda")
        idx = choose if full else torch.as_tensor(indices, device="cuda")
        # Relations need endpoint features on the same native scan. Restrict
        # the expensive retrieval to the selected centers during normal fitting.
        taps = idx if graph is None else slice(None)
        a, energy, context, gn, shallow = self.view(sample, taps)
        alternate, second, other, gr, second_shallow = self.view(
            p.complementary_view(sample), taps
        )
        use = p.semantic_ambiguity(second) < p.semantic_ambiguity(energy)
        energy = torch.where(use[:, None], second, energy)
        geometry = 0.5 * (F.normalize(gn, dim=1) + F.normalize(gr, dim=1))
        orbit = 0.5 * (context[:, :468] + other[:, :468])
        geometry = geometry + (self.orbit(orbit) + geometry @ self.geometry_weight)
        av = F.normalize(a, dim=1)
        gv = F.normalize(geometry, dim=1)
        probs = torch.softmax(-energy, dim=1)
        semantic = energy.argmin(1)
        if graph is not None:
            edges = edge_features(xyzi, *graph, torch.cat((av, gv), 1), probs, semantic)
            a, alternate, geometry, av, gv, shallow, second_shallow = (
                v[idx]
                for v in (a, alternate, geometry, av, gv, shallow, second_shallow)
            )
        difference = torch.cat(
            [
                self.scene_a(x * math.sqrt(48)) - self.scene_g(y * math.sqrt(64))
                for x, y in zip(av.split(CHUNK), gv.split(CHUNK))
            ]
        )
        joint = torch.cat((av, gv, difference), dim=1)
        evidence = self.memory.retrieve(a, alternate, geometry, joint, all_scores=full)
        evidence["feature"] = torch.cat((av, gv), dim=1)
        evidence["local"] = self.local_ids(shallow, second_shallow)
        evidence["range"] = torch.linalg.vector_norm(sample["xyzi"][idx, :3], dim=1)
        if graph is not None:
            evidence["edges"] = edges
        if full:
            evidence["probability"] = probs
        evidence["semantic"] = semantic[idx]
        evidence["confidence"] = probs[idx].amax(1)
        probabilities = probs.cpu().numpy()
        neighborhoods = [
            face_cells(xyzi[:, :3], probabilities, w, choose) for w in (0.75, 2.25)
        ]
        evidence["context"] = torch.from_numpy(
            np.column_stack([m for m, _, _ in neighborhoods])
        ).cuda()
        for i, (_, tokens, back) in enumerate(neighborhoods):
            evidence[f"tokens{i}"] = torch.from_numpy(tokens).cuda()
            evidence[f"index{i}"] = torch.from_numpy(back).cuda()
        if full:
            evidence["ambiguity"] = p.semantic_ambiguity(energy)
            evidence["appearance_radius"] = (
                evidence.pop("paired") * self.view_affine[0] + self.view_affine[1]
            )
            evidence["scale_error"] = self.scale_error(context, geometry)
        return evidence

    def marginals(self, evidence, space):
        q = self.score_quantiles
        values = torch.stack((evidence["ambiguity"], evidence["appearance_radius"]), 1)
        raw = ((values - q[:2, 1]) / (q[:2, 2] - q[:2, 0])).sum(1)
        scaled = raw.cpu().numpy() / np.interp(
            space.distance,
            self.weights["range_centers"].numpy(),
            self.weights["range_scales"].numpy(),
        )
        g = torch.maximum(
            excess(evidence["geometry_distance"], q[2]),
            excess(evidence["scale_error"], self.fine_quantiles),
        )
        evidence.update(
            G=g,
            scaled=torch.from_numpy(scaled),
            raw_appearance_score=raw.float(),
            D=excess(evidence["joint_distance"], q[3]),
        )


def set_loss(logits, ids):
    """Separate the mean log loss of four identities from the loss of their union."""
    lp = F.log_softmax(logits, dim=1).gather(1, ids)
    return -lp.mean(1), -torch.logsumexp(lp, dim=1)


class RegionAttention(nn.Module):
    """Infer which adjacent measurements belong together, starting at SERVE's masks."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(16))
        self.register_buffer("scale", torch.ones(16))
        self.register_buffer("context", torch.ones(()))
        self.query = nn.Parameter(torch.eye(16))
        self.key = nn.Parameter(torch.eye(16))
        self.value = nn.Parameter(torch.eye(16))
        self.mix = nn.Parameter(torch.eye(32))
        self.bias = nn.Parameter(torch.zeros(32))
        self.output = nn.Parameter(torch.zeros(32, 2))
        self.offset = nn.Parameter(torch.zeros(2))

    def forward(self, edges, nearby):
        """Predict two conditional means. Clamp only for deployment and evaluation."""
        x = ((edges - self.center) / self.scale) * nearby.unsqueeze(-1)

        def heads(matrix):
            return (x @ matrix).reshape(-1, 8, 4, 4).transpose(1, 2)

        query, key, value = (heads(w) for w in (self.query, self.key, self.value))
        attention = (query @ key.transpose(-1, -2)) / 2
        valid = nearby[:, None, None, :]
        mass = attention.masked_fill(~valid, -1e4).softmax(-1) * valid
        pooled = (mass @ value).transpose(1, 2).reshape(-1, 8, 16)
        individual = value.transpose(1, 2).reshape(-1, 8, 16)
        joint = torch.cat((x, torch.lerp(individual, pooled, self.context)), dim=-1)
        change = F.gelu(joint @ self.mix + self.bias) @ self.output + self.offset
        same = edges[:, :, 15]
        initial = torch.stack((torch.ones_like(same), same), dim=2)
        return initial + change

    def memberships(self, data, xyzi, space):
        edges = edge_features(
            xyzi,
            space.ids,
            space.metric,
            data["feature"],
            data["probability"],
            data["semantic"],
        )
        valid = torch.as_tensor(space.local[:, 1:], device=edges.device)
        probability = torch.cat(
            [self(e, mask) for e, mask in zip(edges.split(CHUNK), valid.split(CHUNK))]
        )
        probability = probability.clamp(0, 1) * valid[:, :, None]
        return F.pad(probability, (0, 0, 1, 0), value=1.0)


class TemplateAttention(nn.Module):
    """One scene query and two conditional queries into a paired dictionary.

    N contains only surrounding cells. The scene branch predicts the center
    and a distribution over joint reference identities. Each directional
    branch sees N and just one central feature, then scores held-out matches.
    """

    def __init__(self):
        super().__init__()
        self.region = RegionAttention()
        self.stem = nn.Linear(41, 64)
        self.scene = nn.Linear(64, NREF)
        self.ridge = nn.Parameter(torch.zeros(40, 112))
        self.bias = nn.Parameter(torch.zeros(112))
        self.register_buffer("rows", torch.zeros(NREF, 112))
        self.register_buffer("prior", torch.zeros(4, NREF))
        self.register_buffer("local_prior", torch.zeros(4, 76))
        self.register_buffer("local_table", torch.zeros(4, NREF, 76))
        self.register_buffer("quantiles", torch.zeros(4, 4, dtype=torch.float64))
        # The shared scene projection gives each face token a meaningful basis.
        # Distinct positions retain the signed direction and the cell width.
        self.position = nn.Parameter(torch.eye(12, 64))
        self.mix = nn.Parameter(torch.zeros(64, 64))
        self.keys = nn.Parameter(torch.zeros(112, 64))
        self.values = nn.Parameter(torch.zeros(112, 112))
        # The ordering below is by *visible* stream, first A, then G.
        self.base = nn.ModuleList([nn.Linear(64, NREF) for _ in range(2)])
        self.query = nn.ParameterList(
            [nn.Parameter(torch.zeros(d, d)) for d in (48, 64)]
        )
        self.register_buffer("marginal", torch.zeros(2, 4, NREF))
        self.register_buffer("order", torch.arange(NREF))

    @classmethod
    @torch.no_grad()
    def from_serve(cls, state):
        net = cls()
        for layer, i in ((net.stem, 0), (net.scene, 2)):
            prefix = f"conditional.network.{i}."
            layer.load_state_dict({k: state[prefix + k] for k in layer.state_dict()})
        for layer in net.base:
            layer.load_state_dict(net.scene.state_dict())
        net.rows.copy_(recovered_rows(state))
        net.ridge.copy_(state["neighbor_weight"])
        net.bias.copy_(state["neighbor_bias"])
        net.prior.copy_(state["conditional.log_prior"])
        net.marginal.copy_(net.prior)
        net.local_prior.copy_(state["fine_support.local_prior"])
        net.local_table.copy_(state["fine_support.local_given_joint"])
        for i, key in enumerate(("neighbor_", "conditional.", "fine_support.")):
            net.quantiles[i].copy_(state[key + "quantiles"])
        # Both new likelihoods are identical until a visible query is fitted.
        net.quantiles[3, 2] = 1
        return net

    def attend(self, hidden, tokens):
        """Four heads attend to the same twelve faces. Empty faces carry no mass."""
        mask = tokens[:, :, 19] > 0
        cells = torch.cat(
            [
                F.linear(t, self.stem.weight[:, s : s + 20])
                for s, t in zip((0, 20), tokens.split(6, dim=1))
            ],
            dim=1,
        )
        cells = F.gelu(cells + self.position)
        q = F.layer_norm(hidden, (64,)).view(-1, 4, 1, 16)
        v = cells.view(-1, 12, 4, 16).transpose(1, 2)
        k = F.layer_norm(v, (16,))
        logits = (q * k).sum(-1) / 4
        probability = logits.masked_fill(~mask[:, None], -1e4).softmax(-1)
        weight = probability * mask[:, None]
        message = (weight[..., None] * v).sum(2).flatten(1)
        return hidden + F.gelu(message) @ self.mix

    def correction(self, i, visible, projection, order):
        """Only V enters this correction. W and J_W first enter in the loss."""
        reference = self.rows[:, :48] if i == 0 else self.rows[:, 48:]
        mean = reference.mean(0)
        scale = reference.std(0).clamp_min(1e-6)
        k = (reference[order] - mean) / scale
        q = ((visible - mean) / scale) @ projection
        return (q @ k.T) / math.sqrt(k.shape[1])

    def forecast(self, i, hidden, band, seen, visible):
        base = self.marginal[i, band] + self.base[i](hidden) * seen[:, None]
        # A conditional loss cannot make its comparator deliberately weaker.
        conditional = base.detach() + self.correction(
            i, visible, self.query[i], self.order
        )
        return base, conditional

    def forward(self, data, expected=None, *, control=None):
        x, n, r = data["feature"], data["context"], data["range"]
        refs, local = data["reference_ids"], data["local"]
        band = torch.bucketize(r.contiguous(), r.new_tensor(BANDS), right=True)
        seen = (n[:, 19] > 0) | (n[:, 39] > 0)
        distance = torch.log1p(r.clamp(2.5, 50.0)) / math.log(51.0)
        seed = F.gelu(self.stem(torch.cat((n, distance[:, None]), 1)))
        hidden = self.attend(seed, data["tokens"])
        prior = self.prior[band]
        logits = (
            prior
            + (self.scene(hidden) + hidden @ (self.rows @ self.keys).T) * seen[:, None]
        )
        joint_loss, joint_event = set_loss(logits, refs)
        surprise = torch.logsumexp(prior.gather(1, refs), 1) + joint_event
        restricted = logits.gather(1, refs).softmax(1)
        likelihood = (
            self.local_table[band[:, None], refs, local[:, None]] * restricted
        ).sum(1)
        shape_loss = -likelihood.log()
        if expected is None:
            expected = n @ self.ridge + self.bias
        estimate = expected + (logits.softmax(1) @ self.rows) @ self.values
        error = (x - estimate).square().sum(1)
        y = dict(
            feature_error=error,
            reference_surprise=surprise,
            shape_surprise=self.local_prior[band, local].log() + shape_loss,
            joint_loss=joint_loss,
            joint_event=joint_event,
            shape_loss=shape_loss,
        )
        for i, (name, visible) in enumerate((("g", x[:, :48]), ("a", x[:, 48:]))):
            base, cond = self.forecast(i, hidden, band, seen, visible)
            ids = data[name + "_ids"]
            y[name + "_base"], y[name + "_base_event"] = set_loss(base, ids)
            y[name + "_loss"], y[name + "_event"] = set_loss(cond, ids)
            y[name + "_change"] = y[name + "_event"] - y[name + "_base_event"]
            if control is not None:
                query, order = control
                other = base.detach() + self.correction(i, visible, query[i], order)
                y[name + "_control"], _ = set_loss(other, ids)
        y["cross_surprise"] = (y["g_change"] + y["a_change"]) * 0.5
        return y


MEASUREMENTS = (
    "feature_error",
    "reference_surprise",
    "shape_surprise",
    "cross_surprise",
)
INPUTS = ("feature", "context", "range", "reference_ids", "local", "a_ids", "g_ids")
READOUTS = ("maximum", "additive", "paired-maximum", "paired")


def gather(data, idx):
    batch = {k: data[k][idx] for k in INPUTS}
    if "tokens" in data:
        batch["tokens"] = data["tokens"][idx]
    else:
        batch["tokens"] = torch.cat(
            [data[f"tokens{i}"][data[f"index{i}"][idx]] for i in (0, 1)], dim=1
        )
    return batch


@torch.inference_mode()
def measure(network, data):
    """Preserve the original full-scan regression and 8,192-row query layout."""
    expected = data["context"] @ network.ridge + network.bias
    parts = []
    for start in range(0, len(expected), CHUNK):
        idx = slice(start, start + CHUNK)
        parts.append(network(gather(data, idx), expected[idx]))
    return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}


def pool_appearance(scaled, membership, space):
    """Use one learned relation for the radius-limited median and dilation."""
    ids = torch.as_tensor(space.ids, device=membership.device)
    narrow = torch.as_tensor(space.metric <= 0.25, device=membership.device)
    p_a = membership[:, :, 0]
    filtered = expected_order(scaled.to(membership.device)[ids], p_a)
    dilated = expected_order(filtered[ids], p_a * narrow, maximum=True)
    return torch.from_numpy(scan_iqr(dilated.cpu().numpy()))


def readout(values, space, mode, membership=None):
    """Return FP64 spatial evidence and FP32 scores for the actual returns."""
    if mode not in READOUTS:
        raise ValueError(f"Unknown readout {mode}")
    a, g, d, e, c, local, u = (values[k].cpu().numpy() for k in "AGDECLU")
    if mode in ("maximum", "paired-maximum"):
        interaction = d + np.maximum(e, np.maximum(c, local))
    else:
        interaction = d + e + c + local
    if mode in ("paired", "paired-maximum"):
        interaction = interaction + u
    if membership is None:
        pooled = space.median(interaction)
    else:
        ids = torch.as_tensor(space.ids, device=membership.device)
        points = torch.as_tensor(interaction, device=membership.device)
        pooled = expected_order(points[ids], membership[:, :, 1]).cpu().numpy()
    return pooled, (a + g + pooled).astype(np.float32)


def support(network, data):
    measured = measure(network, data)
    for name, key, q in zip("ECLU", MEASUREMENTS, network.quantiles):
        measured[name] = excess(measured[key], q)
    return measured


def save_model(path, weights, network, mode):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    disk_save(
        {
            "sensor": weights,
            "network": {k: v.detach().cpu() for k, v in network.state_dict().items()},
            "readout": mode,
        },
        path,
    )


def initialize():
    """The only conversion step. No historical code or teacher runs at inference."""
    raw = torch.load(PAPER, map_location="cpu", weights_only=True)
    sensor = source_weights(raw)
    net = TemplateAttention.from_serve(raw)
    if not all(v.isfinite().all() for v in net.state_dict().values()):
        raise ValueError("Invalid initial state")
    save_model(INITIAL, sensor, net, "paired-maximum")
    print(
        f"Converted {len(raw)} tensors to {INITIAL}. "
        f"Attention parameters: {sum(v.numel() for v in net.parameters()):,}"
    )


@torch.inference_mode(False)
def load_model(path):
    """Keep normal parameter tensors even if a caller is already doing inference.

    Slicing the stem inside face attention with inference tensors can change
    the FP32 linear kernel. Training and deployment both use ordinary weights.
    """
    model = torch.load(path, map_location="cpu", weights_only=True)
    network = TemplateAttention()
    network.load_state_dict(model["network"], strict=True)
    return model["sensor"], network.cuda().eval(), model["readout"]


class ATGFormer:
    """Deployable detector. The host and sensor are frozen in this experiment."""

    def __init__(self, path):
        weights, self.network, self.mode = load_model(path)
        self.sensor = Sensor(p.FrozenHost(), weights).cuda().eval()

    def pool(self, data, points, space, region):
        membership = region.memberships(data, points, space)
        data["A"] = pool_appearance(data["scaled"], membership, space)
        return readout(data, space, self.mode, membership)

    @torch.inference_mode()
    def predict(self, xyzi, *, trace=None):
        slots = p.decode(xyzi)
        result = np.zeros(len(xyzi), np.float32)
        if not len(slots):
            return result
        points = xyzi[slots]
        data = self.sensor.observe(points)
        space = Neighborhood(points[:, :3], data["semantic"].cpu().numpy())
        self.sensor.marginals(data, space)
        data.update(support(self.network, data))
        interaction, score = self.pool(data, points, space, self.network.region)
        result[slots] = score
        if trace is not None:
            trace.update(data)
            trace.update(slots=slots, space=space, interaction=interaction, score=score)
        return result


OBSERVATIONS = INITIAL.parent / "normal"
OPERATING = [(201, (2 * i + 1) * 682 // 64) for i in range(32)]


def normal_partitions():
    """Use separate frame identities for learning, diagnostics, selection and calibration."""
    available = [i for i in p.frames(206) if i not in ENROLLMENT]
    if len(available) != 441 or p.frames(201) != list(range(682)):
        raise ValueError("Changed normal inventory")
    split = {
        name: [(206, f) for i, f in enumerate(available) if (i % 9 == 4) == probe]
        for name, probe in (("train", False), ("diagnostic", True))
    }
    split["calibration"] = [(201, (2 * i + 1) * 682 // 128) for i in range(64)]
    split["selection"] = [(201, (4 * i + 1) * 682 // 256) for i in range(64)]
    split["transfer"] = [(34, (2 * i + 1) * 2500 // 64) for i in range(32)]
    if len({k for v in split.values() for k in v} | set(OPERATING)) != 633:
        raise ValueError("Normal partitions overlap")
    # The three final calibration draws contain no labeled in-range slots.
    split["calibration"] = [
        k for k in split["calibration"] if k[1] not in (655, 666, 676)
    ]
    return split


def normal_points(key, calibration):
    s, f = key
    xyzi, slots, labels, instance, source, annotation, start = p.normal_scan(s, f)
    if calibration:
        if s != 201:
            raise ValueError("Only STU 201 calibrates support")
        # The portable calibration draws native slots before filtering.
        code = np.frombuffer(p.read_bytes(s, f, True), "<u4")[slots]
        normal = (p.unified_labels(code) == 1) & p.in_range(xyzi)
        draw = np.random.default_rng([206, f, 941]).choice(131072, 512, replace=False)
        indices = np.flatnonzero(normal & np.isin(slots - start, draw))
    else:
        allowed = np.flatnonzero(labels >= 0)
        rng = np.random.default_rng([206, s, f, 3521])
        count = min(len(allowed), 2048) if s == 201 else 2048
        indices = rng.choice(allowed, count, replace=False)
    if not len(indices) or len(np.unique(indices)) != len(indices):
        raise ValueError("Invalid normal identities")
    return xyzi, indices, slots[indices], labels, instance, source, annotation


def sensor_version(*extra):
    """Tie reusable intermediates to the frozen measurements and their actual inputs."""
    parts = (
        excess,
        normalized_numpy,
        neighbors,
        recovered_rows,
        NormalMemory,
        face_cells,
        neighbor_index,
        Sensor,
        *extra,
    )
    code = "".join(inspect.getsource(part) for part in parts)
    return dict(
        preparation=p.extraction_version(),
        input=p.digest(INITIAL),
        implementation=hashlib.sha256(code.encode()).hexdigest(),
        chunk=CHUNK,
    )


def normal_version():
    return dict(
        sensor_version(
            normal_partitions, normal_points, gather, edge_features, region_relation
        ),
        enrollment=list(ENROLLMENT),
        operating=OPERATING,
        fields=list(INPUTS),
    )


def disk_save(values, path):
    temporary = path.with_suffix(".partial.pt")
    torch.save(values, temporary)
    temporary.replace(path)


@torch.inference_mode()
def collect_normal():
    """Cache only sampled targets. Never read validation or fit on transfer rows."""
    weights, _, _ = load_model(INITIAL)
    sensor = Sensor(p.FrozenHost(), weights).cuda().eval()
    version = normal_version()
    OBSERVATIONS.mkdir(exist_ok=True)
    p.disk_check(3_000_000_000)
    start = time.monotonic()
    for part, keys in normal_partitions().items():
        total = 0
        for i, key in enumerate(keys):
            xyzi, idx, slots, classes, instances, source, annotation = normal_points(
                key, part == "calibration"
            )
            path = OBSERVATIONS / f"{key[0]}-{key[1]}.pt"
            meta = dict(key=key, version=version, source=source, annotation=annotation)
            if path.exists():
                old = torch.load(path, map_location="cpu", weights_only=True)
                if old["meta"] != meta or not np.array_equal(
                    old["data"]["slot"].numpy(), slots
                ):
                    raise ValueError(f"Stale normal features {key}")
            else:
                graph = (
                    None if part == "calibration" else neighbor_index(xyzi[:, :3], idx)
                )
                z = sensor.observe(xyzi, idx, graph=graph)
                data = gather(z, slice(None))
                if graph is not None:
                    ids, distances = graph
                    valid, related = region_relation(
                        classes, instances, ids[:, :1], ids[:, 1:]
                    )
                    target = np.where(
                        valid & (distances[:, 1:] <= 1), related, -1
                    ).astype(np.int8)
                    data.update(
                        edges=z["edges"],
                        relation=torch.from_numpy(target),
                        nearby=torch.from_numpy(distances[:, 1:] <= 1),
                    )
                data.update(
                    semantic=z["semantic"],
                    confidence=z["confidence"],
                    slot=torch.from_numpy(slots),
                    label=torch.from_numpy(classes[idx]),
                    frame=torch.full((len(slots),), key[1]),
                )
                if not all(v.isfinite().all() for v in data.values()):
                    raise ValueError(f"Invalid observed features for {key}")
                disk_save(
                    dict(meta=meta, data={k: v.cpu() for k, v in data.items()}), path
                )
            total += len(slots)
            if (i + 1) % 40 == 0 or i + 1 == len(keys):
                p.disk_check(150_000_000)
                print(
                    f"{part} {i + 1}/{len(keys)}, {total} returns, "
                    f"{time.monotonic() - start:.1f}s since start, "
                    f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                    flush=True,
                )
        if part == "calibration" and total != 17953:
            raise ValueError("Historical support calibration sample changed")


def normal_data(part, *, relations=False):
    keys = normal_partitions()[part]
    version = normal_version()
    batches = []
    for key in keys:
        path = OBSERVATIONS / f"{key[0]}-{key[1]}.pt"
        obs = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        meta = obs["meta"]
        if meta["key"] != key or meta["version"] != version:
            raise ValueError(f"Stale features for {key}")
        if key in p.STU_RECORDS:
            if meta["annotation"] != p.STU_RECORDS[key][2] or (
                p.STU_RECORDS[key][0] == 131072
                and meta["source"] != p.STU_RECORDS[key][1]
            ):
                raise ValueError("Different normal scan or annotation")
        batches.append(obs["data"])
    fields = (
        ("edges", "nearby", "relation", "frame")
        if relations
        else (*INPUTS, "tokens", "frame", "semantic", "confidence", "label", "slot")
    )
    return {k: torch.cat([b[k] for b in batches]).cuda() for k in fields}


LOSSES = (
    "feature_error",
    "shape_loss",
    "joint_loss",
    "a_base",
    "g_base",
    "a_loss",
    "g_loss",
)
PAIRED = INITIAL.parent / "paired"
REGIONS = INITIAL.parent / "regions"


@torch.no_grad()
def fit_prior(net, data):
    """Smoothed frequencies of the actual opposite marginal IDs on training frames."""
    bands = np.searchsorted(BANDS, data["range"].cpu().numpy(), side="right")
    for i, name in enumerate(("g", "a")):
        ids = data[name + "_ids"].cpu().numpy()
        counts = np.bincount((bands[:, None] * NREF + ids).ravel(), minlength=4 * NREF)
        histogram = counts.reshape(4, NREF) + 1
        net.marginal[i].copy_(
            torch.from_numpy(np.log(histogram / histogram.sum(1, keepdims=True)))
        )


def calibration(measured, names):
    values = np.stack([measured[k].cpu().numpy() for k in names], axis=1)
    limits = np.quantile(values, [0.25, 0.5, 0.75, 0.99], axis=0).T
    if not np.isfinite(limits).all() or np.any(limits[:, 2] <= limits[:, 0]):
        raise ArithmeticError("Degenerate normal evidence calibration")
    return torch.from_numpy(limits)


@torch.inference_mode()
def calibration_values(net, data):
    """Reproduce the two different FP32 layouts of the archived normal fits.

    The regression and scene fits processed all eligible draws together. The
    local-shape fit queried posterior weights separately inside each frame.
    Matrix products can round differently from deployment in 8192-row blocks.
    """
    values = net(gather(data, slice(None)))
    sizes = torch.unique_consecutive(data["frame"], return_counts=True)[1].tolist()
    local = []
    start = 0
    for size in sizes:
        stop = start + size
        local.append(net(gather(data, slice(start, stop)))["shape_surprise"])
        start = stop
    values["shape_surprise"] = torch.cat(local)
    return values


@torch.inference_mode()
def audit_initial(net, data):
    """Check the original calibration sample and the new zero contribution."""
    y = calibration_values(net, data)
    for k in ("a_change", "g_change", "cross_surprise"):
        if torch.count_nonzero(y[k]):
            raise ValueError(f"Untrained comparison changed scores: {k}")
    q = calibration(y, MEASUREMENTS[:3])
    print(
        f"Recovered calibration from {len(data['local'])} observations: {q.tolist()}",
        flush=True,
    )
    torch.testing.assert_close(q, net.quantiles[:3].cpu(), rtol=0, atol=0)


@torch.inference_mode()
def mask_test(net, data):
    """Changing a withheld input with all target identities fixed cannot affect its forecast."""
    batch = gather(data, slice(0, 1024))
    y = net(batch)
    for name, block in (("a", slice(None, 48)), ("g", slice(48, None))):
        feature = batch["feature"].clone()
        feature[:, block] = 0
        changed = net(dict(batch, feature=feature))
        for suffix in ("_loss", "_base", "_event", "_base_event"):
            k = name + suffix
            torch.testing.assert_close(y[k], changed[k], rtol=0, atol=0)
        other = "g" if name == "a" else "a"
        if torch.equal(y[other + "_loss"], changed[other + "_loss"]):
            raise ValueError("Trained query ignored its visible feature")


@torch.inference_mode()
def normal_report(net, data, *, forecasts=None):
    y = measure(net, data) if forecasts is None else forecasts
    row = {k: float(v.double().mean()) for k, v in y.items()}
    row["rows"] = len(data["feature"])
    row["objective"] = sum(row[k] for k in LOSSES)
    if forecasts is None:
        return row
    for name, key, q in zip("ECLU", MEASUREMENTS, net.quantiles):
        row[name + "_rate"] = float((y[key] > q[3]).double().mean())
    # This intervention is only a held-out dependence check. It never supplies
    # a training pair or an unknown label. Range, frame and coarse host identity
    # are identical for each donor. A singleton has no matched comparison.
    groups = (
        torch.stack(
            (
                data["frame"],
                data["semantic"],
                torch.bucketize(
                    data["range"], data["range"].new_tensor(BANDS), right=True
                ),
            ),
            dim=1,
        )
        .cpu()
        .numpy()
    )
    _, inverse = np.unique(groups, axis=0, return_inverse=True)
    indices = np.argsort(inverse, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(inverse[indices])) + 1, len(indices)]
    donor = np.arange(len(indices))
    rng = np.random.default_rng(206)
    for low, high in zip(edges[:-1], edges[1:]):
        if high - low > 1:
            group = rng.permutation(indices[low:high])
            donor[group] = np.roll(group, 1)
    valid = torch.as_tensor(donor != np.arange(len(donor)), device=data["frame"].device)
    alternative = measure(net, dict(data, feature=data["feature"][donor]))
    row["matched_rows"] = int(valid.sum())
    for name in ("a", "g"):
        for suffix in ("loss", "event"):
            k = f"{name}_{suffix}"
            row[k + "_donor_cost"] = float(
                (alternative[k] - y[k])[valid].double().mean()
            )
        row[name + "_improved"] = float((y[name + "_change"] < 0).double().mean())
    return row


def forecast_differences(data, aligned, permuted):
    """Descriptive paired intervals over consecutive blocks of four sampled frames."""
    _, frame = np.unique(data["frame"].cpu().numpy(), return_inverse=True)
    block = frame // 4
    counts = np.bincount(block)
    n = len(counts)
    draws = np.random.default_rng(206).multinomial(n, np.full(n, 1 / n), size=1000)
    result = {}
    for target in ("a", "g"):
        for metric, baseline in (("loss", "base"), ("event", "base_event")):
            name = target + "_" + metric
            for source, other in (
                ("context", aligned[target + "_" + baseline]),
                ("permuted", permuted[name]),
            ):
                difference = (aligned[name].double() - other.double()).cpu().numpy()
                total = np.bincount(block, weights=difference)
                distribution = (draws @ total) / (draws @ counts)
                result[f"{name}_minus_{source}"] = dict(
                    mean=float(difference.mean()),
                    interval=np.quantile(distribution, [0.025, 0.975]).tolist(),
                )
    return result


def batches(n, steps, batch_size):
    """One stream of random permutations shared by all matched variants."""
    if n % batch_size:
        raise ValueError("Expected whole batches on fitting data")
    rng = np.random.default_rng(206)
    for _ in range(math.ceil(steps * batch_size / n)):
        order = torch.from_numpy(rng.permutation(n)).cuda()
        yield from order.split(batch_size)


def fit():
    """Train scene and visible queries. A control shares the identical scene optimization."""
    from copy import deepcopy

    if PAIRED.exists():
        raise FileExistsError(PAIRED)
    weights, net, _ = load_model(INITIAL)
    train = normal_data("train")
    selection = normal_data("selection")
    diagnostic = normal_data("diagnostic")
    calib = normal_data("calibration")
    audit_initial(net, calib)
    baseline = {
        k: normal_report(net, data)
        for k, data in (("selection", selection), ("diagnostic", diagnostic))
    }
    fit_prior(net, train)
    control = deepcopy(net.query)
    order = torch.from_numpy(np.random.default_rng(206).permutation(NREF)).cuda()
    net.region.requires_grad_(False)
    opt = torch.optim.Adam([*net.parameters(), *control.parameters()], lr=0.001)
    start = time.monotonic()
    history = {}
    best = None
    stream = batches(len(train["local"]), max(p.UPDATES), 1024)
    for step in range(max(p.UPDATES) + 1):
        if step:
            net.train()
            opt.zero_grad(set_to_none=True)
            y = net(gather(train, next(stream)), control=(control, order))
            loss = sum(y[k].mean() for k in (*LOSSES, "a_control", "g_control"))
            loss.backward()
            opt.step()
        if step not in p.UPDATES:
            continue
        net.eval()
        sel = normal_report(net, selection)
        diag = normal_report(net, diagnostic)
        if not math.isfinite(sel["objective"] + diag["objective"]):
            raise ArithmeticError(f"Nonfinite normal loss at {step}")
        history[step] = dict(
            selection=sel, diagnostic=diag, seconds=time.monotonic() - start
        )
        print(
            f"Update {step} selection {sel['objective']:.7f}, "
            f"diagnostic A and G changes {diag['a_change']:.5f}, {diag['g_change']:.5f}, "
            f"elapsed {history[step]['seconds']:.1f}s",
            flush=True,
        )
        if (
            best is None
            or sel["objective"] < history[best[0]]["selection"]["objective"]
        ):
            best = (step, deepcopy(net), deepcopy(control))
    step, fitted, other_query = best
    row = dict(
        initial=baseline,
        checkpoints=history,
        selected=step,
        train_rows=len(train["local"]),
        calibration_rows=len(calib["local"]),
    )
    PAIRED.mkdir(parents=True)
    path = PAIRED / "normal.json"
    p.write_json(path, row)
    if not step:
        print("No normal selection improvement. Retain the original initializer.")
        return
    other = deepcopy(fitted)
    other.query.load_state_dict(other_query.state_dict())
    other.order.copy_(order)
    transfer = normal_data("transfer")
    baseline["transfer"] = normal_report(load_model(INITIAL)[1], transfer)
    reports = {name: {} for name in ("aligned", "permuted")}
    subsets = {"selection": selection, "diagnostic": diagnostic, "transfer": transfer}
    for name, model in (("aligned", fitted), ("permuted", other)):
        mask_test(model, diagnostic)
        model.quantiles.copy_(
            calibration(calibration_values(model, calib), MEASUREMENTS)
        )
        model.quantiles[3, 3].clamp_(min=0)
        row[name] = dict(quantiles=model.quantiles.tolist())
        for part, data in subsets.items():
            values = measure(model, data)
            reports[name][part] = values
            row[name][part] = normal_report(model, data, forecasts=values)
        save_model(PAIRED / f"{name}.pt", weights, model, "paired")
        d = row[name]["diagnostic"]
        print(
            f"{name} normal diagnostic A and G changes {d['a_change']:.5f}, {d['g_change']:.5f}"
        )
    row["normal_contrasts"] = {
        part: forecast_differences(
            data, reports["aligned"][part], reports["permuted"][part]
        )
        for part, data in subsets.items()
    }
    row["removals"] = {}
    for component, keys in (
        ("face_attention", ("mix",)),
        ("row_projections", ("keys", "values")),
    ):
        reduced = deepcopy(fitted)
        with torch.no_grad():
            for key in keys:
                getattr(reduced, key).zero_()
        row["removals"][component] = {
            k: normal_report(reduced, data) for k, data in subsets.items()
        }
    row.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(path, row)
    print(
        f"Normal selection {step}, training and controls {row['seconds']:.1f}s, "
        f"peak {row['peak_gpu_bytes'] / 1e9:.2f} GB",
        flush=True,
    )


@torch.inference_mode()
def region_report(model, data):
    outputs = torch.cat(
        [
            model(x, m)
            for x, m in zip(data["edges"].split(CHUNK), data["nearby"].split(CHUNK))
        ]
    )
    p = outputs.clamp(0, 1)
    y = data["relation"]
    valid = y >= 0
    residual = (p[valid] - y[valid][:, None]).double()
    return dict(
        pairs=int(valid.sum()),
        boundaries=int((y == 0).sum()),
        brier=float(residual.square().mean()),
        by_prior=residual.square().mean(0).tolist(),
        across=p[y == 0].double().mean(0).tolist(),
        within=p[y == 1].double().mean(0).tolist(),
        hard_error=(((p[valid] >= 0.5) != y[valid][:, None]).double().mean(0)).tolist(),
    )


def fit_regions():
    """Fit region relations under two initial masks with identical batches."""
    from copy import deepcopy

    if REGIONS.exists():
        raise FileExistsError(REGIONS)
    parent = PAIRED / "aligned.pt"
    weights, net, mode = load_model(parent)
    train = normal_data("train", relations=True)
    selection = normal_data("selection", relations=True)
    diagnostic = normal_data("diagnostic", relations=True)
    initial = net.region
    start = time.monotonic()
    valid = train["relation"] >= 0
    values = train["edges"][valid].double()
    std, mean = torch.std_mean(values, dim=0)
    initial.center.copy_(mean)
    initial.scale.copy_(std.clamp_min(1e-6))
    del values
    pointwise = deepcopy(initial)
    pointwise.context.zero_()
    models = {"attention": initial, "individual": pointwise}
    opt = torch.optim.Adam(
        [p for m in models.values() for p in m.parameters()], lr=0.001
    )
    stream = batches(len(valid), max(p.UPDATES), 1024)
    history = {}
    best = None
    for step in range(max(p.UPDATES) + 1):
        if step:
            idx = next(stream)
            x, nearby, truth = (train[k][idx] for k in ("edges", "nearby", "relation"))
            mask = truth >= 0
            opt.zero_grad(set_to_none=True)
            loss = 0
            for model in models.values():
                # The unclipped squared loss gives a gradient at a wrong hard
                # assignment. Deployment projects the conditional mean to [0, 1].
                residual = model(x, nearby) - truth.unsqueeze(2)
                loss = loss + (residual.square() * mask.unsqueeze(2)).sum() / (
                    2 * mask.sum()
                )
            loss.backward()
            opt.step()
        if step not in p.UPDATES:
            continue
        item = {
            name: dict(
                selection=region_report(model, selection),
                diagnostic=region_report(model, diagnostic),
            )
            for name, model in models.items()
        }
        history[step] = item
        error = item["attention"]["selection"]["brier"]
        if not math.isfinite(error):
            raise ArithmeticError("Nonfinite region objective")
        print(
            f"Update {step}, selection Brier {error:.8f}, "
            f"individual {item['individual']['selection']['brier']:.8f} "
            f"in {time.monotonic() - start:.1f}s",
            flush=True,
        )
        if best is None or error < best[1]:
            best = step, error, deepcopy(models)
    step, _, selected = best
    transfer = normal_data("transfer", relations=True)
    result = dict(
        parent=p.digest(parent),
        updates=history,
        selected=step,
        train_pairs=int(valid.sum()),
        train_boundaries=int((train["relation"] == 0).sum()),
    )
    result["transfer"] = {"initial": region_report(RegionAttention().cuda(), transfer)}
    REGIONS.mkdir()
    for name, model in selected.items():
        result["transfer"][name] = region_report(model, transfer)
        net.region = model
        save_model(REGIONS / f"{name}.pt", weights, net, mode)
    result.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(REGIONS / "normal.json", result)
    print(f"Selected {step}, peak {result['peak_gpu_bytes'] / 1e9:.2f} GB", flush=True)


def check_region_parent(network, parent):
    state = parent.state_dict()
    for key, value in network.state_dict().items():
        if not key.startswith("region.") and not torch.equal(state[key], value):
            raise ValueError(f"Spatial comparison changed {key}")


def score_with_parent(model, directory, checkpoint):
    """Share sensor and query measurements for locked models and readout interventions."""
    if (
        directory.resolve() != REGIONS
        or checkpoint.resolve() != REGIONS / "attention.pt"
    ):
        raise ValueError("The paired export is defined for the fitted region model")
    weights, parent, mode = load_model(PAIRED / "aligned.pt")
    check_region_parent(model.network, parent)
    if mode != model.mode or any(
        not torch.equal(model.sensor.weights[k], v) for k, v in weights.items()
    ):
        raise ValueError("Unmatched readout or sensor")
    exports = {"paired": mode, "context": "additive", "context-max": "maximum"}
    state = directory / "prediction.json"
    i = json.loads(state.read_text())["scans"] if state.exists() else 0
    n = sum(p.STU_RECORDS[k][0] for k in p.VALIDATION)
    offset = sum(p.STU_RECORDS[k][0] for k in p.VALIDATION[:i])
    p.disk_check(4 * (1 + len(exports)) * (n - offset) + 150_000_000)
    companion = {}
    for name in exports:
        folder = directory.parent / name
        folder.mkdir(exist_ok=True)
        if (folder / "scores.npy").exists():
            raise FileExistsError(folder)
        companion[name] = np.lib.format.open_memmap(
            folder / "scores.partial.npy",
            "r+" if i else "w+",
            dtype=np.float32,
            shape=(n,),
        )

    def predict(x):
        nonlocal i, offset
        trace = {}
        primary = model.predict(x, trace=trace)
        slots, space = trace["slots"], trace["space"]
        # Only the two reductions differ between the three parent readouts.
        membership = parent.region.memberships(trace, x[slots], space)
        trace["A"] = pool_appearance(trace["scaled"], membership, space)
        for name, read in exports.items():
            _, score = readout(trace, space, read, membership)
            if not np.isfinite(score).all():
                raise ValueError(f"Invalid {name} scores")
            output = companion[name]
            output[offset : offset + len(x)] = 0
            output[offset + slots] = score
        i += 1
        offset += len(x)
        if i % 25 == 0 or i == len(p.VALIDATION):
            for output in companion.values():
                output.flush()
            if i % 250 == 0:
                p.disk_check(4 * (1 + len(exports)) * (n - offset))
        return primary

    p.score_validation(predict, directory, checkpoint)
    if offset != n:
        raise ValueError("Parent prediction length changed")
    for name, output in companion.items():
        folder = directory.parent / name
        output.flush()
        (folder / "scores.partial.npy").replace(folder / "scores.npy")
        p.write_json(
            folder / "prediction.json",
            dict(
                scans=i,
                model=dict(
                    checkpoint=p.digest(PAIRED / "aligned.pt"),
                    program=p.digest(__file__),
                    environment=p.digest(p.__file__),
                    pilot=False,
                ),
                readout=exports[name],
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("initialize", "collect", "fit", "regions", "score")
    )
    parser.add_argument("--include-parent", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    p.configure_runtime()
    if args.action == "initialize":
        return initialize()
    if args.action == "collect":
        return collect_normal()
    if args.action == "regions":
        return fit_regions()
    if args.action == "fit":
        return fit()
    if args.checkpoint is None or args.directory is None:
        parser.error("Scoring requires --checkpoint and --directory")
    model = ATGFormer(args.checkpoint)
    if args.include_parent:
        return score_with_parent(model, args.directory, args.checkpoint)
    p.score_validation(model.predict, args.directory, args.checkpoint)


if __name__ == "__main__":
    main()
