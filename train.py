"""ATGFormer for single-scan LiDAR anomaly segmentation.

ATGFormer learns a single energy on native returns. FrozenATG and the
fixed-measurement experiments provide the matched scientific controls.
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
from torch.utils.checkpoint import checkpoint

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


class SurfaceAttention:
    """Fit local donor weights against later geometry, with no score targets."""

    def __init__(self, name):
        self.name = name
        self.scaling = None

    def features(self, data):
        if self.name == "constant":
            shape = (*data["eligible"].shape, 0)
            return np.empty(shape, np.float64)
        e = data["edges"].astype(np.float64)
        if self.name == "physical":
            return e[:, :, :8]
        if self.name == "moments":
            e = e[:, :, :8]
        elif self.name != "full":
            raise ValueError(self.name)
        return np.concatenate([e, data["angular"]], axis=-1)

    @staticmethod
    def probabilities(x, valid, theta):
        # The query itself always has unnormalized mass one.
        field = np.where(valid, x @ theta[1:] + theta[0], -np.inf)
        shift = np.maximum(field.max(axis=1, keepdims=True), 0)
        w = np.exp(field - shift)
        return w / (np.exp(-shift) + w.sum(1, keepdims=True))

    def fit(self, data):
        from scipy.optimize import minimize

        x = self.features(data)
        valid = data["eligible"]
        if x.shape[-1]:
            samples = x[valid]
            self.scaling = (samples.mean(0), samples.std(0).clip(min=1e-8))
            del samples
            x -= self.scaling[0]
            x /= self.scaling[1]
        m = data["measures"]
        delta = m[:, 1:] - m[:, :1]
        target = data["after"] - m[:, 0]

        def loss(theta):
            w = self.probabilities(x, valid, theta)
            mean = np.einsum("bn,bni->bi", w, delta)
            residual = mean - target
            # The derivative of a softmax mean wrt logit j is p_j(x_j - mean).
            grad = np.einsum("bi,bni->bn", residual, delta)
            grad -= (residual * mean).sum(1, keepdims=True)
            grad *= (2 / len(w)) * w
            dx = np.r_[grad.sum(), np.einsum("bn,bnk->k", grad, x)]
            penalty = theta[1:] * 1e-6
            dx[1:] += 2 * penalty
            value = np.square(residual).sum() / len(w) + penalty @ theta[1:]
            return value, dx

        initial = np.zeros(1 + x.shape[-1])
        probe = np.linspace(-0.2, 0.2, len(initial))
        step = 1e-5 * probe
        direct = (loss(step)[0] - loss(-step)[0]) / 2e-5
        np.testing.assert_allclose(
            loss(initial)[1] @ probe, direct, atol=1e-10, rtol=1e-6
        )
        fit = minimize(
            loss,
            initial,
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1e-12, gtol=1e-8, maxiter=300),
        )
        if not fit.success or not np.isfinite(fit.fun):
            raise ArithmeticError(f"Surface fit {self.name}: {fit.message}")
        self.theta = fit.x
        result = dict(
            iterations=int(fit.nit),
            objective=float(fit.fun),
            gradient=float(np.max(abs(fit.jac))),
            theta=self.theta.tolist(),
        )
        if self.scaling is not None:
            result["mean"], result["scale"] = (v.tolist() for v in self.scaling)
        return result

    def weights(self, data):
        x = self.features(data)
        if self.scaling is not None:
            x = (x - self.scaling[0]) / self.scaling[1]
        return self.probabilities(x, data["eligible"], self.theta)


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

    def forward(self, edges, nearby, scene=None):
        """Predict two conditional means. Clamp only for deployment and evaluation."""
        x = (edges - self.center) / self.scale
        if scene is not None:
            x = x + scene[:, None, :]
        x = x * nearby.unsqueeze(-1)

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
        scene = data.get("region_context")
        parts = []
        for start in range(0, len(edges), CHUNK):
            sl = slice(start, start + CHUNK)
            parts.append(
                self(edges[sl], valid[sl], None if scene is None else scene[sl])
            )
        probability = torch.cat(parts)
        probability = probability.clamp(0, 1) * valid[:, :, None]
        return F.pad(probability, (0, 0, 1, 0), value=1.0)


class Scene(nn.Module):
    """Shared scene query, absolute center forecast and observed-set likelihoods."""

    def __init__(self, channels):
        super().__init__()
        if channels:
            self.region = RegionAttention()
            self.register_buffer(
                "quantiles", torch.zeros(channels, 4, dtype=torch.float64)
            )
        self.stem = nn.Linear(41, 64)
        self.scene = nn.Linear(64, NREF)
        self.ridge = nn.Parameter(torch.zeros(40, 112))
        self.bias = nn.Parameter(torch.zeros(112))
        self.register_buffer("rows", torch.zeros(NREF, 112))
        self.register_buffer("prior", torch.zeros(4, NREF))
        self.register_buffer("local_prior", torch.zeros(4, 76))
        self.register_buffer("local_table", torch.zeros(4, NREF, 76))
        # The shared scene projection gives each face token a meaningful basis.
        # Distinct positions retain the signed direction and the cell width.
        self.position = nn.Parameter(torch.eye(12, 64))
        self.mix = nn.Parameter(torch.zeros(64, 64))
        self.keys = nn.Parameter(torch.zeros(112, 64))
        self.values = nn.Parameter(torch.zeros(112, 112))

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

    def scene_distribution(self, data):
        n, r = data["context"], data["range"]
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
        return band, seen, hidden, prior, logits

    def explain(
        self,
        data,
        expected,
        band,
        prior,
        logits,
        center,
        *,
        update=None,
        shape=None,
        alternative=None,
    ):
        """The same event and row factors enter both terms of the odds ratio."""
        refs, local = data["reference_ids"], data["local"]
        selected = logits.gather(1, refs)
        base = prior.gather(1, refs)
        logp = logits.log_softmax(1).gather(1, refs)
        joint_loss = -logp.mean(1)
        joint_event = -torch.logsumexp(logp, 1)
        if update is not None:
            selected = selected + update
            base = base + update
            logp = logp + update
        surprise = torch.logsumexp(base, 1) - torch.logsumexp(logp, 1)
        if shape is None:
            shape = self.local_table[band[:, None], refs, local[:, None]]
        likelihood = (shape * selected.softmax(1)).sum(1)
        if alternative is not None:
            # Each set has a center mass and an average scene-to-prior ratio.
            # Divide the summed ratio by the inside ratio before taking logs
            # to keep the original FP32 reduction exact at unit retention.
            retain, outside_cost, outside_likelihood = alternative
            other = (1 - retain) * (surprise - outside_cost).exp()
            mass = retain + other
            surprise = surprise - mass.log()
            likelihood = torch.lerp(likelihood, outside_likelihood, other / mass)
        shape_loss = -likelihood.log()
        if expected is None:
            expected = data["context"] @ self.ridge + self.bias
        estimate = expected + center @ self.values
        error = (data["feature"] - estimate).square().sum(1)
        return dict(
            feature_error=error,
            reference_surprise=surprise,
            shape_surprise=self.local_prior[band, local].log() + shape_loss,
            joint_loss=joint_loss,
            joint_event=joint_event,
            shape_loss=shape_loss,
        )


class TemplateAttention(Scene):
    """One scene query and two conditional queries into a paired dictionary.

    N contains only surrounding cells. The scene branch predicts the center
    and a distribution over joint reference identities. Each directional
    branch sees N and just one central feature, then scores held-out matches.
    """

    def __init__(self):
        super().__init__(4)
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
        x = data["feature"]
        band, seen, hidden, prior, logits = self.scene_distribution(data)
        center = logits.softmax(1) @ self.rows
        y = self.explain(data, expected, band, prior, logits, center)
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


class ObservationAttention(Scene):
    """A row predicts local shape and contributes to the region query."""

    def __init__(self, codes):
        super().__init__(3)
        self.shape = nn.Parameter(torch.zeros(112, codes))
        self.region_input = nn.Parameter(torch.zeros(112, 16))

    @torch.no_grad()
    def inherit(self, parent):
        """Copy every common parameter directly. No directional head is deployed."""
        old = parent.state_dict()
        for name, tensor in self.state_dict().items():
            if name in old:
                src = old[name][:3] if name == "quantiles" else old[name]
                tensor.copy_(src)
        if self.local_table[:, :, : self.shape.shape[1]].min() <= 0:
            raise ValueError("Missing local emissions")

    def shape_table(self, z):
        base = self.local_table[:, :, : self.shape.shape[1]]
        # A normalized logit tilt relative to the original probability law.
        # The ratio is exactly 1 when the projection is zero, including all
        # original FP32 rounding in the historical local table.
        before = base.log()
        ratio = (before + z @ self.shape).log_softmax(-1) - before.log_softmax(-1)
        return base * ratio.exp()


class SharedAttention(ObservationAttention):
    """One scene query generates joint, A, G, shape and region predictions.

    The control draws an independent latent row for each observed stream.
    A unit-weight uniform draw from each measured four-entry set is the
    target distribution. Each observation thus contributes sixteen pairs.
    """

    def __init__(self, codes, *, shared=True):
        super().__init__(codes)
        self.shared = shared
        self.register_buffer("profiles", torch.zeros(2, NREF, NREF))
        self.strength = nn.Parameter(torch.zeros(2))
        self.appearance = nn.Parameter(torch.zeros(112, 48))
        self.geometry = nn.Parameter(torch.zeros(112, 64))

    def laws(self):
        """Two trainable row distributions and a range-specific shape law."""
        z = (self.rows - self.rows.mean(0)) / self.rows.std(0).clamp_min(1e-6)
        result = []
        for i, (w, key) in enumerate(
            ((self.appearance, z[:, :48]), (self.geometry, z[:, 48:]))
        ):
            change = (z @ w) @ key.T / math.sqrt(key.shape[1])
            logits = self.strength[i] * self.profiles[i] + change
            result.append(logits.softmax(1).T.contiguous())
        return *result, self.shape_table(z)

    def forward(self, data, expected=None, *, laws=None, report=False, condition=None):
        band, _, _, prior, logits = self.scene_distribution(data)
        pi = logits.softmax(1)
        center = pi @ self.rows
        a, g, local_table = self.laws() if laws is None else laws
        ids = data["reference_ids"]
        update = None
        coupled = self.shared if condition is None else condition
        if coupled:
            # Restrict only the posterior, never the absolute distance. Divide
            # each set mass by its value under a uniform law. The constant
            # cancels from both ratios and produces an exact initial zero.
            update = 0
            for key, table in (("a_ids", a), ("g_ids", g)):
                k = table[data[key][:, :, None], ids[:, None, :]].sum(1)
                update = update + (k * (NREF / 4)).log()
        shape = local_table[band[:, None], ids, data["local"][:, None]]
        y = self.explain(
            data, expected, band, prior, logits, center, update=update, shape=shape
        )
        y["region_context"] = center @ self.region_input
        if report:
            # Full marginals of a 512 x 512 probability law evaluated at the
            # two four-element target sets, without a dense matrix per point.
            av = a[data["a_ids"]]
            gv = g[data["g_ids"]]
            pa = av @ pi.unsqueeze(2)
            pg = gv @ pi.unsqueeze(2)
            shared = (av * pi[:, None, :]) @ gv.transpose(1, 2)
            independent = pa * pg.transpose(1, 2)
            for k, prob in (("shared", shared), ("independent", independent)):
                y[k + "_loss"] = -prob.log().mean((1, 2))
                y[k + "_event"] = -prob.sum((1, 2)).log()
            y["pair_loss"] = y["shared_loss" if self.shared else "independent_loss"]
        return y


class RetentionAttention(ObservationAttention):
    """Predict a real later match from the first center and its surrounding cells.

    The detector retains all distances and ordered IDs. The two queries change
    the mass allocated within and outside the original set for C and L only.
    """

    controls = ("constant", "fixed-set")

    def __init__(self, codes):
        super().__init__(codes)
        self.register_buffer("location", torch.zeros(125))
        self.register_buffer("scale", torch.ones(125))
        self.register_buffer("average", torch.ones(()))
        self.register_buffer("control_limits", self.quantiles.repeat(2, 1, 1))
        self.release = nn.Parameter(torch.zeros(()))
        self.retention_weight = nn.Parameter(torch.zeros(125))
        self.retention_bias = nn.Parameter(torch.zeros(()))
        self.inside = nn.Parameter(torch.zeros(125, 112))
        self.outside = nn.Parameter(torch.zeros(125, 112))

    def covariates(self, data):
        ids = data["reference_ids"]
        rows = self.rows[ids]
        fields = [data["range"][:, None].log1p()]
        for k, section in (("a_ids", slice(0, 48)), ("g_ids", slice(48, 112))):
            x = data["feature"][:, section]
            r = rows[:, :, section]
            d = (x[:, None] - r).square().sum(2)
            scatter = (
                (r - r.mean(1, keepdim=True)).square().sum(2).mean(1, keepdim=True)
            )
            share = (
                (ids[:, :, None] == data[k][:, None, :])
                .any(2)
                .to(x.dtype)
                .mean(1, keepdim=True)
            )
            fields.extend((x, d, scatter, share))
        return torch.cat(fields, dim=1)

    def laws(self):
        z = (self.rows - self.rows.mean(0)) / self.rows.std(0).clamp_min(1e-6)
        return z, self.shape_table(z)

    def query(self, data, z, control):
        x = (self.covariates(data) - self.location) / self.scale
        # A learned nonnegative release gives exactly unit retention before
        # fitting. The derivative at zero is nonzero even for the first pair.
        release = -torch.expm1(-self.release)
        keep = 1 - release * torch.sigmoid(
            -(x @ self.retention_weight + self.retention_bias)
        )
        ids = data["reference_ids"]
        inner = ((x @ self.inside)[:, None, :] * z[ids]).sum(2) / math.sqrt(112)
        outer = ((x @ self.outside) @ z.T) / math.sqrt(112)
        if control == "constant":
            keep = self.average.expand_as(keep)
        elif control == "fixed-set":
            keep = torch.ones_like(keep)
            inner = torch.zeros_like(inner)
            outer = torch.zeros_like(outer)
        elif control is not None:
            raise ValueError(f"Unknown control {control}")
        return keep, inner, outer.scatter(1, ids, -torch.inf)

    def forward(self, data, expected=None, *, laws=None, control=None):
        band, _, _, prior, logits = self.scene_distribution(data)
        center = logits.softmax(1) @ self.rows
        z, table = self.laws() if laws is None else laws
        keep, inside, outside = self.query(data, z, control)
        selected = logits + outside
        cost = torch.logsumexp(prior + outside, 1) - torch.logsumexp(
            logits.log_softmax(1) + outside, 1
        )
        # This is the observed code's column across all 512 rows.
        column = table[band, :, data["local"]]
        likelihood = (selected.softmax(1) * column).sum(1)
        shape = column.gather(1, data["reference_ids"])
        y = self.explain(
            data,
            expected,
            band,
            prior,
            logits,
            center,
            update=inside,
            shape=shape,
            alternative=(keep, cost, likelihood),
        )
        y["region_context"] = center @ self.region_input
        y["retention"] = keep
        return y

    def forecast(self, data, later, *, control=None, report=False):
        """Supervise two predictors without reading the later scan as an input."""
        _, _, _, prior, logits = self.scene_distribution(data)
        z, _ = self.laws()
        keep, inside, outside = self.query(data, z, control)
        ids = data["reference_ids"]
        match = later[:, :, None] == ids[:, None, :]
        retained = match.any(2)
        lp_in = (prior.gather(1, ids) + inside).log_softmax(1)
        lp_out = (prior + outside).log_softmax(1)
        selected = torch.where(
            retained, (match * lp_in[:, None, :]).sum(2), lp_out.gather(1, later)
        )
        scene = logits.log_softmax(1)
        losses = dict(
            scene_loss=-scene.gather(1, later).mean(1),
            retention_brier=(keep[:, None] - retained.float()).square().mean(1),
            conditional_loss=-selected.mean(1),
        )
        if report:
            # Keep zero support at initialization. Evaluate in double to
            # distinguish missing support from FP32 softmax underflow.
            k = keep.double()[:, None]
            q = ((1 - k) * lp_out.double().exp()).scatter(
                1, ids, k * lp_in.double().exp()
            )
            p = scene.double().exp()
            post = q * p / prior.double().exp()
            post = post / post.sum(1, keepdim=True)
            y = retained.double().mean(1)
            losses.update(
                observed=y,
                predicted=keep,
                constant_brier=(self.average - retained.float()).square().mean(1),
            )
            for name, prob in (("center", q), ("product", post), ("scene", p)):
                torch.testing.assert_close(
                    prob.sum(1), torch.ones_like(y), rtol=0, atol=2e-6
                )
                hit = prob.gather(1, later)
                losses[name + "_identity"] = -hit.log().mean(1)
                losses[name + "_set"] = -hit.sum(1).log()
                losses[name + "_zeros"] = (hit == 0).sum(1)
                losses[name + "_mass"] = prob.gather(1, ids).sum(1)
        return losses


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
def measure(network, data, **options):
    """Preserve the original full-scan regression and 8,192-row query layout."""
    expected = data["context"] @ network.ridge + network.bias
    if isinstance(network, ObservationAttention):
        options["laws"] = network.laws()
    parts = []
    for start in range(0, len(expected), CHUNK):
        idx = slice(start, start + CHUNK)
        parts.append(network(gather(data, idx), expected[idx], **options))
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
    a, g, d, e, c, local = (values[k].cpu().numpy() for k in "AGDECL")
    if mode in ("maximum", "paired-maximum"):
        interaction = d + np.maximum(e, np.maximum(c, local))
    else:
        interaction = d + e + c + local
    if mode in ("paired", "paired-maximum"):
        interaction = interaction + values["U"].cpu().numpy()
    if membership is None:
        pooled = space.median(interaction)
    else:
        ids = torch.as_tensor(space.ids, device=membership.device)
        points = torch.as_tensor(interaction, device=membership.device)
        pooled = expected_order(points[ids], membership[:, :, 1]).cpu().numpy()
    return pooled, (a + g + pooled).astype(np.float32)


def support(network, data, **options):
    measured = measure(network, data, **options)
    limits = network.quantiles
    if isinstance(network, RetentionAttention) and options.get("control") is not None:
        limits = network.control_limits[network.controls.index(options["control"])]
    for name, key, q in zip("ECLU", MEASUREMENTS, limits):
        measured[name] = excess(measured[key], q)
    return measured


def save_model(path, weights, network, mode):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    disk_save(
        {
            "sensor": weights,
            "shared": network.shared if isinstance(network, SharedAttention) else None,
            "retention": isinstance(network, RetentionAttention),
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
    if model.get("retention"):
        network = RetentionAttention(int(model["sensor"]["fine_support.count"]))
    elif model.get("shared") is None:
        network = TemplateAttention()
    else:
        network = SharedAttention(
            int(model["sensor"]["fine_support.count"]), shared=model["shared"]
        )
    network.load_state_dict(model["network"], strict=True)
    return model["sensor"], network.cuda().eval(), model["readout"]


class FrozenATG:
    """Deployable detector. The host and sensor are frozen in this experiment."""

    def __init__(self, path):
        weights, self.network, self.mode = load_model(path)
        self.sensor = Sensor(p.FrozenHost(), weights).cuda().eval()

    def pool(self, data, points, space, region, *, mode=None):
        membership = region.memberships(data, points, space)
        data["A"] = pool_appearance(data["scaled"], membership, space)
        return readout(data, space, self.mode if mode is None else mode, membership)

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


ENERGY = INITIAL.parent / "energy"


def retain_memory(function, *inputs):
    """Checkpoint complete views and large sets of queries only during learning."""
    if torch.is_grad_enabled():
        return checkpoint(
            function, *inputs, use_reentrant=False, preserve_rng_state=True
        )
    return function(*inputs)


def cell_tokens(xyz, probability, width):
    """Propagate gradients from occupied neighboring cells to all contributing returns.

    Geometry fixes only the sparse incidence. Reduce sorted native rows in FP64,
    one vote per occupied cell, then expose both the means and all six face tokens.
    """
    cell = np.floor(xyz / width).astype(np.int64)
    cell -= cell.min(0) - 1
    shape = tuple(cell.max(0) + 2)
    keys, back, counts = np.unique(
        np.ravel_multi_index(cell.T, shape), return_inverse=True, return_counts=True
    )
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    target = keys[:, None] + np.column_stack((-stride, stride)).ravel()
    row = np.searchsorted(keys, target).clip(max=len(keys) - 1)
    device = probability.device
    # The CPU segment reduction and serial face sum preserve native addition
    # order. A CUDA reduction changed 32 rounded FP32 values on the first scan.
    order = torch.from_numpy(back.argsort(kind="stable"))
    means = torch.segment_reduce(
        probability.cpu()[order].double(), "mean", lengths=torch.from_numpy(counts)
    )
    used = torch.from_numpy(keys[row] == target)
    tokens = means[torch.from_numpy(row)] * used.unsqueeze(-1)
    n = used.sum(1, keepdim=True)
    design = torch.cat((sum(tokens.unbind(1)) / n.clamp_min(1), n.double() / 6), 1)
    tokens = torch.cat((tokens.float(), used.unsqueeze(-1)), 2)
    return (
        design.float().to(device),
        tokens.to(device),
        torch.as_tensor(back, device=device),
    )


@torch.no_grad()
def nearest_rows(x, keys, k):
    """Only the addresses are discrete. Values are recomputed in the live graph."""
    # FP64 matrix multiplication is much faster than a direct pairwise norm.
    # Bound roundoff in squared distances by a multiple of the dot product
    # error, using 2 |x.k| <= ||x||^2 + ||k||^2. Recheck any possibly tied
    # ranks including the cutoff by direct subtraction and stable bank order.
    a, b = x.square().sum(1), keys.square().sum(1)
    squared = torch.addmm(a[:, None] + b[None], x, keys.T, alpha=-2)
    values, indices = squared.topk(k + 1, dim=1, largest=False, sorted=True)
    bound = 32 * (x.shape[1] + 3) * torch.finfo(x.dtype).eps * (a + b.max())
    uncertain = torch.where((values.diff(dim=1) <= bound[:, None]).any(1))[0]
    ids = indices[:, :k].contiguous()
    if len(uncertain):
        direct = torch.cdist(
            x[uncertain], keys, compute_mode="donot_use_mm_for_euclid_dist"
        )
        ids[uncertain] = torch.argsort(direct, dim=1, stable=True)[:, :k]
    return ids


def row_sum(x):
    """Match NumPy's eight partial sums for 48-D and 64-D FP64 rows."""
    y = sum(x.reshape(len(x), -1, 8).unbind(dim=1))
    y = y[:, ::2] + y[:, 1::2]
    return (y[:, 0] + y[:, 1]) + (y[:, 2] + y[:, 3])


def unit_rows(x):
    v = x.double()
    return (v / row_sum(v.square()).clamp_min(1.0e-24).sqrt()[:, None]).cpu()


class NativeMetric(torch.autograd.Function):
    """BLAS product with its two exact matrix adjoints.

    Use the original NumPy backend on CPU. Torch's 64-by-64 product changes
    the FP64 accumulation order, including with identical normalized inputs.
    """

    @staticmethod
    def forward(ctx, x, matrix):
        ctx.save_for_backward(x, matrix)
        return torch.from_numpy(x.detach().numpy() @ matrix.detach().numpy())

    @staticmethod
    def backward(ctx, gradient):
        x, matrix = ctx.saved_tensors
        return gradient @ matrix.T, x.T @ gradient


def key_distance(query, bank, k):
    idx = nearest_rows(query.to(bank.device), bank, k)[:, -1]
    residual = query - bank[idx].cpu()
    return residual.square().cumsum(1)[:, -1].to(bank.device).sqrt()


def paired_radius(a, b, metric, bank):
    """Preserve FP64 operation order, with autograd through every value.

    The RMS radius uses the exact fourth joint-view neighbor. Its Euclidean
    distance accumulates coordinates serially, while the view difference
    uses the eight-lane reduction. Even the square root followed by a square
    can matter when a later scan-normalized score is at an FP32 midpoint.
    Use a CPU matrix product and correctly rounded GPU square roots.
    """

    u, v = unit_rows(a), unit_rows(b)
    matrix = metric.cpu()
    mid = NativeMetric.apply((u + v) * 0.5, matrix)
    diff = NativeMetric.apply((u - v) * 0.5, matrix)
    distance = key_distance(mid, bank, 4)
    return (distance.square() + row_sum(diff.square()).to(bank.device)).sqrt()


class ReferenceKeys(nn.Module):
    """Continuous keys for a normal measurement, its projections and local code."""

    def __init__(self, source):
        super().__init__()
        for name, key in (
            ("appearance", "appearance_memory.bank"),
            ("geometry", "geometry_memory.bank"),
            ("joint", "joint_memory.bank"),
            ("a_metric", "appearance_memory.metric"),
            ("g_metric", "geometry_memory.metric"),
            ("projection", "joint_memory.transform"),
        ):
            self.register_parameter(name, nn.Parameter(source[key].clone()))
        self.register_buffer("mean", source["joint_memory.center"])
        self.register_buffer("scale", source["joint_memory.scale"])
        count = int(source["fine_support.count"])
        self.codes = nn.Parameter(source["fine_support.centers"][:count].clone())

    def forward(self, a, b, g, joint, local):
        # Euclidean support in whitened coordinates. The two appearance
        # measurements must approach the same prototype, so their mean and
        # half-difference give the RMS radius without conflating the views.
        radius = paired_radius(a, b, self.a_metric, self.appearance)
        query = NativeMetric.apply(unit_rows(g), self.g_metric.cpu())
        gd = key_distance(query, self.geometry, 1)
        x = (
            (joint.double().cpu() - self.mean.cpu()) / self.scale.cpu()
        ) @ self.projection.cpu()
        ids = nearest_rows(x.to(joint.device), self.joint, 4)
        jd = (x - self.joint[ids[:, 0]].cpu()).norm(dim=1).to(joint.device)
        code = nearest_rows(local, self.codes, 1)[:, 0]
        return radius, gd, jd, ids, code


class PointContext(Scene):
    """A single cross-attention query predicts a normal center and its shape."""

    def __init__(self, source, codes):
        super().__init__(0)
        with torch.no_grad():
            for name, v in self.state_dict().items():
                v.copy_(source[name])
        # Keys and values are independently learnable after the exact conversion.
        self.rows = nn.Parameter(self.rows)
        self.emission = nn.Parameter(torch.zeros(112, codes))

    def law(self):
        base = self.local_table[:, :, : self.emission.shape[1]]
        before = base.log()
        ratio = (before + self.rows @ self.emission).log_softmax(
            -1
        ) - before.log_softmax(-1)
        return base * ratio.exp()

    def forward(self, data, expected, law):
        band, _, _, prior, logits = self.scene_distribution(data)
        ids = data["reference_ids"]
        shape = law[band[:, None], ids, data["local"][:, None]]
        center = logits.softmax(1) @ self.rows
        z = self.explain(data, expected, band, prior, logits, center, shape=shape)
        return torch.stack([z[k] for k in MEASUREMENTS[:3]], 1)


class RankAttention(nn.Module):
    """Affine attention on the native nine-return graph.

    Content logits are augmented by learned embeddings of relative rank. For
    each positional basis the address is (support size, rank in support).
    All edges participate. Projecting weights onto sum=1 preserves a constant
    value and permits signed contrasts and exactly sparse initial attention.
    """

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 3 * 16, bias=False)
        self.key = nn.Linear(width, 3 * 16, bias=False)
        self.position = nn.Parameter(torch.zeros(3, 4, 10, 9, dtype=torch.float64))

    @torch.no_grad()
    def initialize(self, addresses):
        self.query.weight.zero_()
        self.key.weight.zero_()
        for h, (group, high) in enumerate(addresses):
            # The prior is written once into a table of trainable positional
            # embeddings. There is no median or dilation in the forward pass.
            self.key.weight[16 * h : 16 * (h + 1), 40 * h : 40 * h + 16] = torch.eye(16)
            for n in range(1, 10):
                for r in (0, 1):
                    k = n - 1 if high else (n - 1 + r) // 2
                    self.position[h, group, n, k] += 0.5

    def aggregate(self, values, included, q, k):
        order = values.argsort(dim=1, stable=True)
        # Determine each edge's rank, independently in every head and basis.
        mask = included[:, :, None, :].expand(-1, -1, 3, -1)
        ranked = mask.gather(1, order[:, :, :, None].expand_as(mask))
        rank = ranked.long().cumsum(1)
        size = rank[:, -1:]
        address = size * 9 + (rank - 1).clamp_min(0)
        index = torch.arange(12, device=address.device).view(1, 1, 3, 4)
        bias = (self.position.flatten()[90 * index + address] * ranked).sum(-1)
        logits = (q[:, None] * k).sum(-1) / 4
        weight = bias + logits.gather(1, order).double()
        weight = weight + (1 - weight.sum(1, keepdim=True)) / weight.shape[1]
        return (weight * values.gather(1, order)).sum(1)

    def forward(self, tokens, x, ids, basis):
        q, k = [op(tokens).view(-1, 3, 16) for op in (self.query, self.key)]
        return torch.cat(
            [
                retain_memory(self.aggregate, x[index], m, query, k[index])
                for index, m, query in zip(
                    ids.split(CHUNK), basis.split(CHUNK), q.split(CHUNK)
                )
            ]
        )


class EnergyDecoder(nn.Module):
    """Dense maxout values and two multihead updates over the same point tokens."""

    def __init__(self, source, scene, *, additive):
        super().__init__()
        fp = torch.float64
        q = source["score_quantiles"]
        limits = torch.cat(
            (q[:3], source["fine_quantiles"][None], q[3:], scene["quantiles"][:3])
        )
        self.offset = nn.Parameter(torch.cat((limits[:2, 1], limits[2:, 3])))
        self.width = nn.Parameter(limits[:, 2] - limits[:, 0])
        self.register_buffer("knots", source["range_centers"])
        self.radial = nn.Parameter(torch.ones(len(self.knots), 3, dtype=fp))
        # Encoder, local shape, semantics, context and continuous discrepancies.
        width = 112 + 24 + 19 + 40 + 18
        self.value = nn.Linear(width, 9, dtype=fp)
        self.attention = nn.ModuleList([RankAttention(width) for _ in range(2)])
        self.norm = nn.Linear(9, 6, dtype=fp)
        self.project = nn.Linear(3, 1, dtype=fp)
        self.initialize(source, additive)

    @torch.no_grad()
    def initialize(self, source, additive):
        self.radial[:, 0].copy_(source["range_scales"])
        self.value.weight.zero_()
        self.value.bias.zero_()
        w = self.value.weight.view(3, 3, -1)
        w[0, :, :2] = 1
        w[1, 0, 4] = 1
        w[1, 1:, 5] = 1
        w[2, :, 6] = 1
        w[2, :, 7:10] = 1 if additive else torch.eye(3)
        self.attention[0].initialize(((1, False), (0, False), (2, False)))
        self.attention[1].initialize(((3, True), (0, False), (0, False)))
        self.norm.weight.zero_()
        self.norm.bias.zero_()
        self.norm.weight[0, 3] = 1
        self.norm.weight[3, 6] = 1
        self.norm.weight[3, 0] = -1
        self.norm.bias[4:] = 1
        self.project.weight.fill_(1)
        self.project.bias.zero_()

    def tokenize(self, raw, contextual, observed):
        # Preserve the native precision of each observation at conversion.
        width = self.width.clamp_min(1e-12)
        left = (raw - self.offset[:5]) / width[:5]
        right = (contextual - self.offset[5:].float()) / width[5:].float()
        v = torch.cat((left, right.double()), 1)
        return torch.cat((v[:, :2], v.clamp(0, 1), v.asinh(), observed.double()), 1)

    def forward(self, tokens, ids, basis, distance, trace=None):
        x = self.value(tokens).reshape(-1, 3, 3).amax(-1)
        d = distance.clamp(self.knots[0], self.knots[-1])
        hi = torch.searchsorted(self.knots, d, right=True).clamp(1, len(self.knots) - 1)
        lo = hi - 1
        # Match the original piecewise linear evaluation order at conversion.
        slope = (self.radial[hi] - self.radial[lo]) / (self.knots[hi] - self.knots[lo])[
            :, None
        ]
        scale = self.radial[lo] + slope * (d - self.knots[lo])[:, None]
        scale = torch.where((d >= self.knots[-1])[:, None], self.radial[-1], scale)
        x = x / scale.clamp_min(1e-12)
        content = F.layer_norm(tokens.float(), (tokens.shape[1],))
        for layer in self.attention:
            x = layer(content, x, ids, basis)
        stats = torch.quantile(x, x.new_tensor([0.25, 0.50, 0.75]), dim=0)
        shift, scale = self.norm(stats.flatten()).chunk(2)
        x = (x - shift) / scale.clamp_min(1e-12)
        if trace is not None:
            trace["latent"] = x
        return self.project(x).squeeze(1).float()


class ATGFormer(nn.Module):
    """A simultaneous fit from native XYZI to a scalar energy per return.

    The inherited encoder is kept in evaluation mode for deterministic
    serialization, stochastic depth and normalization. Its parameters receive
    gradients. Retrieval and local code addresses, spatial cell membership,
    semantic routing, view selection and ranks are piecewise constant.
    """

    def __init__(self, *, additive):
        super().__init__()
        seed = torch.load(INITIAL, map_location="cpu", weights_only=True)
        w, scene = seed["sensor"], seed["network"]
        self.encoder = Sensor(p.FrozenHost(), w).requires_grad_(True)
        for k in (
            "geometry_weight",
            "fine_centers",
            "fine_local_weight",
            "view_affine",
        ):
            setattr(self.encoder, k, nn.Parameter(getattr(self.encoder, k)))
        self.references = ReferenceKeys(w)
        self.context = PointContext(scene, int(w["fine_support.count"]))
        self.decoder = EnergyDecoder(w, scene, additive=additive)
        self.cuda().eval()

    @classmethod
    @torch.inference_mode(False)
    def load(cls, path):
        model = cls(additive=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model

    def point_view(self, sample):
        """Recompute and differentiate one complete view at a time.

        The geometry and semantic paths consume the same taps at different
        times. Lazy recomputation per tensor keeps both full LitePT graphs
        live. Reentrant checkpointing collects all five adjoints before
        recomputing a view, completing its backward before starting the
        other. The native XYZI input participates in the detail embedding.
        """
        if not torch.is_grad_enabled() or not self.encoder.host.queries.requires_grad:
            return self.encoder.view(sample, slice(None))

        def process(xyzi):
            return self.encoder.view(dict(sample, xyzi=xyzi), slice(None))

        points = sample["xyzi"].detach().requires_grad_()
        return checkpoint(process, points, use_reentrant=True, preserve_rng_state=True)

    def encode(self, points):
        sample = p.to_device(p.voxelize(points), "cuda")
        enc = self.encoder
        a, e, context, g1, s = self.point_view(sample)
        b, f, other, g2, t = self.point_view(p.complementary_view(sample))
        use = p.semantic_ambiguity(f) < p.semantic_ambiguity(e)
        energy = torch.where(use[:, None], f, e)
        g = 0.5 * (F.normalize(g1, dim=1) + F.normalize(g2, dim=1))
        orbit = 0.5 * (context[:, :468] + other[:, :468])
        g = g + (enc.orbit(orbit) + g @ enc.geometry_weight)
        local = 0.5 * (
            F.normalize(enc.local(s), dim=1).double()
            + F.normalize(enc.local(t), dim=1).double()
        )
        features = torch.cat((F.normalize(a, dim=1), F.normalize(g, dim=1)), 1)
        support = []
        for x, y, z, h, c in zip(*(v.split(CHUNK) for v in (a, b, g, features, local))):
            diff = enc.scene_a(h[:, :48] * math.sqrt(48)) - enc.scene_g(
                h[:, 48:] * math.sqrt(64)
            )
            support.append(self.references(x, y, z, torch.cat((h, diff), 1), c))
        radius, gd, jd, ids, codes = [torch.cat(part) for part in zip(*support)]
        raw = torch.stack(
            (
                p.semantic_ambiguity(energy),
                radius * enc.view_affine[0] + enc.view_affine[1],
                gd,
                retain_memory(enc.scale_error, context, g),
                jd,
            ),
            1,
        )
        data = dict(
            feature=features,
            reference_ids=ids,
            local=codes,
            range=sample["xyzi"][:, :3].norm(dim=1),
        )
        return energy, local, raw, data

    def forward(self, points, *, trace=None):
        """One unpadded scan. Point identities and all neighbors precede supervision."""
        energy, local, raw, data = self.encode(points)
        probability = torch.softmax(-energy, dim=1)
        semantic = energy.argmin(1)
        space = Neighborhood(points[:, :3], semantic.detach().cpu().numpy())
        cells = [cell_tokens(points[:, :3], probability, w) for w in (0.75, 2.25)]
        data["context"] = torch.cat([mean[back] for mean, _, back in cells], 1)
        expected = data["context"] @ self.context.ridge + self.context.bias
        law = self.context.law()
        results = []
        for start in range(0, len(points), CHUNK):
            i = slice(start, start + CHUNK)
            batch = {k: v[i] for k, v in data.items()}
            batch["tokens"] = torch.cat(
                [tokens[back[i]] for _, tokens, back in cells], 1
            )
            results.append(retain_memory(self.context, batch, expected[i], law))
        contextual = torch.cat(results)
        if trace is not None:
            trace.update(
                data, energy=energy, code=local, raw=raw, contextual=contextual
            )
        shape = local - self.references.codes[data["local"]]
        observed = torch.cat(
            (data["feature"], shape.float(), probability, data["context"]), 1
        )
        tokens = self.decoder.tokenize(raw, contextual, observed)
        graph = [
            torch.as_tensor(v, device=energy.device)
            for v in (
                space.ids,
                np.stack(
                    (
                        space.ids == space.ids[:, :1],
                        space.local,
                        space.same,
                        space.metric <= 0.25,
                    ),
                    2,
                ),
                space.distance,
            )
        ]
        return self.decoder(tokens, *graph, trace)

    @torch.inference_mode()
    def predict(self, xyzi, *, trace=None):
        slots = p.decode(xyzi)
        result = np.zeros(len(xyzi), np.float32)
        if len(slots):
            result[slots] = self(xyzi[slots], trace=trace).cpu().numpy()
        if trace is not None:
            trace["slots"] = slots
        return result


def initialize_energy():
    ENERGY.mkdir(exist_ok=True)
    for additive, name in ((False, "reference"), (True, "initial")):
        path = ENERGY / f"{name}.pt"
        if path.exists():
            raise FileExistsError(path)
        model = ATGFormer(additive=additive)
        disk_save(model.state_dict(), path)
        print(
            name,
            {
                k: sum(p.numel() for p in module.parameters() if p.requires_grad)
                for k, module in model.named_children()
            },
        )
        del model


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


def normal_observations(part):
    """Check identity and feature producer before reading an observation."""
    keys = normal_partitions()[part]
    version = normal_version()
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
        if key not in p.STU_RECORDS or p.STU_RECORDS[key][0] != 131072:
            _, _, slots, _, _, source, annotation = normal_points(
                key, part == "calibration"
            )
            if (source, annotation) != (
                meta["source"],
                meta["annotation"],
            ) or not np.array_equal(slots, obs["data"]["slot"].numpy()):
                raise ValueError(f"Normal identity or export changed at {key}")
        yield key, obs


def normal_data(part, *, relations=False, joint=False):
    batches = [obs["data"] for _, obs in normal_observations(part)]
    fields = ["frame"]
    if not relations or joint:
        fields.extend((*INPUTS, "tokens", "semantic", "confidence", "label", "slot"))
    if relations or joint:
        fields.extend(("edges", "nearby", "relation"))
    return {k: torch.cat([b[k] for b in batches]).cuda() for k in fields}


REPEATS = INITIAL.parent / "repeats"
REPEATED_FIELDS = ("feature", "local", "a_ids", "g_ids", "reference_ids", "semantic")


def filtered_surface(data, fit):
    """A physical first-scan estimate of a repeated direction tensor.

    The same six coordinates are expressed in the center's own sensor basis
    before combining neighboring estimates. No second scan is read here.
    """
    model = SurfaceAttention("moments")
    model.scaling = np.array(fit["mean"]), np.array(fit["scale"])
    model.theta = np.array(fit["theta"])
    w = model.weights(data)
    m = data["measures"]
    diff = m[:, 1:] - m[:, :1]
    shift = np.einsum("bi,bij->bj", w, diff)
    # The trace is one for every valid tensor. Remove the dependent zz entry.
    change = np.square(shift).sum(1)
    spread = np.einsum("bi,bij,bij->b", w, diff, diff) - change
    return np.column_stack(((m[:, 0] + shift)[:, :5], w.sum(1), change, spread))


def retention_features(d, rows):
    """Observable covariates for retention of the four original joint rows."""
    basis = d["reference_ids"]
    fields = dict(range=np.log1p(d["range"][:, None]).astype(float))
    for name, group in (("a", slice(0, 48)), ("g", slice(48, 112))):
        x = d["feature"][:, group].astype(float)
        code = rows[:, group][basis]
        distance = np.square(x[:, None, :] - code).sum(2)
        scatter = code - code.mean(1, keepdims=True)
        spread = np.square(scatter).sum(2).mean(1)
        common = (basis[:, :, None] == d[name + "_ids"][:, None, :]).sum((1, 2)) / 4
        fields[name] = np.column_stack((x, distance, spread, common))
    fields["raw"] = d["before"][:, :5]
    fields["filtered"] = d["filtered"]
    return fields


def retention_target(d):
    common = d["reference_ids"][:, :, None] == d["next_reference_ids"][:, None, :]
    return common.any(axis=2).mean(1)


def fit_retention(d, rows):
    """Fit an intercept and standardized ridge slopes to observed fractional overlap."""
    fields = retention_features(d, rows)
    y = retention_target(d)
    models = {}
    for key in ("range", "a", "g", "ag", "raw", "surface"):
        inputs = ["range"]
        if key != "range":
            inputs.extend([key] if key in ("a", "g") else ["a", "g"])
        if key in ("raw", "surface"):
            inputs.append("raw")
        if key == "surface":
            inputs.append("filtered")
        x = np.column_stack([fields[k] for k in inputs])
        mean, scale = x.mean(0), x.std(0).clip(min=1e-8)
        x -= mean
        x /= scale
        gram = x.T @ x + np.eye(x.shape[1]) * (len(x) * 1e-6)
        slopes = np.linalg.solve(gram, x.T @ (y - y.mean()))
        models[key] = (inputs, mean, scale, slopes)
    return float(y.mean()), models


def repeat_version(part):
    """Include both observations, published poses, matching rules and encoding path."""
    import revisits

    keys = normal_partitions()[part]
    seq = keys[0][0]
    frames = {f for _, f in keys}
    if seq != 206:
        targets = {f + (5 if seq == 34 else 1) for f in frames}
        if targets & {
            f for s, f in (*normal_partitions()["calibration"], *OPERATING) if s == seq
        }:
            raise ValueError("Repeated observations cross calibration")
        frames |= targets
    records = [
        (f, p.STU_RECORDS[seq, f])
        if seq != 34
        else (
            f,
            tuple(
                hashlib.sha256(p.read_bytes(seq, f, flag)).hexdigest()
                for flag in (False, True)
            ),
        )
        for f in sorted(frames)
    ]
    return dict(
        data=normal_version(),
        registered=p.digest(revisits.__file__),
        encode=hashlib.sha256(inspect.getsource(encode_repeat).encode()).hexdigest(),
        poses=hashlib.sha256(revisits.poses(seq).tobytes()).hexdigest(),
        surface=json.loads((INITIAL.parent / "surface.json").read_text())["fit"][
            "moments"
        ],
        filter_code=hashlib.sha256(
            "".join(
                inspect.getsource(f)
                for f in (filtered_surface, SurfaceAttention, revisits.surface_links)
            ).encode()
        ).hexdigest(),
        fields=REPEATED_FIELDS,
        sequence=seq,
        records=records,
    )


def repeat_observations(part):
    obs = torch.load(
        REPEATS / f"{part}.pt", weights_only=True, map_location="cpu", mmap=True
    )
    if obs["version"] != repeat_version(part):
        raise ValueError(f"Repeated measurements changed for {part}")
    return obs["data"]


@torch.inference_mode()
def encode_repeat(sensor, sequence, target, slots, labels, *, check):
    """Use normal fitting layout on the true second scan, without emitting scores."""
    x, actual, cls, *_ = p.normal_scan(sequence, target)
    rows = np.searchsorted(actual, slots)
    np.testing.assert_array_equal(actual[rows], slots)
    np.testing.assert_array_equal(cls[rows], labels)
    if len(rows) != len(np.unique(rows)):
        raise ValueError("Registration reused a target")
    z = sensor.observe(x, rows, graph=neighbor_index(x[:, :3], rows))
    if check:
        full = sensor.observe(x)
        for k in REPEATED_FIELDS:
            torch.testing.assert_close(z[k], full[k][rows], rtol=0, atol=0)
    return {k: z[k].cpu() for k in REPEATED_FIELDS}


def collect_repeats():
    """Record measured targets on the normal pairs of the orientation study."""
    import revisits

    REPEATS.mkdir(exist_ok=True)
    p.disk_check(450_000_000)
    weights, _, _ = load_model(INITIAL)
    sensor = Sensor(p.FrozenHost(), weights).cuda().eval()
    baseline = json.loads((INITIAL.parent / "revisits.json").read_text())
    start = time.monotonic()
    for part in ("train", "selection", "transfer"):
        path = REPEATS / f"{part}.pt"
        if path.exists():
            repeat_observations(part)
            continue
        meta = repeat_version(part)
        seq = meta["sequence"]
        measurements = [obs["data"] for _, obs in normal_observations(part)]
        ids = {
            k: torch.cat([m[k] for m in measurements]).numpy()
            for k in ("frame", "slot", "label", "edges")
        }
        del measurements
        d, summary = revisits.collect(
            normal_partitions()[part], ids, training=part == "train", patches=True
        )
        del ids
        if any(v != baseline[part][k] for k, v in summary.items()):
            raise ValueError(f"Changed surface pairs in {part}")
        keep = (
            "frame",
            "slot",
            "index",
            "next_slot",
            "before",
            "after",
            "block",
            "source",
            "target",
            "azimuth",
            "raw",
            "metre",
        )
        data = {k: torch.from_numpy(d[k]) for k in keep}
        data["filtered"] = torch.from_numpy(filtered_surface(d, meta["surface"]))
        data["next_frame"] = data["frame"] + summary["lag"]
        values = []
        for i, row in enumerate(summary["files"]):
            begin, end = np.searchsorted(d["frame"], [row["source"], row["source"] + 1])
            if end - begin != row["counts"][-1]:
                raise ValueError("Changed pair count")
            sl = slice(begin, end)
            values.append(
                encode_repeat(
                    sensor,
                    seq,
                    row["target"],
                    d["next_slot"][sl],
                    d["label"][sl],
                    check=i == 0,
                )
            )
            if (i + 1) % 32 == 0:
                print(
                    f"{part} {i + 1}/{len(summary['files'])} repeated observations, {time.monotonic() - start:.1f}s total",
                    flush=True,
                )
        for name in REPEATED_FIELDS:
            data["next_" + name] = torch.cat([v[name] for v in values])
        if not all(v.isfinite().all() for v in data.values()):
            raise ValueError("Invalid target measurement")
        disk_save(dict(version=meta, data=data), path)
        print(
            f"{len(data['index']):,} pairs saved. Peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )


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
SHARED = INITIAL.parent / "shared"
RETENTION = INITIAL.parent / "retention"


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
def calibration_values(net, data, **options):
    """Reproduce the two different FP32 layouts of the archived normal fits.

    The regression and scene fits processed all eligible draws together. The
    local-shape fit queried posterior weights separately inside each frame.
    Matrix products can round differently from deployment in 8192-row blocks.
    """
    values = net(gather(data, slice(None)), **options)
    sizes = torch.unique_consecutive(data["frame"], return_counts=True)[1].tolist()
    local = []
    start = 0
    for size in sizes:
        stop = start + size
        local.append(net(gather(data, slice(start, stop)), **options)["shape_surprise"])
        start = stop
    values["shape_surprise"] = torch.cat(local)
    return values


@torch.inference_mode()
def audit_initial(net, data):
    """Check the original calibration sample and the new zero contribution."""
    y = calibration_values(net, data)
    neutral = (
        ("region_context",)
        if isinstance(net, ObservationAttention)
        else ("a_change", "g_change", "cross_surprise")
    )
    for k in neutral:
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


def batches(n, steps, batch_size, *, seed=206):
    """Stream consecutive permutations without dropping a partial batch."""
    rng = np.random.default_rng(seed)
    remainder = None
    for _ in range(math.ceil(steps * batch_size / n)):
        order = torch.from_numpy(rng.permutation(n)).cuda()
        if remainder is not None:
            order = torch.cat((remainder, order))
        end = len(order) // batch_size * batch_size
        remainder = order[end:] if end < len(order) else None
        if end:
            yield from order[:end].split(batch_size)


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
def region_report(model, data, context=None):
    parts = []
    for start in range(0, len(data["edges"]), CHUNK):
        s = slice(start, start + CHUNK)
        parts.append(
            model(
                data["edges"][s],
                data["nearby"][s],
                None if context is None else context[s],
            )
        )
    outputs = torch.cat(parts)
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


@torch.no_grad()
def set_region_scale(model, data):
    valid = data["relation"] >= 0
    std, mean = torch.std_mean(data["edges"][valid].double(), dim=0)
    model.center.copy_(mean)
    model.scale.copy_(std.clamp_min(1e-6))
    return valid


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
    valid = set_region_scale(initial, train)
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


@torch.no_grad()
def initialize_shared():
    """Fit normal frequency information. Zero projections keep the detector exact."""
    from templates import estimate

    weights, parent, _ = load_model(INITIAL)
    codes = int(weights["fine_support.count"])
    net = SharedAttention(codes).cuda()
    net.inherit(parent)
    sample = normal_data("train", joint=True)
    set_region_scale(net.region, sample)
    ids = {
        k: sample[k].cpu().numpy() for k in ("a_ids", "g_ids", "reference_ids", "local")
    }
    ids["band"] = np.searchsorted(BANDS, sample["range"].cpu().numpy(), side="right")
    tables, concentrations = estimate(ids, NREF, codes)
    for i, k in enumerate(("a", "g")):
        net.profiles[i].copy_(torch.from_numpy(np.log(tables[k])))
    audit_initial(net, normal_data("calibration"))
    save_model(SHARED / "initial.pt", weights, net, "maximum")
    print(
        f"Initialized {sum(p.numel() for p in net.parameters()):,} parameters. "
        f"Normal concentrations {concentrations}.",
        flush=True,
    )


SHARED_LOSSES = ("feature_error", "joint_loss", "pair_loss", "shape_loss")


def region_loss(net, data, idx, y):
    edges, nearby, target = (data[k][idx] for k in ("edges", "nearby", "relation"))
    raw = net.region(edges, nearby, y["region_context"])
    ok = target >= 0
    residual = (raw - target[:, :, None]).square()
    return (residual * ok[:, :, None]).sum() / (2 * ok.sum())


def shared_step(net, data, idx):
    y = net(gather(data, idx), report=True)
    return {
        **{k: y[k].mean() for k in SHARED_LOSSES},
        "brier": region_loss(net, data, idx, y),
    }


@torch.inference_mode()
def shared_metrics(net, data, *, condition=None):
    y = measure(net, data, report=True, condition=condition)
    result = {
        k: float(v.double().mean()) for k, v in y.items() if k != "region_context"
    }
    result["region"] = region_report(net.region, data, y["region_context"])
    result["objective"] = (
        sum(result[k] for k in SHARED_LOSSES) + result["region"]["brier"]
    )
    result["strength"] = net.strength.tolist()
    result["rows"] = len(data["local"])
    for k, mask in (
        ("thing", data["label"] < 8),
        ("wrong", data["label"] != data["semantic"]),
    ):
        result[k] = {
            name: float(y[name][mask].double().mean())
            for name in (
                "feature_error",
                "shape_loss",
                "joint_loss",
                "shared_loss",
                "independent_loss",
                "shared_event",
                "independent_event",
            )
        }
    return result


def gradient_norms(net, values, paths):
    probes = {}
    for name, parameters in paths.items():
        grads = torch.autograd.grad(
            values[name], [net.get_parameter(k) for k in parameters], retain_graph=True
        )
        sizes = {k: float(g.double().norm()) for k, g in zip(parameters, grads)}
        if not all(math.isfinite(v) and v > 0 for v in sizes.values()):
            raise ArithmeticError(f"Gradient failed on {name}: {sizes}")
        probes[name] = sizes
    return probes


def check_shared_learning(net, data):
    """Confirm that spatial, observation and shape gradients reach the common scene."""
    part = slice(0, 1024)
    values = shared_step(net, data, part)
    probes = gradient_norms(
        net,
        values,
        {
            "brier": ("region_input", "stem.weight", "mix"),
            "pair_loss": ("strength", "appearance", "geometry", "keys", "stem.weight"),
            "shape_loss": ("shape", "appearance", "geometry", "stem.weight"),
            "feature_error": ("values", "stem.weight"),
            "joint_loss": ("keys", "stem.weight"),
        },
    )
    # Changing the withheld input cannot change a pre-observation prediction.
    with torch.no_grad():
        d = gather(data, part)
        new = dict(d, feature=d["feature"].roll(1, 0), local=d["local"].roll(1))
        a = net(d, report=True)
        b = net(new, report=True)
        for k in ("pair_loss", "joint_loss", "reference_surprise", "region_context"):
            torch.testing.assert_close(a[k], b[k], atol=0, rtol=0)
        if torch.equal(a["shape_loss"], b["shape_loss"]) or torch.equal(
            a["feature_error"], b["feature_error"]
        ):
            raise ArithmeticError("A target did not enter its measurement")
        for k in ("a_ids", "g_ids"):
            other = net(dict(d, **{k: d[k].roll(1, 0)}))
            if torch.equal(a["shape_loss"], other["shape_loss"]):
                raise ArithmeticError(f"Shape ignored {k}")
    return probes


def fit_shared():
    """Fit the joint and factorized alternatives from an identical verified start."""
    from copy import deepcopy

    if (SHARED / "normal.json").exists():
        raise FileExistsError(SHARED / "normal.json")
    weights, model, _ = load_model(SHARED / "initial.pt")
    calib = normal_data("calibration")
    audit_initial(model, calib)
    training = normal_data("train", joint=True)
    selection = normal_data("selection", joint=True)
    diagnostic = normal_data("diagnostic", joint=True)
    other = deepcopy(model)
    other.shared = False
    models = {"shared": model, "independent": other}
    opt = torch.optim.Adam(
        [v for net in models.values() for v in net.parameters()], lr=0.001
    )
    stream = batches(len(training["local"]), max(p.UPDATES), 1024)
    history = {}
    best = None
    start = time.monotonic()
    for step in range(max(p.UPDATES) + 1):
        if step:
            idx = next(stream)
            opt.zero_grad(set_to_none=True)
            for net in models.values():
                net.train()
                loss = sum(shared_step(net, training, idx).values())
                loss.backward()
            opt.step()
        if step not in p.UPDATES:
            continue
        for net in models.values():
            net.eval()
        history[step] = {
            k: dict(
                selection=shared_metrics(net, selection),
                diagnostic=shared_metrics(net, diagnostic),
            )
            for k, net in models.items()
        }
        err, control = [z["selection"]["objective"] for z in history[step].values()]
        if not math.isfinite(err + control):
            raise ArithmeticError(f"Invalid normal objective at {step}")
        print(
            f"Update {step}, normal selection shared {err:.6f} independent {control:.6f}, {time.monotonic() - start:.1f}s",
            flush=True,
        )
        if best is None or err < best[1]:
            best = step, err, deepcopy(models)
    step, _, selected = best
    row = dict(selected=step, history=history, training=len(training["local"]))
    if not step:
        p.write_json(SHARED / "normal.json", row)
        print("Normal objective favored the initializer.")
        return
    row["gradients"] = check_shared_learning(selected["shared"], diagnostic)
    transfer = normal_data("transfer", joint=True)
    for name, net in selected.items():
        net.quantiles.copy_(
            calibration(calibration_values(net, calib), MEASUREMENTS[:3])
        )
        row[name] = dict(
            quantiles=net.quantiles.tolist(), transfer=shared_metrics(net, transfer)
        )
        save_model(SHARED / f"{name}.pt", weights, net, "additive")
    net = selected["shared"]
    row["unconditioned"] = {
        k: shared_metrics(net, d, condition=False)
        for k, d in (
            ("selection", selection),
            ("diagnostic", diagnostic),
            ("transfer", transfer),
        )
    }
    row.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(SHARED / "normal.json", row)
    print(
        f"Selected update {step}. Peak GPU {row['peak_gpu_bytes'] / 1e9:.2f} GB",
        flush=True,
    )


def aligned_repeats(part, data):
    """Check the link from every repeated target to its original training slot."""
    pairs = repeat_observations(part)
    d = {
        k: pairs[k].to(data["frame"].device)
        for k in ("index", "next_reference_ids", "block")
    }
    idx = d["index"]
    for k in ("frame", "slot"):
        torch.testing.assert_close(
            data[k][idx].cpu().long(), pairs[k].long(), atol=0, rtol=0
        )
    return d


@torch.no_grad()
def energy_data(part):
    """Fix normal targets before training. Only measured identities and labels enter."""
    pairs = repeat_observations(part)
    names = ("frame", "slot", "label", "reference_ids", "range")
    batches = [obs["data"] for _, obs in normal_observations(part)]
    current = {k: torch.cat([b[k] for b in batches])[pairs["index"]] for k in names}
    for key in ("frame", "slot"):
        torch.testing.assert_close(current[key], pairs[key], atol=0, rtol=0)
    retained = (
        current["reference_ids"][:, :, None] == pairs["next_reference_ids"][:, None]
    ).any(1)
    current["change"] = 1 - retained.double().mean(1)
    # Trace-one direction moments are positive semidefinite. Their squared
    # Frobenius distance divided by two is in [0,1].
    current["motion"] = (pairs["after"] - pairs["before"]).square().sum(1) * 0.5
    if not torch.all((current["motion"] >= 0) & (current["motion"] <= 1)):
        raise ValueError("Impossible surface discrepancy")
    current["block"] = pairs["block"]
    current["label"] = current["label"].long()
    if current["label"].min() < 0:
        raise ValueError("Unmapped query")
    seq = normal_partitions()[part][0][0]
    frames, counts = current["frame"].unique_consecutive(return_counts=True)
    samples = {}
    i = 0
    for frame, n in zip(frames.tolist(), counts.tolist()):
        samples[seq, frame] = {k: v[i : i + n] for k, v in current.items()}
        i += n
    if len(samples) != len(frames):
        raise ValueError("Repeated nonconsecutive frame")
    return samples


def energy_scan(key, batch):
    """The encoder sees the full scan, including unlabeled and out-of-range returns."""
    points, slots, labels, *_ = p.normal_scan(*key)
    selected = batch["slot"].numpy()
    idx = np.searchsorted(slots, selected)
    np.testing.assert_array_equal(slots[idx], selected)
    np.testing.assert_array_equal(labels[idx], batch["label"].numpy())
    return points, torch.as_tensor(idx, device="cuda")


def class_transport(scores, labels):
    """Exact empirical 1-D W2 spread around the barycenter of known classes.

    The integral is constant on intervals between successive jumps of any
    class quantile function. Each class has its observed frequency as mass.
    Work on the small supervised subset of one scan in CPU FP64. Sorting
    is piecewise linear. Ties share the mean subgradient for slot symmetry.
    """
    x = scores.double().cpu()
    y = labels.long().cpu()
    if x.ndim != 1 or y.shape != x.shape or y.min() < 0 or y.max() >= p.CLASSES:
        raise ValueError("Expected one known class per normal observation")
    x = x - x.mean()
    variance = x.square().mean()
    if not (variance > 0 and variance.isfinite()):
        raise ValueError("A constant or nonfinite score has no normalized spread")

    _, group, counts = torch.unique(y, return_inverse=True, return_counts=True)
    mass = counts.double() / len(x)
    # Sort once by value, then stably group by label.
    order = x.argsort(stable=True)
    order = order[group[order].argsort(stable=True)]
    values = x[order]
    change = (values[1:] != values[:-1]) | (y[order[1:]] != y[order[:-1]])
    if values.requires_grad and not change.all():
        block = F.pad(change.long().cumsum(0), (1, 0))
        means = torch.segment_reduce(values, "mean", lengths=block.bincount())
        values = means[block]

    offset = counts.cumsum(0) - counts
    jumps = (torch.arange(len(x)) - offset[group[order]]).double() / counts[
        group[order]
    ]
    edges = torch.unique(torch.cat((jumps, jumps.new_ones(1))))
    width = edges.diff()
    mid = edges[:-1] + 0.5 * width
    indices = offset[:, None] + (counts[:, None] * mid).long()
    quantile = values[indices]
    center = mass @ quantile
    spread = mass @ ((quantile - center).square() @ width)
    location = mass @ (quantile @ width).square()
    return spread / variance, location / variance


def known_samples(part):
    """Hold the sampled slots and true category fixed as the network changes."""
    fields = ("slot", "reference_ids", "range", "frame", "label")
    return {
        key: {
            k: obs["data"][k].long() if k == "label" else obs["data"][k].clone()
            for k in fields
        }
        for key, obs in normal_observations(part)
    }


def energy_design(labels, distance):
    """Control for class and range in the normal loss only."""
    r = torch.log1p(distance.double())
    return torch.cat(
        (
            torch.ones_like(r[:, None]),
            r[:, None],
            F.one_hot(labels, p.CLASSES).double(),
        ),
        1,
    )


def energy_link(data, outcome, *, score):
    """Fit one normal-only logit link. No fitted coefficient enters deployment."""
    from scipy.special import expit

    x = energy_design(data["label"], data["range"])
    if score:
        x = torch.cat((x, data["score"][:, None]), 1)
    x, y = x.numpy(), data[outcome].numpy()
    # The constant is collinear with all class indicators before ridge
    # regularization. Solve the small, positive-definite Newton system
    # directly to avoid slow limited-memory updates along that direction.
    w = np.zeros(x.shape[1])
    ridge = np.full_like(w, 1.0e-5)
    ridge[0] = 0.0

    def cost(v):
        z = x @ v
        return (np.logaddexp(0, z) - y * z).mean() + 0.5 * (v * ridge) @ v

    for _ in range(50):
        prob = expit(x @ w)
        grad = x.T @ (prob - y) / len(y) + ridge * w
        if abs(grad).max() <= 1.0e-9:
            return torch.from_numpy(w)
        hessian = (x.T * (prob * (1 - prob))) @ x / len(y) + np.diag(ridge)
        update = np.linalg.solve(hessian, grad)
        before = cost(w)
        for power in range(32):
            step = update * (0.5**power)
            if (
                cost(w - step)
                <= before - 1.0e-4 * (grad @ step) + 4 * np.finfo(float).eps
            ):
                w -= step
                break
        else:
            raise ArithmeticError("Normal link line search failed")
    raise RuntimeError(f"Normal link has not converged: gradient {grad}")


@torch.inference_mode()
def energy_predictions(model, samples, *, verify=False, semantics=False):
    parts = []
    for i, (key, batch) in enumerate(samples.items(), 1):
        points, idx = energy_scan(key, batch)
        state = {}
        score = model(points, trace=state)[idx]
        refs = state["reference_ids"][idx].cpu()
        if verify:
            torch.testing.assert_close(
                refs,
                batch["reference_ids"],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                state["range"][idx].cpu(), batch["range"], atol=0, rtol=0
            )
        classes = state["energy"][idx].argmin(1).cpu()
        ce = F.cross_entropy(
            -state["energy"][idx], batch["label"].cuda(), reduction="none"
        )
        parts.append(
            dict(
                batch,
                score=score.double().cpu(),
                wrong=classes != batch["label"],
                overlap=(refs[:, :, None] == batch["reference_ids"][:, None])
                .any(2)
                .sum(1),
                ce=ce.cpu(),
            )
        )
        if semantics:
            parts[-1]["logits"] = -state["energy"][idx].cpu()
            if i % 64 == 0:
                print(f"Measured {i}/{len(samples)} scans", flush=True)
        del state
    return {k: torch.cat([chunk[k] for chunk in parts]) for k in parts[0]}


def link_loss(data, outcome, weights):
    design = energy_design(data["label"], data["range"])
    logits = design @ weights[: design.shape[1]]
    if len(weights) > design.shape[1]:
        logits = logits + weights[-1] * data["score"]
    return F.binary_cross_entropy_with_logits(logits, data[outcome], reduction="none")


def energy_groups(model, *, initial=None):
    """Measure which weights receive a gradient or actually change, including the stem."""
    sizes = {}
    norms = {}
    for name, param in model.named_parameters():
        value = (
            param.grad if initial is None else param.detach() - initial[name].to(param)
        )
        if value is None:
            continue
        group = name.split(".")
        if name.startswith("encoder.host.backbone.embedding."):
            k = "stem"
        elif name.startswith("encoder.host.backbone."):
            k = "backbone"
        elif name.startswith("decoder.attention."):
            k = ".".join(group[1:3])
        else:
            k = ".".join(group[:2])
        sizes[k] = sizes.get(k, 0) + param.numel()
        norms[k] = norms.get(k, 0.0) + value.detach().double().square().sum()
    return {k: dict(size=sizes[k], norm=float(v.sqrt())) for k, v in norms.items()}


def energy_gradient():
    """Check a full backward pass from the deployed score alone, with no auxiliary loss."""
    start = time.monotonic()
    model = ATGFormer.load(ENERGY / "initial.pt")
    key, batch = next(iter(known_samples("train").items()))
    x, i = energy_scan(key, batch)
    # As in the fit, the initial selection pass precedes the first backward.
    with torch.inference_mode():
        deployed = model(x)
    trace = {}
    actual = model(x, trace=trace)
    torch.testing.assert_close(
        trace["reference_ids"][i].cpu(), batch["reference_ids"], atol=0, rtol=0
    )
    del trace
    torch.testing.assert_close(actual, deployed, atol=0, rtol=0)
    loss, _ = class_transport(actual[i], batch["label"])
    loss.backward()
    groups = energy_groups(model)
    if any(not math.isfinite(v["norm"]) for v in groups.values()) or not all(
        groups[k]["norm"] > 0
        for k in (
            "stem",
            "backbone",
            "attention.0",
            "attention.1",
            "decoder.value",
            "decoder.project",
        )
    ):
        raise ValueError(f"Invalid scalar gradient: {groups}")
    result = dict(
        key=key,
        outcome="class_transport",
        returns=len(x),
        known=len(i),
        loss=float(loss.detach()),
        groups=groups,
        parameters=sum(v.numel() for v in model.parameters()),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic() - start,
    )
    print(result, flush=True)
    p.write_json(ENERGY / "transport-gradient.json", result)


def nominal_coverage(data):
    """Describe the normal tail at each panel's own empirical inlier budget."""
    labels, scores = data["label"], data["score"].double()
    cutoff = torch.quantile(scores, 0.99, interpolation="higher")
    alarm = scores > cutoff

    def counts(keep):
        return dict(
            rows=int(keep.sum()),
            scans=int(data["frame"][keep].unique().numel()),
            alarms=int(alarm[keep].sum()),
            wrong=int(data["wrong"][keep].sum()),
            false_on_wrong=int((data["wrong"] & alarm)[keep].sum()),
        )

    return dict(
        cutoff=float(cutoff),
        all=counts(labels >= 0),
        classes={int(c): counts(labels == c) for c in labels.unique()},
    )


@torch.inference_mode()
def energy_metrics(model, samples, *, verify=False):
    """Evaluate inlier transport by scan. No category or cutoff enters deployment."""
    d = energy_predictions(model, samples, verify=verify)
    x = d["score"]
    if not (x.isfinite().all() and d["ce"].isfinite().all()):
        raise ValueError("Nonfinite normal predictions")
    losses, widths = [], []
    seen = 0
    for batch in samples.values():
        n = len(batch["slot"])
        s = x[seen : seen + n]
        losses.append(class_transport(s, batch["label"]))
        widths.append(float(s.std(correction=0)))
        seen += n
    if seen != len(x):
        raise ValueError("Inconsistent slot count")
    discrepancy, location = np.asarray(losses).T
    return dict(
        loss=float(discrepancy.mean()),
        location=float(location.mean()),
        by_scan=discrepancy.tolist(),
        coverage=nominal_coverage(d),
        semantic=float(d["ce"].double().mean()),
        matches=torch.bincount(d["overlap"], minlength=5).tolist(),
        spread=np.quantile(widths, [0, 0.5, 1]).tolist(),
        quantiles=torch.quantile(x, x.new_tensor([0, 0.01, 0.5, 0.99, 1])).tolist(),
        objects={
            k: dict(
                rows=int(keep.sum()),
                mistakes=int(d["wrong"][keep].sum()),
                preserved=int((d["overlap"][keep] == 4).sum()),
            )
            for k, keep in (("things", d["label"] < 8), ("stuff", d["label"] >= 8))
        },
    )


def fit_energy(decoder_only):
    """Train a single energy by reducing its conditional variation among known classes."""
    start = time.monotonic()
    name = "decoder" if decoder_only else "energy"
    path = ENERGY / f"{name}.pt"
    record = path.with_suffix(".json")
    if path.exists() or record.exists():
        raise FileExistsError(f"Existing run for {path}")
    model = ATGFormer.load(ENERGY / "initial.pt")
    if decoder_only:
        model.requires_grad_(False)
        model.decoder.requires_grad_(True)
    params = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-5)
    train = known_samples("train")
    valid = known_samples("selection")
    keys = list(train)
    if len(keys) != 392 or sum(len(b["slot"]) for b in train.values()) != 802816:
        raise ValueError("Changed training population")
    history = {}
    selected = 0
    report = dict(
        target="class_transport",
        history=history,
        trainable=sum(v.numel() for v in params),
    )

    def evaluate(step):
        nonlocal selected
        v = energy_metrics(model, valid, verify=step == 0)
        history[step] = v
        if step and v["loss"] < history[selected]["loss"]:
            selected = step
            disk_save(model.state_dict(), path)
        report.update(
            selected=selected,
            seconds=time.monotonic() - start,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        )
        p.write_json(record, report)
        print(
            name,
            step,
            "loss",
            v["loss"],
            "semantic",
            v["semantic"],
            "matches",
            v["matches"],
            "spread",
            v["spread"],
            "selected",
            selected,
            round(report["seconds"], 1),
            flush=True,
        )

    evaluate(0)
    for step, j in enumerate(np.random.default_rng(206).permutation(len(keys)), 1):
        key = keys[j]
        batch = train[key]
        x, idx = energy_scan(key, batch)
        opt.zero_grad(set_to_none=True)
        score = model(x)[idx]
        loss, _ = class_transport(score, batch["label"])
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if step == 1:
            report["first_gradient"] = energy_groups(model)
        opt.step()
        if step in (1, 2) or step % 16 == 0:
            print(
                f"{name} {step} loss {float(loss.detach()):.6g} gradient {float(gradient):.6g} elapsed {time.monotonic() - start:.1f}s peak {torch.cuda.max_memory_allocated() / 1.0e9:.2f} GB",
                flush=True,
            )
        if step in (49, 196, 392):
            evaluate(step)
    del opt, model, params, score, loss
    initial = torch.load(ENERGY / "initial.pt", map_location="cpu", weights_only=True)
    model = ATGFormer.load(path if selected else ENERGY / "initial.pt")
    report["changes"] = energy_groups(model, initial=initial)
    if energy_metrics(model, valid) != history[selected]:
        raise ValueError("Saved model did not reproduce selection")
    report["transfer"] = energy_metrics(model, known_samples("transfer"))
    report["seconds"] = time.monotonic() - start
    p.write_json(record, report)
    print(
        name, "selected", selected, "transfer", report["transfer"]["loss"], flush=True
    )


@torch.no_grad()
def initialize_retention():
    """Set units on matched training rows without changing any decision."""
    weights, parent, _ = load_model(INITIAL)
    net = RetentionAttention(int(weights["fine_support.count"])).cuda()
    net.inherit(parent)
    train = normal_data("train", joint=True)
    set_region_scale(net.region, train)
    pairs = aligned_repeats("train", train)
    i = pairs["index"]
    values = torch.cat([net.covariates(gather(train, b)) for b in i.split(CHUNK)])
    std, mean = torch.std_mean(values.double(), dim=0)
    net.location.copy_(mean)
    net.scale.copy_(std.clamp_min(1e-6))
    observed = (
        pairs["next_reference_ids"][:, :, None] == train["reference_ids"][i, None, :]
    ).any(2)
    net.average.copy_(observed.double().mean())
    net.control_limits.copy_(net.quantiles)
    audit_initial(net, normal_data("calibration"))
    save_model(RETENTION / "initial.pt", weights, net, "maximum")
    print(
        f"Registered {len(i):,} pairs, retention {float(net.average):.8f}, {sum(v.numel() for v in net.parameters()):,} parameters"
    )


def retention_step(net, data, pairs, idx, paired):
    """One unpaired task on all observations and one task on revisited surfaces."""
    y = net(gather(data, idx))
    d = gather(data, pairs["index"][paired])
    out = net.forecast(d, pairs["next_reference_ids"][paired])
    return dict(
        feature_error=y["feature_error"].mean(),
        shape_loss=y["shape_loss"].mean(),
        brier=region_loss(net, data, idx, y),
        **{k: v.mean() for k, v in out.items()},
    )


@torch.inference_mode()
def repeat_forecasts(net, data, pairs, control=None):
    n = len(pairs["index"])
    parts = []
    for i in range(0, n, CHUNK):
        sl = slice(i, i + CHUNK)
        d = gather(data, pairs["index"][sl])
        parts.append(
            net.forecast(
                d, pairs["next_reference_ids"][sl], control=control, report=True
            )
        )
    return {k: torch.cat([row[k] for row in parts]) for k in parts[0]}


def forecast_means(out):
    """Distinguish zero-support log losses from numerical failures in JSON."""
    result = {}
    for k, v in out.items():
        if k.endswith("_zeros"):
            result[k] = int(v.sum())
        elif k.endswith(("_identity", "_set")) and torch.isposinf(v).any():
            if not out[k.split("_")[0] + "_zeros"].any():
                raise ArithmeticError(f"Unexplained infinite loss in {k}")
            result[k] = None
        elif torch.isfinite(v).all():
            result[k] = float(v.double().mean())
        else:
            raise ArithmeticError(f"Nonfinite values in {k}")
    return result


@torch.inference_mode()
def retention_metrics(net, data, pairs, *, control=None):
    y = measure(net, data, control=control)
    row = {
        k: float(y[k].double().mean())
        for k in ("feature_error", "joint_loss", "shape_loss")
    }
    row["region"] = region_report(net.region, data, y["region_context"])
    row["forecast"] = forecast_means(repeat_forecasts(net, data, pairs, control))
    first = row["feature_error"] + row["shape_loss"] + row["region"]["brier"]
    row["objective"] = first + sum(
        row["forecast"][k]
        for k in ("scene_loss", "retention_brier", "conditional_loss")
    )
    row.update(
        rows=len(data["frame"]), pairs=len(pairs["index"]), release=float(net.release)
    )
    return row


def check_retention_learning(net, data, pairs):
    s = slice(0, 1024)
    losses = retention_step(net, data, pairs, s, s)
    norms = gradient_norms(
        net,
        losses,
        {
            "conditional_loss": ("inside", "outside"),
            "retention_brier": ("retention_weight", "release"),
            "scene_loss": ("keys", "stem.weight", "mix"),
            "brier": ("region_input", "region.output", "stem.weight"),
            "shape_loss": (
                "shape",
                "inside",
                "outside",
                "retention_weight",
                "stem.weight",
            ),
            "feature_error": ("values", "stem.weight"),
        },
    )
    with torch.no_grad():
        d = gather(data, pairs["index"][s])
        ids = pairs["next_reference_ids"][s]
        first = net.forecast(d, ids)
        changed = dict(d, local=d["local"].roll(1), feature=d["feature"].roll(1, 0))
        context = dict(
            d,
            local=d["local"].roll(1),
            context=d["context"].roll(1, 0),
            tokens=d["tokens"].roll(1, 0),
        )
        a, b = net.forecast(changed, ids), net.forecast(context, ids)
        for k, v in first.items():
            same, other = (a, b) if k == "scene_loss" else (b, a)
            torch.testing.assert_close(v, same[k], atol=0, rtol=0)
            if torch.equal(v, other[k]):
                raise ValueError(f"No response to the visible input in {k}")
        clean = net(d)
        changed = net(dict(d, local=d["local"].roll(1)))
        for k in ("reference_surprise", "retention", "region_context", "feature_error"):
            torch.testing.assert_close(clean[k], changed[k], atol=0, rtol=0)
        if torch.equal(clean["shape_loss"], changed["shape_loss"]):
            raise ValueError("Insensitivity to the observed local code")
    return norms


def fit_retention_attention():
    """Train a single verifier. Recompute the two interventions at the selected weights."""
    from copy import deepcopy

    path = RETENTION / "initial.pt"
    if (RETENTION / "normal.json").exists():
        raise FileExistsError(RETENTION / "normal.json")
    weights, net, _ = load_model(path)
    calib = normal_data("calibration")
    audit_initial(net, calib)
    train = normal_data("train", joint=True)
    selection = normal_data("selection", joint=True)
    train_pairs = aligned_repeats("train", train)
    test_pairs = aligned_repeats("selection", selection)
    stream = batches(len(train["local"]), max(p.UPDATES), 1024)
    registered = batches(len(train_pairs["index"]), max(p.UPDATES), 1024, seed=207)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    start = time.monotonic()
    best = None
    history = {}
    for step in range(max(p.UPDATES) + 1):
        if step:
            net.train()
            opt.zero_grad(set_to_none=True)
            values = retention_step(
                net, train, train_pairs, next(stream), next(registered)
            )
            sum(values.values()).backward()
            opt.step()
            with torch.no_grad():
                net.release.clamp_min_(0)
        if step not in p.UPDATES:
            continue
        net.eval()
        summary = retention_metrics(net, selection, test_pairs)
        history[step] = summary
        f = summary["forecast"]
        error = summary["objective"]
        if not math.isfinite(error):
            raise ArithmeticError("Nonfinite retention objective")
        print(
            f"Update {step}, total {error:.6f}, retention Brier {f['retention_brier']:.6f}, center {f['center_identity']}, product {f['product_identity']}, {time.monotonic() - start:.1f}s",
            flush=True,
        )
        if best is None or error < best[1]:
            best = step, error, deepcopy(net)
    step, _, net = best
    result = dict(
        selected=step,
        history=history,
        training=len(train["local"]),
        pairs=len(train_pairs["index"]),
        average=float(net.average),
    )
    if step:
        result["gradients"] = check_retention_learning(net, selection, test_pairs)
        transfer = normal_data("transfer", joint=True)
        held = aligned_repeats("transfer", transfer)
        for name, limits in zip(
            (None, *net.controls), (net.quantiles, *net.control_limits)
        ):
            limits.copy_(
                calibration(
                    calibration_values(net, calib, control=name), MEASUREMENTS[:3]
                )
            )
            result[name or "retention"] = dict(
                quantiles=limits.tolist(),
                selection=retention_metrics(net, selection, test_pairs, control=name),
                transfer=retention_metrics(net, transfer, held, control=name),
            )
        if result["retention"]["selection"] != history[step]:
            raise ValueError("Selected repeat predictions did not reproduce")
        save_model(RETENTION / "retention.pt", weights, net, "additive")
    result.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(RETENTION / "normal.json", result)
    print(f"Selected {step}, peak {result['peak_gpu_bytes'] / 1e9:.2f} GB", flush=True)


def check_region_parent(network, parent):
    state = parent.state_dict()
    for key, value in network.state_dict().items():
        if not key.startswith("region.") and not torch.equal(state[key], value):
            raise ValueError(f"Spatial comparison changed {key}")


def score_with_controls(model, directory, checkpoint):
    """Evaluate locked controls on the same native returns and sensor weights."""
    directory, checkpoint = directory.resolve(), checkpoint.resolve()
    use_shared = directory == SHARED
    use_retention = directory == RETENTION
    if use_retention and checkpoint == RETENTION / "retention.pt":
        companion_path = checkpoint
        exports = {
            name: "additive" for name in ("retention-hard", *model.network.controls)
        }
    elif use_shared and checkpoint == SHARED / "shared.pt":
        companion_path = SHARED / "independent.pt"
        exports = {
            "shared-hard": "additive",
            "independent": "additive",
            "uncoupled": "additive",
        }
    elif directory == REGIONS and checkpoint == REGIONS / "attention.pt":
        companion_path = PAIRED / "aligned.pt"
        exports = {"paired": "paired", "context": "additive", "context-max": "maximum"}
    else:
        raise ValueError("Control export requires the corresponding fitted primary")
    if use_retention:
        weights, parent, mode = model.sensor.weights, model.network, model.mode
        if not isinstance(parent, RetentionAttention) or mode != "additive":
            raise ValueError("Incorrect retention model")
    else:
        weights, parent, mode = load_model(companion_path)
    if use_shared:
        if not model.network.shared or parent.shared:
            raise ValueError("Incorrect factorization")
    elif not use_retention:
        check_region_parent(model.network, parent)
    if (
        mode != model.mode
        or weights.keys() != model.sensor.weights.keys()
        or any(not torch.equal(model.sensor.weights[k], v) for k, v in weights.items())
    ):
        raise ValueError("Unmatched readout or sensor")
    state = directory / "prediction.json"
    i = json.loads(state.read_text())["scans"] if state.exists() else 0
    n = sum(p.STU_RECORDS[k][0] for k in p.VALIDATION)
    offset = sum(p.STU_RECORDS[k][0] for k in p.VALIDATION[:i])
    p.disk_check(4 * (1 + len(exports)) * (n - offset) + 150_000_000)
    confidence = None
    if use_shared:
        if any(p.STU_RECORDS[k][0] % 8 for k in p.VALIDATION):
            raise ValueError("Native scan does not end on a byte boundary")
        confidence = np.lib.format.open_memmap(
            directory / "confidence.partial.npy",
            "r+" if i else "w+",
            dtype=np.uint8,
            shape=(n // 8,),
        )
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
        if use_retention or use_shared:
            raw = trace["scaled"].numpy()
            trace["A"] = torch.from_numpy(
                scan_iqr(space.dilate(space.median(raw, same=False)))
            )
        if use_retention:
            results = {"retention-hard": readout(trace, space, mode)[1]}
            # The center is absent from the region query. The two controls
            # share these spatial weights and differ only in C and L.
            membership = parent.region.memberships(trace, x[slots], space)
            trace["A"] = pool_appearance(trace["scaled"], membership, space)
            for name in parent.controls:
                candidate = dict(trace, **support(parent, trace, control=name))
                results[name] = readout(candidate, space, mode, membership)[1]
        elif use_shared:
            # One bit per native slot for post-scoring analysis only.
            high = np.zeros(len(x), bool)
            high[slots] = trace["confidence"].cpu().numpy() >= 0.95
            confidence[offset // 8 : (offset + len(x)) // 8] = np.packbits(high)
            results = {"shared-hard": readout(trace, space, mode)[1]}
            no_update = dict(trace, **support(model.network, trace, condition=False))
            results["uncoupled"] = model.pool(
                no_update, x[slots], space, model.network.region
            )[1]
            del no_update
            trace.update(support(parent, trace))
            results["independent"] = model.pool(trace, x[slots], space, parent.region)[
                1
            ]
        else:
            membership = parent.region.memberships(trace, x[slots], space)
            trace["A"] = pool_appearance(trace["scaled"], membership, space)
            results = {
                name: readout(trace, space, read, membership)[1]
                for name, read in exports.items()
            }
        for name, score in results.items():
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
            if confidence is not None:
                confidence.flush()
            if i % 250 == 0:
                p.disk_check(
                    4 * (1 + len(exports)) * (n - offset)
                    + ((n - offset) // 8 if use_shared else 0)
                )
        return primary

    p.score_validation(predict, directory, checkpoint)
    if offset != n:
        raise ValueError("Parent prediction length changed")
    if confidence is not None:
        confidence.flush()
        (directory / "confidence.partial.npy").replace(directory / "confidence.npy")
    for name, output in companion.items():
        folder = directory.parent / name
        output.flush()
        (folder / "scores.partial.npy").replace(folder / "scores.npy")
        p.write_json(
            folder / "prediction.json",
            dict(
                scans=i,
                model=dict(
                    checkpoint=p.digest(
                        checkpoint
                        if name in ("shared-hard", "uncoupled")
                        else companion_path
                    ),
                    program=p.digest(__file__),
                    environment=p.digest(p.__file__),
                    pilot=False,
                ),
                readout=exports[name],
                intervention=name,
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "initialize",
            "collect",
            "fit",
            "regions",
            "repeats",
            "initialize-shared",
            "initialize-retention",
            "initialize-energy",
            "energy-gradient",
            "energy",
            "retention",
            "joint",
            "score",
        ),
    )
    parser.add_argument(
        "--include-parent", action="store_true", help="Also export registered controls."
    )
    parser.add_argument(
        "--decoder-only",
        action="store_true",
        help="Hold encoder and templates fixed in the energy control.",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    p.configure_runtime()
    if args.action == "initialize":
        return initialize()
    if args.action == "collect":
        return collect_normal()
    if args.action == "repeats":
        return collect_repeats()
    if args.action == "energy-gradient":
        return energy_gradient()
    if args.action == "energy":
        return fit_energy(args.decoder_only)
    if args.action == "initialize-energy":
        return initialize_energy()
    if args.action == "initialize-retention":
        return initialize_retention()
    if args.action == "retention":
        return fit_retention_attention()
    if args.action == "initialize-shared":
        return initialize_shared()
    if args.action == "joint":
        return fit_shared()
    if args.action == "regions":
        return fit_regions()
    if args.action == "fit":
        return fit()
    if args.checkpoint is None or args.directory is None:
        parser.error("Scoring requires --checkpoint and --directory")
    weights = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    if "decoder.project.weight" in weights:
        if args.include_parent:
            parser.error("Energy checkpoints each deploy one network")
        model = ATGFormer.load(args.checkpoint)
    else:
        model = FrozenATG(args.checkpoint)
    if args.include_parent:
        return score_with_controls(model, args.directory, args.checkpoint)
    p.score_validation(model.predict, args.directory, args.checkpoint)


if __name__ == "__main__":
    main()
