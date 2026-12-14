"""Single-scan semantic OOD segmentation by spatially verified normal support."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

import prepare as p
import revisits

KIND = "spatial-ranking-trace"
RUNS = p.ROOT / "assets/runs"
DEFAULT_CHECKPOINT = RUNS / "ranking/initial.pt"
BLOCK = 4096


def observations(obs, raw=None, *, graph=False):
    """Keep native channels. Measure two rings in the scanner's radial/tangent/up axes.

    The first 8 other returns and the next 24 span two local sampling scales.
    Geometry sees only metric XYZ. Context measures surrounding class support
    and compares the center with those neighbors, never the anomaly scores.
    Raw truth, if provided, is used only for separate edge targets.
    """
    device = obs.features.device
    xyz = torch.as_tensor(obs.xyz, device=device, dtype=torch.float32)
    n = len(xyz)
    if n == 0 or not torch.isfinite(xyz).all() or not (xyz.norm(dim=1) > 0).all():
        raise ValueError("Expected nonzero finite measured returns")
    k = min(32, n - 1)
    if k:
        ids = cKDTree(obs.xyz).query(obs.xyz, k=k + 1, workers=p.THREADS)[1]
        # Remove self by identity even for multiple returns at the same XYZ.
        mask = ids == np.arange(n)[:, None]
        missing = ~mask.any(1)
        mask[missing, -1] = True
        idx = torch.as_tensor(ids[~mask].reshape(n, k), device=device)
    else:
        idx = torch.zeros((1, 1), device=device, dtype=torch.long)
    prob = obs.logits.softmax(1)
    if raw is not None:
        labels = torch.as_tensor(raw["allowed"], device=device)
        inst = torch.as_tensor(raw["instance"].astype(np.int64), device=device)
        classes = labels.long().argmax(1).masked_fill(~labels.any(1), -1)
    descriptors, targets = [], []
    for start in range(0, n, BLOCK):
        sl = slice(start, start + BLOCK)
        center = xyz[sl]
        radius = center.norm(dim=1)
        theta = torch.atan2(center[:, 1], center[:, 0])
        cos, sin = theta.cos()[:, None], theta.sin()[:, None]
        geometry, context, quality, edges = [], [], [], []
        for neighbors in (idx[sl, :8], idx[sl, 8:] if k > 8 else idx[sl]):
            x, y, z = (xyz[neighbors] - center[:, None]).unbind(2)
            offsets = torch.stack((cos * x + sin * y, cos * y - sin * x, z), 2)
            rms = offsets.square().sum(2).mean(1).sqrt()
            # Retain physical size separately from dimensionless patch shape.
            delta = offsets / rms.clamp_min(torch.finfo(x.dtype).eps)[:, None, None]
            moment = (delta.transpose(1, 2) @ delta) / neighbors.shape[1]
            geometry.extend(
                (
                    delta.mean(1),
                    moment[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]],
                    rms.log1p()[:, None],
                )
            )
            mean = prob[neighbors].mean(1)
            agreement = (mean * prob[sl]).sum(1)
            context.extend((mean, agreement[:, None], mean.norm(dim=1, keepdim=True)))
            quality.append(rms.log1p())
            if raw is not None:
                ci, cj = classes[sl, None], classes[neighbors]
                ii, ij = inst[sl, None], inst[neighbors]
                # Annotated things require a real instance for a positive edge.
                known = (ci >= 0) & (cj >= 0)
                things = ci < 8
                known &= (ci != cj) | ~things | ((ii > 0) & (ij > 0))
                same = (ci == cj) & (~things | (ii == ij))
                edges.append(torch.stack(((known & same).sum(1), known.sum(1)), 1))
        q = torch.stack((radius.log(), center[:, 2] / radius, *quality), 1)
        descriptors.append(
            torch.cat((obs.features[sl], obs.logits[sl], *geometry, *context, q), 1)
        )
        if raw is not None:
            targets.append(torch.stack(edges, 1))
    output = (torch.cat(descriptors), torch.cat(targets) if targets else None)
    return (*output, idx[:, :8]) if graph else output


def parts(x, features, classes):
    return x.split((features + classes, 20, 2 * (classes + 2), 4), dim=-1)


def edge_design(x, features, classes):
    """Per-ring coherence features shared by the supervised and deployed readout."""
    _, g, c, q = parts(x, features, classes)
    return torch.cat(
        (
            torch.ones_like(q[..., :1]),
            q,
            c[..., classes : classes + 2],
            c[..., -2:],
            g[..., 9:10],
            g[..., -1:],
        ),
        -1,
    )


def projection(left, center, right):
    """Closest location on a segment. A singleton reference uses its first endpoint."""
    d = right - left
    w = ((center - left) * d).sum(-1) / d.square().sum(-1).clamp_min(
        torch.finfo(d.dtype).tiny
    )
    return w.clamp(0, 1)


def check_triplet(triple, unit, features, classes):
    """An intermediate scan tests prediction, never template selection or fitting.

    Test transfer of a position estimated in one view to the other, separately
    from a fit using the target itself. Reversing G preserves both marginal
    segments exactly. A matched donor replaces the complete final endpoint.
    """
    idx, raw, z = zip(*triple)
    i, j, k, donor, valid = revisits.match(*raw)
    if not valid.any():
        return dict(frames=idx, registered=len(j), tested=0)
    rows = [t[v[valid]].double() / unit for t, v in zip((*z, z[2]), (i, j, k, donor))]
    a, g, _, _ = parts(torch.stack(rows), features, classes)

    def error(x):
        return x.square().mean(-1)

    def transfer(source, target):
        left, m, r, d = target
        w = projection(*source[:3])[:, None]
        gold = projection(left, m, r)[:, None]
        return torch.stack(
            [
                error(m - left),
                error(m - r),
                error(m - (left + r) / 2),
                error(m - left.lerp(r, w)),
                error(m - left.lerp(r, 1 - w)),
                error(m - left.lerp(r, gold)),
                error(m - left.lerp(d, projection(left, m, d)[:, None])),
            ],
            1,
        )

    def joint(a, g):
        x = torch.cat((a / math.sqrt(a.shape[-1]), g / math.sqrt(g.shape[-1])), 2)
        left, m, r = x[:3]
        return (m - left.lerp(r, projection(left, m, r)[:, None])).square().sum(1)

    true = joint(a, g)
    swapped = joint(a, g[[2, 1, 0, 3]])
    return dict(
        frames=idx,
        registered=len(j),
        tested=int(valid.sum()),
        appearance_to_geometry=transfer(a, g).mean(0).tolist(),
        geometry_to_appearance=transfer(g, a).mean(0).tolist(),
        shared=true.mean().item(),
        swapped=swapped.mean().item(),
        by_raw_label=np.bincount(raw[1]["raw_label"][j[valid]].astype(int)).tolist(),
    )


def frame(host, raw):
    obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
    if not np.array_equal(obs.ids, raw["slots"]):
        raise ValueError("Host mapping changed")
    return obs, observations(obs, raw)


def centered(gram):
    count = gram[0, 0]
    mu = gram[0, 1:] / count
    var = gram[1:, 1:].diag() / count - mu.square()
    return mu, var.clamp_min(0).sqrt().masked_fill(var <= 0, 1)


def representative_rows(labels, limit):
    """Deterministic stratified candidate set, including unmapped normals (-1)."""
    reps = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        n = min(len(rows), limit)
        reps.append(rows[(np.arange(n) * 2 + 1) * len(rows) // (2 * n)])
    return np.concatenate(reps)


@torch.no_grad()
def collect(host, population, *, external=False):
    """All fit returns contribute to moments, spatial supervision and class coverage.

    Candidate storage is bounded per scan and stratum. Sources contain sequence,
    frame, original return slot and instance. Probes supply no coefficients.
    """
    if external:
        import cudal

        groups = (((seq, idx),) for seq, idx in population)
    else:
        groups = revisits.triples(population)
    gram = edge_gram = 0
    count = 0
    candidates = []
    repeats = []
    histogram = 0
    for number, group in enumerate(groups, 1):
        triple = []
        for key, record in group:
            if external:
                seq, idx = key, record
                raw = cudal.read(seq, idx)
            else:
                seq, idx = 206, key
                raw = revisits.read(record)
            obs, (z, edges) = frame(host, raw)
            nf, nc = obs.features.shape[1], obs.logits.shape[1]
            rows = np.flatnonzero(raw["normal"])
            labels = np.where(raw["allowed"].any(1), raw["allowed"].argmax(1), -1)
            histogram = histogram + np.bincount(labels[rows] + 1, minlength=nc + 1)
            count += len(rows)
            triple.append((idx, raw, z))
            x = z[rows].double()
            design = torch.cat((torch.ones_like(x[:, :1]), x), 1)
            gram = gram + design.T @ design
            e = edge_design(x, nf, nc)
            targets = edges[rows].double()
            edge_gram = edge_gram + torch.stack(
                [
                    e.T @ torch.cat((e * t[:, 1:], t[:, :1]), 1)
                    for t in targets.unbind(1)
                ]
            )
            subset = rows[representative_rows(labels[rows], 16)]

            def source(raw, idx, ids):
                return torch.from_numpy(
                    np.column_stack(
                        (
                            np.full(len(ids), seq),
                            np.full(len(ids), idx),
                            raw["slots"][ids],
                            raw["instance"][ids],
                        )
                    ).astype(np.int64)
                )

            def enroll(ids, end, src):
                values = z[ids].cpu()
                sources = source(raw, idx, ids)
                candidates.append(
                    (
                        torch.stack((values, end), 1),
                        torch.stack((sources, src), 1),
                        torch.from_numpy(labels[ids]),
                    )
                )

            enroll(subset, z[subset].cpu(), source(raw, idx, subset))
        if not external:
            (fi, first, left), (_, middle, mid), (_, last, right) = triple
            i, j, k, _, _ = revisits.match(first, middle, last)
            if len(k):
                chosen = representative_rows(labels[k], 32)
                enroll(k[chosen], left[i[chosen]].cpu(), source(first, fi, i[chosen]))
                # A real withheld middle return is the training target, not an interpolated point.
                repeats.append(
                    torch.stack(
                        (left[i[chosen]], mid[j[chosen]], right[k[chosen]]), 1
                    ).cpu()
                )
        if number % 10 == 0:
            print("Normal groups", number, "eligible", count, flush=True)
    if not external and len(population) != number * 3:
        raise ValueError("An incomplete fit triple would discard normal returns")
    bank, sources, types = (torch.cat(t) for t in zip(*candidates))
    return dict(
        features=nf,
        classes=nc,
        gram=gram.cpu(),
        edges=edge_gram.cpu(),
        counts=torch.from_numpy(histogram),
        bank=bank,
        sources=sources,
        labels=types,
        repeats=torch.cat(repeats) if repeats else None,
        host=p.HOST_SHA,
    )


@torch.no_grad()
def study(host, destination):
    start = time.perf_counter()
    fit, probe, _ = p.normal_populations()
    stat = collect(host, fit)
    if stat["counts"].sum() != 38_189_873:
        raise ValueError("STU fit population changed")
    torch.save(stat, destination / "normal.pt")
    _, unit = centered(stat["gram"])
    rows = []
    for records in revisits.triples(probe):
        triple = []
        for idx, rec in records:
            raw = revisits.read(rec)
            _, (x, _) = frame(host, raw)
            triple.append((idx, raw, x))
        rows.append(
            check_triplet(triple, unit.cuda(), stat["features"], stat["classes"])
        )
    result = dict(
        steps=0,
        counts=stat["counts"].tolist(),
        fit_triples=len(stat["repeats"]),
        candidate_pairs=len(stat["bank"]),
        probe=rows,
        columns=[
            "first",
            "last",
            "midpoint",
            "transfer",
            "reversed_transfer",
            "target_projection",
            "donor_projection",
        ],
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(destination / "study.json", result)
    print("Study", result["seconds"], "seconds", flush=True)


def regions(obs):
    """Native class components of touching 30 cm voxels, as in Direct Field.

    The padded grid keeps adjacency across opposite grid faces impossible.
    Membership is fixed. All region score statistics below are differentiable.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor(obs.xyz / 0.3).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    semantic = obs.logits.argmax(1).cpu().numpy()
    keys = semantic * int(np.prod(shape)) + np.ravel_multi_index(cells.T, shape)
    unique, inverse = np.unique(keys, return_inverse=True)
    sources, targets = [], []
    for dx in range(2):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                wanted = unique + (dx * shape[1] + dy) * shape[2] + dz
                hit = np.searchsorted(unique, wanted).clip(max=len(unique) - 1)
                valid = unique[hit] == wanted
                sources.append(np.flatnonzero(valid))
                targets.append(hit[valid])
    src = np.concatenate(sources)
    graph = coo_matrix(
        (np.ones(len(src), dtype=bool), (src, np.concatenate(targets))),
        shape=(len(unique), len(unique)),
    )
    _, group = connected_components(graph, directed=False)
    group = group[inverse].astype(np.int64)
    order = np.argsort(group, kind="stable")
    return tuple(
        torch.as_tensor(v, device=obs.logits.device)
        for v in (group, order, np.bincount(group))
    )


def scan_graph(obs, near):
    xyz = torch.as_tensor(obs.xyz, device=near.device, dtype=torch.float64)
    dist = (xyz[:, None] - xyz[near]).norm(dim=2)
    prob = obs.logits.double().softmax(1)
    agreement = (prob[:, None] * prob[near]).sum(2)
    return near, dist, agreement, regions(obs)


def robust(x):
    low, center, high = torch.quantile(x, x.new_tensor([0.25, 0.5, 0.75]), dim=0)
    width = high - low
    return (x - center) / torch.where(width > 1.0e-10, width, 1.0)


class Encoder(nn.Module):
    """A shared nonlinear change of coordinates, exactly identity at enrollment."""

    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, size, dtype=torch.double))

    def forward(self, x):
        return x + x.tanh() @ self.weight


class SERVE(nn.Module):
    """Independent marginal support, joint witnesses and one spatial readout."""

    def __init__(self, features, classes, capacity):
        super().__init__()
        if capacity < 4:
            raise ValueError("Fourth-neighbor support needs at least four templates")
        self.config = dict(features=features, classes=classes, capacity=capacity)
        self.features, self.classes = features, classes
        width = features + 3 * classes + 28
        self.register_buffer("bank", torch.zeros(capacity, 2, width))
        self.register_buffer("sources", torch.zeros(capacity, 2, 4, dtype=torch.long))
        self.register_buffer("labels", torch.full((capacity,), -1, dtype=torch.long))
        self.register_buffer("center", torch.zeros(width, dtype=torch.double))
        self.register_buffer("unit", torch.ones(width, dtype=torch.double))
        self.register_buffer(
            "quantiles",
            torch.tensor([0.0, 0.5, 1.0, 1.5], dtype=torch.double).repeat(6, 1),
        )
        self.register_buffer(
            "range_centers", torch.tensor([6.0, 15.0, 27.0, 43.0], dtype=torch.double)
        )
        self.register_buffer("range_scales", torch.ones(4, dtype=torch.double))
        self.register_buffer("boundary", torch.tensor(1.0, dtype=torch.double))

        def parameter(*dims):
            return nn.Parameter(torch.zeros(*dims, dtype=torch.double))

        self.appearance = Encoder(features)
        self.semantic = Encoder(classes)
        self.geometry = Encoder(20)
        self.context = Encoder(2 * (classes + 2))
        # Both observed states of a template move together in the shared metric.
        self.templates = parameter(capacity, features + 20 + 2 * (classes + 2))
        self.shape = parameter(10, 10)
        self.reliability = parameter(2, 4)
        self.edge = parameter(2, 11)
        self.match = parameter(2)
        self.appearance_gain = parameter(2)
        self.range_gain = parameter(4)
        self.order = parameter(2, 36)
        self.tail = parameter(4)
        self.propagate = nn.Parameter(
            torch.tensor([-1.0, 1.0, -1.0], dtype=torch.double)
        )
        self.interaction = parameter(3, 4)
        self.region = nn.Parameter(
            torch.tensor([0.0, -1.0, -1.0, 1.0], dtype=torch.double)
        )

    def permitted(self, seq, idx):
        return ~(
            (self.sources[:, :, 0] == seq) & ((self.sources[:, :, 1] - idx).abs() <= 10)
        ).any(1)

    def encode(self, x, reference=False):
        a, _, c, _ = parts(x.double(), self.features, self.classes)
        _, g, _, q = parts(
            (x.double() - self.center) / self.unit, self.features, self.classes
        )
        feature, logits = a.split((self.features, self.classes), -1)
        feature = self.appearance(F.normalize(feature, dim=-1))
        logits = self.semantic(logits)
        geometry = self.geometry(g) / math.sqrt(20)
        context = self.context(c)
        if reference:
            da, dg, dc = (self.templates.tanh()[:, None]).split(
                (self.features, 20, context.shape[-1]), -1
            )
            feature = feature + da / math.sqrt(self.features)
            geometry = geometry + dg / math.sqrt(20)
            context = context + dc / math.sqrt(context.shape[-1])
        return F.normalize(feature, dim=-1), geometry, context, logits, q

    @staticmethod
    @torch.no_grad()
    def retrieve(a, g, bank, mask, scale, labels, truth):
        """Exact search over both observations of every admissible template.

        Only the discrete indices leave this routine. Recompute selected distances
        with gradients, always using the same endpoint across modalities for T.
        """

        def distance(x, y):
            y = y.flatten(0, 1)
            d = x.square().sum(1, keepdim=True) + y.square().sum(1) - 2 * x @ y.T
            return d.reshape(len(x), -1, 2)

        da, dg = distance(a, bank[0]), distance(g, bank[1])
        if mask is not None:
            da.masked_fill_(~mask[..., None], torch.inf)
            dg.masked_fill_(~mask[..., None], torch.inf)

        def nearest(d, k):
            best, state = d.min(2)
            ids = best.topk(k, largest=False).indices
            return 2 * ids + state.gather(1, ids)

        ia = nearest(da, 4)[:, -1]
        ig = nearest(dg, 1)[:, 0]
        joint = da * scale[0] + dg * scale[1]
        ids = nearest(joint, 4)
        if truth is None:
            return ia, ig, ids, None
        cost, state = joint.min(2)
        same = truth[:, None] == labels
        own, i = cost.masked_fill(~same, torch.inf).min(1)
        other, j = cost.masked_fill(same | (labels < 0), torch.inf).min(1)
        valid = (truth >= 0) & own.isfinite() & other.isfinite()
        pair = torch.stack((i, j), 1)
        return ia, ig, ids, (2 * pair + state.gather(1, pair), valid)

    def measure(self, x, bank, mask=None, truth=None, *, identity=None, reliable=True):
        a, g, c, logits, q = self.encode(x)
        ba, bg, bc, bl, _ = (b.flatten(0, 1) for b in bank)
        scale = self.match.tanh().softmax(0)
        ia, ig, ids, pair = self.retrieve(a, g, bank, mask, scale, self.labels, truth)
        ambiguity = p.semantic_ambiguity(-logits)
        radius = (a - ba[ia]).norm(dim=1)
        distance = (g - bg[ig]).norm(dim=1)
        # Predict the inner patch from the outer ring in the same physical basis.
        residual = (g[:, :10] - g[:, 10:] @ self.shape).norm(dim=1)
        precision = (
            (q @ self.reliability.T).tanh().exp()
            if reliable
            else torch.ones_like(q[:, :2])
        )
        coherence = edge_design(x.double(), self.features, self.classes) @ self.edge.T
        coherence = (coherence - 0.5).mul(4).sigmoid()

        def joint(indices):
            delta = torch.cat(
                (
                    (a[:, None] - ba[indices]) * scale[0].sqrt(),
                    (g[:, None] - bg[indices]) * scale[1].sqrt(),
                ),
                2,
            )
            return delta.norm(dim=2)

        d = joint(ids)
        # Rerank real paired witnesses by ring context and semantic compatibility.
        # Untyped references keep the native soft distribution. Class labels
        # never exclude a candidate or turn a host error into an anomaly target.
        labels = self.labels if identity is None else identity
        types = labels[ids // 2]
        ref = bl[ids].softmax(2)
        typed = F.one_hot(types.clamp_min(0), self.classes).to(ref)
        ref = torch.where((types >= 0)[..., None], (ref + typed) / 2, ref)
        mismatch = (logits.softmax(1)[:, None] - ref).norm(dim=2)
        rings = (c[:, None] - bc[ids]).reshape(len(x), 4, 2, -1).norm(dim=3)
        mismatch = mismatch + (coherence[:, None] * rings).mean(2)
        weights = (-(d + mismatch)).softmax(1)
        verify = (weights * mismatch).sum(1)
        values = torch.stack(
            (
                ambiguity,
                radius,
                distance,
                residual * precision[:, 0],
                d[:, 0],
                verify * precision[:, 1],
            ),
            1,
        )
        result = dict(
            values=values, coherence=coherence, witnesses=ids, weights=weights
        )
        if pair is not None:
            comparison, valid = pair
            result.update(pair=joint(comparison), valid=valid)
        return result

    def local(
        self, x, mask=None, truth=None, *, reverse=False, identity=None, reliable=True
    ):
        bank = self.encode(self.bank, reference=True)
        if reverse:
            bank = (bank[0], bank[1].roll(1, 0), *bank[2:])
        blocks = []
        for start in range(0, len(x), BLOCK):
            sl = slice(start, start + BLOCK)
            allow = mask if mask is None or mask.ndim == 1 else mask[sl]
            target = None if truth is None else truth[sl]
            blocks.append(
                self.measure(
                    x[sl], bank, allow, target, identity=identity, reliable=reliable
                )
            )
        return {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}

    def pool(self, x, near, dist, stage):
        """Start at the exact local median, followed by a local maximum.

        Learn contrasts of valid order statistics only. Their coefficients
        sum to one for every valid count, including singletons.
        """
        valid = dist <= (1.0 if stage == 0 else 0.25)
        values = (
            torch.cat((x[:, None], x[near].masked_fill(~valid, torch.inf)), 1)
            .sort(1)
            .values
        )
        last = valid.sum(1)
        row = torch.arange(len(x), device=x.device)
        base = (
            values[row, last]
            if stage
            else (values[row, last // 2] + values[row, (last + 1) // 2]) / 2
        )
        # k neighbors give k adjacent differences. Pack 1+...+8 coefficients
        # per stage. A singleton has no contrast and requires no parameter.
        ranks = torch.arange(near.shape[1], device=x.device)
        valid_gap = ranks[None] < last[:, None]
        indices = (last * (last - 1) // 2)[:, None] + ranks
        delta = self.order[stage, indices.masked_fill(~valid_gap, 0)].tanh()
        finite = values.masked_fill(~values.isfinite(), 0.0)
        gaps = finite.diff(dim=1).masked_fill(~valid_gap, 0.0)
        return base + (delta * gaps).sum(1) / (last + 1)

    def readout(self, local, graph, *, mode="full"):
        near, dist, agreement, (group, order, counts) = graph
        values = local["values"]
        low, center, high, upper = self.quantiles.T
        width = high - low
        pair = (
            (values[:, :2] - center[:2]) / width[:2] * self.appearance_gain.tanh().exp()
        )
        a = pair.sum(1)
        if mode in ("no_radius", "no_templates"):
            a = pair[:, 0]
        if mode == "no_ambiguity":
            a = pair[:, 1]
        knots = self.range_centers
        r = local["range"].clamp(knots[0], knots[-1])
        hi = torch.searchsorted(knots, r).clamp(1, len(knots) - 1)
        lo = hi - 1
        scales = self.range_scales * self.range_gain.tanh().exp()
        a = a / torch.lerp(
            scales[lo], scales[hi], (r - knots[lo]) / (knots[hi] - knots[lo])
        )
        if mode != "no_spatial":
            a = self.pool(self.pool(a, near, dist, 0), near, dist, 1)
        a = robust(a)
        # Each auxiliary channel has its own normal upper tail. A smooth ramp
        # is bounded in [0,1] and preserves the signed, unbounded appearance path.
        z = (values[:, 2:] - upper[2:]) / width[2:] * self.tail.tanh().exp()
        excess = F.softplus(z, beta=8) - F.softplus(z - 1, beta=8)
        g = excess[:, :2].amax(1)
        t = excess[:, 2:].sum(1)
        if mode == "appearance":
            return a
        if mode == "geometry":
            return g
        if mode == "no_geometry":
            g = torch.zeros_like(g)
        if mode in ("no_verifier", "no_templates"):
            t = torch.zeros_like(t)
        if mode == "no_templates":
            g = excess[:, 1]
        if mode != "no_spatial":
            # Verification evidence propagates along short, coherent edges
            # with similar local scores. The center can retain its own evidence.
            inputs = torch.stack(
                (dist.log1p(), agreement, (t[:, None] - t[near]).abs()), 2
            )
            weights = (inputs @ self.propagate).softmax(1)
            t = (t + (weights * t[near]).sum(1)) * 0.5
        point = torch.stack((a, g, t), 1)
        features = torch.cat(
            (point.tanh(), local["coherence"].mean(1, keepdim=True)), 1
        )
        gains = 3 * (features @ self.interaction.T).tanh().softmax(1)
        components = point * gains
        score = components.sum(1)
        if mode in ("no_region", "no_spatial"):
            return score
        # Sorted segment reduction avoids unordered scatter sums on CUDA.
        stats = torch.stack((score, score.square()), 1)
        mean, square = torch.segment_reduce(stats[order], "mean", lengths=counts).T
        spread = (square - mean.square()).clamp_min(0).log1p()
        gate = (
            self.region[0]
            + self.region[1] * counts.double().log()
            + self.region[2] * spread
        )
        delta = (mean[group] - score).tanh() * (
            gate[group] + self.region[3] * features[:, 3]
        ).sigmoid()
        if mode == "full":
            local["components"] = torch.cat((components, delta[:, None]), 1)
        return score + delta

    def forward(self, x, graph, mask=None, truth=None, *, evidence=None, controls=None):
        local = self.local(x, mask, truth)
        local["range"] = x[:, -4].double().exp()
        score = self.readout(local, graph)
        if evidence is not None:
            evidence.update(local)
            evidence["sources"] = self.sources.flatten(0, 1)[local["witnesses"]]
        if controls is not None:
            for name in (
                "appearance",
                "geometry",
                "no_geometry",
                "no_verifier",
                "no_radius",
                "no_ambiguity",
                "no_spatial",
                "no_region",
                "no_templates",
            ):
                controls[name] = self.readout(local, graph, mode=name)
            shuffled = self.labels.clone()
            typed = self.labels >= 0
            shuffled[typed] = self.labels[typed].roll(1)
            for name, options in (
                ("unpaired", dict(reverse=True)),
                ("permuted_labels", dict(identity=shuffled)),
                ("no_reliability", dict(reliable=False)),
            ):
                other = self.local(x, mask, truth, **options)
                other["range"] = local["range"]
                controls[name] = self.readout(other, graph)
        return score

    def predict(self, obs, *, evidence=None, controls=None):
        x, _, near = observations(obs, graph=True)
        score = self(x, scan_graph(obs, near), evidence=evidence, controls=controls)
        return dict(
            score=score, logits=obs.logits, semantic=obs.logits.argmax(1), slots=obs.ids
        )


def selected_candidates(stat, capacity):
    """Deterministic class and endpoint stratification with real representatives.

    Choose the closest measured pair to each centroid. Centroids are obtained
    by splitting in the actual A/G retrieval coordinates. Weight dispersion by
    square-root population per class to temper both prevalence and the strong
    rare-class oversampling of the candidate pool. Retain every stratum.
    """
    mean, unit = centered(stat["gram"])
    nf = stat["features"]
    start = nf + stat["classes"]
    sl = slice(start, start + 20)
    a = F.normalize(stat["bank"][:, :, :nf].double(), dim=2)
    g = (stat["bank"][:, :, sl].double() - mean[sl]) / unit[sl]
    features = torch.cat((a, g / math.sqrt(20)), 2).mean(1).numpy()
    label = stat["labels"] + 1
    frequency = torch.bincount(label, minlength=len(stat["counts"]))
    weight = (stat["counts"].double().sqrt() / frequency.clamp_min(1))[label].numpy()
    repeated = (stat["sources"][:, 0, 1] != stat["sources"][:, 1, 1]).long()
    groups = (stat["labels"] + 1) * 2 + repeated
    cells = [np.flatnonzero(groups.numpy() == g) for g in np.unique(groups)]
    if capacity < len(cells) or capacity > len(groups):
        raise ValueError("Template capacity must cover every observed stratum")

    def split_cost(ids):
        if len(ids) < 2:
            return -1, 0
        var = features[ids].var(0)
        return float(var.sum() * len(ids) * weight[ids[0]]), int(var.argmax())

    costs = [split_cost(ids) for ids in cells]
    while len(cells) < capacity:
        j = max(range(len(cells)), key=lambda j: costs[j][0])
        ids = cells[j]
        order = np.argsort(features[ids, costs[j][1]], kind="stable")
        cut = len(ids) // 2
        cells[j] = ids[order[:cut]]
        cells.append(ids[order[cut:]])
        costs[j] = split_cost(cells[j])
        costs.append(split_cost(cells[-1]))

    def medoid(ids):
        values = features[ids]
        return ids[np.square(values - values.mean(0)).sum(1).argmin()]

    return torch.from_numpy(np.asarray([medoid(ids) for ids in cells]))


def save(path, model, stage, **state):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(
            dict(
                kind=KIND,
                host=p.HOST_SHA,
                config=model.config,
                model=model.state_dict(),
                stage=stage,
                **state,
            ),
            tmp,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def restore(saved, device):
    if (
        saved.get("kind") != KIND
        or saved["host"] != p.HOST_SHA
        or saved.get("stage") not in ("initial", "joint")
        or (saved["stage"] == "initial" and saved.get("steps") != 0)
    ):
        raise ValueError("Expected a spatial ranking checkpoint with the fixed host")
    model = SERVE(**saved["config"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def load_model(path=DEFAULT_CHECKPOINT, *, device="cuda"):
    p.configure_runtime()
    return restore(torch.load(path, map_location="cpu", weights_only=True), device)


def epoch_order(size, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(size)


def same_instance(sources, labels, seq, truth, instances):
    """Conservatively withhold any reuse of a nonzero instance ID in its source class."""
    return (
        (instances[:, None] > 0)
        & (sources[:, 0, 0] == seq)
        & (instances[:, None] == sources[:, 0, 3])
        & (truth[:, None] == labels)
    )


def combine(*groups):
    result = {}
    for name in ("features", "classes", "host"):
        if len({g[name] for g in groups}) != 1:
            raise ValueError("Incompatible semantic providers")
        result[name] = groups[0][name]
    for name in ("gram", "edges", "counts"):
        result[name] = sum(g[name] for g in groups)
    for name in ("bank", "sources", "labels", "repeats"):
        rows = [g[name] for g in groups if g[name] is not None]
        result[name] = torch.cat(rows) if len(rows) > 1 else rows[0] if rows else None
    return result


def labeled_sample(host, seq, idx, record):
    if seq == 206:
        raw = revisits.read(record)
    else:
        import cudal

        raw = cudal.read(seq, idx)
    obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
    if not np.array_equal(obs.ids, raw["slots"]):
        raise ValueError("Host mapping changed")
    x, edges, near = observations(obs, raw, graph=True)
    allowed = raw["allowed"]
    truth = np.where(allowed.any(1), allowed.argmax(1), -1)
    return dict(
        obs=obs,
        x=x,
        graph=scan_graph(obs, near),
        edges=edges,
        eligible=torch.as_tensor(raw["normal"], device=x.device),
        truth=torch.as_tensor(truth, device=x.device),
        instances=torch.as_tensor(raw["instance"].astype(np.int64), device=x.device),
    )


def exclusion(model, sample, seq, idx, rows):
    mask = model.permitted(seq, idx) & ~same_instance(
        model.sources,
        model.labels,
        seq,
        sample["truth"][rows],
        sample["instances"][rows],
    )
    if mask.sum(1).min() < 4:
        raise ValueError("Too few disjoint normal references")
    return mask


def shape_regression(cov, observation_dtype):
    """Regress inner on outer shape without fitting the roundoff in its trace.

    Nondegenerate RMS-normalized second moments have trace one. Centering
    removes that direction. The covariance is accumulated in double, but
    fitting below the resolution of the actual measurements can amplify
    rounding noise by thousands in the geometry encoder's backward pass.
    """
    return torch.linalg.lstsq(
        cov[10:, 10:],
        cov[10:, :10],
        rcond=torch.finfo(observation_dtype).eps,
        driver="gelsd",
    ).solution


@torch.no_grad()
def initialize(stat, capacity, host):
    """Estimate parameters from normal measurements. No optimizer or teacher."""
    if stat["host"] != p.HOST_SHA:
        raise ValueError("Unexpected semantic host")
    model = SERVE(stat["features"], stat["classes"], capacity)
    mean, unit = centered(stat["gram"])
    model.center.copy_(mean)
    model.unit.copy_(unit)
    chosen = selected_candidates(stat, capacity)
    for name in ("bank", "sources", "labels"):
        getattr(model, name).copy_(stat[name][chosen])
    # Weighted least squares of the annotated same-instance / same-stuff ratio.
    for row, gram in zip(model.edge, stat["edges"]):
        row.copy_(
            torch.linalg.lstsq(gram[:, :-1], gram[:, -1], driver="gelsd").solution
        )
    gram = stat["gram"]
    start = model.features + model.classes
    sl = slice(start, start + 20)
    cov = gram[1:, 1:][sl, sl] / gram[0, 0] - torch.outer(mean[sl], mean[sl])
    cov = cov / torch.outer(unit[sl], unit[sl])
    model.shape.copy_(shape_regression(cov, stat["bank"].dtype))
    # Relative repeatability of shape and semantic context under range,
    # elevation and sample spacing changes. Never condition marginal G on A.
    _, g, c, _, q = model.encode(stat["repeats"])
    condition = q[:, 1] - q[:, 1].mean(0)
    residual = g[:, :, :10] - g[:, :, 10:] @ model.shape
    for row, v in zip(model.reliability, (residual, c)):
        err = (v[:, 1] - (v[:, 0] + v[:, 2]) / 2).norm(dim=1).log1p()
        row.copy_(
            -torch.linalg.lstsq(condition, err - err.mean(), driver="gelsd").solution
        )
    model.cuda()
    # One fit frame per block. Uniform normal queries avoid bias from the
    # candidate pool's class and repeat stratification. No probe contributes.
    fit = [(i, r) for i, r in p.normal_populations()[0] if i % 10 == 4]
    values, ranges = [], []
    for idx, record in fit:
        sample = labeled_sample(host, 206, idx, record)
        rows = p.normal_queries(idx, {"normal": sample["eligible"].cpu().numpy()})
        mask = exclusion(model, sample, 206, idx, rows)
        x = sample["x"][rows]
        values.append(model.local(x, mask)["values"])
        ranges.append(x[:, -4].double().exp())
    v, r = torch.cat(values), torch.cat(ranges)
    quantiles = torch.quantile(v, v.new_tensor([0.25, 0.5, 0.75, 0.99]), dim=0).T
    low, mid, high, _ = quantiles.T
    if not torch.isfinite(quantiles).all() or (high <= low).any():
        raise ValueError("Degenerate normal support distribution")
    model.quantiles.copy_(quantiles)
    a = ((v[:, :2] - mid[:2]) / (high - low)[:2]).sum(1)
    bands = torch.bucketize(r, r.new_tensor([10.0, 20.0, 35.0]))
    for index in range(4):
        keep = bands == index
        model.range_centers[index] = r[keep].median()
        lo, hi = torch.quantile(a[keep], a.new_tensor([0.25, 0.75]))
        model.range_scales[index] = hi - lo
    if (model.range_scales <= 0).any():
        raise ValueError("Degenerate range scale")
    # The loss reference uses actual full-scan scores on seven fit scenes.
    # Its only role is the softplus origin. Evaluation uses prepare.py.
    scores = []
    for idx, record in fit[::5]:
        sample = labeled_sample(host, 206, idx, record)
        mask = exclusion(model, sample, 206, idx, slice(None))
        score = model(sample["x"], sample["graph"], mask)
        scores.append(score[sample["eligible"]])
    model.boundary.copy_(torch.quantile(torch.cat(scores), 0.99))
    return model


def normal_risk(scores, boundary):
    """All true normals and the highest-scoring 0.1% within one scan."""
    risk = F.softplus(scores - boundary)
    return risk.mean(), risk.topk(math.ceil(len(scores) / 1000)).values.mean()


def ranking_loss(own, rival, valid):
    """Improve a typed explanation without directly repelling any normal."""
    delta = own[valid] - rival[valid].detach()
    return F.softplus(delta).sum() / max(1, len(delta))


def losses(model, sample, seq, idx):
    valid = sample["eligible"]
    mask = exclusion(model, sample, seq, idx, slice(None))
    local = {}
    scores = model(sample["x"], sample["graph"], mask, sample["truth"], evidence=local)
    mean, tail = normal_risk(scores[valid], model.boundary)
    own, rival = local["pair"].T
    ranking = ranking_loss(own, rival, valid & local["valid"])
    correct, total = sample["edges"][valid].double().unbind(2)
    edge = local["coherence"][valid] - correct / total.clamp_min(1)
    spatial = (edge.square() * total).sum() / total.sum().clamp_min(1)
    return torch.stack((mean, tail, ranking, spatial)), scores


def combine_gradients(direct, auxiliary):
    """Keep only the part of an auxiliary gradient that does not oppose
    the normal score objective on this parameter tensor, before Adam scaling.
    A zero direct gradient imposes no constraint.
    """
    squared = direct.square().sum().clamp_min(torch.finfo(direct.dtype).tiny)
    oppose = (direct * auxiliary).sum().clamp_max(0) / squared
    return direct + auxiliary - oppose * direct


def objective(model, sample, seq, idx, diagnostics=None):
    """One complete scan graph. Blocking never truncates spatial gradients."""
    terms, scores = losses(model, sample, seq, idx)
    valid = sample["eligible"]
    direct = torch.autograd.grad(
        terms[:2].sum(), (scores, *model.parameters()), retain_graph=True
    )
    if diagnostics is not None:
        derivative = direct[0]
        if (derivative[valid] <= 0).any() or (derivative[~valid] != 0).any():
            raise ValueError("Incorrect direction or eligibility for normal score risk")
        wrong = (
            valid
            & (sample["truth"] >= 0)
            & (sample["truth"] != sample["obs"].logits.argmax(1))
        )
        diagnostics.update(
            mapped_errors=int(wrong.sum()),
            untyped=int((valid & (sample["truth"] < 0)).sum()),
            mapped_error_derivative=derivative[wrong].sum().item(),
            min_derivative=derivative[valid].min().item(),
        )
    # A typed match or an edge prediction should not reverse the direction
    # of the final normal score risk. Preserve the raw conflicts for audit.
    auxiliary = torch.autograd.grad(
        terms[2:].sum(), tuple(model.parameters()), allow_unused=True
    )
    data = {}
    for (k, param), v, aux in zip(model.named_parameters(), direct[1:], auxiliary):
        grad = v if aux is None else combine_gradients(v, aux)
        param.grad = grad
        if diagnostics is not None:
            raw = v if aux is None else v + aux

            def cosine(x):
                return F.cosine_similarity(
                    x.flatten(), v.flatten(), dim=0, eps=1.0e-30
                ).item()

            data[k] = dict(
                direct=v.norm().item(),
                raw=raw.norm().item(),
                total=grad.norm().item(),
                raw_cosine=cosine(raw),
                cosine=cosine(grad),
                active=int(v.count_nonzero()),
                size=v.numel(),
            )
    if diagnostics is not None:
        diagnostics["gradients"] = data
    count = int(valid.sum())
    return np.r_[count, terms.detach().cpu().numpy() * count]


@torch.no_grad()
def validation(model, host):
    """Probe deployment scores. Retain pooled tail magnitude and group counts."""
    values, groups = [], []
    for idx, rec in p.normal_populations()[1]:
        sample = labeled_sample(host, 206, idx, rec)
        keep = sample["eligible"]
        score = model(sample["x"], sample["graph"])
        truth = sample["truth"]
        prediction = sample["obs"].logits.argmax(1)
        kind = torch.where(truth < 0, 2, (prediction != truth).long())
        values.append(score[keep])
        groups.append(kind[keep])
    scores, groups = torch.cat(values), torch.cat(groups)
    mean, tail = normal_risk(scores, model.boundary)
    cutoff = scores.topk(math.ceil(len(scores) / 1000)).values[-1]
    stats = {}
    for i, name in enumerate(("mapped_correct", "mapped_error", "unmapped")):
        selected = groups == i
        stats[name] = dict(
            total=int(selected.sum()),
            tail=int((selected & (scores >= cutoff)).sum()),
            over_boundary=int((selected & (scores > model.boundary)).sum()),
        )
    return dict(
        points=len(scores),
        mean=mean.item(),
        tail=tail.item(),
        cutoff=cutoff.item(),
        groups=stats,
    )


def check(args, host):
    """Enroll normal references and differentiate without creating an optimizer."""
    dest = args.destination
    start = time.perf_counter()
    stat = torch.load(args.study / "normal.pt", weights_only=True, map_location="cpu")
    if (
        stat["host"] != p.HOST_SHA
        or stat["counts"].sum() != 38_189_873
        or len(stat["repeats"]) != 37_673
    ):
        raise ValueError("Incompatible STU normal measurements")
    external = []
    if args.cudal:
        audit = json.loads(args.cudal.read_text())
        external = audit["representatives"]
        if (
            audit["duplicate_frames"]
            or audit["frames"] != 14688
            or len(external) != 88
            or len(set(map(tuple, external))) != 88
        ):
            raise ValueError("Unexpected CUDAL selection")
        extra = collect(host, external, external=True)
        if extra["counts"].sum() != 7_799_758:
            raise ValueError("CUDAL training population changed")
        stat = combine(stat, extra)
    model = initialize(stat, args.templates, host)
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    report = dict(
        steps=0,
        seed=args.seed,
        source_counts=stat["counts"].tolist(),
        external=external,
        seconds=time.perf_counter() - start,
        parameters=sum(x.numel() for x in initial.values()),
        shape_norm=model.shape.detach().norm().item(),
        templates=args.templates,
        by_class=torch.bincount(model.labels + 1, minlength=model.classes + 1).tolist(),
        pairs=int((model.sources[:, 0, 1] != model.sources[:, 1, 1]).sum()),
        quantiles=model.quantiles.tolist(),
        range_centers=model.range_centers.tolist(),
        range_scales=model.range_scales.tolist(),
        boundary=model.boundary.item(),
        reliability=model.reliability.tolist(),
    )
    print("Normal enrollment", report["seconds"], "seconds", flush=True)
    fit = [(206, i, r) for i, r in p.normal_populations()[0]] + [
        (s, i, None) for s, i in external
    ]
    history = []
    for number in epoch_order(len(fit), args.seed, 0)[: args.check]:
        before = time.perf_counter()
        seq, idx, rec = fit[number]
        sample = labeled_sample(host, seq, idx, rec)
        if not history:
            with torch.no_grad():
                expected = model(sample["x"], sample["graph"])
                deployed = model.predict(sample["obs"])
                if (
                    not torch.equal(deployed["score"], expected)
                    or not torch.equal(deployed["logits"], sample["obs"].logits)
                    or not np.array_equal(deployed["slots"], sample["obs"].ids)
                ):
                    raise ValueError("Training and deployment paths disagree")
        model.zero_grad(set_to_none=True)
        item = dict(sequence=seq, frame=idx)
        totals = objective(model, sample, seq, idx, item)
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        item.update(
            points=int(totals[0]),
            loss=(totals[1:] / totals[0]).tolist(),
            gradient_norm=norm.item(),
            seconds=time.perf_counter() - before,
        )
        history.append(item)
        print("Backward", seq, idx, item["loss"], "norm", norm.item(), flush=True)
    inactive = [
        k
        for k in initial
        if not any(row["gradients"][k]["direct"] > 0 for row in history)
    ]
    if inactive or any(
        not torch.equal(v, initial[k]) for k, v in model.named_parameters()
    ):
        raise ValueError(f"Unexpected update or inactive parameters: {inactive}")
    report.update(history=history, gradient_tensors=len(initial))
    model.zero_grad(set_to_none=True)
    report["probe"] = validation(model.eval(), host)
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    report["wall_seconds"] = time.perf_counter() - start
    save(dest / "initial.pt", model, "initial", steps=0, external=external)
    p.write_json(dest / "check.json", report)
    print("Normal probe", report["probe"], flush=True)


def train(args, host):
    dest = args.destination
    saved = torch.load(
        dest / "last.pt" if args.resume else args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if saved["stage"] != ("joint" if args.resume else "initial"):
        raise ValueError("Training requires a complete spatial ranking model")
    model = restore(saved, "cuda").train()
    external = saved["external"]
    fit = [(206, i, r) for i, r in p.normal_populations()[0]] + [
        (s, i, None) for s, i in external
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    steps = epoch = index = 0
    history = []
    start = time.perf_counter()
    totals = np.zeros(5)
    elapsed = 0.0
    if args.resume:
        if saved["finished"] or (args.seed, args.lr, args.epochs) != (
            saved["seed"],
            saved["lr"],
            saved["epochs"],
        ):
            raise ValueError("Resume requires the original unfinished configuration")
        opt.load_state_dict(saved["optimizer"])
        epoch, index, steps = saved["epoch"], saved["index"], saved["steps"]
        best, history = saved["best"], saved["history"]
        totals = np.array(saved["totals"])
        elapsed = saved["seconds"]
    else:
        best = validation(model, host)
        history.append(dict(epoch=0, probe=best))
        save(dest / "model.pt", model, "joint", steps=0, external=external)

    def persist(finished):
        state = dict(
            epoch=epoch,
            index=index,
            steps=steps,
            external=external,
            seed=args.seed,
            lr=args.lr,
            epochs=args.epochs,
            best=best,
            history=history,
            totals=totals.tolist(),
            finished=finished,
            seconds=elapsed + time.perf_counter() - start,
        )
        save(dest / "last.pt", model, "joint", optimizer=opt.state_dict(), **state)
        p.write_json(dest / "fit.json", state)

    persist(False)
    while epoch < args.epochs:
        order = epoch_order(len(fit), args.seed, epoch)
        model.train()
        while index < len(order):
            seq, idx, rec = fit[order[index]]
            opt.zero_grad(set_to_none=True)
            totals += objective(model, labeled_sample(host, seq, idx, rec), seq, idx)
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            index += 1
            steps += 1
            if steps % 100 == 0 or index == len(order):
                print("Joint", steps, totals[1:] / totals[0], flush=True)
                persist(False)
        probe = validation(model, host)
        epoch += 1
        index = 0
        history.append(
            dict(
                epoch=epoch,
                points=int(totals[0]),
                loss=(totals[1:] / totals[0]).tolist(),
                probe=probe,
            )
        )
        totals.fill(0)
        improved = probe["tail"] < best["tail"] and probe["mean"] <= best["mean"]
        if improved:
            best = probe
            save(dest / "model.pt", model, "joint", steps=steps, external=external)
        persist(not improved or epoch == args.epochs)
        if not improved:
            return


@torch.inference_mode()
def predict_scan(model, scan, output, native_output):
    p.check_inference_path(scan)
    points = np.frombuffer(scan.read_bytes(), dtype="<f4").reshape(-1, 4)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite, nonempty XYZI data")
    ids = np.flatnonzero(np.any(points[:, :3] != 0, axis=1))
    scores = np.zeros(len(points), "<f4")
    if not len(ids):
        raise ValueError("Scan contains no observed returns")
    if native_output and (
        native_output.exists() or native_output.resolve() == output.resolve()
    ):
        raise FileExistsError(native_output)
    obs = p.adapted_observations(p.FrozenHost(), points[ids], ids)
    evidence = {}
    result = model.predict(obs, evidence=evidence if native_output else None)
    scores[ids] = result["score"].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    with output.open("xb") as stream:
        scores.tofile(stream)
    if native_output:
        with native_output.open("xb") as stream:
            np.savez(
                stream,
                slots=ids,
                slot_count=len(points),
                logits=result["logits"].cpu().numpy(),
                semantic=result["semantic"].cpu().numpy(),
                score=scores[ids],
                **{k: v.cpu().numpy() for k, v in evidence.items()},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train"):
        cmd = commands.add_parser(name)
        cmd.add_argument("destination", type=Path)
        cmd.add_argument("--seed", type=int, default=207)
        if name == "check":
            cmd.add_argument("--study", type=Path, required=True)
            cmd.add_argument("--cudal", type=Path)
            cmd.add_argument("--templates", type=int, default=512)
            cmd.add_argument("--check", type=int, default=8, metavar="SCANS")
        else:
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--checkpoint", type=Path)
            source.add_argument("--resume", action="store_true")
            cmd.add_argument("--lr", type=float, default=1e-4)
            cmd.add_argument("--epochs", type=int, default=1)
    predict = commands.add_parser("predict")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    predict.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    for name in ("study", "audit"):
        cmd = commands.add_parser(name)
        cmd.add_argument("destination", type=Path)
    cmd = commands.add_parser("compare")
    cmd.add_argument("destination", type=Path)
    cmd.add_argument("checkpoint", type=Path)
    cmd.add_argument("--with-control", type=Path, nargs=2, action="append", default=[])
    cmd = commands.add_parser("cohorts")
    cmd.add_argument("output", type=Path)
    cmd.add_argument("directories", type=Path, nargs="+")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    p.configure_runtime()
    if args.command == "predict":
        predict_scan(
            load_model(args.checkpoint), args.scan, args.output, args.native_output
        )
    elif args.command in ("cohorts", "compare"):
        import comparisons

        if args.command == "cohorts":
            if args.output.exists():
                raise FileExistsError(args.output)
            p.write_json(
                args.output,
                comparisons.cohorts(
                    p.FrozenHost(),
                    [*args.directories, *comparisons.CONTROLS],
                    load_model(args.checkpoint),
                    args.checkpoint,
                ),
            )
        else:
            controls = {**comparisons.CONTROLS, **dict(args.with_control)}
            p.write_json(
                args.destination / "comparisons.json",
                comparisons.compare(args.destination, args.checkpoint, controls),
            )
    else:
        if args.command == "check" and not 1 <= args.check <= 315:
            parser.error("Select between 1 and 315 backward checks")
        if args.command == "train" and (
            args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0
        ):
            parser.error("Expected positive epochs and learning rate")
        p.disk_check(500_000_000, args.destination)
        if not getattr(args, "resume", False):
            args.destination.mkdir(parents=True, exist_ok=False)
        if args.command == "audit":
            import cudal

            p.write_json(args.destination / "result.json", cudal.audit())
        else:
            host = p.FrozenHost()
            if args.command == "study":
                study(host, args.destination)
            else:
                (check if args.command == "check" else train)(args, host)
