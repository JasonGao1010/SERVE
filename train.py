"""Single-scan semantic OOD segmentation by normal appearance and geometry variation."""

import argparse
import json
import math
import time
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

import prepare as p
import revisits

KIND = "normal-variation"
RUNS = p.ROOT / "assets/runs"
DEFAULT_CHECKPOINT = RUNS / "variation/initial.pt"
BLOCK = 4096


def observations(obs, raw=None):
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
    return torch.cat(descriptors), torch.cat(targets) if targets else None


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


MODES = (
    "spatial_static",
    "full",
    "appearance",
    "geometry",
    "independent",
    "static",
    "shared",
    "reversed",
    "spatial_reversed",
    "static_constant",
    "static_reversed",
    "separate_position",
)
SPATIAL = {
    "full",
    "spatial_static",
    "spatial_reversed",
    "static_constant",
    "static_reversed",
}
REVERSE_G = {"reversed", "spatial_reversed", "static_reversed"}
DISCRETE = {"static", "spatial_static", "static_constant", "static_reversed"}


def active_block(j, mode):
    if j == 2:
        return mode in SPATIAL
    return mode != ("geometry" if j == 0 else "appearance")


def segment_cost(query, endpoints, weights, mode="full", *, controls=None):
    """Profile a shared position over all active evidence, without a search grid.

    For block v, ||x - a - u(b-a)||² = C - 2uB + u²A. Sum the
    coefficients before projecting to enforce the same physical state.
    A singleton has zero curvature. Only a paired diagnostic reuses terms
    across several constraints, strictly within this block of one scan.
    """

    @cache
    def terms(j, reverse, constant):
        # Expanded distances subtract norms of large rare-class vectors.
        x = query[j].double()
        a, b = endpoints[j].double().unbind(1)
        if reverse:
            a, b = b, a
        d = b - a
        c = x.square().sum(1, keepdim=True) + a.square().sum(1) - 2 * (x @ a.T)
        linear = x @ d.T - (a * d).sum(1)
        curvature = d.square().sum(1)
        scale = (1.0 if constant else weights[j].double()) / x.shape[1]
        return c * scale, linear * scale, curvature * scale

    def minimize(c, h, g, discrete=False):
        if discrete:
            u = (2 * h > g).to(c)
        else:
            u = (h / g.clamp_min(torch.finfo(g.dtype).tiny)).clamp(0, 1)
        return (c + u * (u * g - 2 * h)).clamp_min(0), u

    def profile(name):
        coefficients = [
            terms(j, j == 1 and name in REVERSE_G, name == "static_constant")
            for j in range(len(query))
            if active_block(j, name)
        ]
        if name in ("independent", "separate_position"):
            # Isolate sharing a template from sharing its position.
            a, g = [minimize(*abc)[0] for abc in coefficients]
            if name == "independent":
                return a.min(1).values + g.min(1).values, None
            return a + g, None
        return minimize(*(sum(group) for group in zip(*coefficients)), name in DISCRETE)

    if controls is not None:
        for name in MODES:
            if name != mode:
                score, _ = profile(name)
                controls[name] = score if score.ndim == 1 else score.min(1).values
    return profile(mode)


class SERVE(nn.Module):
    """A joint normal-support metric. The host and measured endpoints stay intact."""

    def __init__(self, features, classes, templates, mode="spatial_static"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown comparison")
        self.config = dict(
            features=features, classes=classes, templates=templates, mode=mode
        )
        self.features, self.classes, self.mode = features, classes, mode
        dims = (features + classes, 20, 2 * (classes + 2))
        width = sum(dims) + 4
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("unit", torch.ones(width))
        self.register_buffer("bank", torch.zeros(templates, 2, width))
        self.register_buffer("sources", torch.zeros(templates, 2, 4, dtype=torch.long))
        self.register_buffer("labels", torch.full((templates,), -1, dtype=torch.long))
        self.register_buffer("boundary", torch.ones(()))
        # Each learned map is a contraction added to identity. It cannot
        # erase the measured coordinates by mapping the whole input to zero.
        self.maps = nn.ParameterList([nn.Parameter(torch.zeros(d, d)) for d in dims])
        self.edge = nn.Parameter(torch.zeros(2, 11))
        self.reliability = nn.Parameter(torch.zeros(3, 4))
        self.template_precision = nn.Parameter(torch.zeros(templates, 3))

    def encode(self, x):
        a, g, c, q = parts((x - self.center) / self.unit, self.features, self.classes)
        predicted = F.linear(edge_design(x, self.features, self.classes), self.edge)
        c = c.unflatten(-1, (2, -1))
        # Each ring's measured semantic context is gated by its predicted
        # local coherence. An isolated point still has its own A and G.
        c = (c * predicted.sigmoid().unsqueeze(-1)).flatten(-2)
        codes = tuple(
            t + F.linear(t, w) / (1 + w.norm()) for t, w in zip((a, g, c), self.maps)
        )
        return codes, q, predicted

    def distances(self, x, controls=None):
        z, q, edge = self.encode(x)
        t = self.encode(self.bank)[0]
        # Log precision is bounded in fitted normal units. No unconstrained
        # uncertainty can make all residuals arbitrarily small.
        log_precision = F.linear(q, self.reliability).tanh()
        weights = [
            a[:, None].exp() * b.tanh().exp()[None]
            for a, b in zip(log_precision.T, self.template_precision.T)
        ]
        costs, position = segment_cost(z, t, weights, self.mode, controls=controls)
        return costs, position, (z, t, weights, edge)

    def forward(self, x, *, explain=False, controls=None):
        costs, u, (z, t, weights, _) = self.distances(x, controls)
        if explain and u is None:
            raise ValueError("This diagnostic has no single shared witness")
        if costs.ndim == 1:
            return costs
        score, ids = costs.min(1)
        if not explain:
            return score
        position = u.gather(1, ids[:, None])
        components = []
        for j, (v, templates) in enumerate(zip(z, t)):
            a, b = templates[ids].double().unbind(1)
            if j == 1 and self.mode in REVERSE_G:
                a, b = b, a
            weight = (
                1.0
                if self.mode == "static_constant"
                else weights[j].gather(1, ids[:, None])[:, 0]
            )
            components.append(
                (v.double() - a.lerp(b, position)).square().mean(1) * weight
                if active_block(j, self.mode)
                else torch.zeros_like(score)
            )
        return dict(
            score=score,
            components=torch.stack(components, 1),
            template=ids,
            sources=self.sources[ids],
            label=self.labels[ids],
            position=position[:, 0],
        )

    def predict(self, obs, *, evidence=None, controls=None):
        x, _ = observations(obs)
        data, diagnostics = [], []
        for b in x.split(BLOCK):
            block = {} if controls is not None else None
            data.append(self(b, explain=evidence is not None, controls=block))
            if block is not None:
                diagnostics.append(block)
        if controls is not None:
            controls.update(
                {k: torch.cat([d[k] for d in diagnostics]) for k in diagnostics[0]}
            )
        if evidence is None:
            scores = torch.cat(data)
        else:
            merged = {k: torch.cat([d[k] for d in data]) for k in data[0]}
            scores = merged.pop("score")
            evidence.update(merged)
        return dict(
            score=scores,
            logits=obs.logits,
            semantic=obs.logits.argmax(1),
            slots=obs.ids,
        )

    def permitted(self, seq, idx):
        # Withhold an entire neighborhood in time, including both endpoints.
        return ~(
            (self.sources[:, :, 0] == seq) & ((self.sources[:, :, 1] - idx).abs() <= 10)
        ).any(1)

    def support(self, costs, truth, permitted):
        """Reject incorrect class *hypotheses*, never their normal observations.

        Unmapped inliers and missing class coverage have only an absolute
        normal target. Untyped references cannot serve as wrong-class negatives.
        """
        labels = self.labels
        costs = costs.masked_fill(~permitted, torch.inf)
        same = truth[:, None] == labels
        own = costs.masked_fill(~same, torch.inf).min(1).values
        best = costs.min(1).values
        other = costs.masked_fill(same | (labels < 0), torch.inf).min(1).values
        mapped = (truth >= 0) & own.isfinite()
        pos = torch.where(mapped, own, best)
        neg = torch.where(mapped, other, torch.inf)
        return pos, neg, best

    def losses(self, x, truth, edges, permitted):
        costs, _, (_, _, _, pred) = self.distances(x)
        pos, neg, _ = self.support(costs, truth, permitted)
        # The positive term is absolute, not a softmax over the known classes.
        positive = F.softplus(pos - self.boundary)
        negative = F.softplus(self.boundary - neg)
        correct, total = edges.to(pred).unbind(-1)
        spatial = ((pred - correct / total.clamp_min(1)).square() * (total > 0)).mean(1)
        return torch.stack((positive, negative, spatial), 1)


def selected_candidates(stat, capacity):
    """Deterministic class and endpoint stratification with real representatives.

    Choose the closest measured pair to each centroid. Centroids are obtained
    by recursively splitting the most variable standardized coordinate at
    its median. No class is removed because the host predicted another one.
    """
    mean, unit = centered(stat["gram"])
    features = ((stat["bank"].double().mean(1) - mean) / unit).numpy()
    repeated = (stat["sources"][:, 0, 1] != stat["sources"][:, 1, 1]).long()
    groups = (stat["labels"] + 1) * 2 + repeated
    cells = [np.flatnonzero(groups.numpy() == g) for g in np.unique(groups)]
    if capacity < len(cells) or capacity > len(groups):
        raise ValueError("Template capacity must cover every observed stratum")

    def split_cost(ids):
        if len(ids) < 2:
            return -1, 0
        var = features[ids].var(0)
        return float(var.max() * len(ids)), int(var.argmax())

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


@torch.no_grad()
def initialize(stat, capacity, device):
    if stat["host"] != p.HOST_SHA:
        raise ValueError("Unexpected semantic host")
    model = SERVE(stat["features"], stat["classes"], capacity)
    mean, unit = centered(stat["gram"])
    model.center.copy_(mean)
    model.unit.copy_(unit)
    chosen = selected_candidates(stat, capacity)
    for name in ("bank", "sources", "labels"):
        getattr(model, name).copy_(stat[name][chosen])
    # Weighted least squares on observed edge counts, using the minimum-norm
    # solution for redundant coordinates.
    for row, gram in zip(model.edge, stat["edges"]):
        row.copy_(
            torch.linalg.lstsq(gram[:, :-1], gram[:, -1], driver="gelsd").solution
        )
    codes, q, _ = model.encode(stat["repeats"])
    condition = q[:, 1].double()
    condition -= condition.mean(0)
    # Regress log residual variation around the measured midpoint on acquisition
    # conditions. Only the slopes are needed for relative reliability.
    for row, v in zip(model.reliability, codes):
        residual = (v[:, 1] - (v[:, 0] + v[:, 2]) / 2).double().square().mean(1)
        response = residual.log1p()
        row.copy_(
            -torch.linalg.lstsq(
                condition, response - response.mean(), driver="gelsd"
            ).solution
        )
    model.to(device)
    # Candidate rows used here are real single observations. Exclude references
    # from their own time block and the adjacent ten frames.
    single = stat["sources"][:, 0, 1] == stat["sources"][:, 1, 1]
    points = stat["bank"][single, 0].to(device)
    source = stat["sources"][single, 0].to(device)
    labels = stat["labels"][single].to(device)
    positives = []
    for x, s, y in zip(points.split(BLOCK), source.split(BLOCK), labels.split(BLOCK)):
        forbidden = (
            (s[:, None, 0, None] == model.sources[:, :, 0])
            & ((s[:, None, 1, None] - model.sources[:, :, 1]).abs() <= 10)
        ).any(2)
        costs = model.distances(x)[0]
        forbidden |= same_instance(model.sources, model.labels, s[:, :1], y, s[:, 3])
        pos, _, _ = model.support(costs, y, ~forbidden)
        positives.append(pos)
    pos = torch.cat(positives)
    if not torch.isfinite(pos).all():
        raise ValueError("Insufficient disjoint normal observations")
    model.boundary.copy_(pos.median())
    return model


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
        raise ValueError(
            "Expected a normal variation detector checkpoint with the fixed host"
        )
    model = SERVE(**saved["config"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def load_model(path=DEFAULT_CHECKPOINT, *, device="cuda"):
    p.configure_runtime()
    return restore(torch.load(path, map_location="cpu", weights_only=True), device)


def epoch_order(size, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(size)


def labeled_sample(host, seq, idx, record):
    if seq == 206:
        raw = revisits.read(record)
    else:
        import cudal

        raw = cudal.read(seq, idx)
    obs, (x, edges) = frame(host, raw)
    rows = np.flatnonzero(raw["normal"])
    valid = raw["allowed"][rows]
    truth = np.where(valid.any(1), valid.argmax(1), -1)
    return (
        x[rows],
        torch.as_tensor(truth, device=x.device),
        edges[rows],
        obs.logits[rows].argmax(1),
        torch.as_tensor(raw["instance"][rows].astype(np.int64), device=x.device),
    )


def same_instance(sources, labels, seq, truth, instances):
    """Conservatively withhold any reuse of a nonzero instance ID in its source class."""
    return (
        (instances[:, None] > 0)
        & (sources[:, 0, 0] == seq)
        & (instances[:, None] == sources[:, 0, 3])
        & (truth[:, None] == labels)
    )


def objective(model, sample, seq, idx, backward):
    x, truth, edges, _, instances = sample
    permitted = model.permitted(seq, idx)
    total = x.new_zeros(3, dtype=torch.float64)
    for z, y, e, ids in zip(
        x.split(BLOCK), truth.split(BLOCK), edges.split(BLOCK), instances.split(BLOCK)
    ):
        excluded = same_instance(model.sources, model.labels, seq, y, ids)
        losses = model.losses(z, y, e, permitted[None] & ~excluded)
        total += losses.detach().double().sum(0)
        if backward:
            (losses.sum() / len(x)).backward()
    if not torch.isfinite(total).all():
        raise ValueError("Invalid normal objective")
    return np.array([len(x), *total.tolist()])


@torch.no_grad()
def validation(model, host):
    """Track all probe observations, unmapped returns and mapped host errors.

    The sampled tail is descriptive only. The deployment threshold is obtained
    by prepare.py on sequence 201. Never refit on the 35 probe frames.
    """
    model.eval()
    rows = []
    totals = np.zeros(4)
    for idx, r in p.normal_populations()[1]:
        sample = labeled_sample(host, 206, idx, r)
        x, y, _, native, instance = sample
        totals += objective(model, sample, 206, idx, False)
        frame_scores = []
        for z, t, ins in zip(x.split(BLOCK), y.split(BLOCK), instance.split(BLOCK)):
            cost, _, _ = model.distances(z)
            score, winner = cost.min(1)
            # Exclude identical source instance and nearby frames for the
            # cross-instance diagnostic. Class identity is not a deployment input.
            use = model.permitted(206, idx) & ~same_instance(
                model.sources, model.labels, 206, t, ins
            )
            own = (
                cost.masked_fill(~use | (model.labels != t[:, None]), torch.inf)
                .min(1)
                .values
            )
            frame_scores.append(
                torch.stack((score, own, model.labels[winner].float()), 1)
            )
        s, own, winner = torch.cat(frame_scores).T
        rows.append(torch.stack((s, own, winner, y, native, instance), 1).cpu())
    scores, own, winner, y, native, instance = torch.cat(rows).T
    if not scores.isfinite().all():
        raise ValueError("Nonfinite probe")
    wrong = (y >= 0) & (y != native)
    top = scores > scores.kthvalue(len(scores) - len(scores) // 10000).values
    result = {}
    for name, mask in dict(
        all=torch.ones_like(wrong),
        mapped_error=wrong,
        correct=(y == native),
        unmapped=(y < 0),
        instance=(instance > 0) & (y >= 0),
    ).items():
        eligible = mask & own.isfinite() & (y >= 0)
        result[name] = dict(
            points=int(mask.sum()),
            tail=int(top[mask].sum()),
            mean=scores[mask].mean().item() if mask.any() else None,
            accepted_true_winner=int(((winner == y) & (y >= 0) & mask).sum()),
            distinct_reference=int(eligible.sum()),
            own_cost=own[eligible].mean().item() if eligible.any() else None,
        )
    return dict(
        count=int(totals[0]),
        positive=totals[1] / totals[0],
        negative=totals[2] / totals[0],
        spatial=totals[3] / totals[0],
        groups=result,
    )


@torch.no_grad()
def coverage(model, host, study_dir):
    """Diagnose errors on labeled probes without assigning anomaly targets.

    A query-only logit swap holds neighborhood context fixed. A larger pool
    tests whether compression removed valid same-class *normal* evidence.
    Neither intervention trains parameters or alters the checkpoint.
    """
    if model.mode != "spatial_static" or model.template_precision.count_nonzero():
        raise ValueError("Coverage requires the initial unmodified metric")
    start = time.perf_counter()
    groups = p.normal_populations()[1]
    count = 4_255_716
    rows, tail = [], []
    modes = (
        "spatial_static",
        "shared",
        "independent",
        "static",
        "static_reversed",
        "swap_logits",
    )
    for idx, record in groups:
        x, y, _, native, ids = labeled_sample(host, 206, idx, record)
        blocks = []
        for z, t, i in zip(x.split(BLOCK), y.split(BLOCK), ids.split(BLOCK)):
            variants = {}
            cost, _, _ = model.distances(z, controls=variants)
            variants["spatial_static"] = cost.min(1).values
            changed = z.clone()
            logits = changed[:, model.features : model.features + model.classes]
            top = logits.topk(2, dim=1).indices
            logits.scatter_(1, top, logits.gather(1, top.flip(1)))
            variants["swap_logits"] = model(changed)
            use = model.permitted(206, idx) & ~same_instance(
                model.sources, model.labels, 206, t, i
            )
            same = model.labels == t[:, None]
            own = cost.masked_fill(~use | ~same, torch.inf).min(1).values
            other = (
                cost.masked_fill(~use | same | (model.labels < 0), torch.inf)
                .min(1)
                .values
            )
            blocks.append(torch.stack([*(variants[k] for k in modes), own, other], 1))
        scores = torch.cat(blocks)
        rows.append(torch.cat((scores, y[:, None], native[:, None]), 1).cpu())
        # An exact pooled upper tail cannot contain more than its entire
        # budget from any single frame.
        keep = scores[:, 0].topk(min(len(scores), count // 10000)).indices
        tail.append(
            (x[keep], y[keep], ids[keep], torch.full_like(y[keep], idx), scores[keep])
        )
    matrix = torch.cat(rows)
    if len(matrix) != count or not matrix[:, : len(modes)].isfinite().all():
        raise ValueError("Invalid probe measurements")
    own, other, truth, native = matrix[:, -4:].T
    values = matrix[:, : len(modes)]
    cutoff = values.kthvalue(len(values) - len(values) // 10000, dim=0).values
    active = values > cutoff
    result = {}
    for name, mask in dict(
        correct=truth == native,
        mapped_error=(truth >= 0) & (truth != native),
        unmapped=truth < 0,
    ).items():
        eligible = mask & own.isfinite() & (truth >= 0)
        result[name] = dict(
            points=int(mask.sum()),
            tail={m: int(v) for m, v in zip(modes, active[mask].sum(0))},
            eligible=int(eligible.sum()),
            own_supported=int((eligible & (own <= model.boundary.item())).sum()),
            other_supported=int((eligible & (other <= model.boundary.item())).sum()),
            logit_swap_median_absolute_shift=float(
                (values[mask, 0] - values[mask, -1]).abs().median()
            ),
        )
    x, y, ids, frame_id, scores = (torch.cat(v) for v in zip(*tail))
    high = scores[:, 0] > cutoff[0].item()
    if int(high.sum()) != int(active[:, 0].sum()):
        raise ValueError("Incomplete high-score tail")
    mapped = high & (y >= 0)
    x, y, ids, frame_id, scores = (v[mapped] for v in (x, y, ids, frame_id, scores))
    selected = scores[:, -2]
    expanded = selected.clone()
    study = torch.load(study_dir / "normal.pt", map_location="cpu", weights_only=True)
    if study["host"] != p.HOST_SHA or int(study["counts"].sum()) != 38_189_873:
        raise ValueError("Expected the STU fit study")
    if len(x):
        query, q, _ = model.encode(x)
        # Zero initial per-template log precision lets unseen fit candidates
        # use exactly the same acquisition weights as enrolled references.
        weights = [w[:, None] for w in F.linear(q, model.reliability).tanh().exp().T]
        for bank, sources, labels in zip(
            *(study[k].split(BLOCK) for k in ("bank", "sources", "labels"))
        ):
            bank, sources, labels = (v.to(x.device) for v in (bank, sources, labels))
            costs, _ = segment_cost(query, model.encode(bank)[0], weights, model.mode)
            adjacent = ((frame_id[:, None, None] - sources[:, :, 1]).abs() <= 10).any(2)
            same = same_instance(sources, labels, 206, y, ids)
            reject = adjacent | same | (labels != y[:, None])
            expanded = torch.minimum(
                expanded, costs.masked_fill(reject, torch.inf).min(1).values
            )
    both = selected.isfinite()

    def median(t):
        return float(t.median()) if len(t) else None

    return dict(
        groups=result,
        cutoff=float(cutoff[0]),
        mapped_tail=len(x),
        disjoint_selected=int(both.sum()),
        disjoint_expanded=int(expanded.isfinite().sum()),
        selected_median=median(selected[both]),
        expanded_median=median(expanded[both]),
        selected_supported=int((selected <= model.boundary).sum()),
        expanded_supported=int((expanded <= model.boundary).sum()),
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )


def score_gradients(model, x):
    z = x[:BLOCK].detach().requires_grad_()
    grad, *values = torch.autograd.grad(model(z).mean(), (z, *model.parameters()))
    channels = [g.norm().item() for g in parts(grad, model.features, model.classes)]
    if not all(g.isfinite().all() and g.abs().max() > 0 for g in values) or not all(
        math.isfinite(c) and c > 0 for c in channels
    ):
        raise ValueError("Inactive deployment parameters or input channels")
    return dict(tensors=len(values), input_norms=channels)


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


@torch.no_grad()
def cross_fit(host, args):
    """Refit scales and references excluding whole time blocks or external drives.

    Fit summaries stored for deployment have only pooled moments. Accumulate
    them by group here, checking all STU candidates against the original study.
    The test units are stratified singleton candidates, never dev observations.
    """
    start = time.perf_counter()
    fit = p.normal_populations()[0]
    audit = json.loads(args.cudal.read_text())
    if audit["duplicate_frames"] or audit["frames"] != 14688:
        raise ValueError("Unresolved external manifest")
    blocks = []
    for i in range(0, 350, 10):
        blocks.append(collect(host, [(j, r) for j, r in fit if i <= j < i + 10]))
        if len(blocks) % 7 == 0:
            print("Collected STU blocks", len(blocks), flush=True)
    pooled = combine(*blocks)
    original = torch.load(
        args.study / "normal.pt", map_location="cpu", weights_only=True
    )
    for name in ("counts", "sources", "bank", "labels", "repeats"):
        torch.testing.assert_close(pooled[name], original[name], atol=0, rtol=0)
    for name in ("gram", "edges"):
        torch.testing.assert_close(pooled[name], original[name], atol=1e-5, rtol=1e-11)
    del pooled, original
    import cudal

    drives = {
        n: collect(
            host, [(s, j) for s, j in audit["representatives"] if s == n], external=True
        )
        for n in cudal.TRAIN
    }

    def measure(train_groups, held):
        model = initialize(combine(*train_groups), 512, "cuda")
        test = combine(*held)
        src = test["sources"]
        single = src[:, 0, 1] == src[:, 1, 1]
        x = test["bank"][single, 0].cuda()
        y = test["labels"][single].cuda()
        s = src[single, 0].cuda()
        native = x[:, model.features : model.features + model.classes].argmax(1)
        results = []
        for z, t, r in zip(x.split(BLOCK), y.split(BLOCK), s.split(BLOCK)):
            close = (model.sources[:, :, 0] == r[:, 0, None, None]) & (
                (model.sources[:, :, 1] - r[:, 1, None, None]).abs() <= 10
            )
            if close.any():
                raise ValueError("Related scan reached a held reference")
            costs = model.distances(z)[0].masked_fill(
                same_instance(model.sources, model.labels, r[:, :1], t, r[:, 3]),
                torch.inf,
            )
            own = costs.masked_fill(model.labels != t[:, None], torch.inf).min(1).values
            other = (
                costs.masked_fill(
                    (model.labels < 0) | (model.labels == t[:, None]), torch.inf
                )
                .min(1)
                .values
            )
            results.append(torch.stack((own, other), 1))
        own, other = torch.cat(results).T
        report = dict(
            boundary=float(model.boundary),
            candidates=len(y),
            untyped=int((y < 0).sum()),
        )
        for name, mask in dict(
            correct=y == native, mapped_error=(y >= 0) & (y != native)
        ).items():
            eligible = mask & own.isfinite()
            report[name] = dict(
                count=int(mask.sum()),
                eligible=int(eligible.sum()),
                own_supported=int((eligible & (own <= model.boundary)).sum()),
                other_supported=int((eligible & (other <= model.boundary)).sum()),
                own_wins=int((eligible & (own < other)).sum()),
            )
        return report

    rows = dict(stu_only=[], mixed=[], external={})
    for start_block in range(0, 35, 7):
        included = blocks[: max(0, start_block - 1)] + blocks[start_block + 8 :]
        held = blocks[start_block : start_block + 7]
        rows["stu_only"].append(measure(included, held))
        rows["mixed"].append(measure([*included, *drives.values()], held))
        print(
            "Checked STU indices", 10 * start_block, 10 * start_block + 69, flush=True
        )
    for key, held in drives.items():
        rows["external"][key] = measure(
            [*blocks, *(d for k, d in drives.items() if k != key)], [held]
        )
    rows.update(
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    return rows


def check(args, host):
    """Build the analytic model and test both objectives without an optimizer."""
    dest = args.destination
    start = time.perf_counter()
    study_dir = args.study
    stat = torch.load(study_dir / "normal.pt", weights_only=True, map_location="cpu")
    audit = json.loads(args.cudal.read_text()) if args.cudal else None
    external = []
    if audit is not None:
        if audit["duplicate_frames"] or audit["frames"] != 14688:
            raise ValueError("Unresolved CUDAL manifest")
        external = audit["representatives"]
        if not external or len(set(map(tuple, external))) != len(external):
            raise ValueError("Invalid CUDAL scan selection")
        stat = combine(stat, collect(host, external, external=True))
    model = initialize(stat, args.templates, "cuda")
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    report = dict(
        steps=0,
        source_counts=stat["counts"].tolist(),
        seconds=time.perf_counter() - start,
        parameters=sum(x.numel() for x in initial.values()),
        external=external,
        templates=args.templates,
        by_class=torch.bincount(model.labels + 1, minlength=model.classes + 1).tolist(),
        segments=int((model.sources[:, 0, 1] != model.sources[:, 1, 1]).sum()),
        boundary=model.boundary.item(),
        reliability=model.reliability.tolist(),
    )
    fit = p.normal_populations()[0]
    history = []
    reached = set()
    for number in epoch_order(len(fit), args.seed, 0)[: args.check]:
        before = time.perf_counter()
        idx, rec = fit[number]
        sample = labeled_sample(host, 206, idx, rec)
        model.zero_grad(set_to_none=True)
        totals = objective(model, sample, 206, idx, True)
        reached.update(
            k
            for k, v in model.named_parameters()
            if v.grad is not None and v.grad.abs().max() > 0
        )
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        history.append(
            dict(
                frame=idx,
                points=int(totals[0]),
                loss=(totals[1:] / totals[0]).tolist(),
                gradient_norm=norm.item(),
                seconds=time.perf_counter() - before,
            )
        )
        print("Backward", history[-1], flush=True)
    if reached != initial.keys() or any(
        not torch.equal(v, initial[k]) for k, v in model.named_parameters()
    ):
        raise ValueError(
            f"Unexpected update or inactive parameters: {initial.keys() - reached}"
        )
    report.update(
        history=history,
        gradient_tensors=len(reached),
        score_gradients=score_gradients(model, sample[0]),
    )
    report["beam_probe"] = beam_probe(model.eval(), host)
    report["probe"] = validation(model, host)
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    report["wall_seconds"] = time.perf_counter() - start
    save(dest / "initial.pt", model, "initial", steps=0, external=external)
    p.write_json(dest / "check.json", report)
    print("Normal probe", report["probe"], flush=True)


def control(checkpoint, mode, output):
    """Only the stated decision constraint changes, with fixed measured references."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        saved["stage"] != "initial"
        or saved["config"]["mode"] != "spatial_static"
        or output.exists()
    ):
        raise ValueError("Expected a new diagnostic of an intact initial model")
    saved["config"]["mode"] = mode
    model = restore(saved, "cpu")
    save(output, model, "initial", steps=0, external=saved["external"])


def train(args, host):
    dest = args.destination
    saved = torch.load(
        dest / "last.pt" if args.resume else args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if (
        saved["stage"] != ("joint" if args.resume else "initial")
        or saved["config"]["mode"] != "spatial_static"
    ):
        raise ValueError("Training requires a complete normal-variation model")
    model = restore(saved, "cuda").train()
    external = saved["external"]
    fit = [(206, i, r) for i, r in p.normal_populations()[0]] + [
        (s, i, None) for s, i in external
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    steps = epoch = index = 0
    history = []
    start = time.perf_counter()
    totals = np.zeros(4)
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
            totals += objective(
                model, labeled_sample(host, seq, idx, rec), seq, idx, True
            )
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
        improved = (
            probe["positive"] + probe["negative"] < best["positive"] + best["negative"]
            and probe["spatial"] <= best["spatial"]
            and probe["groups"]["mapped_error"]["tail"]
            <= best["groups"]["mapped_error"]["tail"]
        )
        if improved:
            best = probe
            save(dest / "model.pt", model, "joint", steps=steps, external=external)
        persist(not improved or epoch == args.epochs)
        if not improved:
            return


@torch.no_grad()
def beam_probe(model, host):
    """Paper-style resolution diagnostic, restricted to the first normal probe.

    Independently re-encode four interleaved views and scatter using the
    original slots. This holds identity fixed, not field of view matching.
    """
    frame, record = p.normal_populations()[1][0]
    raw = p.read_normal_record(record)
    if raw["slot_count"] != 128 * 1024:
        raise ValueError("Unrecognized STU probe layout")
    slots = raw["slots"]
    scores = np.full(raw["slot_count"], np.nan)

    accounting = {}

    def score(ids, native=False):
        obs = p.adapted_observations(host, raw["xyzi"][ids], slots[ids])
        evidence = {} if native else None
        out = model.predict(obs, evidence=evidence)
        if native:
            difference = evidence["components"].sum(1) - out["score"]
            torch.testing.assert_close(
                evidence["components"].sum(1), out["score"], rtol=1e-6, atol=1e-5
            )
            accounting["max_abs_error"] = difference.abs().max().item()
        if not np.array_equal(out["slots"], slots[ids]) or not torch.equal(
            obs.logits, out["logits"]
        ):
            raise ValueError("Native identity changed under beam thinning")
        return out["score"].cpu().numpy()

    native = score(np.arange(len(slots)), native=True)
    for phase in range(4):
        ids = np.flatnonzero((slots // 1024) % 4 == phase)
        if not np.isnan(scores[slots[ids]]).all():
            raise ValueError("Duplicate probe observation")
        scores[slots[ids]] = score(ids)
    thin = scores[slots]
    if not np.isfinite(native).all() or not np.isfinite(thin).all():
        raise ValueError("Missing or nonfinite paired score")
    normal = raw["normal"]
    delta = thin[normal] - native[normal]
    return dict(
        frame=frame,
        accounting=accounting,
        observed=len(slots),
        eligible=int(normal.sum()),
        mean_native=float(native[normal].mean()),
        mean_thin=float(thin[normal].mean()),
        median_absolute_shift=float(np.median(np.abs(delta))),
        score_correlation=float(np.corrcoef(native[normal], thin[normal])[0, 1]),
    )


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
    cmd = commands.add_parser("control")
    cmd.add_argument("checkpoint", type=Path)
    cmd.add_argument("mode", choices=MODES[1:])
    cmd.add_argument("output", type=Path)
    cmd = commands.add_parser("compare")
    cmd.add_argument("destination", type=Path)
    cmd.add_argument("checkpoint", type=Path)
    cmd.add_argument("--with-control", type=Path, nargs=2, action="append", default=[])
    cmd = commands.add_parser("cross-fit")
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--cudal", type=Path, required=True)
    cmd.add_argument("--study", type=Path, required=True)
    cmd = commands.add_parser("probe")
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--study", type=Path, required=True)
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
    elif args.command == "cross-fit":
        if args.output.exists():
            raise FileExistsError(args.output)
        p.write_json(args.output, cross_fit(p.FrozenHost(), args))
    elif args.command == "probe":
        if args.output.exists():
            raise FileExistsError(args.output)
        p.write_json(
            args.output,
            coverage(load_model(args.checkpoint), p.FrozenHost(), args.study),
        )
    elif args.command == "control":
        control(args.checkpoint, args.mode, args.output)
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
