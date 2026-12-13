"""Continuous conditional normal templates for LiDAR returns."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree

import prepare as p
import nuscenes_data as nu

KIND = "class-conditional-support"
DEFAULT_CHECKPOINT = p.ROOT / "assets/runs/support/model.pt"


def directions(xyz):
    x = xyz.astype(np.float64)
    depth = np.linalg.norm(x, axis=1)
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Expected positive finite ranges")
    return np.round(x / depth[:, None], 6), np.log(depth)


def angular_context(xyz, rows, device, reference=None):
    """Leave out a direction in a fixed equal-solid-angle binary partition.

    Azimuth and sin(elevation) have constant solid-angle Jacobian. Split
    alternately in these coordinates. The same cell has identical boundaries
    on sparse and dense sensors. Average occupied children equally at each
    split, without treating unobserved directions as zero-range samples.
    """
    axes, log_range = directions(xyz)
    observed, depth = (axes, log_range) if reference is None else directions(reference)
    rays, inverse = np.unique(observed, axis=0, return_inverse=True)
    selected = (
        inverse[rows] if reference is None else cKDTree(rays).query(axes[rows])[1]
    )
    target = torch.as_tensor(axes[rows], device=device, dtype=torch.float32)
    # Angular quantization is finer than the input direction rounding.
    azimuth = np.arctan2(rays[:, 1], rays[:, 0]) / (2 * np.pi) + 0.5
    uv = np.column_stack((azimuth % 1, (rays[:, 2] + 1) / 2))
    bits = 26
    grid = np.minimum((uv * (1 << bits)).astype(np.int64), (1 << bits) - 1)
    code = np.zeros(len(grid), np.int64)
    for bit in range(bits):
        code |= ((grid[:, 0] >> bit) & 1) << (2 * bit + 1)
        code |= ((grid[:, 1] >> bit) & 1) << (2 * bit)
    avg = np.bincount(inverse, weights=depth) / np.bincount(inverse)
    values = np.column_stack((rays, avg, rays**2, avg**2))
    order = code.argsort()
    keys, start, counts = np.unique(code[order], return_index=True, return_counts=True)
    values = np.add.reduceat(values[order], start, axis=0) / counts[:, None]
    index = np.searchsorted(keys, code[selected])
    levels = []
    for bit in range(2 * bits):
        if len(keys) == 1:
            break
        # Sorted binary cell ids can have at most one adjacent sibling.
        paired = np.flatnonzero((keys[1:] >> 1) == (keys[:-1] >> 1))
        keys = keys >> 1
        if not len(paired):
            continue
        sibling = np.full(len(keys), -1, dtype=np.int64)
        sibling[paired] = paired + 1
        sibling[paired + 1] = paired
        other = sibling[index]
        valid = other >= 0
        if valid.any():
            moments = values[other]
            spread = np.sqrt(np.maximum(0, moments[:, 4:] - moments[:, :4] ** 2))
            # Sqrt solid angle, not the number of laser returns, defines scale.
            scale = math.sqrt(4 * math.pi / 2 ** (2 * bits - bit))
            feature = np.column_stack(
                (
                    moments[:, :3] - axes[rows],
                    moments[:, 3],
                    spread[:, 3],
                    np.full(len(rows), scale),
                    spread[:, :3],
                )
            ).astype(np.float32)
            feature[~valid] = 0
            levels.append(feature)
        values[paired] = (values[paired] + values[paired + 1]) / 2
        keep = np.ones(len(keys), dtype=bool)
        keep[paired + 1] = False
        index = keep.cumsum()[index] - 1
        values, keys = values[keep], keys[keep]
    if not levels:
        levels.append(np.zeros((len(rows), 9), np.float32))
    return (
        target,
        torch.as_tensor(np.stack(levels, 1), device=device),
        torch.as_tensor(log_range[rows], device=device, dtype=torch.float32),
    )


def observations(obs, rows, reference=None):
    axis, regions, z = angular_context(obs.xyz, rows, obs.features.device, reference)
    return (
        axis,
        regions,
        torch.cat((z[:, None], obs.features[rows], obs.logits[rows]), 1),
    )


def orthogonal(matrix, shift=0):
    """Rectangular cosine basis with distinct ordered channels, no random seed."""
    m, n = matrix.shape
    size = max(m, n)
    i = (torch.arange(m, dtype=torch.float64) + shift) % size
    j = torch.arange(n, dtype=torch.float64)
    basis = torch.cos((math.pi / size) * i[:, None] * (j + 0.5)) * math.sqrt(2 / size)
    basis[i == 0] /= math.sqrt(2)
    matrix.copy_(basis)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        return x + self.net(x)


def predictors(axis, regions):
    """A range-blind design. Include the closest occupied scale and all-scale moments."""
    valid = regions[:, :, 5] > 0
    first = valid.long().argmax(1)
    local = regions[torch.arange(len(first), device=first.device), first]
    weight = valid.float() / valid.sum(1, keepdim=True).clamp_min(1)
    pooled = (weight[:, :, None] * regions).sum(1)
    return torch.cat((axis, local, pooled), 1)


def moments(x, y, allowed):
    """Complete-data sufficient statistics. A missing fine label is never a hard assignment."""
    k = allowed.shape[1]
    x, y = x.double(), y.double()
    # On unlabeled rows, distribute mass over the native posterior. A mapped
    # class set restricts this allocation without introducing a new label.
    mask = allowed | ~allowed.any(1, keepdim=True)
    weights = y[:, -k:].masked_fill(~mask, -torch.inf).softmax(1)
    block = torch.cat((x, weights, y), 1)
    gram = block.T @ block
    # Each observation belongs to ONE latent mode. E[ee'] is diagonal.
    gram[x.shape[1] : -y.shape[1], x.shape[1] : -y.shape[1]] = torch.diag(
        weights.sum(0)
    )
    return gram


def normal_equations(gram, k, d):
    """Solve the shared context regression with an intercept per normal class.

    Schur complements give the conditional effect of measured log range
    on appearance. No gradient steps or fitting of anomaly scores.
    """
    gram = gram.cpu().double()
    n = len(gram) - k - d
    counts = gram.diagonal()[n : n + k]
    if not (counts > 0).all():
        raise ValueError("Missing normal class mass")
    size = counts.sum()
    center = gram[n : n + k].sum(0) / size
    variance = (gram.diagonal() / size - center.square()).clamp_min(0)
    unit = variance.sqrt()
    unit[unit == 0] = 1
    # Normalize the design to make the least squares solution independent
    # of coordinate units. Class indicators sum to the intercept.
    transform = torch.eye(len(gram), dtype=gram.dtype)
    for ids in (slice(None, n), slice(n + k, None)):
        transform[n : n + k, ids] = -center[ids]
        transform[:, ids] /= unit[ids]
    gram = transform.T @ gram @ transform / size
    rhs = gram[:-d, -d:]
    coeff = torch.linalg.lstsq(gram[:-d, :-d], rhs, driver="gelsd").solution
    cov = gram[-d:, -d:] - rhs.T @ coeff
    cov = (cov + cov.T) / 2
    if cov[0, 0] <= 0:
        raise ValueError("Unidentifiable physical residual")
    slope = cov[1:, 0] / cov[0, 0]
    cov[1:, 1:] -= slope[:, None] * cov[0, 1:][None, :]

    # Whiten within each modality. Separate blocks make the withheld
    # semantic test a true predictive probability under the fitted model.
    def factor(mat):
        eye = torch.eye(len(mat), dtype=mat.dtype)
        floor = torch.finfo(torch.float32).eps * mat.diag().mean().clamp_min(1)
        return torch.linalg.cholesky(mat + floor * eye)

    return dict(
        x_origin=center[:n],
        x_unit=unit[:n],
        origin=center[-d:],
        unit=unit[-d:],
        offset=coeff[n:],
        regression=coeff[:n],
        prior=(counts / size).log(),
        slope=slope,
        range_std=cov[0, 0].sqrt(),
        feature_chol=factor(cov[1:-k, 1:-k]),
        logit_chol=factor(cov[-k:, -k:]),
    )


class SERVE(nn.Module):
    """A normal class generates a continuous joint range/appearance template."""

    def __init__(self, features, classes, width=256, depth=6):
        super().__init__()
        self.config = dict(features=features, classes=classes, width=width, depth=depth)
        self.classes = classes
        d = 1 + features + classes
        for name, n in (("x_", 21), ("", d)):
            self.register_buffer(name + "origin", torch.zeros(n))
            self.register_buffer(name + "unit", torch.ones(n))
        self.offset = nn.Parameter(torch.zeros(classes, d))
        self.regression = nn.Parameter(torch.zeros(21, d))
        self.prior = nn.Parameter(torch.zeros(classes))
        self.slope = nn.Parameter(torch.zeros(d - 1))
        self.register_buffer("range_std", torch.ones(()))
        self.register_buffer("feature_chol", torch.eye(features))
        self.register_buffer("logit_chol", torch.eye(classes))

        # Antisymmetric initialization gives exactly zero correction while
        # allowing every layer to receive gradients at the first backward.
        def branch():
            return nn.Sequential(
                nn.Linear(21, width),
                *[Residual(width) for _ in range(depth)],
                nn.LayerNorm(width),
                nn.Linear(width, classes + 2 * d),
            )

        self.plus = branch()
        self.minus = branch()
        with torch.no_grad():
            for i, (name, v) in enumerate(self.plus.named_parameters()):
                if v.ndim == 1:
                    v.fill_(1 if name.endswith("weight") else 0)
                else:
                    orthogonal(v, i)
                    if ".net.3." in name:
                        v.div_(math.sqrt(depth))
            self.minus.load_state_dict(self.plus.state_dict())

    @torch.no_grad()
    def install(self, gram):
        for key, value in normal_equations(
            gram, self.classes, len(self.origin)
        ).items():
            getattr(self, key).copy_(value)
        if not all(torch.isfinite(x).all() for x in self.state_dict().values()):
            raise ValueError("Nonfinite normal fit")

    def template(self, axis, regions):
        x = (predictors(axis, regions) - self.x_origin) / self.x_unit
        change = self.plus(x) - self.minus(x)
        shift, width, logits = change.split(
            [len(self.origin), len(self.origin), self.classes], 1
        )
        mean = (x @ self.regression + shift)[:, None, :] + self.offset
        # softplus ratio gives a unit scale at zero without hard clipping.
        multiplier = F.softplus(width) / math.log(2) + torch.finfo(width.dtype).tiny
        return mean, multiplier, (self.prior + logits).log_softmax(1)

    def forward(self, batch, allowed=None, explain=False):
        axis, regions, observed = batch
        mean, multiplier, prior = self.template(axis, regions)
        y = (observed - self.origin) / self.unit
        g = y[:, :1] - mean[:, :, 0]
        loc = mean[:, :, 1:] + g[:, :, None] * self.slope
        k = self.classes
        sigma = multiplier[:, :1] * self.range_std
        geometry = -0.5 * (g / sigma).square() - sigma.log() - math.log(2 * math.pi) / 2

        def likelihood(residual, chol, scale):
            z = residual / scale[:, None]
            z = torch.linalg.solve_triangular(
                chol, z.flatten(0, 1).T, upper=False
            ).T.reshape_as(z)
            volume = scale.log().sum(1) + chol.diagonal().log().sum()
            return (
                -0.5 * z.square().sum(2)
                - volume[:, None]
                - z.shape[-1] * math.log(2 * math.pi) / 2
            )

        a = y[:, None, 1:] - loc
        feature = likelihood(a[:, :, :-k], self.feature_chol, multiplier[:, 1:-k])
        joint = prior + geometry + feature
        if allowed is not None:
            joint = joint + likelihood(
                a[:, :, -k:], self.logit_chol, multiplier[:, -k:]
            )
            nll = -joint.logsumexp(1)
            mask = allowed | ~allowed.any(1, keepdim=True)
            ce = -joint.log_softmax(1).masked_fill(~mask, -torch.inf).logsumexp(1)
            return nll.double().sum(), ce.double().sum()

        # A normal return can admit several semantic labels. Test whether
        # even the strongest observed contrast falls short of the support
        # normally supplied by template k. For a normal replicate L,
        # P(max_j(L_j-mean(L)) <= u | k) <= P(L_k-mean(L) <= u | k).
        # Marginalize this conservative bound over explanations inferred
        # from measured range and features, before inspecting native logits.
        expected = loc[:, :, -k:] * self.unit[-k:] + self.origin[-k:]
        reference = expected.diagonal(dim1=1, dim2=2) - expected.mean(2)
        logits = observed[:, -k:]
        contrast = (
            logits.amax(1, keepdim=True) - logits.mean(1, keepdim=True) - reference
        )
        root = self.logit_chol[None] * (self.unit[-k:] * multiplier[:, -k:])[:, :, None]
        spread = (root - root.mean(1, keepdim=True)).norm(dim=2)
        log_tail = torch.special.log_ndtr((contrast / spread).double())
        log_q = joint.double().log_softmax(1)
        log_weight = log_q + log_tail
        score = -log_weight.logsumexp(1)
        if not explain:
            return score
        log_r = log_weight + score[:, None]
        r = log_r.exp()
        # Variational decomposition of the same deployed support. Geometry
        # changes the distribution of explanations, not a separate penalty.
        costs = torch.stack((-(r * log_tail).sum(1), (r * (log_r - log_q)).sum(1)), 1)
        q = log_q.exp()
        return dict(
            score=score,
            components=costs,
            template=r.argmax(1),
            responsibility=r.max(1).values,
            normal_weights=q,
            semantic_tail=log_tail.exp(),
            expected_log_range=(prior.exp() * mean[:, :, 0]).sum(1) * self.unit[0]
            + self.origin[0],
            expected_appearance=(q[:, :, None] * loc).sum(1) * self.unit[1:]
            + self.origin[1:],
        )

    def predict(self, obs, *, evidence=None):
        batch = observations(obs, np.arange(len(obs.ids)))
        chunks = [self(b, explain=evidence is not None) for b in blocks(batch)]
        if evidence is not None:
            data = {k: torch.cat([x[k] for x in chunks]) for k in chunks[0]}
            score = data.pop("score")
            evidence.update(data)
        else:
            score = torch.cat(chunks)
        # Composite evidence for the local surface. A logarithmically growing
        # spatial neighborhood uses the per-query median spacing as bandwidth.
        # Aggregate log support, so a single very confident background point
        # cannot override all other measurements on the surface.
        k = min(len(score), 1 + math.ceil(math.log(len(score))))
        distance, indices = cKDTree(obs.xyz).query(
            obs.xyz, k=list(range(1, k + 1)), workers=p.THREADS
        )
        index = torch.as_tensor(indices, device=score.device)
        distance = torch.as_tensor(distance, device=score.device)
        radius = distance.median(1, keepdim=True).values.clamp_min(
            torch.finfo(distance.dtype).eps
        )
        weights = (-0.5 * (distance / radius).square()).softmax(1)
        if evidence is not None:
            evidence["point_score"] = score
            evidence["neighbor_rows"] = index
            evidence["neighbor_weights"] = weights
            evidence["point_components"] = evidence["components"]
            evidence["components"] = (
                weights[:, :, None] * evidence["components"][index]
            ).sum(1)
        score = (weights * score[index]).sum(1)
        return dict(
            score=score, logits=obs.logits, semantic=obs.logits.argmax(1), slots=obs.ids
        )


def blocks(batch):
    """Bound activation memory. Never sample or discard the last partial block."""
    return zip(*(x.split(16384) for x in batch))


def matched_rows(raw, angles):
    """Match physical elevations on the organized OS1-128 training scans.

    Only this data reader uses the hardware layout. Return original row
    identities. Never synthesize a missing return or extend the field of view.
    """
    beams = 128
    columns, rem = divmod(raw["slot_count"], beams)
    if rem or columns != 1024:
        raise ValueError("Unrecognized STU scan organization")
    ring = raw["slots"] // columns
    x = raw["xyzi"]
    elevation = np.arctan2(x[:, 2], np.hypot(x[:, 0], x[:, 1]))
    ids, starts = np.unique(ring, return_index=True)
    pitch = np.array([np.median(a) for a in np.split(elevation, starts[1:])])
    if np.any(np.diff(ring) < 0) or np.any(np.diff(pitch) >= 0):
        raise ValueError("Expected ordered STU beam rows")
    overlap = angles[(angles >= pitch.min()) & (angles <= pitch.max())]
    if not len(overlap):
        raise ValueError("No common elevation interval")
    keep = ids[np.abs(pitch[:, None] - overlap).argmin(0)]
    return np.flatnonzero(np.isin(ring, keep))


def append_view(batch, other):
    # Padding is masked before pooling, never interpreted as a physical ray.
    levels = max(batch[1].shape[1], other[1].shape[1])

    def pad(x):
        return F.pad(x, (0, 0, 0, levels - x.shape[1]))

    return (
        torch.cat((batch[0], other[0])),
        torch.cat((pad(batch[1]), pad(other[1]))),
        torch.cat((batch[2], other[2])),
    )


def stu_batch(host, record, angles=None):
    raw = p.read_normal_record(record)
    rows = np.flatnonzero(raw["normal"])
    obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
    if not len(rows) or not np.array_equal(obs.ids, raw["slots"]):
        raise ValueError("Invalid training slot correspondence")
    batch = observations(obs, rows)
    targets = raw["allowed"][rows]
    extra = 0
    if angles is not None:
        keep = matched_rows(raw, angles)
        valid = np.flatnonzero(raw["normal"][keep])
        if len(valid):
            # Recompute both branches on the actual sparse measurements.
            sparse = p.adapted_observations(host, raw["xyzi"][keep], raw["slots"][keep])
            if not np.array_equal(sparse.ids[valid], raw["slots"][keep[valid]]):
                raise ValueError("Sparse slot alignment changed")
            batch = append_view(batch, observations(sparse, valid))
            targets = np.concatenate((targets, raw["allowed"][keep[valid]]))
            extra = len(valid)
    return batch, torch.as_tensor(targets, device=obs.features.device), extra


def external_batch(host, item, mapping, static):
    current, adjacent = (nu.read(scan, mapping) for scan in item)
    rows, registered = nu.registered(current, adjacent, static)
    obs = p.adapted_observations(host, current.points, np.arange(len(current.points)))
    batch = observations(obs, current.rows)
    targets = nu.semantic_targets(item[0], current, mapping)
    if len(rows):
        # The second observation supplies context only. Keep current, measured
        # targets. Pad empty regions for scans with different tree depths.
        other = observations(obs, rows, registered)
        batch = append_view(batch, other)
        targets = np.concatenate(
            (targets, targets[np.searchsorted(current.rows, rows)])
        )
    return batch, torch.as_tensor(targets, device=obs.features.device), len(rows)


def population(stage, host, data):
    scenes, mapping, static = data
    pairs = [
        (scan, sequence[j + 1 if j + 1 < len(sequence) else j - 1])
        for sequence in scenes
        for j, scan in enumerate(sequence)
    ]
    fit = p.normal_populations()[0] if stage == "adapt" else []
    if fit:
        angles = nu.beam_angles(scenes)
        print("Training beam elevations (degrees)", np.degrees(angles), flush=True)

    def draw(index):
        if index < len(fit):
            return stu_batch(host, fit[index][1], angles)
        return external_batch(host, pairs[index - len(fit)], mapping, static)

    return len(fit), len(pairs), draw


def epoch_order(target, source, seed, epoch):
    """The paper replay cadence is a training budget, never a scoring weight.

    Shuffle all target scans and visit source scans without replacement.
    Shuffling a fresh source cycle is deterministic on resume.
    """
    order = np.random.default_rng([seed, epoch]).permutation(target or source)
    if not target:
        return order
    visits = []
    position = epoch * (target // 4)
    previous = None
    for j, idx in enumerate(order, 1):
        visits.append(idx)
        if j % 4 == 0:
            cycle, offset = divmod(position, source)
            if previous != cycle:
                replay = np.random.default_rng([seed, cycle, 1]).permutation(source)
                previous = cycle
            visits.append(target + replay[offset])
            position += 1
    return np.array(visits)


def objective(model, sample, backward):
    batch, labels, extra = sample
    n = len(labels)
    total = labels.new_zeros(2, dtype=torch.float64)
    if not n or any(len(x) != n for x in batch):
        raise ValueError("Missing observations or targets")
    for axis, regions, y, allowed in blocks((*batch, labels)):
        loss = torch.stack(model((axis, regions, y), allowed))
        total += loss.detach().double()
        if backward:
            (loss.sum() / n).backward()
    if not total.isfinite().all():
        raise ValueError("Nonfinite objective")
    return np.array([n, extra, *total.tolist()])


@torch.no_grad()
def validation(model, host):
    model.eval()
    count, _, joint, semantic = sum(
        objective(model, stu_batch(host, r), False)
        for _, r in p.normal_populations()[1]
    )
    model.train()
    return dict(
        count=int(count), nll=float(joint / count), semantic=float(semantic / count)
    )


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
    if saved.get("kind") != KIND or saved["host"] != p.HOST_SHA:
        raise ValueError(
            "Expected a continuous-template checkpoint with the fixed host"
        )
    model = SERVE(**saved["config"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def load_model(path=DEFAULT_CHECKPOINT, *, device="cuda"):
    p.configure_runtime()
    return restore(torch.load(path, map_location="cpu", weights_only=True), device)


def fit_normal(stream):
    total = 0
    count = 0
    for x, y, allowed in stream:
        total = total + moments(x, y, allowed)
        count += len(y)
    classes = allowed.shape[1]
    model = SERVE(y.shape[1] - classes - 1, classes)
    model.install(total)
    return model.to(y.device), count


@torch.no_grad()
def initialize(host):
    def stream():
        for j, (_, record) in enumerate(p.normal_populations()[0], 1):
            (axis, regions, y), labels, _ = stu_batch(host, record)
            yield predictors(axis, regions), y, labels
            if j % 50 == 0:
                print("Normal statistics", j, flush=True)

    return fit_normal(stream())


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


@torch.no_grad()
def normal_probe(model, host):
    """Independent of the analytic fit. Never update model statistics here."""
    result = []
    for frame, r in p.normal_populations()[1]:
        batch, labels, _ = stu_batch(host, r)
        totals = []
        for ax, c, y, allowed in blocks((*batch, labels)):
            z = (y - model.origin) / model.unit
            nll, ce = model((ax, c, y), allowed)
            evidence = model((ax, c, y), explain=True)
            k = model.classes
            predg = (evidence["expected_log_range"] - model.origin[0]) / model.unit[0]
            predl = (
                evidence["expected_appearance"][:, -k:] - model.origin[-k:]
            ) / model.unit[-k:]
            mapped = allowed.any(1)
            baseline = (z.double().square() + math.log(2 * math.pi)).sum() / 2
            totals.append(
                [
                    len(y),
                    nll.item(),
                    baseline.item(),
                    (z[:, 0] - predg).double().square().sum().item(),
                    z[:, 0].double().square().sum().item(),
                    (z[:, -k:] - predl).double().square().mean(1).sum().item(),
                    z[:, -k:].double().square().mean(1).sum().item(),
                    ce.item(),
                    mapped.sum().item(),
                    (k / allowed[mapped].sum(1).double()).log().sum().item(),
                    evidence["score"].sum().item(),
                    (evidence["score"] > math.log(100)).sum().item(),
                ]
            )
        a = np.sum(totals, axis=0)
        result.append(
            dict(
                frame=frame,
                points=int(a[0]),
                nll=a[1] / a[0],
                unit_nll=a[2] / a[0],
                range_mse=a[3] / a[0],
                zero_range_mse=a[4] / a[0],
                logits_mse=a[5] / a[0],
                zero_logits_mse=a[6] / a[0],
                mapped=int(a[8]),
                label_nll=a[7] / a[8],
                uniform_nll=a[9] / a[8],
                mean_point_score=a[10] / a[0],
                below_one_percent=int(a[11]),
            )
        )
    return result


def check(args, host):
    """Exercise the actual data and backward paths without creating an optimizer."""
    start = time.perf_counter()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["stage"] != "initial" or saved["steps"] != 0:
            raise ValueError("Expected a zero-update checkpoint")
        model = restore(saved, "cuda").train()
        count = saved.get("coordinate_points")
    else:
        model, count = initialize(host)
    elapsed = time.perf_counter() - start
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    reach = set()
    report = dict(
        steps=0,
        coordinate_points=count,
        coordinate_seconds=elapsed if not args.checkpoint else None,
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        parameters=sum(v.numel() for v in initial.values()),
    )
    torch.cuda.reset_peak_memory_stats()
    data = nu.training_scenes()
    for stage in ("pretrain", "adapt"):
        target, source, draw = population(stage, host, data)
        history = []
        order = np.random.default_rng(args.seed).permutation(target or source)
        for idx in order[: args.check]:
            start = time.perf_counter()
            model.zero_grad(set_to_none=True)
            sample = draw(idx)
            torch.cuda.synchronize()
            ready = time.perf_counter()
            n, extra, joint, semantic = objective(model, sample, True)
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            torch.cuda.synchronize()
            history.append(
                dict(
                    index=int(idx),
                    points=int(n - extra),
                    additional_views_points=int(extra),
                    nll=joint / n,
                    semantic=semantic / n,
                    gradient_norm=norm.item(),
                    seconds=time.perf_counter() - start,
                    input_seconds=ready - start,
                )
            )
            print(stage, history[-1], flush=True)
            reach.update(
                k
                for k, v in model.named_parameters()
                if v.grad is not None and v.grad.abs().max().item() > 0
            )
        report[stage] = dict(history=history, scans=target or source)
    if reach != initial.keys() or any(
        not torch.equal(v, initial[k]) for k, v in model.named_parameters()
    ):
        raise ValueError(
            f"Unexpected update or disconnected gradients: {initial.keys() - reach}"
        )
    report.update(
        gradient_tensors=len(reach), peak_cuda_bytes=torch.cuda.max_memory_allocated()
    )
    report["beam_probe"] = beam_probe(model.eval(), host)
    if not args.checkpoint:
        save(
            args.destination / "initial.pt",
            model,
            "initial",
            steps=0,
            coordinate_points=count,
        )
    report["probe"] = normal_probe(model, host)
    p.write_json(args.destination / "check.json", report)


def train(args, host):
    """One step per complete scan. Resume at a scan boundary in the same stream."""
    dest = args.destination
    stage = args.stage
    if args.resume:
        checkpoint = dest / "last.pt"
    else:
        checkpoint = args.checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    required = "initial" if stage == "pretrain" else "pretrain"
    if saved.get("stage") != (stage if args.resume else required) or (
        not args.resume and "optimizer" in saved
    ):
        raise ValueError("Invalid stage transition")
    model = restore(saved, "cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    epoch = index = steps = 0
    best = None
    totals = np.zeros((2, 4))
    history = []
    elapsed = 0.0
    if args.resume:
        if (saved["seed"], saved["lr"], saved["epochs"]) != (
            args.seed,
            args.lr,
            args.epochs,
        ) or saved["finished"]:
            raise ValueError(
                "Resume requires the original seed, learning rate and unfinished stream"
            )
        optimizer.load_state_dict(saved["optimizer"])
        epoch, index, steps = saved["epoch"], saved["index"], saved["steps"]
        best, history, elapsed = saved["best"], saved["history"], saved["seconds"]
        totals = np.array(saved["totals"])
    target, source, draw = population(stage, host, nu.training_scenes())
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def persist(finished):
        state = dict(
            epoch=epoch,
            index=index,
            steps=steps,
            seed=args.seed,
            epochs=args.epochs,
            lr=args.lr,
            best=best,
            history=history,
            seconds=elapsed + time.perf_counter() - start,
            totals=totals.tolist(),
            finished=finished,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        )
        save(dest / "last.pt", model, stage, optimizer=optimizer.state_dict(), **state)
        p.write_json(dest / "fit.json", state)

    if not args.resume:
        before = validation(model, host)
        history.append(dict(epoch=0, probe=before))
        print("Initial probe", before, flush=True)
        if stage == "adapt":
            best = before["nll"]
            save(dest / "model.pt", model, stage, steps=0)
        persist(False)
    while epoch < args.epochs:
        order = epoch_order(target, source, args.seed, epoch)
        while index < len(order):
            optimizer.zero_grad(set_to_none=True)
            totals[int(order[index] >= target)] += objective(
                model, draw(order[index]), True
            )
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            index += 1
            steps += 1
            if steps % 100 == 0 or index == len(order):
                print(
                    stage,
                    epoch + 1,
                    index,
                    len(order),
                    "NLL",
                    totals[:, 2].sum() / totals[:, 0].sum(),
                    "gradient",
                    norm.item(),
                    flush=True,
                )
                persist(False)
        probe = validation(model, host)
        epoch += 1
        history.append(
            dict(
                epoch=epoch,
                probe=probe,
                stu_points=int(totals[0, 0] - totals[0, 1]),
                sparse_points=int(totals[0, 1]),
                source_points=int(totals[1, 0] - totals[1, 1]),
                registered_points=int(totals[1, 1]),
                source_scans=int((order >= target).sum()),
                nll=float(totals[:, 2].sum() / totals[:, 0].sum()),
                semantic=float(totals[:, 3].sum() / totals[:, 0].sum()),
            )
        )
        print(history[-1], flush=True)
        improved = best is None or probe["nll"] < best
        if improved:
            best = probe["nll"]
            save(dest / "model.pt", model, stage, steps=steps)
        totals.fill(0)
        index = 0
        finished = not improved or epoch == args.epochs
        persist(finished)
        if finished:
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
            cmd.add_argument("--checkpoint", type=Path)
            cmd.add_argument("--check", type=int, default=8, metavar="SCANS")
        else:
            cmd.add_argument("--stage", required=True, choices=("pretrain", "adapt"))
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
    args = parser.parse_args()
    if args.command == "predict":
        predict_scan(
            load_model(args.checkpoint), args.scan, args.output, args.native_output
        )
    else:
        if args.command == "check" and not 1 <= args.check <= 315:
            parser.error("Select between 1 and 315 backward checks")
        if args.command == "train" and (
            args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0
        ):
            parser.error("Expected positive epochs and learning rate")
        p.configure_runtime()
        p.disk_check(300_000_000, args.destination)
        if not getattr(args, "resume", False):
            args.destination.mkdir(parents=True, exist_ok=False)
        host = p.FrozenHost()
        (check if args.command == "check" else train)(args, host)
