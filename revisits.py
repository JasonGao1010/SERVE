"""Registered surface measurements for a normal-only diagnostic.

The matching rules adapt the STU correspondences at a463903. Only the
earlier scan may provide inference inputs. Targets are later observations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

import prepare as p
from spatial import neighbor_index, surface_links
from templates import normalize

MAX_DISTANCE = 0.15
RATIO = 0.8
REPEATED = 1e-4


def poses(sequence):
    root = (p.STU / "train" if sequence in (206, 201) else p.CUDAL) / str(sequence)
    (calibration,) = [
        s for s in (root / "calib.txt").read_text().splitlines() if s.startswith("Tr:")
    ]
    np.testing.assert_array_equal(
        np.fromstring(calibration[3:], sep=" ").reshape(3, 4), np.eye(3, 4)
    )
    x = np.loadtxt(root / "poses.txt").reshape(-1, 3, 4)
    if len(x) != len(p.frames(sequence)) or not np.isfinite(x).all():
        raise ValueError("Missing pose")
    r = x[:, :, :3]
    if (
        np.max(abs(r.transpose(0, 2, 1) @ r - np.eye(3))) > 1e-10
        or np.min(np.linalg.det(r)) < 0
    ):
        raise ValueError("Invalid pose rotation")
    return x


@dataclass
class Scan:
    points: np.ndarray
    slots: np.ndarray
    labels: np.ndarray
    instances: np.ndarray
    raw: np.ndarray
    rotation: np.ndarray
    tree: cKDTree


def scan(sequence, frame, pose):
    x, slots, c, inst, *_ = p.normal_scan(sequence, frame)
    raw = np.frombuffer(p.read_bytes(sequence, frame, True), "<u4")[slots] & 65535
    r = pose[:, :3]
    # The pose maps sensor columns into the common sequence frame.
    world = x[:, :3] @ r.T + pose[:, 3]
    return Scan(x, slots, c, inst, raw, r, cKDTree(world))


def overlap(source, target):
    rows = np.flatnonzero(source.labels >= 0)
    distance, j = target.tree.query(
        source.tree.data[rows], distance_upper_bound=REPEATED, workers=1
    )
    near = np.isfinite(distance)
    equal = source.points[rows[near], 3] == target.points[j[near], 3]
    return np.array([len(rows), near.sum(), equal.sum()], dtype=np.int64)


def candidates(source, target, rows):
    d, idx = target.tree.query(
        source.tree.data[rows],
        k=2,
        workers=1,
        distance_upper_bound=np.nextafter(MAX_DISTANCE / RATIO, np.inf),
    )
    valid = (d[:, 0] <= MAX_DISTANCE) & (d[:, 0] < RATIO * d[:, 1])
    return np.where(valid, idx[:, 0], -1), d[:, 0]


def registered(source, target, rows):
    """Test mutuality and uniqueness against all returns before label checks."""
    match, distance = candidates(source, target, rows)
    pick = np.flatnonzero((match >= 0) & (distance >= REPEATED))
    back, _ = candidates(target, source, match[pick])
    pick = pick[back == rows[pick]]
    a, b = rows[pick], match[pick]
    code = source.raw[a]
    eligible = (
        (code >= 10) & (code < 252) & (source.labels[a] >= 0) & (target.labels[b] >= 0)
    )
    eligible &= (code >= 40) | (source.instances[a] > 0)
    eligible &= (target.raw[b] == code) & (source.instances[a] == target.instances[b])
    eligible &= np.linalg.norm(source.points[a, :2], axis=1) > 0
    return pick[eligible], a[eligible], b[eligible], len(pick)


def directions(scan, rows, source_rotation, axis):
    ids, distance = neighbor_index(scan.points[:, :3], rows, workers=1)
    xyz = scan.points[ids, :3].astype(np.float64)
    delta = xyz[:, 1:] - xyz[:, :1]
    valid = (distance[:, 1:] > 0) & (distance[:, 1:] <= 1.0)
    length = np.where(valid, distance[:, 1:], 1.0)
    delta = (delta / length[:, :, None]) * valid[:, :, None]
    # Express both sets of directions in the earlier sensor's local
    # horizontal radial, horizontal tangential and vertical basis.
    u = (delta @ (scan.rotation.T @ source_rotation)) @ axis
    n = valid.sum(1)
    moment = (u.transpose(0, 2, 1) @ u) / np.maximum(n[:, None, None], 1)
    i, j = np.triu_indices(3)
    # The six coordinates preserve the full Frobenius norm for symmetric matrices.
    return moment[:, i, j] * np.where(i == j, 1, np.sqrt(2)), n >= 3


def measured(source, target, rows, *, patches=False):
    ids, a, b, mutual = registered(source, target, rows)
    angle = np.arctan2(
        source.points[a, 1].astype(float), source.points[a, 0].astype(float)
    )
    basis = np.zeros((len(a), 3, 3))
    basis[:, 0, 0] = basis[:, 1, 1] = np.cos(angle)
    basis[:, 1, 0] = np.sin(angle)
    basis[:, 0, 1] = -np.sin(angle)
    basis[:, 2, 2] = 1
    before, ok = directions(source, a, source.rotation, basis)
    after, valid = directions(target, b, source.rotation, basis)
    use = ok & valid
    d = dict(
        before=before[use],
        after=after[use],
        next_slot=target.slots[b[use]],
        source=source.tree.data[a[use]],
        target=target.tree.data[b[use]],
        raw=source.raw[a[use]].astype(np.int64),
        azimuth=angle[use],
        metre=np.floor(np.linalg.norm(source.points[a[use], :3].astype(float), axis=1)),
    )
    if patches:
        xyz = source.points[:, :3]
        graph, metric = neighbor_index(xyz, a[use], workers=1)
        fields, valid, moments, link = surface_links(xyz, graph, metric, sampled=True)
        axes = basis[use, None]
        rotated = axes.swapaxes(-1, -2) @ moments[link] @ axes
        i, j = np.triu_indices(3)
        measures = rotated[:, :, i, j] * np.where(i == j, 1, np.sqrt(2))
        np.testing.assert_allclose(measures[:, 0], d["before"], atol=2e-14, rtol=0)
        d.update(
            measures=measures,
            angular=fields,
            eligible=valid,
            distance=metric[:, 1:],
        )
    return ids[use], d, [len(rows), mutual, len(a), int(use.sum())]


def collect(keys, identities, training=False, *, patches=False):
    """Choose disjoint source and target files before observing registrations."""
    seq = keys[0][0]
    ordered = [f for s, f in keys if s == seq]
    frames = set(ordered)
    step = 5 if seq == 34 else 1
    if training:
        used = set()
        group = []
        for f in ordered:
            if f not in used and f + step in frames:
                group.append(f)
                used.update((f, f + step))
    else:
        group = ordered
    if len(group) != ({206: 192, 201: 64, 34: 32}[seq]) or len(
        set(group) | {f + step for f in group}
    ) != 2 * len(group):
        raise ValueError("Unexpected paired files")
    pose = poses(seq)
    offsets = (1, 2, 3, 5) if seq == 34 else (1,)
    overlap_counts = {k: np.zeros(3, dtype=np.int64) for k in offsets}
    parts = []
    counts = []
    for i, f in enumerate(group):
        source = scan(seq, f, pose[f])
        for lag in offsets:
            target = scan(seq, f + lag, pose[f + lag])
            overlap_counts[lag] += overlap(source, target)
        low, high = np.searchsorted(identities["frame"], [f, f + 1])
        slots = identities["slot"][low:high]
        rows = np.searchsorted(source.slots, slots)
        np.testing.assert_array_equal(source.slots[rows], slots)
        np.testing.assert_array_equal(
            source.labels[rows], identities["label"][low:high]
        )
        ids, values, count = measured(source, target, rows, patches=patches)
        parts.append(dict(values, index=low + ids, block=np.full(len(ids), i // 4)))
        counts.append(count)
        if (i + 1) % 48 == 0:
            print(
                f"Sequence {seq}, registered {i + 1}/{len(group)} file pairs",
                flush=True,
            )
    d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    d.update({k: v[d["index"]] for k, v in identities.items()})
    summary = dict(
        pairs=len(group),
        lag=step,
        counts=np.sum(counts, axis=0).tolist(),
        overlap={str(k): v.tolist() for k, v in overlap_counts.items()},
        files=[
            dict(source=f, target=f + step, counts=c) for f, c in zip(group, counts)
        ],
    )
    return d, summary


def fit_moments(d, size):
    """Estimate expected moments conditional on range and the source identity."""
    y, band, refs = d["after"], d["band"], d["reference_ids"]
    n = np.bincount(band, minlength=4)
    if not n.min():
        raise ValueError("No support in a range band")
    mean = np.zeros((4, 6))
    np.add.at(mean, band, y)
    mean /= n[:, None]

    def estimate(ids, dim):
        shape = (4, dim, 6)
        denominator = np.zeros(shape[:2])
        total = np.zeros(shape)
        for k in ids.T:
            np.add.at(denominator, (band, k), 1 / ids.shape[1])
            np.add.at(total, (band, k), y / ids.shape[1])
        return (total + mean[:, None, :]) / (denominator[:, :, None] + 1)

    return mean, estimate(d["raw"][:, None], 252), estimate(refs, size)


def predictions(d, pi, table, fit):
    mean, classes, rows = fit
    result = dict(
        band=mean[d["band"]], oracle=classes[d["band"], d["raw"]], current=d["before"]
    )
    # Within a band the same conditional output matrix serves all observations.
    names = ("context", "a", "g", "both", "joint", "restricted")
    result.update({name: np.empty_like(d["after"]) for name in names})
    for band in range(4):
        selected = np.flatnonzero(d["band"] == band)
        for start in range(0, len(selected), 512):
            i = selected[start : start + 512]
            p0 = pi[d["modes"][i]]
            a, g = [table[k].T[d[k + "_ids"][i]].sum(1) for k in ("a", "g")]
            mask = np.zeros_like(p0)
            np.put_along_axis(mask, d["reference_ids"][i], 1, axis=1)
            for key, w in zip(
                names, (p0, p0 * a, p0 * g, p0 * a * g, p0 * mask, p0 * mask * a * g)
            ):
                result[key][i] = normalize(w) @ rows[band]
    return result


def donors(d):
    """Pair opposite azimuth halves within one raw class, file and metre."""
    order = np.lexsort((d["azimuth"], d["metre"], d["raw"], d["frame"]))
    change = np.logical_or.reduce(
        [np.diff(d[k][order]) != 0 for k in ("metre", "raw", "frame")]
    )
    bounds = np.r_[0, np.flatnonzero(change) + 1, len(order)]
    size = np.diff(bounds)
    half = size // 2
    offset = np.arange(len(order)) - np.repeat(bounds[:-1], size)
    first = np.flatnonzero(offset < np.repeat(half, size))
    left, right = order[first], order[first + np.repeat(size - half, half)]
    ok = np.ones(len(left), dtype=bool)
    for k in ("source", "target"):
        ok &= np.linalg.norm(d[k][left] - d[k][right], axis=1) > 2
    return np.r_[left[ok], right[ok]], np.r_[right[ok], left[ok]]
