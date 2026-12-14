"""Registered static STU patches and range-matched controls for normal supervision."""

import hashlib

import numpy as np
from scipy.spatial import cKDTree

import prepare as p


def read(record):
    """Keep the immutable STU normal mask and attach packed labels in its slot order."""
    if record["scene"] != "206" or not 0 <= record["frame"] < 350:
        raise ValueError("Expected a normal fit or probe frame from STU 206")
    raw = p.read_normal_record(record)
    # The benchmark reader does not return the upper 16 bits. Check this read
    # against the same manifest before using instance identities for matching.
    content = p.data_path(record["label"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != record["label_sha256"]:
        raise ValueError("Normal annotation changed between reads")
    packed = np.frombuffer(content, dtype="<u4")[raw["slots"]]
    raw.update(instance=packed >> 16, raw_label=packed & 65535)
    return raw


def triples(population):
    """Nonoverlapping runs of three within either normal split, never across splits.

    Fit has nine consecutive scans per block. The last two of 35 probe scans
    lack a third partner and remain available for single-scan diagnostics.
    """
    indices = np.asarray([i for i, _ in population])
    probe = indices % 10 == 9
    if np.any(probe) and not np.all(probe):
        raise ValueError("A revisit study cannot mix fit and probe scans")
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Revisit scans must be unique and ordered")
    stride = 10 if np.all(probe) else 1
    start = 0
    for end in range(len(indices)):
        if end > start and indices[end] - indices[end - 1] != stride:
            start = end
        if end - start == 2:
            yield tuple(population[start : end + 1])
            start = end + 1


# Use the historical STU three-frame correspondence limits (see 9a2ac34,
# surface_repeats). They bound center association, never the anomaly score.
MAX_DISTANCE = 0.15
RATIO = 0.8


def _reciprocal(source, target):
    """Map source rows to unambiguous mutual nearest targets, else -1."""

    def candidates(a, b):
        # No larger runner-up can invalidate an otherwise eligible match.
        distances, rows = b.query(
            a.data,
            k=2,
            workers=p.THREADS,
            distance_upper_bound=np.nextafter(MAX_DISTANCE / RATIO, np.inf),
        )
        near, other = distances.T
        return np.where((near <= MAX_DISTANCE) & (near < RATIO * other), rows[:, 0], -1)

    forward = candidates(source, target)
    backward = candidates(target, source)
    rows = np.flatnonzero(forward >= 0)
    forward[rows[backward[forward[rows]] != rows]] = -1
    return forward


def _donors(raw, right):
    """Swap distant patches within a last-scan raw class and one-meter range bin.

    Only disjoint pairs contribute. The resulting donor multiset equals the
    original last endpoints on the valid subset, including their multiplicity.
    """
    xyz = raw["xyzi"][right, :3].astype(np.float64)
    bins = np.floor(np.linalg.norm(xyz, axis=1))
    label = raw["raw_label"][right]
    order = np.lexsort((np.arctan2(xyz[:, 1], xyz[:, 0]), bins, label))
    change = (np.diff(label[order]) != 0) | (np.diff(bins[order]) != 0)
    bounds = np.r_[0, np.flatnonzero(change) + 1, len(order)]
    sizes = np.diff(bounds)
    half = sizes // 2
    # Separate in azimuth while retaining both ends of an odd-sized group.
    offset = np.arange(len(order)) - np.repeat(bounds[:-1], sizes)
    first = np.flatnonzero(offset < np.repeat(half, sizes))
    a, b = order[first], order[first + np.repeat(sizes - half, half)]
    distinct = np.linalg.norm(xyz[a] - xyz[b], axis=1) > 2 * MAX_DISTANCE
    a, b = a[distinct], b[distinct]
    donor = right.copy()
    donor[a], donor[b] = right[b], right[a]
    return donor, donor != right


def match(first, middle, last):
    """Return aligned first, middle, last and donor row indices plus donor validity.

    STU poses transform sensor columns to world coordinates, hence R.T for
    row vectors. Query every measured return before testing eligibility so
    ignoring a foreground return cannot manufacture a reciprocal match.
    Registration selects visible, spatially consistent static patches, not
    guaranteed material scatterers. Neither descriptor residuals nor host
    predictions, plane fits or local normals select the withheld observations.
    """
    scans = first, middle, last
    trees = [
        cKDTree(raw["xyzi"][:, :3] @ raw["pose"][:3, :3].T + raw["pose"][:3, 3])
        for raw in scans
    ]
    ab = _reciprocal(trees[0], trees[1])
    ac = _reciprocal(trees[0], trees[2])
    bc = _reciprocal(trees[1], trees[2])
    left = np.flatnonzero((ab >= 0) & (ac >= 0))
    left = left[bc[ab[left]] == ac[left]]
    rows = left, ab[left], ac[left]
    label = first["raw_label"][left]
    instance = first["instance"][left]
    # STU 252-259 are moving actors. Coarse inliers lack a static category.
    # For thing labels require a measured instance identity as well.
    keep = (label >= 10) & (label < 252) & ((label >= 40) | (instance > 0))
    for raw, index in zip(scans, rows):
        keep &= raw["normal"][index] & (raw["raw_label"][index] == label)
        keep &= raw["instance"][index] == instance
    left, center, right = (r[keep] for r in rows)
    donor, valid = _donors(last, right)
    return left, center, right, donor, valid
