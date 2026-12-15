"""Spatial operators shared by the deployed readout and fixed-feature interventions."""

import numpy as np
from scipy.spatial import cKDTree


def neighbor_index(xyz, rows=None, *, workers=4):
    """Use the full 32-neighbor query to preserve equal-distance tie ordering."""
    if len(xyz) < 33:
        raise ValueError("Expected at least 33 aligned returns")
    full = rows is None
    self_row = (np.arange(len(xyz)) if full else rows)[:, None]
    d, ids = cKDTree(xyz).query(
        xyz if full else xyz[rows], k=33, eps=0, workers=workers
    )
    order = np.argsort(np.where(ids == self_row, np.inf, d), axis=1, kind="stable")[
        :, :8
    ]
    near = np.take_along_axis(ids, order, axis=1)
    dist = np.take_along_axis(d, order, axis=1)
    if (near == self_row).any():
        raise ValueError("Repeated center")
    return (
        np.column_stack((self_row, near)).astype(np.int32),
        np.column_stack((np.zeros(len(ids)), dist)),
    )


class Neighborhood:
    """Native LiDAR coordinates in metres. Retain self and up to eight other returns."""

    def __init__(self, xyz, classes, workers=4):
        if len(classes) != len(xyz):
            raise ValueError("Misaligned class predictions")
        self.ids, self.metric = neighbor_index(xyz, workers=workers)
        self.local = self.metric <= 1
        self.same = self.local & (classes[self.ids] == classes[:, None])
        self.distance = np.linalg.norm(xyz.astype(np.float64), axis=1)

    def median(self, score, same=True):
        mask = self.same if same else self.local
        values = np.sort(np.where(mask, score[self.ids], np.inf), axis=1)
        n = mask.sum(1)
        rows = np.arange(len(score))
        return 0.5 * (values[rows, (n - 1) // 2] + values[rows, n // 2])

    def dilate(self, score):
        return np.where(self.metric <= 0.25, score[self.ids], -np.inf).max(1)

    def appearance(self, raw, centers, scales):
        scaled = raw / np.interp(self.distance, centers, scales)
        return scan_iqr(self.dilate(self.median(scaled, same=False)))


def scan_iqr(values):
    """Normalize all actual returns before applying any evaluation mask."""
    low, median, high = np.quantile(values, [0.25, 0.5, 0.75])
    if not np.isfinite([low, median, high]).all() or high - low <= 1e-12:
        raise ValueError("Invalid scan spread")
    return (values - median) / (high - low)


def region_relation(classes, instances, rows, columns):
    """Known region labels for training or analysis. A stuff class has no instance target."""
    left, right = classes[rows], classes[columns]
    labeled = (left >= 0) & (right >= 0)
    same = left == right
    things = same & (left < 8)
    determined = labeled & (
        ~things | ((instances[rows] > 0) & (instances[columns] > 0))
    )
    related = same & (~things | (instances[rows] == instances[columns]))
    return determined, related & determined


def count_prefix(probability):
    """Probability of each possible number of selected earlier entries."""
    import torch
    from torch.nn import functional as F

    n, k = probability.shape
    dist = probability.new_ones(n, 1)
    counts = [F.pad(dist, (0, k - 1))]
    for p in probability[:, :-1].split(1, dim=1):
        dist = F.pad(dist * (1 - p), (0, 1)) + F.pad(dist * p, (1, 0))
        counts.append(F.pad(dist, (0, k - dist.shape[1])))
    return torch.stack(counts, dim=1)


def expected_order(values, probability, *, maximum=False):
    """Expected max or conventional median for independent memberships.

    Each row includes its own center with probability one. Given a selected
    sample, let b and a count selected entries below and above it in sorted
    order. Its median weight is one if b=a and one half if |b-a|=1. Sorting
    equal values in any order gives the same statistic. All arithmetic is FP64.
    """
    import torch
    from torch.nn import functional as F

    sorted_values, order = torch.sort(values.double(), dim=1, stable=True)
    p = probability.double().gather(1, order)
    if maximum:
        higher = (1 - p[:, 1:]).flip(1).cumprod(1).flip(1)
        weight = p * F.pad(higher, (0, 1), value=1)
    else:
        before = count_prefix(p)
        after = count_prefix(p.flip(1)).flip(1)
        equal = (before * after).sum(-1)
        adjacent = (before[:, :, :-1] * after[:, :, 1:]).sum(-1) + (
            before[:, :, 1:] * after[:, :, :-1]
        ).sum(-1)
        weight = p * (equal + 0.5 * adjacent)
    return (weight * sorted_values).sum(1)


def surface_links(xyz, ids, distances, *, sampled=False):
    """Compare each adjacent surface in one Cartesian basis, before reading any label.

    All rows have the center in column zero. For sparse fitting observations,
    query the union of the requested centers and donors with the same 33-NN
    operator as deployment. Moments of the directions have unit trace when
    defined. Their pairwise products do not depend on the chosen world axes.
    """
    if sampled:
        needed, inverse = np.unique(ids, return_inverse=True)
        graph, metric = neighbor_index(xyz, needed, workers=1)
        link = inverse.reshape(ids.shape)
        np.testing.assert_array_equal(graph[link[:, 0]], ids)
    else:
        graph, metric, link = ids, distances, ids
        if len(ids) != len(xyz) or np.any(ids[:, 0] != np.arange(len(ids))):
            raise ValueError("Expected a complete ordered neighbor graph")

    x = xyz.astype(np.float64)
    step = x[graph[:, 1:]] - x[graph[:, :1]]
    d = metric[:, 1:]
    valid = (d > 0) & (d <= 1)
    unit = step / np.where(valid, d, 1)[:, :, None] * valid[:, :, None]
    count = valid.sum(1)
    moment = (unit.transpose(0, 2, 1) @ unit) / count.clip(min=1)[:, None, None]
    left, right = link[:, :1], link[:, 1:]
    ok = valid[left[:, 0]] & (count[right] >= 3) & (count[left] >= 3)
    center, donor = moment[left], moment[right]
    u = unit[left[:, 0]]
    strength = np.square(moment).sum((1, 2))
    fields = np.stack(
        np.broadcast_arrays(
            count[left],
            count[right],
            strength[left],
            strength[right],
            np.einsum("bnij,bnij->bn", center, donor),
            np.einsum("bni,bnij,bnj->bn", u, center, u),
            np.einsum("bni,bnij,bnj->bn", u, donor, u),
        ),
        axis=-1,
    )
    return fields, ok, moment, link
