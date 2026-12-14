"""Spatial operators shared by the deployed readout and fixed-feature interventions."""

import numpy as np
from scipy.spatial import cKDTree


class Neighborhood:
    """Native LiDAR coordinates in metres. Retain self and up to eight other returns."""

    def __init__(self, xyz, classes, workers=4):
        # The width of the original 32-neighbor query affects equal-distance ties.
        if len(xyz) < 33 or len(classes) != len(xyz):
            raise ValueError("Expected at least 33 aligned returns")
        d, ids = cKDTree(xyz).query(xyz, k=33, eps=0, workers=workers)
        self_row = np.arange(len(ids))[:, None]
        order = np.argsort(np.where(ids == self_row, np.inf, d), axis=1, kind="stable")[
            :, :8
        ]
        near = np.take_along_axis(ids, order, axis=1)
        dist = np.take_along_axis(d, order, axis=1)
        if (near == self_row).any():
            raise ValueError("Repeated center")
        self.ids = np.column_stack((self_row, near)).astype(np.int32)
        self.metric = np.column_stack((np.zeros(len(ids)), dist))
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
