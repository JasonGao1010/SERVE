"""STU data preparation, normal fitting populations and pooled validation metrics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import subprocess
import tempfile
import numpy as np
import torch
from dataclasses import dataclass, field
import math
import random
from vendor.stu.compute_point_level_ood import PointOODMetricsCalculator

LABELS = {
    0: "unlabeled", 1: "inlier", 2: "anomaly", 10: "car",
    11: "bicycle", 13: "bus", 15: "motorcycle", 16: "rail-vehicle",
    18: "truck", 20: "other-vehicle", 30: "person", 31: "bicyclist",
    32: "motorcyclist", 40: "road", 44: "parking", 48: "sidewalk",
    49: "other-ground", 50: "building", 51: "fence", 52: "other-structure",
    60: "lane-marking", 70: "vegetation", 71: "trunk", 72: "terrain",
    80: "pole", 81: "traffic-sign", 99: "other-object", 252: "moving-car",
    253: "moving-bicyclist", 254: "moving-person", 255: "moving-motorcyclist", 256: "moving-rail-vehicle",
    257: "moving-bus", 258: "moving-truck", 259: "moving-other-vehicle",
}

SOURCE_VERSION = "AJAE-V4-NS"

MANIFEST_VERSION = "AJAE-V4-F240-R1"

DATA_ROOT = Path(os.environ.get("STU_ROOT", Path(__file__).resolve().parent / "STU")).expanduser().resolve()

def readonly(values):
    result = np.ascontiguousarray(values)
    result.setflags(write=False)
    return result

def rigid(matrix):
    """Check a source rigid transform at the original reader's file precision."""
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("pose must be a finite 4 x 4 matrix")
    if not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-9, rtol=0):
        raise ValueError("invalid homogeneous row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3, rtol=1e-3):
        raise ValueError("pose rotation is not orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1, abs_tol=1e-3, rel_tol=1e-3):
        raise ValueError("pose rotation determinant is not +1")

@dataclass(frozen=True, slots=True)
class Frame:
    """Original file slots, optional truth and a sensor-to-world pose.

    Only xyzi and the return selection belong to model input. Source identity,
    pose and labels remain separate metadata for construction and supervision.
    """

    frame_id: int
    xyzi: np.ndarray
    pose: np.ndarray
    labels: np.ndarray | None
    sequence_id: int = 206
    partition: str = "train"
    actual: np.ndarray = field(init=False)
    range_m: np.ndarray = field(init=False)
    semantic: np.ndarray | None = field(init=False)
    instance: np.ndarray | None = field(init=False)

    def __post_init__(self):
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if type(self.sequence_id) is not int or self.sequence_id < 0:
            raise ValueError("sequence_id must be a nonnegative integer")
        xyzi = np.asarray(self.xyzi)
        if xyzi.dtype != np.float32 or xyzi.ndim != 2 or xyzi.shape[1] != 4:
            raise TypeError("xyzi must be float32[N,4]")
        if not np.isfinite(xyzi).all():
            raise ValueError("xyzi contains nonfinite values")
        pose = np.asarray(self.pose)
        if pose.dtype != np.float64:
            raise TypeError("pose must be float64[4,4]")
        rigid(pose)
        packed = None if self.labels is None else np.asarray(self.labels)
        if packed is not None and (packed.dtype != np.uint32 or packed.shape != (len(xyzi),)):
            raise TypeError("packed labels must be uint32[N] aligned with xyzi")
        semantic = None if packed is None else (packed & 65535).astype(np.uint16)
        instance = None if packed is None else (packed >> 16).astype(np.uint16)
        # XYZ, not intensity or label, identifies an actual return. Never deduplicate.
        for name, values in (
            ("xyzi", xyzi.copy()), ("pose", pose.copy()),
            ("labels", None if packed is None else packed.copy()),
            ("actual", np.any(xyzi[:, :3] != 0, axis=1)),
            ("range_m", np.linalg.norm(xyzi[:, :3], axis=1)),
            ("semantic", semantic), ("instance", instance),
        ):
            object.__setattr__(self, name, None if values is None else readonly(values))

    @property
    def return_slots(self):
        return np.flatnonzero(self.actual)

def point_targets(frame):
    """Return -1/0/1 for ignored/normal/anomalous points before frame selection."""
    if frame.labels is None:
        raise ValueError("supervision requires ground-truth labels")
    labels = unified_labels(frame.labels)
    valid = frame.actual & (frame.range_m >= 2.5) & (frame.range_m <= 50) & (labels != 0)
    targets = np.full(len(frame.xyzi), -1, dtype=np.int8)
    targets[valid] = (labels[valid] == 2).astype(np.int8)
    return targets

def unified_labels(packed):
    """STU stores raw semantics in the low 16 bits; raw 1 is a valid inlier."""
    raw = np.asarray(packed) & 65535
    unknown = np.setdiff1d(np.unique(raw), list(LABELS))
    if len(unknown):
        raise ValueError(f"unrecognized raw STU semantic labels: {unknown.tolist()}")
    return np.where(raw == 0, 0, np.where(raw == 2, 2, 1)).astype(np.uint8)

def data_path(path):
    path = Path(path)
    return path if path.is_absolute() else DATA_ROOT / path

def file_sha256(path):
    with open(data_path(path), "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def write_json(path, value, *, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

def read_scan(scan, label=None, *, partition="val", expected=None, io_timing=None):
    """Decode unchanged file slots; optionally measure file reads without decoding."""
    scan = data_path(scan)
    start = time.perf_counter()
    raw_scan = scan.read_bytes()
    read_seconds = time.perf_counter() - start
    size = len(raw_scan)
    if not size or size % 16:
        raise ValueError(f"invalid XYZI byte length: {scan}")
    xyzi = np.frombuffer(raw_scan, dtype="<f4").reshape(-1, 4)
    packed = None
    if label is not None:
        label = data_path(label)
        start = time.perf_counter()
        raw_label = label.read_bytes()
        read_seconds += time.perf_counter() - start
        if len(raw_label) != len(xyzi) * 4:
            raise ValueError(f"point/label count mismatch: {scan}")
        packed = np.frombuffer(raw_label, dtype="<u4")
        unified_labels(packed)
    if expected is not None:
        actual = (hashlib.sha256(raw_scan).hexdigest(),
                  None if label is None else hashlib.sha256(raw_label).hexdigest())
        if actual != tuple(expected):
            raise ValueError(f"STU observation changed after manifest creation: {scan}")
    result = Frame(int(scan.stem), xyzi, np.eye(4), packed,
                   sequence_id=int(scan.parent.parent.name), partition=partition)
    if io_timing is not None:
        io_timing["seconds"] = read_seconds
    return result

def load_manifest(path, kind):
    value = json.loads(Path(path).read_text())
    expected = value.pop("sha256")
    if identity(value) != expected or value["version"] not in (MANIFEST_VERSION, SOURCE_VERSION) or value["kind"] != kind:
        raise ValueError(f"invalid {kind} manifest identity: {path}")
    value["sha256"] = expected
    return value

STU_NORMAL_SEMANTICS = {
    10: 0, 252: 0, 11: 1, 15: 2, 18: 3, 258: 3,
    13: 4, 16: 4, 20: 4, 256: 4, 257: 4, 259: 4,
    30: 5, 254: 5, 31: 6, 253: 6, 32: 7, 255: 7,
    40: 8, 60: 8, 44: 9, 48: 10, 49: 11, 50: 12, 51: 13,
    70: 14, 71: 15, 72: 16, 80: 17, 81: 18,
}

def read_normal_record(record, *, source_mapping=None):
    source = record["source"] == "nuscenes"
    if record["source"] != "normal_stu" and not (source and source_mapping and record.get("subset") == "train"):
        raise ValueError("normal training requires fixed normal STU records")
    buffers = {}
    for key in ("scan", "label"):
        content = data_path(record[key]).read_bytes()
        expected = [item[key + "_sha256"] for item in (record, *record.get("normal_fine", ()))
                    if key + "_sha256" in item]
        if expected:
            actual_sha256 = hashlib.sha256(content).hexdigest()
            if any(value != actual_sha256 for value in expected):
                raise ValueError("normal annotation source file changed: " + key)
        buffers[key] = content
    # Decode the exact verified bytes; do not reopen a potentially replaced file.
    raw = np.frombuffer(buffers["scan"], dtype="<f4").reshape(-1, 5 if source else 4)
    label = np.frombuffer(buffers["label"], dtype=np.uint8 if source else "<u4")
    if 'native_slots' in record:
        if source or record['scene'] != '201' or len(raw) != record['slots'] or len(raw) != len(label):
            raise ValueError('Unexpected repeated-slot record')
        raw, label = raw[-record['native_slots']:], label[-record['native_slots']:]
    if not len(raw) or len(raw) != len(label) or not np.isfinite(raw).all():
        raise ValueError("normal scan and point labels do not correspond")
    if source and (np.any(label >= 32) or np.any((raw[:, 4] < 0) | (raw[:, 4] > 31))):
        raise ValueError("unknown original nuScenes category or beam identity")
    if not source:
        unified_labels(label)
    pose = np.asarray(record["pose"], dtype=np.float64)
    rigid(pose)
    label = label.astype(np.int64) & 65535
    if not source and np.any(label == 2):
        raise ValueError("anomaly label entered normal-only training/development")
    actual = np.any(raw[:, :3] != 0, axis=1)
    xyzi = raw[actual, :4].copy()
    if source:
        xyzi[:, 3] /= 255.
    label = label[actual]
    allowed = np.zeros((len(label), 19), dtype=bool)
    mapping = source_mapping if source else {k: (v,) for k, v in STU_NORMAL_SEMANTICS.items()}
    for key, values in mapping.items():
        allowed[np.ix_(label == key, values)] = True
    distance = np.linalg.norm(xyzi[:, :3], axis=1)
    allowed[(distance < 2.5) | (distance > 50)] = False
    result = dict(xyzi=xyzi, allowed=allowed, slots=np.flatnonzero(actual), slot_count=len(raw),
                  pose=pose)
    if not source:
        # A trusted STU inlier can calibrate anomaly scores even if it has no fine class.
        result['normal'] = (label != 0) & (distance >= 2.5) & (distance <= 50)
    return result

class NormalScans:
    """Real normal labels, full input context and bounded supervised queries."""

    def __init__(self, records, *, augment=False, queries=4096, seed=206, source_mapping=None):
        self.source_mapping = source_mapping
        if queries <= 0:
            raise ValueError("normal supervision requires a positive query budget")
        self.records, self.augment, self.queries, self.seed = records, augment, queries, seed

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch
        epoch, index, visit = index if isinstance(index, tuple) else (0, index, 0)
        raw = read_normal_record(self.records[index], source_mapping=self.source_mapping)
        if self.augment:
            angle = np.random.default_rng(np.random.SeedSequence([self.seed, index, epoch, visit, 613])).uniform(-np.pi, np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                                 [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            raw["xyzi"][:, :3] = raw["xyzi"][:, :3] @ rotation.T
        # Voxel representatives must not consume rotation or query randomness.
        voxel_rng = (np.random.default_rng(np.random.SeedSequence([self.seed, index, epoch, visit, 3253]))
                     if self.augment else None)
        result = voxelize(raw["xyzi"], rng=voxel_rng)
        result.update(allowed=torch.from_numpy(raw["allowed"]), slots=torch.from_numpy(raw["slots"]),
                      slot_count=raw["slot_count"], index=index,
                      observation=hypothesis_observation(raw["xyzi"]))
        if 'normal' in raw:
            result['normal'] = torch.from_numpy(raw['normal'])
        valid = np.flatnonzero(raw["allowed"].any(1))
        # Balance observed label sets once each, so coarse points cannot dilute
        # a rare singleton's quota by also belonging to that candidate class.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, index, epoch, visit, 7291]))
        codes = raw["allowed"][valid] @ (np.uint32(1) << np.arange(19, dtype=np.uint32))
        _, groups, counts = np.unique(codes, return_inverse=True, return_counts=True)
        quota = self.queries // max(1, len(counts))
        chosen = []
        for group, count in enumerate(counts):
            candidates = valid[groups == group]
            chosen.extend(candidates if count <= quota else rng.choice(candidates, quota, replace=False))
        chosen = np.asarray(chosen, dtype=np.int64)
        remaining = np.setdiff1d(valid, chosen, assume_unique=True)
        chosen = np.r_[chosen, rng.choice(remaining, min(len(remaining), max(0, self.queries - len(chosen))), replace=False)]
        result["queries"] = torch.from_numpy(np.sort(chosen).astype(np.int64))
        return result

class Scans:
    """Read real STU evaluation scans without changing their original point slots."""

    def __init__(self, manifest):
        if manifest["version"] != MANIFEST_VERSION or manifest["kind"] not in ("val", "test"):
            raise ValueError("STU evaluation requires an unchanged real-scan manifest")
        self.manifest = manifest
        self.records = manifest["records"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        frame = read_scan(record["scan"], record["label"], partition=self.manifest["kind"],
                          expected=(record["scan_sha256"], record["label_sha256"]))
        if frame.labels is None:
            if self.manifest["kind"] != "test":
                raise ValueError("only hidden test scans may omit labels")
            if (int(frame.actual.sum()), len(frame.xyzi)) != (record["points"], record["slots"]):
                raise ValueError("hidden test point identities differ from manifest")
            return dict(xyzi=frame.xyzi[frame.actual].copy(), slots=frame.return_slots,
                        targets=None, instance=None, slot_count=len(frame.xyzi), index=index)
        targets = point_targets(frame)
        observed = (int(frame.actual.sum()), int((targets == 0).sum()),
                    int((targets == 1).sum()), len(frame.xyzi))
        expected = tuple(record[k] for k in ("points", "normal", "anomaly", "slots"))
        if observed != expected:
            raise ValueError(f"decoded counts differ from manifest: {observed} != {expected}")
        return dict(xyzi=frame.xyzi[frame.actual].copy(), slots=frame.return_slots,
                    targets=targets[frame.actual].copy(), instance=frame.instance[frame.actual].copy(),
                    slot_count=len(frame.xyzi), index=index)

GRID_SIZE = .05

def voxelize(xyzi, *, rng=None, lattice_phase=0., origin_alignment=1):
    """Preserve every point identity while constructing the selected voxel input."""
    xyzi = np.asarray(xyzi)
    if xyzi.dtype != np.float32 or xyzi.ndim != 2 or xyzi.shape[1] != 4:
        raise ValueError("input must be float32[N,4]")
    if not len(xyzi) or not np.isfinite(xyzi).all() or np.any(~np.any(xyzi[:, :3] != 0, axis=1)):
        raise ValueError("voxelization requires finite real returns, with no empty ray slots")
    if not np.isfinite(lattice_phase) or not 0 <= lattice_phase < 1:
        raise ValueError("lattice phase must lie in [0, 1)")
    if not isinstance(origin_alignment, (int, np.integer)) or origin_alignment <= 0 or origin_alignment & (origin_alignment - 1):
        raise ValueError("origin alignment must be a positive power of two")
    # Phase moves cell boundaries, not physical coordinates. Half a cell gives
    # nearest-cell grouping except for the explicit floor tie convention.
    grid = np.floor(xyzi[:, :3].astype(np.float64) / GRID_SIZE - lattice_phase).astype(np.int64)
    # Stable grouping preserves original point identities, including multiple returns.
    order = np.lexsort((grid[:, 2], grid[:, 1], grid[:, 0]))
    ordered_grid = grid[order]
    starts = np.r_[True, np.any(ordered_grid[1:] != ordered_grid[:-1], axis=1)]
    pointer = np.r_[np.flatnonzero(starts), len(grid)].astype(np.int64)
    counts = np.diff(pointer)
    unique = ordered_grid[pointer[:-1]]
    inverse = np.empty(len(grid), dtype=np.int64)
    inverse[order] = np.cumsum(starts) - 1
    # Use a real return as in pretraining; evaluation fixes the first original point.
    selected = pointer[:-1] if rng is None else pointer[:-1] + rng.integers(counts)
    voxel_xyzi = xyzi[order[selected]]
    # Match the pretrained pooling origin without translating physical coordinates.
    # A stride-aligned visible-only anchor preserves pooling cell membership
    # under removal of extrema for every pooling stride dividing the alignment.
    shift = (unique.min(axis=0) // origin_alignment) * origin_alignment
    return dict(xyzi=torch.from_numpy(xyzi), grid=torch.from_numpy(unique - shift),
                voxel_xyzi=torch.from_numpy(voxel_xyzi), inverse=torch.from_numpy(inverse),
                order=torch.from_numpy(order), pointer=torch.from_numpy(pointer),
                offset=torch.from_numpy(((xyzi[:, :3].astype(np.float64)
                                          - (grid + .5 + lattice_phase) * GRID_SIZE) / GRID_SIZE).astype(np.float32)))

def prepare_scan(sample):
    result = voxelize(sample["xyzi"])
    for name in ("targets", "slots"):
        result[name] = torch.from_numpy(sample[name])
    result["slot_count"], result["index"] = sample["slot_count"], sample["index"]
    return result

def to_device(sample, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor)
            else to_device(v, device) if isinstance(v, dict) else v
            for k, v in sample.items()}

ANGULAR_NEIGHBORS = tuple((dy*radius, dx*radius) for radius in (1, 3)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)))

def hypothesis_observation(xyzi, cell_degrees=.5):
    """Independent angular cells; withheld cell values never construct its state."""
    xyzi = np.asarray(xyzi)
    if xyzi.ndim != 2 or xyzi.shape[1] != 4:
        raise ValueError("normal hypotheses require XYZI returns")
    xyz = np.asarray(xyzi[:, :3], dtype=np.float64)
    distance = np.linalg.norm(xyz, axis=1)
    if not len(xyz) or np.any(distance <= 0) or not np.isfinite(xyzi).all():
        raise ValueError("normal hypotheses require finite actual returns")
    if not np.isfinite(cell_degrees) or cell_degrees <= 0 or not np.isclose(180 / cell_degrees, round(180 / cell_degrees)):
        raise ValueError("angular cell size must divide 180 degrees")
    rays = xyz / distance[:, None]
    azimuth = (np.rad2deg(np.arctan2(rays[:, 1], rays[:, 0])) + 180) % 360
    elevation = np.rad2deg(np.arcsin(np.clip(rays[:, 2], -1, 1))) + 90
    width, height = round(360 / cell_degrees), round(180 / cell_degrees)
    col = np.floor(azimuth / cell_degrees).astype(np.int64) % width
    row = np.floor(elevation / cell_degrees).astype(np.int64).clip(0, height - 1)
    cells, group, counts = np.unique(row * width + col, return_inverse=True, return_counts=True)
    row, col = cells // width, cells % width
    ca, ce = np.deg2rad((col + .5) * cell_degrees - 180), np.deg2rad((row + .5) * cell_degrees - 90)
    table = np.full(width * height, len(cells), dtype=np.int64)
    table[cells] = np.arange(len(cells))
    neighbors = []
    # Two radii expose local shape and its surroundings without another backbone.
    for dy, dx in ANGULAR_NEIGHBORS:
        valid = (row + dy >= 0) & (row + dy < height)
        ids = np.clip(row + dy, 0, height - 1) * width + (col + dx) % width
        neighbors.append(np.where(valid, table[ids], len(cells)))
    da = (np.deg2rad(azimuth - 180) - ca[group] + np.pi) % (2 * np.pi) - np.pi
    de = np.deg2rad(elevation - 90) - ce[group]
    da, de = da / np.deg2rad(cell_degrees / 2), de / np.deg2rad(cell_degrees / 2)
    values = dict(features=np.column_stack((xyz / 25, xyzi[:, 3], rays)),
                  log_distance=np.log(distance), group=group, order=np.argsort(group, kind="stable"),
                  pointer=np.r_[0, np.cumsum(counts)], neighbors=np.stack(neighbors, 1),
                  position=np.column_stack((np.cos(ca), np.sin(ca), ce / (np.pi / 2))),
                  offset=np.column_stack((da, de, da * da, da * de, de * de)), cells=cells)
    return {key: torch.from_numpy(value.astype(np.int64 if value.dtype.kind in "iu" else np.float32))
            for key, value in values.items()}

class PreparedScans(Scans):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if sample["targets"] is None:
            sample["targets"] = np.full(len(sample["xyzi"]), -1, np.int8)
        result = prepare_scan(sample)
        result["observation"] = hypothesis_observation(sample["xyzi"])
        if sample.get("instance") is not None:
            result["instance"] = torch.from_numpy(sample["instance"].astype(np.int64))
        return result

def subset_manifest(manifest, indices):
    """Select declared frames without changing labels, returns or eligibility."""
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("evaluation indices must be nonempty and unique")
    if any(type(i) is not int or i < 0 or i >= len(manifest['records']) for i in indices):
        raise ValueError("evaluation index outside source manifest")
    result = {key: manifest[key] for key in ('version', 'kind', 'directory')}
    result.update(records=[manifest['records'][i] for i in indices],
                  source_manifest_sha256=manifest['sha256'], source_record_indices=indices,
                  population='Explicit frame subset; not full validation or unseen data')
    if 'labeled' in manifest:
        result['labeled'] = manifest['labeled']
    result['sha256'] = identity(result)
    return result

HOLDOUT = frozenset((137, 141, 144, 146, 152))
FAST_FRAMES = 192


def development_population(full, *, holdout=False):
    indices = [i for i, row in enumerate(full["records"])
               if row["eligible"] and (row["sequence"] in HOLDOUT) == holdout]
    return subset_manifest(full, indices)


def screen_population(size=FAST_FRAMES, dev=None):
    """Allocate proportional quotas, then pick temporal stratum midpoints in each sequence."""
    if dev is None:
        dev = development_population(load_manifest(VALIDATION, "val"))
    groups = {}
    for i, row in enumerate(dev["records"]):
        groups.setdefault(row["sequence"], []).append(i)
    if set(groups) & HOLDOUT or len(groups) != 14 or not len(groups) <= size <= len(dev["records"]):
        raise ValueError("Fast subsets must cover the 14 development sequences only")
    # Start with one frame per sequence. Distribute the remainder in proportion
    # to the remaining frame capacity, using largest remainders for integer quotas.
    extra = size - len(groups)
    capacity = len(dev["records"]) - len(groups)
    quotas = {k: 1 + extra*(len(v)-1)//capacity for k,v in groups.items()}
    order = sorted(groups, key=lambda k: (-(extra*(len(groups[k])-1) % capacity), k))
    for key in order[:size-sum(quotas.values())]:
        quotas[key] += 1
    selected = []
    for key, indices in groups.items():
        ordered = sorted(indices, key=lambda i: dev["records"][i]["frame"])
        n = quotas[key]
        selected.extend(ordered[(2*j+1)*len(ordered)//(2*n)] for j in range(n))
    if size == FAST_FRAMES:
        # Preserve the three historical frame substitutions for paired comparisons.
        replacements = {(139,424):425, (143,239):240, (139,389):387}
        by_id = {(r["sequence"], r["frame"]): i for i,r in enumerate(dev["records"])}
        for (seq, old), new in replacements.items():
            selected.remove(by_id[seq,old])
            selected.append(by_id[seq,new])
    return subset_manifest(dev, sorted(selected))


def rank_metrics(normal_scores, anomaly_scores):
    """Independently recompute exact pooled metrics; sort normal scores in place."""
    normal_scores, anomaly_scores = np.asarray(normal_scores), np.asarray(anomaly_scores)
    if (normal_scores.ndim != 1 or anomaly_scores.ndim != 1
            or not len(normal_scores) or not len(anomaly_scores)
            or not np.isfinite(normal_scores).all() or not np.isfinite(anomaly_scores).all()):
        raise ValueError("rank verification requires finite scores from both classes")
    normal_scores.sort(kind="quicksort")
    thresholds, positives = np.unique(anomaly_scores, return_counts=True)
    thresholds, positives = thresholds[::-1], positives[::-1]
    less = np.searchsorted(normal_scores, thresholds, side="left")
    right = np.searchsorted(normal_scores, thresholds, side="right")
    tied = right - less
    false_positives = len(normal_scores) - less
    true_positives = positives.cumsum(dtype=np.int64)
    recall = true_positives.astype(np.float64) / len(anomaly_scores)
    precision = true_positives / (true_positives + false_positives)
    ap = np.sum(positives.astype(np.float64) / len(anomaly_scores) * precision)
    # AUROC is the fraction of positive/negative pairs ordered correctly, with
    # half credit for a tie; no float32 accumulation over millions of points.
    auroc = np.dot(positives.astype(np.float64), less.astype(np.float64) + .5 * tied)
    auroc /= len(anomaly_scores) * len(normal_scores)
    # sklearn removes a ROC vertex only when adjacent positive AND negative
    # increments agree. A negative-only threshold between positive groups keeps
    # the preceding positive vertex. Pure negative vertices cannot first cross 95%.
    keep = np.ones(len(thresholds), dtype=bool)
    keep[:-1] = ((less[:-1] > right[1:]) | (positives[:-1] != positives[1:])
                | (tied[:-1] != tied[1:]))
    if thresholds[0] >= normal_scores[-1]:
        keep[0] = True  # The first vertex is retained even on a straight ROC segment.
    crossing = np.flatnonzero(keep & (recall > .95))[0]
    return dict(AP=float(100 * ap), AUROC=float(100 * auroc),
                FPR95=float(100 * (false_positives[crossing] / len(normal_scores))),
                threshold=float(thresholds[crossing]))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def host_disk(destination="."):
    from shutil import disk_usage
    volume = Path(destination).resolve()
    while not volume.exists():
        volume = volume.parent
    local_free = disk_usage(volume).free
    if "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower():
        shell = "/mnt/c/Program Files/PowerShell/7/pwsh.exe"
        free = subprocess.check_output([shell, "-NoProfile", "-Command",
                                        "(Get-Volume -DriveLetter E).SizeRemaining"], text=True)
        return {"SizeRemaining": min(local_free, int(free.strip()))}
    return {"SizeRemaining": local_free}

def disk_check(remaining_peak=0, destination="."):
    disk = host_disk(destination)
    if disk["SizeRemaining"] < 10_000_000_000 + remaining_peak:
        raise RuntimeError(f"Output volume remaining {disk['SizeRemaining']} bytes cannot cover "
                           f"{remaining_peak} more bytes and the fixed 10 GB reserve")
    return disk

ROOT = Path(__file__).resolve().parent

SEED = 206

THREADS = 4

QUERIES = 512

FIT_FRAMES = (0, 16, 33, 50, 67, 84, 101, 118)

INITIAL = ROOT / 'assets/initial.pt'

INITIAL_SHA = 'ed51958b2d6bceda108c35c96e3e6d101cdb11310d4fb2fe92d8e13a9647626d'

VALIDATION = ROOT / 'data/validation.json'

COVERAGE = ROOT / 'data/stu-coverage.json.gz'

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def coverage_data():
    import gzip
    with gzip.open(COVERAGE) as stream:
        manifest = json.load(stream)
    records = sorted(manifest['records'], key=lambda r: r['source'] != 'normal_stu')
    logs = set(manifest['calibration_logs'])
    groups = {'fit': [], 'calibration': []}
    for i, row in enumerate(records):
        source = row['source']
        expected = 'calibration' if row.get('log_token') in logs else 'fit'
        if (row['subset'] != 'train' or row['role'] != expected
                or source not in ('normal_stu', 'nuscenes')
                or (source == 'normal_stu' and row['scene'] not in ('201','206'))):
            raise ValueError('Invalid coverage population membership')
        groups[expected].append(i)
    if (sum(r['source'] == 'normal_stu' for r in records), len(groups['fit']),
            len(groups['calibration'])) != (1131, 1131, 762):
        raise ValueError('Incomplete coverage population')
    mapping = {int(k): tuple(v) for k,v in manifest['mapping'].items()}
    return NormalScans(records, queries=QUERIES, seed=SEED, source_mapping=mapping), groups

def stu_normal_split():
    """All of STU 206 for fitting, all of STU 201 reserved for normal calibration."""
    data, _ = coverage_data()
    fit, calibration = ([r for r in data.records if r['source'] == 'normal_stu' and r['scene'] == seq]
                        for seq in ('206', '201'))
    if ([r['frame'] for r in fit] != list(range(449))
            or [r['frame'] for r in calibration] != list(range(682))
            or {r['scan_sha256'] for r in fit} & {r['scan_sha256'] for r in calibration}):
        raise ValueError('Invalid sequence-held-out normal populations')
    return NormalScans(fit, queries=QUERIES, seed=SEED), NormalScans(calibration, queries=QUERIES, seed=SEED)

@torch.no_grad()
def evaluate(model, manifest, output, *, budget=None, evidence_population=None, checkpoint=None):
    """Official point selection, original order, exact pooled AP; bounded storage."""
    model.eval()
    calculator = PointOODMetricsCalculator()
    dataset = PreparedScans(manifest)
    count = sum(r['normal'] + r['anomaly'] for r in manifest['records'] if r['eligible'])
    extra = 0
    if evidence_population is not None:
        if evidence_population != "dev-192" or not checkpoint:
            raise ValueError("Evidence export requires a development population and checkpoint")
        # Current lossless scalar/ID layout uses 152 bytes per observed return.
        extra = sum(160 * r["points"] + 65536 for r in manifest["records"])
    disk_check(count * 5 + extra + 10_000_000, output)
    output.mkdir(parents=True, exist_ok=True)
    scores = np.lib.format.open_memmap(output / 'scores.npy', mode='w+', dtype=np.float32, shape=(count,))
    labels = np.lib.format.open_memmap(output / 'labels.npy', mode='w+', dtype=np.int8, shape=(count,))
    cursor = 0
    start = time.perf_counter()
    for i in range(len(dataset)):
        if budget is not None and time.perf_counter() - start >= budget:
            raise TimeoutError('Validation exceeded its 600-second budget')
        sample = dataset[i]
        truth = np.where(sample['targets'].numpy() < 0, 0, sample['targets'].numpy() + 1)
        inputs = {k: v for k, v in sample.items() if k not in ('targets', 'instance', 'index')}
        inputs = to_device(inputs, 'cuda')
        if evidence_population is None:
            result = model.predict(inputs)
        else:
            result = record_evidence(model, inputs, sample, manifest["records"][i],
                                     evidence_population, i, output / f"{i:04}.npz", checkpoint)
        prediction = result['score'].detach().float().cpu().numpy()
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError('Invalid prediction shape or values')
        calculator.update(sample['xyzi'][:, :3].numpy(), prediction, truth)
        if len(calculator.all_scores) != 1:
            raise ValueError('Fixed eligible frame omitted by official evaluator')
        values, targets = calculator.all_scores.pop(), calculator.all_labels.pop()
        stop = cursor + len(values)
        scores[cursor:stop], labels[cursor:stop] = values, targets
        cursor = stop
        if (i + 1) % 25 == 0 or i + 1 == len(dataset):
            disk_check(destination=output)
            print(f'validation {i+1}/{len(dataset)}; {cursor} points; {time.perf_counter()-start:.1f}s', flush=True)
    if cursor != count:
        raise ValueError('Point population changed')
    scores.flush(); labels.flush()
    calculator.all_scores, calculator.all_labels = [scores], [labels]
    metrics = {k: float(v) for k, v in calculator.compute_metrics().items()}
    independent = rank_metrics(scores[labels == 0].copy(), scores[labels == 1].copy())
    for metric in ('AP', 'AUROC', 'FPR95'):
        if abs(metrics[metric] - independent[metric]) > 1e-9:
            raise ValueError(f'Independent {metric} recomputation disagrees')
    if budget is not None and time.perf_counter() - start > budget:
        raise TimeoutError('Validation exceeded its 600-second budget')
    return dict(metrics=metrics, independent=independent, scans=len(dataset), points=len(labels),
                manifest_sha256=manifest['sha256'], seconds=time.perf_counter()-start,
                scope='STU subset AP; not official full-validation AP')


def evidence_frame(population, index):
    """Read canonical XYZI and return IDs before label-based evaluation or fit sampling."""
    if population in ("fit", "calibration"):
        fit, calibration = stu_normal_split()
        records = fit.records[:350] if population == "fit" else calibration.records
        dataset = None
    else:
        dev = development_population(load_manifest(VALIDATION, "val"))
        if population == "dev-192":
            dev = screen_population(dev=dev)
        else:
            raise ValueError("Unknown cache population")
        records = dev["records"]
        dataset = Scans(dev)
    if not 0 <= index < len(records):
        raise IndexError("Frame index outside population")
    record = records[index]
    sample = read_normal_record(record) if dataset is None else dataset[index]
    return sample, record


def save_evidence(path, arrays):
    """Publish a complete shard without replacing a concurrent writer's result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    disk_check(sum(np.asarray(v).nbytes for v in arrays.values()) + 65536, path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez(tmp, **arrays)
        tmp.flush()
        os.link(tmp.name, path)


PRODUCER_REVISION = "251444f0f29cc212cd35c024538f443577793dc7"


def producer_source():
    # Frozen upstream implementation through load_model, excluding readout experiments below.
    source = (ROOT / "train.py").read_bytes().split(b"@torch.inference_mode()\ndef predict(model, path):")[0]
    return hashlib.sha256(source).hexdigest()


def record_evidence(model, inputs, sample, record, population, index, path, checkpoint):
    """Save the live scorer's tensors and return the same prediction to the evaluator."""
    evidence = {}
    prediction = model.predict(inputs, evidence=evidence)
    evidence.update(score=prediction["score"], semantic=prediction["semantic"],
                    confidence=prediction["confidence"])
    arrays = {k: v.detach().cpu().numpy() for k, v in evidence.items()}
    if any(len(v) != len(sample["slots"]) or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Evidence does not align with actual returns")
    arrays.update(slots=np.asarray(sample["slots"]), slot_count=sample["slot_count"],
                  population=population, index=index, scan=record["scan"], scan_sha256=record["scan_sha256"],
                  label_sha256=record["label_sha256"], checkpoint=checkpoint,
                  producer_revision=PRODUCER_REVISION, producer_source=producer_source(), prepare_source=legacy_reader_digest())
    save_evidence(path, arrays)
    return prediction


def diagnose_evidence(path, config):
    """Check a retained development shard and count paired recoveries at 1% empirical FPR."""
    with np.load(path, allow_pickle=False) as shard:
        population = str(shard["population"])
        if population != "dev-192":
            raise ValueError("Paired anomaly diagnosis requires development scans")
        raw, record = evidence_frame(population, int(shard["index"]))
        expected = dict(checkpoint=config["model_sha256"], scan=record["scan"],
                        scan_sha256=record["scan_sha256"], label_sha256=record["label_sha256"],
                        slot_count=raw["slot_count"], producer_revision=PRODUCER_REVISION, producer_source=producer_source(),
                        prepare_source=legacy_reader_digest())
        if any(shard[k].item() != v for k, v in expected.items()) or not np.array_equal(
                raw["slots"], shard["slots"]):
            raise ValueError("Evidence producer, scan or return IDs differ")
        truth = raw["targets"]
        alarms, operating = {}, {}
        for key in ("A", "G", "score"):
            values = shard[key]
            if values.shape != truth.shape or not np.isfinite(values).all():
                raise ValueError("Invalid evidence vector")
            normal = values[truth == 0]
            pivot = len(normal) - len(normal) // 100 - 1
            threshold = np.partition(normal, pivot)[pivot]
            operating[key] = dict(threshold=float(threshold), normal_points=len(normal),
                                  false_positives=int((normal > threshold).sum()),
                                  cutoff_ties=int((normal == threshold).sum()))
            alarms[key] = values[truth == 1] > threshold
        a, g, joint = (alarms[k] for k in ("A", "G", "score"))
        masks = dict(both=a & g, appearance_only=a & ~g, geometry_only=~a & g,
                     neither=~a & ~g, confident=shard["confidence"][truth == 1] >= .9)
        return dict(scope="Single-frame diagnostic at per-readout empirical 1% FPR ceilings",
                    scan=record["scan"], operating_points=operating,
                    cohorts={k: dict(anomalies=int(v.sum()), detected=int((v & joint).sum()))
                             for k, v in masks.items()})


def paper_config():
    config = json.loads((ROOT / "config.json").read_text())
    if digest(INITIAL) != INITIAL_SHA or digest(ROOT / "model.pt") != config["model_sha256"]:
        raise ValueError("Model weights changed")
    return config


def check_frame(scores, record):
    example = record["verification_frame"]
    frame = read_scan(
        example["scan"],
        example["label"],
        expected=(example["scan_sha256"], example["label_sha256"]),
    )
    slots = np.flatnonzero(point_targets(frame) >= 0)
    if scores.stat().st_size != len(frame.actual) * 4:
        raise ValueError("Expected exactly one little-endian float32 per original slot")
    values = np.fromfile(scores, dtype="<f4")
    if not np.isfinite(values).all() or np.any(values[~frame.actual] != 0):
        raise ValueError("Output does not preserve the original scan slots")
    for name, vector in [
        ("eligible_slots", slots.astype("<i8")),
        ("eligible_scores", values[slots]),
    ]:
        if hashlib.sha256(vector.tobytes()).hexdigest() != example[name + "_sha256"]:
            raise ValueError(f"Archived {name} disagrees with the output")
    print(
        f"Bitwise agreement on {len(slots):,} evaluated returns in {len(values):,} original slots."
    )


def validate(model, destination, record, population="dev-192", *, save_evidence=False):
    if destination.exists():
        raise FileExistsError(destination)
    full = load_manifest(VALIDATION, "val")
    indices = [i for i, r in enumerate(full["records"]) if r["eligible"]]
    manifest = subset_manifest(full, indices)
    if manifest["sha256"] != record["portable_population_sha256"]:
        raise ValueError("Validation manifest changed")
    if population == "dev-192":
        manifest = screen_population(dev=development_population(full))
    elif population != "archive":
        raise ValueError("Unknown evaluation population")
    if save_evidence and population == "archive":
        raise ValueError("Use development populations for research caches")
    destination.mkdir(parents=True, exist_ok=False)
    outcome = evaluate(model, manifest, destination, evidence_population=population if save_evidence else None,
                       checkpoint=record["model_sha256"])
    outcome.update(
        scope=population,
        checkpoint_sha256=record["model_sha256"],
    )
    write_json(destination / "result.json", outcome)
    print(json.dumps(outcome["metrics"], indent=2))


# Public frozen host and point interface

PUBLIC_REVISION = 'a8e76e92efbb2061639f5c683968bc5d248ee002'
PUBLIC_SHA = '95f151f6edcfbf315cd06df6afd261f2a2fde300d3c693dd26b1305d642ecc30'
PUBLIC_CLASSES = ('barrier','bicycle','bus','car','construction_vehicle','motorcycle','pedestrian',
                  'traffic_cone','trailer','truck','driveable_surface','other_flat','sidewalk','terrain',
                  'manmade','vegetation')


@dataclass(frozen=True)
class SensorSpec:
    beam_count: int | None = None
    vertical_angles_deg: tuple[float,...] | None = None
    vertical_fov_deg: tuple[float,float] | None = None
    ring_ids: np.ndarray | None = None


@dataclass(frozen=True)
class PointObservations:
    """Observed metric returns, original slot IDs and native, point-aligned host outputs."""
    xyz: np.ndarray
    ids: np.ndarray
    features: torch.Tensor
    logits: torch.Tensor
    vocabulary: tuple[str,...]
    intensity: np.ndarray | None = None
    sensor: SensorSpec = field(default_factory=SensorSpec)

    def __post_init__(self):
        n = len(self.xyz)
        if (self.xyz.shape!=(n,3) or self.ids.shape!=(n,) or len(np.unique(self.ids))!=n
                or self.features.ndim!=2 or len(self.features)!=n or self.logits.shape!=(n,len(self.vocabulary))
                or (self.intensity is not None and self.intensity.shape!=(n,))
                or (self.sensor.ring_ids is not None and self.sensor.ring_ids.shape!=(n,))):
            raise ValueError('Invalid point alignment, semantic vocabulary or sensor metadata')


def adapted_host_digest():
    return json.loads((ROOT/'config.json').read_text())['model_sha256']


def adapted_observations(provider,xyzi,ids,sensor=None):
    """Expose the deployed frozen host output through the common point interface."""
    feature,logits = provider(xyzi)
    vocabulary = tuple(LABELS[k] for k in (10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81))
    return PointObservations(xyzi[:,:3],ids,feature,logits,vocabulary,xyzi[:,3],sensor or SensorSpec())


class PublicLitePT(torch.nn.Module):
    def __init__(self,checkpoint=None):
        super().__init__()
        from vendor.litept.model import LitePT
        default = (Path.home()/'.cache/huggingface/hub/models--prs-eth--LitePT/snapshots'/PUBLIC_REVISION/
                   'nuscenes-semseg-litept-small-v1m1/model/model_best.pth')
        path = Path(checkpoint or os.environ.get('LITEPT_PUBLIC_WEIGHTS',default))
        if digest(path)!=PUBLIC_SHA:
            raise ValueError('Public LitePT-S release digest differs')
        state = torch.load(path,map_location='cpu',weights_only=False)['state_dict']
        self.backbone = LitePT(shuffle_orders=False,fp32_attention=True)
        self.seg_head = torch.nn.Linear(72,len(PUBLIC_CLASSES))
        self.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
        for module in self.backbone.modules():
            if hasattr(module,'shuffle_orders'):
                module.shuffle_orders = False
        self.requires_grad_(False).eval().cuda()

    @torch.inference_mode()
    def forward(self,xyz,ids,intensity=None,sensor=None):
        # Deterministic single-view validation host. STU remission is already in
        # fractional units. Saturate the high tail for the host's [0,1] input.
        # The raw geometry encoder still receives original remission.
        strength = np.zeros(len(xyz),np.float32) if intensity is None else np.clip(intensity,0,1)
        sample = to_device(voxelize(np.column_stack((xyz,strength)).astype(np.float32)),'cuda')
        points = sample['voxel_xyzi']
        decoded = self.backbone(dict(coord=points[:,:3],feat=points,grid_coord=sample['grid'],
                                grid_size=GRID_SIZE,offset=torch.tensor([len(points)],device=points.device))).feat
        inverse = sample['inverse']
        return PointObservations(xyz,ids,decoded[inverse],self.seg_head(decoded)[inverse],PUBLIC_CLASSES,
                                 intensity,sensor or SensorSpec())


def legacy_reader_digest():
    """Hash the unchanged historical reader bytes used in pre-public-host cache identities."""
    source = Path(__file__).read_bytes()
    before, section = source.split(b'# Public frozen host and point interface\n',1)
    after = section.split(b'# End public frozen host and point interface\n',1)[1]
    return hashlib.sha256((before+after).replace(b'legacy_reader_digest()',b'digest(__file__)')).hexdigest()
# End public frozen host and point interface
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task")
    tasks.add_parser("check-frame", help="Verify archived reference scores").add_argument("scores", type=Path)
    tasks.add_parser("diagnose", help="Inspect aligned development evidence for one frame").add_argument("shard", type=Path)
    args = parser.parse_args()
    record = paper_config()
    if args.task == "diagnose":
        print(json.dumps(diagnose_evidence(args.shard, record), indent=2))
    elif args.task == "check-frame":
        check_frame(args.scores, record)
    else:
        if digest(ROOT / "intermediate.pt") != record["intermediate_sha256"]:
            raise ValueError("Intermediate weights changed")
        print("All three paper checkpoints match the archived digests.")
