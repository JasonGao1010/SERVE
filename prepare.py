"""STU data preparation, normal fitting populations and pooled validation metrics."""

import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from dataclasses import dataclass, field
import math
import random
import subprocess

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

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("STU_ROOT", ROOT / "STU")).expanduser().resolve()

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

# -1 denotes missing fine supervision, including valid generic inliers.
FINE_CLASS = np.full(65536, -1, dtype=np.int16)
for raw_id, class_id in STU_NORMAL_SEMANTICS.items():
    FINE_CLASS[raw_id] = class_id
FINE_CLASS.setflags(write=False)


def read_normal_record(record):
    if record["source"] != "normal_stu" or record["subset"] != "train":
        raise ValueError("Normal fitting and calibration require STU train records")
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
    raw = np.frombuffer(buffers["scan"], dtype="<f4").reshape(-1, 4)
    label = np.frombuffer(buffers["label"], dtype="<u4")
    if 'native_slots' in record:
        if record['scene'] != '201' or len(raw) != record['slots'] or len(raw) != len(label):
            raise ValueError('Unexpected repeated-slot record')
        raw, label = raw[-record['native_slots']:], label[-record['native_slots']:]
    if not len(raw) or len(raw) != len(label) or not np.isfinite(raw).all():
        raise ValueError("normal scan and point labels do not correspond")
    unified_labels(label)
    label = label & 65535
    if np.any(label == 2):
        raise ValueError("Anomaly label entered the normal-only population")
    actual = np.any(raw[:, :3] != 0, axis=1)
    xyzi, label = raw[actual], label[actual]
    distance = np.linalg.norm(xyzi[:, :3], axis=1)
    in_range = (distance >= 2.5) & (distance <= 50)
    fine = FINE_CLASS[label]
    fine[~in_range] = -1
    return dict(xyzi=xyzi, fine=fine, normal=(label != 0) & in_range)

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
                    targets=targets[frame.actual].copy(), semantic=frame.semantic[frame.actual].copy(),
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

def to_device(sample, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor)
            else to_device(v, device) if isinstance(v, dict) else v
            for k, v in sample.items()}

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

def host_disk():
    if "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower():
        shell = "/mnt/c/Program Files/PowerShell/7/pwsh.exe"
        free = subprocess.check_output([shell, "-NoProfile", "-Command",
                                        "(Get-Volume -DriveLetter E).SizeRemaining"], text=True)
        return {"SizeRemaining": int(free.strip())}
    from shutil import disk_usage
    disk = disk_usage(Path.cwd())
    return {"Size": disk.total, "SizeRemaining": disk.free}

def disk_check(remaining_peak=0):
    disk = host_disk()
    if disk["SizeRemaining"] < 10_000_000_000 + remaining_peak:
        raise RuntimeError(f"Output volume remaining {disk['SizeRemaining']} bytes cannot cover "
                           f"{remaining_peak} more bytes and the fixed 10 GB reserve")
    return disk


SEED = 206

THREADS = 4

INITIAL = ROOT / 'assets/initial.pt'

INITIAL_SHA = 'ed51958b2d6bceda108c35c96e3e6d101cdb11310d4fb2fe92d8e13a9647626d'

VALIDATION = ROOT / 'data/validation.json'

COVERAGE = ROOT / 'data/stu-coverage.json.gz'

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def stu_normal_split():
    """All of STU 206 for fitting, all of STU 201 reserved for normal calibration."""
    import gzip
    with gzip.open(COVERAGE) as stream:
        records = json.load(stream)['records']
    fit, calibration = ([r for r in records if r['source'] == 'normal_stu' and r['scene'] == seq]
                        for seq in ('206', '201'))
    if ([r['frame'] for r in fit] != list(range(449))
            or [r['frame'] for r in calibration] != list(range(682))
            or {r['scan_sha256'] for r in fit} & {r['scan_sha256'] for r in calibration}):
        raise ValueError('Invalid sequence-held-out normal populations')
    return fit, calibration

def development_population(full):
    # Proportional sequence quotas preserve the full population's frame mix.
    # Largest remainders break ties by sequence ID; no scores or anomaly counts
    # influence selection beyond the unchanged official eligibility rule.
    groups = {}
    for i, record in enumerate(full['records']):
        if record['eligible']:
            groups.setdefault(record['sequence'], []).append(i)
    sequences = sorted(groups)
    if len(sequences) != 19:
        raise ValueError('Expected 19 eligible STU sequences')
    total = sum(map(len, groups.values()))
    quotas = {key: 320 * len(groups[key]) // total for key in sequences}
    remainder = sorted(sequences, key=lambda key:
                       (-(320 * len(groups[key]) % total), key))
    for key in remainder[:320 - sum(quotas.values())]:
        quotas[key] += 1
    indices = []
    for key in sequences:
        ordered = sorted(groups[key], key=lambda i: full['records'][i]['frame'])
        count = quotas[key]
        if not 1 <= count <= len(ordered):
            raise ValueError('Validation quota cannot cover every sequence')
        # Midpoints of equal-width temporal rank strata, using integer arithmetic.
        indices.extend(ordered[(2*j + 1)*len(ordered)//(2*count)] for j in range(count))
    return subset_manifest(full, sorted(indices))


# Screening has a fixed wall-clock budget. Validation, initialization and
# calibration are timed separately from optimization.
SCREEN_SECONDS = 300


def screen_population():
    """Sample up to two temporal strata per sequence inside the existing development set."""
    dev = development_population(load_manifest(VALIDATION, "val"))
    by_sequence = {}
    for i, row in enumerate(dev["records"]):
        by_sequence.setdefault(row["sequence"], []).append(i)
    selected = []
    for indices in by_sequence.values():
        ordered = sorted(indices, key=lambda i: dev["records"][i]["frame"])
        n = min(len(ordered), 2)
        selected.extend(ordered[(2*j + 1)*len(ordered)//(2*n)] for j in range(n))
    return subset_manifest(dev, sorted(selected))
