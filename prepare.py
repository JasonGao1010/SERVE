"""STU data preparation, normal fitting populations and pooled validation metrics."""

import hashlib
import json
import os
from pathlib import Path
import time
import subprocess
import numpy as np
import torch
from dataclasses import dataclass, field
import math
import random
from vendor.stu.compute_point_level_ood import PointOODMetricsCalculator

LABELS = {
    0: "unlabeled",
    1: "inlier",
    2: "anomaly",
    10: "car",
    11: "bicycle",
    13: "bus",
    15: "motorcycle",
    16: "rail-vehicle",
    18: "truck",
    20: "other-vehicle",
    30: "person",
    31: "bicyclist",
    32: "motorcyclist",
    40: "road",
    44: "parking",
    48: "sidewalk",
    49: "other-ground",
    50: "building",
    51: "fence",
    52: "other-structure",
    60: "lane-marking",
    70: "vegetation",
    71: "trunk",
    72: "terrain",
    80: "pole",
    81: "traffic-sign",
    99: "other-object",
    252: "moving-car",
    253: "moving-bicyclist",
    254: "moving-person",
    255: "moving-motorcyclist",
    256: "moving-rail-vehicle",
    257: "moving-bus",
    258: "moving-truck",
    259: "moving-other-vehicle",
}

SOURCE_VERSION = "AJAE-V4-NS"

MANIFEST_VERSION = "AJAE-V4-F240-R1"

DATA_ROOT = Path(os.environ.get("STU_ROOT", Path.home() / "Data/STU")).expanduser().resolve()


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
            ("xyzi", xyzi.copy()),
            ("pose", pose.copy()),
            ("labels", None if packed is None else packed.copy()),
            ("actual", np.any(xyzi[:, :3] != 0, axis=1)),
            ("range_m", np.linalg.norm(xyzi[:, :3], axis=1)),
            ("semantic", semantic),
            ("instance", instance),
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
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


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
        actual = (
            hashlib.sha256(raw_scan).hexdigest(),
            None if label is None else hashlib.sha256(raw_label).hexdigest(),
        )
        if actual != tuple(expected):
            raise ValueError(f"STU observation changed after manifest creation: {scan}")
    result = Frame(
        int(scan.stem), xyzi, np.eye(4), packed, sequence_id=int(scan.parent.parent.name), partition=partition
    )
    if io_timing is not None:
        io_timing["seconds"] = read_seconds
    return result


def load_manifest(path, kind):
    value = json.loads(Path(path).read_text())
    expected = value.pop("sha256")
    if (
        identity(value) != expected
        or value["version"] not in (MANIFEST_VERSION, SOURCE_VERSION)
        or value["kind"] != kind
    ):
        raise ValueError(f"invalid {kind} manifest identity: {path}")
    value["sha256"] = expected
    return value


STU_NORMAL_SEMANTICS = {
    10: 0,
    252: 0,
    11: 1,
    15: 2,
    18: 3,
    258: 3,
    13: 4,
    16: 4,
    20: 4,
    256: 4,
    257: 4,
    259: 4,
    30: 5,
    254: 5,
    31: 6,
    253: 6,
    32: 7,
    255: 7,
    40: 8,
    60: 8,
    44: 9,
    48: 10,
    49: 11,
    50: 12,
    51: 13,
    70: 14,
    71: 15,
    72: 16,
    80: 17,
    81: 18,
}


def read_normal_record(record):
    if record["source"] != "normal_stu" or record["subset"] != "train":
        raise ValueError("Expected a normal STU training frame")
    buffers = {}
    for key in ("scan", "label"):
        content = data_path(record[key]).read_bytes()
        expected = [
            item[key + "_sha256"]
            for item in (record, *record.get("normal_fine", ()))
            if key + "_sha256" in item
        ]
        if expected:
            actual_sha256 = hashlib.sha256(content).hexdigest()
            if any(value != actual_sha256 for value in expected):
                raise ValueError("normal annotation source file changed: " + key)
        buffers[key] = content
    # Decode the exact verified bytes; do not reopen a potentially replaced file.
    raw = np.frombuffer(buffers["scan"], dtype="<f4").reshape(-1, 4)
    label = np.frombuffer(buffers["label"], dtype="<u4")
    if "native_slots" in record:
        if record["scene"] != "201" or len(raw) != record["slots"] or len(raw) != len(label):
            raise ValueError("Unexpected repeated-slot record")
        raw, label = raw[-record["native_slots"] :], label[-record["native_slots"] :]
    if not len(raw) or len(raw) != len(label) or not np.isfinite(raw).all():
        raise ValueError("normal scan and point labels do not correspond")
    unified_labels(label)
    pose = np.asarray(record["pose"], dtype=np.float64)
    rigid(pose)
    label = label.astype(np.int64) & 65535
    if np.any(label == 2):
        raise ValueError("anomaly label entered normal-only training/development")
    actual = np.any(raw[:, :3] != 0, axis=1)
    xyzi = raw[actual, :4].copy()
    label = label[actual]
    # Only annotated classes with a host mapping provide fine-class supervision.
    allowed = np.zeros((len(label), 19), dtype=bool)
    mapping = {k: (v,) for k, v in STU_NORMAL_SEMANTICS.items()}
    for key, values in mapping.items():
        allowed[np.ix_(label == key, values)] = True
    distance = np.linalg.norm(xyzi[:, :3], axis=1)
    allowed[(distance < 2.5) | (distance > 50)] = False
    result = dict(xyzi=xyzi, allowed=allowed, slots=np.flatnonzero(actual), slot_count=len(raw), pose=pose)
    # Binary STU inliers may support learning and calibration even with no host class
    # (e.g. other-object). Explicit anomalies were rejected before this mask.
    result["normal"] = (label != 0) & (distance >= 2.5) & (distance <= 50)
    return result


class Scans:
    """Read real STU evaluation scans without changing their original point slots."""

    def __init__(self):
        manifest = screen_population()
        self.manifest = manifest
        self.records = manifest["records"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        frame = read_scan(
            record["scan"],
            record["label"],
            partition=self.manifest["kind"],
            expected=(record["scan_sha256"], record["label_sha256"]),
        )
        targets = point_targets(frame)
        observed = (
            int(frame.actual.sum()),
            int((targets == 0).sum()),
            int((targets == 1).sum()),
            len(frame.xyzi),
        )
        expected = tuple(record[k] for k in ("points", "normal", "anomaly", "slots"))
        if observed != expected:
            raise ValueError(f"decoded counts differ from manifest: {observed} != {expected}")
        return dict(
            xyzi=frame.xyzi[frame.actual].copy(),
            slots=frame.return_slots,
            targets=targets[frame.actual].copy(),
            instance=frame.instance[frame.actual].copy(),
            slot_count=len(frame.xyzi),
            index=index,
        )


GRID_SIZE = 0.05


def voxelize(xyzi, *, rng=None, lattice_phase=0.0, origin_alignment=1):
    """Preserve every point identity while constructing the selected voxel input."""
    xyzi = np.asarray(xyzi)
    if xyzi.dtype != np.float32 or xyzi.ndim != 2 or xyzi.shape[1] != 4:
        raise ValueError("input must be float32[N,4]")
    if not len(xyzi) or not np.isfinite(xyzi).all() or np.any(~np.any(xyzi[:, :3] != 0, axis=1)):
        raise ValueError("voxelization requires finite real returns, with no empty ray slots")
    if not np.isfinite(lattice_phase) or not 0 <= lattice_phase < 1:
        raise ValueError("lattice phase must lie in [0, 1)")
    if (
        not isinstance(origin_alignment, (int, np.integer))
        or origin_alignment <= 0
        or origin_alignment & (origin_alignment - 1)
    ):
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
    return dict(
        xyzi=torch.from_numpy(xyzi),
        grid=torch.from_numpy(unique - shift),
        voxel_xyzi=torch.from_numpy(voxel_xyzi),
        inverse=torch.from_numpy(inverse),
        order=torch.from_numpy(order),
        pointer=torch.from_numpy(pointer),
        offset=torch.from_numpy(
            ((xyzi[:, :3].astype(np.float64) - (grid + 0.5 + lattice_phase) * GRID_SIZE) / GRID_SIZE).astype(
                np.float32
            )
        ),
    )


def to_device(sample, device):
    return {
        k: v.to(device, non_blocking=True)
        if isinstance(v, torch.Tensor)
        else to_device(v, device)
        if isinstance(v, dict)
        else v
        for k, v in sample.items()
    }


def screen_population():
    """The exact historically selected Dev-192 records, including original source indices."""
    manifest = load_manifest(VALIDATION, "val")
    if manifest["sha256"] != "d35b91ae3322e29f5657310ea1032a00ae465431918183955aa6d010591fe0cf":
        raise ValueError("Dev-192 identity changed")
    return manifest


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
        free = subprocess.check_output(
            [shell, "-NoProfile", "-Command", "(Get-Volume -DriveLetter E).SizeRemaining"], text=True
        )
        return {"SizeRemaining": min(local_free, int(free.strip()))}
    return {"SizeRemaining": local_free}


def disk_check(remaining_peak=0, destination="."):
    disk = host_disk(destination)
    if disk["SizeRemaining"] < 10_000_000_000 + remaining_peak:
        raise RuntimeError(
            f"Output volume remaining {disk['SizeRemaining']} bytes cannot cover "
            f"{remaining_peak} more bytes and the fixed 10 GB reserve"
        )
    return disk


ROOT = Path(__file__).resolve().parent
SEED = 206
THREADS = 4
VALIDATION = ROOT / "data/dev-192.json"
COVERAGE = ROOT / "data/normal.json.gz"
CAL_FRAMES = (np.arange(32) * 2 + 1) * 682 // 64
AP_TARGET = 70.0  # Official pooled AP, in percent; higher is better.


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normal_populations():
    """Return (source index, record) for fit/probe and the temporal 201 calibration sample."""
    import gzip

    with gzip.open(COVERAGE) as stream:
        rows = json.load(stream)
    if identity(rows) != "ca6848fa337ed07f458cea83298ba5826effac02034e4a67f0e2e7f2e495f36b":
        raise ValueError("Normal source records changed")
    fit, cal = (
        [r for r in rows if r["source"] == "normal_stu" and r["scene"] == seq] for seq in ("206", "201")
    )
    if (
        [r["frame"] for r in fit] != list(range(350))
        or [r["frame"] for r in cal] != list(range(682))
        or {r["scan_sha256"] for r in fit} & {r["scan_sha256"] for r in cal}
    ):
        raise ValueError("Normal population changed")
    return (
        [(i, r) for i, r in enumerate(fit) if i % 10 != 9],
        [(i, r) for i, r in enumerate(fit) if i % 10 == 9],
        [cal[i] for i in CAL_FRAMES],
    )


def normal_queries(frame_index, raw):
    """Select the fixed 4,096 binary inlier queries in observed-return order.

    raw["allowed"][rows] separately supplies any mapped fine-class targets.
    Keep unmapped rows in normal support losses, with no fine-class target.
    """
    eligible = np.flatnonzero(raw["normal"])
    return np.sort(np.random.default_rng([SEED, frame_index]).choice(eligible, 4096, replace=False))


@dataclass(frozen=True)
class SensorSpec:
    beam_count: int | None = None
    vertical_angles_deg: tuple[float, ...] | None = None
    vertical_fov_deg: tuple[float, float] | None = None
    ring_ids: np.ndarray | None = None


@dataclass(frozen=True)
class PointObservations:
    """Observed metric returns, original slot IDs and native, point-aligned host outputs."""

    xyz: np.ndarray
    ids: np.ndarray
    features: torch.Tensor
    logits: torch.Tensor
    vocabulary: tuple[str, ...]
    intensity: np.ndarray | None = None
    sensor: SensorSpec = field(default_factory=SensorSpec)

    def metric_returns(self):
        """Raw metric XYZ and remission for an independent physical encoder.

        XYZ, slot order and native outputs are unchanged. A missing remission
        channel is represented by zero and remains identifiable via intensity.
        """
        remission = self.intensity if self.intensity is not None else np.zeros(len(self.ids), np.float32)
        return np.column_stack((self.xyz, remission))

    def __post_init__(self):
        n = len(self.xyz)
        if (
            self.xyz.shape != (n, 3)
            or self.ids.shape != (n,)
            or len(np.unique(self.ids)) != n
            or self.features.ndim != 2
            or len(self.features) != n
            or self.logits.shape != (n, len(self.vocabulary))
            or (self.intensity is not None and self.intensity.shape != (n,))
            or (self.sensor.ring_ids is not None and self.sensor.ring_ids.shape != (n,))
        ):
            raise ValueError("Invalid point alignment, semantic vocabulary or sensor metadata")


def adapted_observations(provider, xyzi, ids, sensor=None):
    """Expose the deployed frozen host output through the common point interface."""
    feature, logits = provider(xyzi)
    vocabulary = tuple(
        LABELS[k] for k in (10, 11, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 70, 71, 72, 80, 81)
    )
    return PointObservations(
        xyzi[:, :3], ids, feature, logits, vocabulary, xyzi[:, 3], sensor or SensorSpec()
    )


def complementary_view(sample):
    # A half-turn around the sensor preserves range, height and point identity.
    # Revoxelize the rotated returns with the same native preprocessing.
    rotated = sample["xyzi"].detach().cpu().numpy().copy()
    rotated[:, :2] *= -1
    # A half-cell shift exposes a complementary grouping of the same returns.
    # Use it for the opposite heading in both teacher fitting and inference.
    view = voxelize(rotated, lattice_phase=0.5)
    # Average over the observed returns in each complementary voxel.
    # Keep the original per-return coordinates, inverse map, and query identities.
    pointer = view["pointer"].numpy()
    ordered = rotated[view["order"].numpy()].astype(np.float64)
    means = np.add.reduceat(ordered, pointer[:-1], axis=0) / np.diff(pointer)[:, None]
    view["voxel_xyzi"] = torch.from_numpy(means.astype(np.float32))
    return to_device(view, sample["xyzi"].device)


from torch import nn
from torch.nn import functional as F
from vendor.litept.model import LitePT


def mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.LayerNorm(hidden, eps=1e-5), nn.GELU(), nn.Linear(hidden, outputs)
    )


def semantic_ambiguity(energy):
    energy = energy.double()
    return -energy.mean(1) - 0.1 * torch.logsumexp(-energy / 0.1, dim=1)


HOST_SHA = "f895d4ccef45774b438e8fb60467eca8b19906bd42255463597a34bbc2d566b0"


class FrozenHost(nn.Module):
    """Adapted LitePT decoder and two-view native prototype head."""

    def __init__(self):
        super().__init__()
        self.backbone = LitePT(shuffle_orders=False, fp32_attention=True)
        self.detail = mlp(7, 32, 32)
        self.embedding = mlp(104, 96, 48)
        self.queries = nn.Parameter(torch.empty(19, 48))
        self.appearance_modes = nn.Parameter(torch.empty(19, 4, 48))
        path = ROOT / "assets/host.pt"
        if digest(path) != HOST_SHA:
            raise ValueError("Frozen semantic weights changed")
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        for module in self.backbone.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
        self.cuda().eval().requires_grad_(False)

    def backbone_features(self, sample):
        """Lift voxel features to every original return using the unchanged mapping."""
        point = self.backbone(
            dict(
                coord=sample["voxel_xyzi"][:, :3],
                feat=sample["voxel_xyzi"],
                grid_coord=sample["grid"],
                grid_size=GRID_SIZE,
                offset=torch.tensor([len(sample["grid"])], device=sample["xyzi"].device),
            )
        )
        return point.feat[sample["inverse"]]

    def appearance_features(self, sample, backbone_features):
        """Apply the trainable appearance head to this scan's aligned backbone features."""
        xyzi = sample["xyzi"]
        detail = self.detail(torch.cat((xyzi[:, :3] / 50, xyzi[:, 3:4], sample["offset"]), -1))
        return self.embedding(torch.cat((backbone_features, detail), -1))

    def features(self, sample):
        return self.appearance_features(sample, self.backbone_features(sample))

    def prototype_distances(self, features):
        """Mean squared feature distance to each of the original 19×4 centers."""
        centers = F.normalize(self.queries[:, None] + self.appearance_modes, dim=-1) * (48**0.5)
        centers = centers.flatten(0, 1)
        distance = (
            features.square().sum(-1, keepdim=True)
            + centers.square().sum(-1)[None]
            - 2 * features @ centers.T
        ).clamp_min(0) / 48
        return distance.reshape(-1, 19, 4)

    def feature_energy(self, features):
        costs = -self.prototype_distances(features) / 0.2
        return -(torch.logsumexp(costs, -1) - np.log(4.0))

    def forward(self, xyzi):
        sample = to_device(voxelize(xyzi), "cuda")
        # Native-view decoded features precede the host-specific detail embedding.
        feature = self.backbone_features(sample)
        energy = self.feature_energy(self.appearance_features(sample, feature))
        alternate = complementary_view(sample)
        second = self.feature_energy(self.features(alternate))
        use = semantic_ambiguity(second) < semantic_ambiguity(energy)
        return feature, -torch.where(use[:, None], second, energy)


def research_objective(metrics):
    """Fixed scalar objective. Architecture and supervision are separate mandatory gates."""
    ap = float(metrics["AP"])
    if not math.isfinite(ap) or not 0 <= ap <= 100:
        raise ValueError("Invalid pooled AP")
    return dict(name="AP", direction="maximize", value=ap, target=AP_TARGET,
                gap=max(0.0, AP_TARGET - ap), numerical_target_met=ap >= AP_TARGET)


def fpr_cutoff(scores, labels, denominator=100):
    normal = scores[labels == 0]
    pivot = len(normal) - len(normal) // denominator - 1
    normal.partition(pivot)
    return normal[pivot]


def sequence_ap(scores, labels, slices, weights):
    """Exact pooled AP for resampled sequences, grouping tied anomaly thresholds before accumulation."""
    thresholds = np.unique(scores[labels == 1])
    pos, total = [], []
    for group in slices:
        x, y = scores[group], labels[group]
        pos.append(np.bincount(np.searchsorted(thresholds, x[y == 1]), minlength=len(thresholds))[::-1])
        total.append((len(x) - np.searchsorted(np.sort(x), thresholds))[::-1])
    increments = weights @ np.asarray(pos, dtype=float)
    counts = weights @ np.asarray(total, dtype=float)
    precision = np.divide(increments.cumsum(axis=1), counts, out=np.zeros_like(counts), where=counts > 0)
    return 100 * (increments * precision).sum(axis=1) / increments.sum(axis=1)


def resampled_strict_recall(scores, labels, slices, weights):
    """Exact 0.01% ceiling in every sequence bootstrap draw, including cutoff ties."""
    normals = [scores[g][labels[g] == 0] for g in slices]
    positives = [np.sort(scores[g][labels[g] == 1]) for g in slices]
    sizes = np.asarray([len(v) for v in normals])
    budgets = (weights @ sizes).astype(np.int64) // 10000
    # A represented sequence can contribute at most the whole draw's budget.
    # Retaining that many top returns plus the pivot covers every feasible cutoff.
    tails = []
    for values in normals:
        take = min(len(values), int(budgets.max()) + 1)
        tails.append(np.sort(np.partition(values, len(values) - take)[-take:]))
    thresholds = np.unique(np.concatenate(tails))
    counts = np.stack([len(v) - np.searchsorted(v, thresholds, side="right") for v in tails])
    lo = np.zeros(len(weights), dtype=np.int64)
    hi = np.full_like(lo, len(thresholds) - 1)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        alarms = (counts[:, mid].T * weights).sum(1)
        hi = np.where(alarms <= budgets, mid, hi)
        lo = np.where(alarms > budgets, mid + 1, lo)
    detected = np.stack([len(v) - np.searchsorted(v, thresholds[lo], side="right") for v in positives])
    return 100 * (detected.T * weights).sum(1) / (weights @ np.asarray([len(v) for v in positives]))


def check_inference_path(scan):
    """Protect labeled development boundaries when the CLI is given an STU scan."""
    scan = scan.resolve()
    if not scan.is_relative_to(DATA_ROOT):
        return
    relative = str(scan.relative_to(DATA_ROOT))
    if relative.startswith("val/"):
        allowed = {r["scan"] for r in screen_population()["records"]}
    elif relative.startswith("train/"):
        fit, probe, cal = normal_populations()
        allowed = {r["scan"] for _, r in fit + probe} | {r["scan"] for r in cal}
    else:
        allowed = set()
    if relative not in allowed:
        raise ValueError("Scan falls outside the permitted STU populations")


def configure_runtime():
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=THREADS)
    seed_all(SEED)
    torch.set_num_threads(THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def evaluate(model, checkpoint, output, parent=None):
    """Score real scans, retaining original return order for every paired comparison."""
    import resource
    from threadpoolctl import threadpool_limits

    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    model.eval()
    host = FrozenHost()
    scans = Scans()
    samples = sum(r["normal"] + r["anomaly"] for r in scans.records)
    disk_check(samples * 4 + 2_000_000, output)
    output.mkdir(parents=True, exist_ok=False)
    scores = np.lib.format.open_memmap(output / "scores.npy", mode="w+", dtype="<f4", shape=(samples,))
    labels = np.empty(samples, np.int8)
    instances = np.empty(samples, np.int32)
    native_class = np.empty(samples, np.int32)
    prior = None
    parent_signatures = None
    vocabulary = None
    if parent:
        parent_report = json.loads((parent / "result.json").read_text())
        if (
            parent_report["population"] != scans.manifest["sha256"]
            or parent_report["host"] != HOST_SHA
            or digest(parent / "scores.npy") != parent_report["score_sha256"]
        ):
            raise ValueError("Paired parent scores or population changed")
        prior = np.load(parent / "scores.npy", mmap_mode="r")
        if prior.shape != scores.shape:
            raise ValueError("Invalid parent score count")
        parent_signatures = json.loads((parent / "point-signatures.json").read_text())
        if len(parent_signatures) != len(scans):
            raise ValueError("Incomplete parent point signatures")

    def predict(raw):
        obs = adapted_observations(host, raw["xyzi"], raw["slots"])
        # Capture native outputs before invoking the candidate, including against in-place edits.
        native_logits = obs.logits.clone()
        native_semantic = native_logits.argmax(1)
        native_slots = obs.ids.copy()
        nonlocal vocabulary
        if vocabulary is None:
            vocabulary = obs.vocabulary
        elif vocabulary != obs.vocabulary:
            raise ValueError("Native vocabulary changed")
        result = model.predict(obs)
        if (
            not np.array_equal(result["slots"], native_slots)
            or not np.array_equal(obs.ids, native_slots)
            or not torch.equal(result["logits"], native_logits)
            or not torch.equal(obs.logits, native_logits)
            or not torch.equal(result["semantic"], native_semantic)
        ):
            raise ValueError("Prediction changed native semantics or return order")
        values = result["score"].cpu().numpy()
        if values.shape != raw["slots"].shape or not np.isfinite(values).all():
            raise ValueError("Invalid anomaly scores")
        return values, result

    calibration = []
    for record in normal_populations()[2]:
        raw = read_normal_record(record)
        calibration.append(predict(raw)[0][raw["normal"]])
    halves = [np.concatenate(calibration[j::2]) for j in (0, 1)]
    normal = np.concatenate(halves)
    threshold = np.quantile(normal, 0.99, method="higher")
    cal = dict(
        points=len(normal),
        sampled_q99=float(threshold),
        sampled_fpr=float((normal > threshold).mean()),
        opposite_fpr=[
            float((halves[1 - j] > np.quantile(block, 0.99, method="higher")).mean())
            for j, block in enumerate(halves)
        ],
    )
    calibration_seconds = time.perf_counter() - start
    offsets = [0]
    signatures = []
    prediction_seconds = 0.0
    for i, raw in enumerate(scans):
        before = time.perf_counter()
        value, result = predict(raw)
        prediction_seconds += time.perf_counter() - before
        signatures.append(
            [
                hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
                for x in (
                    value,
                    result["logits"].cpu().numpy(),
                    raw["slots"],
                    result["semantic"].cpu().numpy(),
                )
            ]
        )
        if parent_signatures is not None and signatures[-1][1:] != parent_signatures[i][1:]:
            raise ValueError("Native outputs or slot signatures differ from paired parent")
        keep = raw["targets"] >= 0
        offsets.append(offsets[-1] + int(keep.sum()))
        sl = slice(offsets[-2], offsets[-1])
        scores[sl], labels[sl] = value[keep], raw["targets"][keep]
        native_class[sl] = result["semantic"].cpu().numpy()[keep]
        ids = raw["instance"][keep].astype(np.int32)
        instances[sl] = np.where(ids > 0, (i + 1) * 65536 + ids, 0)
        if (i + 1) % 32 == 0:
            print(f"Dev-192 {i + 1}/192", flush=True)
    if offsets[-1] != samples or samples != 18_904_679 or labels.sum() != 8450:
        raise ValueError("Eligible population changed")
    scores.flush()
    pos = labels == 1
    cal.update(
        dev_alarms=int(((scores > threshold) & ~pos).sum()), dev_hits=int(((scores > threshold) & pos).sum())
    )
    evaluator = PointOODMetricsCalculator()
    evaluator.all_scores, evaluator.all_labels = [scores], [labels]
    metrics = {k: float(v) for k, v in evaluator.compute_metrics().items()}
    ceilings = {}
    class_counts = {}
    for denom in (10000, 1000, 100):
        cutoff = fpr_cutoff(scores, labels, denom)
        alarm = scores > cutoff
        hit = np.unique(instances[alarm & pos & (instances != 0)])
        counts = dict(
            threshold=float(cutoff),
            ties=int(((scores == cutoff) & ~pos).sum()),
            alarms=int((alarm & ~pos).sum()),
            detected=int((alarm & pos).sum()),
            instances=len(hit),
        )
        if prior is not None:
            other = prior > fpr_cutoff(prior, labels, denom)
            old = np.unique(instances[other & pos & (instances != 0)])
            counts.update(
                gained=int((alarm & ~other & pos).sum()),
                lost=int((other & ~alarm & pos).sum()),
                gained_instances=np.setdiff1d(hit, old).tolist(),
                lost_instances=np.setdiff1d(old, hit).tolist(),
            )
        ceilings[str(denom)] = counts
        # Diagnostic only: native predicted classes, never inferred fine ground truth.
        k = len(vocabulary)
        class_counts[str(denom)] = dict(
            false_alarms=np.bincount(native_class[alarm & ~pos], minlength=k).tolist(),
            detected=np.bincount(native_class[alarm & pos], minlength=k).tolist(),
        )
    groups = np.flatnonzero(np.r_[True, np.diff([r["sequence"] for r in scans.records]) != 0, True])
    slices = [slice(offsets[a], offsets[b]) for a, b in zip(groups, groups[1:])]
    n = len(slices)
    weights = np.vstack(
        [np.ones(n, dtype=int), np.random.default_rng(206).multinomial(n, np.full(n, 1 / n), size=1000)]
    )
    paired = {}
    with threadpool_limits(limits=THREADS):
        for name, metric in [("ap", sequence_ap), ("strict_recall", resampled_strict_recall)]:
            current = metric(scores, labels, slices, weights)
            expected = metrics["AP"] if name == "ap" else 100 * ceilings["10000"]["detected"] / pos.sum()
            if abs(current[0] - expected) > 1e-9:
                raise ValueError("Bootstrap point estimate differs from pooled metric")
            if prior is not None:
                delta = current - metric(prior, labels, slices, weights)
                paired[name] = dict(
                    difference=float(delta[0]), interval=np.quantile(delta[1:], [0.025, 0.5, 0.975]).tolist()
                )
    report = dict(
        population=scans.manifest["sha256"],
        frames=len(scans),
        eligible=samples,
        positives=int(pos.sum()),
        checkpoint=digest(checkpoint),
        host=HOST_SHA,
        metrics=metrics,
        objective=research_objective(metrics),
        native_class_diagnostics=dict(
            vocabulary=list(vocabulary),
            normal=np.bincount(native_class[~pos], minlength=len(vocabulary)).tolist(),
            anomaly=np.bincount(native_class[pos], minlength=len(vocabulary)).tolist(),
            ceilings=class_counts,
        ),
        ceilings=ceilings,
        calibration=cal,
        paired=paired,
        parent_checkpoint=parent_report["checkpoint"] if parent else None,
        score_sha256=digest(output / "scores.npy"),
        parameters=sum(v.numel() for v in model.parameters()),
        calibration_seconds=calibration_seconds,
        dev_prediction_seconds=prediction_seconds,
        wall_seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write_json(output / "point-signatures.json", signatures)
    write_json(output / "result.json", report)
    print(json.dumps(metrics))
    print(json.dumps(report["objective"]))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    benchmark = commands.add_parser("evaluate", help="Fixed full Dev-192 research objective")
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--checkpoint", type=Path, required=True)
    benchmark.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime()
    if args.command == "evaluate":
        from train import load_model

        evaluate(load_model(args.checkpoint), args.checkpoint, args.output, args.parent)
    else:
        fit, probe, cal = normal_populations()
        scans = Scans()
        host = FrozenHost()
        print(
            f"Frozen host verified. Normal fit/probe: {len(fit)}/{len(probe)}. Calibration: {len(cal)}. Dev: {len(scans)}."
        )
        print(f"Research objective: maximize official pooled AP; target >= {AP_TARGET:.1f}%.")
