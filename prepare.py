"""Fixed scan preparation, frozen semantic host and STU evaluation for ATG-Transformer."""

import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from numba import njit
from torch import nn
from torch.nn import functional as F
from vendor.litept.model import LitePT
from vendor.stu.compute_point_level_ood import PointOODMetricsCalculator

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "assets/runs"
DATA = RUNS / "data"
STU = Path(os.environ.get("STU_ROOT", Path.home() / "Data/STU")).expanduser()
CUDAL = Path(
    os.environ.get("CUDAL_ROOT", Path.home() / "Data/Panoptic-CUDAL")
).expanduser()
SOURCES = (30, 31, 32, 36, 40, 41)
TRAIN = (206, *SOURCES)
THREADS = 4
SEED = 0
CLASSES = 19
# Native file lengths and checksums only. No validation labels or eligibility here.
STU_RECORDS = {
    (s, f): (n, x, y)
    for s, f, n, x, y in json.loads(
        gzip.decompress((ROOT / "assets/stu.json.gz").read_bytes())
    )
}
VALIDATION = sorted(key for key in STU_RECORDS if key[0] not in (201, 206))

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
MAPPING = np.full(65536, -1, dtype=np.int8)
for code, target in STU_NORMAL_SEMANTICS.items():
    MAPPING[code] = target


def unified_labels(packed):
    """STU stores raw semantics in the low 16 bits; raw 1 is a valid inlier."""
    raw = np.asarray(packed) & 65535
    unknown = np.setdiff1d(np.unique(raw), list(LABELS))
    if len(unknown):
        raise ValueError(f"unrecognized raw STU semantic labels: {unknown.tolist()}")
    return np.where(raw == 0, 0, np.where(raw == 2, 2, 1)).astype(np.uint8)


def write_json(path, value, *, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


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
            [
                shell,
                "-NoProfile",
                "-Command",
                "(Get-Volume -DriveLetter E).SizeRemaining",
            ],
            text=True,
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


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure_runtime():
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=THREADS)
    seed_all(SEED)
    torch.set_num_threads(THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# Frozen semantic input -------------------------------------------------------
GRID_SIZE = 0.05


def voxelize(xyzi, *, rng=None, lattice_phase=0.0, origin_alignment=1):
    """Preserve every point identity while constructing the selected voxel input."""
    xyzi = np.asarray(xyzi)
    if xyzi.dtype != np.float32 or xyzi.ndim != 2 or xyzi.shape[1] != 4:
        raise ValueError("input must be float32[N,4]")
    if (
        not len(xyzi)
        or not np.isfinite(xyzi).all()
        or np.any(~np.any(xyzi[:, :3] != 0, axis=1))
    ):
        raise ValueError(
            "voxelization requires finite real returns, with no empty ray slots"
        )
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
    grid = np.floor(xyzi[:, :3].astype(np.float64) / GRID_SIZE - lattice_phase).astype(
        np.int64
    )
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
            (
                (
                    xyzi[:, :3].astype(np.float64)
                    - (grid + 0.5 + lattice_phase) * GRID_SIZE
                )
                / GRID_SIZE
            ).astype(np.float32)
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


def mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.LayerNorm(hidden, eps=1e-5),
        nn.GELU(),
        nn.Linear(hidden, outputs),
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
                offset=torch.tensor(
                    [len(sample["grid"])], device=sample["xyzi"].device
                ),
            )
        )
        return point.feat[sample["inverse"]]

    def appearance_features(self, sample, backbone_features):
        """Apply the trainable appearance head to this scan's aligned backbone features."""
        xyzi = sample["xyzi"]
        detail = self.detail(
            torch.cat((xyzi[:, :3] / 50, xyzi[:, 3:4], sample["offset"]), -1)
        )
        return self.embedding(torch.cat((backbone_features, detail), -1))

    def features(self, sample):
        return self.appearance_features(sample, self.backbone_features(sample))

    def prototype_distances(self, features):
        """Mean squared feature distance to each of the original 19×4 centers."""
        centers = F.normalize(self.queries[:, None] + self.appearance_modes, dim=-1) * (
            48**0.5
        )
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


# Data identities and supervision -------------------------------------------


def frames(sequence):
    if sequence in (201, 206):
        return sorted(f for s, f in STU_RECORDS if s == sequence)
    if sequence not in (*SOURCES, 34):
        raise ValueError("Unrecognized scan sequence")
    return range(2188 if sequence == 41 else 2500)


def fold(sequence, frame):
    if sequence not in TRAIN:
        raise ValueError("Holdout sequences cannot enter training")
    return int(frame >= 224) if sequence == 206 else int(sequence in (31, 32, 41))


def read_bytes(sequence, frame, labels=False):
    stu = (sequence, frame) in STU_RECORDS
    parent = STU / ("train" if sequence in (201, 206) else "val") if stu else CUDAL
    name = f"labels/{frame:06}.label" if labels else f"velodyne/{frame:06}.bin"
    path = parent / str(sequence) / name
    data = path.read_bytes()
    if stu:
        size, scan_hash, label_hash = STU_RECORDS[sequence, frame]
        if len(data) != size * (4 if labels else 16) or hashlib.sha256(
            data
        ).hexdigest() != (label_hash if labels else scan_hash):
            raise ValueError(f"STU native record changed: {path}")
    return data


def decode(x):
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid XYZI scan")
    return np.flatnonzero(np.any(x[:, :3] != 0, axis=1))


def in_range(x):
    r = np.linalg.norm(x[:, :3], axis=1)
    return (r >= 2.5) & (r <= 50)


def normal_scan(sequence, frame):
    """Resolve exports before supervision. Host and angular context see every return."""
    if sequence not in (*TRAIN, 201, 34) or frame not in frames(sequence):
        raise ValueError("Invalid normal scan")
    raw = read_bytes(sequence, frame)
    annotation = read_bytes(sequence, frame, True)
    x = np.frombuffer(raw, "<f4").reshape(-1, 4)
    y = np.frombuffer(annotation, "<u4")
    if len(x) != len(y):
        raise ValueError("Scan and target lengths differ")
    start = 0
    if sequence in (201, 206):
        start = len(x) - 131072
        if (
            start < 0
            or (sequence == 206 and start)
            or np.any(unified_labels(y[start:]) == 2)
        ):
            raise ValueError("Invalid normal STU export")
    else:
        half = len(x) // 2
        if len(x) % 2 == 0 and np.array_equal(x[:half, :3], x[half:, :3]):
            a, b = x[:half, 3] * 4000, x[half:, 3] * 3500
            if not (
                np.array_equal(y[:half], y[half:])
                and np.allclose(a, a.round(), rtol=0, atol=0.001)
                and np.allclose(b, a.round(), rtol=0, atol=0.001)
            ):
                raise ValueError("Conflicting CUDAL duplicate")
            start = half
    slots = decode(x[start:]) + start
    xyzi = x[slots]
    packed = y[slots]
    labels = MAPPING[packed & 65535]
    labels[~in_range(xyzi)] = -1
    # The released CUDAL training set has no residual in-range equal XYZ.
    # Check this before admitting observations, including at transfer time.
    if sequence not in (201, 206):
        idx = np.flatnonzero(in_range(xyzi))
        order = idx[np.argsort(xyzi[idx, 0])]
        tie = xyzi[order[1:], 0] == xyzi[order[:-1], 0]
        if tie.any():
            rows = order[np.r_[tie, False] | np.r_[False, tie]]
            _, inverse, counts = np.unique(
                xyzi[rows, :3], axis=0, return_counts=True, return_inverse=True
            )
            labels[rows[counts[inverse.ravel()] > 1]] = -1
    source = hashlib.sha256(x[start:]).hexdigest()
    return (
        xyzi,
        slots,
        labels,
        packed >> 16,
        source,
        hashlib.sha256(annotation).hexdigest(),
        start,
    )


def pair_keys(c, instance):
    return c.astype(np.int64) * 65536 + instance


def held_out_pairs():
    """Crossing STU instance pairs stay in enrollment only. Build from full scans."""

    def inventory(frame):
        _, _, c, instance, *_ = normal_scan(206, frame)
        use = (c >= 0) & (instance > 0)
        return np.unique(pair_keys(c[use], instance[use])), np.unique(c[c >= 0])

    keys, groups = [set(), set()], [set(), set()]
    with ThreadPoolExecutor(4) as pool:
        for frame, (pairs, cls) in enumerate(pool.map(inventory, frames(206))):
            d = fold(206, frame)
            keys[d].update(pairs)
            groups[d].update(cls)
    crossed = sorted(keys[0] & keys[1])
    # The source release has no motorcycle or motorcyclist points in either fold.
    # Verify support against the complete inventory after preparation.
    if (
        len(crossed) != 21
        or groups[0] - groups[1] != {2, 7}
        or groups[1] - groups[0] != {4}
    ):
        raise ValueError(
            f"Unexpected target support: {len(crossed)} crossings, {groups}"
        )
    return np.asarray(crossed)


# Ray measurements -----------------------------------------------------------
PITCH = 2 * np.pi / 1024
OFFSETS = np.asarray(
    [
        (w * i, w * j, w)
        for w in (1, 3, 9)
        for j in (-1, 0, 1)
        for i in (-1, 0, 1)
        if i or j
    ]
)


@njit(nogil=True)
def ray_neighbors(angles, ids):
    """Cell index in pitch units. Search half-open squares and break ties by file order."""
    heads = np.full((513, 1024), -1, np.int32)
    link = np.empty(len(angles), np.int32)
    for j in range(len(angles)):
        col = math.floor(angles[j, 0]) % 1024
        row = math.floor(angles[j, 1]) + 256
        link[j] = heads[row, col]
        heads[row, col] = j
    result = np.full((len(ids), 24), -1, np.int32)
    for k, i in enumerate(ids):
        for t in range(24):
            x = angles[i, 0] + OFFSETS[t, 0]
            y = angles[i, 1] + OFFSETS[t, 1]
            h = 0.5 * OFFSETS[t, 2]
            best = np.inf
            winner = -1
            # On wide cells a winner strictly inside the unit disk rules out
            # every bin beyond the first search. Otherwise inspect all bins.
            for step in range(2 if h > 1 else 1):
                r = 1.0 if h > 1 and step == 0 else h
                for by in range(
                    max(-256, math.floor(y - r)), min(257, math.floor(y + r) + 1)
                ):
                    for bx in range(math.floor(x - r), math.floor(x + r) + 1):
                        j = heads[by + 256, bx % 1024]
                        while j >= 0:
                            dx = angles[j, 0] - x
                            if dx < -512:
                                dx += 1024
                            if dx >= 512:
                                dx -= 1024
                            dy = angles[j, 1] - y
                            if -h <= dx < h and -h <= dy < h:
                                cost = dx * dx + dy * dy
                                if cost < best or (cost == best and j < winner):
                                    best, winner = cost, j
                            j = link[j]
                if best < 1:
                    break
            result[k, t] = winner
    return result


def angular_index(x, ids):
    xyz = x[:, :3].astype(np.float64)
    angles = (
        np.column_stack(
            (
                np.arctan2(xyz[:, 1], xyz[:, 0]),
                np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])),
            )
        )
        / PITCH
    )
    return angles, ray_neighbors(angles, ids)


def measurements(x, ids, angles, neighbors, domain, *, context=True):
    """Return A/G on exactly the same rays. H excludes both inner responses."""
    xyz = x[:, :3].astype(np.float64)
    intensity = x[:, 3].astype(np.float64)
    r = np.linalg.norm(xyz, axis=1)
    unit = xyz / r[:, None]
    visible = neighbors >= 0
    j = np.maximum(neighbors, 0)
    i = ids[:, None]
    gap = r[i] * np.linalg.norm(unit[j] - unit[i], axis=2)
    slope = np.where(visible, (r[j] - r[i]) / np.maximum(gap, 1e-9), 0.0)
    inner = j[:, :16]
    contrast = (intensity[inner] - intensity[i]) / (
        np.abs(intensity[inner]) + np.abs(intensity[i]) + 1e-8
    )
    patch = np.stack((np.where(visible[:, :16], contrast, 0.0), slope[:, :16]), 1)
    state = np.where(visible[:, 16:], np.abs(slope[:, 16:]) >= 2, 2).astype(np.uint8)
    data = dict(patch=patch, mask=visible[:, :16], state=state, radius=r[ids])
    if context:
        delta = angles[j] - angles[i]
        delta[:, :, 0] = (delta[:, :, 0] + 512) % 1024 - 512
        delta *= PITCH
        grid = xyz[ids] / GRID_SIZE
        offset = grid - np.floor(grid) - 0.5
        rays = np.concatenate(
            (visible[:, :16, None], delta[:, :16] * visible[:, :16, None]), 2
        )
        data["h"] = np.column_stack(
            (
                r[ids],
                unit[ids],
                offset,
                np.full(len(i), domain),
                rays.reshape(len(i), 48),
            )
        )
        outer = j[:, 16:]
        data["outer"] = (
            np.concatenate(
                (xyz[outer] - xyz[i], delta[:, 16:], intensity[outer, None]), 2
            )
            * visible[:, 16:, None]
        )
    return data


def sample_frame(sequence, frame, crossed):
    x, slots, c, instance, source, label, start = normal_scan(sequence, frame)
    domain = int(sequence != 206)
    d = fold(sequence, frame)
    cap = 128 if domain else 512
    draws = []
    counts = np.bincount(c[c >= 0], minlength=CLASSES)
    for group in np.flatnonzero(counts):
        members = np.flatnonzero(c == group)
        rng = np.random.default_rng([SEED, domain, sequence, frame, group])
        draws.append(rng.choice(members, size=min(len(members), cap), replace=False))
    ids = np.sort(np.concatenate(draws))
    query = c >= 0
    if not domain:
        query &= ~np.isin(pair_keys(c, instance), crossed)
        query &= (c != 2) & (c != 7)
    weights = counts[c[ids]] / np.minimum(counts[c[ids]], cap)
    angles, neighbors = angular_index(x, ids)
    data = measurements(x, ids, angles, neighbors, domain)
    data.update(
        frame=np.full(len(ids), frame, np.int32),
        slot=slots[ids].astype(np.int32),
        group=c[ids],
        weight=weights,
        query=query[ids],
    )
    stats = dict(
        sequence=sequence,
        frame=frame,
        fold=d,
        source=source,
        labels=label,
        offset=start,
        mapped=counts.tolist(),
        eligible=int(query.sum()),
        rows=len(ids),
    )
    return x, ids, data, stats


@torch.inference_mode()
def center_features(host, x, ids):
    feature, score = host(x)
    index = torch.as_tensor(ids, device=feature.device)
    center = torch.cat((score[index], feature[index]), 1).cpu().numpy()
    if center.shape != (len(ids), 91) or not np.isfinite(center).all():
        raise ValueError("Invalid frozen host output")
    return np.column_stack((center, x[ids, 3]))


def shards():
    for sequence in TRAIN:
        indices = frames(sequence)
        for offset in range(0, len(indices), 32):
            yield (
                sequence,
                indices[offset : offset + 32],
                DATA / f"{sequence}-{offset:04d}.npz",
            )


def verify_inventory(records):
    by_fold = np.zeros((2, 2, CLASSES), np.int64)
    rows = np.zeros(2, np.int64)
    seen = set()
    for r in records:
        s, f = r["sequence"], r["frame"]
        domain = int(s != 206)
        by_fold[domain, fold(s, f)] += r["mapped"]
        rows[domain] += r["rows"]
        if r["source"] in seen:
            raise ValueError("Repeated training scan")
        seen.add(r["source"])
    if (
        len(seen) != 15137
        or rows.tolist() != [2303261, 18531234]
        or by_fold.sum(2).tolist() != [[26614956, 26426474], [615782880, 614911882]]
        or sum(r["eligible"] for r in records if r["sequence"] == 206) != 52174203
        or sum(bool(r["offset"]) for r in records) != 26
    ):
        raise ValueError(
            "Training population disagrees with the full release inventory"
        )
    for d in (0, 1):
        missing = (by_fold[:, d].sum(0) > 0) & (by_fold[:, 1 - d].sum(0) == 0)
        if set(np.flatnonzero(missing)) != ({2, 7} if d == 0 else set()):
            raise ValueError("Incorrect opposite-fold class support")
    return rows.tolist()


def extraction_version():
    code = Path(__file__).read_bytes().partition(b"\n# STU evaluation")[0]
    return hashlib.sha256(code).hexdigest()


def prepare():
    """Materialize only sampled rows. Resume completed shards from unchanged native scans."""
    configure_runtime()
    host = FrozenHost()
    crossed = held_out_pairs()
    DATA.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    records = []
    # Keys cover extraction only, separate from subsequent changes to the model.
    version = extraction_version()
    with ThreadPoolExecutor(3) as pool:
        for index, (sequence, indices, path) in enumerate(shards()):
            if index % 16 == 0:
                free = disk_check(
                    (20834495 - sum(r["rows"] for r in records)) * 2048 + 512_000_000
                )
                print("Free GB", free["SizeRemaining"] / 1e9, flush=True)
            if path.exists():
                with np.load(path) as cached:
                    info = json.loads(str(cached["metadata"]))
                if info["version"] != version:
                    raise ValueError(
                        f"Extraction changed. Use a fresh data directory: {path}"
                    )
                sources = pool.map(lambda f: normal_scan(sequence, f)[4:6], indices)
                expected = [(r["source"], r["labels"]) for r in info["records"]]
                if expected != list(sources):
                    raise ValueError(f"Input changed since extraction: {path}")
                records.extend(info["records"])
                continue
            batch, stats = [], []
            for x, ids, data, row in pool.map(
                lambda f: sample_frame(sequence, f, crossed), indices
            ):
                data["center"] = center_features(host, x, ids)
                batch.append(data)
                stats.append(row)
            metadata = json.dumps(dict(version=version, records=stats))
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as output:
                np.savez(
                    output,
                    metadata=metadata,
                    **{
                        name: np.concatenate([item[name] for item in batch])
                        for name in batch[0]
                    },
                )
            temp.replace(path)
            records.extend(stats)
            elapsed = time.monotonic() - start
            print(
                f"{path.stem} {len(records)}/15137 scans, {elapsed:.1f}s, "
                f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
    rows = verify_inventory(records)
    print(f"Prepared {rows} sampled centers", flush=True)


# STU evaluation -------------------------------------------------------------


# Fixed exposure and selection schedule shared across candidate models.
UPDATES = (0, 1024, 4096, 8192)
MIN_INITIAL_AP = 20.0


def rank_check(scores, labels):
    """Recompute pooled AP and AUROC by independent inclusive ranks at positive scores."""
    pos = np.sort(scores[labels == 1])
    neg = np.sort(scores[labels == 0])
    tp = len(pos) - np.searchsorted(pos, pos, side="left")
    fp = len(neg) - np.searchsorted(neg, pos, side="left")
    below = len(neg) - fp
    ties = np.searchsorted(neg, pos, side="right") - below
    return dict(
        AP=float(100 * np.mean(tp / (tp + fp))),
        AUROC=float(100 * np.mean(below + ties / 2) / len(neg)),
    )


def validation_keys(pilot):
    if not pilot:
        return VALIDATION
    drives = {}
    for key in VALIDATION:
        drives.setdefault(key[0], []).append(key)
    return [frames[len(frames) // 2] for frames in drives.values()]


def evaluate(directory, *, pilot=False):
    """Apply the unchanged STU calculator after all scans have been scored."""
    directory = Path(directory)
    predictions = np.load(directory / "scores.npy", mmap_mode="r")
    if predictions.dtype != np.float32 or predictions.ndim != 1:
        raise ValueError("Expected float32 scores in native slot order")
    calculator = PointOODMetricsCalculator()
    offset = 0
    for sequence, frame in validation_keys(pilot):
        x = np.frombuffer(read_bytes(sequence, frame), "<f4").reshape(-1, 4)
        y = np.frombuffer(read_bytes(sequence, frame, True), "<u4")
        scores = predictions[offset : offset + len(x)]
        if len(scores) != len(x) or not np.isfinite(scores).all():
            raise ValueError("Invalid predictions")
        target = unified_labels(y)
        calculator.update(x[:, :3], scores, target)
        offset += len(x)
    if offset != len(predictions):
        raise ValueError("Extra scores after final scan")
    scans = len(calculator.all_scores)
    scores = np.concatenate(calculator.all_scores)
    labels = np.concatenate(calculator.all_labels).astype(np.int8)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not pilot and (scans, negatives, positives) != (1960, 193792470, 87499):
        raise ValueError("The scored population changed")
    calculator.all_scores, calculator.all_labels = [scores], [labels]
    result = {k: float(v) for k, v in calculator.compute_metrics().items()}
    check = rank_check(scores, labels)
    if any(abs(result[k] - v) > 1e-9 for k, v in check.items()):
        raise ArithmeticError("Independent ranking check disagrees")
    result.update(
        pilot=pilot, scans=scans, normal=negatives, anomaly=positives, independent=check
    )
    write_json(directory / "metrics.json", result)
    return result


@torch.inference_mode()
def score_validation(predict, directory, checkpoint, *, pilot=False):
    """Blind inference in native file order. No label or eligibility lookup."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    keys = validation_keys(pilot)
    total = sum(STU_RECORDS[key][0] for key in keys)
    disk_check(4 * total + 100_000_000)
    final = directory / "scores.npy"
    temp = directory / "scores.partial.npy"
    state = directory / "prediction.json"
    model = dict(
        pilot=pilot,
        checkpoint=digest(checkpoint),
        program=digest(ROOT / "train.py"),
        environment=digest(__file__),
    )
    saved = json.loads(state.read_text()) if state.exists() else {}
    if saved and saved["model"] != model:
        raise ValueError("Use a separate output directory for a different scoring path")
    start = saved.get("scans", 0)
    if final.exists():
        if start != len(keys):
            raise ValueError("Unidentified score file")
        return
    scores = np.lib.format.open_memmap(
        temp, mode="r+" if start else "w+", dtype=np.float32, shape=(total,)
    )
    offset = sum(STU_RECORDS[key][0] for key in keys[:start])
    begin = time.monotonic()
    for index in range(start, len(keys)):
        key = keys[index]
        x = np.frombuffer(read_bytes(*key), "<f4").reshape(-1, 4)
        values = predict(x)
        if (
            values.shape != (len(x),)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid native score vector at {key}")
        scores[offset : offset + len(x)] = values
        offset += len(x)
        n = index + 1
        if n % 25 == 0 or n == len(keys):
            scores.flush()
            write_json(state, dict(model=model, scans=n))
            if n % 250 == 0:
                disk_check(4 * (total - offset))
            print(
                f"Scored {n}/{len(keys)} files in {time.monotonic() - begin:.1f}s, "
                f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
    del scores
    temp.replace(final)


if __name__ == "__main__":
    prepare()
