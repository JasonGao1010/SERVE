"""Panoptic-CUDAL normal evidence, using only the released training scenes.

The release README lists six training sequences, including 32. The paper
(arXiv:2503.16378, section III) specifies the SemanticKITTI taxonomy. In
particular 1 is ignored outlier, not STU's confirmed binary inlier.
"""

import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import prepare as p

TRAIN = (30, 31, 32, 36, 40, 41)
ROOT = Path(
    os.environ.get("CUDAL_ROOT", Path.home() / "Data/Panoptic-CUDAL")
).expanduser()
# The mapped STU fine labels agree with SemanticKITTI. Neither miscellaneous
# objects (99), other structures (52), void nor outliers enter the host.
MAPPING = np.full(65536, -1, dtype=np.int16)
for code, target in p.STU_NORMAL_SEMANTICS.items():
    MAPPING[code] = target
CLASSES = int(MAPPING.max()) + 1


def _poses(sequence):
    if sequence not in TRAIN:
        raise ValueError("Expected a Panoptic-CUDAL training sequence")
    directory = ROOT / str(sequence)
    # The released Tr is identity, so poses map raw LiDAR XYZ to world XYZ.
    (transform,) = [
        line.split()[1:]
        for line in (directory / "calib.txt").read_text().splitlines()
        if line.startswith("Tr:")
    ]
    if not np.array_equal(np.array(transform, float).reshape(3, 4), np.eye(4)[:3]):
        raise ValueError("Unexpected CUDAL sensor transform")
    values = np.loadtxt(directory / "poses.txt", ndmin=2)
    if values.shape != (2188 if sequence == 41 else 2500, 12):
        raise ValueError("Incomplete CUDAL poses")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def records():
    result = []
    for sequence in TRAIN:
        poses = _poses(sequence)
        for pose in poses:
            p.rigid(pose)
        for subdir, suffix in [("velodyne", ".bin"), ("labels", ".label")]:
            found = {f.name for f in (ROOT / str(sequence) / subdir).glob("*" + suffix)}
            if found != {f"{i:06}{suffix}" for i in range(len(poses))}:
                raise ValueError(f"Incomplete CUDAL {sequence}/{subdir}")
        result.extend((sequence, frame) for frame in range(len(poses)))
    return result


def _select(x, labels):
    """Resolve source export repetitions before checking known labels or range."""
    if not len(x) or len(x) != len(labels) or not np.isfinite(x).all():
        raise ValueError("Invalid or misaligned CUDAL frame")
    half = len(x) // 2
    start = 0
    if len(x) % 2 == 0 and np.array_equal(x[:half, :3], x[half:, :3]):
        # In duplicated exports, the second copy matches the 1/3500
        # intensity units of ordinary scans. Check the underlying integer
        # readings as well as the full annotation before taking that copy.
        a, b = x[:half, 3] * 4000, x[half:, 3] * 3500
        if not (
            np.array_equal(labels[:half], labels[half:])
            and np.allclose(a, a.round(), rtol=0, atol=0.001)
            and np.allclose(b, a.round(), rtol=0, atol=0.001)
        ):
            raise ValueError("Conflicting CUDAL duplicate scan")
        start = half
    radius = np.linalg.norm(x[start:, :3], axis=1)
    slots = np.flatnonzero((radius >= 2.5) & (radius <= 50)) + start
    # All duplicates of one position have the same range. Inspect ties in
    # the first coordinate before sorting the (usually very small) full rows.
    order = slots[np.argsort(x[slots, 0])]
    tied = x[order[1:], 0] == x[order[:-1], 0]
    subset = order[np.r_[tied, False] | np.r_[False, tied]] if len(order) else order
    if len(subset):
        _, inverse, count = np.unique(
            x[subset, :3], axis=0, return_inverse=True, return_counts=True
        )
        repeated = subset[count[inverse.ravel()] > 1]
        keep = np.ones(len(x), dtype=bool)
        keep[repeated] = False
        slots = slots[keep[slots]]
    else:
        repeated = subset
    known = MAPPING[labels[slots] & 65535] >= 0
    return slots[known], start, len(repeated)


def _load(sequence, frame):
    directory = ROOT / str(sequence)
    scan = (directory / "velodyne" / f"{frame:06}.bin").read_bytes()
    label = (directory / "labels" / f"{frame:06}.label").read_bytes()
    x = np.frombuffer(scan, "<f4").reshape(-1, 4)
    packed = np.frombuffer(label, "<u4")
    slots, start, duplicates = _select(x, packed)
    return x, packed, slots, start, duplicates


def read(sequence, frame):
    """Point-aligned known rows, with source slots and sequence-local IDs."""
    poses = _poses(sequence)
    if not 0 <= frame < len(poses):
        raise ValueError("Invalid CUDAL frame")
    pose = poses[frame]
    p.rigid(pose)
    x, packed, slots, _, _ = _load(sequence, frame)
    if not len(slots):
        raise ValueError("No known CUDAL observations")
    labels = packed[slots]
    raw = labels & 65535
    return dict(
        xyzi=x[slots],
        slots=slots,
        slot_count=len(x),
        pose=pose,
        normal=np.ones(len(slots), dtype=bool),
        allowed=np.eye(CLASSES, dtype=bool)[MAPPING[raw]],
        raw_label=raw,
        instance=labels >> 16,
    )


def _counts(hist):
    return {str(i): int(hist[i]) for i in np.flatnonzero(hist)}


def _inventory(sequence, frames):
    total = np.zeros(65536, np.int64)
    usable = np.zeros_like(total)
    repeated, ambiguous = {}, 0
    counts, digests = [], []
    instance_classes = defaultdict(set)
    previous, pairs = set(), Counter()
    for frame in frames:
        x, labels, slots, start, duplicates = _load(sequence, frame)
        if start:
            repeated[frame] = start
        ambiguous += duplicates
        digests.append(hashlib.sha256(x[start:]).hexdigest())
        total += np.bincount(labels & 65535, minlength=len(total))
        eligible = labels[slots]
        semantic = eligible & 65535
        usable += np.bincount(semantic, minlength=len(total))
        counts.append(np.bincount(MAPPING[semantic], minlength=CLASSES))
        current = set()
        for label in np.unique(eligible[eligible >= 65536]).tolist():
            target = int(MAPPING[label & 65535])
            instance = label >> 16
            instance_classes[instance].add(target)
            current.add((instance, target))
        for _, target in current & previous:
            pairs[target] += 1
        previous = current

    counts = np.stack(counts)
    summary = dict(
        frames=len(counts),
        raw_counts=_counts(total),
        eligible_counts=_counts(usable),
        eligible_points=int(usable.sum()),
        min_eligible=int(counts.sum(1).min()),
        repeated_half_slots=repeated,
        ambiguous_slots=ambiguous,
        instances=len(instance_classes),
        mixed_class_ids=sorted(
            i for i, classes in instance_classes.items() if len(classes) > 1
        ),
        adjacent_instance_class_matches=dict(pairs),
    )
    return summary, counts, digests


def audit(workers=6):
    """Screen for exact scan reuse and select maximum-coverage frames per class.

    A repeated instance number with a stable class is not proof of a point
    correspondence. Geometric registration is still required for revisits.
    """
    frames = defaultdict(list)
    for sequence, frame in records():
        frames[sequence].append(frame)
    fit, probe, cal = p.normal_populations()
    seen = {record["scan_sha256"] for _, record in fit + probe}
    seen.update(record["scan_sha256"] for record in cal)
    seen.update(record["scan_sha256"] for record in p.screen_population()["records"])
    sequences, selected, collisions = {}, set(), []
    population = np.zeros(CLASSES, np.int64)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sequence, result in zip(
            TRAIN, pool.map(_inventory, TRAIN, frames.values())
        ):
            summary, counts, digests = result
            sequences[sequence] = summary
            for frame, digest in enumerate(digests):
                if digest in seen:
                    collisions.append([sequence, frame])
                    counts[frame] = 0
                seen.add(digest)
            population += counts.sum(0)
            for target in np.flatnonzero(counts.max(0)):
                selected.add((sequence, int(counts[:, target].argmax())))
    return dict(
        sequences=sequences,
        frames=sum(map(len, frames.values())),
        duplicate_frames=collisions,
        mapped_counts=population.tolist(),
        representatives=[list(key) for key in sorted(selected)],
    )
