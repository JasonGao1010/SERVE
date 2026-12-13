"""Labeled nuScenes training keyframes, with LiDAR-to-world registration."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("NUSCENES_ROOT", Path.home() / "Data/Nuscenes"))
# Only named, compatible categories can supply normal targets. Ambiguous
# surfaces have set-valued supervision. No generic debris or obstacle class.
CLASSES = {
    "vehicle.car": (0,),
    "vehicle.bicycle": (1, 6),
    "vehicle.motorcycle": (2, 4, 7),
    "vehicle.construction": (4,),
    "vehicle.emergency.ambulance": (0, 3, 4),
    "vehicle.emergency.police": (0, 1, 2, 3, 4, 6, 7),
    "vehicle.trailer": (4,),
    "vehicle.truck": (3,),
    "vehicle.bus.bendy": (4,),
    "vehicle.bus.rigid": (4,),
    "human.pedestrian.adult": (5, 6, 7),
    "human.pedestrian.child": (5, 6, 7),
    "human.pedestrian.construction_worker": (5, 6, 7),
    "human.pedestrian.police_officer": (5, 6, 7),
    "flat.driveable_surface": (8, 9, 10, 11),
    "flat.sidewalk": (10,),
    "flat.terrain": (10, 14, 16),
    "static.vegetation": (14, 15),
}


def transform(record):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(record["rotation"], scalar_first=True).as_matrix()
    pose[:3, 3] = record["translation"]
    return pose


@dataclass
class Scan:
    path: Path
    label: Path
    orientation: np.ndarray
    world: np.ndarray
    cycles: tuple = ()


@dataclass
class Frame:
    points: np.ndarray
    labels: np.ndarray
    rows: np.ndarray
    pose: np.ndarray


def read(scan, mapping):
    data = np.fromfile(scan.path, "<f4").reshape(-1, 5)
    labels = np.fromfile(scan.label, np.uint8)
    if (
        len(data) != len(labels)
        or not np.isfinite(data).all()
        or labels.max() >= len(mapping)
    ):
        raise ValueError(f"Invalid LiDAR / lidarseg alignment in {scan.path}")
    # Keep the optical origin at the LiDAR. Align axes with the ego frame.
    points = data[:, :4].copy()
    points[:, :3] = data[:, :3] @ scan.orientation.T
    points[:, 3] /= 255
    distance = np.linalg.norm(points[:, :3], axis=1)
    rows = np.flatnonzero(mapping.any(1)[labels] & (distance >= 2.5) & (distance <= 50))
    if not len(rows) or not np.all(distance > 0):
        raise ValueError(f"No eligible targets or invalid ranges in {scan.path}")
    return Frame(points, labels, rows, scan.world)


def semantic_targets(scan, frame, mapping):
    """Keep ambiguous source labels unless a unique official rider box resolves them."""
    targets = mapping[frame.labels[frame.rows]]
    for category in {box[0] for box in scan.cycles}:
        boxes = [box for box in scan.cycles if box[0] == category]
        selected = np.flatnonzero(frame.labels[frame.rows] == category)
        if not len(selected):
            continue
        xyz = frame.points[frame.rows[selected], :3]
        world = xyz @ frame.pose[:3, :3].T + frame.pose[:3, 3]
        hits = []
        for _, _, pose, size in boxes:
            local = (world - pose[:3, 3]) @ pose[:3, :3]
            hits.append((np.abs(local) < size / 2).all(1))
        unique = np.sum(hits, axis=0) == 1
        for (_, fine, _, _), inside in zip(boxes, hits):
            if fine:
                ids = selected[unique & inside]
                targets[ids] = False
                targets[np.ix_(ids, fine)] = True
    return targets


def registered(frame, other, static):
    """Reproject adjacent static surfaces and retain reciprocal correspondences.

    Require visibility in both angular tessellations as well as mutual 3D
    neighbors of the same static category. No metric distance cutoff. This
    is a visibility proxy, not a guarantee of surface identity.
    """
    relative = np.linalg.solve(frame.pose, other.pose)
    x = frame.points[:, :3].astype(np.float64)
    y = other.points[:, :3] @ relative[:3, :3].T + relative[:3, 3]
    a = frame.rows[static[frame.labels[frame.rows]]]
    if not len(a):
        return a, y
    b = cKDTree(y).query(x[a])[1]
    keep = (frame.labels[a] == other.labels[b]) & (cKDTree(x).query(y[b])[1] == a)
    keep &= np.isin(b, other.rows)
    a, b = a[keep], b[keep]

    def visible(points, projected, origin, expected):
        def unit(z):
            d = z - origin
            return d / np.linalg.norm(d, axis=1, keepdims=True)

        return cKDTree(unit(points)).query(unit(projected))[1] == expected

    keep = visible(x, y[b], 0, a) & visible(y, x[a], relative[:3, 3], b)
    return a[keep], y


def training_scenes(root=ROOT):
    """Stream the large tables. Join by sample_data token, never file order."""
    import ijson
    from nuscenes.utils.splits import train

    base = root / "v1.0-trainval"

    def table(name):
        return json.loads((base / f"{name}.json").read_bytes())

    def stream(name):
        with (base / f"{name}.json").open("rb") as f:
            yield from ijson.items(f, "item", use_float=True)

    categories = table("category")
    mapping = np.zeros((len(categories), 19), dtype=bool)
    static = np.zeros(len(categories), dtype=bool)
    if not CLASSES.keys() <= {r["name"] for r in categories}:
        raise ValueError("Unknown lidarseg vocabulary")
    for r in categories:
        name = r["name"]
        if name in CLASSES:
            mapping[r["index"], CLASSES[name]] = True
            static[r["index"]] = name.startswith(("flat.", "static."))
    scenes = {r["token"]: r for r in table("scene") if r["name"] in train}
    samples = {r["token"]: r for r in table("sample") if r["scene_token"] in scenes}
    # Official nuScenes boxes are in world coordinates, with width first.
    cycle_names = {"vehicle.bicycle": (6,), "vehicle.motorcycle": (4, 7)}
    cycles = {
        r["token"]: (r["index"], cycle_names[r["name"]])
        for r in categories
        if r["name"] in cycle_names
    }
    instances = {
        r["token"]: cycles[r["category_token"]]
        for r in table("instance")
        if r["category_token"] in cycles
    }
    attributes = {r["token"]: r["name"] for r in table("attribute")}
    boxes = {}
    for r in stream("sample_annotation"):
        if r["sample_token"] not in samples or r["instance_token"] not in instances:
            continue
        category, fine = instances[r["instance_token"]]
        names = {attributes[k] for k in r["attribute_tokens"]}
        if {"cycle.with_rider", "cycle.without_rider"} <= names:
            raise ValueError("Contradictory cycle attributes")
        boxes.setdefault(r["sample_token"], []).append(
            (
                category,
                fine if "cycle.with_rider" in names else (),
                transform(r),
                np.array(r["size"])[[1, 0, 2]],
            )
        )
    labels = {r["sample_data_token"]: root / r["filename"] for r in table("lidarseg")}
    sensors = {r["token"] for r in table("sensor") if r["channel"] == "LIDAR_TOP"}
    calibration = {
        r["token"]: transform(r)
        for r in table("calibrated_sensor")
        if r["sensor_token"] in sensors
    }
    lidar = {
        r["sample_token"]: r
        for r in stream("sample_data")
        if r["is_key_frame"]
        and r["sample_token"] in samples
        and r["calibrated_sensor_token"] in calibration
    }
    tokens = {r["ego_pose_token"] for r in lidar.values()}
    poses = {
        r["token"]: transform(r) for r in stream("ego_pose") if r["token"] in tokens
    }
    if len(scenes) != len(train) or lidar.keys() != samples.keys():
        raise ValueError("Incomplete nuScenes train split")
    result = []
    for scene in sorted(scenes.values(), key=lambda r: r["name"]):
        sequence = []
        token = scene["first_sample_token"]
        for _ in range(scene["nbr_samples"]):
            if samples[token]["scene_token"] != scene["token"]:
                raise ValueError("Scene boundary crossed")
            row = lidar[token]
            extrinsic = calibration[row["calibrated_sensor_token"]]
            pose = poses[row["ego_pose_token"]].copy()
            pose[:3, 3] += pose[:3, :3] @ extrinsic[:3, 3]
            path, label = root / row["filename"], labels[row["token"]]
            if (
                path.stat().st_size != 20 * label.stat().st_size
                or not label.stat().st_size
            ):
                raise ValueError(f"Unpaired lidarseg file {path}")
            sequence.append(
                Scan(path, label, extrinsic[:3, :3], pose, tuple(boxes.get(token, ())))
            )
            token = samples[token]["next"]
        if token or len(sequence) < 2:
            raise ValueError("Invalid scene length")
        result.append(sequence)
    return result, mapping, static


def beam_angles(scenes):
    """Robust vertical calibration in sensor axes, one scan per train scene."""
    measurements = []
    for sequence in scenes:
        raw = np.fromfile(sequence[0].path, "<f4").reshape(-1, 5)
        rings = raw[:, 4].astype(int)
        if not np.array_equal(rings, raw[:, 4]) or rings.min() < 0:
            raise ValueError("Invalid LiDAR ring ids")
        elevation = np.arctan2(raw[:, 2], np.hypot(raw[:, 0], raw[:, 1]))
        order = rings.argsort()
        ids, start = np.unique(rings[order], return_index=True)
        measurements.append(
            dict(
                zip(ids, [np.median(x) for x in np.split(elevation[order], start[1:])])
            )
        )
    return np.sort(
        [
            np.median([x[i] for x in measurements if i in x])
            for i in set().union(*measurements)
        ]
    )
