"""Paired analysis of completed prepare.py evaluations on the fixed Dev-192."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

import prepare as p


RUNS = p.ROOT / "assets/runs"
CONTROLS = {
    RUNS / "reliability-207-dev": RUNS / "reliability-207/model.pt",
    RUNS / "direct-field-dev": RUNS / "direct-field/model.pt",
    RUNS / "evidence-dev": RUNS / "support-init/initial.pt",
}


def _population(scans, signatures):
    """Recover eligible labels in the evaluator's order. IDs refer to one scan only."""
    labels, instances, offsets = [], [], [0]
    if len(signatures) != len(scans):
        raise ValueError("Incomplete point signatures")
    for i, raw in enumerate(scans):
        if hashlib.sha256(raw["slots"]).hexdigest() != signatures[i][2]:
            raise ValueError("Original slot order changed")
        valid = raw["targets"] >= 0
        labels.append(raw["targets"][valid])
        ids = raw["instance"][raw["targets"] == 1].astype(np.int32)
        instances.append(np.where(ids > 0, (i + 1) * 65536 + ids, 0))
        offsets.append(offsets[-1] + len(labels[-1]))
    groups = np.flatnonzero(np.r_[True, np.diff([r["sequence"] for r in scans.records]) != 0, True])
    slices = [slice(offsets[a], offsets[b]) for a, b in zip(groups, groups[1:])]
    n = len(slices)
    draws = np.random.default_rng(p.SEED).multinomial(n, np.full(n, 1 / n), size=1000)
    return np.concatenate(labels), np.concatenate(instances), slices, np.vstack([np.ones(n, int), draws])


def _scores(directory, expected, signatures, checkpoint=None):
    report = json.loads((directory / "result.json").read_text())
    rows = json.loads((directory / "point-signatures.json").read_text())
    if (
        any(report[key] != value for key, value in expected.items())
        or [row[1:] for row in rows] != [row[1:] for row in signatures]
        or (checkpoint is not None and p.digest(Path(checkpoint)) != report["checkpoint"])
        or p.digest(directory / "scores.npy") != report["score_sha256"]
    ):
        raise ValueError(f"Invalid paired evidence in {directory}")
    scores = np.load(directory / "scores.npy", mmap_mode="r")
    if (
        scores.shape != (expected["eligible"],)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError(f"Invalid scores in {directory}")
    return report, scores


def _measure(directory, checkpoint, expected, signatures, data):
    report, scores = _scores(directory, expected, signatures, checkpoint)
    labels, instances, slices, weights = data
    with threadpool_limits(limits=p.THREADS):
        draws = dict(
            ap=p.sequence_ap(scores, labels, slices, weights),
            strict_recall=p.resampled_strict_recall(scores, labels, slices, weights),
        )
    alarms = {}
    pos = labels == 1
    diag = report["native_class_diagnostics"]
    for denom in ("10000", "1000", "100"):
        saved = report["ceilings"][denom]
        by_class = diag["ceilings"][denom]
        cutoff = p.fpr_cutoff(scores, labels, int(denom))
        active = scores > cutoff
        detected = np.flatnonzero(active[pos])
        hit = np.unique(instances[detected])
        hit = hit[hit != 0]
        false = np.flatnonzero(active & ~pos)
        if (
            float(cutoff) != saved["threshold"]
            or np.count_nonzero((scores == cutoff) & ~pos) != saved["ties"]
            or len(hit) != saved["instances"]
            or not len(detected) == saved["detected"] == sum(by_class["detected"])
            or not len(false) == saved["alarms"] == sum(by_class["false_alarms"])
        ):
            raise ValueError(f"Operating point changed in {directory} at 1/{denom}")
        alarms[denom] = dict(points=detected, instances=hit, false_alarms=false)
    observed = [draws["ap"][0], draws["strict_recall"][0]]
    recorded = [report["metrics"]["AP"], 100 * len(alarms["10000"]["points"]) / len(instances)]
    if not np.allclose(observed, recorded, rtol=0, atol=1e-9):
        raise ValueError(f"Bootstrap estimates differ from pooled metrics in {directory}")
    return report, draws, alarms


def compare(candidate_dir, checkpoint_file, controls=CONTROLS):
    """Return candidate minus each control. Map each evaluation directory to its actual checkpoint."""
    candidate_dir = Path(candidate_dir)
    signatures = json.loads((candidate_dir / "point-signatures.json").read_text())
    scans = p.Scans()
    data = _population(scans, signatures)
    expected = dict(
        population=scans.manifest["sha256"],
        frames=len(scans),
        host=p.HOST_SHA,
        eligible=len(data[0]),
        positives=len(data[1]),
    )
    current, draws, alarms = _measure(candidate_dir, checkpoint_file, expected, signatures, data)
    diag = current["native_class_diagnostics"]
    paired = {}
    for directory, checkpoint in controls.items():
        directory = Path(directory)
        if directory.name in paired:
            raise ValueError("Control directory names must be distinct")
        old, previous, baseline = _measure(directory, checkpoint, expected, signatures, data)
        prior = old["native_class_diagnostics"]
        if any(diag[k] != prior[k] for k in ("vocabulary", "normal", "anomaly")):
            raise ValueError("Host class populations differ")
        result = dict(checkpoint=old["checkpoint"], score_sha256=old["score_sha256"], ceilings={})
        for name, values in draws.items():
            delta = values - previous[name]
            result[name] = dict(
                difference=float(delta[0]), interval=np.quantile(delta[1:], [0.025, 0.5, 0.975]).tolist()
            )
        for denom, sets in alarms.items():
            exchanges = {}
            for key, ids in sets.items():
                before = baseline[denom][key]
                gained = np.setdiff1d(ids, before, assume_unique=True)
                lost = np.setdiff1d(before, ids, assume_unique=True)
                exchanges[key] = dict(gained=len(gained), lost=len(lost), retained=len(ids) - len(gained))
                if key == "instances":
                    exchanges[key].update(gained_ids=gained.tolist(), lost_ids=lost.tolist())
            # Only aggregate predicted-class counts are serialized by prepare.py.
            exchanges["predicted_class_delta"] = {
                key: (np.array(values) - prior["ceilings"][denom][key]).tolist()
                for key, values in diag["ceilings"][denom].items()
            }
            result["ceilings"][denom] = exchanges
        paired[directory.name] = result
    return dict(
        **expected,
        candidate=candidate_dir.name,
        checkpoint=current["checkpoint"],
        score_sha256=current["score_sha256"],
        vocabulary=diag["vocabulary"],
        paired=paired,
    )


def _structure(xyz, semantic, rows):
    """Context includes all measured returns, including neighbors outside the scoring mask."""
    distances, ids = cKDTree(xyz).query(xyz[rows], k=9, workers=p.THREADS)
    # Select the nearest eight other slots, including coincident observations.
    other = ids != rows[:, None]
    other[:, -1] &= ~other[:, :-1].all(1)
    boundary = (other & (distances <= 1.0) & (semantic[ids] != semantic[rows, None])).any(1)
    cells = np.floor(xyz.astype(np.float64) / 0.35).astype(np.int64)
    cells -= cells.min(0)
    key = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    return boundary, counts[inverse[rows]] <= 2


def _within_class(scores, labels):
    """Compare rankings at equal integer FP budgets. Strict ties can leave some budget unused."""
    normals = int(np.count_nonzero(labels == 0))
    if not normals:
        return None
    result = {}
    for denom in (10000, 1000):
        cutoff = p.fpr_cutoff(scores, labels, denom)
        active = scores > cutoff
        result[str(denom)] = dict(
            budget=normals // denom,
            ties=int(np.count_nonzero((scores == cutoff) & (labels == 0))),
            false_alarms=int(np.count_nonzero(active & (labels == 0))),
            detected=int(np.count_nonzero(active & (labels == 1))),
        )
    return result


@torch.inference_mode()
def cohorts(host, directories):
    """Audit completed scores with one shared native replay. Dev labels provide binary truth only."""
    directories = [Path(d) for d in directories]
    if not directories or len({d.name for d in directories}) != len(directories):
        raise ValueError("Provide distinct evaluation directories")
    scans = p.Scans()
    size = sum(r["normal"] + r["anomaly"] for r in scans.records)
    labels = np.empty(size, np.int8)
    native = np.empty(size, np.int32)
    bands = np.empty(size, np.uint8)
    masks = {name: np.empty(size, bool) for name in ("confident", "boundary", "sparse")}
    signatures = json.loads((directories[0] / "point-signatures.json").read_text())
    if len(signatures) != len(scans):
        raise ValueError("Incomplete point signatures")
    offset = 0
    for i, raw in enumerate(scans):
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        semantic = obs.logits.argmax(1).cpu().numpy()
        outputs = (obs.logits.cpu().numpy(), obs.ids, semantic)
        if [hashlib.sha256(np.ascontiguousarray(v)).hexdigest() for v in outputs] != signatures[i][1:]:
            raise ValueError(f"Frozen predictions or slots changed in scan {i}")
        rows = np.flatnonzero(raw["targets"] >= 0)
        sl = slice(offset, offset + len(rows))
        labels[sl], native[sl] = raw["targets"][rows], semantic[rows]
        masks["confident"][sl] = obs.logits.softmax(1).amax(1).cpu().numpy()[rows] >= 0.9
        masks["boundary"][sl], masks["sparse"][sl] = _structure(obs.xyz, semantic, rows)
        bands[sl] = np.searchsorted([10, 20, 35], np.linalg.norm(obs.xyz[rows], axis=1), side="right")
        offset = sl.stop
        if (i + 1) % 32 == 0:
            print(f"Native cohort audit {i + 1}/{len(scans)}", flush=True)
    if offset != size:
        raise ValueError("Incomplete replay")
    for i, band in enumerate(("2.5-10", "10-20", "20-35", "35-50")):
        masks[f"range_m_{band}"] = bands == i
    pos = labels == 1
    expected = dict(
        population=scans.manifest["sha256"],
        host=p.HOST_SHA,
        frames=len(scans),
        eligible=size,
        positives=int(pos.sum()),
    )
    groups = {k: np.flatnonzero(native == i).astype(np.int32) for i, k in enumerate(obs.vocabulary)}
    population = {
        name: dict(normal=int(np.count_nonzero(mask & ~pos)), anomaly=int(np.count_nonzero(mask & pos)))
        for name, mask in masks.items()
    }
    classes = dict(
        vocabulary=list(obs.vocabulary),
        normal=np.bincount(native[~pos], minlength=len(groups)).tolist(),
        anomaly=np.bincount(native[pos], minlength=len(groups)).tolist(),
    )
    runs = {}
    for directory in directories:
        report, scores = _scores(directory, expected, signatures)
        diag = report["native_class_diagnostics"]
        if any(diag[key] != value for key, value in classes.items()):
            raise ValueError(f"Predicted classes changed in {directory}")
        ceilings = {}
        for denom, counts in report["ceilings"].items():
            active = np.flatnonzero(scores > counts["threshold"])
            detected, false = active[pos[active]], active[~pos[active]]
            for key, rows in (("detected", detected), ("false_alarms", false)):
                if (
                    np.bincount(native[rows], minlength=len(groups)).tolist()
                    != diag["ceilings"][denom][key]
                ):
                    raise ValueError(f"Predicted class alarms changed in {directory}")
            ceilings[denom] = {
                name: dict(detected=int(mask[detected].sum()), false_alarms=int(mask[false].sum()))
                for name, mask in masks.items()
            }
        runs[directory.name] = dict(
            checkpoint=report["checkpoint"],
            score_sha256=report["score_sha256"],
            global_ceilings=ceilings,
            within_class={k: _within_class(scores[ids], labels[ids]) for k, ids in groups.items()},
        )
    return dict(**expected, cohorts=population, predicted_classes=classes, runs=runs)
