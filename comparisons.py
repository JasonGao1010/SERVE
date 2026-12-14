"""Paired analysis of completed prepare.py evaluations on the fixed Dev-192."""

import hashlib
import json
import resource
import time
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
    return (
        np.concatenate(labels),
        np.concatenate(instances),
        *_design(scans, offsets),
        offsets,
    )


def _design(scans, offsets):
    groups = np.flatnonzero(
        np.r_[True, np.diff([r["sequence"] for r in scans.records]) != 0, True]
    )
    slices = [slice(offsets[a], offsets[b]) for a, b in zip(groups, groups[1:])]
    n = len(slices)
    draws = np.random.default_rng(p.SEED).multinomial(n, np.full(n, 1 / n), size=1000)
    return slices, np.vstack([np.ones(n, int), draws])


def _scores(directory, expected, signatures, checkpoint=None):
    report = json.loads((directory / "result.json").read_text())
    rows = json.loads((directory / "point-signatures.json").read_text())
    if (
        any(report[key] != value for key, value in expected.items())
        or [row[1:] for row in rows] != [row[1:] for row in signatures]
        or (
            checkpoint is not None
            and p.digest(Path(checkpoint)) != report["checkpoint"]
        )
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


def _draws(scores, labels, slices, weights):
    with threadpool_limits(limits=p.THREADS):
        return dict(
            ap=p.sequence_ap(scores, labels, slices, weights),
            strict_recall=p.resampled_strict_recall(scores, labels, slices, weights),
        )


def _difference(draws, baseline):
    result = {}
    for name, values in draws.items():
        delta = values - baseline[name]
        result[name] = dict(
            difference=float(delta[0]),
            interval=np.quantile(delta[1:], [0.025, 0.5, 0.975]).tolist(),
        )
    return result


def _exchange(ids, before, identities=False):
    gained = np.setdiff1d(ids, before, assume_unique=True)
    lost = np.setdiff1d(before, ids, assume_unique=True)
    result = dict(gained=len(gained), lost=len(lost), retained=len(ids) - len(gained))
    if identities:
        result.update(gained_ids=gained.tolist(), lost_ids=lost.tolist())
    return result


def _precision(scores, positive):
    """TP, FP and precision at each positive's threshold in original slot order.

    AP includes the entire block of equal scores, unlike the strict operating
    cutoffs. A positive with score s sees every positive and inlier >= s.
    """
    pos = scores[positive]
    neg = np.sort(scores[~positive])
    tp = len(pos) - np.searchsorted(np.sort(pos), pos, side="left")
    fp = len(neg) - np.searchsorted(neg, pos, side="left")
    return tp, fp, tp / (tp + fp)


def _ranking(scores, positive, offsets, ap):
    tp, fp, precision = _precision(scores, positive)
    contributions = precision * (100 / len(precision))
    if not np.isclose(contributions.sum(), ap, rtol=0, atol=1e-9):
        raise ValueError("Per-positive contributions do not reproduce official AP")
    order = np.argsort(tp)
    at_recall = {}
    for pct in (10, 25, 50, 75):
        # Use the first complete tied group reaching the requested recall.
        i = order[(pct * len(tp) - 1) // 100]
        at_recall[str(pct)] = dict(
            detected=int(tp[i]),
            false_alarms=int(fp[i]),
            recall_pct=float(100 * tp[i] / len(tp)),
            precision_pct=float(100 * precision[i]),
        )
    scan_ap = np.array(
        [
            100 * _precision(scores[a:b], positive[a:b])[2].mean()
            for a, b in zip(offsets, offsets[1:])
        ]
    )
    summary = dict(
        at_recall=at_recall,
        mean_scan_ap=float(scan_ap.mean()),
        median_scan_ap=float(np.median(scan_ap)),
    )
    return contributions, scan_ap, summary


def _ap_by_control_budget(candidate, control, alarms, delta):
    """Partition the same positives by the control's earliest detecting budget."""
    group = np.full(len(candidate), 3)
    for i, key in enumerate(("10000", "1000", "100")):
        ids = alarms[key]["points"]
        group[ids] = np.minimum(group[ids], i)
    result = {}
    for i, name in enumerate(("strict", "middle_only", "wide_only", "missed")):
        mask = group == i
        after, before = float(candidate[mask].sum()), float(control[mask].sum())
        result[name] = dict(
            points=int(mask.sum()),
            candidate=after,
            control=before,
            delta=after - before,
        )
    if not np.isclose(
        sum(row["delta"] for row in result.values()), delta, rtol=0, atol=1e-9
    ):
        raise ValueError("Budget contributions do not reproduce the paired AP change")
    return result


def _measure(directory, checkpoint, expected, signatures, data):
    report, scores = _scores(directory, expected, signatures, checkpoint)
    labels, instances, slices, weights, offsets = data
    draws = _draws(scores, labels, slices, weights)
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
    recorded = [
        report["metrics"]["AP"],
        100 * len(alarms["10000"]["points"]) / len(instances),
    ]
    if not np.allclose(observed, recorded, rtol=0, atol=1e-9):
        raise ValueError(
            f"Bootstrap estimates differ from pooled metrics in {directory}"
        )
    return report, draws, alarms, _ranking(scores, pos, offsets, recorded[0])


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
    current, draws, alarms, (contributions, scan_ap, ranking) = _measure(
        candidate_dir, checkpoint_file, expected, signatures, data
    )
    diag = current["native_class_diagnostics"]
    paired = {}
    for directory, checkpoint in controls.items():
        directory = Path(directory)
        if directory.name in paired:
            raise ValueError("Control directory names must be distinct")
        old, previous, baseline, (prior_contributions, prior_scan_ap, prior_ranking) = (
            _measure(directory, checkpoint, expected, signatures, data)
        )
        prior = old["native_class_diagnostics"]
        if any(diag[k] != prior[k] for k in ("vocabulary", "normal", "anomaly")):
            raise ValueError("Host class populations differ")
        result = dict(
            checkpoint=old["checkpoint"], score_sha256=old["score_sha256"], ceilings={}
        )
        result.update(_difference(draws, previous))
        result["ranking"] = prior_ranking
        result["scan_ap"] = dict(
            wins=int((scan_ap > prior_scan_ap).sum()),
            ties=int((scan_ap == prior_scan_ap).sum()),
            losses=int((scan_ap < prior_scan_ap).sum()),
        )
        result["ap_by_control_budget"] = _ap_by_control_budget(
            contributions, prior_contributions, baseline, result["ap"]["difference"]
        )
        for denom, sets in alarms.items():
            exchanges = {
                key: _exchange(ids, baseline[denom][key], key == "instances")
                for key, ids in sets.items()
            }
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
        ranking=ranking,
        paired=paired,
    )


def _structure(xyz, semantic, rows):
    """Context includes all measured returns, including neighbors outside the scoring mask."""
    distances, ids = cKDTree(xyz).query(xyz[rows], k=9, workers=p.THREADS)
    # Select the nearest eight other slots, including coincident observations.
    other = ids != rows[:, None]
    other[:, -1] &= ~other[:, :-1].all(1)
    boundary = (
        other & (distances <= 1.0) & (semantic[ids] != semantic[rows, None])
    ).any(1)
    cells = np.floor(xyz.astype(np.float64) / 0.35).astype(np.int64)
    cells -= cells.min(0)
    key = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    # A nearer return in an adjacent direction is a visibility proxy only.
    ranges = np.linalg.norm(xyz, axis=1)
    rays = xyz / ranges[:, None]
    chord, neighbors = cKDTree(rays).query(rays[rows], k=9, workers=p.THREADS)
    nearer = (ranges[neighbors] + 1 < ranges[rows, None]) & (
        chord <= 2 * np.sin(np.deg2rad(0.25))
    )
    return boundary, counts[inverse[rows]] <= 2, nearer.any(1)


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
def cohorts(host, directories, model, checkpoint):
    """Audit completed scores with one shared native replay. Dev labels provide binary truth only."""
    start = time.perf_counter()
    directories = [Path(d) for d in directories]
    if not directories or len({d.name for d in directories}) != len(directories):
        raise ValueError("Provide distinct evaluation directories")
    scans = p.Scans()
    size = sum(r["normal"] + r["anomaly"] for r in scans.records)
    labels = np.empty(size, np.int8)
    native = np.empty(size, np.int32)
    bands = np.empty(size, np.uint8)
    masks = {
        name: np.empty(size, bool)
        for name in (
            "confident",
            "boundary",
            "sparse",
            "nearer_ray",
            "no_close_joint",
            "both_marginals_close_but_joint_far",
        )
    }
    usage = np.zeros(len(model.labels), dtype=np.int64)
    confidence_min = 0.9
    variants, instance_ids, offsets = {}, [], [0]
    signatures = json.loads((directories[0] / "point-signatures.json").read_text())
    reference = json.loads((directories[0] / "result.json").read_text())
    if p.digest(checkpoint) != reference["checkpoint"]:
        raise ValueError("First directory must match the specified checkpoint")
    if len(signatures) != len(scans):
        raise ValueError("Incomplete point signatures")
    offset = 0
    for i, raw in enumerate(scans):
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        semantic = obs.logits.argmax(1).cpu().numpy()
        outputs = (obs.logits.cpu().numpy(), obs.ids, semantic)
        if [
            hashlib.sha256(np.ascontiguousarray(v)).hexdigest() for v in outputs
        ] != signatures[i][1:]:
            raise ValueError(f"Frozen predictions or slots changed in scan {i}")
        rows = np.flatnonzero(raw["targets"] >= 0)
        sl = slice(offset, offset + len(rows))
        offsets.append(sl.stop)
        ids = raw["instance"][raw["targets"] == 1].astype(np.int32)
        instance_ids.append(np.where(ids > 0, (i + 1) * 65536 + ids, 0))
        controls, evidence = {}, {}
        result = model.predict(obs, controls=controls, evidence=evidence)
        # All original return scores must agree bit for bit with prepare.py,
        # before masking or conversion to float32 for official point metrics.
        if (
            hashlib.sha256(result["score"].cpu().numpy()).hexdigest()
            != signatures[i][0]
        ):
            raise ValueError(f"Paired replay differs in scan {i}")
        if i == 0:
            variants = {name: np.empty(size, dtype=np.float32) for name in controls}
        if not controls or controls.keys() != variants.keys():
            raise ValueError(f"Inconsistent readout controls in scan {i}")
        for key, values in controls.items():
            if values.shape != result["score"].shape:
                raise ValueError(f"Control {key} changed the number of returns")
            variants[key][sl] = values.cpu().numpy()[rows]
        labels[sl], native[sl] = raw["targets"][rows], semantic[rows]
        # A high minimum implies every joint endpoint exceeds the fitted q99.
        # This tests a property of the bank, not the true absence of a class.
        far = (evidence["values"] > model.quantiles[:, 3]).cpu().numpy()[rows]
        masks["no_close_joint"][sl] = far[:, 4]
        masks["both_marginals_close_but_joint_far"][sl] = (
            far[:, 4] & ~far[:, 1] & ~far[:, 2]
        )
        winners = evidence["witnesses"][:, 0].cpu().numpy()[rows] // 2
        usage += np.bincount(winners, minlength=len(usage))
        masks["confident"][sl] = (
            obs.logits.softmax(1).amax(1).cpu().numpy()[rows] >= confidence_min
        )
        masks["boundary"][sl], masks["sparse"][sl], masks["nearer_ray"][sl] = (
            _structure(obs.xyz, semantic, rows)
        )
        bands[sl] = np.searchsorted(
            [10, 20, 35], np.linalg.norm(obs.xyz[rows], axis=1), side="right"
        )
        offset = sl.stop
        if (i + 1) % 32 == 0:
            print(f"Native cohort audit {i + 1}/{len(scans)}", flush=True)
    if offset != size:
        raise ValueError("Incomplete replay")
    replay_seconds = time.perf_counter() - start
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
    groups = {
        k: np.flatnonzero(native == i).astype(np.int32)
        for i, k in enumerate(obs.vocabulary)
    }
    population = {
        name: dict(
            normal=int(np.count_nonzero(mask & ~pos)),
            anomaly=int(np.count_nonzero(mask & pos)),
        )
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
                name: dict(
                    detected=int(mask[detected].sum()),
                    false_alarms=int(mask[false].sum()),
                )
                for name, mask in masks.items()
            }
        runs[directory.name] = dict(
            checkpoint=report["checkpoint"],
            score_sha256=report["score_sha256"],
            global_ceilings=ceilings,
            within_class={
                k: _within_class(scores[ids], labels[ids]) for k, ids in groups.items()
            },
        )
    primary = directories[0]
    report, scores = _scores(primary, expected, signatures, checkpoint)
    contrasts = _contrasts(
        scores, variants, labels, np.concatenate(instance_ids), *_design(scans, offsets)
    )
    # Restrict AP to the same high-confidence returns from already eligible
    # scans. For coverage, keep each model's full-population strict cutoff.
    confident = masks["confident"]
    positive, predicted = pos[confident], native[confident]
    high = {}
    for name in ("primary", "appearance", "geometry", "no_geometry"):
        if name != "primary" and name not in variants:
            continue
        values = (scores if name == "primary" else variants[name])[confident]
        source = report if name == "primary" else contrasts[name]
        active = values > source["ceilings"]["10000"]["threshold"]
        false = active & ~positive
        high[name] = dict(
            AP=float(100 * _precision(values, positive)[2].mean())
            if positive.any()
            else None,
            detected=int((active & positive).sum()),
            false_alarms=int(false.sum()),
            false_by_prediction=np.bincount(
                predicted[false], minlength=len(groups)
            ).tolist(),
        )
    return dict(
        **expected,
        nearest_joint_template_counts=usage.tolist(),
        cohorts=population,
        high_confidence=dict(
            min_softmax=confidence_min, **population["confident"], models=high
        ),
        predicted_classes=classes,
        runs=runs,
        reference=primary.name,
        contrasts=contrasts,
        replay_seconds=replay_seconds,
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _contrasts(primary, variants, labels, instances, slices, weights):
    """Mechanism diagnostics on the same scans. No calibration or model selection."""
    positive = labels == 1
    primary_draws = _draws(primary, labels, slices, weights)
    controls = {}
    reference = {}
    for denom in (10000, 1000, 100):
        hits = np.flatnonzero(
            (primary > p.fpr_cutoff(primary, labels, denom))[positive]
        )
        reference[denom] = hits, np.unique(instances[hits][instances[hits] > 0])
    for name, score in variants.items():
        if not np.isfinite(score).all():
            raise ValueError(f"Nonfinite scores in {name}")
        metric = p.PointOODMetricsCalculator()
        metric.all_scores, metric.all_labels = [score], [labels]
        metrics = {k: float(v) for k, v in metric.compute_metrics().items()}
        estimates = _draws(score, labels, slices, weights)
        ceilings = {}
        for denom, (previous, prior) in reference.items():
            threshold = p.fpr_cutoff(score, labels, denom)
            active = score > threshold
            hits = np.flatnonzero(active[positive])
            ids = np.unique(instances[hits][instances[hits] > 0])
            ceilings[str(denom)] = dict(
                threshold=float(threshold),
                ties=int(np.count_nonzero((score == threshold) & ~positive)),
                alarms=int(active[~positive].sum()),
                detected=len(hits),
                instances=len(ids),
                points_vs_primary=_exchange(hits, previous),
                instances_vs_primary=_exchange(ids, prior, True),
            )
        if not np.allclose(
            [v[0] for v in estimates.values()],
            [metrics["AP"], 100 * ceilings["10000"]["detected"] / len(instances)],
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(f"Pooled estimate mismatch in {name}")
        controls[name] = dict(
            metrics=metrics,
            ceilings=ceilings,
            paired={"primary": _difference(estimates, primary_draws)},
            changed=int(np.count_nonzero(score != primary)),
            score_sha256=hashlib.sha256(score).hexdigest(),
        )
        print(name, metrics, flush=True)
    return controls
