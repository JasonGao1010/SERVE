"""Paired evaluation, fixed-weight interventions and normal-only mechanism studies."""

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import prepare as p
from spatial import Neighborhood, scan_iqr

SERVE = p.RUNS / "serve"
PAPER = p.RUNS / "recovery/paper/model.pt"
DEV = [tuple(map(int, row)) for row in np.loadtxt(p.ROOT / "assets/dev.txt", dtype=int)]
BUDGETS = (10_000, 1_000, 100)


def frame(key):
    x = np.frombuffer(p.read_bytes(*key), "<f4").reshape(-1, 4)
    y = np.frombuffer(p.read_bytes(*key, True), "<u4")
    label = p.unified_labels(y)
    eligible = p.in_range(x) & (label != 0)
    if np.count_nonzero((label == 2) & eligible) < 5:
        eligible[:] = False
    return x, y, eligible


def identity(label, index):
    ids = label >> 16
    return np.where(
        (ids > 0) & ((label & 65535) == 2), ids + 65536 * (index + 1), 0
    ).astype(np.int32)


def trace_frame(key):
    path = SERVE / "dev" / f"{key[0]}-{key[1]}.npz"
    x, y, eligible = frame(key)
    with np.load(path) as f:
        z = dict(f)
    slots = p.decode(x)
    np.testing.assert_array_equal(z["slots"], slots)
    if np.any(eligible & ~np.any(x[:, :3] != 0, axis=1)):
        raise ValueError("Labeled empty slot")
    return x[slots], y[slots], eligible[slots], z


def check_output(name, actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: mismatched shape {actual.shape} vs {expected.shape}")
    if not np.array_equal(actual, expected):
        count = int(np.count_nonzero(actual != expected))
        err = float(np.abs(actual.astype(np.float64) - expected).max())
        raise ValueError(f"{name}: {count} different values, max error {err}")


def interventions(z, xyz, q, workers):
    """Hold every upstream feature, point and normal calibration fixed."""
    h = Neighborhood(xyz, z["semantic"], workers)
    quant = q["score_quantiles"]

    def excess(values, stats):
        # Torch promotes a scalar quantile to the measurement dtype.
        x = torch.from_numpy(values)
        a = torch.from_numpy(stats)
        return ((x - a[3]) / (a[2] - a[0])).clamp(0, 1).numpy()

    for key, src, stats in [
        ("D", "joint_distance", quant[3]),
        ("E", "feature_error", q["neighbor_quantiles"]),
        ("C", "reference_surprise", q["conditional.quantiles"]),
        ("L", "shape_surprise", q["fine_support.quantiles"]),
    ]:
        check_output(key, excess(z[src], stats), z[key])
    sem = (z["ambiguity"] - quant[0, 1]) / (quant[0, 2] - quant[0, 0])
    radius = (z["appearance_radius"] - quant[1, 1]) / (quant[1, 2] - quant[1, 0])
    raw = sem + radius
    check_output("raw A", raw.astype(np.float32), z["raw_appearance_score"])
    centers, scales = q["range_centers"], q["range_scales"]
    a = h.appearance(raw, centers, scales)
    near = excess(z["geometry_distance"], quant[2])
    fine = excess(z["scale_error"], q["fine_quantiles"])
    g = np.maximum(near, fine)
    d, e, c, local = [z[k] for k in "DECL"]
    votes = d + np.maximum(np.maximum(e, c), local)
    m = h.median(votes)
    full = a + g + m
    for name, value in (
        ("A", a),
        ("G", g),
        ("interaction", m),
        ("score", full.astype(np.float32)),
    ):
        check_output(name, value, z[name])
    yield "full", full
    yield "ambiguity", z["ambiguity"]
    yield "radius", z["appearance_radius"]
    yield "A", a
    yield "G", g
    yield "A+G", a + g
    yield "D", h.median(d)
    yield "E", h.median(e.astype(np.float64))
    yield "C", h.median(c.astype(np.float64))
    yield "L", h.median(local.astype(np.float64))
    yield "M", m
    yield "no A", g + m
    yield "no G", a + m
    yield "no geometry bank", a + fine + m
    yield "no scale", a + near + m
    yield "no ambiguity", h.appearance(radius, centers, scales) + g + m
    yield "no radius", h.appearance(sem, centers, scales) + g + m
    scaled = raw / np.interp(h.distance, centers, scales)
    yield "no A space", scan_iqr(scaled) + g + m
    yield "no A median", scan_iqr(h.dilate(scaled)) + g + m
    med = h.median(scaled, same=False)
    yield "no A max", scan_iqr(med) + g + m
    yield "no A range", scan_iqr(h.dilate(h.median(raw, same=False))) + g + m
    yield "no scan IQR", h.dilate(med) + g + m
    yield "no M", a + g + votes
    yield "no class filter", a + g + h.median(votes, same=False)
    for name, parts in [
        ("D only", d),
        ("D+E", d + e),
        ("D+C", d + c),
        ("D+L", d + local),
        ("no D", np.maximum(np.maximum(e, c), local).astype(np.float64)),
        ("no E", d + np.maximum(c, local)),
        ("no C", d + np.maximum(e, local)),
        ("no L", d + np.maximum(c, e)),
    ]:
        yield name, a + g + h.median(parts)


def build_controls(workers):
    keys = [
        "score_quantiles",
        "fine_quantiles",
        "neighbor_quantiles",
        "conditional.quantiles",
        "fine_support.quantiles",
        "range_centers",
        "range_scales",
    ]
    state = torch.load(PAPER, map_location="cpu", weights_only=True)
    q = {k: state[k].numpy() for k in keys}
    origin = json.loads((SERVE / "dev/source.json").read_text())
    if origin["checkpoint"] != p.digest(PAPER) or origin["scans"] != p.digest(
        p.ROOT / "assets/dev.txt"
    ):
        raise ValueError("Trace does not match this reference population")

    def process(index):
        x, y, mask, z = trace_frame(DEV[index])
        if not mask.any():
            raise ValueError("Missing Dev scan")
        controls = {
            k: v[mask].astype(np.float32) for k, v in interventions(z, x[:, :3], q, 1)
        }
        truth = y[mask]
        conf = z["confidence"][mask]
        metadata = dict(
            positive=(truth & 65535) == 2,
            instance=identity(truth, index),
            slot=z["slots"][mask],
            semantic=z["semantic"][mask],
            raw=(truth & 65535).astype(np.uint16),
            confidence=conf,
            distance=np.linalg.norm(x[mask, :3], axis=1),
            drive=np.full(len(truth), DEV[index][0], np.int16),
        )
        metadata.update({k: z[k][mask].astype(np.float32) for k in "DECL"})
        return controls, metadata

    n = 18_904_679
    scores, meta = {}, {}
    start = time.monotonic()
    offset = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = batched(range(len(DEV)), 3 * workers)
        groups = (pool.map(process, batch) for batch in chunks)
        for i, (readouts, info) in enumerate(chain.from_iterable(groups)):
            stop = offset + len(info["slot"])
            for out, values in ((scores, readouts), (meta, info)):
                for k, v in values.items():
                    if k not in out:
                        out[k] = np.empty(n, dtype=v.dtype)
                    out[k][offset:stop] = v
            offset = stop
            if (i + 1) % 16 == 0:
                print(
                    f"Decomposed {i + 1}/{len(DEV)} frames in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    if offset != n or meta["positive"].sum() != 8450:
        raise ValueError("Dev population changed")
    return scores, meta


def operating(scores, positive, instance, anchor=None):
    """An integer inlier budget, a strict exceedance and no splitting of ties."""
    normal = scores[~positive]
    indices = [len(normal) - len(normal) // b - 1 for b in BUDGETS]
    normal.partition(indices)
    out = {}
    objects = instance[positive]
    for b, i in zip(BUDGETS, indices):
        cutoff = normal[i]
        hit = scores[positive] > cutoff
        ids = np.unique(objects[hit & (objects != 0)])
        alarms = scores > cutoff
        row = dict(
            threshold=float(cutoff),
            fp=int(np.count_nonzero(alarms & ~positive)),
            tp=int(hit.sum()),
            instances=int(len(ids)),
        )
        if row["fp"] > len(normal) // b:
            raise ArithmeticError("False alarm budget exceeded")
        if anchor is not None:
            base, limits = anchor
            other = base > limits[b]["threshold"]
            previous = other[positive]
            old = np.unique(objects[previous & (objects != 0)])
            row.update(
                gain=int((hit & ~previous).sum()),
                loss=int((previous & ~hit).sum()),
                new_fp=int((alarms & ~other & ~positive).sum()),
                removed_fp=int((other & ~alarms & ~positive).sum()),
                new_instances=np.setdiff1d(ids, old).tolist(),
                lost_instances=np.setdiff1d(old, ids).tolist(),
            )
        out[b] = row
    return out


def draws(drive):
    edges = np.r_[0, np.flatnonzero(np.diff(drive)) + 1, len(drive)]
    slices = [slice(i, j) for i, j in zip(edges, edges[1:])]
    count = len(slices)
    if len(np.unique(drive[edges[:-1]])) != count:
        raise ValueError("Non-contiguous drive")
    weights = np.vstack(
        [
            np.ones(count, dtype=np.int64),
            np.random.default_rng(206).multinomial(
                count, np.full(count, 1 / count), size=1000
            ),
        ]
    )
    return slices, weights


def bootstrap(scores, positive, slices, weights, instance=None, *, per_positive=None):
    """Exact pooled AP and strict recall in each whole-drive resample.

    Adapted from the fixed evaluator at 9a2ac34. Positive thresholds suffice for
    AP. Each represented drive can supply at most the entire false-alarm budget,
    so only its upper tail plus one pivot is needed to recover the strict cutoff.
    """
    levels, positions = np.unique(scores[positive], return_inverse=True)
    pos, neg, counts, total = [], [], [], []
    for g in slices:
        values = scores[g]
        truth = positive[g]
        pos.append(np.sort(values[truth]))
        neg.append(np.sort(values[~truth]))
        counts.append(
            np.bincount(np.searchsorted(levels, pos[-1]), minlength=len(levels))[::-1]
        )
        total.append(
            (
                len(values)
                - np.searchsorted(pos[-1], levels)
                - np.searchsorted(neg[-1], levels)
            )[::-1]
        )
    counts = np.asarray(counts, dtype=float)
    total = np.asarray(total, dtype=float)
    if per_positive is not None:
        # Descending cumulative counts include the whole tie at each positive score.
        precision = counts.sum(0).cumsum() / total.sum(0)
        per_positive[:] = precision[::-1][positions]
    ap = []
    for start in range(0, len(weights), 64):
        block = weights[start : start + 64]
        increments = block @ counts
        n = block @ total
        precision = np.divide(
            increments.cumsum(axis=1), n, out=np.zeros_like(n), where=n > 0
        )
        ap.append(100 * (increments * precision).sum(1) / increments.sum(1))
    sizes = np.array([len(x) for x in neg])
    budgets = (weights @ sizes) // 10000
    tails = [x[-int(budgets.max()) - 1 :] for x in neg]
    thresholds = np.unique(np.concatenate(tails))
    above = np.stack(
        [len(v) - np.searchsorted(v, thresholds, side="right") for v in tails]
    )
    lo = np.zeros(len(weights), dtype=np.int64)
    hi = np.full_like(lo, len(thresholds) - 1)
    while (lo < hi).any():
        mid = (lo + hi) // 2
        fp = (above[:, mid].T * weights).sum(1)
        hi = np.where(fp <= budgets, mid, hi)
        lo = np.where(fp > budgets, mid + 1, lo)
    tp = np.stack(
        [len(v) - np.searchsorted(v, thresholds[lo], side="right") for v in pos]
    )
    recall = 100 * (tp.T * weights).sum(1) / (weights @ np.array([len(x) for x in pos]))
    result = [np.concatenate(ap), recall]
    if instance is not None:
        objects = []
        for sl in slices:
            hit = positive[sl] & (instance[sl] > 0)
            _, labels = np.unique(instance[sl][hit], return_inverse=True)
            best = np.full(labels.max(initial=-1) + 1, -np.inf, np.float32)
            np.maximum.at(best, labels, scores[sl][hit])
            objects.append(np.sort(best))
        support = np.array([len(v) for v in objects])
        found = np.stack(
            [len(v) - np.searchsorted(v, thresholds[lo], side="right") for v in objects]
        )
        result.append(100 * (found.T * weights).sum(1) / (weights @ support))
    return np.column_stack(result)


def paired(candidate, reference):
    delta = candidate - reference
    return {
        name: dict(
            difference=float(x[0]),
            interval=np.quantile(x[1:], [0.025, 0.5, 0.975]).tolist(),
        )
        for name, x in zip(("AP", "strict_recall", "instance_recall"), delta.T)
    }


def official(scores, positive):
    calculator = p.PointOODMetricsCalculator()
    calculator.all_scores = [scores]
    calculator.all_labels = [positive.astype(np.int8)]
    values = {k: float(v) for k, v in calculator.compute_metrics().items()}
    result = p.rank_check(scores, positive)
    if any(abs(values[k] - result[k]) > 1e-9 for k in result):
        raise ArithmeticError("Official and independent pooled metrics disagree")
    return values


def report(scores, meta):
    y, ids = meta["positive"], meta["instance"]
    slices, w = draws(meta["drive"])
    base = scores["full"]
    metrics = official(base, y)
    limits = operating(base, y, ids)
    resamples = bootstrap(base, y, slices, w)
    if abs(metrics["AP"] - 45.66907299270097) > 1e-9 or (
        limits[10000]["tp"],
        limits[10000]["instances"],
    ) != (3556, 105):
        raise ValueError("Original Dev metrics differ from the archive")
    result = dict(
        scans=len(DEV),
        drives=len(slices),
        points=len(y),
        positive=int(y.sum()),
        objects=int(len(np.unique(ids[ids > 0]))),
        label_counts={
            str(k): int(v) for k, v in zip(*np.unique(meta["raw"], return_counts=True))
        },
        metrics=metrics,
        readouts={},
    )
    for name, x in scores.items():
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid point score")
        row = p.rank_check(x, y)
        ops = operating(x, y, ids, (base, limits))
        draws_x = resamples if name == "full" else bootstrap(x, y, slices, w)
        np.testing.assert_allclose(
            draws_x[0], [row["AP"], 100 * ops[10000]["tp"] / y.sum()], atol=1e-9, rtol=0
        )
        row.update(ceilings=ops, paired=paired(draws_x, resamples))
        result["readouts"][name] = row
        strict = ops[10000]
        print(
            f"{name:20} AP {row['AP']:.5f}, strict {strict['tp']} points, {strict['instances']} objects",
            flush=True,
        )
    return result


def errors(scores, meta, report):
    y = meta["positive"]
    ids = meta["instance"]
    observed = np.unique(ids[ids > 0])
    rows = report["readouts"]

    def alarm(k):
        return scores[k] > rows[k]["ceilings"][10000]["threshold"]

    full = alarm("full")
    filters = dict(
        strict_hit=full & y,
        strict_miss=~full & y,
        false_positive=full & ~y,
        host_confident=(meta["confidence"] >= 0.95) & y,
    )
    diagnostic = {}
    for key, mask in filters.items():
        diagnostic[key] = dict(
            points=int(mask.sum()),
            strict_hits=int((mask & full).sum()),
            confidence=np.quantile(meta["confidence"][mask], [0.1, 0.5, 0.9]).tolist()
            if mask.any()
            else [],
            range_m=np.quantile(meta["distance"][mask], [0.1, 0.5, 0.9]).tolist()
            if mask.any()
            else [],
            predicted=np.bincount(meta["semantic"][mask], minlength=19).tolist(),
            support={k: int(np.count_nonzero(meta[k][mask] > 0)) for k in "DECL"},
            exceeded={
                k: int(np.count_nonzero(mask & alarm(k))) for k in ("A", "G", "M")
            },
        )
    # Source of detections at matched global budgets. Standalone branch
    # thresholds differ from the full cutoff. These sets measure overlap only.
    bits = sum(
        (1 << i) * alarm(k).astype(np.int8) for i, k in enumerate(("A", "G", "M"))
    )
    diagnostic["overlap_AGM"] = dict(
        all_positive=np.bincount(bits[y], minlength=8).tolist(),
        full_detected=np.bincount(bits[full & y], minlength=8).tolist(),
        false_alarms=np.bincount(bits[full & ~y], minlength=8).tolist(),
    )
    diagnostic["unknown_without_id"] = int((y & (ids == 0)).sum())
    keep = np.flatnonzero(y)
    objects = []
    before = {
        k: alarm(k)[keep] for k in ("A", "A+G", "D only", "D+C", "D+E", "no M", "full")
    }
    for oid in observed:
        select = ids[keep] == oid
        idx = keep[select]
        best = idx[scores["full"][idx].argmax()]
        objects.append(
            dict(
                file=DEV[int(oid) // 65536 - 1],
                instance=int(oid % 65536),
                points=len(idx),
                hit={k: int(x[select].sum()) for k, x in before.items()},
                slot=int(meta["slot"][best]),
                best=float(scores["full"][best]),
                distance=float(meta["distance"][best]),
                confidence=float(meta["confidence"][best]),
                predicted=int(meta["semantic"][best]),
                parts={k: float(scores[k][best]) for k in ("A", "G", "M")},
            )
        )
    diagnostic["unrecovered"] = sum(r["hit"]["full"] == 0 for r in objects)
    diagnostic["size"] = {}
    for low, high in [(1, 5), (5, 20), (20, 100), (100, 10**9)]:
        group = [r for r in objects if low <= r["points"] < high]
        diagnostic["size"][str(low)] = dict(
            objects=len(group),
            hits={k: sum(r["hit"][k] > 0 for r in group) for k in before},
        )
    diagnostic["objects"] = objects
    return diagnostic


def diagnose():
    """Bound possible recoveries at fixed cutoffs and check failure strata."""
    report = json.loads((SERVE / "ablation.json").read_text())
    ops = report["readouts"]["full"]["ceilings"]
    limits = {key: row["threshold"] for key, row in ops.items()}
    config = json.loads((PAPER.parent / "config.json").read_text())
    limits["normal"] = config["normal_score_cutoff"]["threshold"]
    chunks = []
    for i, key in enumerate(DEV):
        x, y, mask, z = trace_frame(key)
        # Keep all positives and enough negatives to count all alerts.
        selected = mask & (((y & 65535) == 2) | (z["score"] > min(limits.values())))
        raw = y[selected]
        block = {
            k: z[k][selected]
            for k in [
                "A",
                "G",
                "interaction",
                "score",
                "semantic",
                "confidence",
                "slots",
                *"DECL",
            ]
        }
        block.update(
            unknown=(raw & 65535) == 2,
            instance=identity(raw, i),
            drive=np.full(len(raw), key[0]),
            distance=np.linalg.norm(x[selected, :3], axis=1),
        )
        chunks.append(block)
    z = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    pos = z["unknown"]
    high = z["confidence"] >= 0.95
    obj = z["instance"]
    _, index, count = np.unique(obj, return_inverse=True, return_counts=True)
    size = np.digitize(count[index], [5, 20, 100])
    bands = np.digitize(z["distance"], [10.0, 20.0, 35.0])
    active = sum((1 << i) * (z[k] > 0).astype(np.int8) for i, k in enumerate("ECL"))
    limits_a = (z["A"] + 3).astype(np.float32)
    limits_ag = (z["A"] + z["G"] + 2).astype(np.float32)
    if np.any(z["score"] > limits_ag) or np.any(limits_ag > limits_a):
        raise ArithmeticError("Violates the deployed upper bound")
    result = {}
    for label, cut in limits.items():
        hit = z["score"] > cut
        tp, fp = int((hit & pos).sum()), int((hit & ~pos).sum())
        if label in ops and (tp, fp) != (ops[label]["tp"], ops[label]["fp"]):
            raise ValueError("Cutoff mismatch")

        def cohort(mask):
            return dict(
                n=int(mask.sum()),
                hits=int((mask & hit).sum()),
                bounded_by_A=int((mask & (limits_a <= cut)).sum()),
                bounded_by_AG=int((mask & (limits_ag <= cut)).sum()),
                active_ECL=np.bincount(active[mask], minlength=8).tolist(),
            )

        cases = {
            name: cohort(mask)
            for name, mask in [
                ("unknown", pos),
                ("confident", pos & high),
                ("other", pos & ~high),
                ("correct", pos & hit),
                ("false", ~pos & hit),
                ("miss", pos & ~hit),
            ]
        }
        for k in range(4):
            cases[f"size{k}"] = cohort(pos & (obj != 0) & (size == k))
            cases[f"range{k}"] = cohort(pos & (bands == k))
        for drive in np.unique(z["drive"]):
            cases[f"drive{drive}"] = cohort(pos & (z["drive"] == drive))
        # Standardize the other-confidence group to the confident group
        # within shared drive, object-size and range strata. Descriptive only.
        shared = []
        stratum = z["drive"] * 16 + size * 4 + bands
        for group in np.unique(stratum[pos & high & (obj != 0)]):
            member = pos & (obj != 0) & (stratum == group)
            hi = member & high
            lo = member & ~high
            if lo.any():
                shared.append(
                    [
                        int(group),
                        int(hi.sum()),
                        int(lo.sum()),
                        int((hi & hit).sum()),
                        int((lo & hit).sum()),
                    ]
                )
        if not shared:
            raise ValueError("No overlapping confidence strata")
        _, n, m, a, b = np.asarray(shared).T
        result[label] = dict(
            cutoff=cut,
            tp=tp,
            fp=fp,
            cohorts=cases,
            shared=shared,
            matched=dict(
                confident=int(n.sum()),
                others=int(m.sum()),
                strata=len(n),
                recall_confident=float(a.sum() / n.sum()),
                recall_others=float((n * b / m).sum() / n.sum()),
            ),
        )
    cases = json.loads((SERVE / "diagnostics.json").read_text())["objects"]
    result["cases"] = {}
    for name, predicate in [
        ("miss", lambda h: not h["full"]),
        ("recover", lambda h: h["D+C"] and not h["D only"]),
        ("lose", lambda h: h["D only"] and not h["D+C"]),
    ]:
        cohort = [r for r in cases if predicate(r["hit"])]
        if not cohort:
            result["cases"][name] = None
            continue
        case = max(cohort, key=lambda r: r["points"])
        i = DEV.index(tuple(case["file"]))
        mask = obj == ((i + 1) * 65536 + case["instance"])
        numeric = ["A", "G", "interaction", "score", "distance", "confidence", *"DECL"]
        result["cases"][name] = dict(
            **case,
            cohort=len(cohort),
            quantiles={
                k: np.quantile(z[k][mask], [0.1, 0.5, 0.9]).tolist() for k in numeric
            },
            predicted_counts=np.bincount(z["semantic"][mask], minlength=19).tolist(),
        )
    p.write_json(SERVE / "limits.json", result)


def write_table(result):
    """Compact public record of all planned contrasts. Full slot IDs remain local."""
    rows = []
    for name, value in result["readouts"].items():
        row = dict(readout=name, AP=value["AP"], AUROC=value["AUROC"])
        for metric, change in value["paired"].items():
            row[metric + "_delta"] = change["difference"]
            row[metric + "_low"], _, row[metric + "_high"] = change["interval"]
        for b, values in value["ceilings"].items():
            for field in (
                "fp",
                "tp",
                "instances",
                "gain",
                "loss",
                "new_fp",
                "removed_fp",
                "new_instances",
                "lost_instances",
            ):
                x = values[field]
                row[f"{field}_{b}"] = len(x) if isinstance(x, list) else x
        rows.append(row)
    with (p.ROOT / "assets/ablation.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


OBSERVED = p.RUNS / "atg/dev"
ADDITIVE = OBSERVED.parent / "additive"


def dev_version():
    import train

    return dict(
        train.sensor_version(Neighborhood, scan_iqr),
        scans=p.digest(p.ROOT / "assets/dev.txt"),
    )


def observation_path(key):
    folder = OBSERVED.parent / "operating" if key[0] == 201 else OBSERVED
    return folder / f"{key[0]}-{key[1]}.pt"


def save_observation(key, trace, version):
    import train

    fields = (
        *train.INPUTS,
        "tokens0",
        "tokens1",
        "index0",
        "index1",
        "A",
        "G",
        "D",
        "semantic",
        "confidence",
        "probability",
        "scaled",
    )
    data = {k: trace[k].cpu() for k in fields}
    data["slots"] = torch.from_numpy(trace["slots"])
    meta = dict(key=key, version=version, source=p.STU_RECORDS[key][1])
    train.disk_save(dict(meta=meta, data=data), observation_path(key))


def observation(key, xyzi, version):
    obs = torch.load(
        observation_path(key), map_location="cpu", weights_only=True, mmap=True
    )
    if obs["meta"] != dict(key=key, version=version, source=p.STU_RECORDS[key][1]):
        raise ValueError(f"Stale measurement cache {key}")
    data = obs["data"]
    slots = data.pop("slots").numpy()
    check_output("cached slots", slots, p.decode(xyzi))
    space = Neighborhood(xyzi[slots, :3], data["semantic"].numpy())
    return slots, {k: v.cuda() for k, v in data.items()}, space


def check_trace(key, trace):
    with np.load(SERVE / "dev" / f"{key[0]}-{key[1]}.npz") as reference:
        for name, expected in reference.items():
            x = trace[name]
            if isinstance(x, torch.Tensor):
                x = x.cpu().numpy()
            check_output(f"{key} {name}", x, expected)
    for name in ("a_change", "g_change", "U"):
        if torch.count_nonzero(trace[name]):
            raise ArithmeticError(f"Nonzero initial {name} for {key}")


@torch.inference_mode()
def verify():
    """Compare native outputs in order, with full branch checks on Dev-192."""
    import train

    model = train.FrozenATG(train.INITIAL)
    directory = train.INITIAL.parent
    OBSERVED.mkdir(exist_ok=True)
    scores = np.load(SERVE / "scores.npy", mmap_mode="r")
    version = dev_version()
    source = dict(
        features=version,
        detector=p.digest(train.__file__),
        reference=p.digest(SERVE / "scores.npy"),
    )
    path = directory / "parity.json"
    state = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            source=source,
            scans=0,
            dev=0,
            actual=0,
            dev_returns=0,
            slots=0,
            alarms=0,
            seconds=0.0,
        )
    )
    if source != state["source"]:
        raise ValueError("Different model or reference for interrupted parity check")
    if not all(
        observation_path(k).is_file()
        for k in p.VALIDATION[: state["scans"]]
        if k in DEV
    ):
        raise FileNotFoundError("Missing previously checked development features")
    # The untrained additive control shares every measured input and spatial
    # relation. Export it alongside the comparison, before any fitting.
    ADDITIVE.mkdir(exist_ok=True)
    final = ADDITIVE / "scores.npy"
    if state["scans"] == len(p.VALIDATION) and final.exists():
        print(state, flush=True)
        return
    partial = ADDITIVE / "scores.partial.npy"
    p.disk_check(
        165_000_000 * (len(DEV) - state["dev"]) + 4 * (len(scores) - state["slots"])
    )
    summed = np.lib.format.open_memmap(
        partial, "r+" if state["scans"] else "w+", dtype="<f4", shape=scores.shape
    )
    start = time.monotonic()
    elapsed = state["seconds"]
    cutoff = json.loads((PAPER.parent / "config.json").read_text())[
        "normal_score_cutoff"
    ]["threshold"]
    for i in range(state["scans"], len(p.VALIDATION)):
        key = p.VALIDATION[i]
        x = np.frombuffer(p.read_bytes(*key), "<f4").reshape(-1, 4)
        dev = key in DEV
        z = {}
        prediction = model.predict(x, trace=z)
        offset = state["slots"]
        expected = scores[offset : offset + len(x)]
        if dev:
            check_trace(key, z)
        check_output(
            f"raw export {key}", prediction.view(np.uint32), expected.view(np.uint32)
        )
        check_output(f"normal alarms {key}", prediction > cutoff, expected > cutoff)
        _, extra = train.readout(z, z["space"], "additive")
        vector = np.zeros_like(prediction)
        vector[z["slots"]] = extra
        summed[offset : offset + len(x)] = vector
        if dev:
            save_observation(key, z, version)
            state["dev"] += 1
            state["dev_returns"] += len(z["slots"])
        state["actual"] += len(z["slots"])
        del z
        state["slots"] += len(x)
        state["scans"] += 1
        state["alarms"] += int((prediction > cutoff).sum())
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(p.VALIDATION):
            state["seconds"] = elapsed + time.monotonic() - start
            state["peak_gpu_bytes"] = max(
                state.get("peak_gpu_bytes", 0), torch.cuda.max_memory_allocated()
            )
            summed.flush()
            p.write_json(path, state)
            if (i + 1) % 200 == 0:
                p.disk_check(165_000_000 * (len(DEV) - state["dev"]))
            print(
                f"Exact {i + 1}/{len(p.VALIDATION)}, {state['dev']} traces, "
                f"{state['seconds']:.1f}s, peak {state['peak_gpu_bytes'] / 1e9:.2f} GB",
                flush=True,
            )
    if state["slots"] != len(scores) or state["dev"] != len(DEV):
        raise ValueError("Incomplete comparison")
    del summed
    partial.replace(final)
    print(state, flush=True)


@torch.inference_mode()
def submission():
    """Audit the converted initializer against archived raw outputs. Never load labels."""
    from collections import defaultdict
    from pathlib import Path
    from zipfile import ZipFile
    import train

    archive = p.STU / "serve-3af591b/SERVE-3af591b-STU-point.zip"
    manifest = p.STU / "manifests/test_acquisition.json"
    if (
        p.digest(manifest)
        != "562ce78dfef4bbdc81c97a77ed5e7975202adc9b777cba51f6e52ef56347e531"
    ):
        raise ValueError("The historical export used another inventory")
    if (
        p.digest(archive)
        != "51d6d842e2a3b5e626d3893cf295789ae635bb7e2b454f75b0f1d0c7b32c4506"
    ):
        raise ValueError("The archived submission changed")
    groups = defaultdict(list)
    for row in json.loads(manifest.read_text())["file_manifest"]:
        path = Path(row["path"])
        if path.parent.name == "velodyne" and path.suffix == ".bin":
            groups[path.parent.parent.name].append((path, row["sha256"]))
    if len(groups) != 51 or sum(map(len, groups.values())) != 14608:
        raise ValueError("Wrong inventory")
    model = train.FrozenATG(train.INITIAL)
    result = dict(scans=0, slots=0, returns=0, different=0, members=[])
    start = time.monotonic()
    with ZipFile(archive) as z:
        for drive, scans in sorted(groups.items()):
            path, digest = sorted(scans)[len(scans) // 2]
            if p.digest(p.STU / path) != digest:
                raise ValueError(f"Different input for {path}")
            xyzi = np.fromfile(p.STU / path, dtype="<f4").reshape(-1, 4)
            predicted = model.predict(xyzi)
            name = f"{drive}/{path.stem}.txt"
            with z.open(name) as stream:
                expected = np.loadtxt(stream, comments=None, ndmin=1).astype(np.float32)
            if expected.shape != predicted.shape:
                raise ValueError(f"Different slot count for {name}")
            diff = int(
                np.count_nonzero(predicted.view(np.uint32) != expected.view(np.uint32))
            )
            result["scans"] += 1
            result["slots"] += len(xyzi)
            result["returns"] += len(p.decode(xyzi))
            result["different"] += diff
            result["members"].append(dict(name=name, different=diff))
            if result["scans"] % 10 == 0:
                print(
                    f"Archived scores {result['scans']}/51, differences {result['different']}",
                    flush=True,
                )
    result["seconds"] = time.monotonic() - start
    p.write_json(train.INITIAL.parent / "submission.json", result)
    print({k: v for k, v in result.items() if k != "members"}, flush=True)


def load_sensor_match(detector, path):
    import train

    weights, net, _ = train.load_model(path)
    original = detector.sensor.weights
    if weights.keys() != original.keys() or not all(
        torch.equal(weights[k], original[k]) for k in weights
    ):
        raise ValueError("Changed sensor requires fresh measurements")
    return net


class ForecastStudy:
    """Matched query changes on one set of inherited measurements."""

    outputs = ("paired", "regions")
    anchors = ("paper", "additive")
    extra = ("context", "context-max")
    primary = [
        ("additive", "paper"),
        ("context-max", "paper"),
        ("context", "additive"),
        ("context", "paper"),
        ("context", "context-max"),
        ("paired", "context"),
        ("paired", "additive"),
        ("paired", "paper"),
        ("regions", "paired"),
        ("regions", "additive"),
        ("regions", "paper"),
    ]
    pairs = [
        ("additive", "paper"),
        ("context-max", "paper"),
        ("paired-max", "context-max"),
        ("context", "additive"),
        ("paired", "context"),
        ("paired", "permuted"),
        ("paired", "additive"),
        ("paired", "paper"),
        ("appearance-region", "paired"),
        ("joint-region", "paired"),
        ("fixed-region", "additive"),
        ("regions", "paired"),
        ("regions", "individual"),
        ("regions", "fixed-region"),
        ("regions", "additive"),
        ("regions", "paper"),
    ]

    def __init__(self):
        import train

        self.output = train.PAIRED
        self.detector = train.FrozenATG(train.INITIAL)
        self.initial = self.detector.network
        self.fitted, self.other = [
            load_sensor_match(self.detector, self.output / f"{name}.pt")
            for name in ("aligned", "permuted")
        ]
        self.regions = {}
        for name in ("attention", "individual"):
            model = load_sensor_match(self.detector, train.REGIONS / f"{name}.pt")
            train.check_region_parent(model, self.fitted)
            self.regions[name] = model.region

    def readouts(self, data, space, xyzi):
        import train

        def predict(net, modes):
            data.update(train.support(net, data))
            return {k: train.readout(data, space, mode)[1] for k, mode in modes.items()}

        scores = predict(
            self.initial, {"paper": "paired-maximum", "additive": "additive"}
        )
        region = self.regions["attention"].memberships(data, xyzi, space)
        adapted = train.pool_appearance(data["scaled"], region, space)
        scores["fixed-region"] = train.readout(
            dict(data, A=adapted), space, "additive", region
        )[1]
        scores.update(predict(self.other, {"permuted": "paired"}))
        scores.update(
            predict(
                self.fitted,
                {
                    "context-max": "maximum",
                    "paired-max": "paired-maximum",
                    "context": "additive",
                    "paired": "paired",
                },
            )
        )
        changed = dict(data, A=adapted)
        scores["appearance-region"] = train.readout(changed, space, "paired")[1]
        scores["joint-region"] = train.readout(data, space, "paired", region)[1]
        scores["regions"] = train.readout(changed, space, "paired", region)[1]
        individual = self.regions["individual"].memberships(data, xyzi, space)
        point = train.pool_appearance(data["scaled"], individual, space)
        scores["individual"] = train.readout(
            dict(data, A=point), space, "paired", individual
        )[1]
        return scores


class SharedStudy:
    """Compare coupling at identical weights and after matched independent fitting."""

    outputs = ("shared", "independent", "shared-hard")
    extra = ("uncoupled",)
    anchors = ("paper", "additive", "context", "paired", "regions")
    primary = [
        ("shared", "paper"),
        ("shared", "additive"),
        ("shared", "context"),
        ("shared", "paired"),
        ("shared", "regions"),
        ("shared", "independent"),
        ("shared", "shared-hard"),
        ("shared-hard", "additive"),
        ("shared-hard", "context"),
        ("independent", "additive"),
        ("shared", "uncoupled"),
    ]
    pairs = primary + [
        ("shared-hard", "independent-hard"),
        ("shared-max", "paper"),
        ("shared-hard", "shared-max"),
    ]

    def __init__(self):
        import train

        self.output = train.SHARED
        self.detector = train.FrozenATG(train.INITIAL)
        self.old = load_sensor_match(self.detector, train.REGIONS / "attention.pt")
        self.shared, self.independent = [
            load_sensor_match(self.detector, self.output / f"{k}.pt")
            for k in ("shared", "independent")
        ]

    def readouts(self, data, space, xyzi):
        import train

        def score(
            network, *, hard=None, learned=None, condition=None, spatial_mode="additive"
        ):
            options = {} if condition is None else dict(condition=condition)
            batch = dict(data, **train.support(network, data, **options))
            if hard:
                for name, mode in hard.items():
                    scores[name] = train.readout(batch, space, mode)[1]
            if learned:
                scores[learned] = self.detector.pool(
                    batch, xyzi, space, network.region, mode=spatial_mode
                )[1]

        scores = {}
        score(
            self.detector.network,
            hard={"paper": "paired-maximum", "additive": "additive"},
        )
        score(
            self.old,
            hard={"context": "additive", "paired": "paired"},
            learned="regions",
            spatial_mode="paired",
        )
        score(
            self.shared,
            hard={"shared-hard": "additive", "shared-max": "maximum"},
            learned="shared",
        )
        score(
            self.independent,
            hard={"independent-hard": "additive"},
            learned="independent",
        )
        score(self.shared, learned="uncoupled", condition=False)
        return scores


class RetentionStudy:
    """Compare the original hard neighborhood, learned retention and two interventions."""

    outputs = ("retention", "constant", "fixed-set", "retention-hard")
    anchors = ("paper", "additive", "context", "shared")
    extra = ()
    primary = [
        ("retention", "paper"),
        ("retention", "additive"),
        ("retention", "context"),
        ("retention", "shared"),
        ("retention", "constant"),
        ("retention", "fixed-set"),
        ("retention", "retention-hard"),
        ("constant", "fixed-set"),
    ]
    pairs = primary + [("retention-max", "paper"), ("retention-hard", "retention-max")]

    def __init__(self):
        import train

        self.output = train.RETENTION
        self.detector = train.FrozenATG(train.INITIAL)
        self.context = load_sensor_match(self.detector, train.PAIRED / "aligned.pt")
        self.shared = load_sensor_match(self.detector, train.SHARED / "shared.pt")
        self.net = load_sensor_match(self.detector, self.output / "retention.pt")

    def readouts(self, data, space, xyzi):
        import train

        batch = dict(data, **train.support(self.detector.network, data))
        scores = {
            "paper": train.readout(batch, space, "paired-maximum")[1],
            "additive": train.readout(batch, space, "additive")[1],
        }
        batch = dict(data, **train.support(self.context, data))
        scores["context"] = train.readout(batch, space, "additive")[1]
        batch = dict(data, **train.support(self.shared, data))
        scores["shared"] = self.detector.pool(
            batch, xyzi, space, self.shared.region, mode="additive"
        )[1]
        batch = dict(data, **train.support(self.net, data))
        scores["retention-hard"] = train.readout(batch, space, "additive")[1]
        scores["retention-max"] = train.readout(batch, space, "maximum")[1]
        scores["retention"] = self.detector.pool(
            batch, xyzi, space, self.net.region, mode="additive"
        )[1]
        for name in self.net.controls:
            changed = dict(data, **train.support(self.net, data, control=name))
            check_output(
                "fixed region message",
                changed["region_context"].cpu().numpy(),
                batch["region_context"].cpu().numpy(),
            )
            scores[name] = self.detector.pool(
                changed, xyzi, space, self.net.region, mode="additive"
            )[1]
        return scores


class EnergyStudy:
    """Use matched frozen predictions as comparators, never as inputs to a trained score."""

    anchors = ("paper", "additive", "context")
    extra = ()

    def __init__(self, *, deploy):
        import train

        self.output = train.ENERGY
        self.outputs = tuple(
            name
            for name in ("energy", "decoder")
            if json.loads((self.output / f"{name}.json").read_text())["selected"] > 0
        )
        if not self.outputs:
            raise ValueError(
                "Both normal fits retained the already evaluated additive state"
            )
        self.primary = [(name, base) for name in self.outputs for base in self.anchors]
        if len(self.outputs) == 2:
            self.primary.append(self.outputs)
        self.pairs = self.primary
        if deploy:
            self.models = {
                k: train.ATGFormer.load(self.output / f"{k}.pt") for k in self.outputs
            }
            self.detector = train.FrozenATG(train.INITIAL)
            self.context = load_sensor_match(self.detector, train.PAIRED / "aligned.pt")

    def readouts(self, data, space, xyzi, *, semantics=None):
        import train

        outputs = {}
        for k, net in self.models.items():
            trace = {} if semantics is not None else None
            outputs[k] = net(xyzi, trace=trace).cpu().numpy()
            if semantics is not None:
                semantics[k] = trace["energy"].argmin(1).cpu().numpy()
            del trace
        initial = dict(data, **train.support(self.detector.network, data))
        outputs["paper"] = train.readout(initial, space, "paired-maximum")[1]
        outputs["additive"] = train.readout(initial, space, "additive")[1]
        fitted = dict(data, **train.support(self.context, data))
        outputs["context"] = train.readout(fitted, space, "additive")[1]
        return outputs


def calibrate(study, version):
    """Fit one full-scan cutoff per readout, independently of the branch quantiles."""
    import train

    p.disk_check(4_500_000_000)
    folder = observation_path(train.OPERATING[0]).parent
    folder.mkdir(exist_ok=True)
    samples = {}
    for i, key in enumerate(train.OPERATING):
        x = np.frombuffer(p.read_bytes(*key), "<f4").reshape(-1, 4)
        y = np.frombuffer(p.read_bytes(*key, True), "<u4")
        target = p.unified_labels(y)
        if len(x) != 131072 or np.any(target == 2):
            raise ValueError("Unexpected operating sample")
        if not observation_path(key).exists():
            trace = {}
            study.detector.predict(x, trace=trace)
            save_observation(key, trace, version)
            del trace
        slots, data, space = observation(key, x, version)
        valid = p.in_range(x[slots]) & (target[slots] == 1)
        scores = study.readouts(data, space, x[slots])
        for k, v in scores.items():
            samples.setdefault(k, []).append(v[valid])
        if (i + 1) % 8 == 0:
            p.disk_check(150_000_000 * (len(train.OPERATING) - i - 1))
            print(f"Calibrated {i + 1}/{len(train.OPERATING)} normal scans", flush=True)
    result = {}
    for k, chunks in samples.items():
        v = np.concatenate(chunks)
        if len(v) != 2304711 or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Invalid operating sample")
        cutoff = float(np.quantile(v, 0.99, method="higher"))
        result[k] = dict(
            threshold=cutoff, normal=len(v), flagged=int((v > cutoff).sum())
        )
    if result["paper"]["threshold"] != 3.386042833328247:
        raise ValueError(f"Original normal operating point changed: {result['paper']}")
    p.write_json(study.output / "calibration.json", result)
    return result


def normal_panel(study, cuts, keys):
    """Test fixed thresholds. Count known semantic mistakes as inliers too."""
    n = np.zeros(p.CLASSES, np.int64)
    wrong = np.zeros_like(n)
    flagged = {k: np.zeros_like(n) for k in cuts}
    errors = {k: np.zeros_like(n) for k in cuts}
    frames = []
    for key in keys:
        x, slots, c, _, source, _, _ = p.normal_scan(*key)
        z = {}
        study.detector.predict(x, trace=z)
        if len(z["slots"]) != len(x):
            raise ValueError("Unexpected empty point in transfer input")
        valid = c >= 0
        misclassified = valid & (c != z["semantic"].cpu().numpy())
        n += np.bincount(c[valid], minlength=p.CLASSES)
        wrong += np.bincount(c[misclassified], minlength=p.CLASSES)
        other = np.zeros_like(valid)
        if key[0] == 201:
            packed = np.frombuffer(p.read_bytes(*key, True), "<u4")[slots]
            normal = p.in_range(x) & (p.unified_labels(packed) == 1)
            if np.any(valid & ~normal):
                raise ValueError("Mapped return outside STU inliers")
            other = normal & ~valid
        frame = dict(
            frame=key[1],
            source=source,
            known=int(valid.sum()),
            untyped=int(other.sum()),
            alarms={},
            extra={},
        )
        updated = {}
        if isinstance(study, EnergyStudy):
            outputs = study.readouts(z, z["space"], x, semantics=updated)
            frame["updated_errors"] = {}
        else:
            outputs = study.readouts(z, z["space"], x)
        if outputs.keys() != cuts.keys():
            raise ValueError("Readout thresholds changed")
        for name, score in outputs.items():
            if len(score) != len(valid) or not np.isfinite(score).all():
                raise ValueError("Incomplete external scores")
            alarm = score > cuts[name]["threshold"]
            hit = alarm & valid
            frame["extra"][name] = int((alarm & other).sum())
            flagged[name] += np.bincount(c[hit], minlength=p.CLASSES)
            errors[name] += np.bincount(c[hit & misclassified], minlength=p.CLASSES)
            frame["alarms"][name] = int(hit.sum())
            if name in updated:
                current = valid & (updated[name] != c)
                frame["updated_errors"][name] = dict(
                    wrong=int(current.sum()),
                    false_on_wrong=int((hit & current).sum()),
                    gained=int((misclassified & ~current).sum()),
                    lost=int((current & ~misclassified).sum()),
                )
        frames.append(frame)
        if len(frames) % 8 == 0:
            print(f"Normal sequence {key[0]} {len(frames)}/{len(keys)}", flush=True)
    result = dict(
        known=n.tolist(),
        misclassified=wrong.tolist(),
        frames=frames,
        readouts={},
        untyped=sum(row["untyped"] for row in frames),
    )
    for name, alarms in flagged.items():
        present = n > 0
        other = sum(row["extra"][name] for row in frames)
        result["readouts"][name] = dict(
            untyped=other,
            overall_fpr=100
            * float((alarms.sum() + other) / (n.sum() + result["untyped"])),
            alarms=alarms.tolist(),
            errors=errors[name].tolist(),
            fpr=100 * float(alarms.sum() / n.sum()),
            macro_fpr=100 * float((alarms[present] / n[present]).mean()),
            error_fpr=100 * float(errors[name].sum() / wrong.sum()),
            correct_fpr=100 * float((alarms - errors[name]).sum() / (n - wrong).sum()),
        )
    return result


def transfer(study, cuts):
    from train import normal_partitions

    result = normal_panel(study, cuts, normal_partitions()["transfer"])
    if sum(result["known"]) != 2828996:
        raise ValueError("Normal transfer population changed")
    p.write_json(study.output / "transfer.json", result)


def alarm_contrasts(blocks, names):
    """Paired rates for whole drives, or blocks of four files on a single drive."""
    count = len(blocks)
    draws = np.random.default_rng(206).multinomial(
        count, np.full(count, 1 / count), size=1000
    )
    totals = np.array(
        [sum(row["known"] + row["untyped"] for row in block) for block in blocks]
    )
    totals_drawn = draws @ totals
    rates = {}
    for name in names:
        flagged = np.array(
            [
                sum(row["alarms"][name] + row["extra"][name] for row in block)
                for block in blocks
            ]
        )
        rates[name] = (
            100 * np.r_[flagged.sum() / totals.sum(), (draws @ flagged) / totals_drawn]
        )
    result = {}
    for name in names:
        delta = rates[name] - rates["paper"]
        result[name] = dict(
            fpr=float(rates[name][0]),
            difference=float(delta[0]),
            interval=np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        )
    return result


@torch.inference_mode()
def generalization(study):
    """Extra real normal panels, outside fitting and operating point calibration."""
    import train

    start = time.monotonic()
    cuts = json.loads((study.output / "calibration.json").read_text())
    selection = train.normal_partitions()["selection"]
    used = set(selection + train.OPERATING + [(201, f + 1) for s, f in selection])
    used.update((201, (2 * i + 1) * 682 // 128) for i in range(64))
    panels = {}
    counts = {
        201: 4573793,
        30: 2605889,
        31: 2633566,
        32: 2810246,
        36: 2727500,
        40: 2557604,
        41: 2770606,
    }
    for seq, expected in counts.items():
        if seq == 201:
            keys = [(201, (8 * i + 7) * 682 // 512) for i in range(64)]
            if used.intersection(keys):
                raise ValueError("Overlapping STU normal panels")
        else:
            keys = [(seq, (2 * i + 1) * len(p.frames(seq)) // 64) for i in range(32)]
        panel = normal_panel(study, cuts, keys)
        if sum(panel["known"]) != expected or panel["untyped"] != (
            6057 if seq == 201 else 0
        ):
            raise ValueError(f"Normal population changed for {seq}")
        panels[seq] = panel
    external = [panels[s] for s in p.SOURCES]
    cudal = alarm_contrasts([p0["frames"] for p0 in external], cuts)
    known = np.sum([x["known"] for x in external], axis=0)
    errors = np.sum([x["misclassified"] for x in external], axis=0)
    valid = known > 0
    for name, row in cudal.items():
        alarms, wrong = [
            np.sum([x["readouts"][name][k] for x in external], axis=0)
            for k in ("alarms", "errors")
        ]
        np.testing.assert_allclose(
            100 * alarms.sum() / known.sum(), row["fpr"], atol=1e-12, rtol=0
        )
        row.update(
            alarms=int(alarms.sum()),
            mistake_alarms=int(wrong.sum()),
            macro_fpr=float(100 * (alarms[valid] / known[valid]).mean()),
            error_fpr=float(100 * wrong.sum() / errors.sum()),
            correct_fpr=float(100 * (alarms - wrong).sum() / (known - errors).sum()),
        )
    stu = alarm_contrasts(list(batched(panels[201]["frames"], 4)), cuts)
    result = dict(
        panels=panels,
        external=cudal,
        stu=stu,
        known=known.tolist(),
        mistakes=errors.tolist(),
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(study.output / "generalization.json", result)
    print(f"Normal panels finished in {result['seconds']:.1f}s", flush=True)


def attribution(result, precisions, scores, meta):
    """Decompose exact pooled AP using the same positive identities in every model."""
    y = meta["positive"]
    objects = meta["instance"][y]
    _, index, count = np.unique(objects, return_inverse=True, return_counts=True)
    small = (objects > 0) & (count[index] < 20)
    paper = scores["paper"][y]
    ref = result["readouts"]["paper"]["ceilings"]
    strict, middle, wide = (paper > ref[b]["threshold"] for b in BUDGETS)
    groups = dict(
        strict=strict,
        middle=middle & ~strict,
        wide=wide & ~middle,
        missed=~wide,
        confident=meta["confident"][y],
        small=small,
        far=meta["far"],
        development=meta["development"],
        remaining=~meta["development"],
    )
    rows = {}
    for name, precision in precisions.items():
        current = result["readouts"][name]
        np.testing.assert_allclose(
            100 * precision.mean(), current["metrics"]["AP"], atol=1e-9, rtol=0
        )
        delta = 100 * (precision - precisions["paper"]) / len(paper)
        alarm = scores[name][y] > current["ceilings"][10000]["threshold"]
        row = {}
        for k, within in groups.items():
            hit = within & alarm
            row[k] = dict(
                positive=int(within.sum()),
                ap_gain=float(delta[within].sum()),
                hit=int(hit.sum()),
                gained=int((hit & ~strict).sum()),
                lost=int((within & ~alarm & strict).sum()),
                objects=int(len(np.unique(objects[within & (objects > 0)]))),
                detected=int(len(np.unique(objects[hit & (objects > 0)]))),
            )
        for partition in (
            ("strict", "middle", "wide", "missed"),
            ("development", "remaining"),
        ):
            np.testing.assert_allclose(
                sum(row[k]["ap_gain"] for k in partition),
                delta.sum(),
                atol=1e-12,
                rtol=0,
            )
        rows[name] = row
    return rows


def compare(scores, meta, cuts, pairs, metrics=None):
    """Paired ranking, operating points and exchanges on exactly matched returns."""
    y, ids = meta["positive"], meta["instance"]
    groups, w = draws(meta["drive"])
    objects = len(np.unique(ids[y & (ids > 0)]))
    result = dict(
        normal=len(y) - int(y.sum()),
        anomaly=int(y.sum()),
        objects=objects,
        drives=len(groups),
        readouts={},
        contrasts={},
    )
    distributions = {}
    precisions = {}
    for name, values in scores.items():
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid point scores: {name}")
        perf = official(values, y) if metrics is None else metrics[name]
        ceilings = operating(values, y, ids)
        a = ceilings[10000]
        cutoff = cuts[name]["threshold"]
        alarm = values > cutoff
        rates = dict(
            threshold=cutoff,
            fp=int((alarm & ~y).sum()),
            tp=int((alarm & y).sum()),
            instances=len(np.unique(ids[alarm & y & (ids > 0)])),
        )
        summary = dict(metrics=perf, ceilings=ceilings, calibrated=rates)
        if "confident" in meta:
            hit = values > a["threshold"]
            subset = meta["confident"]
            summary["confident"] = dict(
                unknown=int((subset & y).sum()),
                strict_tp=int((hit & subset & y).sum()),
                strict_fp=int((hit & subset & ~y).sum()),
            )
        if "far" in meta:
            precisions[name] = np.empty(result["anomaly"], np.float64)
        distributions[name] = bootstrap(
            values, y, groups, w, ids, per_positive=precisions.get(name)
        )
        expected = [perf["AP"], 100 * a["tp"] / y.sum(), 100 * a["instances"] / objects]
        np.testing.assert_allclose(distributions[name][0], expected, atol=1e-9, rtol=0)
        result["readouts"][name] = summary
        print(
            f"{name} AP {perf['AP']:.6f}, strict {a['tp']}/{a['instances']}, "
            f"calibrated TP/FP {rates['tp']}/{rates['fp']}",
            flush=True,
        )
    for new, parent in pairs:
        ref = result["readouts"][parent]
        ops = operating(scores[new], y, ids, (scores[parent], ref["ceilings"]))
        row = dict(
            paired=paired(distributions[new], distributions[parent]), exchanges=ops
        )
        if "confident" in meta:
            old = scores[parent] > ref["ceilings"][10000]["threshold"]
            current = scores[new] > ops[10000]["threshold"]
            in_subset = y & meta["confident"]
            row["confident"] = dict(
                gained=int((in_subset & current & ~old).sum()),
                lost=int((in_subset & old & ~current).sum()),
            )
        result["contrasts"][f"{new} over {parent}"] = row
    if precisions:
        result["attribution"] = attribution(result, precisions, scores, meta)
    return result


def run_directory(name):
    return SERVE if name == "paper" else OBSERVED.parent / name


def native_sections():
    offset = 0
    for key in p.VALIDATION:
        stop = offset + p.STU_RECORDS[key][0]
        yield key, slice(offset, stop)
        offset = stop


@torch.inference_mode()
def development(study):
    """Run matched cached queries, verify their inherited inputs and compare on Dev."""
    version = dev_version()
    start = time.monotonic()
    cuts = calibrate(study, version)
    transfer(study, cuts)
    sections = dict(native_sections())
    anchors = {
        k: np.load(run_directory(k) / "scores.npy", mmap_mode="r")
        for k in study.anchors
    }
    length = 18_904_679
    scores = {k: np.empty(length, np.float32) for k in cuts}
    meta = {
        k: np.empty(length, dtype)
        for k, dtype in (
            ("positive", bool),
            ("drive", np.int16),
            ("instance", np.int32),
            ("confident", bool),
        )
    }
    offset = 0
    for i, key in enumerate(DEV):
        x, y, eligible = frame(key)
        slots, data, space = observation(key, x, version)
        predictions = study.readouts(data, space, x[slots])
        for k, anchor in anchors.items():
            check_output(
                f"cached {k} {key}", predictions[k], anchor[sections[key]][slots]
            )
        keep = eligible[slots]
        s = slice(offset, offset + int(keep.sum()))
        for k, values in predictions.items():
            scores[k][s] = values[keep]
        truth = y[slots[keep]]
        meta["positive"][s] = (truth & 65535) == 2
        meta["instance"][s] = identity(truth, i)
        meta["drive"][s] = key[0]
        meta["confident"][s] = data["confidence"].cpu().numpy()[keep] >= 0.95
        offset = s.stop
        if (i + 1) % 16 == 0:
            print(
                f"Matched {i + 1}/{len(DEV)} scans, {time.monotonic() - start:.1f}s",
                flush=True,
            )
    if offset != length or meta["positive"].sum() != 8450:
        raise ValueError("Dev population changed")
    result = compare(scores, meta, cuts, study.pairs)
    result.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    for name in study.outputs:
        np.save(study.output / f"{name}.npy", scores[name])
    p.write_json(study.output / "dev.json", result)


@torch.inference_mode()
def check_extra_controls(directory, study):
    """Check extra native interventions against independent cached Dev execution."""
    import train

    scores = {
        k: np.load(run_directory(k) / "scores.npy", mmap_mode="r") for k in study.extra
    }
    if study is ForecastStudy:
        _, net, _ = train.load_model(directory / "aligned.pt")
    else:
        model = train.FrozenATG(directory / "shared.pt")
    version = dev_version()
    sections = dict(native_sections())
    for idx, key in enumerate(DEV):
        x = np.frombuffer(p.read_bytes(*key), "<f4").reshape(-1, 4)
        slots, data, space = observation(key, x, version)
        if study is ForecastStudy:
            data.update(train.support(net, data))
            computed = {
                k: train.readout(data, space, mode)[1]
                for k, mode in (("context", "additive"), ("context-max", "maximum"))
            }
        else:
            data.update(train.support(model.network, data, condition=False))
            computed = {
                "uncoupled": model.pool(data, x[slots], space, model.network.region)[1]
            }
        for name, cached in computed.items():
            check_output(
                f"{name} control {key}", scores[name][sections[key]][slots], cached
            )
        if (idx + 1) % 64 == 0:
            print(f"Checked {idx + 1} scans for {study.extra}", flush=True)


def complete(directory, study):
    """Compare native full runs. Recheck cached development scores on the raw path."""
    if DEV != sorted(DEV):
        raise ValueError("Unexpected development order")
    names = (*study.anchors, *study.outputs, *study.extra)
    paths = {k: run_directory(k) for k in names}
    metrics = {
        k: json.loads((d / "metrics.json").read_text()) for k, d in paths.items()
    }
    if study.extra:
        check_extra_controls(directory, study)
    cuts = json.loads((directory / "calibration.json").read_text())
    cached = {k: np.load(directory / f"{k}.npy", mmap_mode="r") for k in study.outputs}
    n = 193792470 + 87499
    meta = {
        k: np.empty(n, dtype)
        for k, dtype in (
            ("positive", bool),
            ("drive", np.int16),
            ("instance", np.int32),
        )
    }
    packed = None
    if study in (SharedStudy, RetentionStudy) or isinstance(study, EnergyStudy):
        import train

        # Define the same strata by the historical host for every model, even
        # after updating the semantic encoder in end-to-end experiments.
        packed = np.load(train.SHARED / "confidence.npy", mmap_mode="r")
        meta["confident"] = np.empty(n, bool)
        far, exposed = [], []
    # Build the immutable population once. Open one raw export at a time to
    # bound resident pages as the number of matched comparisons grows.
    retain = np.zeros(sum(p.STU_RECORDS[k][0] for k in p.VALIDATION), bool)
    on_dev = np.zeros(n, bool)
    cursor = valid = 0
    for i, (key, sl) in enumerate(native_sections()):
        xyz, label, keep = frame(key)
        retain[sl] = keep
        if not keep.any():
            continue
        valid += 1
        s = slice(cursor, cursor + int(keep.sum()))
        truth = label[keep]
        meta["positive"][s] = (truth & 65535) == 2
        meta["drive"][s] = key[0]
        meta["instance"][s] = identity(truth, i)
        if packed is not None:
            conf = np.unpackbits(packed[sl.start // 8 : sl.stop // 8]).astype(bool)
            meta["confident"][s] = conf[keep]
            anomaly = keep & ((label & 65535) == 2)
            far.append(np.linalg.norm(xyz[anomaly, :3], axis=1) >= 20)
            exposed.append(np.full(int(anomaly.sum()), key in DEV, bool))
            if key in DEV:
                old = torch.load(
                    observation_path(key),
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )["data"]
                check_output(
                    "native confidence",
                    conf[old["slots"].numpy()],
                    old["confidence"].numpy() >= 0.95,
                )
        if key in DEV:
            on_dev[s] = True
        cursor = s.stop
    if (cursor, valid, meta["positive"].sum(), on_dev.sum()) != (
        n,
        1960,
        87499,
        len(cached[study.outputs[0]]),
    ):
        raise ValueError("Full population or subset changed")
    scores = {}
    for name, path in paths.items():
        raw = np.load(path / "scores.npy", mmap_mode="r")
        if raw.shape != retain.shape or raw.dtype != np.float32:
            raise ValueError(f"Invalid native shape for {name}")
        scores[name] = raw[retain]
        del raw
        if name in cached:
            check_output(f"live {name} readout", scores[name][on_dev], cached[name])
    del retain, on_dev, cached
    if packed is not None:
        meta["far"] = np.concatenate(far)
        meta["development"] = np.concatenate(exposed)
    result = compare(scores, meta, cuts, study.primary, metrics)
    ref = result["readouts"]["paper"]["calibrated"]
    if (ref["tp"], ref["fp"]) != (74459, 991452):
        raise ValueError("Full normal-cutoff reference differs from the archive")
    p.write_json(directory / "full.json", result)


def spatial_support():
    """Count real neighborhood relations before considering a learned spatial operator."""
    from collections import Counter
    from spatial import region_relation
    from train import normal_partitions

    total = Counter()
    counts = {k: Counter() for k in ("one", "quarter")}
    details = []
    start = time.monotonic()
    for s, f in normal_partitions()["diagnostic"]:
        x, _, c, inst, *_ = p.normal_scan(s, f)
        space = Neighborhood(x[:, :3], c, workers=1)
        rows, cols = space.ids[:, :1], space.ids[:, 1:]
        valid, same = region_relation(c, inst, rows, cols)
        known = c >= 0
        things = known & (c < 8)
        radial = (
            2 * (space.distance[rows] - space.distance[cols]) ** 2
            > space.metric[:, 1:] ** 2
        )
        stats = dict(
            centers=int(known.sum()),
            things=int(things.sum()),
            identified=int((things & (inst > 0)).sum()),
        )
        total.update(stats)
        detail = dict(frame=f, **stats)
        for key, limit in (("one", 1.0), ("quarter", 0.25)):
            eligible = space.metric[:, 1:] <= limit
            support = eligible & valid
            foreign = support & ~same
            different = foreign & (c[rows] != c[cols])
            number, other = support.sum(1), foreign.sum(1)
            current = dict(
                edges=int(support.sum()),
                foreign=int(foreign.sum()),
                class_boundary=int(different.sum()),
                instance_boundary=int((foreign & ~different).sum()),
                inconclusive=int((eligible & ~valid & known[:, None]).sum()),
                radial=int((support & radial).sum()),
                radial_foreign=int((foreign & radial).sum()),
                with_neighbor=int((number > 0).sum()),
                mixed=int((other > 0).sum()),
                mixed_thing=int(((other > 0) & things).sum()),
                half=int((2 * other >= number + 1).sum()),
                half_thing=int(((2 * other >= number + 1) & things).sum()),
            )
            counts[key].update(current)
            detail[key] = current
        details.append(detail)
    report = dict(
        totals=dict(total),
        relations={k: dict(v) for k, v in counts.items()},
        seconds=time.monotonic() - start,
    )
    print(report, flush=True)
    p.write_json(OBSERVED.parent / "spatial.json", dict(report, frames=details))


def paired_overlap(a, g, group, size):
    """Average overlap with the same point vs every other point in its stratum."""
    _, strata, n = np.unique(group, axis=0, return_inverse=True, return_counts=True)
    other_count = n[strata] - 1
    eligible = other_count > 0
    report = dict(rows=int(eligible.sum()), groups=int((n > 1).sum()))
    for k in (1, 4):
        source, target = a[:, :k], g[:, :k]
        shared = (source[:, :, None] == target[:, None, :]).sum((1, 2))
        counts = np.bincount(
            (strata[:, None] * size + target).ravel(), minlength=size * len(n)
        )
        total = counts.reshape(-1, size)[strata[:, None], source].sum(1)
        # Remove the actual target from the entire matched pool, even with ties.
        different = (total - shared)[eligible] / other_count[eligible]
        report[f"top{k}"] = dict(
            same=float(shared[eligible].mean() / k),
            different=float(different.mean() / k),
            gap=float((shared[eligible] - different).mean() / k),
            any_shared=float((shared[eligible] != 0).mean()),
        )
    return report


def associations():
    """Test common retrieval identities without fitting a forecast or seeing OOD."""
    import train

    result = {}
    for part in ("diagnostic", "selection", "transfer"):
        sample = train.normal_data(part)
        a, g, j, r, f, h, c = (
            sample[k].cpu().numpy()
            for k in (
                "a_ids",
                "g_ids",
                "reference_ids",
                "range",
                "frame",
                "semantic",
                "label",
            )
        )
        if (c < 0).any():
            raise ValueError("A diagnostic target has no known category")
        for ids in (a, g, j):
            if ids.shape != (len(c), 4) or not np.all(np.diff(np.sort(ids), axis=1)):
                raise ValueError("Expected four different reference identities")
        band = np.searchsorted(train.BANDS, r, side="right")
        both = np.concatenate((a, g), axis=1)
        separate = ~(j[:, :, None] == both[:, None, :]).any((1, 2))
        result[part] = dict(
            rows=len(c),
            unique_ids=[len(np.unique(ids)) for ids in (a, g, j)],
            disjoint_joint=float(separate.mean()),
            host=paired_overlap(a, g, np.column_stack((f, h, band)), train.NREF),
            host_and_truth=paired_overlap(
                a, g, np.column_stack((f, h, band, c)), train.NREF
            ),
        )
        print(part, result[part], flush=True)
    p.write_json(train.INITIAL.parent / "associations.json", result)


@torch.inference_mode()
def strata():
    """Localize normal prediction failures without using any anomaly observation."""
    import train

    original, learned, permuted = (
        train.load_model(path)[1]
        for path in (
            train.INITIAL,
            train.PAIRED / "aligned.pt",
            train.PAIRED / "permuted.pt",
        )
    )
    result = {}
    for part in ("diagnostic", "selection", "transfer"):
        data = train.normal_data(part)
        pairs = train.normal_data(part, relations=True)
        if not torch.equal(pairs["frame"], data["frame"]):
            raise ValueError("Relation and forecast frames differ")
        correct = data["semantic"] == data["label"]
        thing = data["label"] < 8
        groups = dict(
            all=data["label"] >= 0,
            correct=correct,
            wrong=~correct,
            thing=thing,
            stuff=~thing,
            boundary=(pairs["relation"] == 0).any(1),
            sparse=pairs["nearby"].sum(1) <= 2,
            empty=~(data["tokens"][:, :, 19] > 0).any(1),
            far=data["range"] >= 20,
            confident=data["confidence"] >= 0.95,
        )
        base, y, z = (train.support(net, data) for net in (original, learned, permuted))
        for key in ("a_base", "g_base", "E", "C", "L"):
            torch.testing.assert_close(y[key], z[key], atol=0, rtol=0)
        result[part] = {}
        for name, use in groups.items():
            row = dict(n=int(use.sum()))
            result[part][name] = row
            if not row["n"]:
                continue
            for label, stream in (("initial", base), ("learned", y)):
                enabled = torch.column_stack([stream[k][use] > 0 for k in "ECLU"])
                count = enabled[:, :3].sum(1)
                row[label] = dict(
                    active=enabled.sum(0).tolist(),
                    any=int((count > 0).sum()),
                    multiple=int((count > 1).sum()),
                    u_alone=int((enabled[:, 3] & (count == 0)).sum()),
                    u_combined=int((enabled[:, 3] & (count > 0)).sum()),
                )
            for side in "ag":
                for k, previous in (("loss", "base"), ("event", "base_event")):
                    key = f"{side}_{k}"
                    for other, vector in (
                        ("context", y[f"{side}_{previous}"]),
                        ("permuted", z[key]),
                    ):
                        row[f"{key}_vs_{other}"] = float(
                            (y[key][use].double() - vector[use].double()).mean()
                        )
        print(part, {k: v["n"] for k, v in result[part].items()}, flush=True)
    p.write_json(train.PAIRED / "strata.json", result)


def normal_identities(part, *, spatial=False, centers=False):
    """Stream the sampled IDs and context modes without loading dense features."""
    import train

    fields = (
        "a_ids",
        "g_ids",
        "reference_ids",
        "local",
        "semantic",
        "label",
        "frame",
        "slot",
    )
    if spatial:
        fields += ("edges", "relation")
    if centers:
        fields += ("feature", "range")
    result = {k: [] for k in (*fields, "band", "modes")}
    for key, obs in train.normal_observations(part):
        meta = obs["meta"]
        _, _, slots, _, _, source, annotation = train.normal_points(key, False)
        d = obs["data"]
        if (source, annotation) != (meta["source"], meta["annotation"]):
            raise ValueError(f"Normal scan or annotation changed at {key}")
        check_output("normal target identity", slots, d["slot"].numpy())
        for k in fields:
            result[k].append(d[k].numpy().copy())
        band = np.searchsorted(train.BANDS, d["range"].numpy(), side="right")
        result["band"].append(band)
        code = band.copy()
        for face in np.split(d["context"].numpy(), 2, axis=1):
            code = code * (p.CLASSES + 1) + np.where(
                face[:, 19] > 0, face[:, :19].argmax(1), 19
            )
        result["modes"].append(code)
    return {k: np.concatenate(v) for k, v in result.items()}


def empirical_scene(d, size):
    from templates import normalize

    nx = (p.CLASSES + 1) ** 2
    ids = d["modes"][:, None] * size + d["reference_ids"]
    count = np.bincount(ids.ravel(), minlength=4 * nx * size).reshape(4, nx, size) / 4
    by_band = normalize(count.sum(1) + 1)
    by_scene = normalize(count + by_band[:, None, :]).reshape(-1, size)
    return dict(band=by_band, modes=by_scene)


def shared_losses(d, table, forecasts):
    """Score two marginal events, their joint mass and a withheld local code.

    The 16 equally weighted pair targets and their observed union are different
    statistics. Both marginal probabilities are exactly the same on both sides.
    """
    a, g, shape = (
        np.ascontiguousarray(table[k].swapaxes(-2, -1)) for k in ("a", "g", "local")
    )
    panels = {k: [] for k in forecasts}

    def local_loss(weight, probability):
        return -np.log((weight * probability).sum(1) / weight.sum(1))

    for start in range(0, len(d["local"]), 384):
        s = slice(start, start + 384)
        av, gv = a[d["a_ids"][s]], g[d["g_ids"][s]]
        ref = d["reference_ids"][s]
        likelihood = shape[d["band"][s], d["local"][s]]
        ma, mg = av.sum(1), gv.sum(1)
        for name, prior in forecasts.items():
            pi = prior[d[name][s]]
            ai = (av * pi[:, None, :]).sum(2)
            gj = (gv * pi[:, None, :]).sum(2)
            both = (av * pi[:, None, :]) @ gv.transpose(0, 2, 1)
            independent = ai[:, :, None] * gj[:, None, :]
            observed = np.log(independent) - np.log(both)
            event = np.log(independent.sum((1, 2))) - np.log(both.sum((1, 2)))
            # Compare the local code with the same observations in each arm.
            known = np.take_along_axis(pi, ref, axis=1)
            lp = np.take_along_axis(likelihood, ref, axis=1)
            weights = pi * ma * mg
            panels[name].append(
                np.column_stack(
                    (
                        observed.mean((1, 2)),
                        event,
                        local_loss(pi, likelihood),
                        local_loss(pi * ma, likelihood),
                        local_loss(pi * mg, likelihood),
                        local_loss(weights, likelihood),
                        local_loss(known, lp),
                        local_loss(np.take_along_axis(weights, ref, axis=1), lp),
                    )
                )
            )
    return {k: np.concatenate(v) for k, v in panels.items()}


def shared_report(d, loss):
    if not np.isfinite(loss).all():
        raise ValueError("Nonfinite categorical comparison")
    _, frame = np.unique(d["frame"], return_inverse=True)
    group = frame // 4
    n = group.max() + 1
    w = np.random.default_rng(206).multinomial(n, np.full(n, 1 / n), size=1000)
    summary = {}
    for name, use in (
        ("all", d["label"] >= 0),
        ("thing", d["label"] < 8),
        ("wrong", d["label"] != d["semantic"]),
    ):
        b = group[use]
        count = np.bincount(b, minlength=n)
        a = loss[use]
        paired = np.column_stack(
            (
                a[:, 0],
                a[:, 1],
                a[:, 5] - a[:, 2],
                a[:, 5] - a[:, 3],
                a[:, 5] - a[:, 4],
                a[:, 7] - a[:, 6],
            )
        )
        total = np.stack(
            [np.bincount(b, weights=col, minlength=n) for col in paired.T], axis=1
        )
        mass = w @ count
        valid = mass > 0
        resamples = (w[valid] @ total) / mass[valid, None]
        row = dict(
            n=len(a),
            frames=int(np.unique(frame[use]).size),
            draws=int(valid.sum()),
            mean=dict(
                zip(
                    (
                        "pair",
                        "event",
                        "context",
                        "a",
                        "g",
                        "both",
                        "joint",
                        "restricted",
                    ),
                    a.mean(0).tolist(),
                )
            ),
        )
        row["contrasts"] = {
            k: dict(
                mean=float(paired[:, j].mean()),
                interval=np.quantile(resamples[:, j], [0.025, 0.975]).tolist(),
            )
            for j, k in enumerate(
                (
                    "pair",
                    "event",
                    "both_vs_context",
                    "both_vs_a",
                    "both_vs_g",
                    "restricted_vs_joint",
                )
            )
        }
        summary[name] = row
    return summary


def shared():
    """Check the common explanation on the training partition without a learned query."""
    from templates import estimate
    import train

    start = time.monotonic()
    initial = torch.load(train.INITIAL, weights_only=True, map_location="cpu")
    codes = int(initial["sensor"]["fine_support.count"])
    sample = normal_identities("train")
    table, concentration = estimate(sample, train.NREF, codes)
    forecasts = empirical_scene(sample, train.NREF)
    result = dict(
        codes=codes,
        concentration=concentration,
        training=np.bincount(sample["label"], minlength=p.CLASSES).tolist(),
    )
    for y in (*table.values(), *forecasts.values()):
        np.testing.assert_allclose(y.sum(-1), 1, atol=1e-12, rtol=0)
        if y.min() <= 0:
            raise ValueError("Empty prior probability")
    print("Fitted normal frequency tables", result, flush=True)
    for part in ("diagnostic", "selection", "transfer"):
        x = normal_identities(part)
        result[part] = {
            name: shared_report(x, z)
            for name, z in shared_losses(x, table, forecasts).items()
        }
        result[part]["classes"] = np.bincount(x["label"], minlength=p.CLASSES).tolist()
        print(part, result[part]["modes"]["all"]["mean"], flush=True)
    result["seconds"] = time.monotonic() - start
    p.write_json(train.INITIAL.parent / "shared.json", result)


@torch.inference_mode()
def inherit(directory):
    """Check a new verifier before the prediction and spatial losses are fitted."""
    import train

    start = time.monotonic()
    path = directory / "initial.pt"
    model = train.FrozenATG(path)
    weights, parent, _ = train.load_model(train.INITIAL)
    for k, v in weights.items():
        torch.testing.assert_close(model.sensor.weights[k], v, rtol=0, atol=0)
    train.audit_initial(model.network, train.normal_data("calibration"))
    if isinstance(model.network, train.SharedAttention):
        a, g, h = model.network.laws()
        if not (torch.all(a == 1 / train.NREF) and torch.all(g == 1 / train.NREF)):
            raise ValueError("Initial law depends on the observed identities")
    else:
        h = model.network.shape_table(model.network.rows)
    torch.testing.assert_close(
        h, parent.local_table[:, :, : h.shape[-1]], rtol=0, atol=0
    )
    version = dev_version()
    files = dict(native_sections())
    primary = np.load(SERVE / "scores.npy", mmap_mode="r")
    control = np.load(ADDITIVE / "scores.npy", mmap_mode="r")
    comparisons = (
        "reference_ids",
        "feature_error",
        "reference_surprise",
        "shape_surprise",
        "A",
        "G",
        "D",
        "E",
        "C",
        "L",
        "interaction",
        "score",
    )
    total = alarms = 0
    for i, key in enumerate(DEV):
        x = np.frombuffer(p.read_bytes(*key), "<f4").reshape(-1, 4)
        sl = files[key]
        if i == 0:
            z = {}
            live = model.predict(x, trace=z)
            check_output(
                "live scores", live.view(np.uint32), primary[sl].view(np.uint32)
            )
            with np.load(SERVE / "dev" / f"{key[0]}-{key[1]}.npz") as old:
                for k in old.files:
                    v = z[k]
                    check_output(
                        k, v.cpu().numpy() if torch.is_tensor(v) else v, old[k]
                    )
            del z
        slots, data, space = observation(key, x, version)
        data.update(train.support(model.network, data))
        if torch.count_nonzero(data["region_context"]):
            raise ValueError("Nonzero region signal before fitting")
        membership = model.network.region.memberships(data, x[slots], space)
        data["A"] = train.pool_appearance(data["scaled"], membership, space)
        data["interaction"], raw = train.readout(data, space, model.mode, membership)
        data["score"] = raw
        _, added = train.readout(data, space, "additive", membership)
        with np.load(SERVE / "dev" / f"{key[0]}-{key[1]}.npz") as old:
            check_output("slots", slots, old["slots"])
            for k in comparisons:
                v = data[k]
                check_output(
                    f"{key} {k}", v.cpu().numpy() if torch.is_tensor(v) else v, old[k]
                )
        check_output(
            f"{key} original", raw.view(np.uint32), primary[sl][slots].view(np.uint32)
        )
        check_output(
            f"{key} fixed sum",
            added.view(np.uint32),
            control[sl][slots].view(np.uint32),
        )
        total += len(slots)
        alarms += int((raw > 3.386042833328247).sum())
        if (i + 1) % 48 == 0:
            print(
                f"{directory.name} initializer exact on {i + 1} scans and {total:,} returns",
                flush=True,
            )
    if total != 22825494:
        raise ValueError("Incomplete inheritance study")
    record = dict(
        actual=total,
        alarms=alarms,
        scans=len(DEV),
        live=DEV[0],
        measurements=list(comparisons),
        parameters=sum(v.numel() for v in model.network.parameters()),
        state_bytes=sum(
            v.numel() * v.element_size() for v in model.network.state_dict().values()
        ),
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(directory / "parity.json", record)
    print(record, flush=True)


@torch.inference_mode()
def neural():
    """Run the same fixed-emission test under the fitted experiment 1 scene."""
    from templates import estimate
    import train

    start = time.monotonic()
    weights, net, _ = train.load_model(train.PAIRED / "aligned.pt")
    tables, concentration = estimate(
        normal_identities("train"), train.NREF, int(weights["fine_support.count"])
    )
    result = dict(concentration=concentration)
    for part in ("diagnostic", "selection", "transfer"):
        data = train.normal_data(part)
        x = {
            k: data[k].cpu().numpy()
            for k in (
                "reference_ids",
                "a_ids",
                "g_ids",
                "local",
                "frame",
                "label",
                "semantic",
            )
        }
        n = len(x["frame"])
        x["band"] = np.searchsorted(
            train.BANDS, data["range"].cpu().numpy(), side="right"
        )
        x["index"] = np.arange(n)
        forecasts = np.empty((n, train.NREF))
        for j in range(0, n, train.CHUNK):
            sl = slice(j, j + train.CHUNK)
            logits = net.scene_distribution(train.gather(data, sl))[-1]
            forecasts[sl] = logits.softmax(1).cpu().numpy()
        # The count experiment integrates proper probabilities in double
        # precision. Normalize the stored FP32 probabilities in that arithmetic.
        forecasts /= forecasts.sum(1, keepdims=True)
        values = shared_losses(x, tables, dict(index=forecasts))["index"]
        result[part] = shared_report(x, values)
        print(part, result[part]["all"]["mean"], flush=True)
        del forecasts
    result["seconds"] = time.monotonic() - start
    p.write_json(train.SHARED / "neural.json", result)


def block_interval(block):
    """Paired resampling within a drive over consecutive four-frame blocks."""
    n = block.max() + 1
    draws = np.random.default_rng(206).multinomial(n, np.full(n, 1 / n), size=1000)

    def bootstrap(v, b):
        total = np.bincount(b, weights=v, minlength=n)
        count = draws @ np.bincount(b, minlength=n)
        vals = (draws @ total)[count > 0] / count[count > 0]
        return dict(
            mean=float(v.mean()), interval=np.quantile(vals, [0.025, 0.975]).tolist()
        )

    return bootstrap


def moment_report(d, predictions):
    from revisits import donors

    def errors(target, predicted):
        return np.square(target - predicted).sum(1)

    block = d["block"]
    bootstrap = block_interval(block)
    error = {k: errors(d["after"], predicted) for k, predicted in predictions.items()}
    pairs = (
        ("both", "context"),
        ("both", "a"),
        ("both", "g"),
        ("restricted", "joint"),
        ("both", "joint"),
        ("both", "oracle"),
        ("both", "current"),
        ("both", "restricted"),
    )
    comparisons = {
        f"{a} over {b}": bootstrap(error[a] - error[b], block) for a, b in pairs
    }
    idx, other = donors(d)
    same = {}
    for key, prediction in predictions.items():
        cost = errors(d["after"][other], prediction[idx]) - error[key][idx]
        same[key] = bootstrap(cost, block[idx])
    return dict(
        frames=len(np.unique(d["frame"])),
        matched=len(idx),
        errors={k: float(v.mean()) for k, v in error.items()},
        contrasts=comparisons,
        donor_cost=same,
    )


def surface_forecasts():
    """Hold the encoding and reference law fixed and change the recorded outcome."""
    import revisits
    import train
    from templates import estimate

    start = time.monotonic()
    parts = train.normal_partitions()
    initial = torch.load(train.INITIAL, map_location="cpu", weights_only=True)
    codes = int(initial["sensor"]["fine_support.count"])
    sample = normal_identities("train")
    table, _ = estimate(sample, train.NREF, codes)
    prior = empirical_scene(sample, train.NREF)["modes"]
    fitted, train_counts = revisits.collect(parts["train"], sample, training=True)
    moments = revisits.fit_moments(fitted, train.NREF)
    result = dict(train=train_counts)
    for k in ("selection", "transfer"):
        d, info = revisits.collect(parts[k], normal_identities(k))
        estimates = revisits.predictions(d, prior, table, moments)
        report = moment_report(d, estimates)
        print(k, info["counts"], info["overlap"], report["errors"], flush=True)
        result[k] = dict(info, **report)
    result["seconds"] = time.monotonic() - start
    p.write_json(train.INITIAL.parent / "revisits.json", result)


def surface_weights(d, models):
    """Compare choice of individual donors at unchanged non-center mass."""
    valid = d["eligible"]
    n = valid.sum(1, keepdims=True)
    weights = dict(center=np.zeros_like(valid, float), equal=valid / (n + 1))
    weights.update((k, v.weights(d)) for k, v in models.items())
    fitted = weights["full"]
    mass = fitted.sum(1, keepdims=True)
    weights["uniform"] = valid * (mass / n.clip(min=1))
    # Cycle on the valid subset in original distance order.
    order = np.argsort(~valid, axis=1, kind="stable")
    previous = order[
        np.arange(len(d["before"]))[:, None], (np.arange(8) - 1) % n.clip(min=1)
    ]
    rolled = np.zeros_like(fitted)
    np.put_along_axis(
        rolled, order, np.take_along_axis(fitted, previous, axis=1), axis=1
    )
    weights["cycle"] = rolled * valid
    for name, w in weights.items():
        if (w[~valid] != 0).any() or w.min() < 0 or w.sum(1).max() > 1 + 1e-14:
            raise ArithmeticError(name)
        if name in ("cycle", "uniform"):
            np.testing.assert_allclose(w.sum(1), mass[:, 0], atol=2e-15, rtol=0)
    return weights


def surface_report(d, models):
    weights = surface_weights(d, models)
    delta = d["measures"][:, 1:] - d["measures"][:, :1]
    target = d["after"] - d["measures"][:, 0]
    errors = {}
    for name, w in weights.items():
        pred = np.einsum("bn,bni->bi", w, delta)
        errors[name] = np.square(target - pred).sum(1)
    block = d["block"]
    bootstrap = block_interval(block)
    pairs = [("full", k) for k in weights if k != "full"] + [
        ("moments", "physical"),
        ("physical", "constant"),
        ("constant", "center"),
    ]
    changes = {
        f"{a} over {b}": bootstrap(errors[a] - errors[b], block) for a, b in pairs
    }
    eligible, relation = d["eligible"], d["relation"]
    cross = eligible & (relation == 0)
    groups = {}
    for key, rows in (
        ("all", np.ones(len(target), bool)),
        ("boundary", cross.any(1)),
        ("thing", d["label"] < 8),
    ):
        if not rows.any():
            continue
        w = weights["full"][rows]
        active = eligible[rows]
        known = active & (relation[rows] >= 0)
        groups[key] = dict(
            centers=int(rows.sum()),
            error={k: float(v[rows].mean()) for k, v in errors.items()},
            off_center=float(w.sum(1).mean()),
            cross_fraction=float(cross[rows].sum() / known.sum()),
            cross_mass=float(w[cross[rows]].sum() / w[known].sum()),
        )
    return dict(groups=groups, contrasts=changes)


def surface_study():
    """Train and test one shared first-scan kernel on later measured orientation."""
    import revisits
    import train

    folder = train.INITIAL.parent
    baseline = json.loads((folder / "revisits.json").read_text())
    parts = train.normal_partitions()

    def data(key):
        d, info = revisits.collect(
            parts[key],
            normal_identities(key, spatial=True),
            training=key == "train",
            patches=True,
        )
        if (
            info["files"] != baseline[key]["files"]
            or info["overlap"] != baseline[key]["overlap"]
        ):
            raise ValueError("Registered sample changed")
        check_output(
            "ordered source edges",
            d["distance"].astype(np.float32),
            d["edges"][:, :, 0],
        )
        return d

    start = time.monotonic()
    fitted = data("train")
    models = {
        name: train.SurfaceAttention(name)
        for name in ("constant", "physical", "moments", "full")
    }
    results = dict(fit={})
    for name, model in models.items():
        summary = model.fit(fitted)
        results["fit"][name] = summary
        print(name, summary["objective"], summary["iterations"], flush=True)
    del fitted
    for key in ("selection", "transfer"):
        report = surface_report(data(key), models)
        summary = report["groups"]["all"]
        np.testing.assert_allclose(
            summary["error"]["center"],
            baseline[key]["errors"]["current"],
            atol=1e-14,
            rtol=0,
        )
        results[key] = report
        print(key, summary, flush=True)
    results["seconds"] = time.monotonic() - start
    p.write_json(folder / "surface.json", results)


def registered_observations(part):
    import train

    d = {k: value.numpy() for k, value in train.repeat_observations(part).items()}
    src = normal_identities(part, centers=True)
    for k, value in src.items():
        if k in d:
            check_output("registered " + k, d[k], value[d["index"]])
        else:
            d[k] = value[d["index"]]
    return d


def transition_model(d, size, codes, *, second):
    """Change which observed row defines T, keeping every training pair fixed."""
    from templates import estimate, shrink

    xy = dict(d, j_ids=d["reference_ids"])
    if second:
        xy["reference_ids"] = d["next_reference_ids"]
    table, alpha = estimate(xy, size, codes, transition=True)
    cell = (d["band"][:, None] * size + xy["reference_ids"]) * codes + d["next_local"][
        :, None
    ]
    n = np.bincount(cell.ravel(), minlength=4 * size * codes).reshape(4, size, codes)
    table["next"], alpha["next"] = shrink(n / 4)
    table["pi"] = empirical_scene(xy, size)["modes"]
    for value in table.values():
        np.testing.assert_allclose(value.sum(-1), 1, atol=1e-12, rtol=0)
        if value.min() <= 0:
            raise ValueError("Nonpositive repeat probability")
    return table, alpha


def transition_losses(d, table):
    """Score future identities before reading any attribute of the future scan."""
    from templates import normalize
    from revisits import donors

    idx, other = donors(d)
    shuffled = d["next_reference_ids"].copy()
    shuffled[idx] = shuffled[other]
    result = {}
    for start in range(0, len(shuffled), 512):
        s = slice(start, start + 512)
        base = table["pi"][d["modes"][s]]
        refs = d["reference_ids"][s]
        a, g, j = [
            table[name].T[ids].sum(1)
            for name, ids in (("a", d["a_ids"][s]), ("g", d["g_ids"][s]), ("j", refs))
        ]
        mixture = sum(normalize(base * v) for v in (a, g, j)) / 3
        weights = dict(
            scene=base,
            A=base * a,
            G=base * g,
            AG=base * a * g,
            J=base * j,
            JA=base * j * a,
            JG=base * j * g,
            JAG=base * j * a * g,
            mix=mixture,
        )
        seen = table["local"].transpose(0, 2, 1)[d["band"][s], d["local"][s]]
        future = table["next"].transpose(0, 2, 1)[d["band"][s], d["next_local"][s]]
        for name, x in weights.items():
            p0 = normalize(x)
            ids = np.take_along_axis(p0, d["next_reference_ids"][s], 1)
            wrong = np.take_along_axis(p0, shuffled[s], 1)
            score = np.column_stack(
                (
                    -np.log(ids).mean(1),
                    -np.log(ids.sum(1)),
                    -np.log((p0 * seen).sum(1)),
                    -np.log((p0 * future).sum(1)),
                    -np.log(wrong).mean(1),
                    np.take_along_axis(p0, refs, 1).sum(1),
                )
            )
            result.setdefault(name, []).append(score)
    return {k: np.concatenate(v) for k, v in result.items()}, idx


def transition_report(d, models):
    group = d["block"]
    interval = block_interval(group)
    losses = {}
    for kind, table in models.items():
        fit, matched = transition_losses(d, table)
        losses.update({kind + "-" + k: v for k, v in fit.items()})
    if not all(np.isfinite(x).all() for x in losses.values()):
        raise ArithmeticError("Invalid transition likelihoods")
    fields = ("identity", "set", "local", "next", "donor", "mass")
    overlap = {}
    for key in ("a_ids", "g_ids", "reference_ids"):
        present = (d[key][:, :, None] == d["next_" + key][:, None, :]).any(2)
        overlap[key] = dict(
            first=float((d[key][:, 0] == d["next_" + key][:, 0]).mean()),
            covered=float(present.mean()),
            histogram=np.bincount(present.sum(1), minlength=5).tolist(),
        )
    pairs = (
        ("repeat-JAG", "repeat-J"),
        ("repeat-JAG", "repeat-JG"),
        ("repeat-JAG", "repeat-JA"),
        ("repeat-JAG", "repeat-AG"),
        ("repeat-JAG", "repeat-mix"),
        ("repeat-JAG", "same-JAG"),
        ("repeat-J", "same-J"),
        ("repeat-mix", "same-mix"),
        ("repeat-J", "repeat-scene"),
        ("repeat-AG", "repeat-G"),
        ("repeat-AG", "repeat-A"),
    )
    changes = {
        f"{a} over {b}": {
            key: interval(losses[a][:, j] - losses[b][:, j], group)
            for j, key in enumerate(fields[:4])
        }
        for a, b in pairs
    }
    donor = {
        k: interval((v[matched, 4] - v[matched, 0]), group[matched])
        for k, v in losses.items()
    }
    panels = {}
    for name, ii in (
        ("all", d["label"] >= 0),
        ("thing", d["label"] < 8),
        ("wrong", d["semantic"] != d["label"]),
    ):
        panels[name] = dict(
            rows=int(ii.sum()),
            means={
                k: {
                    field: float(v[ii, j].mean())
                    for j, field in enumerate(fields)
                    if field != "donor"
                }
                for k, v in losses.items()
            },
        )
    return dict(
        overlap=overlap,
        matched=len(matched),
        donor=donor,
        groups=panels,
        contrasts=changes,
        same_shape=float((d["local"] == d["next_local"]).mean()),
    )


def retention_errors(d, rows, fitted):
    import train

    intercept, models = fitted
    x = train.retention_features(d, rows)
    target = train.retention_target(d)
    estimates = dict(constant=np.full(len(target), intercept))
    for name, (inputs, mean, scale, slopes) in models.items():
        value = np.column_stack([x[k] for k in inputs])
        estimates[name] = (intercept + ((value - mean) / scale) @ slopes).clip(0, 1)
    # The term y(1-y) restores the mean over the four binary member outcomes.
    brier = {k: (v - target) ** 2 + target * (1 - target) for k, v in estimates.items()}
    return target, estimates, brier


def retention_report(d, rows, fitted):
    target, estimates, brier = retention_errors(d, rows, fitted)
    compare = block_interval(d["block"])
    pairs = (
        ("range", "constant"),
        ("ag", "range"),
        ("ag", "a"),
        ("ag", "g"),
        ("raw", "ag"),
        ("surface", "raw"),
        ("surface", "ag"),
    )
    return dict(
        observed=float(target.mean()),
        probability={k: float(v.mean()) for k, v in estimates.items()},
        brier={k: float(v.mean()) for k, v in brier.items()},
        contrasts={
            f"{a} over {b}": compare(brier[a] - brier[b], d["block"]) for a, b in pairs
        },
    )


def transition_study():
    import train

    start = time.monotonic()
    initial = torch.load(train.INITIAL, map_location="cpu", weights_only=True)
    codes = int(initial["sensor"]["fine_support.count"])
    d = registered_observations("train")
    models, alpha = {}, {}
    for name in ("same", "repeat"):
        models[name], alpha[name] = transition_model(
            d, train.NREF, codes, second=name == "repeat"
        )
    rows = initial["network"]["rows"].double().numpy()
    retention = train.fit_retention(d, rows)
    result = dict(
        train=len(d["label"]), concentration=alpha, train_retention=retention[0]
    )
    del d
    for key in ("selection", "transfer"):
        d = registered_observations(key)
        report = transition_report(d, models)
        report["retention"] = retention_report(d, rows, retention)
        print(key, report["retention"]["brier"], flush=True)
        result[key] = report
        print(key, report["overlap"], flush=True)
        summary = report["groups"]["all"]["means"]
        for k in ("same-JAG", "repeat-scene", "repeat-J", "repeat-JAG", "repeat-mix"):
            print(k, summary[k], flush=True)
    result["seconds"] = time.monotonic() - start
    p.write_json(train.REPEATS / "transitions.json", result)


@torch.inference_mode()
def retention_study():
    """Evaluate held-out predictions without using a detection threshold."""
    import train

    _, net, _ = train.load_model(train.RETENTION / "retention.pt")
    rows = net.rows.cpu().double().numpy()
    reported = json.loads((train.RETENTION / "normal.json").read_text())
    first = json.loads((train.REPEATS / "transitions.json").read_text())
    regression = train.fit_retention(registered_observations("train"), rows)
    results = {}
    for part in ("selection", "transfer"):
        data = train.normal_data(part, joint=True)
        pairs = train.aligned_repeats(part, data)
        d = registered_observations(part)
        target, _, brier = retention_errors(d, rows, regression)
        np.testing.assert_allclose(
            brier["ag"].mean(),
            first[part]["retention"]["brier"]["ag"],
            rtol=0,
            atol=1e-12,
        )
        values = train.repeat_forecasts(net, data, pairs)
        if train.forecast_means(values) != reported["retention"][part]["forecast"]:
            raise ValueError(f"Forecast mismatch in {part}")
        current = {k: v.cpu().double().numpy() for k, v in values.items()}
        check_output("repeat target", target, current["observed"])
        blocks = d["block"]
        compare = block_interval(blocks)
        constant = train.repeat_forecasts(net, data, pairs, "constant")
        current["constant_identity"] = constant["center_identity"].cpu().numpy()
        current["linear_brier"] = brier["ag"]
        contrasts = {}
        for a, b in (
            ("retention_brier", "constant_brier"),
            ("retention_brier", "linear_brier"),
            ("center_identity", "constant_identity"),
            ("center_identity", "scene_identity"),
            ("product_identity", "center_identity"),
            ("product_identity", "scene_identity"),
            ("product_set", "center_set"),
            ("product_set", "scene_set"),
        ):
            both = np.isfinite(current[a]) & np.isfinite(current[b])
            contrasts[f"{a} vs {b}"] = (
                compare(current[a] - current[b], blocks) if both.all() else None
            )
        shape = {
            k: train.measure(net, data, control=k)["shape_loss"].cpu().double().numpy()
            for k in (None, "constant", "fixed-set")
        }
        frames = data["frame"].cpu().numpy()
        _, indices = np.unique(frames, return_inverse=True)
        for k in ("constant", "fixed-set"):
            contrasts[f"shape vs {k}"] = block_interval(indices // 4)(
                shape[None] - shape[k], indices // 4
            )
        group = {}
        for name, index in (
            ("thing", d["label"] < 8),
            ("wrong", d["label"] != d["semantic"]),
        ):
            mask = torch.as_tensor(index, device=data["feature"].device)
            group[name] = dict(
                rows=int(index.sum()),
                **train.forecast_means({k: v[mask] for k, v in values.items()}),
            )
        results[part] = dict(contrasts=contrasts, groups=group)
        print(part, contrasts, flush=True)
    p.write_json(train.RETENTION / "contrasts.json", results)


def change_inputs(edge, nearby, cells, distance):
    """First scan only. Do not feed the response, class or later pose to the predictor."""
    x = edge.astype(np.float64)
    valid = nearby[:, :, None]
    count = valid.sum(1)
    weight = valid / count.clip(min=1)[:, None]
    avg = (x * weight).sum(1)
    std = np.sqrt((np.square(x - avg[:, None]) * weight).sum(1))
    # Physical edge 6 repeats range and feature 13 repeats center confidence.
    physical = [0, 1, 2, 3, 4, 5, 7]
    evidence = [8, 9, 10, 11, 12, 14, 15]
    return {
        "R": np.log1p(distance.astype(float)[:, None]),
        "P": np.column_stack((count, avg[:, physical], std[:, physical])),
        "N": cells.astype(float),
        "E": np.column_stack((avg[:, 8:], std[:, evidence])),
    }


def observed_changes(part):
    """Pair visible edges and cells with three distinct later measurements."""
    import train

    pairs = train.repeat_observations(part)
    idx = pairs["index"].numpy()
    if np.any(np.diff(idx) <= 0):
        raise ValueError("Unordered matched centers")
    offset = 0
    parts = []
    for _, obs in train.normal_observations(part):
        d = obs["data"]
        stop = offset + len(d["slot"])
        a, b = np.searchsorted(idx, [offset, stop])
        if a < b:
            loc = idx[a:b] - offset
            x = {
                k: d[k].numpy()[loc]
                for k in (
                    "frame",
                    "slot",
                    "edges",
                    "nearby",
                    "range",
                    "context",
                    "feature",
                    "label",
                    "semantic",
                    "a_ids",
                    "g_ids",
                    "reference_ids",
                )
            }
            for key in ("frame", "slot"):
                check_output("change " + key, x[key], pairs[key][a:b].numpy())
            risk = change_inputs(x["edges"], x["nearby"], x["context"], x["range"])
            diff = np.square(
                x["feature"].astype(float) - pairs["next_feature"][a:b].numpy()
            )
            err = np.column_stack((diff[:, :48].sum(1), diff[:, 48:].sum(1)))
            parts.append(
                dict(
                    risk,
                    error=err,
                    H=x["semantic"][:, None],
                    A=x["a_ids"],
                    G=x["g_ids"],
                    J=x["reference_ids"],
                    thing=x["label"] < 8,
                    wrong=x["label"] != x["semantic"],
                )
            )
        offset = stop
    data = {k: np.concatenate([s[k] for s in parts]) for k in parts[0]}
    tensor = (pairs["before"] - pairs["after"]).square().sum(1).numpy()
    error = np.column_stack((data.pop("error"), tensor))
    if not np.isfinite(error).all() or len(error) != len(idx):
        raise ValueError("Invalid repeated observation")
    return data, error, pairs["block"].numpy()


CHANGE_INPUTS = ("R", "RP", "RN", "RE", "RPN", "RPE", "RNE", "RPNE")


def scale_score(log_v, target):
    """The conditional mean of the nonnegative change minimizes this score."""
    ratio = target * np.exp(-log_v)
    return log_v + ratio, 1 - ratio


def fit_change(x, y, *, ranked=False):
    """Joint optimization of four separable convex log-link regressions."""
    from scipy.optimize import minimize

    n, d = x.shape
    mean, scale = x.mean(0), np.ones(d) if ranked else x.std(0).clip(min=1e-8)
    z = np.column_stack((np.ones(n), (x - mean) / scale))
    target = np.column_stack((y, y[:, :2].mean(1)))

    def loss(t):
        beta = t.reshape(d + 1, 4)
        cost, grad = scale_score(z @ beta, target)
        v = cost.sum() / n + 0.0005 * np.square(beta[1:]).sum()
        g = (z.T @ grad) / n
        g[1:] += 0.001 * beta[1:]
        return v, g.ravel()

    fit = minimize(
        loss,
        np.zeros(4 * (d + 1)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=2000, ftol=1e-13, gtol=1e-8, maxls=40),
    )
    value, grad = loss(fit.x)
    norm = float(np.abs(grad).max())
    if not fit.success or not np.isfinite(value) or norm > 1e-5:
        raise ArithmeticError(f"Change fit failed at {norm}: {fit.message}")
    return dict(
        center=mean.tolist(),
        scale=scale.tolist(),
        beta=fit.x.reshape(d + 1, 4).tolist(),
        value=float(value),
        gradient=norm,
        iterations=fit.nit,
    )


def predict_change(x, fit):
    z = (x - fit["center"]) / fit["scale"]
    b = np.array(fit["beta"])
    return z @ b[1:] + b[0]


def change_summary(y, eta, units, groups):
    v = np.exp(eta)
    score = scale_score(eta, y)[0]
    order = np.argsort(v, kind="stable")
    k = len(v) // 10
    row = dict(
        score=float(score.mean()),
        observed=float(y.mean()),
        predicted=float(v.mean()),
        magnitude=float(y.mean() * units),
        calibration=float((y / v).mean()),
    )
    for name, s in {"low": order[:k], "high": order[-k:], **groups}.items():
        row[name] = dict(
            n=len(y[s]),
            score=float(score[s].mean()),
            observed=float(y[s].mean()),
            predicted=float(v[s].mean()),
        )
    return row, score


def change_report(d, change, block, units, fits):
    y = change / units
    estimates = {"constant": np.zeros((len(y), 4))}
    for key, fit in fits.items():
        x = np.column_stack([d[c] for c in key])
        estimates[key] = predict_change(x, fit)
    groups = {k: d[k] for k in ("thing", "wrong")}
    compare = block_interval(block)
    pairs = (
        ("R", "constant"),
        ("RP", "R"),
        ("RN", "R"),
        ("RE", "R"),
        ("RPN", "RP"),
        ("RPN", "RN"),
        ("RPN", "constant"),
        ("RPNE", "RPN"),
        ("RPNE", "RPE"),
        ("RPNE", "RNE"),
        ("RPNE", "constant"),
    )
    report = {}
    score = {k: [] for k in estimates}
    for j, task in enumerate(("appearance", "geometry", "physical")):
        rows = {}
        for key, prediction in estimates.items():
            rows[key], loss = change_summary(
                y[:, j], prediction[:, j], units[j], groups
            )
            score[key].append(loss)
        contrasts = {
            f"{a} vs {b}": compare(score[a][j] - score[b][j], block) for a, b in pairs
        }
        report[task] = dict(models=rows, contrasts=contrasts)
    separate = {}
    for key, eta in estimates.items():
        joint = scale_score(eta[:, 3], y[:, :2].mean(1))[0]
        delta = (score[key][0] + score[key][1]) / 2 - joint
        separate[key] = dict(
            shared=float(joint.mean()), difference=compare(delta, block)
        )
    return dict(
        rows=len(y),
        groups={k: int(v.sum()) for k, v in groups.items()},
        tasks=report,
        separate=separate,
    )


def change_study():
    import train

    start = time.monotonic()
    d, change, _ = observed_changes("train")
    units = change.mean(0)
    fits = {}
    for key in CHANGE_INPUTS:
        fit = fit_change(np.column_stack([d[c] for c in key]), change / units)
        fits[key] = fit
        print(
            f"{key}, {fit['iterations']} iterations, gradient {fit['gradient']:.2e}, {time.monotonic() - start:.1f}s",
            flush=True,
        )
    result = dict(train=len(change), units=units.tolist(), fits=fits)
    del d, change
    for part in ("selection", "transfer"):
        report = change_report(*observed_changes(part), units, fits)
        for name, task in report["tasks"].items():
            print(
                part,
                name,
                {k: v["score"] for k, v in task["models"].items()},
                flush=True,
            )
        result[part] = report
    result["seconds"] = time.monotonic() - start
    p.write_json(train.REPEATS / "changes.json", result)


def history_tables(ids, groups, y, size):
    """Smoothed empirical means. Training keys exclude their entire source block."""
    keys = groups[:, None] * size + ids
    total = (groups.max() + 1) * size

    def joint(v):
        return (
            np.bincount(
                keys.ravel(), weights=np.repeat(v, ids.shape[1]), minlength=total
            ).reshape(-1, size)
            / ids.shape[1]
        )

    counts = joint(np.ones(len(groups)))
    sums = np.stack([joint(y[:, j]) for j in range(y.shape[1])], axis=-1)

    def estimate(n, s):
        base = s.sum(1, keepdims=True) / n.sum(1)[:, None, None]
        return (s + base) / (n[:, :, None] + 1)

    n = counts.sum(0, keepdims=True)
    s = sums.sum(0, keepdims=True)
    hold = estimate(n - counts, s - sums)
    return estimate(n, s)[0], hold[groups[:, None], ids].mean(1)


def empirical_ranks(x, sorted_train):
    """Centered mid-ranks. All tied observations get the same value."""
    ranked = np.empty_like(x, dtype=np.float64)
    for j, col in enumerate(sorted_train.T):
        v = x[:, j]
        a = np.searchsorted(col, v, side="left")
        b = np.searchsorted(col, v, side="right")
        ranked[:, j] = (a + b) / len(col) - 1
    return ranked


HISTORY_INPUTS = (
    "RPNE",
    "RPNEH",
    "RPNEHJ",
    "RPNEHAG",
    "RPNEHJA",
    "RPNEHJG",
    "RPNEHJAG",
)


def history_report(part, data, change, groups, dictionary, order, fits, reference):
    units = np.array(reference["units"])
    y = change / units
    bound = np.array([4, 4, 2]) / units
    if (y > bound).any():
        raise ValueError("Change target outside physical limits")
    base = np.column_stack([data[c] for c in "RPNE"])
    original = predict_change(base, reference["fits"]["RPNE"])[:, :3]
    guesses = {
        "unit": np.zeros_like(original),
        "original": original,
        "projected": original,
    }
    for k, w in dictionary.items():
        data[k] = w[data[k]].mean(1)
        guesses[k] = np.log(data[k])
    ranks = {k: empirical_ranks(data[k], v) for k, v in order.items()}
    for key, fit in fits.items():
        inp = np.column_stack([ranks[c] for c in key])
        guesses[key] = predict_change(inp, fit)[:, :3]
    compare = block_interval(groups)
    report = {}
    pairs = [
        ("projected", "original"),
        ("RPNE", "projected"),
        ("RPNE", "unit"),
        ("RPNEH", "RPNE"),
        ("RPNEHJ", "RPNEH"),
        ("RPNEHAG", "RPNEH"),
        ("RPNEHJAG", "RPNEH"),
        ("RPNEHJAG", "RPNEHAG"),
        ("RPNEHJAG", "RPNEHJG"),
        ("RPNEHJAG", "RPNEHJA"),
        ("RPNEHJ", "RPNEHAG"),
    ]
    for c in "HJAG":
        pairs.extend([(c, "unit"), (c, "RPNE")])
    for j, variable in enumerate(("appearance", "geometry", "physical")):
        summaries, losses = {}, {}
        for name, g in guesses.items():
            eta = g[:, j]
            bad = eta > np.log(bound[j])
            if name != "original":
                eta = np.minimum(eta, np.log(bound[j]))
            item, score = change_summary(
                y[:, j], eta, units[j], {k: data[k] for k in ("thing", "wrong")}
            )
            item.update(
                outside=int(bad.sum()), peak=float(np.exp(eta.max()) * units[j])
            )
            summaries[name] = item
            losses[name] = score
        baseline = reference[part]["tasks"][variable]["models"]["RPNE"]
        np.testing.assert_allclose(
            summaries["original"]["score"], baseline["score"], atol=1e-12, rtol=0
        )
        report[variable] = dict(
            models=summaries,
            contrasts={
                f"{a} vs {b}": compare(losses[a] - losses[b], groups) for a, b in pairs
            },
        )
        print(
            part,
            variable,
            {k: (round(v["score"], 5), v["outside"]) for k, v in summaries.items()},
            flush=True,
        )
    return report


def history_study():
    import train

    start = time.monotonic()
    reference = json.loads((train.REPEATS / "changes.json").read_text())
    d, change, block = observed_changes("train")
    units = np.array(reference["units"])
    np.testing.assert_array_equal(change.mean(0), units)
    y = change / units
    dictionary = {}
    for k in "HJAG":
        dictionary[k], d[k] = history_tables(
            d[k], block, y, p.CLASSES if k == "H" else train.NREF
        )
    order = {k: np.sort(d[k], axis=0) for k in HISTORY_INPUTS[-1]}
    ranks = {k: empirical_ranks(d[k], v) for k, v in order.items()}
    del d
    fits = {}
    for key in HISTORY_INPUTS:
        x = np.column_stack([ranks[k] for k in key])
        fits[key] = fit_change(x, y, ranked=True)
        print(
            f"{key} gradient {fits[key]['gradient']:.2e}, {time.monotonic() - start:.1f}s",
            flush=True,
        )
    del x, ranks
    out = dict(fits=fits, train=len(y))
    for part in ("selection", "transfer"):
        out[part] = history_report(
            part, *observed_changes(part), dictionary, order, fits, reference
        )
    out["seconds"] = time.monotonic() - start
    p.write_json(train.REPEATS / "history.json", out)


def direction_priors(d):
    """Both assignments face the same later-row priors in held-out evaluation."""
    import train
    from templates import normalize

    cls = d["band"] * p.CLASSES + d["label"]
    cells = cls[:, None] * train.NREF + d["next_reference_ids"]
    shape = (4, p.CLASSES, train.NREF)
    counts = np.bincount(cells.ravel(), minlength=np.prod(shape)).reshape(shape) / 4
    base = normalize(counts.sum(1) + 1)
    return np.log(base), np.log(normalize(counts + base[:, None, :]))


def directional_losses(d, model, priors):
    from templates import directions
    from scipy.special import logsumexp

    out = []
    for start in range(0, len(d["feature"]), 512):
        sl = slice(start, start + 512)
        b = d["band"][sl]
        prior = priors[0][b]
        oracle = priors[1][b, d["label"][sl]]
        ids = d["next_reference_ids"][sl]
        current = d["reference_ids"][sl]
        obs = {}
        losses = {}
        for k, section in (("A", slice(0, 48)), ("G", slice(48, 112))):
            x = directions(d["feature"][sl, section].astype(float))
            mu, kappa, pole = model[k]
            obs[k] = pole + (x @ mu.T - 1) * kappa
            losses[k + "_given_row"] = -np.take_along_axis(obs[k], ids, axis=1).mean(1)
        obs["AG"] = obs["A"] + obs["G"]
        known = {}
        for k, measured in obs.items():
            joint = prior + measured
            log_density = logsumexp(joint, axis=1)
            post = joint - log_density[:, None]
            matched = np.take_along_axis(post, ids, axis=1)
            known[k] = logsumexp(oracle + measured, axis=1)
            losses[k + "_density"] = -log_density
            losses[k + "_later"] = -matched.mean(1)
            losses[k + "_set"] = -logsumexp(matched, axis=1)
            losses[k + "_mass"] = np.exp(np.take_along_axis(post, current, axis=1)).sum(
                1
            )
        losses["gain"] = (
            losses["A_density"] + losses["G_density"] - losses["AG_density"]
        )
        losses["known_gain"] = known["AG"] - known["A"] - known["G"]
        losses["combined_over_A"] = losses["AG_later"] - losses["A_later"]
        losses["combined_over_G"] = losses["AG_later"] - losses["G_later"]
        out.append(losses)
    return {k: np.concatenate([v[k] for v in out]) for k in out[0]}


def directional_report(d, models, priors):
    compare = block_interval(d["block"])
    scores = {}
    summary = {}
    for name, model in models.items():
        loss = directional_losses(d, model, priors)
        if not all(np.isfinite(v).all() for v in loss.values()):
            raise ArithmeticError(f"Invalid directional loss in {name}")
        scores[name] = loss
        item = dict(all={k: compare(v, d["block"]) for k, v in loss.items()})
        for k, subset in (
            ("thing", d["label"] < 8),
            ("wrong", d["label"] != d["semantic"]),
        ):
            item[k] = {field: float(x[subset].mean()) for field, x in loss.items()}
        summary[name] = item
        print(
            name,
            [
                round(loss[k].mean(), 4)
                for k in (
                    "A_given_row",
                    "G_given_row",
                    "gain",
                    "known_gain",
                    "A_later",
                    "G_later",
                    "AG_later",
                )
            ],
            flush=True,
        )
    contrasts = {}
    for a, b in (
        ("same-spread", "same-pooled"),
        ("same-learned", "same-spread"),
        ("repeat-spread", "repeat-pooled"),
        ("repeat-learned", "repeat-spread"),
        ("repeat-pooled", "same-pooled"),
        ("repeat-spread", "same-spread"),
        ("repeat-learned", "same-learned"),
    ):
        contrasts[f"{a} vs {b}"] = {
            k: compare(scores[a][k] - scores[b][k], d["block"]) for k in scores[b]
        }
    return dict(rows=len(d["feature"]), models=summary, contrasts=contrasts)


def directional_study():
    import train
    from templates import fit_directions

    start = time.monotonic()
    initial = torch.load(train.INITIAL, map_location="cpu", weights_only=True)
    rows = initial["network"]["rows"].double().numpy()
    d = registered_observations("train")
    priors = direction_priors(d)
    models = {}
    result = dict(train=len(d["feature"]), concentration={})
    for key, idx in (("same", "reference_ids"), ("repeat", "next_reference_ids")):
        fitted = fit_directions(d["feature"], rows, d[idx])
        for name, model in fitted.items():
            tag = key + "-" + name
            models[tag] = model
            result["concentration"][tag] = {
                s: np.quantile(v[1], [0, 0.5, 1]).tolist() for s, v in model.items()
            }
    del d
    for part in ("selection", "transfer"):
        print(part, flush=True)
        result[part] = directional_report(registered_observations(part), models, priors)
    result["seconds"] = time.monotonic() - start
    p.write_json(train.REPEATS / "directions.json", result)


@torch.inference_mode()
def energy_parity():
    """Both initial states run from raw XYZI. Historical traces are outputs only."""
    import train

    start = time.monotonic()
    directory = train.ENERGY
    nets = [
        train.ATGFormer.load(directory / f"{k}.pt") for k in ("reference", "initial")
    ]
    a, b = [net.state_dict() for net in nets]
    if [k for k in a if not torch.equal(a[k], b[k])] != ["decoder.value.weight"]:
        raise ValueError("Unexpected difference between the initial states")
    files = dict(native_sections())
    thresholds = json.loads((train.PAIRED / "calibration.json").read_text())
    expected = [
        np.load(path / "scores.npy", mmap_mode="r") for path in (SERVE, ADDITIVE)
    ]
    names = ("paper", "additive")
    alarms = dict.fromkeys(names, 0)
    maximum = {}
    count = 0
    for n, key in enumerate(DEV, 1):
        x = np.frombuffer(p.read_bytes(*key), "<f4").reshape(-1, 4)
        with np.load(SERVE / "dev" / f"{key[0]}-{key[1]}.npz") as old:
            for name, model, scores in zip(names, nets, expected):
                trace = {}
                values = model.predict(x, trace=trace)
                check_output("point identities", trace["slots"], old["slots"])
                check_output(
                    "ordered rows",
                    trace["reference_ids"].cpu().numpy(),
                    old["reference_ids"],
                )
                check_output(
                    "classes", trace["energy"].argmin(1).cpu().numpy(), old["semantic"]
                )
                for j, k in enumerate(train.MEASUREMENTS[:3]):
                    check_output(k, trace["contextual"][:, j].cpu().numpy(), old[k])
                for tensor, keys in (
                    (
                        "raw",
                        (
                            "ambiguity",
                            "appearance_radius",
                            "geometry_distance",
                            "scale_error",
                            "joint_distance",
                        ),
                    ),
                    (
                        "latent",
                        ("A", "G", "interaction") if name == "paper" else ("A", "G"),
                    ),
                ):
                    for j, k in enumerate(keys):
                        v = trace[tensor][:, j].cpu().numpy()
                        maximum[k] = max(
                            maximum.get(k, 0.0), float(np.abs(v - old[k]).max())
                        )
                        np.testing.assert_allclose(
                            v, old[k], atol=1e-10, rtol=1e-12, err_msg=k
                        )
                original = scores[files[key]]
                check_output(f"{key} {name}", values.view("u4"), original.view("u4"))
                cutoff = thresholds[name]["threshold"]
                check_output("alarms", values > cutoff, original > cutoff)
                alarms[name] += int((values > cutoff).sum())
                del trace
            count += len(old["slots"])
        if n % 16 == 0 or n == 1:
            print(
                f"{n}/{len(DEV)} raw scans, {count:,} returns, {time.monotonic() - start:.1f}s",
                flush=True,
            )
    if count != 22825494:
        raise ValueError("Incomplete live inheritance")
    result = dict(
        scans=len(DEV),
        returns=count,
        alarms=alarms,
        max_error=maximum,
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(directory / "parity.json", result)
    print(result)


def observed_normals(model, part):
    """One native pass for both matched repeats and all sampled known labels."""
    import train

    names = ("slot", "reference_ids", "range", "frame", "label")
    samples = train.known_samples(part)
    print(part, len(samples), "labeled normal files", flush=True)
    # A failed numerical fit must not discard hundreds of native forward
    # passes. Reuse only the exact same encoder, weights, scans and queries.
    path = train.ENERGY / f"observed-{part}.pt"
    producer = dict(
        training=p.digest(train.__file__),
        state=p.digest(train.ENERGY / "initial.pt"),
        normals=train.normal_version(),
        part=part,
    )
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        # Read the original experiment as historical evidence for follow-up
        # analyses only. Never feed its outputs into a model fit or use
        # these files to skip a forward pass of a changed training program.
        historical = "84b6483eb95454458d79a89e23ae24c92792baa9aa059a8d1fb2d09ba620458a"
        if model is None and saved["producer"]["training"] == historical:
            producer["training"] = historical  # train.py at 7ea58ff
        if saved["producer"] != producer:
            raise ValueError("Changed normal energy inputs")
        data = saved["data"]
        for k in names:
            torch.testing.assert_close(
                data[k], torch.cat([b[k] for b in samples.values()]), atol=0, rtol=0
            )
    elif model is None:
        raise FileNotFoundError(path)
    else:
        data = train.energy_predictions(model, samples, verify=True, semantics=True)
        train.disk_save(dict(producer=producer, data=data), path)
    idx = train.repeat_observations(part)["index"]
    rows = train.energy_data(part)
    pairs = {
        k: torch.cat([b[k] for b in rows.values()]) for k in next(iter(rows.values()))
    }
    for k in names:
        torch.testing.assert_close(data[k][idx], pairs[k], atol=0, rtol=0)
    pairs.update({k: data[k][idx] for k in ("wrong", "ce", "score")})
    return data, pairs


def score_calibration(data, fits):
    """Compare class likelihood at fixed logits under global and point temperatures."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    logits = data["logits"].double().numpy()
    labels = data["label"].numpy()
    n = len(labels)
    logits -= logits[np.arange(n), labels, None]
    margin = np.partition(logits, -2, axis=1)[:, -2:]
    h = -np.log1p(margin[:, 1] - margin[:, 0])
    design = np.column_stack((np.ones(n), h, data["score"].numpy()))
    result = {}
    values = {}
    for name, cols in (
        ("global", [0]),
        ("confidence", [0, 1]),
        ("energy", [0, 2]),
        ("both", [0, 1, 2]),
    ):
        x = design[:, cols]

        def evaluate(w, *, loss_only=False):
            z = logits * np.exp(-(x @ w))[:, None]
            loss = logsumexp(z, axis=1)
            if loss_only:
                return loss
            expected = (z * np.exp(z - loss[:, None])).sum(1)
            return loss.mean(), -x.T @ expected / n

        if name not in fits:
            # Every model includes the global temperature as a submodel.
            fit = minimize(
                evaluate,
                np.zeros(len(cols)),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=200, gtol=1e-8, ftol=1e-13),
            )
            if not fit.success or abs(fit.jac).max() > 1e-6:
                raise ValueError(
                    f"Log-temperature fit failed: {name} {fit.message}, {fit.jac}"
                )
            fits[name] = fit.x.tolist()
        score = evaluate(np.asarray(fits[name]), loss_only=True)
        values[name] = score
        result[name] = dict(loss=float(score.mean()), weights=fits[name])
    block = torch.unique_consecutive(data["frame"], return_inverse=True)[1].numpy() // 4
    compare = block_interval(block)
    tests = {}
    for a, b in (
        ("global", "energy"),
        ("confidence", "energy"),
        ("confidence", "both"),
    ):
        delta = values[a] - values[b]
        tests[f"{b} vs {a}"] = {
            group: dict(rows=int(keep.sum()), **compare(delta[keep], block[keep]))
            for group, keep in (
                ("all", labels >= 0),
                ("things", labels < 8),
                ("stuff", labels >= 8),
                ("wrong", data["wrong"].numpy()),
            )
        }
    return dict(
        rows=n, semantic=float(data["ce"].double().mean()), fits=result, gains=tests
    )


def energy_signal():
    """Can a single normal observation forecast later loss of corroboration?"""
    import train

    start = time.monotonic()
    model = train.ATGFormer.load(train.ENERGY / "initial.pt")
    result = {"semantic": {}}
    temperatures = {}
    for part in ("train", "selection", "transfer"):
        labeled, d = observed_normals(model, part)
        result["semantic"][part] = score_calibration(labeled, temperatures)
        print(part, "normal calibration", result["semantic"][part]["fits"], flush=True)
        del labeled
        if part == "train":
            fitted = {
                outcome: [
                    train.energy_link(d, outcome, score=use) for use in (False, True)
                ]
                for outcome in ("change", "motion")
            }
            result["links"] = {
                k: [w.tolist() for w in pair] for k, pair in fitted.items()
            }
        block = d["block"].numpy()
        compare = block_interval(block)
        table = dict(
            observed=len(block), wrong=int(d["wrong"].sum()), ce=float(d["ce"].mean())
        )
        for key, weights in fitted.items():
            base, full = [train.link_loss(d, key, w).numpy() for w in weights]
            v = d["score"]
            low, high = torch.quantile(v, v.new_tensor([0.1, 0.9]))
            table[key] = dict(
                slope=float(weights[1][-1]),
                overall=float(d[key].mean()),
                low=float(d[key][v <= low].mean()),
                high=float(d[key][v >= high].mean()),
                base=float(base.mean()),
                full=float(full.mean()),
                gain=compare(base - full, block),
                by_group={
                    name: dict(
                        rows=int(group.sum()),
                        **compare((base - full)[group], block[group]),
                    )
                    for name, group in (
                        ("things", d["label"].numpy() < 8),
                        ("stuff", d["label"].numpy() >= 8),
                        ("wrong", d["wrong"].numpy()),
                    )
                },
            )
        result[part] = table
        print(part, table, time.monotonic() - start, flush=True)
    result.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(train.ENERGY / "signal.json", result)


def conditional_change(data, fitted):
    """Score the locations of the measured mass conditional on its group total."""
    from scipy.optimize import minimize
    import train

    n = len(data["block"])
    group = np.column_stack(
        (
            data["frame"].numpy(),
            data["label"].numpy(),
            np.searchsorted(train.BANDS, data["range"].numpy(), side="right"),
        )
    )
    _, idx, size = np.unique(group, axis=0, return_inverse=True, return_counts=True)
    keep = size[idx] > 1
    idx, size = np.unique(idx[keep], return_inverse=True, return_counts=True)[1:]
    block = data["block"].numpy()[keep]
    compare = block_interval(block)
    logits = np.partition(data["logits"].double().numpy()[keep], -2, axis=1)
    h = -np.log1p(logits[:, -1] - logits[:, -2])
    features = np.column_stack((h, data["score"].numpy()[keep]))
    features -= np.column_stack(
        [np.bincount(idx, weights=x) / size for x in features.T]
    )[idx]
    report = dict(total=n, compared=len(idx), groups=len(size))

    for name in ("change", "motion"):
        y = data[name].numpy()[keep]
        total = np.bincount(idx, weights=y)
        scores = {}
        for model, cols in (("confidence", [0]), ("energy", [1]), ("both", [0, 1])):
            x = features[:, cols]

            def loss(w, *, report=False):
                s = x @ w
                m = np.full(len(size), -np.inf)
                np.maximum.at(m, idx, s)
                e = np.exp(s - m[idx])
                denom = np.bincount(idx, weights=e)
                diff = y * (s - (m + np.log(denom / size))[idx])
                if report:
                    return diff
                grad = x.T @ (e * (total / denom)[idx] - y)
                return -diff.mean() + 0.5e-5 * (w @ w), grad / len(y) + 1e-5 * w

            key = name + "-" + model
            if key not in fitted:
                fit = minimize(
                    loss,
                    np.zeros(len(cols)),
                    jac=True,
                    method="BFGS",
                    options=dict(gtol=1e-9),
                )
                if abs(fit.jac).max() > 1e-8:
                    raise ValueError(fit.message)
                fitted[key] = fit.x.tolist()
            scores[model] = loss(np.asarray(fitted[key]), report=True)
        scores["joint_gain"] = scores["both"] - scores["confidence"]
        scores["derivative"] = features[:, 1] * y
        report[name] = {k: compare(v, block) for k, v in scores.items()}
    return report


def conditional_study():
    """Use only previously measured native normal inputs at their producing version."""
    import train

    fitted = {}
    report = {}
    for part in ("train", "selection", "transfer"):
        observed, data = observed_normals(None, part)
        data["logits"] = observed["logits"][train.repeat_observations(part)["index"]]
        report[part] = conditional_change(data, fitted)
        print(part, report[part], flush=True)
    report["fits"] = fitted
    p.write_json(train.ENERGY / "conditional.json", report)


def coverage_study():
    """Separate normal category dependence from empirical group sizes."""
    import train

    rng = np.random.default_rng(206)
    report = {}
    for part in ("train", "selection", "transfer"):
        data, _ = observed_normals(None, part)
        counts = data["frame"].unique_consecutive(return_counts=True)[1].tolist()
        rows = []
        start = 0
        for count in counts:
            sl = slice(start, start + count)
            start += count
            x, y = data["score"][sl], data["label"][sl]
            band = np.searchsorted(train.BANDS, data["range"][sl].numpy(), side="right")
            group = band * 2 + data["wrong"][sl].numpy()
            sets = [np.flatnonzero(group == k) for k in np.unique(group)]
            row = [train.class_transport(x, y)]
            for groups in ([np.arange(count)], sets):
                draws = []
                for _ in range(16):
                    perm = np.arange(count)
                    for ids in groups:
                        perm[ids] = rng.permutation(ids)
                    draws.append(train.class_transport(x, y[perm]))
                row.append(np.mean(draws, axis=0))
            rows.append(row)
        values = np.asarray(rows)
        values = np.concatenate((values, values[:, :, :1] - values[:, :, 1:]), 2)
        block = np.arange(len(rows)) // 4
        compare = block_interval(block)
        table = {}
        for j, key in enumerate(("total", "location", "shape")):
            a, b, c = values[:, :, j].T
            table[key] = dict(
                observed=float(a.mean()),
                shuffled=float(b.mean()),
                matched=float(c.mean()),
                excess=compare(a - b, block),
                adjusted=compare(a - c, block),
            )
        report[part] = dict(coverage=train.nominal_coverage(data), discrepancy=table)
        print(part, table, flush=True)
    p.write_json(train.ENERGY / "coverage.json", report)


def enrollment_rows():
    """Reconstruct ordered (frame, slot, class) from the fit at f1f66f4.

    The random stream uses a local position in the historical 128-file list.
    Its label reader retained only singleton mappings within the metric range.
    The separate 512 queries created by the dataset are not the fit's draws.
    """
    import train

    rows = []
    for local in (0, 16, 33, 50, 67, 84, 101, 118):
        frame = int(np.linspace(0, 448, 128, dtype=int)[local])
        _, slots, labels, *_ = p.normal_scan(206, frame)
        rng = np.random.default_rng([206, local, 7301])
        i = np.sort(rng.choice(np.flatnonzero(labels >= 0), 512, replace=False))
        rows.append(np.column_stack((np.full(len(i), frame), slots[i], labels[i])))
    if tuple(int(row[0, 0]) for row in rows) != train.ENROLLMENT:
        raise ValueError("Enrollment identities changed")
    rows = np.concatenate(rows)
    return rows, np.random.default_rng(206).permutation(len(rows))[: train.NREF]


def enrollment_data(part):
    import train

    fields = ("feature", "label", "semantic", "frame")
    blocks = [obs["data"] for _, obs in train.normal_observations(part)]
    x, y, host, frames = (torch.cat([b[k] for b in blocks]).numpy() for k in fields)
    if y.min() < 0 or x.shape[1] != 112:
        raise ValueError("Unmapped retrieval example")
    for v in (x[:, :48], x[:, 48:]):
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=2e-6, rtol=0)
    return x.astype(np.float64), y, host, frames


def enrollment_panel(part, train_x, train_y, base, tags, draws):
    """Test disjoint queries. Reference tags annotate results after nearest search."""
    from templates import support_distances

    x, y, host, frame = enrollment_data(part)
    block = np.unique(frame, return_inverse=True)[1].ravel() // 4
    compare = block_interval(block)
    known = np.isin(y, tags)
    available = np.isin(y, np.unique(train_y))
    sets = dict(
        all=y >= 0,
        represented=known,
        missing=~known & available,
        absent=~known & ~available,
        wrong=host != y,
    )
    sets.update({str(c): y == c for c in np.unique(y)})
    metrics = ("appearance", "geometry", "first", "fourth", "gap", "agreement")
    outcomes = {k: np.empty((len(v), len(x), len(metrics))) for k, v in draws.items()}
    for start in range(0, len(x), 2048):
        sl = slice(start, start + 2048)
        original = support_distances(x[sl], base, tags)
        for name, choices in draws.items():
            for j, ids in enumerate(choices):
                a, g, top, origin = (
                    original
                    if ids is None
                    else support_distances(
                        x[sl], train_x[ids], train_y[ids], base=original
                    )
                )
                gap = top[:, 0] - (a + g) / 2
                if gap.min() < -1e-12:
                    raise ValueError("Joint distance below both independent minima")
                outcomes[name][j, sl] = np.column_stack(
                    (a, g, top[:, 0], top[:, -1], gap, origin == y[sl])
                )
    averages = {k: v.mean(axis=0) for k, v in outcomes.items()}
    table = {}
    for group, keep in sets.items():
        if not keep.any():
            continue
        totals = {k: v[:, keep].mean(axis=1) for k, v in outcomes.items()}
        details = dict(
            rows=int(keep.sum()),
            scans=int(len(np.unique(frame[keep]))),
            wrong=int((host[keep] != y[keep]).sum()),
        )
        for name, v in totals.items():
            details[name] = dict(mean=v.mean(0).tolist(), sd=v.std(0).tolist())
        if group in ("all", "wrong", "missing", "represented", "absent"):
            for a, b in (
                ("balanced", "uniform"),
                ("balanced", "greedy"),
                ("greedy", "uniform"),
            ):
                delta = averages[a][keep] - averages[b][keep]
                details[f"{a}-{b}"] = {
                    k: compare(v, block[keep]) for k, v in zip(metrics, delta.T)
                }
        table[group] = details
    return table


def enrollment_study():
    """Do real templates cover rare known observations under matched budgets?"""
    import train
    from templates import extend_coverage, extra_indices

    rows, idx = enrollment_rows()
    tags = rows[idx, 2]
    seed = torch.load(train.INITIAL, map_location="cpu", weights_only=True)
    base = train.recovered_rows(seed["sensor"]).float().double().numpy()
    x, y, _, _ = enrollment_data("train")
    classes, counts = np.unique(y, return_counts=True)
    if len(y) != 802816 or len(classes) != 17 or counts.min() < 4:
        raise ValueError("Training support changed")
    budget = 4 * len(classes)
    draws = dict(
        original=[None],
        uniform=[],
        balanced=[],
        greedy=[extend_coverage(x, base, budget)],
    )
    for j in range(8):
        for name in ("uniform", "balanced"):
            draws[name].append(extra_indices(y, j, balanced=name == "balanced"))
    report = dict(
        enrollment=rows[idx].tolist(),
        pool=np.bincount(rows[:, 2], minlength=p.CLASSES).tolist(),
        supply=np.bincount(tags, minlength=p.CLASSES).tolist(),
        supplements={
            name: [np.bincount(y[i], minlength=p.CLASSES).tolist() for i in ids]
            for name, ids in draws.items()
            if name != "original"
        },
        measures=["appearance", "geometry", "first", "fourth", "gap", "agreement"],
    )
    for part in ("selection", "transfer"):
        report[part] = enrollment_panel(part, x, y, base, tags, draws)
        print(
            part, "missing", report[part]["missing"]["rows"], "observations", flush=True
        )
    p.write_json(train.ENERGY / "enrollment.json", report)


def ordered_values(x, base, extra):
    """Four original rows suffice even with all additional mass turned off."""
    from templates import marginal_distances

    a, g = marginal_distances(x, base)
    top = np.partition((a + g) / 2, 3, axis=1)[:, :4]
    top.sort(axis=1)
    a, g = marginal_distances(x, extra)
    d = torch.from_numpy((a + g) / 2)
    original = torch.from_numpy(top)
    values, index = torch.cat((original, d), 1).sort(dim=1, stable=True)
    return values, index, original, d < original[:, 3:]


def directional_readout(x, batch, w):
    from templates import ordered_attention

    values, index, original, _ = batch
    n = values.shape[1] - 4
    z = w[0] if len(w) == 1 else x @ w[1:] + w[0]
    mass = z.clamp(0, 1).expand(len(values), n)
    weights = torch.cat((torch.ones_like(original), mass), 1).gather(1, index)
    return ordered_attention(values, weights, 3), mass


@torch.no_grad()
def project_mass(w):
    """Euclidean projection for affine masses on the full observed feature ball."""
    if len(w) == 1:
        w.clamp_(0, 1)
        return
    radius = np.sqrt(2) * (1 + 2e-6)
    b, v = w[0], w[1:]
    norm = v.norm(dim=0)
    d = torch.minimum(b, 1 - b)
    active = radius * norm > d
    r = ((norm + radius * d) / (1 + radius**2)).clamp(0, 0.5 / radius)
    scale = torch.where(active, r / norm.clamp_min(1.0e-30), 1.0)
    v.mul_(scale)
    z = radius * r
    b.copy_(torch.where(active, torch.where(b > 0.5, 1 - z, z), b))


def fit_allocation(x, y, frame, keys, base, extra, project):
    """Mechanism test only. These parameters never initialize the detector."""
    import train

    n = len(extra)
    parameters = {
        k: torch.zeros(shape, requires_grad=True, dtype=torch.float64)
        for k, shape in dict(shared=(1, 1), bias=(1, n), query=(113, n)).items()
    }
    optimizer = torch.optim.Adam(list(parameters.values()), lr=0.01)
    for step, file in enumerate(np.random.default_rng(206).permutation(keys)):
        indices = np.flatnonzero(frame == file)
        if len(indices) != 2048:
            raise ValueError("Incomplete scan in normal support study")
        inputs = torch.from_numpy(x[indices])
        label = torch.from_numpy(y[indices])
        ordered = ordered_values(inputs.numpy(), base, extra)
        with torch.no_grad():
            zero = inputs.new_zeros((1, 1))
            expected = ordered[2][:, -1]
            torch.testing.assert_close(
                directional_readout(inputs, ordered, zero)[0], expected, rtol=0, atol=0
            )
        optimizer.zero_grad(set_to_none=True)
        for w in parameters.values():
            score, _ = directional_readout(inputs, ordered, w)
            if step == 0:
                torch.testing.assert_close(score, expected, rtol=0, atol=0)
            loss, _ = train.class_transport(score, label)
            loss.backward()
        optimizer.step()
        if project:
            for w in parameters.values():
                project_mass(w)
    if not all(w.isfinite().all() for w in parameters.values()):
        raise ValueError("Nonfinite normal fit")
    return {name: w.detach() for name, w in parameters.items()}


@torch.no_grad()
def allocation_panel(part, base, extra, missing, weights):
    import train

    x, y, host, frame = enrollment_data(part)
    keys, idx = np.unique(frame, return_inverse=True)
    block = np.arange(len(keys)) // 4
    compare = block_interval(block)
    states = {
        "zero": torch.zeros(1, 1, dtype=torch.float64),
        "unit": torch.ones(1, 1, dtype=torch.float64),
        **weights,
    }
    scores = {k: np.empty(len(x)) for k in states}
    metrics = {k: [] for k in states}
    active = {k: np.zeros(2) for k in states}
    for key in keys:
        i = np.flatnonzero(frame == key)
        inputs = torch.from_numpy(x[i])
        labels = torch.from_numpy(y[i])
        ordered = ordered_values(inputs.numpy(), base, extra)
        for name, w in states.items():
            s, m = directional_readout(inputs, ordered, w)
            if name in ("zero", "unit"):
                check = ordered[2][:, 3] if name == "zero" else ordered[0][:, 3]
                torch.testing.assert_close(s, check, rtol=0, atol=0)
            metrics[name].append(train.class_transport(s, labels)[0].item())
            scores[name][i] = s.numpy()
            active[name] += [m[ordered[3]].sum().item(), int(ordered[3].sum())]
    group = dict(all=y >= 0, missing=np.isin(y, missing), wrong=host != y)
    result = {}
    for name, s in scores.items():
        a, b = active[name]
        result[name] = dict(
            discrepancy=float(np.mean(metrics[name])),
            mass=float(a / b),
            eligible=int(b),
            quantiles=np.quantile(s, [0, 0.25, 0.5, 0.75, 0.99, 1]).tolist(),
            mean={k: float(s[is_group].mean()) for k, is_group in group.items()},
        )
    for name in ("zero", "unit", "shared", "bias"):
        result["query-" + name] = dict(
            discrepancy=compare(np.subtract(metrics["query"], metrics[name]), block),
            **{
                k: compare(
                    (scores["query"] - scores[name])[is_group], block[idx[is_group]]
                )
                for k, is_group in group.items()
            },
        )
    return result


def allocation_study(project):
    import train
    from templates import extra_indices

    x, y, _, frame = enrollment_data("train")
    original, idx = enrollment_rows()
    seed = torch.load(train.INITIAL, map_location="cpu", weights_only=True)
    base = train.recovered_rows(seed["sensor"]).float().double().numpy()
    missing = np.setdiff1d(y, original[idx, 2])
    draws = {
        name: extra_indices(y, 0, balanced=name == "balanced")
        for name in ("uniform", "balanced")
    }
    excluded = frame[np.concatenate(list(draws.values()))]
    keys = np.setdiff1d(frame, excluded)
    if len(keys) != 271 or np.intersect1d(frame, train.ENROLLMENT).size:
        raise ValueError("Training and enrollment files overlap or changed")
    report = dict(files=keys.tolist(), missing=missing.tolist(), project=project)
    for arm, indices in draws.items():
        extra = x[indices]
        fitted = fit_allocation(x, y, frame, keys, base, extra, project)
        record = dict(
            indices=indices.tolist(),
            parameters={k: w.tolist() for k, w in fitted.items()},
        )
        report[arm] = record
        for part in ("selection", "transfer"):
            values = allocation_panel(part, base, extra, missing, fitted)
            record[part] = values
            print(
                arm,
                part,
                {
                    k: round(v["discrepancy"], 6)
                    for k, v in values.items()
                    if "-" not in k
                },
                flush=True,
            )
    path = "allocation-projected.json" if project else "allocation.json"
    p.write_json(train.ENERGY / path, report)


def decoder_restorations(trained, initial):
    """Take joint or individual parameter interventions on the same input tokens."""
    from copy import deepcopy

    base = initial.state_dict()
    result = {}
    for group, fields in (
        ("first", ("attention.0.",)),
        ("second", ("attention.1.",)),
        ("spatial", ("attention.",)),
        ("value", ("value.", "radial")),
        ("output", ("norm.", "project.")),
    ):
        restored = deepcopy(trained)
        for k, v in restored.state_dict().items():
            if k.startswith(fields):
                v.copy_(base[k])
        result[group] = restored
    return result


def tail_statistics(values):
    """Strict exceedance at an empirical false-alarm budget, preserving ties."""
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite normal prediction")
    a, center, b = np.quantile(values, [0.25, 0.5, 0.75])
    if a >= b:
        raise ValueError("Degenerate normal IQR")
    cut = np.partition(values, -1 - len(values) // 10000)[-1 - len(values) // 10000]
    return dict(
        p99=float(np.quantile(values, 0.99)),
        high=float(cut),
        maximum=float(values.max()),
        width=float((cut - center) / (b - a)),
    )


def tail_panel(model, initial, points, baseline, record, calibration, panel, cache):
    import train

    decoders = decoder_restorations(model.decoder, initial.decoder)
    blocks = np.arange(len(points)) // 4
    variants = ("initial", "trained", *decoders.keys())
    by_scan = {k: [] for k in variants}
    scores = {k: [] for k in variants}
    d = {k: [] for k in variants}
    excursions = []
    for j, (key, sample) in enumerate(points.items()):
        x, slots, labels, *_ = p.normal_scan(*key)
        selected = sample["slot"].numpy()
        idx = np.searchsorted(slots, selected)
        np.testing.assert_array_equal(slots[idx], selected)
        np.testing.assert_array_equal(labels[idx], sample["label"].numpy())
        valid = labels >= 0
        inputs, violations = [], []

        def observe(layer, args, output):
            # Compare each value to its own neighborhood, before scan normalization.
            values, edges = args[1:3]
            neighbors = values[edges]
            high = output > neighbors.amax(1) + 1.0e-10
            low = output < neighbors.amin(1) - 1.0e-10
            violations.append((high | low).any(1).cpu().numpy()[valid])

        with (
            model.decoder.register_forward_pre_hook(
                lambda _, args: inputs.append(args[:4])
            ),
            model.decoder.attention[0].register_forward_hook(observe),
            model.decoder.attention[1].register_forward_hook(observe),
        ):
            live = model(x)
        (args,) = inputs
        if len(violations) != 2:
            raise ValueError("Unexpected number of attention layers")
        excursions.append(np.stack(violations, 1))
        if key not in cache:
            cache[key] = initial(x).cpu()
        raw = {"initial": cache[key], "trained": live}
        for name, decoder in decoders.items():
            raw[name] = decoder(*args)
        for k, y in raw.items():
            y = y.cpu()
            loss = train.class_transport(y[idx], sample["label"])[0]
            d[k].append(float(loss))
            values = y.numpy()[valid]
            scores[k].append(values)
            by_scan[k].append(tail_statistics(values)["width"])
        inputs.clear()
        del args, raw, live
        if (j + 1) % 16 == 0:
            print(f"Normal tails {panel} {j + 1}/{len(points)}", flush=True)

    for k, v in (("trained", record), ("initial", baseline)):
        np.testing.assert_array_equal(d[k], v["by_scan"])
    excursions = np.concatenate(excursions)
    scores = {k: np.concatenate(v) for k, v in scores.items()}
    stats = {k: tail_statistics(v) for k, v in scores.items()}
    target = scores["trained"] > stats["trained"]["high"]
    if calibration is not None:
        threshold, count = calibration
        if np.count_nonzero(scores["trained"] > threshold) != count:
            raise ValueError("Transfer alarms changed")
    compare = block_interval(blocks)
    for k, row in stats.items():
        top = scores[k] > row["high"]
        row.update(
            count=int(top.sum()),
            retained=int((target & top).sum()),
            loss=float(np.mean(d[k])),
            relative=compare(np.subtract(by_scan[k], by_scan["trained"]), blocks),
        )

    def rates(z):
        return [*z.mean(0).tolist(), float(z.any(1).mean())]

    return dict(
        points=len(target),
        outside=rates(excursions),
        tail_outside=rates(excursions[target]),
        stats=stats,
    )


@torch.inference_mode()
def tail_study():
    """Use only actual normal files to localize changes in the score tail."""
    import train

    start = time.monotonic()
    setup = EnergyStudy(deploy=False)
    directory = setup.output
    cuts = json.loads((directory / "calibration.json").read_text())
    transfer = json.loads((directory / "transfer.json").read_text())
    result = {}
    cached_source, cache = None, {}
    for name in setup.outputs:
        print(name, flush=True)
        report = json.loads((directory / f"{name}.json").read_text())
        history = report["history"]
        model = train.ATGFormer.load(directory / f"{name}.pt")
        source = "uniform-initial" if name == "uniform" else "initial"
        if cached_source != source:
            cached_source, cache = source, {}
        initial = train.ATGFormer.load(directory / f"{source}.pt")
        result[name] = {}
        for panel in ("selection", "transfer"):
            external = panel == "transfer"
            baseline = (
                json.loads((directory / "initial-transfer.json").read_text())
                if external
                else history["0"]
            )
            record = (
                report["transfer"] if external else history[str(report["selected"])]
            )
            calibration = (
                (cuts[name]["threshold"], sum(transfer["readouts"][name]["alarms"]))
                if external
                else None
            )
            result[name][panel] = tail_panel(
                model,
                initial,
                train.known_samples(panel),
                baseline,
                record,
                calibration,
                panel,
                cache,
            )
        del initial, model
    result.update(
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(directory / "tails.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "ablate",
            "diagnose",
            "verify",
            "development",
            "complete",
            "spatial",
            "submission",
            "associations",
            "strata",
            "shared",
            "inherit",
            "neural",
            "transitions",
            "changes",
            "history",
            "directions",
            "revisits",
            "surface",
            "inherit-retention",
            "inherit-energy",
            "energy-signal",
            "conditional",
            "coverage",
            "enrollment",
            "allocation",
            "allocation-projected",
            "tails",
            "energy-dev",
            "energy-full",
            "energy-transfer",
            "retention-dev",
            "retention-full",
            "retention-transfer",
            "retention-normal",
            "joint-dev",
            "joint-full",
            "generalization",
        ],
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.action in ("allocation", "allocation-projected"):
        with threadpool_limits(limits=1):
            return allocation_study(args.action == "allocation-projected")
    if args.action == "enrollment":
        with threadpool_limits(limits=1):
            return enrollment_study()
    if args.action == "coverage":
        with threadpool_limits(limits=1):
            return coverage_study()
    if args.action == "conditional":
        with threadpool_limits(limits=1):
            return conditional_study()
    if args.action == "directions":
        with threadpool_limits(limits=1):
            return directional_study()
    if args.action == "history":
        with threadpool_limits(limits=1):
            return history_study()
    if args.action == "changes":
        with threadpool_limits(limits=1):
            return change_study()
    if args.action == "transitions":
        with threadpool_limits(limits=1):
            return transition_study()
    if args.action == "surface":
        with threadpool_limits(limits=1):
            return surface_study()
    if args.action == "revisits":
        with threadpool_limits(limits=1):
            return surface_forecasts()
    if args.action == "shared":
        with threadpool_limits(limits=1):
            return shared()
    if args.action == "spatial":
        with threadpool_limits(limits=1):
            return spatial_support()
    p.configure_runtime()
    with threadpool_limits(limits=p.THREADS):
        if args.action == "generalization":
            return generalization(SharedStudy())
        if args.action in ("inherit", "inherit-retention"):
            import train

            return inherit(
                train.SHARED if args.action == "inherit" else train.RETENTION
            )
        if args.action == "tails":
            return tail_study()
        if args.action == "energy-dev":
            return development(EnergyStudy(deploy=True))
        if args.action == "energy-full":
            study = EnergyStudy(deploy=False)
            return complete(study.output, study)
        if args.action == "energy-transfer":
            return generalization(EnergyStudy(deploy=True))
        if args.action == "energy-signal":
            return energy_signal()
        if args.action == "inherit-energy":
            return energy_parity()
        if args.action == "retention-normal":
            return retention_study()
        if args.action == "retention-dev":
            return development(RetentionStudy())
        if args.action == "retention-transfer":
            return generalization(RetentionStudy())
        if args.action == "retention-full":
            import train

            return complete(train.RETENTION, RetentionStudy)
        if args.action == "neural":
            return neural()
        if args.action == "strata":
            return strata()
        if args.action == "associations":
            return associations()
        if args.action == "submission":
            return submission()
        if args.action == "joint-dev":
            return development(SharedStudy())
        if args.action == "joint-full":
            import train

            return complete(train.SHARED, SharedStudy)
        if args.action == "development":
            return development(ForecastStudy())
        if args.action == "complete":
            import train

            return complete(train.PAIRED, ForecastStudy)
        if args.action == "verify":
            return verify()
        if args.action == "diagnose":
            return diagnose()
        scores, meta = build_controls(args.workers)
        result = report(scores, meta)
        p.write_json(SERVE / "ablation.json", result)
        write_table(result)
        p.write_json(SERVE / "diagnostics.json", errors(scores, meta, result))


if __name__ == "__main__":
    main()
