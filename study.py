"""Paired evaluation and fixed-weight interventions. No fitting or model selection."""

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
    if not np.array_equal(actual, expected):
        count = int(np.count_nonzero(actual != expected))
        err = float(np.abs(actual - expected).max())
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


def bootstrap(scores, positive, slices, weights):
    """Exact pooled AP and strict recall in each whole-drive resample.

    Adapted from the fixed evaluator at 9a2ac34. Positive thresholds suffice for
    AP. Each represented drive can supply at most the entire false-alarm budget,
    so only its upper tail plus one pivot is needed to recover the strict cutoff.
    """
    levels = np.unique(scores[positive])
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
    return np.column_stack((np.concatenate(ap), recall))


def paired(candidate, reference):
    delta = candidate - reference
    return {
        name: dict(
            difference=float(x[0]),
            interval=np.quantile(x[1:], [0.025, 0.5, 0.975]).tolist(),
        )
        for name, x in zip(("AP", "strict_recall"), delta.T)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["ablate", "diagnose"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    p.configure_runtime()
    with threadpool_limits(limits=p.THREADS):
        if args.action == "diagnose":
            return diagnose()
        scores, meta = build_controls(args.workers)
        result = report(scores, meta)
        p.write_json(SERVE / "ablation.json", result)
        write_table(result)
        p.write_json(SERVE / "diagnostics.json", errors(scores, meta, result))


if __name__ == "__main__":
    main()
