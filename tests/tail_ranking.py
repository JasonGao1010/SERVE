"""Locate changes in anomaly/normal ordering after two complete, slot-aligned Dev-192 evaluations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p


def positive_ranks(anomaly, normal):
    """At each actual positive threshold, include the whole tie group for AP and half ties for AUROC."""
    normal = np.sort(normal)
    lower = np.searchsorted(normal, anomaly, side="left")
    upper = np.searchsorted(normal, anomaly, side="right")
    positives = len(anomaly) - np.searchsorted(np.sort(anomaly), anomaly, side="left")
    precision = positives / (positives + len(normal) - lower)
    wins = (lower + upper) * .5
    return precision, wins


def compare(reference, candidate, output):
    if output.exists():
        raise FileExistsError(output)
    scans = p.Scans()
    reports, signatures, scores = [], [], []
    for directory in (reference, candidate):
        report = json.loads((directory / "result.json").read_text())
        if (report["population"] != scans.manifest["sha256"] or report["host"] != p.HOST_SHA
                or p.digest(directory / "scores.npy") != report["score_sha256"]):
            raise ValueError("Input scores, host or population mismatch")
        reports.append(report)
        signatures.append(json.loads((directory / "point-signatures.json").read_text()))
        scores.append(np.load(directory / "scores.npy", mmap_mode="r"))
    if not all(len(rows) == len(scans) for rows in signatures):
        raise ValueError("Incomplete per-scan signatures")
    labels, instance_ids = [], []
    for i, raw in enumerate(scans):
        if (signatures[0][i][1:] != signatures[1][i][1:] or
                hashlib.sha256(np.ascontiguousarray(raw["slots"])).hexdigest() != signatures[0][i][2]):
            raise ValueError(f"Slot or semantic mismatch at scan {i}")
        eligible = raw["targets"] >= 0
        labels.append(raw["targets"][eligible])
        local = raw["instance"][raw["targets"] == 1].astype(np.int64)
        instance_ids.append(np.where(local > 0, (i+1)*65536 + local, 0))
    offsets = np.r_[0, np.cumsum([len(x) for x in labels])]
    labels = np.concatenate(labels)
    if any(x.shape != labels.shape for x in scores):
        raise ValueError("Eligible population differs")
    pos = labels == 1
    normals = [x[~pos] for x in scores]
    anomalies = [x[pos] for x in scores]
    n, m = len(normals[0]), len(anomalies[0])
    # Minimum allowed number of normal alarms to include an instance's best
    # positive return. Any normal tied with that return must also be alarmed.
    instance, reverse = np.unique(np.concatenate(instance_ids),return_inverse=True)
    peak_budgets = {}
    for name, a, b, report in zip(("reference","candidate"),anomalies,normals,reports):
        peak = np.full(len(instance),-np.inf,dtype=a.dtype)
        np.maximum.at(peak,reverse,a)
        budget = len(b) - np.searchsorted(np.sort(b),peak,side="left")
        for denom, ceiling in report["ceilings"].items():
            if int(((budget<=n//int(denom)) & (instance>0)).sum())!=ceiling["instances"]:
                raise ValueError("Instance peak alarm budgets disagree with official detections")
        peak_budgets[name] = budget
    strict = n//10000
    changed = (instance>0) & ((peak_budgets["reference"]<=strict)!=(peak_budgets["candidate"]<=strict))
    strict_exchange_budgets = {str(i):[int(a),int(b)] for i,a,b in
                               zip(instance[changed],peak_budgets["reference"][changed],peak_budgets["candidate"][changed])}
    precision = []
    for report, a, b in zip(reports, anomalies, normals):
        prec, wins = positive_ranks(a, b)
        if not np.allclose([100 * prec.mean(), 100 * wins.mean() / n],
                           [report["metrics"]["AP"], report["metrics"]["AUROC"]], rtol=0, atol=1.e-9):
            raise ValueError("Pointwise rank calculation differs from official metrics")
        precision.append(prec)
    # At the comparator's numerical threshold, count changes in the normal and anomaly
    # alarm sets separately. This diagnostic is sensitive to score-scale changes.
    fixed_cutoffs = {}
    for denominator, ceiling in reports[0]["ceilings"].items():
        threshold = ceiling["threshold"]
        counts = {}
        for name, (before, after) in (("normal", normals), ("anomaly", anomalies)):
            old, new = before > threshold, after > threshold
            counts[name] = dict(before=int(old.sum()), after=int(new.sum()),
                                entered=int((new & ~old).sum()), left=int((old & ~new).sum()))
        if counts["normal"]["before"] != ceiling["alarms"] or counts["anomaly"]["before"] != ceiling["detected"]:
            raise ValueError("Comparator alarms at its frozen cutoff differ from the official result")
        fixed_cutoffs[denominator] = dict(threshold=threshold, **counts)
    # These strata are defined once by the comparator; each score ranks precisely the same returns.
    buckets = np.zeros(n, dtype=np.int8)
    for denom in (100, 1000, 10000):
        buckets += normals[0] > reports[0]["ceilings"][str(denom)]["threshold"]
    groups = []
    for j, name in enumerate(("below_1pct_ceiling", "1pct_to_0.1pct", "0.1pct_to_0.01pct", "top_0.01pct")):
        keep = buckets == j
        net = sum(sign * positive_ranks(a, normal[keep])[1].sum()
                  for a, normal, sign in zip(anomalies, normals, (-1, 1)))
        groups.append(dict(reference_normal_stratum=name, normals=int(keep.sum()), net_pair_wins=float(net),
                           conditional_auroc_change_pp=100 * net / (m * int(keep.sum())),
                           total_auroc_contribution_pp=100 * net / (m * n)))
    observed = reports[1]["metrics"]["AUROC"] - reports[0]["metrics"]["AUROC"]
    if not np.isclose(sum(g["total_auroc_contribution_pp"] for g in groups), observed, atol=1.e-9, rtol=0):
        raise ValueError("Stratified pair counts do not recover full AUROC change")
    boundaries = np.flatnonzero(np.r_[True, np.diff([r["sequence"] for r in scans.records]) != 0, True])
    slices = [slice(offsets[a], offsets[b]) for a, b in zip(boundaries, boundaries[1:])]
    k = len(slices)
    resamples = np.random.default_rng(p.SEED).multinomial(k, np.ones(k) / k, 1000)
    draws = np.vstack([np.ones(k, dtype=int), resamples])
    difference = p.sequence_ap(scores[1], labels, slices, draws) - p.sequence_ap(scores[0], labels, slices, draws)
    movement = precision[1] - precision[0]
    if not np.isclose(100 * movement.mean(), difference[0], rtol=0, atol=1.e-9):
        raise ValueError("Paired pointwise AP changes do not sum to the official difference")
    # Partition the same positive identities by their comparator alarm budget.
    # Precision is still pooled over the entire evaluation for every return.
    positive_bucket = sum((anomalies[0] > reports[0]["ceilings"][str(d)]["threshold"]).astype(np.int8)
                          for d in (100, 1000, 10000))
    contributions = {}
    for j, name in enumerate(("below_1pct_ceiling", "1pct_to_0.1pct", "0.1pct_to_0.01pct", "top_0.01pct")):
        delta = movement[positive_bucket == j]
        contributions[name] = dict(positives=len(delta), contribution_pp=float(100*delta.sum()/m),
                                   precision_increased=int((delta>0).sum()), precision_decreased=int((delta<0).sum()))
    if not np.isclose(sum(g["contribution_pp"] for g in contributions.values()),difference[0],atol=1.e-9,rtol=0):
        raise ValueError("Positive strata do not recover the paired AP change")
    p.write_json(output, dict(reference_score_sha256=reports[0]["score_sha256"],
                             candidate_score_sha256=reports[1]["score_sha256"],
                             eligible=len(labels), positives=m, baseline_tail=groups, fixed_cutoffs=fixed_cutoffs,
                             baseline_positive_strata=contributions,
                             strict_exchange_budgets=strict_exchange_budgets,
                             ap_change_pp=difference[0], paired_interval_pp=np.quantile(difference[1:], [.025, .975]).tolist(),
                             positive_precision_increased=int((movement > 0).sum()),
                             positive_precision_decreased=int((movement < 0).sum()),
                             positive_precision_unchanged=int((movement == 0).sum())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("reference", "candidate", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    compare(args.reference, args.candidate, args.output)
