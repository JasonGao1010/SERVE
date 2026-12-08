"""Compare jointly and individually trained response channels on the same archived Dev returns."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p


def compare(root, output):
    if output.exists():
        raise FileExistsError(output)
    scans = p.Scans()
    labels, instances, offsets = [], [], [0]
    for i, raw in enumerate(scans):
        y = raw["targets"]
        labels.append(y[y >= 0])
        ids = raw["instance"][y == 1].astype(np.int64)
        instances.append(np.where(ids > 0, (i + 1) * 65536 + ids, 0))
        offsets.append(offsets[-1] + len(labels[-1]))
    labels, instances = np.concatenate(labels), np.concatenate(instances)
    boundaries = np.flatnonzero(np.r_[True, np.diff([r["sequence"] for r in scans.records]) != 0, True])
    slices = [slice(offsets[i], offsets[j]) for i, j in zip(boundaries, boundaries[1:])]
    n = len(slices)
    resamples = np.random.default_rng(p.SEED).multinomial(n, np.full(n, 1 / n), 1000)
    draws = np.vstack([np.ones(n, dtype=int), resamples])
    ap, hits, records = {}, {}, {}
    modes = ("common", "contrast", "routing", "contrast-routing")
    paths = {"anchor": "compatibility-anchored-dev", "original": "unified-init-dev",
             **{k: f"response-{k}-dev" for k in modes}}
    identity = None
    for name, directory in paths.items():
        run = root / directory
        record = json.loads((run / "result.json").read_text())
        record_slots = [a[1:] for a in json.loads((run / "point-signatures.json").read_text())]
        if identity is None:
            identity = record_slots
        if (identity != record_slots or len(identity) != len(scans) or record["host"] != p.HOST_SHA
                or record["population"] != scans.manifest["sha256"] or p.digest(run / "scores.npy") != record["score_sha256"]):
            raise ValueError(f"Mismatched score or per-frame identities for {name}")
        s = np.load(run / "scores.npy", mmap_mode="r")
        ap[name] = p.sequence_ap(s, labels, slices, draws)
        ceiling = record["ceilings"]["10000"]
        hits[name] = s[labels == 1] > ceiling["threshold"]
        if (abs(ap[name][0] - record["metrics"]["AP"]) > 1.e-9 or hits[name].sum() != ceiling["detected"]
                or len(np.unique(instances[hits[name] & (instances > 0)])) != ceiling["instances"]):
            raise ValueError(f"Does not reproduce official AP, strict hits and identities for {name}")
        records[name] = record["score_sha256"]
    # AP is nonlinear and each constrained model is fitted separately. This contrast
    # measures non-additivity of the matched training conditions on the AP scale.
    joint = ap["contrast-routing"]
    interaction = (joint - ap["routing"]) - (ap["contrast"] - ap["anchor"])
    def measure(a):
        return dict(pp=float(a[0]), interval=np.quantile(a[1:], [.025, .975]).tolist())

    contrasts = {f"joint_minus_{k}": measure(joint - ap[k]) for k in ("anchor", "common", "contrast", "routing")}
    contrasts["joint_minus_additive"] = measure(interaction)
    # A post hoc multiplicity sensitivity on the four declared fits. With 1,000 draws
    # each extreme percentile here uses about six draws, and remains approximate.
    tail = .025 / len(modes)
    family = {k: np.quantile((ap[k] - ap["original"])[1:], [tail, 1-tail]).tolist() for k in modes}
    original = hits["anchor"]
    old = np.unique(instances[original & (instances > 0)])
    details = {}
    for name, current in hits.items():
        if name not in modes:
            continue
        new = np.unique(instances[current & (instances > 0)])
        lost, gained = np.setdiff1d(old, new), np.setdiff1d(new, old)
        masks = {"lost_instances": np.isin(instances, lost), "gained_instances": np.isin(instances, gained),
                 "retained_instances": np.isin(instances, np.intersect1d(old, new)), "no_instance_id": instances == 0}
        counts = {group: dict(old_hits=int((mask & original).sum()), new_hits=int((mask & current).sum()))
                  for group, mask in masks.items()}
        if (sum(row["old_hits"] for row in counts.values()) != original.sum()
                or sum(row["new_hits"] for row in counts.values()) != current.sum()):
            raise ValueError("Instance partitions do not account for every detected anomaly point")
        counts["old_hits_on_each_lost_instance"] = [int((original & (instances == key)).sum()) for key in lost]
        counts["new_hits_on_each_gained_instance"] = [int((current & (instances == key)).sum()) for key in gained]
        details[name] = counts
    p.write_json(output, dict(scores=records, sequences=n, comparisons=contrasts,
                              four_comparisons_vs_original=family, strict_anomaly_hits=details))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        compare(args.runs, args.output)
