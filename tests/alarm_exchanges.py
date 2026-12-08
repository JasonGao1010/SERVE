"""Export changed alarms and cutoff ties in the official scan and original slot coordinates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p


def compare(parent, candidate, output):
    if output.exists():
        raise FileExistsError(output)
    scans = p.Scans()
    records = [json.loads((path / "result.json").read_text()) for path in (parent, candidate)]
    signatures = [json.loads((path / "point-signatures.json").read_text()) for path in (parent, candidate)]
    scores = []
    for path, record in zip((parent, candidate), records):
        if (record["population"] != scans.manifest["sha256"] or record["host"] != p.HOST_SHA
                or record["score_sha256"] != p.digest(path / "scores.npy")):
            raise ValueError(f"Population or scores changed in {path}")
        scores.append(np.load(path / "scores.npy", mmap_mode="r"))
    if records[1]["parent_checkpoint"] != records[0]["checkpoint"]:
        raise ValueError("The candidate was evaluated against a different parent")
    offsets = 0
    chunks = []
    # An event stores source manifest index, original slot, binary label, both alarms and both ties.
    dtype = np.dtype([("scan", "<i4"), ("slot", "<i4"), ("budget_denominator", "<i4"),
                      ("label", "i1"), ("old_alarm", "?"), ("new_alarm", "?"),
                      ("old_tie", "?"), ("new_tie", "?")])
    for i, raw in enumerate(scans):
        if (signatures[0][i][1:] != signatures[1][i][1:]
                or hashlib.sha256(np.ascontiguousarray(raw["slots"])).hexdigest() != signatures[0][i][2]):
            raise ValueError(f"Slot or semantic mismatch on scan {i}")
        mask = raw["targets"] >= 0
        slots, labels = raw["slots"][mask], raw["targets"][mask]
        old, new = (values[offsets:offsets+len(slots)] for values in scores)
        offsets += len(slots)
        for denom in records[0]["ceilings"]:
            a, b = [record["ceilings"][denom]["threshold"] for record in records]
            old_alarm, new_alarm = old > a, new > b
            old_tie, new_tie = old == a, new == b
            changed = (old_alarm != new_alarm) | old_tie | new_tie
            events = np.empty(changed.sum(), dtype=dtype)
            for field, value in zip(dtype.names, (i, slots[changed], int(denom), labels[changed],
                                                   old_alarm[changed], new_alarm[changed],
                                                   old_tie[changed], new_tie[changed])):
                events[field] = value
            chunks.append(events)
    if any(offsets != len(values) for values in scores):
        raise ValueError("Incomplete score population")
    events = np.concatenate(chunks)
    for denom, record in records[1]["ceilings"].items():
        rows = events[events["budget_denominator"] == int(denom)]
        positive = rows["label"] == 1
        if (np.sum(positive & rows["old_alarm"] & ~rows["new_alarm"]) != record["lost"]
                or np.sum(positive & ~rows["old_alarm"] & rows["new_alarm"]) != record["gained"]
                or np.sum(~positive & rows["new_tie"]) != record["ties"]):
            raise ValueError("Point identities disagree with the official counts")
    with output.open("xb") as stream:
        np.savez_compressed(stream, events=events, parent=records[0]["checkpoint"], candidate=records[1]["checkpoint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "candidate", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.parent, args.candidate, args.output)
