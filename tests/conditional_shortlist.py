"""Test source-only physical shortlist proposals against registered normal peers."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train


def panel(folder, split, records):
    with np.load(folder / "cohort.npz") as data:
        rows = (data["split"] == split) & data["ordinary"] & data["peer_valid"]
        values = {k: data[k][rows] for k in ("frame", "slot", "peer_slot", "measured", "peer_measured",
                                             "ordinary_weight", "peer_label")}
    for frame in np.unique(values["frame"]):
        mask = values["frame"] == frame
        for shift, slots, target in ((0, "slot", "measured"), (-1, "peer_slot", "peer_measured")):
            raw = p.read_normal_record(records[frame + shift])
            ids = values[slots][mask]
            indices = np.searchsorted(raw["slots"], ids)
            if not np.array_equal(raw["slots"][indices], ids) or not raw["normal"][indices].all():
                raise ValueError("Registered observations lost their normal original slots")
            actual = train.measured_support(raw["xyzi"][:, :3])[indices]
            if not np.array_equal(actual, values[target][mask]):
                raise ValueError("Cached physical measurement differs from current raw geometry")
    return values


def conditional_peers(source, query, frame):
    nearest, gaps = [], []
    for f in np.unique(frame):
        indices = np.flatnonzero(frame == f)
        distances = cdist(query, source[indices], "sqeuclidean")
        local = distances.argmin(1)
        nearest.append(indices[local])
        gaps.append(distances[np.arange(len(query)), local])
    frames = np.argsort(np.stack(gaps, axis=1), axis=1, kind="stable")[:, :8]
    return np.take_along_axis(np.stack(nearest, axis=1), frames, axis=1)


def greedy(costs):
    # Minimize the expected residual over real peer outcomes, with one vote per training frame.
    best = np.full((len(costs), 1), np.inf)
    ids = []
    for _ in range(4):
        risk = np.minimum(best, costs).mean(0)
        risk[ids] = np.inf
        choice = int(risk.argmin())
        ids.append(choice)
        best = np.minimum(best, costs[:, choice:choice+1])
    return ids


def compare(fit, held, bank, scale, labels):
    x, y = (fit[k].astype(float) / scale for k in ("measured", "peer_measured"))
    q, target = (held[k].astype(float) / scale for k in ("measured", "peer_measured"))
    bank = bank / scale
    start = time.perf_counter()
    nearest = conditional_peers(x, q, fit["frame"])
    costs = cdist(y, bank, "sqeuclidean") / (2 * bank.shape[1])
    routes = dict(source=np.argsort(cdist(q, bank), kind="stable")[:, :4],
                  conditional_mean=np.argsort(cdist(y[nearest].mean(1), bank), kind="stable")[:, :4],
                  conditional_set=np.asarray([greedy(costs[group]) for group in nearest]))
    report = dict(selection_seconds=time.perf_counter()-start, frames={})
    for f in np.unique(held["frame"]):
        mask = held["frame"] == f
        w = held["ordinary_weight"][mask]
        category = held["peer_label"][mask]
        mapped = category >= 0
        row = dict(pairs=int(mask.sum()), mapped=int(mapped.sum()), sampled_mass=float(w.sum()))
        for key, ids in routes.items():
            selected = ids[mask]
            error = np.square(bank[selected] - target[mask, None]).mean(2) / 2
            covered = (labels[selected] == category[:, None]).any(1)
            row[key] = dict(mixture_cost=float(np.average(np.log(4)-logsumexp(-error, axis=1), weights=w)),
                            best_cost=float(np.average(error.min(1), weights=w)),
                            mapped_coverage=float(np.average(covered[mapped],weights=w[mapped])) if mapped.any() else None)
        report["frames"][int(f)] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = p.ROOT / "assets/runs"
    fit_scans, probe_scans, _ = p.normal_populations()
    records = dict(fit_scans + probe_scans)
    fit = panel(root / "normal-tail", 1, records)
    seed = root / "metric-normal/initial.pt"
    ckpt = torch.load(seed, map_location="cpu", weights_only=True)
    if not ckpt["normal_initialization"] or ckpt["steps"] != 0:
        raise ValueError("Expected the independently enrolled physical bank")
    state = ckpt["model"]
    base = "shortlist.verifier.compatibility."
    bank, scale = [state[base+k].numpy().astype(float) for k in ("profiles","scale")]
    labels = state["appearance_memory.classes"].numpy()
    report = dict(checkpoint=p.digest(seed), training_pairs=len(fit["frame"]),
                  training_frames=np.unique(fit["frame"]).tolist(), panels={})
    for folder in ("normal-tail", "normal-tail-later"):
        held = panel(root / folder, 2, records)
        if not set(held["frame"]).issubset(dict(probe_scans)) or max(fit["frame"]) >= min(held["frame"])-2:
            raise ValueError("Source and witness frames overlap the training period")
        report["panels"][folder] = compare(fit, held, bank, scale, labels)
    p.write_json(args.output, report)
