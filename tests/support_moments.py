"""Measure identifiable absolute and relative physical compatibility on registered normals."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from conditional_shortlist import panel, p
from scipy.optimize import nnls


def estimate_repeat_moments(source, peer, weights, scale):
    """Sampling-weighted affine conditional mean and nonnegative diagonal second central moment."""
    from scipy.optimize import nnls

    x, y = source.astype(float) / scale, peer.astype(float) / scale
    design = np.column_stack((np.ones(len(x)), x))
    w = np.sqrt(weights / weights.mean())[:, None]
    matrix = design * w
    mean = np.linalg.lstsq(matrix, y * w, rcond=None)[0]
    squared = np.square(y - design @ mean)
    variance = np.column_stack([nnls(matrix, target)[0] for target in (squared * w).T])
    return mean, variance, np.average(squared, axis=0, weights=weights)


def assess(data, bank, scale, mean, variance, constant):
    x, peer = (data[k].astype(float)/scale for k in ("measured", "peer_measured"))
    design = np.column_stack((np.ones(len(x)), x))
    prediction = design @ mean
    ids = np.argsort(cdist(x,bank), kind="stable")[:, :4]
    target = .5 * np.square(peer[:,None] - bank[ids]).mean(2)
    raw = .5 * np.square(x[:,None] - bank[ids]).mean(2)
    center = .5 * np.square(prediction[:,None] - bank[ids]).mean(2)
    routes = dict(observation=raw, mean=center, constant=center + .5*constant.mean(),
                  conditional=center + .5*(design @ variance).mean(1,keepdims=True))
    report = {}
    for frame in np.unique(data["frame"]):
        mask = data["frame"] == frame
        weights = data["ordinary_weight"][mask]
        row = dict(pairs=int(mask.sum()), mass=float(weights.sum()))
        for name, d in routes.items():
            error = d[mask]-target[mask]
            level = error.mean(1)
            contrast = error - level[:,None]
            row[name] = dict(level_mse=float(np.average(level**2, weights=weights)),
                             centered_mse=float(np.average((contrast**2).mean(1), weights=weights)))
        if not all(np.isclose(row["mean"]["centered_mse"], row[k]["centered_mse"], rtol=1.e-12, atol=1.e-14)
                   for k in ("constant","conditional")):
            raise ValueError("A shared variance term altered centered distances")
        report[int(frame)] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    key = "shortlist.verifier.compatibility."
    bank, scale = (state[key+k].numpy().astype(float) for k in ("profiles","scale"))
    root = p.ROOT / "assets/runs"
    fit_scans, probe_scans, _ = p.normal_populations()
    records = dict(fit_scans + probe_scans)
    data = panel(root/"normal-tail",1,records)
    if not set(data["frame"]).issubset(dict(fit_scans)):
        raise ValueError("Registered fit rows include non-optimizer scans")
    mean, variance, constant = estimate_repeat_moments(data["measured"], data["peer_measured"], data["ordinary_weight"], scale)
    result = dict(checkpoint=p.digest(args.checkpoint), fit_pairs=len(data["frame"]), mean=mean.tolist(),
                  variance=variance.tolist(), constant=constant.tolist(), panels={})
    for name in ("normal-tail","normal-tail-later"):
        held = panel(root/name,2,records)
        if not set(held["frame"]).issubset(dict(probe_scans)) or min(held["frame"])-2 <= max(data["frame"]):
            raise ValueError("Probe roles overlap the training period")
        result["panels"][name] = assess(held,bank/scale,scale,mean,variance,constant)
    p.write_json(args.output,result)
