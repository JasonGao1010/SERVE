"""Predict the observed frozen host class distribution from normal scan geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def panel(path, split, context):
    with np.load(path / "cohort.npz") as data:
        rows = data["ordinary"] & (data["split"] == split)
        x = np.column_stack((data["range"].reshape(-1), data["measured"]))[rows]
        if context:
            x = np.column_stack((x, data["context"][rows]))
        y = data["host_prob"][rows]
        frame = data["frame"][rows]
        mapped = data["label"][rows] >= 0
    if not np.isfinite(x).all() or not np.allclose(y.sum(1), 1, atol=2e-6) or (y < 0).any():
        raise ValueError("Invalid observed geometry or host distribution")
    return torch.tensor(x).float(), torch.tensor(y).float(), frame, mapped


def evaluate(predict, held):
    reports = {}
    with torch.no_grad():
        for name, (points, obs, frames, mapped) in held.items():
            logp = predict(points)
            ce = -(obs * logp).sum(1).numpy()
            brier = (obs - logp.exp()).square().sum(1).numpy()
            rows = {}
            for group, selected in (("all", np.ones_like(mapped)), ("mapped", mapped), ("unmapped", ~mapped)):
                values = []
                for frame in np.unique(frames[selected]):
                    take = selected & (frames == frame)
                    values.append(dict(frame=int(frame), count=int(take.sum()),
                                       ce=float(ce[take].mean()), brier=float(brier[take].mean())))
                rows[group] = values
            reports[name] = rows
    return reports


def run(root, context):
    x, y, fit_frames, _ = panel(root / "normal-tail", 1, context)
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    held = {name: panel(root / name, 2, context) for name in ("normal-tail", "normal-tail-later")}
    if set(fit_frames) & set(np.concatenate([v[2] for v in held.values()])):
        raise ValueError("Fit and held scans overlap")
    result = {}
    for full in (False, True):
        torch.manual_seed(206)
        model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, y.shape[1]))
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        generator = torch.Generator().manual_seed(206)
        mask = torch.ones(x.shape[1])
        if not full:
            mask[1:9] = 0
        def predict(points):
            return model((points - mean) / scale * mask).log_softmax(1)
        for _ in range(512):
            ids = torch.randint(len(x), (256,), generator=generator)
            loss = -(y[ids] * predict(x[ids])).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        reports = evaluate(predict, held)
        name = "geometry" if full else "range"
        result[name + ("_context" if context else "")] = reports
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", action="store_true", help="Give both arms neighboring-cell host distributions.")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    report = run(args.root, args.context)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
