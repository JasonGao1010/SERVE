"""Compare genuine enrolled conditional marks to shuffled and absent marks."""
import argparse
import json

import torch
from torch import nn

from pathlib import Path

from physical_host_law import evaluate, panel


def run(root):
    keys, marks, enrollment, _ = panel(root / "normal-tail", 0, True)
    fit = panel(root / "normal-tail", 1, True)
    held = {name: panel(root / name, 2, True) for name in ("normal-tail", "normal-tail-later")}
    seen = set()
    for frames in (enrollment, fit[2], *(v[2] for v in held.values())):
        if seen.intersection(frames):
            raise ValueError("Conditional enrollment, training and evaluation must use disjoint frames")
        seen.update(frames)
    x, y = fit[:2]
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    keys = (keys - mean) / scale
    shuffled = marks[torch.randperm(len(marks), generator=torch.Generator().manual_seed(421))]
    def features(points):
        points = (points - mean) / scale
        true, null = [], []
        for block in points.split(256):
            ids = torch.cdist(block, keys).topk(16, largest=False).indices
            true.append(marks[ids].mean(1))
            null.append(shuffled[ids].mean(1))
        return points, torch.cat(true), torch.cat(null)

    fit_inputs = features(x)
    held_inputs = {name: features(v[0]) for name, v in held.items()}
    result = {}
    for mode in ("absent", "shuffled", "enrolled"):
        torch.manual_seed(206)
        model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, y.shape[1]))
        # Zero initial projection gives all arms the exact no-memory prediction.
        projection = nn.Linear(y.shape[1], 48, bias=False)
        nn.init.zeros_(projection.weight)
        opt = torch.optim.Adam([*model.parameters(), *projection.parameters()], lr=0.003)
        generator = torch.Generator().manual_seed(206)
        def predict(inputs):
            points, true, null = inputs
            reference = true if mode == "enrolled" else null if mode == "shuffled" else torch.zeros_like(true)
            hidden = model[0](points) + projection(reference)
            return model[2](model[1](hidden)).log_softmax(1)
        for _ in range(512):
            ix = torch.randint(len(x), (256,), generator=generator)
            loss = -(y[ix] * predict(tuple(v[ix] for v in fit_inputs))).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        panels = {name: (held_inputs[name], *v[1:]) for name, v in held.items()}
        result[mode] = evaluate(predict, panels)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    report = run(args.root)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
