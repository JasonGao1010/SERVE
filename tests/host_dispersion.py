"""Fit dispersion at a fixed conditional mean of observed normal host probabilities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from physical_host_law import panel


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import energy_terms


def run(root):
    x, y, frames, _ = panel(root / "normal-tail", 1, True)
    held = {name: panel(root / name, 2, True) for name in ("normal-tail", "normal-tail-later")}
    if any(set(frames).intersection(h[2]) for h in held.values()):
        raise ValueError("Training scans overlap held scans")
    loc, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    x = (x-loc)/scale
    torch.manual_seed(206)
    model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(206)
    for _ in range(512):
        ix = torch.randint(len(x), (256,), generator=gen)
        loss = -(y[ix]*model(x[ix]).log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        _, b, c = energy_terms(model(x).softmax(1), y)
    constant = (-b.mean()/(2*c.mean())).clamp(0,1)
    gate = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    nn.init.zeros_(gate[-1].weight)
    nn.init.constant_(gate[-1].bias, constant.clamp(1e-4,1-1e-4).logit().item())
    opt = torch.optim.Adam(gate.parameters(), lr=0.003)
    for _ in range(512):
        ix = torch.randint(len(x), (256,), generator=gen)
        w = gate(x[ix]).flatten().sigmoid()
        loss = (w*(b[ix]+w*c[ix])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    reports = {}
    with torch.no_grad():
        for name,(points,obs,frame,mapped) in held.items():
            points = (points-loc)/scale
            mean = model(points).softmax(1)
            a,b,c = energy_terms(mean, obs)
            w = gate(points).flatten().sigmoid()
            values = dict(point=a, constant=a+constant*(b+constant*c), conditioned=a+w*(b+w*c), weight=w)
            reports[name] = {}
            for group,take in (("mapped",mapped),("unmapped",~mapped),("all",np.ones_like(mapped))):
                reports[name][group] = [
                    dict(frame=int(f), count=int((take & (frame==f)).sum()),
                         **{k:float(v[take & (frame==f)].mean()) for k,v in values.items()})
                    for f in np.unique(frame[take])]
    return dict(constant=float(constant), panels=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    result = run(args.root)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
