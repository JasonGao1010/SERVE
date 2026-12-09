"""Test whether conditional semantic discrepancy has a context-dependent normal scale."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from physical_host_law import panel


@torch.no_grad()
def summary(prob, bins, frames, mapped):
    cdf = prob.cumsum(1)[:,:-1]
    truth = bins[:,None] <= torch.arange(cdf.shape[1])
    squared = (cdf - truth.float()).square()
    nll = -prob[torch.arange(len(bins)),bins].log()
    rows = {}
    for name,mask in (("mapped",mapped),("unmapped",~mapped),("all",np.ones_like(mapped))):
        rows[name] = []
        for f in np.unique(frames[mask]):
            take = mask & (frames==f)
            rows[name].append(dict(frame=int(f),count=int(take.sum()),nll=float(nll[take].mean()),
                                   ranked_brier=float(squared[take].mean()),
                                   upper_brier=float(squared[take,-1].mean())))
    return rows


def run(root):
    law = train.load_model(root/"semantic-law/model.pt",device="cpu").semantic_law
    # Separate the mean fit, calibration-law fit and the two outcome panels.
    fit = panel(root/"normal-tail",0,True)
    held = {name:panel(root/name,2,True) for name in ("normal-tail","normal-tail-later")}
    source = json.loads((root/"semantic-law/fit.json").read_text())
    seen = set(source["frames"])
    for group in (fit, *held.values()):
        if seen.intersection(group[2]):
            raise ValueError("Conditional score and rank fitting or held scans overlap")
        seen.update(group[2])
    def scores(group):
        with torch.no_grad():
            return law.raw(group[0],group[1])
    v = scores(fit)
    knots = torch.quantile(v,v.new_tensor([.25,.5,.75,.90,.95,.975,.99]))
    if torch.any(knots.diff()<=0):
        raise ValueError("Normal discrepancy quantiles are tied")
    bins = torch.bucketize(v,knots)
    base = bins.bincount(minlength=8).float()/len(v)
    x = fit[0]
    loc, scale = x.mean(0),x.std(0).clamp_min(1e-6)
    torch.manual_seed(206)
    model = nn.Sequential(nn.Linear(x.shape[1],32),nn.SiLU(),nn.Linear(32,8))
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.copy_(base.log())
    gen = torch.Generator().manual_seed(206)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    for _ in range(512):
        ix = torch.randint(len(x),(256,),generator=gen)
        loss = nn.functional.cross_entropy(model((x[ix]-loc)/scale),bins[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    reports = {}
    with torch.no_grad():
        for name,group in held.items():
            bins = torch.bucketize(scores(group),knots)
            pred = model((group[0]-loc)/scale).softmax(1)
            reports[name] = {arm:summary(prob,bins,*group[2:]) for arm,prob in
                             (("marginal",base.expand_as(pred)),("conditional",pred))}
    return dict(frames=np.unique(fit[2]).tolist(),samples=len(v),thresholds=knots.tolist(),panels=reports)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report=run(args.root)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
