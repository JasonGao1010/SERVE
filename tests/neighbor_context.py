"""Test whether real surrounding cells predict independent appearance and geometry."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def collect(model, host, frames):
    samples = []
    for frame, record in frames:
        raw = p.read_normal_record(record)
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rows = p.normal_queries(frame, raw)
        evidence, parts = {}, {}
        out = model.predict(obs, evidence=evidence, decomposition=parts)
        assert np.array_equal(out["slots"], obs.ids)
        target = torch.cat([F.normalize(evidence[k][rows], dim=1) for k in ("appearance", "geometry")], 1)
        design = evidence["reference_context"][rows]
        residual = model.neighbor_residual(design, target)
        z = model.standardize(residual, 4)
        allowed = raw["allowed"][rows]
        mapped = allowed.any(1)
        host_class = obs.logits[rows].argmax(1).cpu().numpy()
        wrong = mapped & ~allowed[np.arange(len(rows)), host_class]
        term = parts["local_terms"][rows, 1]
        samples.append((frame, design.cpu().numpy(), target.cpu().numpy(), z.cpu().numpy(),
                        term.cpu().numpy(), wrong, ~mapped, residual.cpu().numpy(), host_class))
    return samples


def summarize(samples, weight, bias, mean):
    result = []
    for frame, x, y, z, term, wrong, unmapped, original, host_class in samples:
        rng = np.random.default_rng(206 + frame)
        conditional = x @ weight + bias
        shuffled = conditional[rng.permutation(len(x))]
        within_class = np.arange(len(x))
        for label in np.unique(host_class):
            ids = np.flatnonzero(host_class == label)
            within_class[ids] = rng.permutation(ids)
        predictions = (mean, conditional, shuffled, conditional[within_class])
        squared = np.column_stack([original, *[((y - yp)**2).sum(1) for yp in predictions]])
        masks = dict(all=np.ones(len(x), bool), wrong=wrong, unmapped=unmapped)
        groups = {k:dict(count=int(m.sum()), squared_sum=squared[m].sum(0).tolist())
                  for k,m in masks.items()}
        result.append(dict(frame=frame, groups=groups, raw_positive=int((z>0).sum()),
                           term_positive=int((term>0).sum()), term_saturated=int((term>=1).sum())))
    return result


def run(checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    p.configure_runtime()
    model, host = train.load_model(checkpoint), p.FrozenHost()
    fit, probe, _ = p.normal_populations()
    _, scale, optimizer = train.normal_fit_groups(fit)
    groups = dict(fit=[(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)],
                  scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                  probe=[(f,r) for f,r in probe if f in (219,249,279,309)],
                  later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    samples = collect(model, host, groups["fit"])
    x, y = [np.concatenate([s[i] for s in samples]).astype(np.float64) for i in (1,2)]
    center, mean = x.mean(0), y.mean(0)
    weight, _, rank, _ = np.linalg.lstsq(x-center, y-mean, rcond=None)
    bias = mean-center @ weight
    del x,y,samples
    result = dict(checkpoint=p.digest(checkpoint), rank=int(rank), groups={}, frames={k:[f for f,_ in v] for k,v in groups.items()},
                  order=["original","intercept","context","shuffled","within_host_class_shuffled"])
    for group in ("scale","probe","later"):
        samples = collect(model,host,groups[group])
        result["groups"][group] = summarize(samples,weight,bias,mean)
        if group=="scale":
            residuals = np.concatenate([((y-(x@weight+bias))**2).sum(1) for _,x,y,*_ in samples])
            result["scale_quartiles_q95"] = np.quantile(residuals,[.25,.5,.75,.95]).tolist()
    p.write_json(output,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.checkpoint,args.output)
