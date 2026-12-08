"""Test whether real surrounding cells predict independent appearance and geometry."""
import argparse
import json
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


def solve_neighbor_coordinates(x, y):
    """Least-squares conditional mean in the model's normalized appearance/geometry product space."""
    x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
    center, mean = x.mean(0), y.mean(0)
    weight, _, rank, _ = np.linalg.lstsq(x-center, y-mean, rcond=None)
    return weight, mean-center @ weight, mean, int(rank)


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
    weight,bias,mean,rank = solve_neighbor_coordinates(x,y)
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


@torch.inference_mode()
def verify(parent, candidate, output):
    if output.exists():
        raise FileExistsError(output)
    source = train.load_model(parent)
    control = train.load_model(parent)
    fitted = train.load_model(candidate)
    report = json.loads((candidate.parent/"neighbor-fit.json").read_text())
    control.evidence_location[4].fill_(report["original_q95"])
    control.evidence_width[4].fill_(report["original_iqr"])
    models = (source,control,fitted)
    fit_records, probe_records, _ = p.normal_populations()
    scale = [dict(fit_records)[f] for f in report["scale_frames"]]
    groups = dict(scale=list(zip(report["scale_frames"],scale)),
                  probe=[(f,r) for f,r in probe_records if f in (219,249,279,309)],
                  later=[(f,r) for f,r in probe_records if f in (319,329,339,349)])
    host = p.FrozenHost()
    result = dict(parent=p.digest(parent),candidate=p.digest(candidate),order=["original","scale_only","conditional"],
                  panels={},observed=0, changed_scores=[0,0])
    for panel, frames in groups.items():
        cohort, wrong, unmapped = [],[],[]
        for frame,record in frames:
            raw = p.read_normal_record(record)
            obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
            rows = p.normal_queries(frame,raw)
            allowed = raw["allowed"][rows]
            wrong.append(allowed.any(1) & ~allowed[np.arange(len(rows)),obs.logits[rows].argmax(1).cpu().numpy()])
            unmapped.append(~allowed.any(1))
            inputs = train.native_measurements(obs,np.arange(len(obs.ids)))
            scores = []
            for i,model in enumerate(models):
                state = {}
                out = model.predict_measurements(obs,inputs,evidence=state)
                assert torch.equal(out["logits"],obs.logits) and np.array_equal(out["slots"],obs.ids)
                if i==0:
                    ids = state["reference_ids"]
                    original_score = out["score"]
                else:
                    assert torch.equal(ids,state["reference_ids"])
                    result["changed_scores"][i-1] += int((out["score"]!=original_score).sum())
                scores.append(out["score"][rows].cpu().numpy())
            cohort.append(np.stack(scores,axis=1))
            result["observed"] += len(obs.ids)
        values = np.concatenate(cohort)
        if panel=="scale":
            threshold = np.quantile(values,.99,axis=0,method="higher")
            result["q99"] = threshold.tolist()
        else:
            alarms = values>threshold
            masks = dict(all=np.ones(len(values),bool),wrong=np.concatenate(wrong),unmapped=np.concatenate(unmapped))
            result["panels"][panel] = {name:dict(count=int(mask.sum()),alarms=alarms[mask].sum(0).tolist())
                                       for name,mask in masks.items()}
    p.write_json(output,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--candidate",type=Path,help="Compare the deployed fit to recalibration of the initial predictor")
    args = parser.parse_args()
    if args.candidate:
        verify(args.checkpoint,args.candidate,args.output)
    else:
        run(args.checkpoint,args.output)
