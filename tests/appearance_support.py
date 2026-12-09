"""Compare volume-matched normal-template shapes in the accepted appearance coordinate."""
import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def collect_appearance_coordinates(model, host, frames, *, displacement=False, shared=False, ambiguity=False):
    values = []
    memory = model.appearance_memory
    for frame,record in frames:
        raw = p.read_normal_record(record)
        obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
        inp = train.native_measurements(obs,np.arange(len(obs.ids)))
        _,enc = model.encode_measurements(obs,inp)
        rows = p.normal_queries(frame,raw)
        a,b = (enc[k][rows] for k in ("appearance","alternate_appearance"))
        radius,ids = model.marginal(a,memory,b)
        q, delta = model.appearance_coordinates(a,b,memory)
        delta2 = delta.square().sum(1)
        picked = torch.linalg.vector_norm(q-memory.bank.cpu()[ids[:,-1]],dim=1)
        torch.testing.assert_close(radius.square(),picked.square()+delta2,rtol=1.e-12,atol=1.e-12)
        y = raw["allowed"][rows]
        values.append(dict(q=q.numpy(), nearest=ids[:,0].numpy(), radius=radius.numpy(), delta2=delta2.numpy(),
                           extra=enc["view_variance"][rows].double().cpu().numpy(), frame=np.full(len(q),frame),
                           slot=obs.ids[rows], label=np.where(y.any(1),y.argmax(1),-1),
                           semantic=obs.logits[rows].argmax(1).cpu().numpy()))
        if ambiguity:
            values[-1]["ambiguity"]=p.semantic_ambiguity(-obs.logits[rows]).cpu().numpy()
            values[-1]["host_wrong"]=y.any(1)&~y[np.arange(len(y)),values[-1]["semantic"]]
        if displacement:
            values[-1]["delta"]=delta.numpy()
        if shared:
            values[-1]["source_inputs"]=torch.cat((obs.logits[rows],enc["physical"][rows]),1).cpu().numpy()
            values[-1]["shared"]=enc["atg"][rows].flatten(1).cpu().numpy()
    return {k:np.concatenate([v[k] for v in values]) for k in values[0]}


def fit_appearance_shapes(bank, observations):
    q,ids = observations["q"],observations["nearest"]
    residual = q-bank[ids]
    n,d = q.shape
    eigen,basis = np.linalg.eigh(residual.T @ residual/n)
    if eigen.min() <= 0:
        raise ValueError("Full-rank pooled residual covariance required")
    coordinates = residual @ basis
    counts = np.bincount(ids,minlength=len(bank))
    squares = np.zeros_like(bank)
    np.add.at(squares,ids,coordinates**2)
    local = (squares + d*eigen)/(counts[:,None]+d)
    shapes = {}
    for name,v in (("isotropic",np.ones((1,d))),("shared",eigen[None]),("local",local)):
        precision = np.exp(np.log(v).mean(1,keepdims=True))/v
        tau2 = float(np.mean(coordinates**2 * (precision if len(precision)==1 else precision[ids])))
        shapes[name] = dict(precision=precision,tau2=tau2)
    return basis,counts,shapes


def measure(q,bank,basis,precision,tau2, *, fourth=False):
    centers = bank @ basis
    w = np.broadcast_to(precision,centers.shape)
    linear = centers*w
    offset = (linear*centers).sum(1)
    results = []
    for first in range(0,len(q),512):
        x = q[first:first+512] @ basis
        d2 = x**2 @ w.T - 2*(x @ linear.T) + offset
        if np.min(d2)<-1.e-8:
            raise ValueError("Negative squared Mahalanobis distance")
        evidence = math.log(len(bank)) - logsumexp(-np.maximum(d2,0)/(2*tau2),axis=1)
        columns = [2*tau2*evidence, evidence+.5*bank.shape[1]*math.log(2*math.pi*tau2)]
        if fourth:
            columns.extend((np.maximum(np.partition(d2,3,axis=1)[:,3],0), np.maximum(d2.min(1),0)))
        results.append(np.column_stack(columns))
    return np.concatenate(results).T


def assess(panel, scores, nll, threshold):
    alarm = scores > threshold
    stats = {}
    for k,mask in (("ordinary",np.ones(len(alarm),bool)),("host_wrong",(panel["label"]>=0)&(panel["semantic"]!=panel["label"])),
                   ("unmapped",panel["label"]<0)):
        stats[k]=dict(eligible=int(mask.sum()),alarms=int(alarm[mask].sum()))
    stats["mean_nll"] = float(nll.mean()) if nll is not None else None
    return stats


@torch.inference_mode()
def main(output):
    if output.exists():
        raise FileExistsError(output)
    model,host = train.load_model(train.V1_CHECKPOINT),p.FrozenHost()
    bank = model.appearance_memory.bank.detach().cpu().numpy()
    fit,probe,_ = p.normal_populations()
    _,scale,optimizer = train.normal_fit_groups(fit)
    groups = dict(fit=[(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)],
                  scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                  probe=[(f,r) for f,r in probe if f in (219,249,279,309)],
                  later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    started = time.perf_counter()
    data = {name:collect_appearance_coordinates(model,host,frames) for name,frames in groups.items()}
    preparation = time.perf_counter()-started
    basis,counts,shapes = fit_appearance_shapes(bank,data.pop("fit"))
    result = dict(checkpoint=p.digest(train.V1_CHECKPOINT),preparation_seconds=preparation,
                  frames={k:[f for f,_ in v] for k,v in groups.items()},template_counts=counts.tolist(),methods={})
    affine = model.view_affine.cpu().numpy()
    for name in ("fourth","isotropic","shared","local"):
        scores,ranked,nll,diagnostics = {},{},{},{}
        for panel,values in data.items():
            if name=="fourth":
                radius2,nll[panel] = values["radius"]**2,None
            else:
                square,nll[panel],fourth,nearest = measure(values["q"],bank,basis,**shapes[name],fourth=True)
                # Equal-weight mixture cost equals the nearest cost plus a penalty
                # for a small number of components close to that nearest one.
                effective = len(bank)*np.exp((nearest-square)/(2*shapes[name]["tau2"]))
                if effective.min()<1-1.e-8 or effective.max()>len(bank)+1.e-8:
                    raise ValueError("Gaussian component multiplicity outside its analytical limits")
                diagnostics[panel] = dict(nearest_squared=nearest, effective_components=effective)
                rank2 = fourth + values["delta2"]
                if name=="isotropic":
                    np.testing.assert_allclose(rank2,values["radius"]**2,rtol=1.e-11,atol=1.e-11)
                ranked[panel] = np.sqrt(rank2+values["extra"])*affine[0]+affine[1]
                radius2 = square + values["delta2"]
            scores[panel] = np.sqrt(radius2+values["extra"])*affine[0]+affine[1]
        for label,values,nlls in ((name,scores,nll),(name+"_fourth",ranked,{})):
            if not values:
                continue
            threshold = float(np.quantile(values["scale"],.99,method="higher"))
            result["methods"][label]=dict(q99=threshold,panels={
                k:assess(data[k],values[k],nlls.get(k),threshold) for k in ("probe","later")})
        if ranked:
            exchanges = {}
            for panel in ("probe","later"):
                rank_alarm = ranked[panel] > result["methods"][name+"_fourth"]["q99"]
                mix_alarm = scores[panel] > result["methods"][name]["q99"]
                unmapped = data[panel]["label"]<0
                exchanges[panel] = {}
                for key,mask in (("both",rank_alarm & mix_alarm), ("mixture_only",~rank_alarm & mix_alarm),
                                 ("fourth_only",rank_alarm & ~mix_alarm)):
                    group = mask & unmapped
                    exchanges[panel][key] = dict(count=int(group.sum()), **{
                        k:float(np.median(v[group])) if group.any() else None for k,v in diagnostics[panel].items()})
            result["methods"][name]["unmapped_exchange"] = exchanges
    result["wall_seconds"] = time.perf_counter()-started
    p.write_json(output,result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        main(args.output)
