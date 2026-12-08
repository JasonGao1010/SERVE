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
    model,host = train.load_model(),p.FrozenHost()
    bank = model.appearance_memory.bank.detach().cpu().numpy()
    fit,probe,_ = p.normal_populations()
    _,scale,optimizer = train.normal_fit_groups(fit)
    groups = dict(fit=[(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)],
                  scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                  probe=[(f,r) for f,r in probe if f in (219,249,279,309)],
                  later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    started = time.perf_counter()
    data = {name:train.collect_appearance_coordinates(model,host,frames) for name,frames in groups.items()}
    preparation = time.perf_counter()-started
    basis,counts,shapes = train.fit_appearance_shapes(bank,data.pop("fit"))
    result = dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),preparation_seconds=preparation,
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


@torch.inference_mode()
def verify(checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    parent, candidate = train.load_model(), train.load_model(checkpoint)
    host = p.FrozenHost()
    memory = candidate.appearance_memory
    dist = memory.distribution
    basis = dist.basis.cpu().numpy()
    precision = (dist.log_precision-dist.log_precision.mean(1,keepdim=True)).exp().cpu().numpy()
    variance = float(dist.log_variance.exp())
    bank = memory.bank.cpu().numpy()
    affine = candidate.view_affine.cpu().numpy()
    fit,probe,_ = p.normal_populations()
    _,scale,_ = train.normal_fit_groups(fit)
    groups = dict(scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                  probe=[(f,r) for f,r in probe if f in (219,249,279,309)],
                  later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    result = dict(checkpoint=p.digest(checkpoint), observed=0, changed_scores=0, maximum_formula_error=0.,
                  prediction_seconds=[0.,0.], panels={})
    thresholds = None
    for group,frames in groups.items():
        rows_by_frame = []
        for index,(frame,record) in enumerate(frames):
            raw = p.read_normal_record(record)
            obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
            rows = p.normal_queries(frame,raw)
            snapshots = {}
            for n in ((0,1) if index%2==0 else (1,0)):
                model = (parent,candidate)[n]
                evidence = {}
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = model.predict(obs,evidence=evidence)
                torch.cuda.synchronize()
                result["prediction_seconds"][n] += time.perf_counter()-start
                assert np.array_equal(out["slots"],obs.ids) and torch.equal(out["logits"],obs.logits)
                assert torch.equal(out["semantic"],obs.logits.argmax(1))
                snapshots[n] = (out["score"].cpu().numpy(),evidence["reference_ids"].cpu().numpy())
                if n:
                    q,delta = model.appearance_coordinates(evidence["appearance"][rows],evidence["alternate_appearance"][rows],memory)
                    square,_ = measure(q.numpy(),bank,basis,precision,variance)
                    expected = np.sqrt(square+delta.square().sum(1).numpy()+evidence["view_variance"][rows].cpu().numpy())*affine[0]+affine[1]
                    actual = evidence["appearance_radius"][rows].cpu().numpy()
                    error = float(np.max(np.abs(expected-actual)))
                    if error > 1.e-8:
                        raise ValueError("Deployment and independent template distribution disagree")
                    result["maximum_formula_error"] = max(result["maximum_formula_error"],error)
                del evidence,out
            if not np.array_equal(snapshots[0][1],snapshots[1][1]):
                raise ValueError("Changing appearance support changed joint retrieval")
            result["observed"] += len(obs.ids)
            result["changed_scores"] += int((snapshots[0][0]!=snapshots[1][0]).sum())
            labels = raw["allowed"][rows]
            rows_by_frame.append((snapshots[0][0][rows],snapshots[1][0][rows],np.where(labels.any(1),labels.argmax(1),-1),
                                  obs.logits[rows].argmax(1).cpu().numpy()))
        old,new,labels,semantic = map(np.concatenate,zip(*rows_by_frame))
        if group=="scale":
            thresholds = [float(np.quantile(x,.99,method="higher")) for x in (old,new)]
            result["thresholds"] = thresholds
        else:
            data = dict(label=labels,semantic=semantic)
            result["panels"][group] = [assess(data,x,None,t) for x,t in zip((old,new),thresholds)]
    p.write_json(output,result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--checkpoint",type=Path,help="Verify the complete fitted field against the accepted deployment")
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.checkpoint:
            verify(args.checkpoint,args.output)
        else:
            main(args.output)
