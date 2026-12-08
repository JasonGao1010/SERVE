"""Replace the learned G excess by conditional ray support on held full normal scans."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from ray_probability import evidence
from ray_support import rays,RayDensity,train,p


def distribution_map(ray,original):
    # Preserve empirical quantiles, including resolution in the upper and lower scale tails.
    levels=np.unique(np.r_[np.linspace(0,1,101),2.**-np.arange(2,16),1-2.**-np.arange(2,16)])
    x,y=np.quantile(ray,levels),np.quantile(original,levels)
    knots,start,count=np.unique(x,return_index=True,return_counts=True)
    return knots,np.add.reduceat(y,start)/count


@torch.inference_mode()
def run(output,head_path):
    if output.exists():
        raise FileExistsError(output)
    state=torch.load(head_path,map_location="cpu",weights_only=True)
    head=RayDensity(state["center"],state["scale"])
    head.load_state_dict(state)
    root=p.ROOT/"assets/runs"
    model=train.load_model(train.DEFAULT_CHECKPOINT)
    host=p.FrozenHost()
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    scale=train.normal_fit_groups(fit)[1]
    scale_ids=[scale[i][0] for i in np.linspace(0,len(scale)-1,8,dtype=int)]
    result=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),ray=p.digest(head_path),scale_frames=scale_ids,
                panels={},seen=0,score_changed=0)
    def read(f):
        raw=p.read_normal_record(records[f])
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        sample,enc=model.encode_measurements(obs,train.native_measurements(obs,np.arange(len(obs.ids))))
        return raw,obs,sample,enc
    def measure(xyz,rows):
        inputs=tuple(torch.from_numpy(v) for v in rays(xyz,rows))
        return evidence(head,inputs)[:,0]
    scale_ray,scale_old=[],[]
    for f in scale_ids:
        raw,obs,_,enc=read(f)
        ix=p.normal_queries(f,raw)
        scale_ray.append(measure(obs.xyz,ix))
        scale_old.append(enc["estimated_support"][ix].cpu().numpy())
    knots,values=distribution_map(np.concatenate(scale_ray),np.concatenate(scale_old))
    result["knots"]=knots.tolist()
    result["support"]=values.tolist()
    for name,frames in dict(scale=scale_ids,early=list(range(219,310,10)),later=list(range(319,350,10))).items():
        scores=[];wrong=[];unmapped=[];tails=[];costs=[]
        for f in frames:
            raw,obs,sample,enc=read(f)
            rows=p.normal_queries(f,raw)
            old=enc["estimated_support"]
            ev={}
            parent=model.score_encoded(sample,enc,evidence=ev)
            ids=ev["reference_ids"].cpu().numpy()
            del ev
            begin=time.perf_counter()
            ray=measure(obs.xyz,np.arange(len(obs.ids)))
            costs.append(time.perf_counter()-begin)
            replacement=torch.as_tensor(np.interp(ray,knots,values),device=old.device,dtype=old.dtype)
            enc["estimated_support"]=replacement
            ev={}
            edited=model.score_encoded(sample,enc,evidence=ev)
            np.testing.assert_array_equal(ids,ev["reference_ids"].cpu().numpy())
            assert torch.equal(edited["logits"],obs.logits) and torch.equal(parent["logits"],obs.logits)
            assert np.array_equal(raw["slots"],obs.ids) and torch.isfinite(edited["score"]).all()
            result["seen"]+=len(obs.ids)
            result["score_changed"]+=int((parent["score"]!=edited["score"]).sum())
            scores.append(torch.stack([parent["score"][rows],edited["score"][rows]],1).cpu().numpy())
            allowed=raw["allowed"][rows]
            pred=obs.logits[rows].argmax(1).cpu().numpy()
            wrong.append(allowed.any(1)&~allowed[np.arange(len(rows)),pred])
            unmapped.append(~allowed.any(1))
            tails.append([float(v[rows].mean()) for v in (old,replacement)])
        arr=np.concatenate(scores)
        if name=="scale":
            cutoff=np.quantile(arr,.99,axis=0,method="higher")
            result["q99"]=cutoff.tolist()
        alarm=arr>cutoff
        result["panels"][name]=dict(n=len(arr),mean_support=np.mean(tails,axis=0).tolist(),
            correlation=float(spearmanr(arr[:,0],arr[:,1]).statistic),
            gains=int((alarm[:,1]&~alarm[:,0]).sum()),losses=int((alarm[:,0]&~alarm[:,1]).sum()),
            ray_seconds=float(np.mean(costs)),alarms={
                k:dict(n=int(mask.sum()),counts=alarm[mask].sum(0).tolist())
                for k,mask in dict(all=np.ones(len(arr),bool),wrong=np.concatenate(wrong),unmapped=np.concatenate(unmapped)).items()})
    result["advance"]=bool(len(knots)>1 and np.ptp(values)>0 and all(
        result["panels"][k]["gains"]+result["panels"][k]["losses"]>0 for k in ("early","later")))
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("head",type=Path)
    a=parser.parse_args()
    run(a.output,a.head)
