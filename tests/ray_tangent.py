"""Compare free component locations to angular surface extrapolation at matched exposure."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ray_support import RayDensity,evaluate,panel,train,p


class TangentDensity(RayDensity):
    def parameters_for(self,x,log_range,mixture):
        weight,bandwidth,width=self.edge((x-self.center)/self.scale).unbind(2)
        logw=weight.log_softmax(1)
        w=logw.exp()
        d=x[:,:,:2]/self.scale[:2]
        delta=d[:,None]-d[:,:,None]
        depth=log_range[:,None]-log_range[:,:,None]
        # Neighbor i fits its slope from other observed rays. All weights and offsets
        # exclude the query range. Express angular units in training standard deviations.
        sigma=F.softplus(bandwidth-3.)+1.e-4
        pair=(-depth.abs()/sigma[:,:,None]).softmax(2)
        east,north=delta.unbind(3)
        aa=(pair*east.square()).sum(2)+.01
        bb=(pair*north.square()).sum(2)+.01
        ab=(pair*east*north).sum(2)
        ue=(pair*east*depth).sum(2)
        un=(pair*north*depth).sum(2)
        det=aa*bb-ab.square()
        slope_e=(bb*ue-ab*un)/det
        slope_n=(aa*un-ab*ue)/det
        mu=log_range-slope_e*d[:,:,0]-slope_n*d[:,:,1]
        scale=F.softplus((w*width).sum(1,keepdim=True)-4.)+1.e-4
        if not mixture:
            raise ValueError("Tangent readout requires the registered eight-surface mixture")
        return logw,mu,scale


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    data,frames=train.ray_training_observations(fit)
    held={k:panel(root/k,2,records) for k in ("normal-tail","normal-tail-later")}
    x,r,_=data
    cutoff=float(torch.quantile(r.max(1).values-r.min(1).values,.8))
    result=dict(frames=frames,fit=len(x),seeds={})
    output.mkdir()
    for seed in (206,207):
        torch.manual_seed(seed)
        head=TangentDensity(x.mean((0,1)),x.std((0,1)).clamp_min(1.e-6))
        start=time.perf_counter()
        head,losses,_=train.fit_ray_density(data,seed,3072,head=head)
        item=dict(seconds=time.perf_counter()-start,train_last=float(np.mean(losses[-256:])),panels={})
        for k,(values,_,d) in held.items():
            nll,cdf=evaluate(head,values,True)
            spread=np.ptp(values[1].numpy(),axis=1)
            group=[]
            for f in np.unique(d["frame"]):
                mask=d["frame"]==f
                hi=mask&(spread>cutoff)
                group.append([float(nll[mask].mean()),float(nll[hi].mean()),
                              float(((cdf[mask]<.05)|(cdf[mask]>.95)).mean())])
            item["panels"][k]=np.mean(group,axis=0).tolist()
        result["seeds"][seed]=item
        torch.save(head.state_dict(),output/f"mixture-{seed}.pt")
    p.write_json(output/"probe.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
