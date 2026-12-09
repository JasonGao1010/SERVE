"""Compare compact normalized moment decoders at identical ordinary normal point exposure."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.distance import cdist
import torch

from appearance_rank import inputs
from appearance_support import collect_appearance_coordinates,train,p


def read(model,host,frames):
    return collect_appearance_coordinates(model,host,frames,displacement=True,shared=True)


def prepare(data,shared,device):
    x=inputs(data,True).astype(np.float32)
    if not shared:
        x[:,-data["shared"].shape[1]:]=0.
    return torch.from_numpy(x).to(device)


@torch.inference_mode()
def evaluate(model,head,data,shared):
    bank=model.appearance_memory.bank.detach().cpu().numpy()
    source=data["q"]+data["delta"]
    x=prepare(data,shared,head.location.device)
    mean,spread=head(x,torch.as_tensor(source,device=x.device))
    frames=[]
    for f in np.unique(data["frame"]):
        take=data["frame"]==f
        expected=data["q"][take]
        base=cdist(expected,bank,"sqeuclidean")+data["delta2"][take,None]+data["extra"][take,None]
        actual=cdist(mean.cpu().numpy()[take],bank,"sqeuclidean")+spread.cpu().numpy()[take,None]
        ids,goal_ids=[np.argsort(a,axis=1,kind="stable")[:,:4] for a in (actual,base)]
        goal=np.sqrt(np.take_along_axis(base,goal_ids[:,-1:],1)[:,0])
        np.testing.assert_allclose(goal,np.sqrt(data["radius"][take]**2+data["extra"][take]),rtol=1.e-12)
        radius=np.sqrt(np.take_along_axis(actual,ids[:,-1:],1)[:,0])
        error=np.abs(radius-goal)
        top=goal>=np.quantile(goal,.95)
        frames.append(dict(frame=int(f),n=int(take.sum()),mae=float(error.mean()),
                           tail_mae=float(error[top].mean()),common=float((ids[:,:,None]==goal_ids[:,None]).any(2).sum(1).mean())))
    return dict(frames=frames,**{k:float(np.mean([v[k] for v in frames])) for k in ("mae","tail_mae","common")})


def run(destination,seed):
    destination.mkdir()
    root=p.ROOT/"assets/runs"
    parent=train.DEFAULT_CHECKPOINT
    model,host=train.load_model(parent),p.FrozenHost()
    fit,probe,_=p.normal_populations()
    enrol,scale,optimizer=train.normal_fit_groups(fit)
    excluded={role[i][0] for role in (enrol,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    training=read(model,host,[(i,r) for i,r in optimizer if i<210 and i%10 in (3,6)])
    held={name:read(model,host,[(i,dict(probe)[i]) for i in frames if not excluded.intersection((i,i-1,i-2))])
          for name,frames in (("early",range(219,310,10)),("later",range(319,350,10)))}
    prior=json.loads((parent.parent/"appearance-rank-predict.json").read_text())
    assert prior["checkpoint"]==p.digest(parent) and prior["n"]==len(training["frame"])
    report=dict(parent=p.digest(parent),fit=len(training["frame"]),seed=seed,arms={})
    device=model.view_affine.device
    source,parent_mean,parent_spread=[torch.as_tensor(v,device=device) for v in
                     (training["q"]+training["delta"],training["q"],training["delta2"]+training["extra"])]
    bank=model.appearance_memory.bank.detach()
    # Check the distance expansion against the actual stable CPU lookup before training.
    exact=cdist(training["q"][:256],bank.cpu().numpy(),"sqeuclidean")
    local=parent_mean[:256]
    fast=(local.square().sum(1,keepdim=True)+bank.square().sum(1)-2*local@bank.T).cpu().numpy()
    np.testing.assert_allclose(fast,exact,atol=1.e-10,rtol=1.e-11)
    np.testing.assert_array_equal(fast.argsort(axis=1,kind="stable")[:,:4],exact.argsort(axis=1,kind="stable")[:,:4])
    for name,shared,balanced in (("global",True,False),("local",False,True),("shared",True,True)):
        x=prepare(training,shared,device)
        start=time.perf_counter()
        head,loss=train.fit_appearance_moments(x,source,parent_mean,parent_spread,bank,seed=seed,steps=3072,balanced=balanced)
        seconds=time.perf_counter()-start
        assert np.isfinite(loss).all()
        torch.save(head.state_dict(),destination/(name+".pt"))
        panels={k:evaluate(model,head,v,shared) for k,v in held.items()}
        passed=all(all(value[k]<min(prior["panels"][part]["summary"][n][k] for n in ("single","shared"))
                       for k in ("mae","tail_mae")) and value["common"]>prior["panels"][part]["summary"]["single"]["common"]
                   for part,value in panels.items())
        report["arms"][name]=dict(panels=panels,advance=passed,seconds=seconds,curve=np.mean(np.reshape(loss,(-1,256)),1).tolist())
    eligible=[n for n in ("local","shared") if report["arms"][n]["advance"]]
    if eligible:
        report["selected"]=min(eligible,key=lambda n:np.mean([v["mae"] for v in report["arms"][n]["panels"].values()]))
    report["peak_cuda_bytes"]=torch.cuda.max_memory_allocated()
    p.write_json(destination/"probe.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    run(args.destination,args.seed)
