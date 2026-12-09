"""Predict the true two-observation appearance marginal under the accepted bank metric."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch.nn import functional as F

from template_enrollment import train,p


def squared_cost(u,v,variance,bank):
    # Midpoint and displacement identity avoids constructing an observations x identities x features cube.
    return cdist((u+v)/2,bank,"sqeuclidean")+(np.square((u-v)/2).sum(1)+variance)[:,None]


@torch.inference_mode()
def collect(model,host,folder,split,records,excluded):
    raw_panel=train.registered_panel(folder,split,records)
    keep=np.array([not excluded.intersection((f,f-1,f-2)) for f in raw_panel["frame"]])
    d={k:v[keep] for k,v in raw_panel.items()}
    memory=model.appearance_memory
    bank=memory.bank.detach().cpu().numpy()
    blocks=[]
    for f in np.unique(d["frame"]):
        take=d["frame"]==f
        item={}
        for side,key in enumerate(("slot","peer_slot")):
            raw=p.read_normal_record(records[f-side])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            rows=np.searchsorted(obs.ids,d[key][take])
            np.testing.assert_array_equal(obs.ids[rows],d[key][take])
            _,enc=model.encode_measurements(obs,train.native_measurements(obs,np.arange(len(obs.ids))))
            a=enc["appearance"][rows]
            def project(z):
                return (F.normalize(z.double().cpu(),dim=1)@memory.metric.cpu()).numpy()
            ranges=np.linalg.norm(obs.xyz[rows].astype(float),axis=1)
            if side:
                item["v"]=project(a)
                item["bin"]=(ranges//5).astype(int)
                continue
            b=enc["alternate_appearance"][rows]
            u,alt=project(a),project(b)
            extra=enc["view_variance"][rows].double().cpu().numpy()
            radii,ids=model.marginal(a,memory,b)
            native=squared_cost(u,alt,extra,bank)
            reference=np.argsort(native,axis=1,kind="stable")[:,:4]
            np.testing.assert_array_equal(reference,ids.numpy())
            np.testing.assert_allclose(np.take_along_axis(native,reference[:,-1:],1)[:,0],
                                       radii.numpy()**2+extra,atol=1.e-10,rtol=1.e-10)
            item.update(u=u,alternate=alt,extra=extra,parent=reference,
                        design=np.column_stack((u,alt-u,enc["physical"][rows].cpu().numpy(),
                                                np.log(ranges),obs.xyz[rows,2]/ranges)),
                        frame=d["frame"][take],label=d["peer_label"][take])
        blocks.append(item)
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def fitted(data,shuffled):
    x=data["design"]
    order=np.arange(len(x))
    if shuffled:
        rng=np.random.default_rng(206)
        groups=np.column_stack((data["frame"],data["label"],data["bin"]))
        _,idx=np.unique(groups,axis=0,return_inverse=True)
        for k in np.unique(idx):
            ix=rng.permutation(np.flatnonzero(idx==k))
            order[ix]=np.roll(ix,1)
    v=data["v"][order]
    y=np.column_stack((v-data["u"],np.square(v).sum(1)))
    center=x.mean(0)
    scale=x.std(0).clip(1.e-8)
    z=(x-center)/scale
    mean=y.mean(0)
    w=np.linalg.solve(z.T@z+.01*len(z)*np.eye(z.shape[1]),z.T@(y-mean))
    return (center,scale,mean,w),int((order!=np.arange(len(x))).sum())


def assess(data,bank,models):
    u,v=data["u"],data["v"]
    rules=dict(persistence=(u,0.),parent=(data["alternate"],data["extra"]))
    clipped={}
    for name,(center,scale,mean,w) in models.items():
        pred=mean+((data["design"]-center)/scale)@w
        expected=u+pred[:,:-1]
        variance=pred[:,-1]-np.square(expected).sum(1)
        clipped[name]=int((variance<0).sum())
        rules[name]=(expected,.5*np.maximum(variance,0))
    truth=squared_cost(u,v,0.,bank)
    actual=np.argsort(truth,axis=1,kind="stable")[:,:4]
    rows=np.arange(len(truth))
    fixed=data["parent"][:,-1]
    radius=np.sqrt(truth[rows,actual[:,-1]])
    result={}
    for name,(mu,var) in rules.items():
        cost=squared_cost(u,mu,var,bank)
        ids=np.argsort(cost,axis=1,kind="stable")[:,:4]
        error=np.abs(np.sqrt(cost[rows,ids[:,-1]])-radius)
        fixed_error=cost[rows,fixed]-truth[rows,fixed]
        overlap=(ids[:,:,None]==actual[:,None,:]).any(2).sum(1)
        frames=[]
        for f in np.unique(data["frame"]):
            take=data["frame"]==f
            high=take&(radius>=np.quantile(radius[take],.95))
            frames.append(dict(frame=int(f),n=int(take.sum()),fixed_mse=float(np.square(fixed_error[take]).mean()),
                               radius_mae=float(error[take].mean()),high_mae=float(error[high].mean()),
                               overlap=float(overlap[take].mean())))
        result[name]=dict(frames=frames,**{k:float(np.mean([s[k] for s in frames]))
                                         for k in ("fixed_mse","radius_mae","high_mae","overlap")})
    return dict(rules=result,clipped=clipped,advance=all(result["repeat"][k]<min(result[n][k]
                for n in ("parent","persistence","shuffle")) for k in ("fixed_mse","radius_mae")))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    enrollment,scale,optimizer=train.normal_fit_groups(fit)
    excluded={role[i][0] for role in (enrollment,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    root=p.ROOT/"assets/runs"
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    data=collect(model,host,root/"normal-tail",1,records,set())
    assert set(data["frame"]).issubset(dict(optimizer))
    normal,_=fitted(data,False)
    shuffled,moved=fitted(data,True)
    out=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),fit=len(data["frame"]),moved=moved,panels={})
    for folder in ("normal-tail","normal-tail-later"):
        held=collect(model,host,root/folder,2,records,excluded)
        out["panels"][folder]=assess(held,model.appearance_memory.bank.detach().cpu().numpy(),dict(repeat=normal,shuffle=shuffled))
    out["advance"]=all(panel["advance"] for panel in out["panels"].values())
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
