"""Identify the dimension of the useful relative appearance correction in the deployed bank metric."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from appearance_support import collect_appearance_coordinates,train,p


def fit(bank,delta):
    center=bank.mean(0)
    cov=(bank-center).T@(bank-center)/len(bank)
    eigen,basis=np.linalg.eigh(cov)
    keep=eigen>np.finfo(float).eps*len(eigen)*eigen.max()
    metric=basis[:,keep]*np.sqrt(eigen[keep])
    inverse=(basis[:,keep]/np.sqrt(eigen[keep])).T
    relative=delta@metric
    _,s,vh=np.linalg.svd(relative,full_matrices=False)
    energy=np.cumsum(s*s)/np.sum(s*s)
    rank=int(np.searchsorted(energy,.99)+1)
    projection=metric@vh[:rank].T@vh[:rank]@inverse
    return projection,metric,rank,energy,metric@vh[:rank].T,vh[:rank]@inverse


def assess(data,bank,projection,metric,predicted=None):
    frames=[]
    center=bank.mean(0)
    for f in np.unique(data["frame"]):
        rows=data["frame"]==f
        mean=data["q"][rows]
        delta=data["delta"][rows]
        source=mean+delta
        var=data["delta2"][rows]+data["extra"][rows]
        base=cdist(mean,bank,"sqeuclidean")+var[:,None]
        old=np.argsort(base,axis=1,kind="stable")[:,:4]
        at=np.arange(len(old))
        goal=np.sqrt(base[at,old[:,-1]])
        np.testing.assert_allclose(goal,np.sqrt(data["radius"][rows]**2+data["extra"][rows]),rtol=1.e-12)
        shared=var+np.square(mean-center).sum(1)
        error=(delta-delta@projection)@metric
        total=delta@metric
        energy=1-np.square(error).sum()/np.square(total).sum()
        models=dict(single=(source,np.zeros(len(at))),center_only=(mean,np.zeros(len(at))),
                    spread_only=(source,var),scalar_oracle=(source,shared-np.square(source-center).sum(1)))
        compressed=source-delta@projection
        models["compressed_oracle"]=compressed,shared-np.square(compressed-center).sum(1)
        if predicted:
            for name,(pred_shift,level_change) in predicted.items():
                predicted_mean=source+pred_shift[rows]
                level=np.square(source-center).sum(1)+level_change[rows]
                models[name]=predicted_mean,level-np.square(predicted_mean-center).sum(1)
                if name=="shared":
                    models["learned_scalar"]=source,level_change[rows]
        result={}
        for name,(coord,variance) in models.items():
            squared=cdist(coord,bank,"sqeuclidean")+np.maximum(variance,0)[:,None]
            ids=np.argsort(squared,axis=1,kind="stable")[:,:4]
            diff=np.sqrt(squared[at,ids[:,-1]])-goal
            top=goal>=np.quantile(goal,.95)
            result[name]=dict(mae=float(np.abs(diff).mean()),tail_mae=float(np.abs(diff[top]).mean()),
                              common=float((ids[:,:,None]==old[:,None,:]).any(2).sum(1).mean()),
                              clipped=int((variance<0).sum()))
        frames.append(dict(frame=int(f),n=len(at),energy=float(energy),models=result))
    summary={name:{k:float(np.mean([v["models"][name][k] for v in frames]))
                   for k in ("mae","tail_mae","common")} for name in frames[0]["models"]}
    energy=float(np.mean([v["energy"] for v in frames]))
    better=all(summary["compressed_oracle"][k]<min(summary[n][k] for n in ("single","scalar_oracle"))
               for k in ("mae","tail_mae"))
    return dict(frames=frames,summary=summary,energy=energy,advance=energy>=.98 and better)


def inputs(data,shared):
    source=data["q"]+data["delta"]
    parts=[source,data["source_inputs"]]
    if shared:
        parts.append(data["shared"])
    return np.column_stack(parts)


def fit_predictors(data,bank,encode):
    source=data["q"]+data["delta"]
    center=bank.mean(0)
    common=data["extra"]+data["delta2"]+np.square(data["q"]-center).sum(1)-np.square(source-center).sum(1)
    target=np.column_stack((-data["delta"]@encode,common))
    models={}
    for shared in (False,True):
        x=inputs(data,shared)
        mean,scale=x.mean(0),x.std(0).clip(1.e-8)
        z=(x-mean)/scale
        w=np.linalg.solve(z.T@z+.01*len(z)*np.eye(z.shape[1]),z.T@(target-target.mean(0)))
        models["shared" if shared else "local"]=(mean,scale,w,target.mean(0))
    return models


def run(output,learn=False):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    fit_frames,probe,_=p.normal_populations()
    enrollment,scale,optimizer=train.normal_fit_groups(fit_frames)
    excluded={role[i][0] for role in (enrollment,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    bank=model.appearance_memory.bank.detach().cpu().numpy()
    frames=[(i,r) for i,r in optimizer if i<210 and i%10 in (3,6)]
    data=collect_appearance_coordinates(model,host,frames,displacement=True,shared=learn)
    proj,metric,rank,energy,encode,decode=fit(bank,data["delta"])
    models=fit_predictors(data,bank,encode) if learn else {}
    out=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),n=len(data["delta"]),rank=rank,
             cumulative_energy=energy.tolist(),panels={})
    for name,frames in (("early",range(219,310,10)),("later",range(319,350,10))):
        selected=[(i,dict(probe)[i]) for i in frames if not excluded.intersection((i,i-1,i-2))]
        held=collect_appearance_coordinates(model,host,selected,displacement=True,shared=learn)
        predicted={}
        for role,(mean,scale,w,bias) in models.items():
            target=bias+((inputs(held,role=="shared")-mean)/scale)@w
            predicted[role]=target[:,:-1]@decode,target[:,-1]
        out["panels"][name]=assess(held,bank,proj,metric,predicted)
    out["advance"]=rank<bank.shape[1] and all(v["advance"] for v in out["panels"].values())
    if learn:
        for panel in out["panels"].values():
            s=panel["summary"]
            panel["shared_advance"]=all(s["shared"][k]<min(s[n][k] for n in ("single","learned_scalar","local"))
                                        for k in ("mae","tail_mae")) and s["shared"]["common"]>s["single"]["common"]
        out["shared_advance"]=all(v["shared_advance"] for v in out["panels"].values())
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--learn",action="store_true")
    args=parser.parse_args()
    run(args.output,args.learn)
