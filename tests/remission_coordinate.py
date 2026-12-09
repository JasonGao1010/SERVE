"""Assess the accepted joint query and native source remission for independent peer prediction."""
import argparse
from pathlib import Path

import numpy as np

from remission_repeat import observations,remission_models
from template_enrollment import train,p


def sample(model,host,records,folder,split,predict,exposed):
    data=train.registered_panel(folder,split,records)
    keep=np.array([not exposed.intersection((f,f-1,f-2)) for f in data["frame"]])
    data={k:v[keep] for k,v in data.items()}
    query,_=train.registered_queries(model,host,data,records)
    marks=np.empty((len(query),2))
    bins=np.empty(len(query),dtype=int)
    for frame in np.unique(data["frame"]):
        mask=data["frame"]==frame
        for side,key in enumerate(("slot","peer_slot")):
            raw=p.read_normal_record(records[frame-side])
            rows=np.searchsorted(raw["slots"],data[key][mask])
            np.testing.assert_array_equal(raw["slots"][rows],data[key][mask])
            x,y,r=observations(raw,rows)
            marks[mask,side]=y-predict(x)
            if side:
                bins[mask]=(r//5).astype(int)
    return dict(query=query,source=marks[:,:1],target=marks[:,1],frame=data["frame"],
                groups=np.column_stack((data["frame"],data["peer_label"],bins)))


def design(data,mode):
    if mode=="source":
        return data["source"]
    if mode=="query":
        return data["query"]
    return np.column_stack((data["query"],data["source"]))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    enrollment,scale,optimizer=train.normal_fit_groups(fit)
    exposed={role[i][0] for role in (enrollment,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    models,_,_,_=remission_models(optimizer)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    data=sample(model,host,records,root/"normal-tail",1,models[-1],set())
    assert set(data["frame"]).issubset(dict(optimizer))
    y=data["target"]
    perm=np.arange(len(y))
    rng=np.random.default_rng(206)
    _,index=np.unique(data["groups"],axis=0,return_inverse=True)
    for group in np.unique(index):
        rows=rng.permutation(np.flatnonzero(index==group))
        perm[rows]=np.roll(rows,1)
    predictors={}
    for mode in ("source","query","joint","shuffled_joint"):
        x=design(data,mode)
        center=x.mean(0)
        scale=x.std(0).clip(1.e-8)
        z=(x-center)/scale
        target=y[perm] if mode=="shuffled_joint" else y
        # A fixed .01 penalty on standardized coefficients, with an unpenalized intercept.
        weight=np.linalg.solve(z.T@z+.01*len(z)*np.eye(z.shape[1]),z.T@(target-target.mean()))
        predictors[mode]=(center,scale,weight)
    result=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),n=len(y),shuffled=int((perm!=np.arange(len(y))).sum()),
                panels={},advance=True)
    for folder in ("normal-tail","normal-tail-later"):
        held=sample(model,host,records,root/folder,2,models[-1],exposed)
        prediction=dict(mean=np.full(len(held["frame"]),y.mean()))
        for mode,(center,scale,weight) in predictors.items():
            prediction[mode]=y.mean()+((design(held,mode)-center)/scale)@weight
        frames={}
        for f in np.unique(held["frame"]):
            take=held["frame"]==f
            frames[str(f)]={k:float(np.square(v[take]-held["target"][take]).mean()) for k,v in prediction.items()}
        mse={k:float(np.mean([f[k] for f in frames.values()])) for k in prediction}
        result["panels"][folder]=dict(mse=mse,frames=frames)
        result["advance"] &= mse["joint"]<min(mse["query"],mse["shuffled_joint"])
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
