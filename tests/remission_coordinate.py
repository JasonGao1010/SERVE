"""Assess the accepted joint query and native source remission for independent peer prediction."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from remission_repeat import observations,remission_models
from template_enrollment import train,p


def sample(model,host,records,folder,split,predict,exposed,*,routing=False):
    data=train.registered_panel(folder,split,records)
    keep=np.array([not exposed.intersection((f,f-1,f-2)) for f in data["frame"]])
    data={k:v[keep] for k,v in data.items()}
    n=len(data["frame"])
    if routing:
        import torch
        ids=np.empty((n,4),dtype=int)
        weights=np.empty((n,4))
        with torch.inference_mode():
            for frame in np.unique(data["frame"]):
                take=data["frame"]==frame
                raw=p.read_normal_record(records[frame])
                obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
                rows=np.searchsorted(obs.ids,data["slot"][take])
                np.testing.assert_array_equal(obs.ids[rows],data["slot"][take])
                evidence={}
                model.predict(obs,evidence=evidence)
                ids[take]=evidence["reference_ids"][rows].cpu().numpy()
                weights[take]=evidence["compatibility"]["attention"][rows].cpu().numpy()
        np.testing.assert_allclose(weights.sum(1),1.,atol=2.e-7)
        evidence_data=dict(weights=weights,physical=data["peer_measured"],label=data["peer_label"])
    else:
        query,ids=train.registered_queries(model,host,data,records)
        evidence_data=dict(query=query)
    marks=np.empty((n,2))
    bins=np.empty(n,dtype=int)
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
    return dict(**evidence_data,ids=ids,source=marks[:,:1],target=marks[:,1],frame=data["frame"],
                groups=np.column_stack((data["frame"],data["peer_label"],bins)))


def design(data,mode):
    if mode=="source":
        return data["source"]
    if mode=="query":
        return data["query"]
    return np.column_stack((data["query"],data["source"]))


def conditional_remission(data,ids,n_templates):
    # Uniform shortlist enrollment gives one observation of total weight per registered pair.
    x=data["source"][:,0]
    y=data["target"]
    moments=np.column_stack((np.ones(len(x)),x,y,x*x,x*y,y*y))
    prior=moments.mean(0)
    sums=np.tile(16*prior,(n_templates,1))
    for col in ids.T:
        np.add.at(sums,col,moments/ids.shape[1])
    def parameters(s):
        _,mx,my,xx,xy,yy=(s/s[:,:1]).T
        slope=(xy-mx*my)/(xx-mx*mx)
        variance=yy-my*my-slope*(xy-mx*my)
        if not (variance>0).all():
            raise ValueError("Nonpositive conditional remission variance")
        return my-slope*mx,slope,variance
    return parameters(sums),parameters(prior[None])


def remission_nll(data,parameters,global_model=False):
    ids=np.zeros_like(data["ids"][:,:1]) if global_model else data["ids"]
    intercept,slope,var=(a[ids] for a in parameters)
    error=data["target"][:,None]-intercept-slope*data["source"]
    cost=.5*(np.log(2*np.pi*var)+error**2/var)
    return np.log(ids.shape[1])-logsumexp(-cost,axis=1)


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
    count=len(model.joint_memory.bank)
    aligned,global_parameters=conditional_remission(data,data["ids"],count)
    shuffled,_=conditional_remission(data,data["ids"][perm],count)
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
        nll={}
        for key,parameters in (("global",global_parameters),("aligned",aligned),("shuffled",shuffled)):
            values=remission_nll(held,parameters,key=="global")
            nll[key]=[float(values[held["frame"]==f].mean()) for f in np.unique(held["frame"])]
        result["panels"][folder]=dict(mse=mse,frames=frames,template_nll=nll)
        passed=np.mean(nll["aligned"])<min(np.mean(nll["global"]),np.mean(nll["shuffled"]))
        result["template_advance"]=result.get("template_advance",True) and bool(passed)
        result["advance"] &= mse["joint"]<min(mse["query"],mse["shuffled_joint"])
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
