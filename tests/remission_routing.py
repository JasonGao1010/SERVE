"""Can a template's ordinary remission law improve its explanation of the peer's geometry and class?"""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from remission_coordinate import sample,remission_models,train,p


def peer_marginals(data,count):
    y=data["target"]
    marks=np.column_stack((np.ones(len(y)),y,y*y))
    sums=np.tile(16*marks.mean(0),(count,1))
    for ids in data["ids"].T:
        np.add.at(sums,ids,marks/data["ids"].shape[1])
    mean,second=(sums[:,1:]/sums[:,:1]).T
    var=second-mean*mean
    if not np.all(var>0):
        raise ValueError("Undefined enrolled remission density")
    return mean,var


def evaluate(d,mean,var,verifier):
    ids=d["ids"]
    weights=d["weights"]
    log_prior=np.log(weights,out=np.full_like(weights,-np.inf),where=weights>0)
    cost=.5*((d["source"]-mean[ids])**2/var[ids]+np.log(2*np.pi*var[ids]))
    physical=verifier.compatibility.profiles.detach().cpu().numpy().astype(float)[ids]
    scale=verifier.compatibility.scale.cpu().numpy().astype(float)
    physical=.5*np.square((d["physical"][:,None]-physical)/scale).mean(2)
    mapped=d["label"]>=0
    log_class=np.zeros_like(cost)
    probs=verifier.relation.classes.detach().cpu().numpy()
    log_class[mapped]=np.log(probs[ids[mapped],d["label"][mapped,None]])
    def score(log_weights):
        log_weights=log_weights-logsumexp(log_weights,axis=1,keepdims=True)
        joint=-logsumexp(log_weights-physical+log_class,axis=1)
        category=-logsumexp(log_weights+log_class,axis=1)
        frames=[float(joint[d["frame"]==f].mean()) for f in np.unique(d["frame"])]
        macro=float(np.mean([category[d["label"]==k].mean() for k in np.unique(d["label"][mapped])]))
        return np.array([np.mean(frames),macro])
    base=score(log_prior)
    aligned=score(log_prior-cost)
    permuted=np.mean([score(log_prior-cost[:,order]) for order in permutations(range(4))],0)
    return dict(pairs=len(ids),parent=base.tolist(),aligned=aligned.tolist(),permuted=permuted.tolist(),
                passed=bool(aligned[0]<min(base[0],permuted[0]) and aligned[1]<=base[1]))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    enrollment,scale,optimizer=train.normal_fit_groups(fit)
    exposed={role[i][0] for role in (enrollment,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    models,_,_,_=remission_models(optimizer)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    root=p.ROOT/"assets/runs"
    def get(folder,split,exclude):
        return sample(model,host,records,root/folder,split,models[-1],exclude,routing=True)
    source=get("normal-tail",1,set())
    assert set(source["frame"]).issubset(dict(optimizer))
    mean,var=peer_marginals(source,len(model.joint_memory.bank))
    result=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),fit=len(source["ids"]),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        result["panels"][folder]=evaluate(get(folder,2,exposed),mean,var,model.shortlist.verifier)
    result["advance"]=all(v["passed"] for v in result["panels"].values())
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
