"""Measure replicated optimizer support and the irreducible appearance-radius floor."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from appearance_support import collect_appearance_coordinates, train, p


def fourth_squared(queries, frames, device):
    """Merge framewise nearest distances; keep four references or one reference per frame."""
    direct, replicated = [], []
    for start in range(0,len(queries),512):
        x=torch.as_tensor(queries[start:start+512],device=device)
        xn=x.square().sum(1,keepdim=True)
        nearest=[]
        for bank,norm in frames:
            d=(xn+norm-2*x@bank.T).clamp_min_(0)
            nearest.append(d.topk(4,largest=False).values)
        local=torch.stack(nearest,dim=1)
        direct.append(local.flatten(1).kthvalue(4).values.cpu().numpy())
        replicated.append(local[:,:,0].kthvalue(4).values.cpu().numpy())
    return np.concatenate(direct),np.concatenate(replicated)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    fit,probe,_=p.normal_populations()
    _,scale,optimizer=train.normal_fit_groups(fit)
    train_frames=[(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)]
    full=collect_appearance_coordinates(model,host,train_frames)
    rng=np.random.default_rng(206)
    groups=[full["q"][full["frame"]==f] for f,_ in train_frames]
    counts=np.full(len(groups),512//len(groups))
    counts[rng.permutation(len(groups))[:512%len(groups)]]+=1
    small=[g[rng.choice(len(g),size=n,replace=False)] for g,n in zip(groups,counts)]
    assert sum(map(len,small))==512
    populations=dict(scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                     early=[(f,r) for f,r in probe if f in (219,249,279,309)],
                     later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    panels={k:collect_appearance_coordinates(model,host,items) for k,items in populations.items()}
    values={k:dict(parent=np.sqrt(v["radius"]**2+v["extra"])) for k,v in panels.items()}
    for size,rows in (("compact",small),("dense",groups)):
        banks=[torch.as_tensor(a,device=model.view_affine.device) for a in rows]
        frames=[(a,a.square().sum(1)) for a in banks]
        for panel,d in panels.items():
            plain,rep=fourth_squared(d["q"],frames,banks[0].device)
            ref=[cdist(d["q"][:32],a,"sqeuclidean") for a in rows]
            for costs,actual in ((ref,plain),([v.min(1,keepdims=True) for v in ref],rep)):
                np.testing.assert_allclose(np.partition(np.column_stack(costs),3,axis=1)[:,3],actual[:32],atol=1.e-10)
            assert np.all(plain<=rep+1.e-10)
            for suffix,dist in (("ordinary",plain),("replicated",rep)):
                values[panel][size+"_"+suffix]=np.sqrt(dist+d["delta2"]+d["extra"])
    cutoffs={k:float(np.quantile(x,.99,method="higher")) for k,x in values["scale"].items()}
    report=dict(parent=p.digest(train.DEFAULT_CHECKPOINT),frames=[f for f,r in train_frames],cutoffs=cutoffs,panels={})
    for name in ("early","later"):
        d=panels[name]
        floor=np.sqrt(d["delta2"]+d["extra"])
        base=values[name]["parent"]>cutoffs["parent"]
        wrong=[]
        for f,record in populations[name]:
            raw=p.read_normal_record(record)
            ix=p.normal_queries(f,raw)
            take=d["frame"]==f
            np.testing.assert_array_equal(raw["slots"][ix],d["slot"][take])
            y=raw["allowed"][ix]
            wrong.append(y.any(1)&~y[np.arange(len(y)),d["semantic"][take]])
        masks=dict(ordinary=np.ones(len(base),bool),wrong=np.concatenate(wrong),unmapped=d["label"]<0)
        report["panels"][name]={k:dict(n=int(mask.sum()),above_floor=int((mask&(floor>cutoffs["parent"])).sum()),
                                    alarms={arm:int((mask&(score>cutoffs[arm])).sum()) for arm,score in values[name].items()})
                                for k,mask in masks.items()}
        assert np.all(~(floor>cutoffs["parent"])|base)
    report["advance"]=all(v["unmapped"]["alarms"]["dense_replicated"]<min(v["unmapped"]["alarms"][k]
                      for k in ("parent","compact_replicated")) and all(v[k]["alarms"]["dense_replicated"]<=v[k]["alarms"]["parent"]
                      for k in ("ordinary","wrong")) for v in report["panels"].values())
    p.write_json(output,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
