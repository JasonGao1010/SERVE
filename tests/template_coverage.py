"""Learn the deployed fourth-neighbor bank on ordinary returns with matched mean and tail objectives."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist
import torch

from appearance_support import collect_appearance_coordinates, train, p


def fit(bank, data, tail, seed):
    initial=torch.as_tensor(bank,device="cuda")
    centers=torch.nn.Parameter(initial.clone())
    q=torch.as_tensor(data["q"],device=centers.device)
    opt=torch.optim.Adam([centers],lr=.002)
    rng=np.random.default_rng(seed)
    curve=[]
    start=time.perf_counter()
    for _ in range(1024):
        rows=rng.integers(len(q),size=256)
        x=q[rows]
        with torch.no_grad():
            distances=x.square().sum(1,keepdim=True)+centers.square().sum(1)-2*x@centers.T
            ids=torch.argsort(distances,dim=1,stable=True)[:,3]
        fourth=(x-centers[ids]).square().sum(1)
        loss=fourth.mean()
        if tail:
            loss=(loss+fourth.topk(32).values.mean())*.5
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return centers.detach().cpu().numpy(),dict(seconds=time.perf_counter()-start,
        curve=np.mean(np.reshape(curve,(-1,128)),1).tolist(),movement=float((centers.detach()-initial).norm()))


def radii(d,bank):
    parts,counts=[],np.zeros(len(bank),int)
    for i in range(0,len(d["q"]),512):
        distance=cdist(d["q"][i:i+512],bank,"sqeuclidean")
        ids=np.argsort(distance,axis=1,kind="stable")[:,:4]
        counts+=np.bincount(ids.flatten(),minlength=len(bank))
        parts.append(distance[np.arange(len(ids)),ids[:,-1]])
    return np.sqrt(np.concatenate(parts)+d["delta2"]+d["extra"]),counts


def run(output):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    bank=model.appearance_memory.bank.cpu().detach().numpy()
    fit_roles,probe,_=p.normal_populations()
    _,scale,optimizer=train.normal_fit_groups(fit_roles)
    subsets=dict(fit=[(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)],
                 scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                 early=[(f,r) for f,r in probe if f in (219,249,279,309)],
                 later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    start=time.perf_counter()
    data={k:collect_appearance_coordinates(model,host,records) for k,records in subsets.items()}
    result=dict(parent=p.digest(train.DEFAULT_CHECKPOINT),preparation=time.perf_counter()-start,
                seed=206,optimizer_points=len(data["fit"]["q"]),arms={})
    masks={}
    for name in ("early","later"):
        wrong=[]
        for f,record in subsets[name]:
            raw=p.read_normal_record(record)
            rows=p.normal_queries(f,raw)
            take=data[name]["frame"]==f
            np.testing.assert_array_equal(raw["slots"][rows],data[name]["slot"][take])
            allowed=raw["allowed"][rows]
            wrong.append(allowed.any(1)&~allowed[np.arange(len(rows)),data[name]["semantic"][take]])
        masks[name]=dict(ordinary=np.ones(len(data[name]["q"]),bool),wrong=np.concatenate(wrong),unmapped=data[name]["label"]<0)
    for arm in ("parent","mean","tail"):
        current,info=(bank,{}) if arm=="parent" else fit(bank,data["fit"],arm=="tail",206)
        scores={}
        for name in ("scale","early","later"):
            values,counts=radii(data[name],current)
            if arm=="parent":
                np.testing.assert_allclose(values,np.sqrt(data[name]["radius"]**2+data[name]["extra"]),rtol=1.e-12)
            if name=="scale":
                cutoff=float(np.quantile(values,.99,method="higher"))
            else:
                scores[name]={k:dict(n=int(mask.sum()),alarms=int((values[mask]>cutoff).sum()))
                              for k,mask in masks[name].items()}
                scores[name]["active_identities"]=int((counts>0).sum())
        result["arms"][arm]=dict(fit=info,cutoff=cutoff,panels=scores,min_center_gap=float(pdist(current).min()))
    def count(arm,panel,k):
        return result["arms"][arm]["panels"][panel][k]["alarms"]
    result["advance"]=all(count("tail",panel,"unmapped")<min(count(n,panel,"unmapped") for n in ("parent","mean"))
                    and all(count("tail",panel,k)<=min(count(n,panel,k) for n in ("parent","mean"))
                            for k in ("ordinary","wrong")) for panel in masks)
    result["peak_cuda_bytes"]=torch.cuda.max_memory_allocated()
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
