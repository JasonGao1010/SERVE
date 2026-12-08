"""Learn centered all-template witness utility in its exact physical and semantic subspace."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from registered_retrieval import assess, panel, source_queries, train, p


def coefficients(measured, label, bank, logs, basis):
    cost = cdist(measured,bank,"sqeuclidean")/(2*bank.shape[1])
    semantic = logs[:,label.clip(0)].T.copy()
    semantic[label<0] = 0
    target = semantic-cost
    offset = -.5*(bank**2).mean(1)
    centered = target-target.mean(1,keepdims=True)-(offset-offset.mean())
    coeff = centered @ basis / np.sqrt(len(bank))
    np.testing.assert_allclose(coeff @ basis.T*np.sqrt(len(bank)),centered,rtol=1.e-9,atol=1.e-9)
    return coeff,cost,semantic


def fit_map(x,y,weights,seed):
    mean = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-mean)**2,axis=0,weights=weights)).clip(1.e-8)
    x = (x-mean)/scale
    design = np.column_stack((x,np.ones(len(x))))
    w = np.sqrt(weights[:,None])
    linear,_,rank,_ = np.linalg.lstsq(design*w,y*w,rcond=None)
    linear_fit = design @ linear
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1],64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,y.shape[1]))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    a,b = (torch.as_tensor(v,dtype=torch.float32) for v in (x,y-linear_fit))
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(512):
        rows = rng.choice(len(x),256,replace=True,p=weights)
        loss = (model(a[rows])-b[rows]).square().sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))

    @torch.no_grad()
    def predict(q):
        q = (q-mean)/scale
        pred = np.column_stack((q,np.ones(len(q)))) @ linear
        correction = model(torch.as_tensor(q,dtype=torch.float32)).numpy()
        return dict(linear=pred, nonlinear=pred+correction)
    return predict,dict(rank=int(rank),loss=history,seed=seed)


def run(checkpoint,output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT/"assets/runs"
    fit_records,probe_records,_ = p.normal_populations()
    records = dict(fit_records+probe_records)
    model,host = train.load_model(checkpoint),p.FrozenHost()
    profiles = model.shortlist.verifier.compatibility
    scale = profiles.scale.cpu().numpy().astype(float)
    bank = profiles.profiles.cpu().numpy()/scale
    logs = np.log(model.shortlist.verifier.relation.classes.cpu().numpy().astype(float))
    matrix = np.column_stack((bank,logs))
    u,s,_ = np.linalg.svd(matrix-matrix.mean(0),full_matrices=False)
    basis = u[:,s>np.finfo(float).eps*max(matrix.shape)*s.max()]
    data = panel(root/"normal-tail",1,records)
    assert set(data["frame"]).issubset(dict(train.normal_fit_groups(fit_records)[2]))
    x,_ = source_queries(model,host,data,records)
    y,_,_ = coefficients(data["peer_measured"]/scale,data["peer_label"],bank,logs,basis)
    weights = data["ordinary_weight"].astype(float)
    for f in np.unique(data["frame"]):
        sel = data["frame"]==f
        weights[sel] /= weights[sel].sum()
    weights /= weights.sum()
    predict,fit = fit_map(x,y,weights,206)
    result = dict(checkpoint=p.digest(checkpoint),observation_rank=basis.shape[1],fit=fit,panels={})
    for folder in ("normal-tail","normal-tail-later"):
        d = panel(root/folder,2,records)
        assert set(d["frame"]).issubset(dict(probe_records)) and max(data["frame"]) < min(d["frame"])-2
        q,baseline = source_queries(model,host,d,records)
        label = d["peer_label"]
        target,cost,semantic = coefficients(d["peer_measured"]/scale,label,bank,logs,basis)
        predictions = predict(q)
        choices = dict(deployed=baseline)
        for name,coeff in predictions.items():
            utility = coeff @ basis.T*np.sqrt(len(bank))-.5*(bank**2).mean(1)
            choices[name] = np.argsort(-utility,axis=1,kind="stable")[:,:4]
        frames = {}
        for f in np.unique(d["frame"]):
            sel = d["frame"]==f
            w = d["ordinary_weight"][sel]
            scores = {name:assess(ids[sel],cost[sel],semantic[sel],w,label[sel]) for name,ids in choices.items()}
            for name,coeff in predictions.items():
                scores[name]["centered_mse"] = float(np.average(((coeff[sel]-target[sel])**2).sum(1),weights=w))
            frames[int(f)] = scores
        result["panels"][folder] = dict(count=len(q),mapped=int((label>=0).sum()),frames=frames)
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.checkpoint,args.output)
