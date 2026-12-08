"""Fit a proper conditional forecast of real physical and categorical peer observations."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from registered_retrieval import assess, panel, source_queries, train, p


def run(checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT/"assets/runs"
    fit_records,probe_records,_ = p.normal_populations()
    records = dict(fit_records+probe_records)
    model,host = train.load_model(checkpoint),p.FrozenHost()
    compat = model.shortlist.verifier.compatibility
    scale = compat.scale.cpu().numpy().astype(float)
    bank = compat.profiles.cpu().numpy()/scale
    logs = np.log(model.shortlist.verifier.relation.classes.cpu().numpy().astype(float))
    data = panel(root/"normal-tail",1,records)
    assert set(data["frame"]).issubset(dict(train.normal_fit_groups(fit_records)[2]))
    x,_ = source_queries(model,host,data,records)
    weights = data["ordinary_weight"].astype(float)
    for f in np.unique(data["frame"]):
        sel = data["frame"]==f
        weights[sel] /= weights[sel].sum()
    weights /= weights.sum()
    head,history,_,_ = train.fit_outcomes(x,data["peer_measured"]/scale,data["peer_label"],weights,logs.shape[1],206)
    result = dict(checkpoint=p.digest(checkpoint),fit_count=len(x),history=history,panels={})
    for folder in ("normal-tail","normal-tail-later"):
        d = panel(root/folder,2,records)
        assert set(d["frame"]).issubset(dict(probe_records)) and max(data["frame"])<min(d["frame"])-2
        q,deployed = source_queries(model,host,d,records)
        with torch.no_grad():
            mu,logvar,available,logits = head(torch.as_tensor(q,dtype=torch.float32))
            variance = logvar.exp().numpy()
            mass = available.sigmoid().numpy()
            prob = logits.softmax(1).numpy()
        physical = cdist(mu.numpy(),bank,"sqeuclidean")/(2*bank.shape[1])+variance[:,None]/2
        categorical = -prob @ logs.T
        choices = dict(deployed=deployed)
        for name,w in (("outcome",mass[:,None]),("mapped",1)):
            choices[name] = np.argsort(physical+w*categorical,axis=1,kind="stable")[:,:4]
        label = d["peer_label"]
        target_cost = cdist(d["peer_measured"]/scale,bank,"sqeuclidean")/(2*bank.shape[1])
        category = logs[:,label.clip(0)].T
        frames = {}
        for f in np.unique(d["frame"]):
            sel = d["frame"]==f
            frames[int(f)] = {k:assess(ids[sel],target_cost[sel],category[sel],d["ordinary_weight"][sel],label[sel])
                              for k,ids in choices.items()}
        result["panels"][folder] = dict(count=len(q),mapped=int((label>=0).sum()),frames=frames,
                                        mean_availability=float(mass.mean()),mean_variance=float(variance.mean()))
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.checkpoint,args.output)
