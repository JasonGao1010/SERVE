"""Fit a proper conditional forecast of real physical and categorical peer observations."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from registered_retrieval import assess, panel, source_queries, train, p


class OutcomeHead(nn.Module):
    def __init__(self,mean,scale,dimensions,classes):
        super().__init__()
        self.register_buffer("center",torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer("scale",torch.as_tensor(scale,dtype=torch.float32))
        self.width = dimensions
        self.network = nn.Sequential(nn.Linear(len(mean),64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,dimensions+2+classes))

    def forward(self,x):
        out = self.network((x-self.center)/self.scale)
        return out[:,:self.width],out[:,self.width].clamp(-12,12),out[:,self.width+1],out[:,self.width+2:]


def fit_head(x,physical,labels,weights,classes,seed):
    torch.manual_seed(seed)
    d = physical.shape[1]
    center = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=weights)).clip(1.e-8)
    head = OutcomeHead(center,scale,d,classes)
    mapped = labels>=0
    mean = np.average(physical,axis=0,weights=weights)
    variance = np.average(((physical-mean)**2).mean(1),weights=weights)
    mass = np.average(mapped,weights=weights)
    prior = np.bincount(labels[mapped],weights=weights[mapped]*len(x),minlength=classes)+.5
    bias = np.r_[mean,np.log(variance),np.log(mass/(1-mass)),np.log(prior/prior.sum())]
    with torch.no_grad():
        head.network[-1].weight.zero_()
        head.network[-1].bias.copy_(torch.from_numpy(bias))
    x,physical = (torch.as_tensor(v,dtype=torch.float32) for v in (x,physical))
    labels = torch.as_tensor(labels,dtype=torch.long)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(head.parameters(),lr=.001)
    history = []
    for _ in range(512):
        rows = rng.choice(len(x),256,replace=True,p=weights)
        mu,logvar,available,logits = head(x[rows])
        y = labels[rows]
        valid = y>=0
        error = (physical[rows]-mu).square().mean(1)
        nll = .5*(error*(-logvar).exp()+logvar)
        indicator = F.binary_cross_entropy_with_logits(available,valid.float())
        categorical = F.cross_entropy(logits,y,ignore_index=-1,reduction="sum")/len(y)
        loss = nll.mean()+indicator+categorical
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append([float(v.detach()) for v in (nll.mean(),indicator,categorical)])
    return head,history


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
    head, history = fit_head(x,data["peer_measured"]/scale,data["peer_label"],weights,logs.shape[1],206)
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
