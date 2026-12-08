"""Fit a spatial readout from actual normal surface revisits with whole-scan scoring."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def samples(model, host, records, folder, split):
    data = train.registered_panel(folder, split, records)
    parts = {k: [] for k in ("x","values","target","parent","frame","weight")}
    for f in np.unique(data["frame"]):
        take = data["frame"] == f
        expected = [data["slot"][take], data["peer_slot"][take]]
        for side, slots in enumerate(expected):
            raw = p.read_normal_record(records[f-side])
            obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
            ix = np.searchsorted(obs.ids, slots)
            np.testing.assert_array_equal(obs.ids[ix], slots)
            ev = {}
            pred = model.predict(obs, evidence=ev)
            np.testing.assert_array_equal(pred["slots"],obs.ids)
            assert torch.equal(pred["logits"],obs.logits)
            point = ev["point_before_region"]
            if side:
                parts["target"].append(point[ix,0].cpu())
            else:
                xyz = torch.as_tensor(obs.xyz,device=point.device)
                x, values = train.SurfaceReadout.design(point,xyz,obs.logits.softmax(1),ev["neighbors"],ix)
                parts["x"].append(x.cpu())
                parts["values"].append(values.cpu())
                parts["parent"].append(pred["score"][ix].cpu())
        parts["frame"].append(torch.as_tensor(data["frame"][take]))
        parts["weight"].append(torch.as_tensor(data["ordinary_weight"][take]).float())
    return {k: torch.cat(v) for k,v in parts.items()}


def run(out, seed):
    if out.exists():
        raise FileExistsError(out)
    root = p.ROOT/"assets/runs"
    fit, probe, _ = p.normal_populations()
    records = dict(fit+probe)
    model = train.load_model(train.DEFAULT_CHECKPOINT)
    host = p.FrozenHost()
    data = samples(model,host,records,root/"normal-tail",1)
    x, values, target = (data[k] for k in ("x","values","target"))
    weight = data["weight"]/data["weight"].mean()
    self_score = values[:,0]
    change = values[:,1:].mean(1)-self_score
    alpha = ((weight*change*(target-self_score)).sum()/(weight*change.square()).sum()).clamp(0,1)
    torch.manual_seed(seed)
    head = train.SurfaceReadout()
    head.center.copy_(x.mean((0,1)))
    head.scale.copy_(x.std((0,1)).clamp_min(1.e-5))
    opt = torch.optim.Adam(head.parameters(),lr=.002)
    rng = np.random.default_rng(seed)
    for _ in range(512):
        rows = rng.integers(len(x), size=256)
        error = head(x[rows],values[rows])-target[rows]
        loss = (weight[rows]*error.square()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    result = dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),seed=seed,fit_count=len(x),alpha=float(alpha),panels={})
    for name in ("normal-tail","normal-tail-later"):
        d = samples(model,host,records,root/name,2)
        values = d["values"]
        with torch.no_grad():
            scores = dict(point=values[:,0],parent=d["parent"],
                          constant=torch.lerp(values[:,0],values[:,1:].mean(1),alpha),
                          learned=head(d["x"],values))
        panel = {}
        for f in d["frame"].unique():
            take = d["frame"]==f
            y = d["target"][take]
            high = y>=torch.quantile(y,.95)
            panel[int(f)] = dict(n=len(y),high=int(high.sum()),mse={})
            for k,score in scores.items():
                err = (score[take]-y).square()
                panel[int(f)]["mse"][k] = [float(err.mean()),float(err[high].mean())]
        result["panels"][name] = panel
    out.mkdir()
    torch.save(head.state_dict(),out/"head.pt")
    p.write_json(out/"probe.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seed",type=int,default=206)
    args=parser.parse_args()
    run(args.out,args.seed)
