"""Measure joint adaptation on full normal scans with fixed source slots and peer outcomes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from registered_retrieval import assess,train,p


@torch.inference_mode()
def run(parent,initial,candidate,output):
    if output.exists():
        raise FileExistsError(output)
    models=[train.load_model(path) for path in (parent,initial,candidate)]
    verifier=models[0].shortlist.verifier
    scale=verifier.compatibility.scale.cpu().numpy().astype(float)
    bank=verifier.compatibility.profiles.cpu().numpy()/scale
    logs=np.log(verifier.relation.classes.cpu().numpy().astype(float))
    for model in models[1:]:
        v=model.shortlist.verifier
        assert torch.equal(v.compatibility.profiles,verifier.compatibility.profiles)
        assert torch.equal(v.compatibility.scale,verifier.compatibility.scale)
        assert torch.equal(v.relation.classes,verifier.relation.classes)
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    host=p.FrozenHost()
    root=p.ROOT/"assets/runs"
    reference=json.loads((parent.parent/"registered-outcomes.json").read_text())
    normal_groups=dict(early=[219,249,279,309],later=[319,329,339,349])
    result=dict(checkpoints=[p.digest(path) for path in (parent,initial,candidate)],
                normal={},witness={},summary={})
    for name in ("normal-tail","normal-tail-later"):
        d=train.registered_panel(root/name,2,records)
        result["witness"][name]={}
        for f in np.unique(d["frame"]):
            assert f in dict(probe)
            raw=p.read_normal_record(records[f])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
            rows=p.normal_queries(f,raw)
            sel=d["frame"]==f
            ix=np.searchsorted(obs.ids,d["slot"][sel])
            assert np.array_equal(obs.ids[ix],d["slot"][sel])
            y=d["peer_label"][sel]
            cost=cdist(d["peer_measured"][sel]/scale,bank,"sqeuclidean")/(2*bank.shape[1])
            forecasts=[];scores=[]
            for model in models:
                state={}
                pred=model.predict_measurements(obs,inputs,evidence=state)
                assert torch.equal(pred["logits"],obs.logits) and np.array_equal(pred["slots"],obs.ids)
                ids=state["reference_ids"][ix].cpu().numpy()
                forecasts.append(assess(ids,cost,logs[:,y.clip(0)].T,d["ordinary_weight"][sel],y))
                scores.append(pred["score"][rows].cpu().numpy())
            expected=reference["panels"][name]["frames"][str(f)]
            for j,key in enumerate(("deployed","outcome")):
                for metric,v in forecasts[j].items():
                    np.testing.assert_allclose(v,expected[key][metric],rtol=1.e-10,atol=1.e-10)
            result["witness"][name][int(f)]=forecasts
            errors=np.abs(np.stack(scores[1:],axis=1)-scores[0][:,None])
            tail=scores[0]>=np.quantile(scores[0],.99,method="higher")
            result["normal"][int(f)]=dict(count=len(rows),mae=errors.mean(0).tolist(),tail_mae=errors[tail].mean(0).tolist())
    pass_normal=True
    for name,frames in normal_groups.items():
        means=np.mean([result["normal"][f]["mae"] for f in frames],axis=0)
        result["summary"][name+"_mae"]=means.tolist()
        pass_normal=pass_normal and bool(means[1]<means[0])
    pass_witness=True
    for name,frames in result["witness"].items():
        avg={key:np.mean([[scores[j][key] for j in range(3)] for scores in frames.values()],axis=0).tolist()
             for key in ("physical","semantic","joint")}
        result["summary"][name]=avg
        pass_witness=pass_witness and all(values[2]<values[0] for values in avg.values())
    result["advance"]=pass_normal and pass_witness
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","initial","candidate","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    run(a.parent,a.initial,a.candidate,a.output)
