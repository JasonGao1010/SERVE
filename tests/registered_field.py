"""Verify complete registered selection, observed distances, native outputs and normal tails."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from registered_retrieval import assess, train, p


@torch.inference_mode()
def run(parent, checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    original,model = train.load_model(parent),train.load_model(checkpoint)
    for k,v in original.state_dict().items():
        if not torch.equal(v,model.state_dict()[k]):
            raise ValueError(f"Selector fit changed inherited state: {k}")
    cpu_head = copy.deepcopy(model.outcome).cpu()
    verifier = model.shortlist.verifier
    scale = verifier.compatibility.scale.cpu().numpy().astype(float)
    bank = verifier.compatibility.profiles.cpu().numpy()/scale
    logs = np.log(verifier.relation.classes.cpu().numpy().astype(float))
    study = json.loads((parent.parent/"registered-outcomes.json").read_text())
    fit = json.loads((checkpoint.parent/"fit.json").read_text())
    np.testing.assert_array_equal(fit["history"],study["history"])
    assert p.digest(parent)==study["checkpoint"]
    fit_records,probe_records,_ = p.normal_populations()
    records = dict(fit_records+probe_records)
    root = p.ROOT/"assets/runs"
    panels = {k:train.registered_panel(root/k,2,records) for k in ("normal-tail","normal-tail-later")}
    _,scale_role,_ = train.normal_fit_groups(fit_records)
    groups = dict(scale=[scale_role[i][0] for i in np.linspace(0,len(scale_role)-1,8,dtype=int)],
                  probe=[219,249,279,309],later=[319,329,339,349])
    frames = sorted({f for group in groups.values() for f in group}|
                    {int(f) for panel in panels.values() for f in panel["frame"]})
    host = p.FrozenHost()
    entries = {}
    result = dict(parent=p.digest(parent),candidate=p.digest(checkpoint),observed=0,changed_scores=0,
                  changed_sets=0,ordered_changed=0,prediction_seconds=[0.,0.],witness_rows=0,panels={},max_distance_error=0.)
    for index,f in enumerate(frames):
        raw = p.read_normal_record(records[f])
        obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
        rows = p.normal_queries(f,raw)
        y = raw["allowed"][rows]
        wrong = y.any(1) & ~y[np.arange(len(y)),obs.logits[rows].argmax(1).cpu().numpy()]
        inputs = train.native_measurements(obs,np.arange(len(obs.ids)))
        out,ids = {},{}
        for j in ((0,1) if index%2==0 else (1,0)):
            state = {}
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = (original,model)[j].predict_measurements(obs,inputs,evidence=state)
            torch.cuda.synchronize()
            result["prediction_seconds"][j]+=time.perf_counter()-start
            assert np.array_equal(pred["slots"],obs.ids) and torch.equal(pred["logits"],obs.logits)
            assert torch.equal(pred["semantic"],obs.logits.argmax(1))
            out[j] = pred["score"].cpu().numpy()
            ids[j] = state["reference_ids"].cpu().numpy()
            if j==0:
                continue
            for name,data in panels.items():
                mask = data["frame"]==f
                if not mask.any():
                    continue
                ix = np.searchsorted(obs.ids,data["slot"][mask])
                assert np.array_equal(obs.ids[ix],data["slot"][mask])
                # Reconstruct the production GEMMs on the same full-scan blocks.
                # Selecting rows before the float32 scene projection changes its reduction order.
                full_query = torch.cat([train.reference_query(model,state,slice(start,start+8192))
                                        for start in range(0,len(obs.ids),8192)])
                q = full_query[ix]
                mu,logvar,r,logits = cpu_head(q.float())
                physical = cdist(mu.numpy(),bank,"sqeuclidean")/(2*bank.shape[1])+logvar.exp().numpy()[:,None]/2
                cost = physical-r.sigmoid().numpy()[:,None]*(logits.softmax(1).numpy() @ logs.T)
                expected = np.argsort(cost,axis=1,kind="stable")[:,:4]
                assert np.array_equal(np.sort(expected,axis=1),np.sort(ids[j][ix],axis=1))
                distances = (q[:,None]-model.joint_memory.bank.cpu()[ids[j][ix]]).norm(dim=2)
                assert torch.all(distances[:,1:]>=distances[:,:-1])
                diff = (distances[:,0]-state["joint_distance"][ix].cpu()).abs().max().item()
                result["max_distance_error"] = max(result["max_distance_error"],diff)
                if diff>1.e-6:
                    raise ValueError(f"Observed distance error {diff} on frame {f}")
                label = data["peer_label"][mask]
                true_cost = cdist(data["peer_measured"][mask]/scale,bank,"sqeuclidean")/(2*bank.shape[1])
                scores = assess(ids[j][ix],true_cost,logs[:,label.clip(0)].T,data["ordinary_weight"][mask],label)
                reference = study["panels"][name]["frames"][str(f)]["outcome"]
                for metric,v in scores.items():
                    np.testing.assert_allclose(v,reference[metric],rtol=1.e-10,atol=1.e-10)
                result["witness_rows"] += len(ix)
        result["observed"] += len(obs.ids)
        result["changed_scores"] += int((out[0]!=out[1]).sum())
        result["ordered_changed"] += int((ids[0]!=ids[1]).any(1).sum())
        result["changed_sets"] += int((np.sort(ids[0],axis=1)!=np.sort(ids[1],axis=1)).any(1).sum())
        entries[f] = np.column_stack((out[0][rows],out[1][rows])),wrong,~y.any(1)
    for name,indices in groups.items():
        s,w,u = [np.concatenate([entries[f][i] for f in indices]) for i in range(3)]
        if name=="scale":
            q99 = np.quantile(s,.99,axis=0,method="higher")
            result["thresholds"] = q99.tolist()
        else:
            alarm = s>q99
            result["panels"][name] = {k:dict(count=int(m.sum()),alarms=alarm[m].sum(0).tolist())
                                      for k,m in dict(all=np.ones(len(s),bool),wrong=w,unmapped=u).items()}
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.parent,args.candidate,args.output)
