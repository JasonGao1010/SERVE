"""Verify the replacement against the normal-control intervention on entire original scans."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ray_field import p,train,RayDensity,evidence,rays


@torch.inference_mode()
def run(candidate_path,control_path,output):
    if output.exists():
        raise FileExistsError(output)
    control=json.loads(control_path.read_text())
    assert control["advance"] and control["checkpoint"]==p.digest(train.DEFAULT_CHECKPOINT)
    parent=train.load_model(train.DEFAULT_CHECKPOINT)
    model=train.load_model(candidate_path)
    parent_state=parent.state_dict()
    state=model.state_dict()
    assert {k for k in state if not k.startswith("ray_support.")}==parent_state.keys()
    for k,v in parent_state.items():
        assert torch.equal(v,state[k])
    path=control_path.parent/"mixture-206.pt"
    assert control["ray"]==p.digest(path)
    fitted=torch.load(path,map_location="cpu",weights_only=True)
    head=RayDensity(fitted["center"],fitted["scale"])
    head.load_state_dict(fitted)
    for k,v in model.ray_support.density.state_dict().items():
        assert torch.equal(v.cpu(),fitted[k])
    for arr,key in ((model.ray_support.knots,"knots"),(model.ray_support.values,"support")):
        np.testing.assert_array_equal(arr.cpu().numpy(),control[key])
    records=dict(p.normal_populations()[1])
    host=p.FrozenHost()
    result=dict(checkpoint=p.digest(candidate_path),frames={})
    for f in (219,319):
        raw=p.read_normal_record(records[f])
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
        sample,enc=parent.encode_measurements(obs,inputs)
        ray=evidence(head,tuple(torch.from_numpy(v) for v in rays(obs.xyz,np.arange(len(obs.ids)))))[:,0]
        original=enc["estimated_support"]
        enc["estimated_support"]=torch.as_tensor(np.interp(ray,control["knots"],control["support"]),
                                                 dtype=original.dtype,device=original.device)
        expected={}
        pred=parent.score_encoded(sample,enc,evidence=expected)
        ev={}
        actual=model.predict(obs,evidence=ev)
        assert np.array_equal(actual["slots"],raw["slots"]) and torch.equal(actual["logits"],obs.logits)
        for k in ("estimated_support","reference_ids"):
            torch.testing.assert_close(ev[k],expected[k],atol=0,rtol=0)
        torch.testing.assert_close(actual["score"],pred["score"],atol=0,rtol=0)
        result["frames"][f]=dict(slots=len(obs.ids),changed=int((ev["estimated_support"]!=original).sum()))
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("candidate","control","output"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    run(a.candidate,a.control,a.output)
