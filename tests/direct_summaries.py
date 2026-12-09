"""Compare original and folded global template summaries through complete native predictions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from appearance_support import train,p


@torch.inference_mode()
def run(parent_path, candidate_path, output):
    if output.exists():
        raise FileExistsError(output)
    parent,candidate=[train.load_model(path) for path in (parent_path,candidate_path)]
    keys,summary=parent.template_tokens()
    other,folded=candidate.template_tokens()
    assert torch.equal(keys,other) and torch.equal(summary,folded)
    result=dict(parent=p.digest(parent_path),candidate=p.digest(candidate_path),
                parameters=[sum(v.numel() for v in m.parameters()) for m in (parent,candidate)],frames={})
    assert result["parameters"][1]<result["parameters"][0]
    records=dict(p.normal_populations()[1])
    host=p.FrozenHost()
    for f in (219,249,279,309,319,349):
        raw=p.read_normal_record(records[f])
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        meas=train.native_measurements(obs,np.arange(len(obs.ids)))
        predictions=[]
        for m in (parent,candidate):
            ev={}
            pred=m.predict_measurements(obs,meas,evidence=ev)
            assert torch.equal(pred["logits"],obs.logits)
            np.testing.assert_array_equal(pred["slots"],obs.ids)
            predictions.append([pred["score"],ev["reference_ids"],ev["appearance_radius"],ev["geometry_distance"],ev["joint_distance"]])
        for a,b in zip(*predictions):
            assert torch.equal(a,b),f
        score=predictions[0][0].cpu().numpy()[raw["normal"]]
        result["frames"][str(f)]=dict(returns=len(obs.ids),normal=len(score),alarms=int((score>np.quantile(score,.99,method="higher")).sum()))
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","candidate","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.parent,args.candidate,args.output)
