"""Test an acquisition-dependent appearance width against an independent normal revisit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scan_calibration import design,train,p


@torch.inference_mode()
def run(output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT/"assets/runs"
    calibration=json.loads((root/"metric-field/scan-calibration.json").read_text())
    assert calibration["checkpoint"]==p.digest(train.DEFAULT_CHECKPOINT)
    c=calibration["fit_constants"]
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    train_frames=[f for f,_ in train.normal_fit_groups(fit)[2] if f<210 and f%10 in (3,6)]
    assert calibration["fit"]==train_frames
    model=train.load_model(train.DEFAULT_CHECKPOINT)
    host=p.FrozenHost()
    result=dict(checkpoint=calibration["checkpoint"],panels={})
    for name in ("normal-tail","normal-tail-later"):
        d=train.registered_panel(root/name,2,records)
        panel={}
        for f in np.unique(d["frame"]):
            mask=d["frame"]==f
            scores={}
            for side,slots in enumerate((d["slot"][mask],d["peer_slot"][mask])):
                raw=p.read_normal_record(records[f-side])
                obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
                ix=np.searchsorted(obs.ids,slots)
                np.testing.assert_array_equal(obs.ids[ix],slots)
                inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
                sample,enc=model.encode_measurements(obs,inputs)
                ev={}
                pred=model.score_encoded(sample,enc,evidence=ev)
                assert torch.equal(pred["logits"],obs.logits)
                original=pred["score"][ix].cpu().numpy()
                if side:
                    target=original
                    continue
                scores["parent"]=original
                q=ev["appearance_quantiles"]
                z=(design(obs.xyz)-c["center"])/c["scale"]
                for k,width in dict(constant=c["mean"][1],geometry=c["mean"][1]+z@np.asarray(c["coef"])[:,1]).items():
                    half=.5*np.exp(width)
                    quant=torch.stack((q[1]-half,q[1],q[1]+half))
                    adjusted=model.score_encoded(sample,enc,appearance_quantiles=quant)
                    scores[k]=adjusted["score"][ix].cpu().numpy()
            high=target>=np.quantile(target,.95,method="higher")
            metrics={}
            for k,score in scores.items():
                err=(score-target)**2
                metrics[k]=[float(err.mean()),float(err[high].mean())]
            panel[int(f)]=dict(n=len(target),high=int(high.sum()),mse=metrics)
        result["panels"][name]=panel
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
