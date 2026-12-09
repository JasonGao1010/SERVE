"""Counterfactual sensor grid in only the deployed region readout, on unmodified source observations."""
import argparse
from pathlib import Path

import numpy as np
import torch

from region_viewpoint import overlap,peer_coordinates,train,p


@torch.inference_mode()
def run(output):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    exposed={role[i][0] for role in train.normal_fit_groups(fit)[:2]
             for i in np.linspace(0,len(role)-1,8,dtype=int)}
    result=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        data=train.registered_panel(p.ROOT/"assets/runs"/folder,2,records)
        panel=[]
        for frame in np.unique(data["frame"]):
            if exposed.intersection((frame,frame-1,frame-2)):
                continue
            src,peer=[p.read_normal_record(records[f]) for f in (frame,frame-1)]
            obs=p.adapted_observations(host,src["xyzi"],src["slots"])
            evidence,parts={},{}
            pred=model.predict(obs,evidence=evidence,decomposition=parts)
            point=evidence["point_before_region"]
            delta=parts["region_delta"]
            original=parts["region_structure"]
            replay=model.region_readout(point,train.region_features(original,point[:,0]),delta)
            torch.testing.assert_close(replay,pred["score"],rtol=0,atol=0)
            np.testing.assert_array_equal(obs.ids,src["slots"])
            assert torch.equal(pred["logits"],obs.logits)
            semantic=pred["semantic"].cpu().numpy()
            shifted=train.region_structure(obs.xyz,semantic,grid_xyz=peer_coordinates(src,peer))
            score=model.region_readout(point,train.region_features(shifted,point[:,0]),delta)
            base=replay.cpu().numpy()
            value=score.cpu().numpy()
            jac=overlap(original[1],shifted[1])
            normal=src["normal"]
            severe=normal&(jac<.5)
            same=normal&(jac==1)
            np.testing.assert_array_equal(value[same],base[same])
            assert np.isfinite(value).all()
            cutoff=float(np.quantile(base[normal],.99,method="higher"))
            alarms=[(v>cutoff)&normal for v in (base,value)]
            diff=np.abs(value-base)
            panel.append(dict(frame=int(frame),normal=int(normal.sum()),changed=int((normal&(diff>0)).sum()),
                              below_half=int(severe.sum()),mae=float(diff[normal].mean()),
                              q99_abs=float(np.quantile(diff[normal],.99)),maximum=float(diff[normal].max()),
                              severe_mae=float(diff[severe].mean()) if severe.any() else None,
                              parent_alarms=int(alarms[0].sum()),lost=int((alarms[0]&~alarms[1]).sum()),
                              gained=int((alarms[1]&~alarms[0]).sum())))
        result["panels"][folder]=panel
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
