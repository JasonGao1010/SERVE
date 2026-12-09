"""Verify deployment against the complete teacher observations and the original padded research head."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from template_enrollment import train,p


@torch.inference_mode()
def run(candidate_path,fit_folder,output):
    if output.exists():
        raise FileExistsError(output)
    parent=train.load_model(train.DEFAULT_CHECKPOINT)
    candidate=train.load_model(candidate_path)
    state=torch.load(fit_folder/"local.pt",map_location="cpu",weights_only=True)
    head=train.AppearanceMoments(*(state[k] for k in ("location","scale","shift_scale","spread_scale")))
    head.load_state_dict(state)
    head=head.to(parent.view_affine.device).eval()
    new=candidate.state_dict()
    for k,value in parent.state_dict().items():
        if k.startswith(("alternate.","expansion.alternate.","expansion.variance.")) or k in ("input_mean","input_scale"):
            assert k not in new
        else:
            assert torch.equal(new[k],value),k
    assert candidate.appearance_moments.location.numel()==48+candidate.classes+8
    host=p.FrozenHost()
    records=dict(p.normal_populations()[1])
    result=dict(parent=p.digest(train.DEFAULT_CHECKPOINT),candidate=p.digest(candidate_path),
                parameters=sum(v.numel() for v in candidate.parameters()),frames={})
    memory=parent.appearance_memory
    bank=memory.bank.cpu().numpy()
    for f in (219,249,279,309,319,349):
        raw=p.read_normal_record(records[f])
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
        sample,enc=parent.encode_measurements(obs,inputs)
        parent_refs=parent.retrieve(enc,with_distances=True)
        original=parent.score_retrieved(sample,enc,parent_refs)["score"]
        radii=[]
        for i in range(0,len(obs.ids),8192):
            take=slice(i,i+8192)
            q,delta=parent.appearance_coordinates(enc["appearance"][take],enc["alternate_appearance"][take],memory)
            u=(q+delta).to(head.location.device)
            x=torch.cat((u.float(),obs.logits[take],enc["physical"][take],torch.zeros_like(enc["atg"][take]).flatten(1)),1)
            mean,spread=head(x,u)
            cost=cdist(mean.cpu().numpy(),bank,"sqeuclidean")+spread.cpu().numpy()[:,None]
            radii.append(np.sqrt(np.partition(cost,3,axis=1)[:,3]))
        radius=torch.from_numpy(np.concatenate(radii)).to(head.location.device)*parent.view_affine[0]+parent.view_affine[1]
        teacher=parent.score_retrieved(sample,enc,(radius,*parent_refs[1:]))
        ev={}
        pred=candidate.predict_measurements(obs,inputs,evidence=ev)
        np.testing.assert_array_equal(pred["slots"],obs.ids)
        assert torch.equal(pred["logits"],obs.logits) and torch.equal(ev["reference_ids"],parent_refs[3])
        torch.testing.assert_close(ev["appearance_radius"],radius,rtol=0,atol=2.e-5)
        torch.testing.assert_close(pred["score"],teacher["score"],rtol=0,atol=2.e-5)
        assert torch.equal(ev["geometry_distance"],parent_refs[1]) and torch.equal(ev["joint_distance"],parent_refs[2])
        normal=raw["normal"]
        orig=original.cpu().numpy()[normal]
        test=pred["score"].cpu().numpy()[normal]
        truth=teacher["score"].cpu().numpy()[normal]
        cutoff=np.quantile(orig,.99,method="higher")
        np.testing.assert_array_equal(test>cutoff,truth>cutoff)
        result["frames"][str(f)]=dict(returns=len(obs.ids),normal=len(test),changed=int((test!=orig).sum()),
            max_error=float(np.abs(test-truth).max()),radius_error=float((ev["appearance_radius"]-radius).abs().max()),
            lost=int(((orig>cutoff)&(test<=cutoff)).sum()),gained=int(((orig<=cutoff)&(test>cutoff)).sum()))
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","fit","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.checkpoint,args.fit,args.output)
