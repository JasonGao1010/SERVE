"""Verify the standalone source-only model against an intervention on the unmodified trained parent."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch.nn import functional as F

from template_enrollment import train,p


@torch.inference_mode()
def verify(path,output):
    if output.exists():
        raise FileExistsError(output)
    parent=train.load_model(train.DEFAULT_CHECKPOINT)
    candidate=train.load_model(path)
    original,actual=parent.state_dict(),candidate.state_dict()
    deleted={k for k in original if k not in actual}
    assert deleted=={k for k in original if k.startswith(("alternate.","expansion.alternate.","expansion.variance."))
                     or k in ("input_mean","input_scale")}
    assert set(actual)-set(original)=={"single_appearance"}
    for k in actual.keys()&original.keys():
        assert torch.equal(actual[k],original[k]),k
    host=p.FrozenHost()
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    result=dict(checkpoint=p.digest(path),parent=p.digest(train.DEFAULT_CHECKPOINT),
                parameters=sum(v.numel() for v in candidate.parameters()),removed=sorted(deleted),frames={})
    for frame in (219,249,279,309,319,349):
        raw=p.read_normal_record(records[frame])
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
        sample,enc=parent.encode_measurements(obs,inputs)
        prior=parent.score_encoded(sample,enc)
        enc["alternate_appearance"]=enc["appearance"]
        enc["view_variance"]=torch.zeros_like(enc["view_variance"])
        expected={}
        oracle=parent.score_encoded(sample,enc,evidence=expected)
        evidence={}
        test=candidate.predict_measurements(obs,inputs,evidence=evidence)
        assert "alternate_appearance" not in evidence and "view_variance" not in evidence
        np.testing.assert_array_equal(test["slots"],obs.ids)
        assert torch.equal(oracle["logits"],obs.logits) and torch.equal(test["logits"],obs.logits)
        torch.testing.assert_close(test["score"],oracle["score"],rtol=0,atol=2.e-5)
        torch.testing.assert_close(evidence["appearance_radius"],expected["appearance_radius"],rtol=1.e-12,atol=1.e-12)
        assert torch.equal(evidence["reference_ids"],expected["reference_ids"])
        assert torch.equal(evidence["appearance"],expected["appearance"])
        memory=candidate.appearance_memory
        u=F.normalize(evidence["appearance"][::128].double().cpu(),dim=1)@memory.metric.cpu()
        dist=cdist(u.numpy(),memory.bank.cpu().numpy())
        ids=np.argsort(dist,axis=1,kind="stable")[:,:4]
        radius,selected=candidate.marginal(evidence["appearance"][::128],memory)
        np.testing.assert_array_equal(selected.numpy(),ids)
        np.testing.assert_allclose(radius.numpy(),np.take_along_axis(dist,ids,1)[:,-1],atol=1.e-12)
        rows=raw["normal"]
        baseline=prior["score"].cpu().numpy()[rows]
        score=test["score"].cpu().numpy()[rows]
        truth=oracle["score"].cpu().numpy()[rows]
        q=np.quantile(baseline,.99,method="higher")
        np.testing.assert_array_equal(score>q,truth>q)
        result["frames"][str(frame)]=dict(returns=len(obs.ids),normal=int(rows.sum()),
                changed=int((baseline!=score).sum()),maximum_error=float(np.abs(truth-score).max()),
                lost=int(((baseline>q)&(score<=q)).sum()),gained=int(((baseline<=q)&(score>q)).sum()))
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    verify(args.checkpoint,args.output)
