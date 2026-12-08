"""Separate normal template coverage and profile estimation in the teacher-free initializer."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    root=p.ROOT/"assets/runs"
    checkpoint=root/"metric-normal/initial.pt"
    model=train.load_model(checkpoint)
    fit,probe,_=p.normal_populations()
    enrol=train.normal_fit_groups(fit)[0]
    host=p.FrozenHost()
    rows=[]
    for index in np.linspace(0,len(enrol)-1,8,dtype=int):
        f,r=enrol[index]
        raw=p.read_normal_record(r)
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        ix=p.normal_queries(f,raw)
        x,patch,_=train.native_measurements(obs,ix)
        a,_,g,_,_=train.native_components(model,x,patch)
        j=model.joint_memory.coordinates(model.joint_features(a,g)).cpu().numpy()
        rows.append((j,train.measured_support(obs.xyz)[ix].astype(float),raw["allowed"][ix].astype(float)))
    x,physical,allowed=[np.concatenate(col) for col in zip(*rows)]
    old=np.arange(0,len(x),64)
    bank=model.joint_memory.bank.cpu().numpy()
    np.testing.assert_allclose(x[old],bank,rtol=0,atol=2.e-5)
    # Use the stored coordinates for the 512 original identity anchors (batch GEMM rounding).
    x[old]=bank
    v=model.shortlist.verifier
    np.testing.assert_array_equal(physical[old],v.compatibility.profiles.cpu().numpy())
    new,distortion=train.enrollment_medoids(x,old)
    specs={}
    for name,chosen in dict(original=old,medoid=new).items():
        for pooled in (False,True):
            mu,prior=train.enrollment_profiles(x,physical,allowed,chosen,pooled)
            specs[name+("_pooled" if pooled else "_single")]=(x[chosen],mu,prior)
    np.testing.assert_allclose(specs["original_single"][2],v.relation.classes.cpu().numpy(),atol=1.e-7)
    scale=v.compatibility.scale.cpu().numpy()
    result=dict(checkpoint=p.digest(checkpoint),enrollment=len(x),distortion=distortion,
                changed=int((old!=new).sum()),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        records=dict(fit+probe)
        d=train.registered_panel(root/folder,2,records)
        panel={}
        for mask,enc,ix in train.registered_encodings(model,host,d,records):
            q=train.reference_query(model,enc,ix).cpu()
            frame=int(d["frame"][mask][0])
            label=d["peer_label"][mask]
            mapped=label>=0
            metrics={}
            for name,(centers,means,prior) in specs.items():
                ids=train.reference_indices(q,torch.from_numpy(centers),4,4).numpy()
                error=np.square((d["peer_measured"][mask,None]-means[ids])/scale).mean(2)/2
                likelihood=prior[ids].mean(1)
                nll=-np.log(likelihood[mapped,label[mapped]])
                classes=label[mapped]
                metrics[name]=dict(physical=float((np.log(4)-logsumexp(-error,axis=1)).mean()),
                    semantic=float(nll.mean()),per_class={int(k):[int((classes==k).sum()),float(nll[classes==k].sum())]
                                                         for k in np.unique(classes)})
            panel[frame]=metrics
        result["panels"][folder]=panel
    p.write_json(out,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
