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
def run(out,candidate=None,profile_controls=False):
    if out.exists():
        raise FileExistsError(out)
    root=p.ROOT/"assets/runs"
    checkpoint=root/"metric-normal/initial.pt"
    model=train.load_model(checkpoint)
    fit,probe,_=p.normal_populations()
    enrol=train.normal_fit_groups(fit)[0]
    host=p.FrozenHost()
    rows=[]
    marginals=[]
    for index in np.linspace(0,len(enrol)-1,8,dtype=int):
        f,r=enrol[index]
        raw=p.read_normal_record(r)
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        ix=p.normal_queries(f,raw)
        x,patch,_=train.native_measurements(obs,ix)
        a,_,g,_,_=train.native_components(model,x,patch)
        j=model.joint_memory.coordinates(model.joint_features(a,g)).cpu().numpy()
        if candidate or profile_controls:
            marginals.append(tuple(torch.nn.functional.normalize(z).cpu().numpy() for z in (a,g)))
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
            if pooled and profile_controls:
                assignment=train.enrollment_assignment(x,x[chosen])
                counts=np.bincount(assignment,weights=allowed.sum(1),minlength=len(chosen))
                hist=allowed[chosen]*counts[:,None]
                single=(hist+1/hist.shape[1])/(hist.sum(1,keepdims=True)+1)
                specs[name+"_count_matched"]=(x[chosen],mu,single)
    np.testing.assert_allclose(specs["original_single"][2],v.relation.classes.cpu().numpy(),atol=1.e-7)
    if candidate or profile_controls:
        checked_path=candidate or root/"medoid-enrollment/initial.pt"
        enrolled=train.load_model(checked_path,device="cpu")
        for bank,parts in zip((enrolled.appearance_memory,enrolled.geometry_memory),zip(*marginals)):
            np.testing.assert_allclose(bank.bank.cpu().numpy(),np.concatenate(parts)[new],atol=2.e-5,rtol=0)
            truth=allowed[new]
            np.testing.assert_array_equal(bank.classes.cpu().numpy(),np.where(truth.any(1),truth.argmax(1),-1))
        del enrolled
    deployed = train.load_model(candidate) if candidate else None
    if deployed is not None:
        verifier=deployed.shortlist.verifier
        for actual,expected in ((deployed.joint_memory.bank,specs["medoid_pooled"][0]),
                                (verifier.compatibility.profiles,specs["medoid_pooled"][1]),
                                (verifier.relation.classes,specs["medoid_pooled"][2]),
                                (verifier.tokens,specs["medoid_pooled"][0])):
            np.testing.assert_allclose(actual.cpu().numpy(),expected,atol=2.e-5,rtol=0)
        torch.testing.assert_close(deployed.neighbor_bias,model.neighbor_bias,rtol=0,atol=2.e-6)
        torch.testing.assert_close(verifier.compatibility.scale,v.compatibility.scale,rtol=0,atol=2.e-6)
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
            if deployed is not None:
                raw=p.read_normal_record(records[frame])
                obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
                ev={}
                pred=deployed.predict(obs,evidence=ev)
                assert torch.equal(pred["logits"],obs.logits) and np.array_equal(pred["slots"],obs.ids)
                assert np.array_equal(obs.ids[ix],d["slot"][mask])
                actual_ids=ev["reference_ids"][ix].cpu().numpy()
            label=d["peer_label"][mask]
            mapped=label>=0
            metrics={}
            for name,(centers,means,prior) in specs.items():
                ids=train.reference_indices(q,torch.from_numpy(centers),4,4).numpy()
                if deployed is not None and name=="medoid_pooled":
                    np.testing.assert_array_equal(ids,actual_ids)
                error=np.square((d["peer_measured"][mask,None]-means[ids])/scale).mean(2)/2
                likelihood=prior[ids].mean(1)
                nll=-np.log(likelihood[mapped,label[mapped]])
                classes=label[mapped]
                metrics[name]=dict(physical=float((np.log(4)-logsumexp(-error,axis=1)).mean()),
                    semantic=float(nll.mean()),per_class={int(k):[int((classes==k).sum()),float(nll[classes==k].sum())]
                                                         for k in np.unique(classes)})
                if profile_controls:
                    # Conditional semantic evidence from geometry, keeping all four class marginals fixed.
                    for side,observed in (("source",d["measured"][mask]),("peer",d["peer_measured"][mask])):
                        z=-np.square((observed[:,None]-means[ids])/scale).mean(2)/2
                        log_weight=z-logsumexp(z,axis=1,keepdims=True)
                        log_class=np.log(prior[ids[mapped],label[mapped,None]])
                        combined=-logsumexp(log_weight[mapped]+log_class,axis=1)
                        metrics[name][side+"_gain"]=float((nll-combined).mean())
            panel[frame]=metrics
        result["panels"][folder]=panel
    if candidate:
        result["candidate"]=p.digest(candidate)
    p.write_json(out,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--profile-controls",action="store_true")
    args=parser.parse_args()
    run(args.out,args.candidate,args.profile_controls)
