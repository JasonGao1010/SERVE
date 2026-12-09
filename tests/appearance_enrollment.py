"""Transfer affine revisit projections to the same 512 actually enrolled independent identities."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

from template_enrollment import train,p


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)


@torch.inference_mode()
def run(output,compact=False):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    original=train.load_model(root/"metric-normal/initial.pt")
    medoid=train.load_model(root/"medoid-enrollment/initial.pt")
    host=p.FrozenHost()
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    roles=train.normal_fit_groups(fit)
    excluded={frames[i][0] for frames in roles[:2] for i in np.linspace(0,len(frames)-1,8,dtype=int)}
    joint=[];native=[]
    for i in np.linspace(0,len(roles[0])-1,8,dtype=int):
        f,r=roles[0][i]
        raw=p.read_normal_record(r)
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        ix=p.normal_queries(f,raw)
        x,patch,_=train.native_measurements(obs,ix)
        a,_,g,_,_=train.native_components(original,x,patch)
        joint.append(original.joint_features(a,g).double().cpu().numpy())
        native.append(obs.features[ix].cpu().numpy().astype(float))
    x=np.concatenate(joint)
    old=np.arange(0,len(x),64)
    np.testing.assert_allclose(x[old],original.joint_memory.bank.cpu().numpy(),atol=2.e-5,rtol=0)
    x[old]=original.joint_memory.bank.cpu().numpy()
    chosen,_=train.enrollment_medoids(x,old)
    np.testing.assert_allclose(x[chosen],medoid.joint_memory.bank.cpu().numpy(),atol=2.e-5,rtol=0)
    all_native=np.concatenate(native)
    native=all_native[chosen]
    with np.load(root/"repeat-appearance/projections.npz") as d:
        maps={k:(d["mean"] if k!="native" else np.zeros_like(d["mean"]),d[k+"_basis"])
              for k in ("native","pca","registered","shuffled")}
    if compact:
        # Preserve native cosine geometry under a rank-48 bottleneck with equal return weight.
        normalized=unit(all_native)
        _,vectors=np.linalg.eigh(normalized.T@normalized/len(normalized))
        maps["angular_pca"]=(np.zeros(native.shape[1]),vectors[:,-48:])
        maps["centered_native"]=(maps["pca"][0],np.eye(native.shape[1]))
        maps["unwhitened"]=(maps["pca"][0],unit(maps["pca"][1].T).T)
    banks={k:torch.from_numpy(unit((native-mean)@basis)) for k,(mean,basis) in maps.items()}
    v=medoid.shortlist.verifier
    means=v.compatibility.profiles.cpu().numpy().astype(float)
    scale=v.compatibility.scale.cpu().numpy().astype(float)
    prior=v.relation.classes.cpu().numpy().astype(float)
    result={}
    for folder in ("normal-tail","normal-tail-later"):
        data=train.registered_panel(root/folder,2,records)
        group={}
        for f in np.unique(data["frame"]):
            if excluded.intersection((f,f-1,f-2)):
                continue
            raw=p.read_normal_record(records[f])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            mask=data["frame"]==f
            ix=np.searchsorted(obs.ids,data["slot"][mask])
            np.testing.assert_array_equal(obs.ids[ix],data["slot"][mask])
            _,enc=medoid.encode_measurements(obs,train.native_measurements(obs,np.arange(len(obs.ids))))
            _,ap=medoid.marginal(enc["appearance"][ix],medoid.appearance_memory,enc["alternate_appearance"][ix])
            choices=dict(original_appearance=ap.numpy(),original_joint=medoid.retrieve(enc)[3][ix].cpu().numpy())
            q=obs.features[ix].cpu().numpy().astype(float)
            for k,(mean,basis) in maps.items():
                coords=torch.from_numpy(unit((q-mean)@basis))
                choices[k]=train.reference_indices(coords,banks[k],4,4).numpy()
            frame={}
            y=data["peer_label"][mask]
            mapped=y>=0
            for k,ids in choices.items():
                error=(((data["peer_measured"][mask,None]-means[ids])/scale)**2).mean(2)/2
                cat=-np.log(prior[ids].mean(1)[mapped,y[mapped]])
                frame[k]=dict(physical=float((np.log(4)-logsumexp(-error,axis=1)).mean()),
                              semantic=float(cat.mean()),categories={int(label):[int((y[mapped]==label).sum()),
                              float(cat[y[mapped]==label].sum())] for label in np.unique(y[mapped])},used=len(np.unique(ids)))
            if compact:
                absolute=np.abs(unit(q)@banks["native"].numpy().T
                                -unit(q@maps["angular_pca"][1])@banks["angular_pca"].numpy().T)
                overlap=(choices["angular_pca"][:,:,None]==choices["native"][:,None,:]).any(2).sum(1)
                frame["angular_pca"].update(cosine_mae=float(absolute.mean()),native_overlap=float(overlap.mean()))
            group[int(f)]=frame
        result[folder]=group
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--compact",action="store_true")
    args=parser.parse_args()
    run(args.output,args.compact)
