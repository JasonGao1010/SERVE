"""Estimate stable appearance directions from real registered normal surface observations."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
import torch

from repeat_metric import matched_candidates,registered_panel,p


@torch.inference_mode()
def capture(host,folder,split,records):
    d=registered_panel(folder,split,records)
    panels=[]
    for f in np.unique(d["frame"]):
        take=d["frame"]==f
        views=[]
        for side,slots in enumerate((d["slot"][take],d["peer_slot"][take])):
            raw=p.read_normal_record(records[f-side])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            ix=np.searchsorted(obs.ids,slots)
            np.testing.assert_array_equal(obs.ids[ix],slots)
            views.append(obs.features[ix].cpu().numpy().astype(float))
            if side:
                allowed=raw["allowed"][ix]
                y=np.where(allowed.any(1),allowed.argmax(1),-1)
                np.testing.assert_array_equal(d["peer_label"][take],y)
                xyz=obs.xyz[ix]
        panels.append(dict(f=int(f),x=views[0],y=views[1],xyz=xyz,label=y,w=d["ordinary_weight"][take]))
    return panels


def fit(data):
    x=np.concatenate([r["x"] for r in data])
    y=np.concatenate([r["y"] for r in data])
    w=np.concatenate([r["w"] for r in data])
    w=w/w.sum()
    mean=(w[:,None]*(x+y)/2).sum(0)
    x,y=x-mean,y-mean
    cov=((x*w[:,None]).T@x+(y*w[:,None]).T@y)/2
    ridge=1.e-4*np.trace(cov)/len(cov)
    metric=cov+ridge*np.eye(len(cov))
    val,vec=eigh(metric)
    transforms=dict(native=(np.zeros_like(mean),np.eye(len(mean))),pca=(mean,vec[:,-48:]/np.sqrt(val[-48:])))
    by_frame=[]
    count=0
    for r in data:
        perm=np.arange(len(r["x"]))
        radius=np.floor(np.linalg.norm(r["xyz"],axis=1)/5).astype(int)
        strata=np.column_stack((r["label"],radius))
        rng=np.random.default_rng([206,r["f"],918])
        for g in np.unique(strata,axis=0):
            ix=np.flatnonzero((strata==g).all(1))
            perm[ix]=rng.permutation(ix)
        count+=int((perm!=np.arange(len(perm))).sum())
        by_frame.append(r["y"][perm]-mean)
    for name,other in dict(registered=y,shuffled=np.concatenate(by_frame)).items():
        diff=x-other
        noise=(diff*w[:,None]).T@diff/2
        _,basis=eigh(noise,metric,subset_by_index=(0,47))
        np.testing.assert_allclose(basis.T@metric@basis,np.eye(48),atol=5.e-8)
        transforms[name]=(mean,basis)
    return transforms,count,ridge


def run(out):
    if out.exists():
        raise FileExistsError(out)
    root=p.ROOT/"assets/runs"
    fit_frames,probe,_=p.normal_populations()
    records=dict(fit_frames+probe)
    host=p.FrozenHost()
    data=capture(host,root/"normal-tail",1,records)
    transforms,moved,ridge=fit(data)
    result=dict(host=p.HOST_SHA,fit_count=sum(len(v["x"]) for v in data),shuffled_slots=moved,
                ridge=float(ridge),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        held=capture(host,root/folder,2,records)
        frames={}
        for r in held:
            ix,indices=matched_candidates(r["xyz"],r["label"])
            metrics={}
            for name,(mean,basis) in transforms.items():
                a,b=[(r[k]-mean)@basis for k in ("x","y")]
                a,b=[v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-12) for v in (a,b)]
                d=((a[ix,None]-b[indices])**2).sum(2)
                less=(d<d[:,:1]).sum(1)
                ties=(d==d[:,:1]).sum(1)
                metrics[name]=[float(((less==0)/ties).mean()),float((1+less+(ties-1)/2).mean())]
            frames[r["f"]]=dict(eligible=len(ix),metrics=metrics)
        result["panels"][folder]=frames
    out.mkdir()
    np.savez(out/"projections.npz",**{k+"_basis":v[1] for k,v in transforms.items()},
             mean=transforms["registered"][0])
    p.write_json(out/"probe.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
