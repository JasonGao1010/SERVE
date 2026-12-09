"""Fit spatial template mixture weights from an independent real revisit of the query."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

from appearance_support import train,p


@torch.inference_mode()
def collect(model,host,records,folder,split,exclude):
    data=train.registered_panel(folder,split,records)
    keep=np.array([not exclude.intersection((f,f-1,f-2)) for f in data["frame"]])
    data={k:v[keep] for k,v in data.items()}
    profile=model.shortlist.verifier.compatibility
    centers=profile.profiles.cpu().numpy().astype(float)
    scale=profile.scale.cpu().numpy().astype(float)
    classes=model.shortlist.verifier.relation.classes.cpu().numpy().astype(float)
    assert (classes>0).all()
    np.testing.assert_allclose(classes.sum(1),1.,rtol=1.e-6)
    results=[]
    for frame in np.unique(data["frame"]):
        mask=data["frame"]==frame
        raw,peer=[p.read_normal_record(records[frame-i]) for i in (0,1)]
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        rows=np.searchsorted(obs.ids,data["slot"][mask])
        peer_rows=np.searchsorted(peer["slots"],data["peer_slot"][mask])
        np.testing.assert_array_equal(obs.ids[rows],data["slot"][mask])
        np.testing.assert_array_equal(peer["slots"][peer_rows],data["peer_slot"][mask])
        allowed=peer["allowed"][peer_rows]
        mapped=allowed.any(1)
        pred,evidence={},{}
        pred=model.predict(obs,evidence=evidence)
        assert torch.equal(pred["logits"],obs.logits)
        np.testing.assert_array_equal(pred["slots"],obs.ids)
        near=evidence["neighbors"][rows]
        ids=torch.cat((evidence["reference_ids"][rows,None],evidence["reference_ids"][near]),1).cpu().numpy()
        pts=torch.as_tensor(raw["xyzi"],device=obs.logits.device)
        edge=model.edge_features(pts,obs.logits.softmax(1),rows,near)
        native=model.edge_attention(edge).squeeze(-1).cpu().numpy()
        shared=(ids[:,1:,:,None]==ids[:,:1,None,:]).any(-1).mean(-1)
        features=np.concatenate((edge.cpu().numpy(),shared[:,:,None]),axis=2)
        measured=data["peer_measured"][mask]
        distance=((measured[:,None,None]-centers[ids])/scale)**2
        # Common diagonal covariance is eight times the squared physical unit scales.
        physical=-.5*distance.mean(3)
        category=(classes[ids]*allowed[:,None,None]).sum(3)
        logclass=np.log(np.where(mapped[:,None,None],category,1.))
        laws=np.stack([logsumexp(z,axis=2)-np.log(4) for z in (physical,logclass,physical+logclass)],axis=1)
        host_class=pred["semantic"][rows].cpu().numpy()
        wrong=raw["allowed"][rows].any(1)&~raw["allowed"][rows,host_class]
        results.append(dict(x=features,law=laws,native=native,mapped=mapped,wrong=wrong,
                            weight=data["ordinary_weight"][mask],frame=data["frame"][mask]))
    return {k:np.concatenate([v[k] for v in results]) for k in results[0]}


def design(data,center,scale,mode):
    x=(data["x"]-center)/scale
    if mode=="geometry":
        x=x[:,:,[0,1,2,6]]
    if mode in ("constant","native"):
        x=x[:,:,:0]
    shape=x.shape[:2]
    return np.concatenate((np.ones((*shape,1)),x),axis=2)


def fit(data,center,scale,mode):
    x=design(data,center,scale,mode)
    offset=data["native"] if mode=="native" else np.zeros(x.shape[:2])
    w=data["weight"].copy().astype(float)
    for f in np.unique(data["frame"]):
        mask=data["frame"]==f
        w[mask]/=w[mask].sum()
    w/=w.sum()
    outcome=data["law"][:,2]
    def loss(v):
        logits=np.column_stack((np.zeros(len(x)),x@v+offset))
        prior=logits-logsumexp(logits,axis=1,keepdims=True)
        posterior=prior+outcome
        norm=logsumexp(posterior,axis=1)
        derivative=(np.exp(prior)-np.exp(posterior-norm[:,None]))[:,1:]
        penalty=v.copy()
        penalty[0]=0.
        return -w@norm+.0005*(penalty@penalty),np.einsum("n,ne,ned->d",w,derivative,x)+.001*penalty
    opt=minimize(loss,np.zeros(x.shape[2]),jac=True,method="BFGS",options=dict(gtol=1.e-7))
    assert opt.success,opt.message
    return opt.x


def assess(data,logits):
    logw=logits-logsumexp(logits,axis=1,keepdims=True)
    cost=-logsumexp(data["law"]+logw[:,None],axis=2)
    frames=[]
    for f in np.unique(data["frame"]):
        mask=data["frame"]==f
        summary={}
        for k,take,c in (("physical",mask,0),("semantic",mask&data["mapped"],1),("joint",mask,2),
                         ("unmapped",mask&~data["mapped"],0),("host_error",mask&data["wrong"],2)):
            summary[k]=float(np.average(cost[take,c],weights=data["weight"][take])) if take.any() else None
        frames.append(dict(frame=int(f),n=int(mask.sum()),**summary))
    return dict(frames=frames,**{k:float(np.mean([v[k] for v in frames if v[k] is not None]))
                                 for k in ("physical","semantic","joint","unmapped","host_error")})


def run(checkpoint,output):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    fit_records,probe,_=p.normal_populations()
    enroll,scale_records,optimizer=train.normal_fit_groups(fit_records)
    exclude={role[i][0] for role in (enroll,scale_records) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    records=dict(fit_records+probe)
    model,host=train.load_model(checkpoint),p.FrozenHost()
    training=collect(model,host,records,root/"normal-tail",1,set())
    assert set(training["frame"]).issubset(dict(optimizer))
    center=training["x"].mean((0,1))
    scale=training["x"].std((0,1)).clip(1.e-6)
    fits={k:fit(training,center,scale,k) for k in ("constant","native","geometry","full")}
    out=dict(parent=p.digest(checkpoint),fit=len(training["frame"]),center=center.tolist(),scale=scale.tolist(),
             coefficients={k:v.tolist() for k,v in fits.items()},panels={})
    for folder in ("normal-tail","normal-tail-later"):
        held=collect(model,host,records,root/folder,2,exclude)
        assert max(training["frame"])<min(held["frame"])-2
        base=np.zeros((len(held["frame"]),9))
        base[:,1:]=-np.inf
        scores=dict(center=assess(held,base))
        for k,v in fits.items():
            edges=design(held,center,scale,k)@v
            if k=="native":
                edges+=held["native"]
            scores[k]=assess(held,np.column_stack((np.zeros(len(edges)),edges)))
        out["panels"][folder]=scores
    out["advance"]=all(all(s["full"]["joint"]<s[n]["joint"] and
                          all(s["full"][k]<=s[n][k] for k in ("physical","semantic"))
                          for n in ("center","constant","native","geometry")) for s in out["panels"].values())
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.checkpoint,args.output)
