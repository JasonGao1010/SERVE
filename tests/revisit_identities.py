"""Measure whether registered surfaces have predictable transitions between joint reference identities."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax
import torch

from appearance_support import train,p


@torch.inference_mode()
def collect(model,host,folder,split,records,exclude):
    data=train.registered_panel(folder,split,records)
    keep=np.array([not exclude.intersection((f,f-1,f-2)) for f in data["frame"]])
    data={k:v[keep] for k,v in data.items()}
    bank=model.joint_memory.bank.detach().cpu().numpy()
    n=len(data["frame"])
    distance=np.empty((n,len(bank)))
    ids=np.empty((2,n,4),int)
    strata=np.empty((n,3),int)
    for f in np.unique(data["frame"]):
        mask=data["frame"]==f
        for side,key in enumerate(("slot","peer_slot")):
            raw=p.read_normal_record(records[f-side])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            rows=np.searchsorted(obs.ids,data[key][mask])
            np.testing.assert_array_equal(obs.ids[rows],data[key][mask])
            _,enc=model.encode_measurements(obs,train.native_measurements(obs,np.arange(len(obs.ids))))
            q=train.reference_query(model,enc,rows).numpy()
            d=cdist(q,bank,"sqeuclidean")
            active={k:v[rows] for k,v in enc.items() if k in ("semantic","appearance","alternate_appearance",
                       "geometry","view_variance","joint_residual")}
            selected=model.retrieve(active)[3].cpu().numpy()
            np.testing.assert_array_equal(selected,np.argsort(d,axis=1,kind="stable")[:,:4])
            ids[side,mask]=selected
            if not side:
                distance[mask]=d-d.min(1,keepdims=True)
                strata[mask]=np.column_stack((np.full(len(rows),f),obs.logits[rows].argmax(1).cpu().numpy(),
                                             np.linalg.norm(obs.xyz[rows],axis=1)//5))
    weight=data["ordinary_weight"].astype(float)
    for f in np.unique(data["frame"]):
        mask=data["frame"]==f
        weight[mask]/=weight[mask].sum()
    weight*=len(weight)/weight.sum()
    return dict(distance=distance,src=ids[0],peer=ids[1],strata=strata,weight=weight,frame=data["frame"])


def tables(data,rows,target):
    n=data["distance"].shape[1]
    # Each measured pair contributes one unit of weighted mass across its sixteen associations.
    counts=np.zeros((n,n))
    np.add.at(counts,(data["src"][rows,:,None],target[rows,None,:]),data["weight"][rows,None,None]/16)
    prior=counts.sum(0)+1/n
    prior/=prior.sum()
    transition=counts+prior
    return prior,transition/transition.sum(1,keepdims=True)


def alternatives(training,train_rows,query,query_rows,shuffled):
    prior,real=tables(training,train_rows,training["peer"])
    _,fake=tables(training,train_rows,shuffled)
    ids=query["src"][query_rows]
    return dict(prior=np.broadcast_to(prior,(len(ids),len(prior))),transition=real[ids].mean(1),shuffled=fake[ids].mean(1))


def metrics(probs,data):
    loss=-np.log(np.take_along_axis(probs,data["peer"],axis=1).clip(1.e-300)).mean(1)
    choice=np.argsort(-probs,axis=1,kind="stable")[:,:4]
    hits=(choice[:,:,None]==data["peer"][:,None,:]).any(2).sum(1)
    frames=[]
    for f in np.unique(data["frame"]):
        mask=data["frame"]==f
        w=data["weight"][mask]
        frames.append(dict(f=int(f),n=int(mask.sum()),loss=float(np.average(loss[mask],weights=w)),
                           hits=float(np.average(hits[mask],weights=w))))
    return dict(frames=frames,**{k:float(np.mean([v[k] for v in frames])) for k in ("loss","hits")})


def within_scores(prob,data):
    ids=data["src"]
    observed=(ids[:,:,None]==data["peer"][:,None,:]).any(2)
    mass=(np.take_along_axis(prob,ids,axis=1))
    inside=mass.sum(1)
    rate=observed.mean(1)
    conditional=mass/inside[:,None].clip(1.e-300)
    log_inside=-np.sum(observed*np.log(conditional.clip(1.e-300)),axis=1)/4
    event=-(rate*np.log(inside.clip(1.e-300,1))+(1-rate)*np.log((1-inside).clip(1.e-300,1)))
    all_loss=-np.log(np.take_along_axis(prob,data["peer"],axis=1).clip(1.e-300)).mean(1)
    outside_loss=all_loss-event-log_inside
    assert outside_loss.min()>-1.e-8
    hit=observed[np.arange(len(ids)),conditional.argmax(1)]
    per=[]
    for f in np.unique(data["frame"]):
        sel=data["frame"]==f
        w=data["weight"][sel]
        valid=rate[sel]>0
        per.append(dict(frame=int(f),overlap=int(valid.sum()),inside_loss=float(np.average(log_inside[sel],weights=w)/
                        np.average(rate[sel],weights=w)),hit=float(np.average(hit[sel][valid],weights=w[valid])),
                        membership=float(np.average(event[sel],weights=w)),inside=float(np.average(log_inside[sel],weights=w)),
                        outside=float(np.average(outside_loss[sel],weights=w))))
    return dict(frames=per,**{k:float(np.mean([v[k] for v in per])) for k in ("inside_loss","hit","membership","inside","outside")})


def run(checkpoint,output,within=False):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    enroll,scale,optimizer=train.normal_fit_groups(fit)
    exclude={role[i][0] for role in (enroll,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    records=dict(fit+probe)
    model,host=train.load_model(checkpoint),p.FrozenHost()
    data=collect(model,host,root/"normal-tail",1,records,set())
    assert set(data["frame"]).issubset(dict(optimizer))
    distance,target,w=[data[k] for k in ("distance","peer","weight")]
    selected=np.take_along_axis(distance,target,axis=1).mean(1)
    def objective(log_t):
        t=np.exp(log_t)
        return np.average(selected/t+logsumexp(-distance/t,axis=1),weights=w)
    fit_t=minimize_scalar(objective,bounds=(-12,12),method="bounded")
    assert fit_t.success and abs(fit_t.x)<11.99
    t=np.exp(fit_t.x)
    base=np.take_along_axis(softmax(-distance/t,axis=1),target,axis=1)
    rng=np.random.default_rng(206)
    _,strata=np.unique(data["strata"],axis=0,return_inverse=True)
    perm=np.arange(len(w))
    for group in np.unique(strata):
        rows=rng.permutation(np.flatnonzero(strata==group))
        perm[rows]=np.roll(rows,1)
    shuffled=target[perm]
    block=data["frame"]//10
    held={k:np.empty_like(base) for k in ("prior","transition","shuffled")}
    local={k:np.empty_like(base) for k in held} if within else {}
    for f in np.unique(block):
        take=block==f
        for k,v in alternatives(data,~take,data,take,shuffled).items():
            if within:
                local[k][take]=np.take_along_axis(v,data["src"][take],axis=1)
            held[k][take]=np.take_along_axis(v,target[take],axis=1)
    def mix_coefficient(alt):
        def loss(a):
            return np.average(-np.log(((1-a)*base+a*alt).clip(1.e-300)).mean(1),weights=w)
        opt=minimize_scalar(loss,bounds=(0,1),method="bounded")
        assert opt.success
        return float(min((0.,opt.x,1.),key=loss))
    alpha={k:mix_coefficient(v) for k,v in held.items()}
    out=dict(checkpoint=p.digest(checkpoint),fit=len(w),displaced=int((perm!=np.arange(len(w))).sum()),
             temperature=float(t),alpha=alpha,panels={})
    if within:
        source_dist=np.take_along_axis(distance,data["src"],axis=1)
        observed=(data["src"][:,:,None]==target[:,None,:]).any(2)
        def restricted_loss(logits):
            logp=logits-logsumexp(logits,axis=1,keepdims=True)
            return -np.sum(w[:,None]*observed*logp)/np.sum(w[:,None]*observed)
        fit_local=minimize_scalar(lambda logt:restricted_loss(-source_dist/np.exp(logt)),bounds=(-12,12),method="bounded")
        assert fit_local.success and abs(fit_local.x)<11.99
        local_t=np.exp(fit_local.x)
        geo=np.take_along_axis(softmax(-distance/local_t,axis=1),data["src"],axis=1)
        coefficients={}
        for k,alt in local.items():
            def loss(a):
                return restricted_loss(np.log(((1-a)*geo+a*alt).clip(1.e-300)))
            opt=minimize_scalar(loss,bounds=(0,1),method="bounded")
            assert opt.success
            coefficients[k]=float(min((0.,opt.x,1.),key=loss))
        out.update(local_t=float(local_t),within_alpha=coefficients,fit_inside_members=int(observed.sum()),within={})
    for folder in ("normal-tail","normal-tail-later"):
        d=collect(model,host,root/folder,2,records,exclude)
        assert max(data["frame"])<min(d["frame"])-2
        prob=softmax(-d["distance"]/t,axis=1)
        s=dict(geometry=metrics(prob,d))
        alt=alternatives(data,slice(None),d,slice(None),shuffled)
        for k,v in alt.items():
            s[k]=metrics((1-alpha[k])*prob+alpha[k]*v,d)
        if within:
            global_decomp={"geometry":within_scores(prob,d)}
            local_base=softmax(-d["distance"]/local_t,axis=1)
            conditional={"geometry":within_scores(local_base,d)}
            for k,v in alt.items():
                global_decomp[k]=within_scores((1-alpha[k])*prob+alpha[k]*v,d)
                conditional[k]=within_scores((1-coefficients[k])*local_base+coefficients[k]*v,d)
            out["within"][folder]=dict(original=global_decomp,conditional=conditional)
        out["panels"][folder]=s
    out["advance"]=all(all(s["transition"]["loss"]<s[n]["loss"] and s["transition"]["hits"]>=s[n]["hits"]
                          for n in ("geometry","prior","shuffled")) for s in out["panels"].values())
    if within:
        out["advance_within"]=all(all(s["transition"]["inside_loss"]<s[n]["inside_loss"] and
                         s["transition"]["hit"]>=s[n]["hit"] for n in ("geometry","prior","shuffled"))
                         for panel in out["within"].values() for s in [panel["conditional"]])
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--within",action="store_true")
    args=parser.parse_args()
    run(args.checkpoint,args.output,args.within)
