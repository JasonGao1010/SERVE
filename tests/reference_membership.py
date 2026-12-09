"""Predict persistent and new joint identities as separate outcomes of the same normal revisit."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, logsumexp, softmax

from revisit_identities import alternatives,collect,metrics,train,p


def channels(d,prob):
    src=d["src"]
    member=np.take_along_axis(prob,src,axis=1)
    mass=member.sum(1)
    observed=np.take_along_axis(prob,d["peer"],axis=1)
    return mass,observed/(1-mass[:,None]).clip(1.e-12)


def fit_gate(base,alt,rate,w):
    signal=np.column_stack((np.ones(len(w)),logit(base.clip(1.e-9,1-1.e-9)),
                            logit(alt.clip(1.e-9,1-1.e-9)) if alt is not None else np.zeros(len(w))))
    def loss(v):
        z=signal@v
        value=np.average(np.logaddexp(0,z)-rate*z,weights=w)+.0005*(v[1:]@v[1:])
        gradient=signal.T@(w*(expit(z)-rate))/w.sum()+.001*np.r_[0.,v[1:]]
        return value,gradient
    opt=minimize(loss,[0.,1.,0.],jac=True,method="BFGS",options=dict(gtol=1.e-7))
    assert opt.success
    return opt.x


def outside_temperature(d,outside):
    rows=np.arange(len(outside))[:,None]
    dist=d["distance"].copy()
    selected=dist[rows,d["peer"]]
    dist[rows,d["src"]]=np.inf
    w=d["weight"][:,None]*outside
    def nll(logt):
        t=np.exp(logt)
        return (w*(selected/t+logsumexp(-dist/t,axis=1)[:,None])).sum()/w.sum()
    opt=minimize_scalar(nll,bounds=(-12,12),method="bounded")
    assert opt.success and abs(opt.x)<11.99
    return float(np.exp(opt.x))


def outside_geometry(d,t):
    logits=-d["distance"]/t
    np.put_along_axis(logits,d["src"],-np.inf,axis=1)
    return softmax(logits,axis=1)


def run(checkpoint,reference,output):
    import json
    if output.exists():
        raise FileExistsError(output)
    prior=json.loads(reference.read_text())
    assert prior["checkpoint"]==p.digest(checkpoint)
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    enroll,scale,optimizer=train.normal_fit_groups(fit)
    exclude={role[i][0] for role in (enroll,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    records=dict(fit+probe)
    model,host=train.load_model(checkpoint),p.FrozenHost()
    d=collect(model,host,root/"normal-tail",1,records,set())
    assert set(d["frame"]).issubset(dict(optimizer))
    t=prior["temperature"]
    base=softmax(-d["distance"]/t,axis=1)
    bm,_=channels(d,base)
    inside=(d["peer"][:,:,None]==d["src"][:,None,:]).any(2)
    rate=inside.mean(1)
    w=d["weight"]
    tout=outside_temperature(d,~inside)
    outside=np.take_along_axis(outside_geometry(d,tout),d["peer"],axis=1)
    rng=np.random.default_rng(206)
    _,strata=np.unique(d["strata"],axis=0,return_inverse=True)
    perm=np.arange(len(w))
    for group in np.unique(strata):
        ix=rng.permutation(np.flatnonzero(strata==group))
        perm[ix]=np.roll(ix,1)
    shuffled=d["peer"][perm]
    assert prior["displaced"]==int((perm!=np.arange(len(w))).sum())
    arms=("prior","transition","shuffled")
    mass={k:np.empty(len(w)) for k in arms}
    member={k:np.empty_like(outside) for k in arms}
    block=d["frame"]//10
    for f in np.unique(block):
        sel=block==f
        subset={k:d[k][sel] for k in ("src","peer")}
        for k,v in alternatives(d,~sel,d,sel,shuffled).items():
            mass[k][sel],member[k][sel]=channels(subset,v)
    gates={k:fit_gate(bm,mass.get(k),rate,w) for k in ("geometry",*arms)}
    alphas={"geometry":0.}
    for k in arms:
        weight=w[:,None]*(~inside)
        def nll(a):
            return -np.sum(weight*np.log(((1-a)*outside+a*member[k]).clip(1.e-300)))/weight.sum()
        opt=minimize_scalar(nll,bounds=(0,1),method="bounded")
        assert opt.success
        alphas[k]=float(min((0.,opt.x,1.),key=nll))
    out=dict(parent=p.digest(checkpoint),fit=len(w),outside=int((~inside).sum()),outside_temperature=tout,
             gates={k:v.tolist() for k,v in gates.items()},outside_weight=alphas,panels={})
    for key in prior["panels"]:
        held=collect(model,host,root/key,2,records,exclude)
        b=softmax(-held["distance"]/t,axis=1)
        original=metrics(b,held)
        np.testing.assert_allclose(original["loss"],prior["panels"][key]["geometry"]["loss"],atol=1.e-12,rtol=0)
        m,_=channels(held,b)
        g=outside_geometry(held,tout)
        ids=held["src"]
        fixed=softmax(-np.take_along_axis(held["distance"],ids,axis=1)/prior["local_t"],axis=1)
        panel={"original":original}
        for k,alt in dict(geometry=None,**alternatives(d,slice(None),held,slice(None),shuffled)).items():
            c=gates[k]
            log_odds=c[0]+c[1]*logit(m.clip(1.e-9,1-1.e-9))
            pred=g.copy()
            if alt is not None:
                total,_=channels(held,alt)
                log_odds+=c[2]*logit(total.clip(1.e-9,1-1.e-9))
                pred=(1-alphas[k])*pred+alphas[k]*alt/(1-total[:,None]).clip(1.e-12)
            gate=expit(log_odds)
            pred*=1-gate[:,None]
            np.put_along_axis(pred,ids,fixed*gate[:,None],axis=1)
            np.testing.assert_allclose(pred.sum(1),1.,atol=1.e-10,rtol=0)
            panel[k]=metrics(pred,held)
        out["panels"][key]=panel
    out["advance"]=all(all(panel["transition"]["loss"]<control["loss"] and panel["transition"]["hits"]>=control["hits"]
                           for control in [panel[k] for k in ("original","geometry","prior","shuffled")]+[prior["panels"][key]["transition"]])
                       for key,panel in out["panels"].items())
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","reference","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.checkpoint,args.reference,args.output)
