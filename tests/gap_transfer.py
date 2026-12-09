"""Evaluate peer agreement on actual deployed IDs and on identical query/identity pairs."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from joint_contributions import train,p


@torch.inference_mode()
def run(parent_path,model_path,output):
    if output.exists():
        raise FileExistsError(output)
    models=[train.load_model(a) for a in (parent_path,model_path)]
    profile=models[0].shortlist.verifier.compatibility
    for name in ("profiles","scale"):
        assert torch.equal(getattr(profile,name),getattr(models[1].shortlist.verifier.compatibility,name))
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    excl={role[i][0] for role in train.normal_fit_groups(fit)[:2] for i in np.linspace(0,len(role)-1,8,dtype=int)}
    host=p.FrozenHost()
    root=p.ROOT/"assets/runs"
    result=dict(parent=p.digest(parent_path),candidate=p.digest(model_path),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        d=train.registered_panel(root/folder,2,records)
        panel=[]
        for f in np.unique(d["frame"]):
            if excl.intersection((f,f-1,f-2)):
                continue
            raw=p.read_normal_record(records[f])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            take=d["frame"]==f
            rows=np.searchsorted(obs.ids,d["slot"][take])
            np.testing.assert_array_equal(obs.ids[rows],d["slot"][take])
            inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
            peer=torch.as_tensor(d["peer_measured"][take],device=obs.logits.device)
            values=[]
            for m in models:
                e={}
                pred=m.predict_measurements(obs,inputs,evidence=e)
                np.testing.assert_array_equal(pred["slots"],obs.ids)
                assert torch.equal(pred["logits"],obs.logits)
                ids=e["reference_ids"][rows]
                logits=m.shortlist.verifier.relation.logits(e["compatibility"]["surprise"][rows])
                y=profile.agreement(peer,ids).cpu().double().numpy()
                z=logits.cpu().double().numpy()
                score=pred["score"].cpu().numpy()[raw["normal"]]
                assert np.isfinite(score).all()
                values.append((ids.cpu().numpy(),y,np.logaddexp(0,z)-z*y,(expit(z)-y)**2,score))
            a,b=values
            same=(a[0][:,:,None]==b[0][:,None,:])
            ix,ia,ib=np.nonzero(same)
            np.testing.assert_array_equal(a[1][ix,ia],b[1][ix,ib])
            weight=d["ordinary_weight"][take]
            cut=np.quantile(a[4],.99,method="higher")
            report=dict(frame=int(f),pairs=len(rows),common=len(ix),normal=len(a[4]),
                        alarms_gained=int(((a[4]<=cut)&(b[4]>cut)).sum()),alarms_lost=int(((a[4]>cut)&(b[4]<=cut)).sum()))
            for n,v,rank in (("parent",a,ia),("candidate",b,ib)):
                report[n]=dict(actual=float(np.average(v[2].mean(1),weights=weight)),
                               common=float(np.average(v[2][ix,rank],weights=weight[ix])),
                               brier=float(np.average(v[3][ix,rank],weights=weight[ix])))
            panel.append(report)
        result["panels"][folder]=dict(frames=panel,**{k:{m:float(np.mean([f[k][m] for f in panel]))
                                                    for m in ("actual","common","brier")} for k in ("parent","candidate")})
    result["advance"]=all(all(s["candidate"][k]<s["parent"][k] for k in ("actual","common","brier"))
                          for s in result["panels"].values())
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","candidate","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.parent,args.candidate,args.output)
