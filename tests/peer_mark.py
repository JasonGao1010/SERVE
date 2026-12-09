"""Compare independent scalar supervision on fixed peer outcomes and each model's actual retrieval."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
import torch

from template_enrollment import train,p


def costs(model,measured,ids,allowed):
    v=model.shortlist.verifier
    g=v.compatibility
    return train.peer_mark_cost(g,v.relation.classes,measured,ids,allowed)


@torch.inference_mode()
def check(initial):
    model=train.load_model(initial,device="cpu")
    v=model.shortlist.verifier
    root=p.ROOT/"assets/runs/normal-tail"
    fit,_,_=p.normal_populations()
    d=train.registered_panel(root,1,dict(fit))
    measured=torch.from_numpy(d["peer_measured"])
    with np.load(root/"cohort.npz") as a:
        take=(a["split"]==1)&a["ordinary"]&a["peer_valid"]
        ids=torch.from_numpy(a["ids"][take].astype(np.int64))
        np.testing.assert_array_equal(a["slot"][take],d["slot"])
    allowed=torch.from_numpy(d["peer_label"][:,None]==np.arange(model.classes))
    physical=.5*np.square((measured.numpy()[:,None]-v.compatibility.profiles.numpy()[ids.numpy()])
                          /v.compatibility.scale.numpy()).mean(2,dtype=float)
    prob=(v.relation.classes.numpy()[ids.numpy()]*allowed.numpy()[:,None]).sum(2)
    prob[~allowed.numpy().any(1)]=1.
    for label,mass in ((None,1.),(allowed,prob)):
        actual=costs(model,measured,ids,label).numpy()
        expected=np.log(4.)-logsumexp(-physical+np.log(mass),axis=1)
        np.testing.assert_allclose(actual,expected,atol=2.e-6,rtol=2.e-6)
    torch.testing.assert_close(costs(model,measured,ids,allowed)[~allowed.any(1)],
                               costs(model,measured,ids,None)[~allowed.any(1)],rtol=0,atol=0)
    print("Verified observed and marginalized marks on",len(ids),"real pairs;",int((~allowed.any(1)).sum()),"unmapped")


@torch.inference_mode()
def probe(initial,physical,joint,output):
    if output.exists():
        raise FileExistsError(output)
    paths=(initial,physical,joint)
    models=[train.load_model(path) for path in paths]
    host=p.FrozenHost()
    fit,probe_records,_=p.normal_populations()
    records=dict(fit+probe_records)
    enrolled=set()
    for role in train.normal_fit_groups(fit)[:2]:
        enrolled.update(role[i][0] for i in np.linspace(0,len(role)-1,8,dtype=int))
    result=dict(checkpoints=[p.digest(path) for path in paths],panels={},advance=True)
    for folder in ("normal-tail","normal-tail-later"):
        d=train.registered_panel(p.ROOT/"assets/runs"/folder,2,records)
        frames=[]
        by_class=[{},{}]
        for f in np.unique(d["frame"]):
            if enrolled.intersection((f,f-1,f-2)):
                continue
            take=d["frame"]==f
            raw=p.read_normal_record(records[f])
            peer=p.read_normal_record(records[f-1])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            inp=train.native_measurements(obs,np.arange(len(obs.ids)))
            rows=np.searchsorted(obs.ids,d["slot"][take])
            np.testing.assert_array_equal(obs.ids[rows],d["slot"][take])
            pi=np.searchsorted(peer["slots"],d["peer_slot"][take])
            np.testing.assert_array_equal(peer["slots"][pi],d["peer_slot"][take])
            allowed=torch.as_tensor(peer["allowed"][pi],device=obs.features.device)
            y=d["peer_label"][take]
            measured=torch.as_tensor(d["peer_measured"][take],device=obs.features.device)
            host_class=obs.logits[rows].argmax(1).cpu().numpy()
            source_allowed=raw["allowed"][rows]
            source_mapped=source_allowed.any(1)
            source_correct=source_allowed[np.arange(len(rows)),host_class]
            groups={"unmapped_peer":y<0,"correct_host":(y>=0)&source_correct,
                    "wrong_host":(y>=0)&source_mapped&~source_correct,
                    "unmapped_source":(y>=0)&~source_mapped}
            assert np.array_equal(sum(v.astype(int) for v in groups.values()),np.ones(len(rows),int))
            item=dict(frame=int(f),pairs=len(rows),scores=[],groups={})
            for i,model in enumerate(models):
                ev={}
                pred=model.predict_measurements(obs,inp,evidence=ev)
                assert np.array_equal(pred["slots"],obs.ids) and torch.equal(pred["logits"],obs.logits)
                target=costs(model,measured,ev["reference_ids"][rows],allowed)
                if i==0:
                    fixed=target
                    physical_cost=costs(model,measured,ev["reference_ids"][rows],None)
                    increment=(fixed-physical_cost).cpu().numpy()
                    assert increment.min()>=-2.e-6
                    for name,mask in groups.items():
                        if mask.any():
                            item["groups"][name]=dict(n=int(mask.sum()),category_increment=float(increment[mask].mean()),mae=[])
                    continue
                error=(pred["score"][rows]-fixed).abs().cpu().numpy()
                assert np.isfinite(error).all()
                item["scores"].append([float(error.mean()),float(target.mean())])
                for name,mask in groups.items():
                    if mask.any():
                        item["groups"][name]["mae"].append(float(error[mask].mean()))
                for k in np.unique(y[y>=0]):
                    by_class[i-1].setdefault(int(k),[]).extend(error[y==k].tolist())
            frames.append(item)
        summary=np.mean([s["scores"] for s in frames],axis=0)
        macro=[float(np.mean([np.mean(v) for v in counts.values()])) for counts in by_class]
        result["panels"][folder]=dict(frames=frames,fixed_mae_and_retrieved_cost=summary.tolist(),macro_mae=macro)
        result["advance"] &= bool((summary[1]<=summary[0]).all() and summary[1,0]<summary[0,0] and macro[1]<macro[0])
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial",type=Path)
    parser.add_argument("--compare",nargs=3,type=Path,metavar=("PHYSICAL","JOINT","OUTPUT"))
    args=parser.parse_args()
    if args.compare:
        probe(args.initial,*args.compare)
    else:
        check(args.initial)
