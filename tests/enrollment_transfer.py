"""Compare trained fields on the same independent normal peer slots and physical units."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
import torch

from template_enrollment import train,p


@torch.inference_mode()
def run(control,candidate,output,criterion="all"):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    models=[train.load_model(path) for path in (control,candidate)]
    scale=models[0].shortlist.verifier.compatibility.scale.cpu().numpy()
    np.testing.assert_allclose(scale,models[1].shortlist.verifier.compatibility.scale.cpu().numpy(),atol=2.e-6,rtol=0)
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    exposed=set()
    for role in train.normal_fit_groups(fit)[:2]:
        exposed.update(role[i][0] for i in np.linspace(0,len(role)-1,8,dtype=int))
    host=p.FrozenHost()
    result=dict(checkpoints=[p.digest(path) for path in (control,candidate)],panels={},criterion=criterion,advance=True)
    for folder in ("normal-tail","normal-tail-later"):
        d=train.registered_panel(root/folder,2,records)
        values=[[],[]]
        classes=[defaultdict(list),defaultdict(list)]
        coupling=[[],[]]
        used=[]
        for f in np.unique(d["frame"]):
            if exposed.intersection((f,f-1,f-2)):
                continue
            mask=d["frame"]==f
            used.append(int(f))
            raw=p.read_normal_record(records[f])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            inputs=train.native_measurements(obs,np.arange(len(obs.ids)))
            ix=np.searchsorted(obs.ids,d["slot"][mask])
            np.testing.assert_array_equal(obs.ids[ix],d["slot"][mask])
            y=d["peer_label"][mask]
            mapped=y>=0
            for i,model in enumerate(models):
                ev={}
                pred=model.predict_measurements(obs,inputs,evidence=ev)
                assert np.array_equal(pred["slots"],obs.ids) and torch.equal(pred["logits"],obs.logits)
                assert torch.isfinite(pred["score"]).all()
                ids=ev["reference_ids"][ix].cpu().numpy()
                v=model.shortlist.verifier
                means=v.compatibility.profiles.cpu().numpy()[ids]
                prior=v.relation.classes.cpu().numpy()[ids]
                prob=prior.mean(1)
                if criterion=="compact":
                    # Observe geometry only at the source; score the independent peer class.
                    # Averaging over all identity permutations yields the uniform-list prediction.
                    source_error=(((d["measured"][mask,None]-means)/scale)**2).mean(2)/2
                    weights=np.exp(-source_error-logsumexp(-source_error,axis=1,keepdims=True))
                    aligned=(weights[:,:,None]*prior).sum(1)
                    null_loss=-np.log(prob[mapped,y[mapped]])
                    actual_loss=-np.log(aligned[mapped,y[mapped]])
                    coupling[i].append(dict(frame=int(f),mapped=int(mapped.sum()),
                        uniform=float(null_loss.mean()),aligned=float(actual_loss.mean()),
                        gain=float((null_loss-actual_loss).mean())))
                err=(((d["peer_measured"][mask,None]-means)/scale)**2).mean(2)/2
                loss=-np.log(prob[mapped,y[mapped]])
                values[i].append([float((np.log(4)-logsumexp(-err,axis=1)).mean()),float(loss.mean())])
                for k in np.unique(y[mapped]):
                    classes[i][int(k)].extend(loss[y[mapped]==k].tolist())
        assert len(used)==(8 if folder=="normal-tail" else 4)
        scores=[list(np.mean(v,axis=0))+[float(np.mean([np.mean(vals) for vals in by_class.values()]))]
                for v,by_class in zip(values,classes)]
        result["panels"][folder]=dict(frames=used,physical_micro_macro=scores)
        if criterion=="compact":
            result["panels"][folder]["source_geometry_peer_class"]=coupling
        change=np.subtract(scores[1],scores[0])
        if criterion=="compact":
            passed=change[1]<0 and change[2]<0 and change[:2].sum()<0
        else:
            passed=(change<0).all()
        result["advance"]=result["advance"] and bool(passed)
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("control","candidate","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--criterion",choices=("all","compact"),default="all")
    args=parser.parse_args()
    run(args.control,args.candidate,args.output,args.criterion)
