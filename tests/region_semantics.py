"""Isolate the effect of known host class errors in normal connected-region pooling."""
import argparse
from pathlib import Path

import numpy as np
import torch

from region_viewpoint import overlap, train, p


@torch.inference_mode()
def run(output):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    fit,probe,_=p.normal_populations()
    excluded={role[i][0] for role in train.normal_fit_groups(fit)[:2]
              for i in np.linspace(0,len(role)-1,8,dtype=int)}
    result=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),panels={})
    for name,frames in (("early",range(219,310,10)),("later",range(319,350,10))):
        panel=[]
        for f in frames:
            if excluded.intersection((f,f-1,f-2)):
                continue
            raw=p.read_normal_record(dict(probe)[f])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            ev,parts={},{}
            pred=model.predict(obs,evidence=ev,decomposition=parts)
            np.testing.assert_array_equal(obs.ids,raw["slots"])
            assert torch.equal(obs.logits,pred["logits"])
            point,delta=ev["point_before_region"],parts["region_delta"]
            host_class=pred["semantic"].cpu().numpy()
            allowed=raw["allowed"]
            normal=raw["normal"]
            mapped=normal & allowed.any(1)
            wrong=mapped & ~allowed[np.arange(len(mapped)),host_class]
            correct=host_class.copy()
            correct[wrong]=np.where(allowed[wrong],obs.logits.cpu().numpy()[wrong],-np.inf).argmax(1)
            shuffled=correct.copy()
            rng=np.random.default_rng(206+f)
            rows=np.flatnonzero(mapped)
            keys=np.stack((host_class[rows],np.linalg.norm(obs.xyz[rows],axis=1)//5),axis=1)
            _,groups=np.unique(keys,axis=0,return_inverse=True)
            for group in np.unique(groups):
                ix=rows[groups==group]
                shuffled[ix]=correct[rng.permutation(ix)]
            assert (shuffled!=host_class).sum()==wrong.sum()
            base=pred["score"].cpu().numpy()
            threshold=np.quantile(base[normal],.99,method="higher")
            masks=dict(normal=normal,wrong=wrong,unmapped=normal & ~mapped)
            stats={}
            for label,classes in (("host",host_class),("correct",correct),("shuffled",shuffled)):
                structure=train.region_structure(obs.xyz,classes)
                value=model.region_readout(point,train.region_features(structure,point[:,0]),delta).cpu().numpy()
                jac=overlap(parts["region_structure"][1],structure[1])
                np.testing.assert_array_equal(base[jac==1],value[jac==1])
                if label=="host":
                    np.testing.assert_array_equal(base,value)
                assert np.isfinite(value).all()
                stats[label]={k:int(((value>threshold)&m).sum()) for k,m in masks.items()}
                stats[label]["membership_changed"]=int((normal&(jac<1)).sum())
            panel.append(dict(frame=f,counts={k:int(v.sum()) for k,v in masks.items()},alarms=stats))
        result["panels"][name]=panel
    def total(rows,arm,key):
        return sum(f["alarms"][arm][key] for f in rows)
    result["advance"]=all(all(total(rows,"correct",k)<min(total(rows,"host",k),total(rows,"shuffled",k))
                          for k in ("normal","wrong")) and total(rows,"correct","unmapped")<=total(rows,"host","unmapped")
                          for rows in result["panels"].values())
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
