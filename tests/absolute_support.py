"""Check unchanged registered explanations while restoring all-bank absolute joint support."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def run(baseline,conditional,candidate,output):
    if output.exists():
        raise FileExistsError(output)
    models = [train.load_model(path) for path in (baseline,conditional,candidate)]
    state = models[2].state_dict()
    assert state.keys()-models[1].state_dict().keys()=={"outcome.unconditional_support"}
    for k,v in models[1].state_dict().items():
        assert torch.equal(state[k],v)
    host = p.FrozenHost()
    fit,probe,_ = p.normal_populations()
    _,scale,_ = train.normal_fit_groups(fit)
    frames = dict(scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                  probe=[(f,r) for f,r in probe if f in (219,249,279,309)],
                  later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    result = dict(paths=[p.digest(k) for k in (baseline,conditional,candidate)],observed=0,
                  changed_absolute=0,changed_scores=0,panels={},seconds=[0.,0.,0.])
    for name,group in frames.items():
        values,wrong,unmapped = [],[],[]
        for index,(f,record) in enumerate(group):
            raw = p.read_normal_record(record)
            obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
            inputs = train.native_measurements(obs,np.arange(len(obs.ids)))
            rows = p.normal_queries(f,raw)
            allowed = raw["allowed"][rows]
            wrong.append(allowed.any(1) & ~allowed[np.arange(len(rows)),obs.logits[rows].argmax(1).cpu().numpy()])
            unmapped.append(~allowed.any(1))
            arrays = {}
            for j in np.roll(np.arange(3),index%3):
                ev = {}
                torch.cuda.synchronize()
                start=time.perf_counter()
                pred=models[j].predict_measurements(obs,inputs,evidence=ev)
                torch.cuda.synchronize()
                result["seconds"][j]+=time.perf_counter()-start
                assert np.array_equal(obs.ids,pred["slots"]) and torch.equal(pred["logits"],obs.logits)
                arrays[j] = (ev["joint_distance"],pred["score"],ev["reference_ids"],ev["compatibility"]["surprise"])
            assert torch.equal(arrays[0][0],arrays[2][0])
            assert torch.equal(arrays[1][2],arrays[2][2]) and torch.equal(arrays[1][3],arrays[2][3])
            result["observed"] += len(obs.ids)
            result["changed_absolute"] += int((arrays[1][0]!=arrays[2][0]).sum())
            result["changed_scores"] += int((arrays[1][1]!=arrays[2][1]).sum())
            values.append(np.column_stack([arrays[j][1][rows].cpu().numpy() for j in range(3)]))
        values=np.concatenate(values)
        if name=="scale":
            threshold=np.quantile(values,.99,axis=0,method="higher")
            result["q99"]=threshold.tolist()
        else:
            alarm=values>threshold
            result["panels"][name]={k:dict(count=int(mask.sum()),alarms=alarm[mask].sum(0).tolist())
                  for k,mask in dict(all=np.ones(len(values),bool),wrong=np.concatenate(wrong),unmapped=np.concatenate(unmapped)).items()}
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","conditional","candidate","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    run(a.baseline,a.conditional,a.candidate,a.output)
