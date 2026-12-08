"""Measure cross-modal predictive gains for real normal revisits at matched exposure."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def samples(model,host,records,folder,split):
    data = train.registered_panel(folder,split,records)
    n = len(data["frame"])
    x = np.empty((n,112),np.float64)
    predicted = np.empty(n,np.int64)
    for mask,enc,rows in train.registered_encodings(model,host,data,records):
        a,g = [F.normalize(enc[k][rows],dim=1) for k in ("appearance","geometry")]
        assert a.shape[1]==48 and g.shape[1]==64
        x[mask] = torch.cat((a,g),dim=1).cpu().numpy()
        predicted[mask] = enc["semantic"][rows].argmin(1).cpu().numpy()
    with np.load(folder/"cohort.npz") as archive:
        select = (archive["split"]==split)&archive["ordinary"]&archive["peer_valid"]
        source_label = archive["label"][select]
        for frame in np.unique(data["frame"]):
            mask = data["frame"]==frame
            raw = p.read_normal_record(records[frame])
            y = raw["allowed"][np.searchsorted(raw["slots"],data["slot"][mask])]
            assert np.array_equal(np.where(y.any(1),y.argmax(1),-1),source_label[mask])
    data.update(x=x,wrong=(source_label>=0)&(source_label!=predicted))
    return data


def inputs(data,mode):
    x=data["x"].copy()
    if mode=="appearance":
        x[:,48:]=0.
    elif mode=="geometry":
        x[:,:48]=0.
    return x


@torch.inference_mode()
def evaluate(head,data,scale,mode):
    mu,logvar,_,logits=head(torch.as_tensor(inputs(data,mode),dtype=torch.float32))
    v=data["peer_measured"]/scale
    label=data["peer_label"]
    error=np.square(v-mu.numpy()).mean(1)
    physical=.5*(error*np.exp(-logvar.numpy())+logvar.numpy()+np.log(2*np.pi))
    nll=-logits.log_softmax(1).numpy()[np.arange(len(label)),label.clip(0)]
    incorrect=logits.argmax(1).numpy()!=label
    out={}
    for f in np.unique(data["frame"]):
        rows=data["frame"]==f
        stats={}
        for name,subset in (("all",rows),("host_wrong",rows&data["wrong"])):
            mapped=subset&(label>=0)
            w=data["ordinary_weight"]
            stats[name]=dict(count=int(subset.sum()),mapped=int(mapped.sum()),
                physical=float(np.average(physical[subset],weights=w[subset])) if subset.any() else None,
                mse=float(np.average(error[subset],weights=w[subset])) if subset.any() else None,
                semantic=float(np.average(nll[mapped],weights=w[mapped])) if mapped.any() else None,
                class_error=float(np.average(incorrect[mapped],weights=w[mapped])) if mapped.any() else None)
        out[int(f)]=stats
    return out


def run(checkpoint,output):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    model,host=train.load_model(checkpoint),p.FrozenHost()
    data=samples(model,host,records,root/"normal-tail",1)
    assert set(data["frame"]).issubset(dict(train.normal_fit_groups(fit)[2]))
    held={k:samples(model,host,records,root/k,2) for k in ("normal-tail","normal-tail-later")}
    for h in held.values():
        assert set(h["frame"]).issubset(dict(probe)) and max(data["frame"])<min(h["frame"])-2
    scale=model.shortlist.verifier.compatibility.scale.cpu().numpy().astype(float)
    w=data["ordinary_weight"].astype(float)
    for f in np.unique(data["frame"]):
        sel=data["frame"]==f
        w[sel]/=w[sel].sum()
    w/=w.sum()
    result=dict(checkpoint=p.digest(checkpoint),fit_pairs=len(w),runs={})
    for seed in (206,207):
        for mode in ("appearance","geometry","both"):
            head,history,_,report=train.fit_outcomes(inputs(data,mode),data["peer_measured"]/scale,
                                                data["peer_label"],w,model.classes,seed)
            result["runs"][f"{seed}_{mode}"]=dict(seconds=report["seconds"],history=history,
                panels={k:evaluate(head,h,scale,mode) for k,h in held.items()})
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.checkpoint,args.output)
