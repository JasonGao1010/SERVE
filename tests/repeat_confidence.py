"""Fit the reproducible component of host class margins using real patch revisits."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def collect(folder,split,records,host):
    with np.load(folder/"cohort.npz") as data:
        take=(data["split"]==split)&data["ordinary"]&data["peer_valid"]
        frame,slot,other,third,prob=[data[k][take] for k in ("frame","slot","peer_slot","third_slot","host_prob")]
    parts=[]
    for f in np.unique(frame):
        rows=frame==f
        columns=[]
        for offset,slots in enumerate((slot,other,third)):
            raw=p.read_normal_record(records[int(f)-offset])
            obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
            ix=np.searchsorted(obs.ids,slots[rows])
            if not np.array_equal(obs.ids[ix],slots[rows]) or not raw["normal"][ix].all():
                raise ValueError("Expected aligned real normal patch observations")
            logits=obs.logits[ix].double()
            native=p.semantic_ambiguity(-logits)
            if offset==0:
                torch.testing.assert_close(logits.float().softmax(1).cpu(),torch.from_numpy(prob[rows]))
                margins=logits-0.1*torch.logsumexp(10*logits,1,keepdim=True)
                torch.testing.assert_close(margins.mean(1),native,rtol=0,atol=1e-12)
                columns.append(margins.cpu().numpy())
            else:
                columns.append(native.cpu().numpy())
        parts.append((int(f),*columns))
    return parts


def fit(groups):
    x=np.concatenate([g[1] for g in groups])
    y=np.concatenate([g[2] for g in groups])
    mass=np.concatenate([np.full(len(g[2]),1/(len(groups)*len(g[2]))) for g in groups])
    # Quadratic loss with simplex weights keeps a common logit shift unobservable.
    gram=x.T@(mass[:,None]*x)
    cross=x.T@(mass*y)
    uniform=np.full(x.shape[1],1/x.shape[1])
    result=minimize(lambda w: .5*w@gram@w-w@cross,uniform,jac=lambda w:gram@w-cross,
                    method="SLSQP",bounds=[(0,1)]*len(uniform),
                    constraints=[dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                    options=dict(ftol=1e-12,maxiter=500))
    if not result.success or abs(result.x.sum()-1)>1e-9:
        raise ValueError(result.message)
    a=np.column_stack((np.ones(len(x)),x.mean(1)))
    affine=np.linalg.solve(a.T@(a*mass[:,None]),a.T@(mass*y))
    return result.x,affine,int(result.nit)


def assess(groups,w,affine):
    rows=[]
    for frame,x,peer,third in groups:
        base=x.mean(1)
        tail=base>=np.quantile(base,.90)
        row=dict(frame=frame,count=len(base),upper=int(tail.sum()))
        for name,pred in (("native",base),("affine",affine[0]+affine[1]*base),("weighted",x@w)):
            row[name]={}
            for view,target in (("peer",peer),("third",third)):
                err=(pred-target)**2
                row[name][view]=dict(mse=float(err.mean()),upper_mse=float(err[tail].mean()))
        rows.append(row)
    return rows


def run(root,output):
    p.configure_runtime()
    started=time.perf_counter()
    fit_frames,probe,_=p.normal_populations()
    records=dict(fit_frames+probe)
    host=p.FrozenHost()
    training=collect(root/"normal-tail",1,records,host)
    w,affine,steps=fit(training)
    panels={}
    used={f-off for f,*_ in training for off in (0,1,2)}
    for name in ("normal-tail","normal-tail-later"):
        held=collect(root/name,2,records,host)
        frames={f-off for f,*_ in held for off in (0,1,2)}
        if used.intersection(frames):
            raise ValueError("A source or revisit frame crossed outcome panels")
        used.update(frames)
        panels[name]=assess(held,w,affine)
    p.write_json(output,dict(weights=w.tolist(),affine=affine.tolist(),iterations=steps,
                 fit_frames=[g[0] for g in training],fit_pairs=sum(len(g[2]) for g in training),
                 panels=panels,seconds=time.perf_counter()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run(args.root,args.output)
