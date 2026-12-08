"""Estimate conditional log-range density from neighboring directions without the query range."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p, angular_observations as rays, RayDensity


def panel(folder,split,records):
    with np.load(folder/"cohort.npz") as a:
        mask=a["ordinary"]&(a["split"]==split)
        data={k:a[k][mask] for k in ("frame","slot","peer_slot","peer_valid")}
    source=[];peers=[]
    for f in np.unique(data["frame"]):
        take=data["frame"]==f
        for side,slots in enumerate((data["slot"][take],data["peer_slot"][take&data["peer_valid"]])):
            if side and split==1:
                continue
            raw=p.read_normal_record(records[f-side])
            rows=np.searchsorted(raw["slots"],slots)
            np.testing.assert_array_equal(raw["slots"][rows],slots)
            assert raw["normal"][rows].all()
            values=rays(raw["xyzi"][:,:3],rows)
            if not side:
                eligible=np.flatnonzero(raw["normal"])
                draw=np.random.default_rng([206,int(f),4191]).choice(eligible,1024,replace=False)
                np.testing.assert_array_equal(np.sort(draw),rows)
                if len(source)==0:
                    # Change only query distances on one real ray to test that the *design* excludes them.
                    # The altered range never enters any fitted or reported scientific sample.
                    xyz=raw["xyzi"][:,:3].astype(float)
                    probe=rows[:1]
                    xyz[probe]*=1.2
                    alt=rays(xyz,probe)
                    np.testing.assert_allclose(alt[0],values[0][:1],atol=1.e-7,rtol=1.e-6)
                    np.testing.assert_array_equal(alt[1],values[1][:1])
            (peers if side else source).append(values)
    def tensors(items):
        return tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*items))
    return tensors(source),tensors(peers),data


@torch.no_grad()
def evaluate(head,values,mixture):
    return [torch.cat(v).numpy() for v in zip(*(head(*(x[rows] for x in values),mixture)
            for rows in torch.arange(len(values[0])).split(4096)))]


def run(folder,steps,reference=None):
    if folder.exists():
        raise FileExistsError(folder)
    root=p.ROOT/"assets/runs"
    records=dict(sum((list(v) for v in p.normal_populations()[:2]),[]))
    start=time.perf_counter()
    fit,_,meta=panel(root/"normal-tail",1,records)
    held={name:panel(root/name,2,records) for name in ("normal-tail","normal-tail-later")}
    x,r,_=fit
    cutoff=float(torch.quantile(r.max(1).values-r.min(1).values,.8))
    result=dict(fit=len(x),steps=steps,frames=np.unique(meta["frame"]).tolist(),spread_cutoff=cutoff,
                preparation_seconds=time.perf_counter()-start,seeds={})
    folder.mkdir()
    for seed in (206,207):
        result["seeds"][seed]={}
        for mixture in (False,True):
            name="mixture" if mixture else "single"
            if reference:
                expected=torch.load(reference/f"{name}-{seed}.pt",map_location="cpu",weights_only=True)
                prefix,_,_=train.fit_ray_density(fit,seed,768,mixture=mixture)
                for k,v in prefix.state_dict().items():
                    torch.testing.assert_close(v,expected[k],atol=0,rtol=0)
            head,losses,_=train.fit_ray_density(fit,seed,steps,mixture=mixture)
            result.setdefault("training_nll",{}).setdefault(seed,{})[name]=[
                float(np.mean(losses[i:i+256])) for i in range(0,len(losses),256)]
            torch.save(head.state_dict(),folder/f"{name}-{seed}.pt")
            reports={}
            for key,(values,peers,d) in held.items():
                score,cdf=evaluate(head,values,mixture)
                peer_score,_=evaluate(head,peers,mixture)
                valid=d["peer_valid"]
                spread=np.ptp(values[1].numpy(),axis=1)
                frames={}
                for f in np.unique(d["frame"]):
                    take=d["frame"]==f
                    paired=take[valid]
                    source=score[take&valid]
                    peer=peer_score[paired]
                    local_range=values[2].numpy()[take&valid]
                    group=2*np.floor(np.exp(local_range)/5).astype(int)+(spread[take&valid]>cutoff)
                    null=[]
                    for draw in range(16):
                        shuffled=peer.copy()
                        gen=np.random.default_rng([seed,int(f),draw,82])
                        for g in np.unique(group):
                            ix=np.flatnonzero(group==g)
                            shuffled[ix]=gen.permutation(peer[ix])
                        null.append(spearmanr(source,shuffled).statistic)
                    high=take&(spread>cutoff)
                    frames[int(f)]=dict(n=int(take.sum()),high=int(high.sum()),paired=len(peer),
                        nll=float(score[take].mean()),high_nll=float(score[high].mean()),
                        outside90=float(((cdf[take]<.05)|(cdf[take]>.95)).mean()),
                        rho=float(spearmanr(source,peer).statistic),shuffled=float(np.mean(null)))
                reports[key]=frames
            result["seeds"][seed][name]=reports
    result["seconds"]=time.perf_counter()-start
    p.write_json(folder/"probe.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--steps",type=int,default=768)
    parser.add_argument("--reference",type=Path)
    args=parser.parse_args()
    run(args.folder,args.steps,args.reference)
