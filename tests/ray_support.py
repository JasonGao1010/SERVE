"""Estimate conditional log-range density from neighboring directions without the query range."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from train import p


def rays(xyz,rows):
    xyz=np.asarray(xyz,np.float64)
    r=np.linalg.norm(xyz,axis=1)
    if (r<=0).any():
        raise ValueError("Expected positive ranges in sensor coordinates")
    u=xyz/r[:,None]
    tree=cKDTree(u)
    k=16
    while True:
        dist,near=tree.query(u[rows],k=k,workers=1)
        valid=(dist>1.e-6)&(near!=rows[:,None])
        if valid.sum(1).min()>=8:
            break
        if k==len(xyz):
            raise ValueError("Fewer than eight distinct off-query rays")
        k=min(2*k,len(xyz))
    # Discard all coincident query directions, including other original slots on the same ray.
    indices=np.argsort(~valid,axis=1,kind="stable")[:,:8]
    near=np.take_along_axis(near,indices,axis=1)
    assert (near!=rows[:,None]).all()
    yaw=np.arctan2(u[rows,1],u[rows,0])
    east=np.column_stack((-np.sin(yaw),np.cos(yaw),np.zeros(len(yaw))))
    north=np.cross(u[rows],east)
    delta=u[near]-u[rows,None]
    ranges=np.log(r[near])
    median=np.median(ranges,axis=1,keepdims=True)
    x=np.stack(((delta*east[:,None]).sum(2),(delta*north[:,None]).sum(2),
                ranges-median,np.broadcast_to(median,ranges.shape),
                np.broadcast_to(u[rows,2,None],ranges.shape)),2)
    return x.astype(np.float32),ranges.astype(np.float32),np.log(r[rows]).astype(np.float32)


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


class RayDensity(torch.nn.Module):
    def __init__(self,center,scale):
        super().__init__()
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)
        self.edge=train.network(5,24,3)

    def parameters_for(self,x,log_range,mixture):
        weight,offset,width=self.edge((x-self.center)/self.scale).unbind(2)
        log_w=weight.log_softmax(1)
        w=log_w.exp()
        mu=log_range+.1*offset
        # One common scale per query allows distinct visible surfaces to remain separate.
        b=F.softplus((w*width).sum(1,keepdim=True)-4)+1.e-4
        if not mixture:
            mean=(w*mu).sum(1,keepdim=True)
            b=(b.square()+.5*(w*(mu-mean).square()).sum(1,keepdim=True)).sqrt()
            mu=mean
            log_w=torch.zeros_like(mean)
        return log_w,mu,b

    def forward(self,x,log_range,target,mixture):
        log_w,mu,b=self.parameters_for(x,log_range,mixture)
        z=(target[:,None]-mu)/b
        nll=-torch.logsumexp(log_w-z.abs()-(2*b).log(),1)
        cdf=.5+.5*z.sign()*(-torch.expm1(-z.abs()))
        return nll,(log_w.exp()*cdf).sum(1)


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
            torch.manual_seed(seed)
            head=RayDensity(x.mean((0,1)),x.std((0,1)).clamp_min(1.e-6))
            opt=torch.optim.Adam(head.parameters(),lr=.001)
            rng=np.random.default_rng(seed)
            name="mixture" if mixture else "single"
            if reference:
                expected=torch.load(reference/f"{name}-{seed}.pt",map_location="cpu",weights_only=True)
            losses=[]
            for step in range(steps):
                rows=rng.integers(len(x),size=256)
                nll,_=head(*(v[rows] for v in fit),mixture)
                loss=nll.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
                if reference and step+1==768:
                    for k,v in head.state_dict().items():
                        torch.testing.assert_close(v,expected[k],atol=0,rtol=0)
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
