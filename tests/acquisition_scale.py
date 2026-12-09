"""Test conditional scale of the accepted appearance evidence before spatial aggregation."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from template_enrollment import train,p


@torch.inference_mode()
def collect(model,host,frames,optimizer):
    chunks=[]
    for frame,record in frames:
        raw=p.read_normal_record(record)
        obs=p.adapted_observations(host,raw["xyzi"],raw["slots"])
        if optimizer:
            rng=np.random.default_rng([206,frame,4191])
            rows=np.sort(rng.choice(np.flatnonzero(raw["normal"]),1024,replace=False))
        else:
            rows=p.normal_queries(frame,raw)
        xyz=obs.xyz.astype(float)
        r=np.linalg.norm(xyz[rows],axis=1)
        seen=[]
        def capture(module,args):
            stage,value,near,_=args
            if stage==0:
                distances=np.linalg.norm(xyz[np.asarray(near)[rows]]-xyz[rows,None],axis=2)
                seen.append((value[rows].double().cpu().numpy(),distances))
        ev={}
        with model.rank_attention.register_forward_pre_hook(capture):
            pred=model.predict(obs,evidence=ev)
        assert len(seen)==1 and torch.equal(obs.logits,pred["logits"])
        np.testing.assert_array_equal(obs.ids,pred["slots"])
        base,dist=seen[0]
        scales=np.interp(r,model.range_centers.cpu().numpy(),model.range_scales.detach().cpu().numpy())
        values=torch.stack((p.semantic_ambiguity(-obs.logits[rows]),ev["appearance_radius"][rows]),1)
        y=(model.standardize(values,slice(0,2))*model.appearance_log_weight.exp()).sum(1).cpu().numpy()
        np.testing.assert_allclose(base,y/scales,atol=1.e-9,rtol=1.e-9)
        allowed=raw["allowed"][rows]
        label=obs.logits[rows].argmax(1).cpu().numpy()
        chunks.append(dict(x=np.column_stack((np.log1p(r),xyz[rows,2]/r,np.log1p(dist[:,0]),np.log1p(dist[:,-1]))),
                           y=y,scale=scales,range=r,frame=np.full(len(r),frame),
                           wrong=allowed.any(1)&~allowed[np.arange(len(r)),label],unmapped=~allowed.any(1)))
    return {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}


class ConditionalLaw(torch.nn.Module):
    def __init__(self,x,y):
        super().__init__()
        self.register_buffer("center",x.mean(0))
        self.register_buffer("scale",x.std(0).clamp_min(1.e-6))
        self.register_buffer("location",y.median())
        self.register_buffer("width",(y.quantile(.75)-y.quantile(.25)).clamp_min(1.e-6))
        self.head=torch.nn.Sequential(torch.nn.Linear(4,16),torch.nn.SiLU(),torch.nn.Linear(16,3))
        torch.nn.init.zeros_(self.head[-1].weight)
        torch.nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,y):
        loc,left,right=self.head((x-self.center)/self.scale).unbind(1)
        delta=y-(self.location+self.width*loc)
        left=self.width*(F.softplus(left)+1.e-4)
        right=self.width*(F.softplus(right)+1.e-4)
        total=left+right
        nll=total.log()+torch.where(delta<0,-delta/left,delta/right)
        # Avoid exponentiating a positive residual in the unused left-tail branch.
        left_cdf=(left/total)*(delta.clamp_max(0)/left).exp()
        excess=torch.where(delta<0,-torch.log1p(-left_cdf),(total/right).log()+delta/right)
        return nll,excess


class TailQuantiles(ConditionalLaw):
    """Two positive-ordered conditional quantiles identify the location and width of the upper tail."""

    def __init__(self,x,y):
        super().__init__(x,y)
        self.head[-1]=torch.nn.Linear(16,2)
        torch.nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():
            lo,hi=y.quantile(torch.tensor([.90,.99]))
            gap=(hi-lo)/self.width
            # Stable inverse softplus, starting at the empirical unconditional tail.
            self.head[-1].bias.copy_(torch.stack(((lo-self.location)/self.width,gap+torch.log(-torch.expm1(-gap)))))
        self.register_buffer("levels",torch.tensor([.90,.99]))

    def forward(self,x,y):
        loc,gap=self.head((x-self.center)/self.scale).unbind(1)
        lo=self.location+self.width*loc
        span=self.width*(F.softplus(gap)+1.e-4)
        residual=y[:,None]-torch.stack((lo,lo+span),1)
        pinball=torch.maximum(self.levels*residual,(self.levels-1)*residual)
        loss=(pinball/(self.width*self.levels*(1-self.levels))).mean(1)
        return loss,(y-lo)/span


def tensors(data,mode,shuffle=False):
    x=data["x"].copy()
    if mode=="inherited":
        x.fill(0)
    elif mode=="range":
        x[:,1:]=0
    elif shuffle:
        rng=np.random.default_rng(206)
        _,idx=np.unique(np.column_stack((data["frame"],data["range"]//5)),axis=0,return_inverse=True)
        for k in np.unique(idx):
            rows=np.flatnonzero(idx==k)
            x[rows,1:]=x[rng.permutation(rows),1:]
    scale=data["scale"] if mode=="inherited" else np.ones(len(x))
    return tuple(torch.as_tensor(a,dtype=torch.float32) for a in (x,data["y"]/scale,np.log(scale)))


def learned(data,mode,seed,quantiles):
    x,y,_=tensors(data,mode,mode=="shuffle")
    torch.manual_seed(seed)
    law=(TailQuantiles if quantiles else ConditionalLaw)(x,y)
    opt=torch.optim.Adam(law.parameters(),lr=.002)
    rng=np.random.default_rng(seed)
    for _ in range(2048):
        ix=rng.integers(len(y),size=256)
        nll,_=law(x[ix],y[ix])
        opt.zero_grad(set_to_none=True)
        nll.mean().backward()
        opt.step()
    return law.eval()


@torch.no_grad()
def score(law,data,mode):
    x,y,jac=tensors(data,mode)
    nll,excess=law(x,y)
    assert nll.isfinite().all() and excess.isfinite().all()
    return (nll+jac).numpy(),excess.numpy()


@torch.no_grad()
def tail_threshold(law,data,mode,cutoff):
    x,y,log_scale=tensors(data,mode)
    # The score is affine in the observed value when the acquisition context is fixed.
    _,zero=law(x,torch.zeros_like(y))
    _,one=law(x,torch.ones_like(y))
    span=(one-zero).reciprocal()
    assert torch.isfinite(span).all() and (span>0).all()
    raw_threshold=((cutoff-zero)*span*log_scale.exp()).numpy()
    residual=data["y"]-raw_threshold
    return np.maximum(.99*residual,-.01*residual)


def report(data,loss,excess,cutoff,bounds,metric):
    alarm=excess>cutoff
    groups=np.digitize(data["x"][:,-1],bounds)
    frames=[]
    for f in np.unique(data["frame"]):
        take=data["frame"]==f
        rates=[float(alarm[take&(groups==i)].mean()) for i in range(4)]
        frames.append({"frame":int(f),metric:float(loss[take].mean()),"rates":rates})
    return dict(frames=frames,**{metric:float(np.mean([x[metric] for x in frames]))},
                error=float(np.abs(np.asarray([x["rates"] for x in frames])-.01).mean()),
                alarms={k:[int(take.sum()),int(alarm[take].sum())] for k,take in
                        (("all",np.ones(len(alarm),bool)),("wrong",data["wrong"]),("unmapped",data["unmapped"]))})


def run(output,quantiles=False):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    fit,probe,_=p.normal_populations()
    enrollment,scale,optimizer=train.normal_fit_groups(fit)
    scale_frames=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)]
    exposed={role[i][0] for role in (enrollment,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    training=collect(model,host,[(i,r) for i,r in optimizer if i<210 and i%10 in (3,6)],True)
    calibration=collect(model,host,scale_frames,False)
    held={}
    for panel,frames in (("early",range(219,310,10)),("later",range(319,350,10))):
        held[panel]=collect(model,host,[(i,dict(probe)[i]) for i in frames if not exposed.intersection((i,i-1,i-2))],False)
    bounds=np.quantile(training["x"][:,-1],[.25,.5,.75])
    result=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),fit=len(training["y"]),
                calibration=len(calibration["y"]),spacing_bounds=bounds.tolist(),seeds={},advance=True)
    metric="pinball99" if quantiles else "nll"
    for seed in (206,207):
        modes={}
        for mode in ("inherited","range","acquisition","shuffle"):
            law=learned(training,mode,seed,quantiles)
            _,cal=score(law,calibration,mode)
            cut=float(np.quantile(cal,.99,method="higher"))
            modes[mode]={}
            for key,values in held.items():
                loss,excess=score(law,values,mode)
                if quantiles:
                    loss=tail_threshold(law,values,mode,cut)
                modes[mode][key]=report(values,loss,excess,cut,bounds,metric)
            modes[mode]["cutoff"]=cut
        for panel in held:
            actual=modes["acquisition"][panel]
            result["advance"] &= actual[metric]<min(modes[k][panel][metric] for k in ("inherited","range","shuffle"))
            result["advance"] &= actual["error"]<min(modes[k][panel]["error"] for k in ("inherited","range"))
        result["seeds"][seed]=modes
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--quantiles",action="store_true")
    args=parser.parse_args()
    run(args.output,args.quantiles)
