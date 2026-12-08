"""Dimensionless lower-density mass under a conditional common-scale Laplace mixture."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr
import torch

from ray_support import p,panel,RayDensity


def log_mass(log_w,mu,b,target):
    """Integrate where the conditional density is at most the query density, including both outer tails."""
    order=np.argsort(mu,axis=1,kind="stable")
    mu=np.take_along_axis(mu,order,axis=1).astype(float)
    log_w=np.take_along_axis(log_w,order,axis=1).astype(float)
    log_w-=logsumexp(log_w,axis=1,keepdims=True)
    b=np.asarray(b,dtype=float).reshape(-1,1)
    if not (b>0).all():
        raise ValueError("Laplace scale must be positive")
    gap=np.diff(mu,axis=1)/b
    log_d=logsumexp(log_w-np.abs(target[:,None]-mu)/b,axis=1)
    left,right=log_w.copy(),log_w.copy()
    for i in range(1,mu.shape[1]):
        left[:,i]=np.logaddexp(left[:,i],left[:,i-1]-gap[:,i-1])
        right[:,-i-1]=np.logaddexp(right[:,-i-1],right[:,-i]-gap[:,-i])
    tail=np.logaddexp(np.minimum(log_d,right[:,0]),np.minimum(log_d,left[:,-1]))-np.log(2.)
    for i,h in enumerate(gap.T):
        a,c=left[:,i],right[:,i+1]
        # For z=(u-mu_i)/b in [0,h], the scaled density is exp(a-z)+exp(c+z-h).
        log_ratio=np.log(4.)+a+c-h-2*log_d
        root=np.sqrt(-np.expm1(np.minimum(log_ratio,0.)))
        log_sum=log_d+np.log1p(root)
        lo=np.maximum(0.,np.log(2.)+a-log_sum)
        hi=np.minimum(h,h+log_sum-np.log(2.)-c)
        ok=(log_ratio<=0)&(hi>lo)
        if ok.any():
            width=hi[ok]-lo[ok]
            integral=(np.logaddexp(a[ok]-lo[ok],c[ok]+hi[ok]-h[ok])-np.log(2.)
                      +np.log(-np.expm1(-width)))
            tail[ok]=np.logaddexp(tail[ok],integral)
    return np.minimum(tail,0.)


def check():
    from scipy.optimize import brentq,minimize_scalar
    rng=np.random.default_rng(42)
    for mu in (np.array([-.4]),np.array([-3.,-.1,-.1,2.]),np.array([-48.,.4,86.])):
        w=rng.dirichlet(np.ones(len(mu)))
        b=.7
        t=np.r_[mu,np.linspace(mu[0]-3,mu[-1]+3,35)]
        logw=np.log(w)[None,:].repeat(len(t),axis=0)
        got=log_mass(logw,np.tile(mu,(len(t),1)),np.full(len(t),b),t)
        def density(x):
            return (w*np.exp(-abs(x-mu)/b)).sum()/(2*b)
        def cdf(x):
            z=(x-mu)/b
            return w@(.5+.5*np.sign(z)*(-np.expm1(-abs(z))))
        for q,pred in zip(t,got):
            threshold=density(q)
            total=min(density(mu[0]),threshold)*b+min(density(mu[-1]),threshold)*b
            for l,r in zip(mu[:-1],mu[1:]):
                if l==r:
                    continue
                m=min((l,r,minimize_scalar(density,bounds=(l,r),method="bounded").x),key=density)
                if density(m)>=threshold:
                    continue
                g=lambda v:density(v)-threshold
                a=l if g(l)<=0 else brentq(g,l,m)
                z=r if g(r)<=0 else brentq(g,m,r)
                total+=cdf(z)-cdf(a)
            np.testing.assert_allclose(np.exp(pred),total,atol=2.e-8,rtol=1.e-7)


@torch.inference_mode()
def evidence(head,values):
    pieces=[]
    for rows in torch.arange(len(values[0])).split(4096):
        x,r,y=(v[rows] for v in values)
        lw,mu,b=head.parameters_for(x,r,True)
        mass=log_mass(lw.numpy(),mu.numpy(),b.numpy(),y.numpy())
        nll,cdf=head(x,r,y,True)
        pieces.append(np.column_stack((-mass,nll.numpy(),cdf.numpy())))
    return np.concatenate(pieces)


def run(fitdir,output):
    if output.exists():
        raise FileExistsError(output)
    check()
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    cutoff=json.loads((fitdir/"probe.json").read_text())["spread_cutoff"]
    result={}
    for folder in ("normal-tail","normal-tail-later"):
        source,peer,d=panel(root/folder,2,records)
        spread=np.ptp(source[1].numpy(),axis=1)>cutoff
        result[folder]={}
        for seed in (206,207):
            state=torch.load(fitdir/f"mixture-{seed}.pt",weights_only=True,map_location="cpu")
            head=RayDensity(state["center"],state["scale"])
            head.load_state_dict(state)
            src=evidence(head,source)
            other=evidence(head,peer)
            frames={}
            for f in np.unique(d["frame"]):
                take=d["frame"]==f
                paired=take[d["peer_valid"]]
                both=take&d["peer_valid"]
                calibration={}
                for k,mask in dict(all=take,wide=take&spread,narrow=take&~spread).items():
                    prob=np.exp(-src[mask,0])
                    calibration[k]=dict(n=len(prob),outside=[float((prob<=v).mean()) for v in (.1,.05,.01)])
                a,b=src[both,0],other[paired,0]
                groups=2*np.floor(np.exp(source[2].numpy()[both])/5).astype(int)+spread[both]
                null=[]
                for repeat in range(16):
                    rng=np.random.default_rng([seed,int(f),repeat,82])
                    perm=b.copy()
                    for g in np.unique(groups):
                        ix=np.flatnonzero(groups==g)
                        perm[ix]=rng.permutation(b[ix])
                    null.append(spearmanr(a,perm).statistic)
                frames[int(f)]=dict(calibration=calibration,rho=float(spearmanr(a,b).statistic),
                                    shuffled=float(np.mean(null)))
            result[folder][seed]=frames
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitdir",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    run(a.fitdir,a.output)
