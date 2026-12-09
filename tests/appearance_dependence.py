"""Test joint normal support of frozen semantic ambiguity and template distance."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from appearance_support import collect_appearance_coordinates, train, p


def upper_mass(z, rho):
    # Integrate the bivariate normal density with respect to its correlation
    # from independence (Plackett identity), at the two marginal thresholds.
    x,y=z.T
    value=ndtr(-x)*ndtr(-y)
    nodes,weights=np.polynomial.legendre.leggauss(48)
    for t,w in zip(.5*rho*(nodes+1),.5*rho*weights):
        den=1-t*t
        value+=w*np.exp(-(x*x+y*y-2*t*x*y)/(2*den))/(2*np.pi*np.sqrt(den))
    if not np.all((value>0)&(value<=1+1.e-14)):
        raise ValueError("Joint survival outside its numerical domain")
    return value


class EmpiricalDependence:
    """Piecewise-uniform joint normal ranks with an area-weighted one-observation prior."""

    def __init__(self, probability):
        lower=2.**(-np.arange(7,0,-1,dtype=float))
        self.edges=np.unique(np.r_[0.,lower,1-lower,1.])
        self.width=np.diff(self.edges)
        area=np.outer(self.width,self.width)
        counts=np.histogram2d(*probability.T,bins=(self.edges,self.edges))[0]+area
        self.mass=counts/counts.sum()

    def evaluate(self, probability, independent=False):
        mass=self.mass
        if independent:
            mass=np.outer(mass.sum(1),mass.sum(0))
        # At each corner the cumulative table sums the complete upper rectangular region.
        cumulative=np.pad(mass[::-1,::-1].cumsum(0).cumsum(1)[::-1,::-1],((0,1),(0,1)))
        ix=(np.searchsorted(self.edges,probability,side="right")-1).clip(0,len(self.width)-1)
        fraction=(probability-self.edges[ix])/self.width[ix]
        a,b=ix.T
        x,y=fraction.T
        value=((1-x)*(1-y)*cumulative[a,b]+x*(1-y)*cumulative[a+1,b]
               +(1-x)*y*cumulative[a,b+1]+x*y*cumulative[a+1,b+1])
        return value,np.log(mass[a,b]/(self.width[a]*self.width[b]))


def run(output,table=False):
    if output.exists():
        raise FileExistsError(output)
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    fit,probe,_=p.normal_populations()
    _,scale,optimizer=train.normal_fit_groups(fit)
    groups=dict(fit=[(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)],
                scale=[scale[i] for i in np.linspace(0,len(scale)-1,8,dtype=int)],
                early=[(f,r) for f,r in probe if f in (219,249,279,309)],
                later=[(f,r) for f,r in probe if f in (319,329,339,349)])
    data={k:collect_appearance_coordinates(model,host,v,ambiguity=True) for k,v in groups.items()}
    def observations(d):
        radius=np.sqrt(d["radius"]**2+d["extra"])
        affine=model.view_affine.detach().cpu().numpy()
        return np.column_stack((d["ambiguity"],radius*affine[0]+affine[1]))
    reference=np.sort(observations(data["fit"]),axis=0)
    def transform(x):
        # Average ranks for observed ties, with equal half-count tails outside the sample.
        probability=np.column_stack([(np.searchsorted(ref,a,side="left")+np.searchsorted(ref,a,side="right")+1)
                            /(2*(len(ref)+1)) for ref,a in zip(reference.T,x.T)])
        return ndtri(probability)
    rho=float(np.corrcoef(transform(observations(data["fit"])).T)[0,1])
    thresholds=np.array([.90,.95,.99])
    zt=ndtri(np.column_stack((thresholds,thresholds)))
    expected={"joint":upper_mass(zt,rho),"independent":(1-thresholds)**2}
    if table:
        empirical=EmpiricalDependence(ndtr(transform(observations(data["fit"]))))
        expected["table"]=empirical.evaluate(ndtr(zt))[0]
        expected["product_table"]=empirical.evaluate(ndtr(zt),True)[0]
    for z,pred in zip(zt,expected["joint"]):
        truth=quad(lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)*ndtr((rho*x-z[1])/np.sqrt(1-rho*rho)),z[0],np.inf)[0]
        np.testing.assert_allclose(pred,truth,rtol=1.e-9,atol=1.e-13)
    out=dict(checkpoint=p.digest(train.DEFAULT_CHECKPOINT),fit=len(reference),rho=rho,
             joint_probabilities={k:v.tolist() for k,v in expected.items()},panels={})
    for name in ("scale","early","later"):
        d=data[name]
        x=observations(d)
        z=transform(x)
        loc,width=[a.detach().cpu().numpy()[:2] for a in (model.evidence_location,model.evidence_width)]
        weight=model.appearance_log_weight.detach().exp().cpu().numpy()
        scores=dict(parent=((x-loc)/width.clip(1.e-8))@weight,
                    independent=-np.log(upper_mass(z,0.)), joint=-np.log(upper_mass(z,rho)))
        if table:
            probability=ndtr(z)
            for arm in ("table","product_table"):
                mass,_=empirical.evaluate(probability,arm=="product_table")
                scores[arm]=-np.log(mass)
            # Directly integrate the partially covered bins on a subset.
            for i in range(8):
                share=((empirical.edges[1:,None]-probability[i])/empirical.width[:,None]).clip(0,1)
                direct=share[:,0]@empirical.mass@share[:,1]
                np.testing.assert_allclose(direct,np.exp(-scores["table"][i]),atol=1.e-14)
        if name=="scale":
            cuts={k:float(np.quantile(v,.99,method="higher")) for k,v in scores.items()}
            out["cutoffs"]=cuts
            continue
        masks=dict(ordinary=np.ones(len(z),bool),wrong=d["host_wrong"],unmapped=d["label"]<0)
        alarms={k:{g:int((v[mask]>cuts[k]).sum()) for g,mask in masks.items()} for k,v in scores.items()}
        errors={k:[] for k in expected}
        gains=[]
        table_gains=[]
        rates=[]
        for f in np.unique(d["frame"]):
            take=d["frame"]==f
            a,b=z[take].T
            observed=(np.minimum(a,b)[:,None]>zt[:,0]).mean(0)
            rates.append(dict(frame=int(f),joint=observed.tolist(),
                              marginals=(z[take,:,None]>zt[:,0]).mean(0).tolist()))
            if table:
                table_gains.append(float(empirical.evaluate(ndtr(z[take]))[1].mean()))
            for k,v in expected.items():
                errors[k].append(float(np.abs(observed-v).mean()))
            gains.append(float((-.5*np.log1p(-rho*rho)+(2*rho*a*b-rho*rho*(a*a+b*b))/(2*(1-rho*rho))).mean()))
        out["panels"][name]=dict(counts={k:int(m.sum()) for k,m in masks.items()},alarms=alarms,
                          outside=((x<reference[0])|(x>reference[-1])).sum(0).tolist(),
                          tail_error={k:float(np.mean(v)) for k,v in errors.items()},gain=float(np.mean(gains)))
        if table:
            out["panels"][name].update(table_gain=float(np.mean(table_gains)),rates=rates)
    out["advance"]=all(v["gain"]>0 and v["tail_error"]["joint"]<v["tail_error"]["independent"] and
        all(v["alarms"]["joint"]["unmapped"]<v["alarms"][n]["unmapped"] and
            all(v["alarms"]["joint"][g]<=v["alarms"][n][g] for g in ("ordinary","wrong"))
            for n in ("parent","independent")) for v in out["panels"].values())
    if table:
        out["table_advance"]=all(v["table_gain"]>v["gain"] and v["tail_error"]["table"]<v["tail_error"]["joint"]
            and all(v["alarms"]["table"]["unmapped"]<v["alarms"][n]["unmapped"]
                    and all(v["alarms"]["table"][g]<=v["alarms"][n][g] for g in ("ordinary","wrong"))
                    for n in ("parent","independent","joint","product_table")) for v in out["panels"].values())
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--table",action="store_true")
    args=parser.parse_args()
    run(args.output,args.table)
