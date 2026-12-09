"""Measure role-wise gradients of each actual migration objective on the accepted training trajectory."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from joint_contributions import role,train,p


def group(name):
    if name=="marginal_summaries":
        return "direct_summaries"
    if name.startswith(("region_readout","extension_readout.region","point_gain","point_offset")):
        return "final_readout"
    if name.startswith(("rank_attention","range_scales")):
        return "appearance_pool"
    if name.startswith(("edge_attention","extension_readout.edge")):
        return "spatial_edges"
    return role(name)


def inspect(model,terms,loss):
    named=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
    params=[v for n,v in named]
    names=list(terms)
    derivatives=[torch.autograd.grad(t,params,retain_graph=True,allow_unused=True) for t in (*terms.values(),loss)]
    gram={}
    connected={}
    nonzero={}
    residual={}
    failed=[]
    for i,(n,v) in enumerate(named):
        key=group(n)
        mat=gram.setdefault(key,np.zeros((len(names),len(names))))
        counts=connected.setdefault(key,np.zeros(len(names),int))
        active=nonzero.setdefault(key,np.zeros(len(names),int))
        grads=[ds[i] for ds in derivatives]
        present=[g for g in grads[:-1] if g is not None]
        if not present:
            assert grads[-1] is None or grads[-1].count_nonzero()==0,n
            continue
        total=sum(present)
        error=(total-grads[-1]).detach().double()
        if not torch.allclose(total,grads[-1],rtol=1.e-4,atol=1.e-7):
            failed.append(dict(parameter=n,maximum=float(error.abs().max()),combined_norm=float(grads[-1].double().norm())))
        residual[key]=residual.get(key,0.)+float(error.square().sum())
        for j,g in enumerate(grads[:-1]):
            if g is None:
                continue
            counts[j]+=1
            g=g.reshape(-1).double()
            active[j]+=int(torch.count_nonzero(g)>0)
            for k,h in enumerate(grads[:j+1]):
                if h is not None:
                    value=float(g@h.reshape(-1).double())
                    mat[j,k]+=value
                    if k!=j:
                        mat[k,j]+=value
    all_gram=sum(gram.values())
    return dict(names=names,losses=[float(v.detach()) for v in terms.values()],
                preclip_norm=float(np.sqrt(all_gram.sum())),elementwise_failures=failed,roles={
                    k:dict(residual_norm=float(np.sqrt(residual.get(k,0.))),gram=v.tolist(),connected=connected[k].tolist(),nonzero=nonzero[k].tolist())
                    for k,v in gram.items()})


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    expected=json.loads((root/"direct-field/fit.json").read_text())
    draws={}
    def observer(model,step,terms,loss):
        if step in (0,1,4,8,16,32,47):
            draws[step]=inspect(model,terms,loss)
    p.configure_runtime()
    with tempfile.TemporaryDirectory(prefix="serve-gradient-") as tmp:
        reports={}
        for name,callback in (("control",None),("observed",observer)):
            run_dir=Path(tmp)/name
            train.fit_joint(run_dir,root/"intrinsic-migrated/initial.pt",48,206,"metric",1800,
                            direct_summaries=True,observe_metric_terms=callback)
            reports[name]=np.array(json.loads((run_dir/"fit.json").read_text())["history"])
        comparisons={}
        for name,ref in (("archive",root/"direct-field"),("control",Path(tmp)/"control")):
            first=np.array(expected["history"]) if name=="archive" else reports["control"]
            other=reports["observed"]
            np.testing.assert_array_equal(other[:,:3],first[:,:3])
            saved,actual=[torch.load(path/"model.pt",map_location="cpu",weights_only=True)["model"]
                          for path in (ref,Path(tmp)/"observed")]
            assert saved.keys()==actual.keys()
            differences={k:float((actual[k].double()-v.double()).abs().max()) for k,v in saved.items()
                         if not torch.equal(actual[k],v)}
            comparisons[name]=dict(identical_endpoint=not differences,differences=differences,
                                   max_loss_error=float(np.abs(first[:,3]-other[:,3]).max()))
    p.write_json(output,dict(checkpoint=p.digest(root/"direct-field/model.pt"),comparisons=comparisons,
                             matched_draws=len(reports["observed"]),draws=draws))



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
