"""Distinguish retrieval-order changes from curvature under the same empirical repeat law."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from appearance_revisit import collect, peer_order, train, p
from conditional_shortlist import conditional_peers


def empirical(source_dist, peer_dist):
    # Dimensions are query, plausible independent repeat, and enrolled identity.
    square = (source_dist[:,None] + peer_dist)*.5
    expected = square.mean(1)
    fixed = np.argsort(expected,axis=1,kind="stable")[:,3]
    chosen = np.argsort(square,axis=2,kind="stable")[:,:,3]
    realized = np.sqrt(np.take_along_axis(square,chosen[:,:,None],axis=2)[:,:,0])
    at_fixed = np.sqrt(np.take_along_axis(square,fixed[:,None,None],axis=2)[:,:,0])
    cost_first = np.sqrt(np.take_along_axis(expected,fixed[:,None],axis=1)[:,0])
    np.testing.assert_allclose(cost_first**2,(at_fixed**2).mean(1),rtol=1.e-12)
    return dict(cost_first=cost_first, fixed=at_fixed.mean(1), mean=realized.mean(1),
                median=np.median(realized,axis=1)), (chosen!=fixed[:,None]).mean()


def run(output):
    if output.exists():
        raise FileExistsError(output)
    root=p.ROOT/"assets/runs"
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    enroll,scale,optimizer=train.normal_fit_groups(fit)
    excluded={role[i][0] for role in (enroll,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    model,host=train.load_model(train.DEFAULT_CHECKPOINT),p.FrozenHost()
    bank=model.appearance_memory.bank.cpu().detach().numpy()
    data=collect(model,host,root/"normal-tail",1,records,set())
    assert set(data["frame"]).issubset(dict(optimizer))
    shuffle=peer_order(data,True)
    peer_dist=cdist(data["v"],bank,"sqeuclidean")
    out=dict(parent=p.digest(train.DEFAULT_CHECKPOINT),fit=len(shuffle),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        held=collect(model,host,root/folder,2,records,excluded)
        match=conditional_peers(data["u"],held["u"],data["frame"])
        assert np.all(np.diff(np.sort(data["frame"][match],axis=1),axis=1)>0)
        frames=[]
        for f in np.unique(held["frame"]):
            rows=held["frame"]==f
            u=cdist(held["u"][rows],bank,"sqeuclidean")
            def fourth(square):
                return np.sqrt(np.partition(square,3,axis=1)[:,3])
            actual=fourth((u+cdist(held["v"][rows],bank,"sqeuclidean"))*.5)
            upper=actual>=np.quantile(actual,.95)
            real,changed=empirical(u,peer_dist[match[rows]])
            fake,_=empirical(u,peer_dist[shuffle[match[rows]]])
            parent=fourth((u+cdist(held["alternate"][rows],bank,"sqeuclidean"))*.5+held["extra"][rows,None])
            values=dict(**real,source=fourth(u),parent=parent,shuffled_mean=fake["mean"],shuffled_median=fake["median"])
            frames.append(dict(frame=int(f),n=int(rows.sum()),changed=float(changed),
                          scores={k:[float(np.abs(v-actual).mean()),float(np.abs(v[upper]-actual[upper]).mean())]
                                  for k,v in values.items()}))
        out["panels"][folder]=dict(frames=frames,changed=float(np.mean([v["changed"] for v in frames])),
                                   scores={k:np.mean([v["scores"][k] for v in frames],axis=0).tolist() for k in values})
    out["advance"]={k:all(all(panel["scores"][k][i]<min(panel["scores"][n][i] for n in
                          ("cost_first","fixed","source","parent","shuffled_"+k)) for i in (0,1))
                          for panel in out["panels"].values()) for k in ("mean","median")}
    p.write_json(output,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
