"""Measure grouping changes caused by the two real sensor grids on a fixed normal cloud."""
import argparse
from pathlib import Path

import numpy as np

from template_enrollment import train,p
from tail import mapped,world


def peer_coordinates(source,peer):
    pose=peer["pose"]
    return (world(source)-pose[:3,3])@pose[:3,:3]


def overlap(left,right):
    # Each row denotes exactly the same observed return in the two partitions.
    key=left.astype(np.int64)*(int(right.max())+1)+right
    _,index,intersect=np.unique(key,return_inverse=True,return_counts=True)
    common=intersect[index]
    return common/(np.bincount(left)[left]+np.bincount(right)[right]-common)


def compare(source,peer,slots,other):
    rows=[]
    groups=[]
    for raw,ids in ((source,slots),(peer,other)):
        normal=raw["normal"]
        ix=np.searchsorted(raw["slots"][normal],ids)
        np.testing.assert_array_equal(raw["slots"][normal][ix],ids)
        rows.append(ix)
        xyz=raw["xyzi"][normal,:3]
        label=mapped(raw)[normal]
        groups.append(train.region_structure(xyz,label)[1])
    normal=source["normal"]
    label=mapped(source)[normal]
    moved=peer_coordinates(source,peer)[normal]
    check=moved@peer["pose"][:3,:3].T+peer["pose"][:3,3]
    np.testing.assert_allclose(check,world(source)[normal],atol=1.e-7,rtol=0)
    shifted=train.region_structure(moved,label)[1]
    jac=overlap(groups[0],shifted)[label>=0]
    agree=(label[rows[0]]>=0)&(label[rows[0]]==mapped(peer)[peer["normal"]][rows[1]])
    row,other_row=rows[0][agree],rows[1][agree]
    i,j=np.triu_indices(len(row),1)
    same=label[row[i]]==label[row[j]]
    i,j=i[same],j[same]
    a,b,c=[g[r[i]]==g[r[j]] for g,r in ((groups[0],row),(shifted,row),(groups[1],other_row))]
    xyz=source["xyzi"][normal,:3]
    dist=np.linalg.norm(xyz[row[i]]-xyz[row[j]],axis=1)
    bins=np.digitize(dist,[.6,2.,8.])
    table=[]
    for k in range(4):
        keep=bins==k
        table.append(dict(pairs=int(keep.sum()),source_same=int((keep&a).sum()),
            peer_same=int((keep&c).sum()),split=int((keep&a&~c).sum()),merge=int((keep&~a&c).sum()),
            grid_flip=int((keep&(a!=b)).sum()),recovered=int((keep&(a!=c)&(b==c)).sum()),
            broken=int((keep&(a==c)&(b!=c)).sum())))
    return dict(mapped=len(jac),changed=int((jac<1).sum()),below_nine_tenths=int((jac<.9).sum()),
                below_half=int((jac<.5).sum()),mean_jaccard=float(jac.mean()),registered=len(row),bins=table)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    fit,probe,_=p.normal_populations()
    records=dict(fit+probe)
    exposed={role[i][0] for role in train.normal_fit_groups(fit)[:2]
             for i in np.linspace(0,len(role)-1,8,dtype=int)}
    result={}
    for folder in ("normal-tail","normal-tail-later"):
        d=train.registered_panel(p.ROOT/"assets/runs"/folder,2,records)
        panel={}
        for f in np.unique(d["frame"]):
            if exposed.intersection((f,f-1,f-2)):
                continue
            take=d["frame"]==f
            panel[str(f)]=compare(p.read_normal_record(records[f]),p.read_normal_record(records[f-1]),
                                  d["slot"][take],d["peer_slot"][take])
        result[folder]=panel
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
