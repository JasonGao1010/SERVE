"""Test whether withheld native remission has a local residual that repeats across real observations."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from template_enrollment import train,p


def observations(raw, rows):
    xyzi=raw["xyzi"].astype(float)
    xyz=xyzi[:,:3]
    values=np.log1p(xyzi[:,3])
    if not np.isfinite(values).all():
        raise ValueError("Undefined remission transform")
    ranges=np.linalg.norm(xyz[rows],axis=1)
    # XYZ neighbors can condition on the measured center range; only remission is withheld.
    _,near=cKDTree(xyz).query(xyz[rows],k=9,workers=1)
    valid=near!=rows[:,None]
    near=np.take_along_axis(near,np.argsort(~valid,axis=1,kind="stable")[:,:8],axis=1)
    assert not (near==rows[:,None]).any()
    offsets=xyz[near]-xyz[rows,None]
    centered=offsets-offsets.mean(1,keepdims=True)
    eigen,vectors=np.linalg.eigh(centered.transpose(0,2,1)@centered/8)
    unit=xyz[rows]/ranges[:,None]
    incidence=np.abs((vectors[:,:,0]*unit).sum(1))
    spread=np.sqrt(np.maximum(eigen,0))
    log_r=np.log(ranges)
    acquisition=np.column_stack((log_r,log_r**2,unit[:,2],unit[:,2]**2,incidence,spread))
    neighbors=values[near]
    median=np.median(neighbors,axis=1)
    local=np.column_stack((acquisition,median,np.median(np.abs(neighbors-median[:,None]),axis=1)))
    return local,values[rows],ranges


def fit(x,y):
    mean=x.mean(0)
    scale=x.std(0).clip(1.e-8)
    weight=np.linalg.lstsq((x-mean)/scale,y-y.mean(),rcond=None)[0]
    return lambda z: y.mean()+((z-mean)/scale)@weight


def rank_vector(x):
    ranks=rankdata(x)
    ranks-=ranks.mean()
    return ranks/np.linalg.norm(ranks)


def local_control(raw,rows,source,peer,predict):
    # Match class and select real points in the same peer scan; exclude the registered point.
    xyz=raw["xyzi"][:,:3].astype(float)
    tree=cKDTree(xyz)
    candidates=tree.query_ball_point(xyz[rows],1.5)
    allowed=raw["allowed"]
    distances=[]
    for row,neighbors in zip(rows,candidates):
        ix=np.asarray(neighbors)
        ix=ix[raw["normal"][ix] & (allowed[ix]==allowed[row]).all(1)]
        d=np.linalg.norm(xyz[ix]-xyz[row],axis=1)
        selected=[]
        for lo,hi in ((.15,.5),(.5,1.5)):
            eligible=np.flatnonzero((d>=lo)&(d<hi))
            selected.append(ix[eligible[d[eligible].argmin()]] if len(eligible) else -1)
        distances.append(selected)
    ix=np.array(distances)
    valid=(ix>=0).all(1)
    if valid.sum()<3:
        raise ValueError("Too few matched local controls")
    selected,inverse=np.unique(ix[valid],return_inverse=True)
    x,y,_=observations(raw,selected)
    alternate=(y-predict(x))[inverse.reshape(-1,2)]
    a=rank_vector(source[valid,-1])
    target=np.column_stack((peer[valid,-1],alternate))
    return dict(used=int(valid.sum()),rank=[float(a@rank_vector(v)) for v in target.T],
                mae=np.abs(source[valid,-1,None]-target).mean(0).tolist())


def remission_models(optimizer):
    training=[]
    for f,r in optimizer:
        if f>=210 or f%10 not in (3,6):
            continue
        raw=p.read_normal_record(r)
        draw=np.random.default_rng([206,f,4191]).choice(np.flatnonzero(raw["normal"]),1024,replace=False)
        training.append(observations(raw,np.sort(draw)))
    x,y,_=[np.concatenate(c) for c in zip(*training)]
    widths=[x.shape[1]-2,x.shape[1]]
    predictors=[fit(x[:,:k],y) for k in widths]
    return predictors,widths,len(x),len(training)


def viewpoint(source,peer,xyz,poses):
    # Poses are sensor-to-world. Rotate sightlines to the common world axes before comparing.
    world=[x @ pose[:3,:3].T+pose[:3,3] for x,pose in zip(xyz,poses)]
    rays=[(x/np.linalg.norm(x,axis=1,keepdims=True)) @ pose[:3,:3].T for x,pose in zip(xyz,poses)]
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(*rays),axis=1),np.sum(rays[0]*rays[1],axis=1)))
    separation=np.linalg.norm(world[0]-world[1],axis=1)
    if separation.max()>.15001:
        raise ValueError("Correspondence exceeds registered spatial tolerance")
    same_xyz=(xyz[0]==xyz[1]).all(1)
    same_value=source[:,0]==peer[:,0]
    masks={"different_xyz_and_remission":~same_xyz & ~same_value,
           "larger_view_change":angle>np.median(angle),
           "larger_world_separation":separation>np.median(separation)}
    strata={}
    for name,take in masks.items():
        strata[name]=dict(n=int(take.sum()),rank=float(rank_vector(source[take,-1])@rank_vector(peer[take,-1])))
    return dict(translation=float(np.linalg.norm(poses[0][:3,3]-poses[1][:3,3])),
                world_distance_median=float(np.median(separation)),angle_median=float(np.median(angle)),
                same_xyz=int(same_xyz.sum()),same_remission=int(same_value.sum()),
                same_xyzi=int((same_xyz&same_value).sum()),strata=strata)


def run(output,local=False,view=False):
    if output.exists():
        raise FileExistsError(output)
    base=p.ROOT/"assets/runs"
    fit_frames,probe,_=p.normal_populations()
    records=dict(fit_frames+probe)
    enrollment,scale,optimizer=train.normal_fit_groups(fit_frames)
    exposed={role[i][0] for role in (enrollment,scale) for i in np.linspace(0,len(role)-1,8,dtype=int)}
    predictors,widths,nrows,nframes=remission_models(optimizer)
    result=dict(fit_returns=nrows,fit_frames=nframes,panels={},advance=True)
    for name in ("normal-tail","normal-tail-later"):
        data=train.registered_panel(base/name,2,records)
        summaries=[]
        for frame in np.unique(data["frame"]):
            if exposed.intersection((frame,frame-1,frame-2)):
                continue
            mask=data["frame"]==frame
            marks=[]
            xyz,poses=[],[]
            for f,slots in ((frame,data["slot"][mask]),(frame-1,data["peer_slot"][mask])):
                raw=p.read_normal_record(records[f])
                rows=np.searchsorted(raw["slots"],slots)
                np.testing.assert_array_equal(raw["slots"][rows],slots)
                assert raw["normal"][rows].all()
                if view:
                    xyz.append(raw["xyzi"][rows,:3].astype(float))
                    poses.append(raw["pose"])
                design,value,ranges=observations(raw,rows)
                marks.append(np.column_stack([value]+[value-predict(design[:,:k])
                    for k,predict in zip(widths,predictors)]))
            source,peer=marks
            groups=np.column_stack((data["peer_label"][mask],ranges//5))
            _,idx,counts=np.unique(groups,axis=0,return_inverse=True,return_counts=True)
            keep=counts[idx]>=2
            groups=[np.flatnonzero(idx[keep]==i) for i in np.unique(idx[keep])]
            a,b=(np.column_stack([rank_vector(v[keep,j]) for j in range(3)]) for v in marks)
            true=(a*b).sum(0)
            rng=np.random.default_rng([206,int(frame),821])
            null=[]
            for _ in range(128):
                order=np.arange(len(a))
                for ix in groups:
                    cycle=rng.permutation(ix)
                    order[cycle]=np.roll(cycle,1)
                null.append(float(a[:,2]@b[order,2]))
            summaries.append(dict(frame=int(frame),pairs=len(keep),used=int(keep.sum()),
                mse=np.square(source[:,1:]).mean(0).tolist(),rank=true.tolist(),permuted=null))
            if view:
                summaries[-1]["viewpoint"]=viewpoint(source,peer,xyz,poses)
            if local:
                summaries[-1]["nearby"]=local_control(raw,rows,source,peer,predictors[-1])
        mse=np.mean([s["mse"] for s in summaries],axis=0)
        rank=np.mean([s["rank"] for s in summaries],axis=0)
        null=np.mean([s["permuted"] for s in summaries],axis=0)
        q=float(np.quantile(null,.95))
        result["panels"][name]=dict(frames=summaries,mse=mse.tolist(),rank=rank.tolist(),null95=q)
        result["advance"] &= bool(mse[1]<mse[0] and rank[2]>q)
    if local:
        result["localized"]=True
        for v in result["panels"].values():
            for key in ("rank","mae"):
                mean=np.mean([f["nearby"][key] for f in v["frames"]],axis=0)
                v["nearby_"+key]=mean.tolist()
                result["localized"] &= bool((mean[0]>mean[1:]).all() if key=="rank" else (mean[0]<mean[1:]).all())
    p.write_json(output,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--viewpoint",action="store_true")
    args=parser.parse_args()
    run(args.output,args.local,args.viewpoint)
