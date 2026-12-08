"""Test all-identity physical and semantic compatibility on real registered normal observations."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conditional_shortlist import conditional_peers, panel
import train
from train import p


@torch.inference_mode()
def source_queries(model, host, data, records):
    queries = np.empty((len(data["frame"]),model.joint_memory.bank.shape[1]))
    selected = np.empty((len(queries),4),dtype=np.int64)
    for frame in np.unique(data["frame"]):
        mask = data["frame"]==frame
        raw = p.read_normal_record(records[frame])
        peer = p.read_normal_record(records[frame-1])
        peer_rows = np.searchsorted(peer["slots"],data["peer_slot"][mask])
        y = peer["allowed"][peer_rows]
        if not np.array_equal(np.where(y.any(1),y.argmax(1),-1),data["peer_label"][mask]):
            raise ValueError("Registered peer class and original-slot annotation differ")
        obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
        rows = np.searchsorted(obs.ids,data["slot"][mask])
        if not np.array_equal(obs.ids[rows],data["slot"][mask]):
            raise ValueError("Source joint coordinates lost their original slots")
        _,enc = model.encode_measurements(obs,train.native_measurements(obs,np.arange(len(obs.ids))))
        queries[mask] = train.reference_query(model,enc,rows).numpy()
        sub = {k:v[rows] for k,v in enc.items() if k in (
            "semantic","appearance","alternate_appearance","geometry","view_variance","joint_residual")}
        selected[mask] = model.retrieve(sub)[3].cpu().numpy()
    return queries, selected


def assess(ids, cost, log_probability, weights, label):
    actual = np.take_along_axis(cost,ids,axis=1)
    mapped = label>=0
    log_class = np.take_along_axis(log_probability,ids,axis=1)
    log_class[~mapped] = 0
    mixture = lambda x: np.log(ids.shape[1])-logsumexp(x,axis=1)
    return dict(physical=float(np.average(mixture(-actual),weights=weights)),
                semantic=float(np.average(mixture(log_class)[mapped],weights=weights[mapped])),
                joint=float(np.average(mixture(log_class-actual),weights=weights)),
                best=float(np.average(actual.min(1),weights=weights)))


def run(checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT/"assets/runs"
    fit_records, probe_records, _ = p.normal_populations()
    records = dict(fit_records+probe_records)
    model,host = train.load_model(checkpoint),p.FrozenHost()
    compat = model.shortlist.verifier.compatibility
    scale = compat.scale.cpu().numpy().astype(float)
    bank = compat.profiles.cpu().numpy()/scale
    profiles = model.shortlist.verifier.relation.classes.cpu().numpy().astype(float)
    if (profiles<=0).any() or not np.allclose(profiles.sum(1),1):
        raise ValueError("Expected normalized positive enrolled identity class probabilities")
    logs = np.log(profiles)
    fit = panel(root/"normal-tail",1,records)
    if not set(fit["frame"]).issubset(dict(train.normal_fit_groups(fit_records)[2])):
        raise ValueError("Conditional library must use optimizer frames only")
    x,_ = source_queries(model,host,fit,records)
    future = fit["peer_measured"]/scale
    y = fit["peer_label"]
    classes = (y[:,None]==np.arange(logs.shape[1])).astype(float)
    shuffle = np.arange(len(y))
    rng = np.random.default_rng(206)
    for frame in np.unique(fit["frame"]):
        ix = np.flatnonzero(fit["frame"]==frame)
        shuffle[ix] = rng.permutation(ix)
    result = dict(checkpoint=p.digest(checkpoint),fit_count=len(x),fit_frames=np.unique(fit["frame"]).tolist(),panels={})
    for folder in ("normal-tail","normal-tail-later"):
        held = panel(root/folder,2,records)
        if not set(held["frame"]).issubset(dict(probe_records)) or max(fit["frame"])>=min(held["frame"])-2:
            raise ValueError("Temporal fit and held witnesses overlap")
        q,deployed = source_queries(model,host,held,records)
        peers = conditional_peers(x,q,fit["frame"])
        target_cost = cdist(held["peer_measured"]/scale,bank,"sqeuclidean")/(2*bank.shape[1])
        label = held["peer_label"]
        actual_logp = logs[:,label.clip(0)].T
        policies = dict(deployed=deployed)
        for name,rows in (("registered",peers),("shuffled",shuffle[peers])):
            cost = cdist(future[rows].mean(1),bank,"sqeuclidean")/(2*bank.shape[1])
            if name=="registered":
                policies["physical"] = np.argsort(cost,axis=1,kind="stable")[:,:4]
            utility = classes[rows].mean(1) @ logs.T - cost
            policies[name] = np.argsort(-utility,axis=1,kind="stable")[:,:4]
        frame_results = {}
        for frame in np.unique(held["frame"]):
            mask = held["frame"]==frame
            frame_results[int(frame)] = {name:assess(ids[mask],target_cost[mask],actual_logp[mask],
                    held["ordinary_weight"][mask],label[mask]) for name,ids in policies.items()}
        result["panels"][folder] = dict(count=len(q),mapped=int((label>=0).sum()),frames=frame_results)
    p.write_json(output,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.checkpoint,args.output)
