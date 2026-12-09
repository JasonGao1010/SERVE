"""Restore each learned functional role at fixed inputs and measure its contribution to normal scores."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train


def role(name):
    if name.startswith(("appearance", "embedding.", "detail.", "alternate.", "expansion.appearance", "expansion.alternate", "expansion.variance")):
        return "appearance"
    if name.startswith(("geometry", "expansion.geometry", "expansion.support")):
        return "geometry"
    if name.startswith(("joint_memory", "template_", "bank_projection", "shared_scene",
                        "marginal_summaries", "joint_template_projection", "joint_identity", "joint_pool")):
        return "templates"
    if name.startswith(("hierarchy", "role", "interaction", "expansion.joint", "blind_", "query_delta", "key_delta")):
        return "interaction"
    if name.startswith(("rank_attention", "edge_attention", "region_readout", "extension_readout.edge", "extension_readout.region")):
        return "spatial"
    if name.startswith("shortlist.verifier"):
        return "compatibility"
    return "evidence_readout"


@torch.inference_mode()
def compare(run, output):
    if output.exists():
        raise FileExistsError(output)
    initial = train.load_model(run / "initial.pt")
    learned = train.load_model(run / "model.pt")
    parent = train.load_model(p.ROOT/"assets/runs/intrinsic-migrated/initial.pt")
    host = p.FrozenHost()
    baseline = dict(initial.named_parameters())
    changed = {}
    for name, value in learned.named_parameters():
        if not torch.equal(value,baseline[name]):
            changed.setdefault(role(name),[]).append((value,baseline[name],value.detach().clone()))
    report = {}
    probe = dict(p.normal_populations()[1])
    for frame in [219,249,279,309]:
        raw = p.read_normal_record(probe[frame])
        obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
        keep = raw["normal"]
        def predict(net):
            e = {}
            pred = net.predict(obs,evidence=e)
            if not np.array_equal(pred["slots"],obs.ids) or not torch.equal(pred["logits"],obs.logits):
                raise ValueError("Native outputs changed")
            return pred["score"][keep], e["reference_ids"][keep]
        old,ids = predict(parent)
        base,new_ids = predict(initial)
        final,fit_ids = predict(learned)
        movement = (final-base).abs()
        changed_set = (fit_ids.sort(1).values != ids.sort(1).values).any(1)
        threshold = torch.quantile(base,.99)
        tail = base>=threshold
        context = dict(changed_set=int(changed_set.sum()), ordered_changed=int((ids!=fit_ids).any(1).sum()),
                       mean_abs=float(movement.double().mean()), max_abs=float(movement.max()),
                       upper_percentile_mean_abs=float(movement[tail].double().mean()),
                       upper_entered=int(((final>=threshold)&~tail).sum()),
                       upper_left=int(((final<threshold)&tail).sum()))
        for key,mask in (("same_set",~changed_set),("changed_set",changed_set)):
            context[key+"_max_abs"] = float(movement[mask].max()) if mask.any() else None
        if not torch.equal(ids,new_ids):
            raise ValueError("Initial retrieval changed")
        stats = {}
        for group,params in changed.items():
            for v,init,_ in params:
                v.copy_(init)
            difference = (predict(learned)[0]-final).abs()
            stats[group] = dict(changed=int(difference.count_nonzero()),max=float(difference.max()),mean=float(difference.double().mean()))
            for v,_,fit in params:
                v.copy_(fit)
        if not torch.equal(predict(learned)[0],final):
            raise ValueError("Group intervention altered the restored model")
        report[frame] = dict(returns=len(base),migration_max=float((base-old).abs().max()),migration_unequal=int((base!=old).sum()),groups=stats, change=context)
    p.write_json(output,report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    compare(args.run,args.output)
