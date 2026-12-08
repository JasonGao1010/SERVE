"""Replay registered independent training pairs and compare crop versus full-scan physical marks."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


def audit(run, output):
    if output.exists():
        raise FileExistsError(output)
    saved = torch.load(run/"initial.pt", map_location="cpu", weights_only=True)
    history = json.loads((run/"fit.json").read_text())["history"]
    fit = dict(train.normal_fit_groups(p.normal_populations()[0])[2])
    starts = [i for i in fit if i < 207 and i+1 in fit and i+2 in fit]
    prefix = "shortlist.verifier.compatibility."
    bank, scale = (saved["model"][prefix+k].numpy().astype(float) for k in ("profiles","scale"))
    @lru_cache(maxsize=4)
    def record(frame):
        raw = p.read_normal_record(fit[frame])
        return raw, train.raw_observations(raw)

    @lru_cache(maxsize=8)
    def full_measure(frame):
        return train.measured_support(record(frame)[1].xyz)

    diffs, costs, draws = [], [], []
    for step, (expected_frame, centers, count, _) in enumerate(history, start=saved["field_draws"]):
        rng = np.random.default_rng([saved["seed"],step,1181])
        frame = int(rng.choice(starts))
        assert frame == expected_frame
        frames = range(frame,frame+3)
        records = [record(f) for f in frames]
        raw, obs = records[0]
        row = rng.choice(p.normal_queries(frame,raw))
        center = obs.xyz[row] @ raw["pose"][:3,:3].T + raw["pose"][:3,3]
        crops = [train.unified_crop(r,o,center) for r,o in records]
        left, right = train.unified_correspondences(frames,crops,records)
        assert len(left) == count and centers == min(256, int(crops[0][2].sum()))
        if not count:
            continue
        peer = crops[1][0]
        slots = peer.ids[right]
        rows = np.searchsorted(records[1][1].ids, slots)
        assert np.array_equal(records[1][1].ids[rows], slots)
        crop = train.measured_support(peer.xyz)[right]
        full = full_measure(frame+1)[rows]
        diff = (crop.astype(float)-full)/scale
        diffs.append(diff)
        def lower_bound(values):
            return cdist(values/scale,bank/scale,"sqeuclidean").min(1)/(2*len(scale))
        costs.append(lower_bound(crop) - lower_bound(full))
        draws.append(dict(draw=step, frame=frame, pairs=count, changed=int((diff!=0).any(1).sum())))
    diff, cost = np.concatenate(diffs), np.concatenate(costs)
    p.write_json(output,dict(initial_checkpoint=p.digest(run/"initial.pt"), pairs=len(diff),
                             changed=int((diff!=0).any(1).sum()), fine=int((diff[:,:4]!=0).any(1).sum()),
                             coarse=int((diff[:,4:]!=0).any(1).sum()), standardized_mae=np.abs(diff).mean(0).tolist(),
                             lower_bound_mean_change=float(cost.mean()), lower_bound_mae=float(np.abs(cost).mean()),
                             lower_bound_abs_q99=float(np.quantile(np.abs(cost),.99)), draws=draws))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.run,args.output)
