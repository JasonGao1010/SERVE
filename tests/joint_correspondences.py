"""Compare plane and patch supervision at identical source slots in actual joint-training crops."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tail
from tail import train, p


def run(fit_log, output):
    if output.exists():
        raise FileExistsError(output)
    fit = dict(train.normal_fit_groups(p.normal_populations()[0])[2])
    starts = [i for i in fit if i < 207 and i+1 in fit and i+2 in fit]
    history = json.loads(fit_log.read_text())["history"]
    result = []
    for step, (expected, count, plane_count, _) in enumerate(history):
        rng = np.random.default_rng([206, step, 1181])
        frame = int(rng.choice(starts))
        assert frame == expected
        frames = range(frame, frame+3)
        raws = [p.read_normal_record(fit[f]) for f in frames]
        crops = []
        records = []
        raw = raws[0]
        xyz = raw["xyzi"][rng.choice(p.normal_queries(frame, raw)), :3]
        center = xyz @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
        for r in raws:
            # Crop membership and both geometric matchers use raw returns only.
            unused = torch.empty((len(r["slots"]), 0))
            obs = p.PointObservations(r["xyzi"][:, :3], r["slots"], unused, unused, (), r["xyzi"][:, 3])
            records.append((r, obs))
            crops.append(train.unified_crop(r, obs, center))
        left, right = train.unified_correspondences(frames, crops, records)
        inside = np.flatnonzero(crops[0][2])
        assert min(256, len(inside)) == count and len(left) == plane_count
        slots = crops[0][0].ids
        rows = np.searchsorted(raw["slots"], slots[inside])
        np.testing.assert_array_equal(raw["slots"][rows], slots[inside])
        patches = tail.patch_witness(*raws, rows)
        valid = patches["peer_valid"]
        labels = tail.mapped(raw)[rows]
        y = patches["peer_label"]
        both = np.searchsorted(inside, left)
        np.testing.assert_array_equal(inside[both], left)
        shared = valid[both]
        same = shared & (patches["peer_slot"][both] == crops[1][0].ids[right])
        result.append(dict(frame=frame, eligible=len(inside), plane=len(left), patch=int(valid.sum()),
                           source_overlap=int(shared.sum()), same_peer=int(same.sum()),
                           patch_changed=int((valid & (y!=labels)).sum()),
                           patch_changed_mapped=int((valid & (y>=0) & (labels>=0) & (y!=labels)).sum())))
    p.write_json(output, dict(draws=result, totals={k:sum(row[k] for row in result)
                                                  for k in result[0] if k!="frame"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.fit_log, args.output)
