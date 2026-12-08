"""Paired changes in normal alarms by availability of three-scan registration."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.inference_mode()
def run(output):
    if output.exists():
        raise FileExistsError(output)
    root = p.ROOT / "assets/runs"
    paths = [root / folder / "model.pt" for folder in ("metric-field", "registered-field", "registered-absolute")]
    control = json.loads((root/"registered-absolute/probe.json").read_text())
    assert control["paths"] == [p.digest(path) for path in paths]
    models = [train.load_model(path) for path in paths]
    host = p.FrozenHost()
    records = dict(p.normal_populations()[1])
    result = dict(paths=control["paths"], q99=control["q99"], panels={})
    for panel in ("normal-tail", "normal-tail-later"):
        with np.load(root/panel/"cohort.npz") as archive:
            mask = archive["ordinary"] & (archive["split"] == 2)
            frames, slots, valid = [archive[k][mask] for k in ("frame", "slot", "peer_valid")]
        detail = {}
        for frame in np.unique(frames):
            raw = p.read_normal_record(records[frame])
            source = p.adapted_observations(host, raw["xyzi"], raw["slots"])
            inputs = train.native_measurements(source, np.arange(len(source.ids)))
            take = frames == frame
            rows = np.searchsorted(source.ids, slots[take])
            np.testing.assert_array_equal(source.ids[rows], slots[take])
            alarms = []
            for model, cutoff in zip(models, control["q99"]):
                pred = model.predict_measurements(source, inputs)
                assert torch.equal(pred["logits"], source.logits)
                np.testing.assert_array_equal(pred["slots"], source.ids)
                alarms.append(pred["score"][rows].cpu().numpy() > cutoff)
            alarms = np.column_stack(alarms)
            detail[int(frame)] = {}
            for k, ix in dict(registered=valid[take], missing=~valid[take]).items():
                a = alarms[ix]
                detail[int(frame)][k] = dict(n=len(a), alarms=a.sum(0).tolist(),
                    gains=(a & ~a[:, :1]).sum(0).tolist(), losses=(~a & a[:, :1]).sum(0).tolist())
        # Difference in paired risk changes, stratified within frame, with equal frame weight.
        differences = []
        for counts in detail.values():
            rates = []
            for k in ("missing", "registered"):
                group = counts[k]
                rates.append((np.array(group["gains"])-group["losses"])/group["n"])
            differences.append(rates[0]-rates[1])
        result["panels"][panel] = dict(frames=detail, mean_excess_difference=np.mean(differences, axis=0).tolist(),
            positive_frames=(np.array(differences)>0).sum(0).tolist())
    p.write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
