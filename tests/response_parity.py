"""Check constrained models on complete normal scans against the archived physical anchor."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import tail
import train
import native_parity


def state(net, obs):
    evidence = {}
    result = net.predict(obs, evidence=evidence)
    pair = evidence["compatibility"]
    mass = pair.get("relation_mass", torch.ones_like(pair["attention"]))
    return dict(slots=result["slots"], logits=result["logits"], score=result["score"],
                ids=evidence["reference_ids"], s=pair["surprise"], w=pair["attention"],
                distances=pair["distance"], v=mass / mass.sum(1, keepdim=True))


@torch.inference_mode()
def verify(run_dir, output):
    if output.exists():
        raise FileExistsError(output)
    p.configure_runtime()
    host = p.FrozenHost()
    archived = native_parity.historical_model(native_parity.ANCHORED_REVISION, tail.ANCHOR, native_parity.ANCHORED_SHA)
    modes = ("common", "contrast", "routing", "contrast-routing")
    states = {(mode, stage): train.load_model(run_dir / (f"response-{mode}" + suffix) / file)
              for mode in modes for stage, suffix, file in (("initial", "-init", "initial.pt"), ("trained", "", "model.pt"))}
    groups, records = tail.frames()
    report = {}
    for frame in (groups[2][0], groups[2][-1]):
        raw = p.read_normal_record(records[frame])
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        original = state(archived, obs)
        report[frame] = dict(points=len(obs.ids), modes={})
        for (mode, stage), model in states.items():
            candidate = state(model, obs)
            if not np.array_equal(candidate["slots"], original["slots"]):
                raise ValueError("Point identity changed")
            for key in ("ids", "logits", "distances"):
                if not torch.equal(candidate[key], original[key]):
                    raise ValueError((key, mode, stage))
            delta = (candidate["s"] - original["s"]).double()
            metrics = dict(score=(candidate["score"]-original["score"]).abs().max().item(),
                           mean=delta.mean(1).abs().max().item(),
                           contrast=(delta - delta.mean(1, keepdim=True)).abs().max().item(),
                           first=(candidate["w"]-original["w"]).abs().max().item(),
                           second=(candidate["v"]-original["v"]).abs().max().item())
            if stage == "initial" and any(metrics.values()):
                raise ValueError(("Initial deployment differs", frame, mode, metrics))
            if mode in ("common", "contrast") and (metrics["first"] or metrics["second"]):
                raise ValueError(("Fixed routing changed", mode, metrics))
            if mode == "routing" and delta.abs().max() != 0:
                raise ValueError("Routing-only changed the response")
            limit = "contrast" if mode == "common" else "mean"
            if metrics[limit] > 2.e-5:
                raise ValueError(("Cross-channel change exceeds floating-point rounding", frame, mode, metrics))
            report[frame]["modes"][mode+"-"+stage] = metrics
    p.write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.run_dir, args.output)
