"""Measure fixed-target transfer, template coverage and routing on normal probe scans."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train
import witness


@torch.inference_mode()
def compare(checkpoints, output):
    if output.exists():
        raise FileExistsError(output)
    models = [train.load_model(path) for path in checkpoints]
    profile = models[0].shortlist.verifier.compatibility
    for model in models[1:]:
        other = model.shortlist.verifier.compatibility
        if not (torch.equal(other.profiles, profile.profiles) and torch.equal(other.scale, profile.scale)):
            raise ValueError("Comparison requires identical enrolled physical targets")
    host = p.FrozenHost()
    fit, probe, _ = p.normal_populations()
    records = dict(fit + probe)
    results = {}
    for frame in (219, 249, 279, 309):
        raw, peer, closure = [p.read_normal_record(records[i]) for i in (frame, frame+1, frame-1)]
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rng = np.random.default_rng([p.SEED, frame, 1741])
        selected = rng.choice(p.normal_queries(frame, raw), size=6, replace=False)
        centers = raw["xyzi"][selected, :3] @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
        pairs = witness.witness_triplet([raw, peer, closure], obs, frame, centers, closure_before=True)
        if pairs is None or not len(pairs["slot"]):
            raise ValueError(f"No registered normal targets on frame {frame}")
        rows = np.searchsorted(obs.ids, pairs["slot"])
        peers = np.searchsorted(peer["slots"], pairs["second_slot"])
        assert np.array_equal(obs.ids[rows], pairs["slot"]) and np.array_equal(peer["slots"][peers], pairs["second_slot"])
        measured = torch.as_tensor(train.measured_support(peer["xyzi"][:, :3])[peers], device=profile.scale.device)
        # A deployed retrieval cannot observe the peer. Its all-bank minimum is a diagnostic lower bound.
        cost = .5 * ((measured[:, None] - profile.profiles) / profile.scale).square().mean(2)
        best = cost.min(1).values
        entries = []
        for model in models:
            evidence = {}
            prediction = model.predict(obs, evidence=evidence)
            if not np.array_equal(prediction["slots"], obs.ids) or not torch.equal(prediction["logits"], obs.logits):
                raise ValueError("Native output alignment changed")
            score = prediction["score"]
            ids = evidence["reference_ids"][rows]
            actual_cost = cost.gather(1, ids)
            retrieved = actual_cost.min(1).values
            inputs = evidence["compatibility"]
            current_profile = model.shortlist.verifier.compatibility
            design = current_profile.design(inputs["measured"][rows], inputs["neighborhood"][rows], ids)
            forecast_error = .5 * design[:, :, 1:1+profile.scale.numel()].mean(2) - actual_cost
            level_error = forecast_error.mean(1)
            eligible = raw["normal"]
            eligible_ids = evidence["reference_ids"][eligible]
            eligible_response = inputs["surprise"][eligible]
            if not entries:
                fixed = retrieved.clamp_max(-np.log(1.e-6))
                initial_ids, initial_score, initial_response = eligible_ids, score[eligible], eligible_response
            error = score[rows] - fixed
            bins = torch.bincount(evidence["reference_ids"][raw["normal"]].flatten(), minlength=512)
            entries.append(dict(physical_level_mse=float(level_error.square().mean()),
                                physical_contrast_mse=float((forecast_error-level_error[:,None]).square().mean()),
                                changed_ordered=int((eligible_ids!=initial_ids).any(1).sum()),
                                changed_scores=int((score[eligible]!=initial_score).sum()),
                                max_score_change=float((score[eligible]-initial_score).abs().max()),
                                changed_responses=int((eligible_response!=initial_response).any(1).sum()),
                                mae=float(error.abs().mean()), bias=float(error.mean()),
                                physical_regret=float((retrieved-best).mean()), best_in_four=float((retrieved==best).float().mean()),
                                template_counts=bins.tolist(), score_quantiles=torch.quantile(
                                    score[raw["normal"]],score.new_tensor([0.,.5,.95,.99,1.])).tolist()))
        results[frame] = dict(pairs=len(rows), normal_returns=int(raw["normal"].sum()), bank_cost=float(best.mean()),
                              source_slots=pairs["slot"].tolist(), peer_slots=pairs["second_slot"].tolist(), endpoints=entries)
    p.write_json(output,dict(checkpoints=[p.digest(path) for path in checkpoints],frames=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    compare(args.checkpoints, args.output)
