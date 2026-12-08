"""Paired, fixed-weight controls for the exact connected-surface Dev-192 deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train
from native_parity import SCORES_SHA


NAMES = ("without_marginal_g", "without_verifier_term", "center_local", "uniform_neighbors", "without_region")
CHECKPOINT = p.ROOT / "assets/runs/unified-init/initial.pt"
PARENT = p.ROOT / "assets/runs/unified-init-dev"


@torch.inference_mode()
def controlled_prediction(model, obs):
    """Change one score contribution at a time and rerun all score-dependent region features."""
    evidence = {}
    parts = {}
    parent = model.predict(obs, evidence=evidence, decomposition=parts)
    a = evidence["A"] * model.support_gain[0] + model.support_offset[0]
    g = evidence["G"] * model.support_gain[1] + model.support_offset[1]
    local, neighbors = evidence["local_score"], evidence["neighbors"]
    terms, weights = parts["local_terms"], parts["edge_weights"]
    region = parts["region_structure"]
    if not torch.equal(terms.sum(1).double(), local):
        raise ValueError("Verifier decomposition differs from deployed local score")
    # The three calibrated addends are joint distance, neighboring prediction error and
    # retrieved-template verification surprise. The first two retain all their original inputs.
    keep = terms[:, :2].sum(1).double()
    kept_local = (weights * keep[neighbors]).sum(1)
    pooled = (weights * local[neighbors]).sum(1)
    if not torch.equal(pooled, evidence["spatial"]):
        raise ValueError("Edge decomposition differs from deployed neighborhood score")

    def refine(geo, spatial):
        score = (a + geo + spatial).float()
        point = torch.stack((score, a.float(), geo.float(), spatial.float()), 1)
        statistics = train.region_features(region, score)
        return model.region_readout(point, statistics, parts["region_delta"])

    values = dict(without_marginal_g=refine(torch.zeros_like(g), pooled),
                  without_verifier_term=refine(g, kept_local), center_local=refine(g, local),
                  uniform_neighbors=refine(g, local[neighbors].mean(1)),
                  without_region=evidence["point_before_region"][:, 0])
    if not torch.equal(refine(g, pooled), parent["score"]):
        raise ValueError("Unchanged control differs from the deployed regional score")
    return parent, {k: v.cpu().numpy() for k, v in values.items()}


def summarize(score, labels, instances, prior, slices, weights, parent_draws):
    evaluator = p.PointOODMetricsCalculator()
    evaluator.all_scores, evaluator.all_labels = [score], [labels]
    metrics = evaluator.compute_metrics()
    pos = labels == 1
    ceilings = {}
    for denom in (10000, 1000, 100):
        cutoff = p.fpr_cutoff(score, labels, denom)
        alarm = score > cutoff
        prior_alarm = prior > p.fpr_cutoff(prior, labels, denom)
        hit = np.unique(instances[pos & alarm & (instances != 0)])
        old = np.unique(instances[pos & prior_alarm & (instances != 0)])
        ceilings[str(denom)] = dict(cutoff=float(cutoff), alarms=int((alarm & ~pos).sum()),
            cutoff_inlier_ties=int(((score == cutoff) & ~pos).sum()), detected=int((alarm & pos).sum()),
            instances=len(hit), gained=int((pos & alarm & ~prior_alarm).sum()), lost=int((pos & ~alarm & prior_alarm).sum()),
            gained_instances=int(np.setdiff1d(hit, old).size), lost_instances=int(np.setdiff1d(old, hit).size))
    paired = {}
    for key, metric, check in (("ap", p.sequence_ap, metrics["AP"]),
                               ("strict_recall", p.resampled_strict_recall, 100*ceilings["10000"]["detected"]/pos.sum())):
        draws = metric(score, labels, slices, weights)
        if not np.isclose(draws[0], check, atol=1e-9, rtol=0):
            raise ValueError("Official and bootstrap point estimates differ")
        delta = draws - parent_draws[key]
        paired[key] = dict(difference=float(delta[0]), interval=np.quantile(delta[1:], [.025,.5,.975]).tolist())
    return dict(metrics={k: float(v) for k,v in metrics.items()}, ceilings=ceilings, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--benchmark", action="store_true", help="Check the first two permitted normal probe scans")
    args = parser.parse_args()
    if (args.output is None) != args.benchmark:
        parser.error("Supply one of --benchmark or --output")
    p.configure_runtime()
    model, host = train.load_model(CHECKPOINT), p.FrozenHost()
    if args.benchmark:
        for index, record in p.normal_populations()[1][:2]:
            raw = p.read_normal_record(record)
            start = time.monotonic()
            with torch.inference_mode():
                obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
                parent, values = controlled_prediction(model, obs)
                if not torch.equal(parent["score"], model.predict(obs)["score"]):
                    raise ValueError("Evidence capture changed the deployed score")
            print(dict(normal_frame=index, points=len(obs.ids), seconds_with_plain_replay=time.monotonic()-start,
                       controls=list(values)), flush=True)
        return
    start = time.monotonic()
    output = args.output
    baseline = json.loads((PARENT/"result.json").read_text())
    scans = p.Scans()
    signatures = json.loads((PARENT/"point-signatures.json").read_text())
    if (baseline["score_sha256"] != SCORES_SHA or p.digest(PARENT/"scores.npy") != SCORES_SHA
            or p.digest(CHECKPOINT) != baseline["checkpoint"] or baseline["host"] != p.HOST_SHA
            or baseline["population"] != scans.manifest["sha256"] or len(signatures) != len(scans)):
        raise ValueError("Paired parent checkpoint, scores or population changed")
    prior = np.load(PARENT/"scores.npy", mmap_mode="r")
    p.disk_check(prior.nbytes * len(NAMES) + 2_000_000, output)
    output.mkdir(exist_ok=False, parents=True)
    controls = {name: np.lib.format.open_memmap(output/(name+".npy"), mode="w+", dtype="<f4", shape=prior.shape)
                for name in NAMES}
    labels = np.empty(prior.shape, np.int8)
    instances = np.empty(prior.shape, np.int32)
    offsets = [0]
    for i, raw in enumerate(scans):
        with torch.inference_mode():
            obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
            parent, values = controlled_prediction(model, obs)
        vector = parent["score"].cpu().numpy()
        actual = [hashlib.sha256(np.ascontiguousarray(x)).hexdigest() for x in
                  (vector, parent["logits"].cpu().numpy(), parent["slots"], parent["semantic"].cpu().numpy())]
        if actual != signatures[i] or not np.array_equal(parent["slots"], raw["slots"]):
            raise ValueError(f"Parent point scores, slots or semantic outputs differ on Dev-192 row {i}")
        keep = raw["targets"] >= 0
        sl = slice(offsets[-1], offsets[-1] + int(keep.sum()))
        offsets.append(sl.stop)
        if not np.array_equal(prior[sl], vector[keep]):
            raise ValueError(f"Pooled eligible parent differs on Dev-192 row {i}")
        labels[sl] = raw["targets"][keep]
        ids = raw["instance"][keep].astype(np.int32)
        instances[sl] = np.where(ids > 0, (i+1)*65536 + ids, 0)
        for key, value in values.items():
            if value.dtype != np.float32 or value.shape != vector.shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} score")
            controls[key][sl] = value[keep]
        if (i+1) % 16 == 0:
            print(f"Dev-192 {i+1}/192, {time.monotonic()-start:.1f} s", flush=True)
    if offsets[-1] != baseline["eligible"] or int(labels.sum()) != baseline["positives"]:
        raise ValueError("Official point population changed")
    for array in controls.values():
        array.flush()
    prediction_seconds = time.monotonic()-start
    groups = np.flatnonzero(np.r_[True, np.diff([r["sequence"] for r in scans.records]) != 0, True])
    slices = [slice(offsets[a],offsets[b]) for a,b in zip(groups, groups[1:])]
    n = len(slices)
    weights = np.vstack([np.ones(n, dtype=int), np.random.default_rng(206).multinomial(n, np.full(n,1/n), size=1000)])
    draws = {key: fn(prior, labels, slices, weights) for key,fn in
             (("ap",p.sequence_ap), ("strict_recall",p.resampled_strict_recall))}
    if not np.isclose(draws["ap"][0], baseline["metrics"]["AP"], atol=1e-9, rtol=0):
        raise ValueError("Reference AP differs from the official result")
    results = {}
    for name, score in controls.items():
        results[name] = summarize(score, labels, instances, prior, slices, weights, draws)
        results[name]["score_sha256"] = p.digest(output/(name+".npy"))
        print(f"Evaluated {name}, AP {results[name]['metrics']['AP']:.4f}", flush=True)
    p.write_json(output/"result.json", dict(parent_checkpoint=baseline["checkpoint"], host=p.HOST_SHA,
        population=baseline["population"], parent_scores=SCORES_SHA, eligible=len(labels), positives=int(labels.sum()),
        frames=len(scans), parent_signatures_verified=len(scans), controls=results, prediction_seconds=prediction_seconds,
        wall_seconds=time.monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main()
