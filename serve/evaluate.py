"""STU point evaluation and semantic error analysis for AGFormer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import prepare as p
from train import inputs
from .predict import load_model
from vendor.stu.compute_point_level_ood import PointOODMetricsCalculator


def grouped_metrics(scores, groups, cutoff):
    result = {}
    for i, name in enumerate(("ID-Correct", "ID-Wrong", "OOD", "ID-no-fine-label")):
        values = scores[groups == i]
        result[name] = dict(count=len(values), at_or_above=int((values >= cutoff).sum()),
                            quantiles_05_50_95=np.quantile(values, [.05, .5, .95]).tolist()
                            if len(values) else None)
    return result


def matched_recall(scores, groups):
    """Interpolate only ties at the OOD cutoff to compare at exactly 95% recall."""
    positives = scores[groups == 2]
    # Rank ceil(19*n/20) in descending order, without floating-point rounding.
    rank = (19 * len(positives) + 19) // 20
    pivot = len(positives) - rank
    positives.partition(pivot)
    threshold = positives[pivot]
    above = np.count_nonzero(positives > threshold)
    tied = np.count_nonzero(positives == threshold)
    fraction = (19 * len(positives) - 20 * above) / (20 * tied)
    wrong = scores[groups == 1]
    fpr = ((np.count_nonzero(wrong > threshold) + fraction * np.count_nonzero(wrong == threshold))
           / len(wrong)) if len(wrong) else None
    return dict(ood_recall=.95, threshold=float(threshold), tie_acceptance=float(fraction),
                id_wrong_fpr=fpr, id_wrong_count=len(wrong))


@torch.inference_mode()
def evaluate(model, manifest, destination):
    data = p.Scans(manifest)
    count = sum(r["normal"] + r["anomaly"] for r in data.records)
    p.disk_check(6 * count + 10000000)
    destination.mkdir(parents=True, exist_ok=False)
    def array(name, dtype):
        return np.lib.format.open_memmap(destination / (name + ".npy"), mode="w+", dtype=dtype, shape=(count,))
    scores, labels, groups = array("scores", "<f4"), array("labels", "i1"), array("groups", "i1")
    calculator = PointOODMetricsCalculator()
    cursor = 0
    for i, record in enumerate(data.records):
        if i % 25 == 0:
            p.disk_check()
        sample = data[i]
        target = sample["targets"]
        output = model.predict(inputs(sample))
        score = output["score"].cpu().numpy()
        if score.shape != target.shape or not np.isfinite(score).all():
            raise ValueError("Invalid point scores")
        calculator.update(sample["xyzi"][:, :3], score, target + 1)
        values, binary = calculator.all_scores.pop(), calculator.all_labels.pop()
        valid = target >= 0
        if not np.array_equal(values, score[valid]) or not np.array_equal(binary, target[valid]):
            raise ValueError("Official point selection differs from semantic diagnostic selection")
        fine = p.FINE_CLASS[sample["semantic"][valid]]
        predicted = output["semantic"].cpu().numpy()[valid]
        stop = cursor + len(values)
        scores[cursor:stop], labels[cursor:stop] = values, binary
        groups[cursor:stop] = np.where(binary == 1, 2, np.where(fine < 0, 3, predicted != fine))
        cursor = stop
    if cursor != count:
        raise ValueError("Validation point count changed")
    for arr in (scores, labels, groups):
        arr.flush()
    # Exact pooled ranks, including ties and the official strictly >95% ROC rule.
    metrics = p.rank_metrics(scores[labels == 0], scores[labels == 1])
    stats = grouped_metrics(scores, groups, metrics["threshold"])
    wrong, ood = stats["ID-Wrong"], stats["OOD"]
    return dict(metrics=metrics, groups=stats, scans=len(data), points=count,
                id_wrong_fpr=wrong["at_or_above"] / wrong["count"] if wrong["count"] else None,
                achieved_ood_recall=ood["at_or_above"] / ood["count"],
                matched_recall=matched_recall(scores, groups),
                manifest_sha256=manifest["sha256"], variant=model.variant)


def validate(checkpoint, destination, full_validation, concat_result=None):
    full = p.load_manifest(p.VALIDATION, "val")
    manifest = p.subset_manifest(full, [i for i,r in enumerate(full["records"]) if r["eligible"]])
    if manifest["sha256"] != "8aa4e8d9313f7931f01c31ee65984e0bfab5d5a62ee9aaa6d76cd2cd132ca654":
        raise ValueError("Validation manifest changed")
    if not full_validation:
        manifest = p.development_population(full)
    model = load_model(checkpoint)
    baseline = None
    if concat_result is not None:
        baseline = json.loads(concat_result.read_text())
        if (model.variant != "agformer" or baseline["variant"] != "concat"
                or baseline["manifest_sha256"] != manifest["sha256"]):
            raise ValueError("Delta AP requires AGFormer and concat on the same population")
    outcome = evaluate(model, manifest, destination)
    outcome["checkpoint_sha256"] = p.digest(checkpoint)
    if baseline:
        outcome["delta_ag_ap_points"] = outcome["metrics"]["AP"] - baseline["metrics"]["AP"]
    p.write_json(destination / "result.json", outcome)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--concat-result", type=Path)
    args = cli.parse_args()
    validate(args.checkpoint, args.output, args.full, args.concat_result)
