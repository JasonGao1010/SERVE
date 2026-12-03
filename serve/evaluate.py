"""STU point evaluation and semantic error analysis for AGFormer."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import prepare as p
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
def evaluate(model, manifest, destination, reference=None):
    data = p.Scans(manifest)
    count = sum(r["normal"] + r["anomaly"] for r in data.records)
    reference_groups = None
    if reference is not None:
        ref_result = json.loads((reference / "result.json").read_text())
        if ref_result["manifest_sha256"] != manifest["sha256"]:
            raise ValueError("Reference groups belong to another evaluation population")
        reference_groups = np.load(reference / "groups.npy", mmap_mode="r")
        if reference_groups.shape != (count,):
            raise ValueError("Reference group count differs")
    p.disk_check(6 * count + 10000000, destination)
    destination.mkdir(parents=True, exist_ok=False)
    def array(name, dtype):
        return np.lib.format.open_memmap(destination / (name + ".npy"), mode="w+", dtype=dtype, shape=(count,))
    scores, labels, groups = array("scores", "<f4"), array("labels", "i1"), array("groups", "i1")
    calculator = PointOODMetricsCalculator()
    confusion = np.zeros((19,19), dtype=np.int64)
    # These ID classes have no positive fit labels under the fixed STU 206 split.
    uncovered = {name: [] for name in ("bicyclist", "parking")}
    inference_seconds = 0.
    cursor = 0
    for i, record in enumerate(data.records):
        if i % 25 == 0:
            p.disk_check(destination=destination)
        sample = data[i]
        target = sample["targets"]
        features = p.to_device(p.voxelize(sample["xyzi"]), "cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model.predict(features)
        torch.cuda.synchronize()
        inference_seconds += time.perf_counter() - start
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
        for name, k in (("bicyclist", 6), ("parking", 9)):
            uncovered[name].append(values[(binary == 0) & (fine == k)])
        mapped = (binary == 0) & (fine >= 0)
        confusion += np.bincount(19*fine[mapped] + predicted[mapped], minlength=361).reshape(19, 19)
        stop = cursor + len(values)
        if reference_groups is not None:
            fixed = reference_groups[cursor:stop]
            if (not np.array_equal(fixed == 2, binary == 1)
                    or not np.array_equal(fixed == 3, (binary == 0) & (fine < 0))
                    or not np.isin(fixed, (0, 1, 2, 3)).all()):
                raise ValueError("Fixed reference groups disagree with evaluated point labels")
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
    union = confusion.sum(0) + confusion.sum(1) - confusion.diagonal()
    reference_stats = matched_recall(scores, reference_groups if reference_groups is not None else groups)
    uncovered_report = {}
    for name, chunks in uncovered.items():
        values = np.concatenate(chunks)
        fp = int((values >= metrics["threshold"]).sum())
        uncovered_report[name] = dict(points=len(values), false_positives=fp,
                                      fpr_at_official_fpr95=fp/len(values) if len(values) else None)
    return dict(metrics=metrics, groups=stats, scans=len(data), points=count,
                id_classes_without_fit_positives=uncovered_report,
                fixed_reference_checkpoint=(ref_result["checkpoint_sha256"] if reference is not None else None),
                reference_matched_recall=reference_stats,
                known_miou=float(np.mean(confusion.diagonal()[union>0] / union[union>0])),
                inference_ms_per_scan=1000 * inference_seconds / len(data),
                id_wrong_fpr=wrong["at_or_above"] / wrong["count"] if wrong["count"] else None,
                achieved_ood_recall=ood["at_or_above"] / ood["count"],
                matched_recall=matched_recall(scores, groups),
                manifest_sha256=manifest["sha256"], variant=model.variant)


def complementary_recall(joint, appearance, geometry, fpr_budget):
    """Compare detections on identical OOD points at a common empirical ID FPR ceiling."""
    if not 0 < fpr_budget < 1:
        raise ValueError("FPR budget must be strictly between zero and one")
    reports, alarms = {}, []
    base = json.loads((joint / "result.json").read_text())
    labels = np.load(joint / "labels.npy", mmap_mode="r")
    for directory, variant in ((appearance,"appearance"), (geometry,"geometry"), (joint,"agformer")):
        record = json.loads((directory / "result.json").read_text())
        if (record["variant"] != variant or record["manifest_sha256"] != base["manifest_sha256"]
                or record["budget"] != base["budget"]
                or not np.array_equal(labels, np.load(directory/"labels.npy", mmap_mode="r"))):
            raise ValueError("Complementarity requires aligned variants, populations, seeds and budgets")
        scores = np.load(directory/"scores.npy", mmap_mode="r")
        normal = scores[labels == 0]
        # Exclude the cutoff tie group. This respects the ceiling for discrete scores.
        index = max(0, len(normal)-int(len(normal)*fpr_budget)-1)
        normal.partition(index)
        threshold = normal[index]
        fp = int(np.count_nonzero(normal > threshold))
        reports[variant] = dict(threshold=float(threshold), false_positives=fp,
                                id_points=len(normal), actual_fpr=fp/len(normal))
        alarms.append(scores[labels == 1] > threshold)
    a, g, j = alarms
    cohorts = {}
    for name, mask in (("both_detected",a & g), ("appearance_only",a & ~g),
                       ("geometry_only",~a & g), ("both_missed",~a & ~g)):
        n, recovered = int(mask.sum()), int(np.count_nonzero(j & mask))
        cohorts[name] = dict(ood_points=n, joint_detected=recovered, joint_recall=recovered/n if n else None)
    return dict(fpr_budget=fpr_budget, operating_points=reports, ood_cohorts=cohorts)


def validate(checkpoint, destination, full_validation, concat_result=None, reference=None,
             appearance_result=None, geometry_result=None):
    full = p.load_manifest(p.VALIDATION, "val")
    manifest = p.subset_manifest(full, [i for i,r in enumerate(full["records"]) if r["eligible"]])
    if manifest["sha256"] != "8aa4e8d9313f7931f01c31ee65984e0bfab5d5a62ee9aaa6d76cd2cd132ca654":
        raise ValueError("Validation manifest changed")
    if not full_validation:
        manifest = p.development_population(full)
    model = load_model(checkpoint)
    budget = p.trial_budget(model.settings)
    controls = {}
    for variant, file in (("concat", concat_result), ("appearance", appearance_result),
                          ("geometry", geometry_result)):
        if file is None:
            continue
        control = json.loads(file.read_text())
        if (model.variant != "agformer" or control["variant"] != variant
                or control["manifest_sha256"] != manifest["sha256"] or control.get("budget") != budget):
            raise ValueError(f"Delta AP requires AGFormer and {variant} on the same population, training budget and seed")
        controls[variant] = control
    outcome = evaluate(model, manifest, destination, reference)
    outcome["checkpoint_sha256"] = p.digest(checkpoint)
    outcome["commit"] = model.source_commit
    outcome["budget"] = budget
    outcome["parameters"] = sum(t.numel() for t in model.parameters())
    for variant, control in controls.items():
        delta = outcome["metrics"]["AP"] - control["metrics"]["AP"]
        outcome[f"delta_joint_minus_{variant}_ap_points"] = delta
        if variant == "concat":
            outcome["delta_ag_ap_points"] = delta
    p.write_json(destination / "result.json", outcome)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--appearance-result", type=Path)
    cli.add_argument("--geometry-result", type=Path)
    cli.add_argument("--concat-result", type=Path)
    cli.add_argument("--reference", type=Path, help="Fixed reference evaluation on this population")
    cli.add_argument("--recovery-controls", nargs=2, type=Path, metavar=("A_DIR","G_DIR"),
                     help="Compute recovery from existing single-modality evaluation directories")
    cli.add_argument("--fpr-budget", type=float, default=.01)
    args = cli.parse_args()
    if args.recovery_controls:
        if args.checkpoint:
            cli.error("Recovery operates on existing evaluation directories")
        report = complementary_recall(args.output, *args.recovery_controls, args.fpr_budget)
        print(json.dumps(report, indent=2))
    elif args.checkpoint:
        validate(args.checkpoint, args.output, args.full, args.concat_result, args.reference,
                 args.appearance_result, args.geometry_result)
    else:
        cli.error("Supply --checkpoint for evaluation or --recovery-controls for saved predictions")
